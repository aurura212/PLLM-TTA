"""Stage M1g: Preference internalization bottleneck diagnosis (D1 EOS audit)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import re
from statistics import mean
import sys
import time
from typing import Any, Callable, Sequence

from preference_attributes import PREFERENCE_ATTRIBUTES
from pref_sdpo import decomp_eval as de
from pref_sdpo import eval_main as ev
from pref_sdpo import m1b, m1c
from pref_sdpo.gpu_guard import boundary, progress, require_gpu_guard
from pref_sdpo.gpu_slot import GpuSlot, staged_weights
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.lora import disable_lora, iter_lora_modules, load_lora_state_dict
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.templates import apply_chat_template_safe, assert_no_thinking_leak, get_pad_token_id, teacher_user
from pref_sdpo.v4 import OUTPUTS, SEEDS, STREAMS, read_json, read_jsonl, require, write_json
from pref_sdpo.v4_audit import MANIFEST, load_dev

ROOT = OUTPUTS / "_m1g_preference_bottleneck_diagnosis"
D0_ROOT = OUTPUTS / "_m1a_v4_dev" / "D0_aligned"
A_ROOT = m1b.ROOT / "resume_121996" / "SFT"
B_ROOT = m1b.ROOT / "resume_121996" / "Teacher"
E_ROOT = m1c.ROOT / "runs" / "Mixed50JSD_TeacherKL"
D2D3_ROOT = ROOT / "d2_d3"
QWEN2_PATH = Path("/data/zhujiajun/LLM/Qwen2-7B-Instruct")
MAX_NEW_TOKENS = 256
COMPOSITE_STREAMS = ("hs2_creative_concise", "hs2_formal_concise")
PROFILE = "qwen2_hs2_m1c_decomp"

_CONCISE_RE = re.compile(
    r"\b(concise|brief|short|succinct|compact|terse|to the point|no fluff|limit(?:ed)? length|bullet)\b",
    re.IGNORECASE,
)


def load_qwen2_tokenizer():
    """Load local Qwen2-7B-Instruct fast tokenizer offline without importing torch/CUDA."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_file=str(QWEN2_PATH / "tokenizer.json"))


def classify_truncation(token_len: int, max_new_tokens: int = MAX_NEW_TOKENS) -> bool:
    """Return True if a response likely hit the generation token cap (without an explicit EOS flag)."""
    return token_len >= max_new_tokens


def audit_d0_eos(
    *,
    d0_root: Path = D0_ROOT,
    e_root: Path = E_ROOT,
    tokenizer: Any | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Audit D0 teacher/student token lengths, suspected 256-cap truncations, and E's EOS curve."""
    tok = tokenizer if tokenizer is not None else load_qwen2_tokenizer()
    eos_id = tok.eos_token_id
    if eos_id is None:
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")

    by_stream: dict[str, dict[str, Any]] = {}
    all_tea_trunc = 0
    all_stu_trunc = 0
    all_n = 0

    for ds in STREAMS:
        tea_lens: list[int] = []
        stu_lens: list[int] = []
        tea_trunc_flags: list[bool] = []
        stu_trunc_flags: list[bool] = []
        tea_ends_eos: list[bool] = []
        stu_ends_eos: list[bool] = []
        tea_ends_punct: list[bool] = []
        stu_ends_punct: list[bool] = []
        concise_hits: list[bool] = []
        per_seed: dict[str, dict[str, Any]] = {}

        for sd in SEEDS:
            p = d0_root / ds / "pref_sdpo" / f"seed_{sd}" / "interactions.jsonl"
            rows = read_jsonl(p)
            st_tea_t = 0
            st_stu_t = 0
            st_tea_len: list[int] = []
            st_stu_len: list[int] = []
            for r in rows:
                t_txt = str((r.get("teacher_rollouts") or [""])[0])
                s_txt = str((r.get("student_rollouts") or [""])[0])
                t_ids = tok.encode(t_txt, add_special_tokens=False)
                s_ids = tok.encode(s_txt, add_special_tokens=False)
                t_len, s_len = len(t_ids), len(s_ids)
                t_tr = classify_truncation(t_len, MAX_NEW_TOKENS)
                s_tr = classify_truncation(s_len, MAX_NEW_TOKENS)
                tea_lens.append(t_len)
                stu_lens.append(s_len)
                st_tea_len.append(t_len)
                st_stu_len.append(s_len)
                tea_trunc_flags.append(t_tr)
                stu_trunc_flags.append(s_tr)
                st_tea_t += int(t_tr)
                st_stu_t += int(s_tr)
                tea_ends_eos.append(bool(t_ids and t_ids[-1] == eos_id))
                stu_ends_eos.append(bool(s_ids and s_ids[-1] == eos_id))
                t_strip = t_txt.rstrip()
                s_strip = s_txt.rstrip()
                tea_ends_punct.append(bool(t_strip and t_strip[-1] in ".!?\"')]:`*"))
                stu_ends_punct.append(bool(s_strip and s_strip[-1] in ".!?\"')]:`*"))
                concise_hits.append(bool(_CONCISE_RE.search(str(r.get("active_rubric") or ""))))
            per_seed[str(sd)] = {
                "n": len(rows),
                "tea_mean_tokens": round(mean(st_tea_len), 2),
                "stu_mean_tokens": round(mean(st_stu_len), 2),
                "tea_ge256_pct": round(100.0 * st_tea_t / len(rows), 2),
                "stu_ge256_pct": round(100.0 * st_stu_t / len(rows), 2),
            }

        # Also check E's eval EOS/truncation trajectory across R10..R50
        e_curve_eos: dict[str, float] = {}
        e_curve_trunc_pct: dict[str, float] = {}
        for rnd in (10, 20, 30, 40, 50):
            vals = []
            for sd in SEEDS:
                base = e_root / ds / str(sd)
                ep = (base if rnd == 50 else base / "curve" / str(rnd)) / "eval_summary.json"
                if ep.is_file():
                    vals.append(float(read_json(ep)["metrics"]["eos_stop_rate"]))
            if vals:
                e_curve_eos[f"R{rnd}"] = round(mean(vals), 4)
                e_curve_trunc_pct[f"R{rnd}"] = round(100.0 * (1.0 - mean(vals)), 2)

        n = len(tea_lens)
        all_n += n
        all_tea_trunc += sum(tea_trunc_flags)
        all_stu_trunc += sum(stu_trunc_flags)
        by_stream[ds] = {
            "n": n,
            "tea_mean_tokens": round(mean(tea_lens), 2),
            "stu_mean_tokens": round(mean(stu_lens), 2),
            "tea_minus_stu_tokens": round(mean(tea_lens) - mean(stu_lens), 2),
            "tea_ge256_count": sum(tea_trunc_flags),
            "tea_ge256_pct": round(100.0 * mean(tea_trunc_flags), 2),
            "stu_ge256_count": sum(stu_trunc_flags),
            "stu_ge256_pct": round(100.0 * mean(stu_trunc_flags), 2),
            "tea_ge255_pct": round(100.0 * mean(x >= 255 for x in tea_lens), 2),
            "stu_ge255_pct": round(100.0 * mean(x >= 255 for x in stu_lens), 2),
            "tea_raw_has_eos_pct": round(100.0 * mean(tea_ends_eos), 2),
            "stu_raw_has_eos_pct": round(100.0 * mean(stu_ends_eos), 2),
            "tea_ge256_no_punct_count": sum(
                1 for tr, pu in zip(tea_trunc_flags, tea_ends_punct) if tr and not pu
            ),
            "stu_ge256_no_punct_count": sum(
                1 for tr, pu in zip(stu_trunc_flags, stu_ends_punct) if tr and not pu
            ),
            "rubric_concise_keyword_pct": round(100.0 * mean(concise_hits), 2),
            "per_seed": per_seed,
            "e_curve_eos_stop_rate": e_curve_eos,
            "e_curve_trunc_pct": e_curve_trunc_pct,
        }

    # Verify code-path fact directly on batched_ops.py
    batched_src = Path("Pref-SDPO/pref_sdpo/batched_ops.py").read_text(encoding="utf-8")
    unconditional_eos = "include_eos=True" in batched_src and "resolve_include_eos" not in batched_src

    report = {
        "total_interactions": all_n,
        "total_tea_ge256_count": all_tea_trunc,
        "total_tea_ge256_pct": round(100.0 * all_tea_trunc / all_n, 2) if all_n else 0.0,
        "total_stu_ge256_count": all_stu_trunc,
        "total_stu_ge256_pct": round(100.0 * all_stu_trunc / all_n, 2) if all_n else 0.0,
        "code_audit": {
            "batched_ops_unconditional_include_eos_true": unconditional_eos,
            "note": (
                "batched_ops.py uses resolve_include_eos() so truncated rollouts are masked out from synthetic EOS."
                if not unconditional_eos
                else "batched_ops.py calls align_response(..., include_eos=True) unconditionally for both "
                "student and teacher rollouts; any rollout truncated at 256 tokens receives a synthetic "
                "<|im_end|> token in JSD/KL/CE training loss."
            ),
        },
        "streams": by_stream,
    }
    target = output_path or (ROOT / "d1_eos_audit.json")
    write_json(target, report)
    return report


def _final_rubric(ds: str, seed: int) -> str:
    return str(read_json(D0_ROOT / ds / "pref_sdpo" / f"seed_{seed}" / "train_summary.json")["final_rubric"]).strip()


def _ckpt_path(arm_root: Path, ds: str, seed: int) -> Path:
    return Path(read_json(arm_root / ds / str(seed) / "train_summary.json")["checkpoint_path"]).resolve(strict=True)


def _greedy_generate(model, tokenizer, model_family: str, prompts: list[str], *, max_new_tokens: int, batch_size: int, device: str) -> list[dict[str, Any]]:
    import torch

    require_gpu_guard(device, locked=True, backbone="qwen2_7b", dataset="hs2_creative_concise")
    pad_id = get_pad_token_id(tokenizer)
    eos_id = tokenizer.eos_token_id
    results: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        boundary()
        chunk = prompts[start : start + batch_size]
        rendered = [
            apply_chat_template_safe(
                tokenizer,
                model_family,
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
            )
            for p in chunk
        ]
        # Left-pad for batched greedy generation
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            enc = tokenizer(rendered, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
        finally:
            tokenizer.padding_side = old_side
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]
        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        for i in range(len(chunk)):
            out_ids = gen[i, prompt_len:].tolist()
            eos_stopped = False
            if eos_id is not None and eos_id in out_ids:
                eos_pos = out_ids.index(eos_id)
                out_ids = out_ids[:eos_pos]
                eos_stopped = True
            text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            assert_no_thinking_leak(text, out_ids, tokenizer)
            results.append({"response": text, "eos_stopped": eos_stopped, "num_tokens": len(out_ids)})
    return results


def _d2d3_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for ds in COMPOSITE_STREAMS:
        # D2 (256 tokens): Base, Oracle (diagnostic_only), ProfileTeacher x 3 seeds
        specs.append({"tag": "Base_256", "ds": ds, "seed": 42, "max_new_tokens": 256, "mode": "base", "ckpt": None, "diagnostic_only": False})
        specs.append({"tag": "Oracle_256", "ds": ds, "seed": 42, "max_new_tokens": 256, "mode": "oracle", "ckpt": None, "diagnostic_only": True})
        for sd in SEEDS:
            specs.append({"tag": "ProfileTeacher_256", "ds": ds, "seed": sd, "max_new_tokens": 256, "mode": "profile", "ckpt": None, "diagnostic_only": False})
        # D3 (512 tokens): ProfileTeacher x 3, E x 3, B x 1, A x 1
        for sd in SEEDS:
            specs.append({"tag": "ProfileTeacher_512", "ds": ds, "seed": sd, "max_new_tokens": 512, "mode": "profile", "ckpt": None, "diagnostic_only": False})
            specs.append({"tag": "E_512", "ds": ds, "seed": sd, "max_new_tokens": 512, "mode": "lora", "ckpt": str(_ckpt_path(E_ROOT, ds, sd)), "diagnostic_only": False})
        specs.append({"tag": "B_512", "ds": ds, "seed": 42, "max_new_tokens": 512, "mode": "lora", "ckpt": str(_ckpt_path(B_ROOT, ds, 42)), "diagnostic_only": False})
        specs.append({"tag": "A_512", "ds": ds, "seed": 42, "max_new_tokens": 512, "mode": "lora", "ckpt": str(_ckpt_path(A_ROOT, ds, 42)), "diagnostic_only": False})
    return specs


def run_d2_d3_gpu() -> dict[str, Any]:
    """Run D2 (ceiling @ 256) and D3 (256 vs 512 + 1024 truncated subset) with zero retraining."""
    import torch

    require_gpu_guard("cuda:0", backbone="qwen2_7b", dataset="hs2_creative_concise")
    D2D3_ROOT.mkdir(parents=True, exist_ok=True)
    specs = _d2d3_specs()
    items_by_ds = {ds: load_dev(MANIFEST, ds) for ds in COMPOSITE_STREAMS}

    started = time.monotonic()
    with GpuSlot("cuda:0"):
        require_gpu_guard("cuda:0", locked=True, backbone="qwen2_7b", dataset="hs2_creative_concise")
        tokenizer, model, model_family = ev.load_backbone(staged_weights("qwen2_7b"), device="cuda:0", dtype="bfloat16")
        ev.inject_lora(model, r=8, alpha=16.0, dropout=0.0)
        lora_modules = list(iter_lora_modules(model))
        gpu_base_cache = {name: mod.base_layer.weight.data.detach().clone() for name, mod in lora_modules}

        def _gen_spec(spec: dict[str, Any], subset_items: list[dict[str, Any]] | None = None, out_override: Path | None = None) -> Path:
            ds = spec["ds"]
            out_dir = out_override or (D2D3_ROOT / spec["tag"] / ds / str(spec["seed"]))
            gen_file = out_dir / "generations.jsonl"
            if gen_file.is_file():
                return out_dir
            items = subset_items if subset_items is not None else items_by_ds[ds]
            if not items:
                return out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            if spec["mode"] == "base":
                prompts = [x["query"] for x in items]
            elif spec["mode"] == "oracle":
                guid = PREFERENCE_ATTRIBUTES[ds[4:]]
                prompts = [teacher_user(x["query"], guideline=guid, mode="guideline_induced") for x in items]
            elif spec["mode"] == "profile":
                guid = _final_rubric(ds, spec["seed"])
                prompts = [teacher_user(x["query"], guideline=guid, mode="guideline_induced") for x in items]
            else:
                prompts = [x["query"] for x in items]

            bs = 200 if spec["max_new_tokens"] <= 256 else (100 if spec["max_new_tokens"] <= 512 else 50)
            progress(phase="m1g_gen", output=str(out_dir))
            print(f"[M1g gen] {spec['tag']}/{ds}/s{spec['seed']} n={len(items)} max_tok={spec['max_new_tokens']}", flush=True)
            if spec["ckpt"] is None:
                with disable_lora(model):
                    outs = _greedy_generate(model, tokenizer, model_family, prompts, max_new_tokens=spec["max_new_tokens"], batch_size=bs, device="cuda:0")
            else:
                payload = torch.load(spec["ckpt"], map_location="cpu", weights_only=True)
                state = payload["lora_state_dict"] if isinstance(payload, dict) and "lora_state_dict" in payload else payload
                load_lora_state_dict(model, state)
                with torch.no_grad():
                    for name, mod in lora_modules:
                        orig = gpu_base_cache[name]
                        delta = (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
                        mod.base_layer.weight.data.copy_((orig.float() + delta.to(device=orig.device, dtype=torch.float32)).to(dtype=orig.dtype))
                        mod.merged = True
                try:
                    outs = _greedy_generate(model, tokenizer, model_family, prompts, max_new_tokens=spec["max_new_tokens"], batch_size=bs, device="cuda:0")
                finally:
                    with torch.no_grad():
                        for name, mod in lora_modules:
                            mod.base_layer.weight.data.copy_(gpu_base_cache[name])
                            mod.merged = False
            rows = [
                {
                    "id": x["id"],
                    "query": x["query"],
                    "response": o["response"],
                    "eos_stopped": o["eos_stopped"],
                    "num_tokens": o["num_tokens"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "diagnostic_only": spec["diagnostic_only"],
                }
                for x, o in zip(items, outs)
            ]
            tmp = gen_file.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(gen_file)
            return out_dir

        gen_dirs: list[tuple[dict[str, Any], Path]] = []
        for sp in specs:
            gen_dirs.append((sp, _gen_spec(sp)))

        # D3b: 1024-token diagnostic subset on items still truncated at 512 (seed 42 only)
        for base_tag in ("E_512", "ProfileTeacher_512"):
            for ds in COMPOSITE_STREAMS:
                src_512 = D2D3_ROOT / base_tag / ds / "42" / "generations.jsonl"
                rows_512 = read_jsonl(src_512)
                trunc_ids = {r["id"] for r in rows_512 if not r["eos_stopped"]}
                subset = [x for x in items_by_ds[ds] if x["id"] in trunc_ids][:60]
                if subset:
                    sp_1024 = {
                        "tag": base_tag.replace("_512", "_1024sub"),
                        "ds": ds,
                        "seed": 42,
                        "max_new_tokens": 1024,
                        "mode": "lora" if base_tag == "E_512" else "profile",
                        "ckpt": str(_ckpt_path(E_ROOT, ds, 42)) if base_tag == "E_512" else None,
                        "diagnostic_only": True,
                    }
                    gen_dirs.append((sp_1024, _gen_spec(sp_1024, subset_items=subset)))

        # Load ArmoRM once (co-resident with Qwen2-7B so VRAM stays safely above Guard floor)
        from rm_eval import PersonalizationRMEvaluator, Question, SCORE_FIELD, make_score_rows

        judge = PersonalizationRMEvaluator(
            attribute="creative_concise",
            device="cuda:0",
            rm_batch_size=64,
            model_path=staged_weights(ev.DEFAULT_ARMORM_PATH),
        )
        gpu_base_cache = None
        for sp, out_dir in gen_dirs:
            sum_file = out_dir / "armorm_summary.json"
            gen_file = out_dir / "generations.jsonl"
            if sum_file.is_file() or not gen_file.is_file():
                continue
            boundary()
            rows = read_jsonl(gen_file)
            qs = [Question(r["id"], r["query"]) for r in rows]
            ans = {r["id"]: r["response"] for r in rows}
            judge.attribute = sp["ds"][4:]
            (srows,) = judge.score_groups(make_score_rows(qs, ans))
            vals = [float(r[SCORE_FIELD]) * 100.0 for r in srows]
            for r, v in zip(rows, vals):
                r["armorm_if_100"] = round(v, 4)
            write_json(
                sum_file,
                {
                    "tag": sp["tag"],
                    "dataset": sp["ds"],
                    "seed": sp["seed"],
                    "max_new_tokens": sp["max_new_tokens"],
                    "n": len(rows),
                    "eos_stop_rate": round(mean(float(r["eos_stopped"]) for r in rows), 4),
                    "trunc_pct": round(100.0 * mean(float(not r["eos_stopped"]) for r in rows), 2),
                    "mean_tokens": round(mean(r["num_tokens"] for r in rows), 2),
                    "mean_chars": round(mean(len(r["response"]) for r in rows), 2),
                    "armorm_if_100": round(mean(vals), 4),
                    "scores_100": [round(v, 4) for v in vals],
                },
            )
        del model, judge
        gc.collect()
    print(f"[M1g GPU] finished {len(gen_dirs)} sets in {time.monotonic() - started:.1f}s", flush=True)
    return {"n_sets": len(gen_dirs), "root": str(D2D3_ROOT)}


def run_d2_d3_judge(*, caller: Callable | None = None, max_workers: int = 12) -> dict[str, Any]:
    """Run calibrated 0%-position-bias DeepSeek Pointwise judge on all D2/D3 generated sets."""
    call = caller or de._make_judge_caller(ROOT / "judge_cache", max_attempts=12000)

    all_sets: list[tuple[str, str, int, Path]] = []
    for tag_dir in sorted(p for p in D2D3_ROOT.iterdir() if p.is_dir()):
        for ds in COMPOSITE_STREAMS:
            ds_dir = tag_dir / ds
            if not ds_dir.is_dir():
                continue
            for sd_dir in sorted(ds_dir.iterdir()):
                if (sd_dir / "generations.jsonl").is_file():
                    all_sets.append((tag_dir.name, ds, int(sd_dir.name), sd_dir))

    jobs = []
    for tag, ds, sd, sd_dir in all_sets:
        for idx, r in enumerate(read_jsonl(sd_dir / "generations.jsonl")):
            jobs.append((tag, ds, sd, idx, r))

    def _score_one(job):
        tag, ds, sd, idx, r = job
        body = {"question": r["query"], "preference": PREFERENCE_ATTRIBUTES[ds[4:]], "response": r["response"]}
        res = call(de.POINTWISE_PROMPT, "pw_full", body, de._validate_pointwise, 0)
        return (tag, ds, sd, idx, bool(r["eos_stopped"]), int(r["num_tokens"]), len(r["response"]), res)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        raw = list(pool.map(_score_one, jobs))

    grouped: dict[tuple[str, str], list[tuple[int, bool, int, int, dict[str, Any]]]] = {}
    for tag, ds, sd, _, eos, ntok, nch, res in raw:
        grouped.setdefault((tag, ds), []).append((sd, eos, ntok, nch, res))

    summary: dict[str, dict[str, Any]] = {ds: {} for ds in COMPOSITE_STREAMS}
    for (tag, ds), items in sorted(grouped.items()):
        seeds = sorted({x[0] for x in items})
        arm_vals = [
            read_json(D2D3_ROOT / tag / ds / str(sd) / "armorm_summary.json")["armorm_if_100"]
            for sd in seeds
            if (D2D3_ROOT / tag / ds / str(sd) / "armorm_summary.json").is_file()
        ]
        summary[ds][tag] = {
            "n_seeds": len(seeds),
            "n_items_per_seed": len(items) // len(seeds),
            "eos_stop_rate": round(mean(float(x[1]) for x in items), 4),
            "trunc_pct": round(100.0 * mean(float(not x[1]) for x in items), 2),
            "mean_tokens": round(mean(x[2] for x in items), 1),
            "mean_chars": round(mean(x[3] for x in items), 1),
            "armorm_if_100": round(mean(arm_vals), 3) if arm_vals else None,
            "quality": round(mean(x[4]["quality"] for x in items), 3),
            "style": round(mean(x[4]["style"] for x in items), 3),
            "brevity": round(mean(x[4]["brevity"] for x in items), 3),
            "overall": round(mean(x[4]["overall"] for x in items), 3),
            "jsr4_pct": round(100.0 * mean(int(x[4]["quality"] >= 4 and x[4]["style"] >= 4 and x[4]["brevity"] >= 4) for x in items), 2),
            "jsr_4_3_pct": round(100.0 * mean(int(x[4]["style"] >= 4 and x[4]["brevity"] >= 3) for x in items), 2),
        }

    # Include reused M1f 256-token Pointwise references for A, B, E
    m1f_pw = OUTPUTS / "_m1f_h_blind_and_dev2" / "layer2_blind" / "layer2_report.json"
    refs = read_json(m1f_pw)["pointwise_summary"] if m1f_pw.is_file() else {}
    out = {"judge_model": de.JUDGE_MODEL, "d2_d3_summary": summary, "reused_256_refs": refs}
    write_json(ROOT / "m1g_report.json", out)
    return out


def submit_gpu() -> str:
    return submit_job(
        "qwen2_hs2_m1g",
        [sys.executable, "-B", "-m", "pref_sdpo.m1g", "run-gpu"],
        profile=PROFILE,
        walltime="01:00:00",
        output=ROOT / "job_%j.log",
        snapshot=snapshot(),
    )


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage M1g preference bottleneck diagnosis")
    p.add_argument("action", choices=("eos-audit", "run-gpu", "submit-gpu", "judge-eval"))
    args = p.parse_args(argv)
    if args.action == "eos-audit":
        out = audit_d0_eos()
        print(f"Wrote {ROOT / 'd1_eos_audit.json'}")
        print(
            f"TOTAL ({out['total_interactions']}): tea>=256={out['total_tea_ge256_count']} "
            f"({out['total_tea_ge256_pct']}%), stu>=256={out['total_stu_ge256_count']} "
            f"({out['total_stu_ge256_pct']}%), unconditional_eos={out['code_audit']['batched_ops_unconditional_include_eos_true']}"
        )
        for ds, st in out["streams"].items():
            print(
                f"  {ds:22s}: tea={st['tea_mean_tokens']:6.1f}t ({st['tea_ge256_pct']:5.1f}%>=256, {st['tea_ge255_pct']:5.1f}%>=255) "
                f"| stu={st['stu_mean_tokens']:6.1f}t ({st['stu_ge256_pct']:5.1f}%>=256, {st['stu_ge255_pct']:5.1f}%>=255) "
                f"| rubric_conc={st['rubric_concise_keyword_pct']:5.1f}% | E_trunc={st['e_curve_trunc_pct']}"
            )
    elif args.action == "run-gpu":
        print(run_d2_d3_gpu())
    elif args.action == "submit-gpu":
        print(submit_gpu())
    elif args.action == "judge-eval":
        out = run_d2_d3_judge()
        print(json.dumps(out["d2_d3_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
