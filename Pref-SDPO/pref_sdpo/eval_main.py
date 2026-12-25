"""Unified evaluation, merge_lora_fp32 numerical equivalence check, latency benchmark, and GPU/CPU split."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pref_sdpo.gpu_guard import boundary, home, progress, read, sha, write, require_gpu_guard
from pref_sdpo.gpu_slot import CURRENT, GpuSlot, staged_weights
from pref_sdpo.replay import fingerprint, source_digest
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rm_eval import PersonalizationRMEvaluator, Question, make_score_rows, summarize_scores  # noqa: E402
from pref_sdpo.baselines import is_parametric_method, uses_memory_prompt  # noqa: E402
from pref_sdpo.datasets import (  # noqa: E402
    HELPSTEER2_DATASETS,
    PRELUDE_DATASETS,
    load_helpsteer2_split,
    load_prelude_split,
    normalized_edit_cost,
)
from pref_sdpo.lora import (  # noqa: E402
    inject_lora,
    load_lora_checkpoint,
    merge_lora_fp32,
    verify_merge_lora_fp32_equivalence,
)
from pref_sdpo.templates import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    apply_chat_template_safe,
    as_id_list,
    assert_no_thinking_leak,
    get_pad_token_id,
    load_backbone,
    teacher_user,
)
from pref_sdpo.user_sim import UserSimulatorClient, assert_role_isolation  # noqa: E402

DEFAULT_ARMORM_PATH = "/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1"


@torch.inference_mode()
def _generate_batch(
    model,
    tokenizer,
    model_family: str,
    user_texts: list[str],
    *,
    journal=None,
    batch_size: int = 32,
    max_new_tokens: int = 256,
    release_slot: bool = True,
) -> tuple[list[str], float, int, float, list[bool], list[int]]:
    device = next(model.parameters()).device
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = get_pad_token_id(tokenizer)
    eos_id = tokenizer.eos_token_id
    model.eval()

    responses: list[str] = []
    eos_flags: list[bool] = []
    per_item_prompt_toks: list[int] = []
    stops = 0
    think_leaks = 0
    prompt_toks_total = 0

    try:
        for start in range(0, len(user_texts), batch_size):
            require_gpu_guard(device, locked=True)
            chunk = user_texts[start : start + batch_size]
            boundary()
            part = journal / f"{start}.json" if (journal and len(user_texts) > batch_size) else None
            if part and part.exists():
                old = read(part)
                if old["start"] != start or len(old["answers"]) != len(chunk):
                    raise ValueError("Invalid generation checkpoint")
                responses.extend(old["answers"])
                eos_flags.extend(old["eos"])
                stops += sum(old["eos"])
                think_leaks += old["leaks"]
                per_item_prompt_toks.extend(old["tokens"])
                prompt_toks_total += sum(old["tokens"])
                continue
            progress(phase="generate", batch_start=start)
            leaks_before = think_leaks
            prompts = [
                apply_chat_template_safe(
                    tokenizer,
                    model_family,
                    [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": u},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for u in chunk
            ]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            p_width = encoded["input_ids"].shape[1]
            mask_sums = encoded["attention_mask"].sum(dim=1).tolist()
            for ptok in mask_sums:
                ptok_i = int(ptok)
                per_item_prompt_toks.append(ptok_i)
                prompt_toks_total += ptok_i
            gen = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            gen_slice = gen[:, p_width:]
            if hasattr(tokenizer, "batch_decode"):
                decoded = tokenizer.batch_decode(gen_slice, skip_special_tokens=True)
            else:
                decoded = [tokenizer.decode(s, skip_special_tokens=True) for s in gen_slice]
            for seq, txt_raw in zip(gen_slice, decoded):
                ids = seq.tolist()
                hit_eos = bool(eos_id is not None and eos_id in ids)
                if hit_eos:
                    stops += 1
                eos_flags.append(hit_eos)
                txt = txt_raw.strip()
                if model_family == "qwen3":
                    try:
                        assert_no_thinking_leak(txt, ids, tokenizer)
                    except AssertionError:
                        think_leaks += 1
                responses.append(txt)
            del encoded, gen, seq
            if part:
                if release_slot:
                    slot = CURRENT.get()
                    with slot.cpu_phase("save_batch") if slot else nullcontext():
                        write(part, dict(start=start,answers=responses[start:],eos=eos_flags[start:],
                                         leaks=think_leaks-leaks_before,tokens=per_item_prompt_toks[start:]))
                        progress(batch_checkpoint=str(part.resolve()))
                else:
                    write(part, dict(start=start,answers=responses[start:],eos=eos_flags[start:],
                                     leaks=think_leaks-leaks_before,tokens=per_item_prompt_toks[start:]))
                    progress(batch_checkpoint=str(part.resolve()))
                boundary()
    finally:
        tokenizer.padding_side = prev_side

    n = max(len(user_texts), 1)
    return responses, stops / n, think_leaks, prompt_toks_total / n, eos_flags, per_item_prompt_toks


def run_verify_merge(
    model,
    tokenizer,
    model_family: str,
    queries: list[str],
    *,
    num_prompts: int = 16,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    pad_id = get_pad_token_id(tokenizer)
    require_gpu_guard(device, locked=True)
    input_ids_list: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for q in queries[:num_prompts]:
            prompt_str = apply_chat_template_safe(
                tokenizer,
                model_family,
                [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = as_id_list(tokenizer.encode(prompt_str, add_special_tokens=False))
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            gen = model.generate(
                input_ids=p_t,
                attention_mask=torch.ones_like(p_t),
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            input_ids_list.append(gen)
    return verify_merge_lora_fp32_equivalence(model, input_ids_list, max_abs_tol=0.002)


def resolve_eval_dir(run_dir: Path, eval_tag: str | None = None) -> Path:
    """Return isolated evaluation artifact directory (run_dir when eval_tag is empty)."""
    raw = str(eval_tag or "").strip()
    if not raw:
        return run_dir
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")
    if not clean:
        return run_dir
    name = clean if clean.startswith("eval_") else f"eval_{clean}"
    target = run_dir / name
    target.mkdir(parents=True, exist_ok=True)
    return target


def run_bench_latency(
    model,
    tokenizer,
    model_family: str,
    user_prompts: list[str],
    *,
    warmup: int = 20,
    num_queries: int = 200,
    max_new_tokens: int = 256,
) -> dict[str, float]:
    device = next(model.parameters()).device
    pad_id = get_pad_token_id(tokenizer)
    model.eval()

    require_gpu_guard(device,locked=True)

    def _sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _run_one(u: str, *, measure: bool = False) -> tuple[int, int, float, float]:
        p_str = apply_chat_template_safe(
            tokenizer,
            model_family,
            [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": u}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = as_id_list(tokenizer.encode(p_str, add_special_tokens=False))
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        ttft_ms = 0.0
        if measure:
            _sync()
            t_pf0 = time.perf_counter()
            with torch.no_grad():
                model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=1,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            _sync()
            ttft_ms = (time.perf_counter() - t_pf0) * 1000.0
        _sync()
        t_gen0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        _sync()
        total_ms = (time.perf_counter() - t_gen0) * 1000.0
        n_new = max(0, int(out.shape[1] - inp.shape[1])) if hasattr(out, "shape") else 0
        return len(p_ids), n_new, ttft_ms, total_ms

    pool = [user_prompts[i % len(user_prompts)] for i in range(max(warmup, num_queries))]
    for u in pool[:warmup]:
        _run_one(u, measure=False)
    stats = [_run_one(u, measure=True) for u in pool[:num_queries]]
    n = max(len(stats), 1)
    total_prompt = sum(s[0] for s in stats)
    total_new = sum(s[1] for s in stats)
    total_ttft_ms = sum(s[2] for s in stats)
    total_gen_ms = sum(s[3] for s in stats)
    decode_sec = max((total_gen_ms - total_ttft_ms) / 1000.0, 1e-6)
    total_sec = max(total_gen_ms / 1000.0, 1e-6)
    return {
        "warmup": int(warmup),
        "num_queries": int(num_queries),
        "max_new_tokens": int(max_new_tokens),
        "mean_prompt_tokens": round(total_prompt / n, 2),
        "mean_new_tokens": round(total_new / n, 2),
        "ttft_ms": round(total_ttft_ms / n, 2),
        "ms_per_query": round(total_gen_ms / n, 2),
        "decode_tok_per_s": round(total_new / decode_sec, 2),
        "total_tok_per_s": round(total_new / total_sec, 2),
    }


def _generate_and_save(
    args,
    run_dir: Path,
    train_summary: dict[str, Any],
    *,
    backbone: str,
    dataset: str,
    method: str,
    seed: int,
    shared_model=None,
    shared_items=None,
    premerged: bool = False,
    cached_source_digest: str | None = None,
    ckpt_sha: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_gpu_guard(args.device,locked=True,backbone=backbone,dataset=dataset)
    rubric = str(train_summary.get("final_rubric") or "")
    ckpt_path = args.ckpt or train_summary.get("checkpoint_path")

    tokenizer, model, model_family = shared_model or load_backbone(staged_weights(backbone), device=args.device, dtype=args.dtype)
    parametric = is_parametric_method(method) and ckpt_path and Path(ckpt_path).is_file()
    if is_parametric_method(method) and not parametric:
        raise FileNotFoundError(f"Missing adapter for {method}")
    if parametric and not premerged:
        if shared_model is None:
            inject_lora(model, r=8, alpha=16.0, dropout=0.0)
        load_lora_checkpoint(model, ckpt_path)

    user_id = train_summary.get("user_id")
    if dataset in PRELUDE_DATASETS:
        split = load_prelude_split(dataset, seed, user_id=user_id)
        u_id = user_id or split["user_ids"][0]
        user_id = u_id
        test_items = split["users"][u_id]["test"]
        is_prelude = True
        raw_queries = [x["prompt"] for x in test_items]
    elif dataset in HELPSTEER2_DATASETS:
        if shared_items is not None:
            test_items = shared_items
        elif getattr(args, "dev_manifest", None):
            from pref_sdpo.v4_audit import load_dev
            test_items = load_dev(args.dev_manifest, dataset)
        else:
            test_items = load_helpsteer2_split(dataset, seed)["test"]
        is_prelude = False
        raw_queries = [x["query"] for x in test_items]
    else:
        raise ValueError(f"Unknown dataset={dataset!r}")

    if args.max_eval_samples and args.max_eval_samples > 0:
        test_items = test_items[: args.max_eval_samples]
        raw_queries = raw_queries[: args.max_eval_samples]

    merge_check = None
    if args.verify_merge_fp32 and parametric:
        merge_check = run_verify_merge(model, tokenizer, model_family, raw_queries, num_prompts=16, max_new_tokens=64)

    if parametric and not premerged:
        merge_lora_fp32(model)

    use_mem = uses_memory_prompt(method) or bool(getattr(args, "with_profile", False))
    eval_prompts = [
        teacher_user(q, guideline=rubric) if (use_mem and rubric.strip()) else q
        for q in raw_queries
    ]

    eff_max_new_tokens = (
        int(args.max_new_tokens)
        if args.max_new_tokens is not None
        else int((train_summary.get("config") or {}).get("max_new_tokens") or 256)
    )
    eval_dir = resolve_eval_dir(run_dir, getattr(args, "eval_tag", None))
    extra = {}
    if home():
        digest = cached_source_digest if cached_source_digest is not None else source_digest()
        c_sha = (ckpt_sha if ckpt_sha is not None else sha(Path(ckpt_path))) if parametric else None
        key = fingerprint([digest, train_summary, eval_prompts, args.eval_batch_size,
                           eff_max_new_tokens, args.dtype, c_sha])
        extra["journal"] = eval_dir / ".generation" / key
    if shared_model is not None:
        extra["release_slot"] = False
    responses, eos_rate, think_leaks, mean_prompt_toks, eos_flags, per_item_ptoks = _generate_batch(
        model,
        tokenizer,
        model_family,
        eval_prompts,
        batch_size=args.eval_batch_size,
        max_new_tokens=eff_max_new_tokens,
        **extra,
    )

    latency_info = None
    if args.bench_latency:
        latency_info = run_bench_latency(
            model,
            tokenizer,
            model_family,
            eval_prompts,
            warmup=args.latency_warmup,
            num_queries=args.latency_samples,
            max_new_tokens=eff_max_new_tokens,
        )

    del model, tokenizer
    if shared_model is None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gen_rows: list[dict[str, Any]] = []
    for item, raw_q, eval_p, resp, eos_hit, ptok in zip(
        test_items, raw_queries, eval_prompts, responses, eos_flags, per_item_ptoks
    ):
        row: dict[str, Any] = {
            "id": item["id"],
            "query": raw_q,
            "eval_prompt": eval_p,
            "response": resp,
            "eos_stopped": bool(eos_hit),
            "prompt_tokens": int(ptok),
            "uses_memory_prompt": use_mem,
        }
        if is_prelude:
            row["user_id"] = item["user_id"]
            row["task_kind"] = item["task_kind"]
            row["article"] = item["article"]
            row["user_pref"] = item["user_pref"]
        else:
            row["attribute"] = item["attribute"]
        gen_rows.append(row)

    gen_path = eval_dir / "eval_generations.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in gen_rows]
    gen_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    gen_meta = {
        "backbone": backbone,
        "model_family": model_family,
        "dataset": dataset,
        "user_id": user_id,
        "method": method,
        "seed": seed,
        "eval_tag": str(getattr(args, "eval_tag", "") or ""),
        "with_profile": bool(getattr(args, "with_profile", False)),
        "num_eval": len(gen_rows),
        "uses_memory_prompt": use_mem,
        "max_new_tokens": eff_max_new_tokens,
        "eos_stop_rate": round(eos_rate, 4),
        "think_leak_count": int(think_leaks),
        "mean_prompt_tokens": round(mean_prompt_toks, 2),
        "merge_fp32_check": merge_check,
        "latency": latency_info,
    }
    (eval_dir / "eval_gen_meta.json").write_text(
        json.dumps(gen_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return gen_rows, gen_meta


def _score_prelude_rows(args, run_dir: Path, gen_rows: list[dict[str, Any]]) -> dict[str, Any]:
    assert_role_isolation(args.sim_model, args.judge_model, offline_mock=args.offline_mock_sim)

    api_mode = "offline_mock" if args.offline_mock_sim else "openai_compat"
    sim_model_name = "offline_mock" if args.offline_mock_sim else args.sim_model
    judge_model_name = "offline_mock" if args.offline_mock_sim else args.judge_model
    cache_path = None if args.cache_dir else (run_dir / "eval_sim_cache.json")

    edit_sim = UserSimulatorClient(
        api_mode=api_mode,
        model=sim_model_name,
        cache_dir=args.cache_dir,
        cache_path=cache_path,
    )
    pref_judge = UserSimulatorClient(
        api_mode=api_mode,
        model=judge_model_name,
        cache_dir=args.cache_dir,
        cache_path=cache_path,
    )

    def _score_one(row: dict[str, Any]) -> tuple[float, int]:
        resp = str(row["response"])
        ed = edit_sim.simulate_prelude_edit(row["task_kind"], row["article"], resp, row["user_pref"])
        cost = 0.0 if ed["accepted"] else normalized_edit_cost(resp, ed["edited"])
        acc = 1 if pref_judge.judge_prelude_resolution(row["task_kind"], row["article"], resp, row["user_pref"]) else 0
        return cost, acc

    workers = max(1, int(args.score_workers))
    if workers > 1 and len(gen_rows) > 1 and not args.offline_mock_sim:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_score_one, gen_rows))
    else:
        results = [_score_one(r) for r in gen_rows]

    costs = [r[0] for r in results]
    acc_hits = sum(r[1] for r in results)
    n = max(len(gen_rows), 1)
    item_rows = [
        {
            "id": str(row["id"]),
            "user_id": str(row.get("user_id") or ""),
            "edit_cost": round(float(c), 4),
            "pref_acc": 100.0 * float(a),
        }
        for row, (c, a) in zip(gen_rows, results)
    ]
    (run_dir / "eval_item_scores.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in item_rows) + ("\n" if item_rows else ""),
        encoding="utf-8",
    )
    return {
        "edit_cost": round(sum(costs) / n, 2),
        "pref_acc": round(100.0 * acc_hits / n, 2),
        "sim_model": sim_model_name,
        "judge_model": judge_model_name,
        "sim_api_calls": edit_sim.external_api_calls,
        "judge_api_calls": pref_judge.external_api_calls,
        "external_api_calls": edit_sim.external_api_calls + pref_judge.external_api_calls,
        "cache_hits": edit_sim.cache_hits + pref_judge.cache_hits,
        "sim_parse_failures": edit_sim.parse_failures,
        "judge_parse_failures": pref_judge.parse_failures,
    }


def evaluate_run(args, *, shared_judge=None) -> dict[str, Any]:
    if args.gen_only and args.score_only:
        raise ValueError("Cannot specify both --gen_only and --score_only")

    run_dir = Path(args.run_dir)
    eval_dir = resolve_eval_dir(run_dir, getattr(args, "eval_tag", None))
    train_summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    backbone = args.backbone or train_summary["backbone"]
    dataset = args.dataset or train_summary["dataset"]
    method = args.method or train_summary["method"]
    seed = int(args.seed if args.seed is not None else train_summary["seed"])
    is_prelude = dataset in PRELUDE_DATASETS

    if not (is_prelude and args.score_only):
        require_gpu_guard(args.device,locked=True,backbone=backbone,dataset=dataset)
    if is_prelude and not args.gen_only and home() and not args.offline_mock_sim:
        raise RuntimeError("External scoring requires a separate CPU job")
    if args.score_only:
        gen_path = eval_dir / "eval_generations.jsonl"
        meta_path = eval_dir / "eval_gen_meta.json"
        if not gen_path.is_file():
            raise FileNotFoundError(f"--score_only requires {gen_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"--score_only requires {meta_path}")
        with gen_path.open(encoding="utf-8") as handle:
            gen_rows = [json.loads(line) for line in handle if line.strip()]
        gen_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        gen_rows, gen_meta = _generate_and_save(
            args,
            run_dir,
            train_summary,
            backbone=backbone,
            dataset=dataset,
            method=method,
            seed=seed,
        )
        if args.gen_only:
            print(f"[eval_main] Generated {len(gen_rows)} items to {eval_dir / 'eval_generations.jsonl'}", flush=True)
            return gen_meta

    metrics: dict[str, Any] = {
        "eos_stop_rate": gen_meta["eos_stop_rate"],
        "think_leak_count": gen_meta["think_leak_count"],
        "mean_prompt_tokens": gen_meta["mean_prompt_tokens"],
    }

    if is_prelude:
        metrics.update(_score_prelude_rows(args, eval_dir, gen_rows))
    else:
        require_gpu_guard(args.device, locked=True, backbone=backbone, dataset=dataset)
        attr = dataset[len("hs2_") :] if dataset in HELPSTEER2_DATASETS else str(gen_rows[0]["attribute"])
        evaluator = shared_judge or PersonalizationRMEvaluator(
            attribute=attr,
            device=args.device,
            rm_batch_size=args.rm_batch_size,
            model_path=staged_weights(args.armorm_path),
        )
        if shared_judge is not None and shared_judge.attribute != attr:
            raise ValueError("Cannot share a judge across attributes")
        qs = [Question(r["id"], r["query"]) for r in gen_rows]
        ans = {r["id"]: r["response"] for r in gen_rows}
        rows = make_score_rows(qs, ans)
        if home():
            key = fingerprint([sha(eval_dir/"eval_generations.jsonl"), attr, str(args.armorm_path),
                               args.rm_batch_size,source_digest()])
            from unittest.mock import patch
            original = evaluator.batch_score
            def cached_batch(messages):
                require_gpu_guard(args.device, locked=True)
                boundary()
                part = eval_dir / ".score" / key / (fingerprint(messages)+".json")
                if not part.exists():
                    progress(phase="score")
                    scores = original(messages)
                    if len(scores) != len(messages):
                        raise ValueError("Incomplete RM batch")
                    slot = CURRENT.get() if shared_judge is None else None
                    with slot.cpu_phase("save_scores") if slot else nullcontext():
                        write(part,scores)
                        progress(batch_checkpoint=str(part.resolve()))
                return read(part)
            with patch.object(evaluator, "batch_score", cached_batch):
                (srows,) = evaluator.score_groups(rows)
        else:
            (srows,) = evaluator.score_groups(rows)
        mean_if = float(summarize_scores(srows)["mean"])
        metrics["armorm_if_100"] = round(100.0 * mean_if, 2)
        metrics["armorm_if_raw"] = round(mean_if, 4)
        metrics["external_api_calls"] = 0
        item_rows = [
            {
                "id": str(r.get("question_id", g["id"])),
                "armorm_if_100": round(100.0 * float(r["armorm_instruction_following"]), 4),
            }
            for g, r in zip(gen_rows, srows)
        ]
        (eval_dir / "eval_item_scores.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in item_rows) + ("\n" if item_rows else ""),
            encoding="utf-8",
        )
        del evaluator
        if shared_judge is None:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out = {
        "backbone": gen_meta["backbone"],
        "model_family": gen_meta["model_family"],
        "dataset": gen_meta["dataset"],
        "user_id": gen_meta.get("user_id"),
        "method": gen_meta["method"],
        "seed": int(gen_meta["seed"]),
        "eval_tag": str(gen_meta.get("eval_tag") or ""),
        "with_profile": bool(gen_meta.get("with_profile", False)),
        "num_eval": len(gen_rows),
        "uses_memory_prompt": bool(gen_meta["uses_memory_prompt"]),
        "metrics": metrics,
        "merge_fp32_check": gen_meta.get("merge_fp32_check"),
        "latency": gen_meta.get("latency"),
    }
    out_path = Path(args.output_path) if args.output_path else (eval_dir / "eval_summary.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eval_main] Saved {out_path}: metrics={metrics}", flush=True)
    return out


def merge_pointwise_scores(
    eval_dir: str | Path,
    pointwise_rows: list[dict[str, Any]],
    *,
    strict_ids: bool = True,
) -> dict[str, Any]:
    """Merge per-item DeepSeek Pointwise judge rows (style/brevity/quality/overall) into eval_item_scores.jsonl & eval_summary.json.

    Uses the exact M1f/M1g historical definitions:
    - JSR>=4  := 1[quality >= 4 and style >= 4 and brevity >= 4] * 100
    - JSR(4,3) := 1[style >= 4 and brevity >= 3] * 100
    """
    target = Path(eval_dir)
    item_path = target / "eval_item_scores.jsonl"
    summary_path = target / "eval_summary.json"

    existing_file = item_path.is_file()
    by_id: dict[str, dict[str, Any]] = {}
    if existing_file:
        with item_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    rk = str(row["id"])
                    if rk in by_id:
                        raise ValueError(f"Duplicate id {rk!r} in {item_path}")
                    by_id[rk] = row

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    parsed_rows: list[tuple[str, dict[str, Any]]] = []

    for p_row in pointwise_rows:
        qid = str(p_row.get("id") or p_row.get("question_id") or "")
        if not qid:
            raise ValueError("Pointwise row missing 'id'/'question_id'")
        if qid in seen_ids:
            dup_ids.append(qid)
            continue
        seen_ids.add(qid)
        parsed_rows.append((qid, p_row))

    if dup_ids:
        raise ValueError(f"Duplicate Pointwise IDs detected (n={len(dup_ids)}): {sorted(set(dup_ids))[:5]}")

    if strict_ids and existing_file:
        existing_ids = set(by_id)
        missing_ids = sorted(existing_ids - seen_ids)
        extra_ids = sorted(seen_ids - existing_ids)
        if missing_ids or extra_ids:
            raise ValueError(
                f"Pointwise ID mismatch against {item_path}: "
                f"missing={len(missing_ids)} ({missing_ids[:3]}), extra={len(extra_ids)} ({extra_ids[:3]})"
            )

    jsr4_vals: list[float] = []
    jsr43_vals: list[float] = []
    qual_vals: list[float] = []
    style_vals: list[float] = []
    brev_vals: list[float] = []
    overall_vals: list[float] = []

    for qid, p_row in parsed_rows:
        style = p_row.get("style")
        brev = p_row.get("brevity")
        qual = p_row.get("quality")
        overall = p_row.get("overall")

        calc_jsr4: float | None = None
        if qual is not None and style is not None and brev is not None:
            calc_jsr4 = 100.0 if (float(qual) >= 4.0 and float(style) >= 4.0 and float(brev) >= 4.0) else 0.0
        calc_jsr43: float | None = None
        if style is not None and brev is not None:
            calc_jsr43 = 100.0 if (float(style) >= 4.0 and float(brev) >= 3.0) else 0.0

        jsr4 = p_row.get("jsr_ge4")
        if jsr4 is not None and calc_jsr4 is not None and abs(float(jsr4) - calc_jsr4) > 1e-6:
            raise ValueError(
                f"Inconsistent precomputed jsr_ge4={jsr4} for id={qid!r}; "
                f"expected {calc_jsr4} from (quality={qual}, style={style}, brevity={brev})"
            )
        if jsr4 is None:
            jsr4 = calc_jsr4

        jsr43 = p_row.get("jsr_4_3")
        if jsr43 is not None and calc_jsr43 is not None and abs(float(jsr43) - calc_jsr43) > 1e-6:
            raise ValueError(
                f"Inconsistent precomputed jsr_4_3={jsr43} for id={qid!r}; "
                f"expected {calc_jsr43} from (style={style}, brevity={brev})"
            )
        if jsr43 is None:
            jsr43 = calc_jsr43

        rec = by_id.setdefault(qid, {"id": qid})
        if jsr4 is not None:
            rec["jsr_ge4"] = round(float(jsr4), 4)
            jsr4_vals.append(float(jsr4))
        if jsr43 is not None:
            rec["jsr_4_3"] = round(float(jsr43), 4)
            jsr43_vals.append(float(jsr43))
        if qual is not None:
            rec["quality"] = round(float(qual), 4)
            qual_vals.append(float(qual))
        if style is not None:
            rec["style"] = round(float(style), 4)
            style_vals.append(float(style))
        if brev is not None:
            rec["brevity"] = round(float(brev), 4)
            brev_vals.append(float(brev))
        if overall is not None:
            rec["overall"] = round(float(overall), 4)
            overall_vals.append(float(overall))

    ordered_rows = [by_id[k] for k in sorted(by_id)]
    item_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_rows) + ("\n" if ordered_rows else ""),
        encoding="utf-8",
    )

    agg: dict[str, Any] = {}
    if jsr4_vals:
        agg["jsr_ge4"] = round(sum(jsr4_vals) / len(jsr4_vals), 2)
    if jsr43_vals:
        agg["jsr_4_3"] = round(sum(jsr43_vals) / len(jsr43_vals), 2)
    if qual_vals:
        agg["quality"] = round(sum(qual_vals) / len(qual_vals), 4)
    if style_vals:
        agg["style"] = round(sum(style_vals) / len(style_vals), 4)
    if brev_vals:
        agg["brevity"] = round(sum(brev_vals) / len(brev_vals), 4)
    if overall_vals:
        agg["overall"] = round(sum(overall_vals) / len(overall_vals), 4)

    if summary_path.is_file():
        summ = json.loads(summary_path.read_text(encoding="utf-8"))
        summ.setdefault("metrics", {}).update(agg)
        summary_path.write_text(json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summ
    return {"metrics": agg, "num_items": len(ordered_rows)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pref-SDPO unified evaluation")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--backbone", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--method", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--dev_manifest")
    p.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--rm_batch_size", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=0)
    p.add_argument("--eval_tag", default=None, help="Isolate eval outputs under run_dir/eval_<tag>/ (e.g. budget_512)")
    p.add_argument("--with_profile", action="store_true", help="Inject final_rubric at eval time (e.g. Pref-SDPO + Profile)")
    p.add_argument("--verify_merge_fp32", action="store_true")
    p.add_argument("--bench_latency", action="store_true")
    p.add_argument("--latency_warmup", type=int, default=20)
    p.add_argument("--latency_samples", type=int, default=200)
    p.add_argument("--offline_mock_sim", action="store_true")
    p.add_argument("--sim_model", default="offline_mock")
    p.add_argument("--judge_model", default="offline_mock")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--gen_only", action="store_true")
    p.add_argument("--score_only", action="store_true")
    p.add_argument("--score_workers", type=int, default=8)
    p.add_argument("--merge_pointwise", default=None, help="CPU-only: merge DeepSeek Pointwise JSONL into eval_item_scores.jsonl & eval_summary.json")
    p.add_argument("--output_path", default=None)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.merge_pointwise:
        eval_dir = resolve_eval_dir(Path(args.run_dir), getattr(args, "eval_tag", None))
        with Path(args.merge_pointwise).open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        res = merge_pointwise_scores(eval_dir, rows)
        print(f"[eval_main] Merged {len(rows)} pointwise rows into {eval_dir}: {res.get('metrics')}", flush=True)
        return
    boundary()
    progress(phase="evaluation", output=str(Path(args.run_dir).resolve()))
    with GpuSlot(args.device) if home() and not args.device.startswith("cpu") else nullcontext():
        evaluate_run(args)


if __name__ == "__main__":
    main()
