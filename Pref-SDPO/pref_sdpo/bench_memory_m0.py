"""Stage M0 0-API memory architecture bake-off: Opt-A vs Opt-B vs Legacy controls on S1/S4A/S3."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

# Allow read-only import of rm_eval from PLLM-TTA root when PYTHONPATH includes it
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rm_eval import PersonalizationRMEvaluator, load_questions, make_score_rows, summarize_scores  # noqa: E402
from pref_sdpo.compiler import DistillabilityCompiler  # noqa: E402
from pref_sdpo.memory import LocalTextEmbedder, MEMORY_BACKENDS, create_memory  # noqa: E402
from pref_sdpo.templates import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    apply_chat_template_safe,
    get_pad_token_id,
    load_backbone,
    teacher_user,
)

DEFAULT_MODEL_PATH = "/data/zhujiajun/LLM/Qwen2-7B-Instruct"
DEFAULT_EMBEDDER_PATH = "/data/zhujiajun/LLM/Qwen3-Embedding-0.6B"
DEFAULT_ARMORM_PATH = "/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1"
DEFAULT_VAL_QUERIES = str(_REPO_ROOT / "data/helpsteer2/helpsteer2_val_queries.json")

S1_STREAMS = (
    ("creative", str(_REPO_ROOT / "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl"), []),
    ("concise", str(_REPO_ROOT / "outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl"), []),
    ("formal_concise", str(_REPO_ROOT / "outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl"), ["formal", "concise"]),
)

S4A_CASES = (
    ("concise_seed42", "concise", [], str(_REPO_ROOT / "outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl"), False),
    ("concise_seed456", "concise", [], str(_REPO_ROOT / "outputs/phase1b_online/concise_seed456/sdpo_hybrid/interactions.jsonl"), False),
    ("sparse_nlf_fixed", "concise", [], str(_REPO_ROOT / "outputs/phase2_stage1/stage2_1a/sparse_nlf_fixed/concise_seed42/interactions.jsonl"), True),
    ("formal_concise", "formal_concise", ["formal", "concise"], str(_REPO_ROOT / "outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl"), False),
)

S3_STREAM_CANDIDATES = (
    str(_REPO_ROOT / "outputs/phase2_stage2/s3_partial_shift/fixed_anchor/interactions.jsonl"),
    str(_REPO_ROOT / "outputs/phase2_stage2/s3_partial_shift/dual_store/interactions.jsonl"),
)

LEGACY_STAGE2_2_S4A_ANCHOR_MEAN = 0.7200
LEGACY_STAGE2_2_S4A_DUAL_MEAN = 0.6696


def _load_interactions(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Interaction log not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@torch.inference_mode()
def _generate_icl_responses(
    model,
    tokenizer,
    model_family: str,
    questions,
    rubric: str,
    *,
    batch_size: int = 64,
    max_new_tokens: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    device = next(model.parameters()).device
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = get_pad_token_id(tokenizer)
    eos_id = tokenizer.eos_token_id
    was_training = model.training
    model.eval()

    rows: list[dict[str, Any]] = []
    stops = 0
    total_words = 0

    try:
        for start in range(0, len(questions), batch_size):
            chunk = questions[start : start + batch_size]
            prompts = []
            for q in chunk:
                user_content = teacher_user(q.query, guideline=rubric) if rubric.strip() else q.query
                prompts.append(
                    apply_chat_template_safe(
                        tokenizer,
                        model_family,
                        [
                            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                            {"role": "user", "content": user_content},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            p_width = encoded["input_ids"].shape[1]
            gen = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            for q, seq in zip(chunk, gen[:, p_width:]):
                ids = seq.tolist()
                if eos_id is not None and eos_id in ids:
                    stops += 1
                txt = tokenizer.decode(seq, skip_special_tokens=True).strip()
                total_words += len(txt.split())
                rows.append({"question_id": q.question_id, "query": q.query, "response": txt})
    finally:
        tokenizer.padding_side = prev_side
        if was_training:
            model.train()

    n = max(len(questions), 1)
    return rows, {"eos_stop_rate": stops / n, "mean_words": total_words / n}


def _score_rubrics_armorm(
    model,
    tokenizer,
    model_family: str,
    rubrics: dict[str, str],
    *,
    attribute: str,
    extra_attributes: list[str],
    questions,
    device: str,
    armorm_path: str,
    batch_size: int = 64,
    rm_batch_size: int = 128,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    responses_by_name: dict[str, list[dict[str, Any]]] = {}
    health_by_name: dict[str, dict[str, float]] = {}

    for name, rubric in rubrics.items():
        gen_rows, health = _generate_icl_responses(
            model,
            tokenizer,
            model_family,
            questions,
            rubric,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
        responses_by_name[name] = gen_rows
        health_by_name[name] = health

    from pref_sdpo.gpu_guard import require_gpu_guard
    require_gpu_guard(device,locked=True)
    evaluator = PersonalizationRMEvaluator(
        attribute=attribute,
        device=device,
        rm_batch_size=rm_batch_size,
        model_path=armorm_path,
    )
    names = list(rubrics.keys())
    groups = [
        make_score_rows(questions, {r["question_id"]: r["response"] for r in responses_by_name[n]})
        for n in names
    ]
    primary_scored = evaluator.score_groups(*groups)
    out: dict[str, Any] = {}
    for n, srows in zip(names, primary_scored):
        out[n] = {
            "mean": float(summarize_scores(srows)["mean"]),
            "eos_stop_rate": float(health_by_name[n]["eos_stop_rate"]),
            "mean_words": float(health_by_name[n]["mean_words"]),
            "extra_armorm": {},
        }

    for ex_attr in extra_attributes:
        evaluator.attribute = ex_attr
        ex_scored = evaluator.score_groups(*groups)
        for n, srows in zip(names, ex_scored):
            out[n]["extra_armorm"][ex_attr] = float(summarize_scores(srows)["mean"])

    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _replay_stream(
    rows: list[dict[str, Any]],
    *,
    backend: str,
    model,
    tokenizer,
    model_family: str,
    embedder: LocalTextEmbedder,
    compiler: DistillabilityCompiler,
    sparse_mode: bool = False,
    eval_rounds: tuple[int, ...] = (50, 65, 80, 100),
) -> dict[str, Any]:
    mem = create_memory(
        backend,
        ltm_promote_count=2 if sparse_mode else 3,
    )
    probe_buffer: list[dict[str, Any]] = []
    rubrics_by_round: dict[int, str] = {}
    compile_events: list[dict[str, Any]] = []
    schedule_rounds = {5, 20, 50, 65, 80, 100}
    sparse_counts = {3, 6, 10, 16, 25}
    comment_count = 0
    last_compiled_comment_count = 0
    eval_set = set(eval_rounds)

    for row in rows:
        r_idx = int(row["round"])
        query = str(row["query"])
        comment = str(row.get("critique_comment") or "").strip()
        obs = None
        if comment:
            comment_count += 1
            obs = mem.ingest_feedback(
                r_idx,
                query,
                comment,
                feedback_type="critique",
                model=model,
                tokenizer=tokenizer,
                model_family=model_family,
                embedder=embedder,
            )
        sr = row.get("student_rollouts") or []
        lbl = row.get("label")
        win_txt = sr[lbl] if (lbl in (0, 1) and len(sr) == 2) else ""
        lose_txt = sr[1 - lbl] if (lbl in (0, 1) and len(sr) == 2) else ""
        probe_buffer.append(
            {
                "round": r_idx,
                "query": query,
                "student_rollouts": sr,
                "win_text": win_txt,
                "lose_text": lose_txt,
                "critique_comment": comment,
            }
        )

        should_compile = False
        if obs and obs.get("shift_detected"):
            should_compile = True
        elif mem.ltm_dirty:
            should_compile = True
        elif sparse_mode and comment_count in sparse_counts and comment_count > last_compiled_comment_count:
            should_compile = True
        elif (not sparse_mode) and r_idx in schedule_rounds and mem.pending_count > 0:
            should_compile = True
        elif r_idx == int(rows[-1]["round"]) and (mem.pending_count > 0 or not mem.current_rubric):
            should_compile = True

        if should_compile and (mem.all_comments or mem.ltm or mem.stm):
            res = compiler.compile(
                model,
                tokenizer,
                embedder,
                mem,
                probe_buffer,
                model_family=model_family,
            )
            mem.current_rubric = res.rubric_text
            mem.ltm_dirty = False
            mem.pending_count = 0
            last_compiled_comment_count = comment_count
            ev = {
                "round": r_idx,
                "m_adv": res.m_adv,
                "m_ent": res.m_ent,
                "m_ctrl": res.m_ctrl,
                "c_sem_mean": res.c_sem_mean,
                "c_sem_min": res.c_sem_min,
                "c_dist": res.c_dist,
                "eos_rate": res.teacher_eos_rate,
                "did_rewrite": res.did_rewrite,
                "passed_gates": res.passed_gates,
                "failed_gates": res.failed_gates,
                "rubric": res.rubric_text,
            }
            compile_events.append(ev)
            mem.compile_history.append(ev)

        if r_idx in eval_set:
            rubrics_by_round[r_idx] = mem.current_rubric

    return {
        "backend": backend,
        "final_rubric": mem.current_rubric,
        "rubrics_by_round": rubrics_by_round,
        "false_shift_triggers": len(mem.shift_events),
        "shift_events": list(mem.shift_events),
        "eviction_events": list(mem.eviction_events),
        "ltm_rules": [item["text"] for item in mem.ltm],
        "ltm_evidence": [item.get("evidence_phrases", []) for item in mem.ltm],
        "compile_events": compile_events,
    }


def _evaluate_decision(results: dict[str, Any], arms: list[str]) -> dict[str, Any]:
    """Apply Stage M0.3 Go/No-Go gates and Opt-A vs Opt-B locking rules."""
    s1 = results.get("s1", {})
    s4a = results.get("s4a", {})
    s3 = results.get("s3", {})

    arm_reports: dict[str, Any] = {}
    for arm in arms:
        # Gate 1: S1 static zero false shifts & zero safety noise leak
        s1_ifs = []
        s1_shifts = 0
        s1_leaks = False
        for attr in ("creative", "concise", "formal_concise"):
            ad = s1.get(attr, {})
            m = ad.get("arms", {}).get(arm, {})
            ev = ad.get("icl_eval", {}).get(f"{arm}_r100", {})
            s1_shifts += int(m.get("false_shift_triggers", 0))
            s1_leaks = s1_leaks or bool(m.get("noise_safety_leak", False))
            if "mean" in ev:
                s1_ifs.append(float(ev["mean"]))
        gate1 = (s1_shifts == 0) and (not s1_leaks) and (len(s1_ifs) == 3)
        s1_mean = sum(s1_ifs) / len(s1_ifs) if s1_ifs else 0.0

        # Gate 2: S3 R80 and R100 formal IF >= 0.70 and mean_words >= 80
        s3_eval = s3.get("icl_eval", {})
        r80 = s3_eval.get(f"{arm}_r080", {})
        r100 = s3_eval.get(f"{arm}_r100", {})
        r80_formal = float((r80.get("extra_armorm") or {}).get("formal", 0.0))
        r100_formal = float((r100.get("extra_armorm") or {}).get("formal", 0.0))
        r80_words = float(r80.get("mean_words", 0.0))
        r100_words = float(r100.get("mean_words", 0.0))
        r80_fc = float(r80.get("mean", 0.0))
        r100_fc = float(r100.get("mean", 0.0))
        gate2 = (r80_formal >= 0.70 and r100_formal >= 0.70 and r80_words >= 80.0 and r100_words >= 80.0)
        s3_fc_mean = 0.5 * (r80_fc + r100_fc)

        # Gate 3: S4A 4-case mean IF clearly > on-benchmark legacy_dual_store & base_zeroshot, no EOS < 0.05 failure
        s4a_ifs = []
        legacy_s4a_ifs = []
        base_s4a_ifs = []
        eos_456 = 0.0
        eos_sparse = 0.0
        for cname, _, _, _, _ in S4A_CASES:
            cd = s4a.get(cname, {})
            ev = cd.get("icl_eval", {}).get(arm, {})
            leg_ev = cd.get("icl_eval", {}).get("legacy_dual_store", {})
            base_ev = cd.get("icl_eval", {}).get("base_zeroshot", {})
            if "mean" in ev:
                s4a_ifs.append(float(ev["mean"]))
            if "mean" in leg_ev:
                legacy_s4a_ifs.append(float(leg_ev["mean"]))
            if "mean" in base_ev:
                base_s4a_ifs.append(float(base_ev["mean"]))
            if cname == "concise_seed456":
                eos_456 = float(ev.get("eos_stop_rate", 0.0))
            if cname == "sparse_nlf_fixed":
                eos_sparse = float(ev.get("eos_stop_rate", 0.0))
        s4a_mean = sum(s4a_ifs) / len(s4a_ifs) if s4a_ifs else 0.0
        legacy_s4a_mean = sum(legacy_s4a_ifs) / len(legacy_s4a_ifs) if legacy_s4a_ifs else LEGACY_STAGE2_2_S4A_DUAL_MEAN
        base_s4a_mean = sum(base_s4a_ifs) / len(base_s4a_ifs) if base_s4a_ifs else 0.0
        s4a_fc = float((s4a.get("formal_concise", {}).get("icl_eval", {}).get(arm, {})).get("mean", 0.0))
        gate3 = (
            len(s4a_ifs) == 4
            and s4a_mean >= legacy_s4a_mean + 0.04
            and s4a_mean >= base_s4a_mean + 0.05
            and eos_456 >= 0.05
            and eos_sparse >= 0.05
        )

        macro = (s1_mean + s4a_mean + s3_fc_mean) / 3.0
        arm_reports[arm] = {
            "gate1_s1_clean": gate1,
            "s1_false_shifts": s1_shifts,
            "s1_noise_leak": s1_leaks,
            "s1_mean_if": round(s1_mean, 4),
            "gate2_s3_stable": gate2,
            "s3_r80_formal": round(r80_formal, 4),
            "s3_r100_formal": round(r100_formal, 4),
            "s3_r80_words": round(r80_words, 1),
            "s3_r100_words": round(r100_words, 1),
            "s3_r80_r100_fc_mean": round(s3_fc_mean, 4),
            "gate3_s4a_fixed": gate3,
            "s4a_mean_if": round(s4a_mean, 4),
            "s4a_formal_concise_if": round(s4a_fc, 4),
            "s4a_eos_seed456": round(eos_456, 3),
            "s4a_eos_sparse": round(eos_sparse, 3),
            "all_gates_passed": bool(gate1 and gate2 and gate3),
            "macro_score": round(macro, 4),
        }

    opt_a = arm_reports.get("evidence_dual_store", {})
    opt_b = arm_reports.get("anti_drift_m3_shift", {})
    a_ok = bool(opt_a.get("all_gates_passed"))
    b_ok = bool(opt_b.get("all_gates_passed"))

    winner = None
    reason = ""
    if a_ok and not b_ok:
        winner = "evidence_dual_store"
        reason = "Only Option A (evidence_dual_store) passed all three M0.3 hard gates."
    elif b_ok and not a_ok:
        winner = "anti_drift_m3_shift"
        reason = "Only Option B (anti_drift_m3_shift) passed all three M0.3 hard gates."
    elif a_ok and b_ok:
        diff = opt_b["macro_score"] - opt_a["macro_score"]
        if abs(diff) <= 0.005:
            winner = "evidence_dual_store"
            reason = (
                f"Both passed all gates with macro gap {diff:+.4f} within ±0.005; "
                "defaulting to Option A (evidence_dual_store) per tie-break rule."
            )
        elif diff > 0.010 or (
            opt_b["s4a_mean_if"] > opt_a["s4a_mean_if"] + 0.005
            and opt_b["s4a_formal_concise_if"] > opt_a["s4a_formal_concise_if"] + 0.005
        ):
            winner = "anti_drift_m3_shift"
            reason = f"Option B leads macro score by {diff:+.4f} and/or excels on S4A + formal_concise."
        elif diff > 0:
            winner = "anti_drift_m3_shift"
            reason = f"Option B leads macro score by {diff:+.4f} (> 0.005)."
        else:
            winner = "evidence_dual_store"
            reason = f"Option A leads macro score by {-diff:+.4f}."
    else:
        winner = "NO_GO"
        reason = "Neither Option A nor Option B passed all three M0.3 hard gates; stop and diagnose."

    return {
        "arm_reports": arm_reports,
        "winner": winner,
        "reason": reason,
    }


def _render_markdown(results: dict[str, Any], decision: dict[str, Any]) -> str:
    lines = ["# Stage M0.3 0-API Memory Architecture Bake-off Report", ""]
    lines.append(f"- **Locked Decision**: `{decision['winner']}`")
    lines.append(f"- **Rationale**: {decision['reason']}")
    lines.append("")

    lines.append("## 1. Gate & Macro Summary")
    lines.append("")
    lines.append("| Arm | G1 S1 Clean | S1 Mean IF | G2 S3 Stable | S3 R80/R100 Formal (Words) | S3 FC Mean | G3 S4A Fixed | S4A Mean IF | Macro | All Pass |")
    lines.append("|---|:---:|---:|:---:|---|---:|:---:|---:|---:|:---:|")
    for arm, rep in decision["arm_reports"].items():
        lines.append(
            f"| `{arm}` | {'PASS' if rep['gate1_s1_clean'] else 'FAIL'} (sh={rep['s1_false_shifts']}, leak={rep['s1_noise_leak']}) | "
            f"{rep['s1_mean_if']:.4f} | {'PASS' if rep['gate2_s3_stable'] else 'FAIL'} | "
            f"{rep['s3_r80_formal']:.4f}/{rep['s3_r100_formal']:.4f} ({rep['s3_r80_words']:.0f}/{rep['s3_r100_words']:.0f}) | "
            f"{rep['s3_r80_r100_fc_mean']:.4f} | {'PASS' if rep['gate3_s4a_fixed'] else 'FAIL'} | "
            f"{rep['s4a_mean_if']:.4f} | {rep['macro_score']:.4f} | **{'PASS' if rep['all_gates_passed'] else 'FAIL'}** |"
        )
    lines.append("")

    if results.get("s1"):
        lines.append("## 2. S1 Static Streams")
        lines.append("| Stream | Arm | False Shifts | Noise Leak | R100 IF | R100 EOS | Words |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for attr, ad in results["s1"].items():
            for arm, m in ad.get("arms", {}).items():
                ev = ad.get("icl_eval", {}).get(f"{arm}_r100", {})
                lines.append(
                    f"| {attr} | {arm} | {m['false_shift_triggers']} | {m['noise_safety_leak']} | "
                    f"{ev.get('mean', 0.0):.4f} | {ev.get('eos_stop_rate', 0.0):.3f} | {ev.get('mean_words', 0.0):.1f} |"
                )
        lines.append("")

    if results.get("s4a"):
        lines.append("## 3. S4A Closed-Loop Compile Cases")
        lines.append("| Case | Arm | IF | EOS | Words |")
        lines.append("|---|---|---:|---:|---:|")
        for cname, cd in results["s4a"].items():
            for arm, ev in cd.get("icl_eval", {}).items():
                if arm == "base_zeroshot":
                    continue
                lines.append(
                    f"| {cname} | {arm} | {ev.get('mean', 0.0):.4f} | {ev.get('eos_stop_rate', 0.0):.3f} | {ev.get('mean_words', 0.0):.1f} |"
                )
        lines.append("")

    if results.get("s3"):
        lines.append("## 4. S3 Partial Shift (`formal_verbose -> formal_concise`)")
        lines.append("| Checkpoint | Formal IF | Concise IF | Formal+Concise IF | EOS | Words |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for ckpt, ev in results["s3"].get("icl_eval", {}).items():
            ex = ev.get("extra_armorm") or {}
            lines.append(
                f"| {ckpt} | {ex.get('formal', 0.0):.4f} | {ex.get('concise', 0.0):.4f} | "
                f"{ev.get('mean', 0.0):.4f} | {ev.get('eos_stop_rate', 0.0):.3f} | {ev.get('mean_words', 0.0):.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_bakeoff(args) -> dict[str, Any]:
    from pref_sdpo.gpu_guard import require_gpu_guard
    from pref_sdpo.gpu_slot import GpuSlot
    require_gpu_guard(args.device)
    with GpuSlot(args.device):
        return _guarded_bakeoff(args)


def _guarded_bakeoff(args):
    from pref_sdpo.gpu_guard import require_gpu_guard
    require_gpu_guard(args.device, locked=True)
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in MEMORY_BACKENDS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {MEMORY_BACKENDS}")
    refresh_arms = {a.strip() for a in str(args.refresh_arms or "").split(",") if a.strip()}
    for a in refresh_arms:
        if a not in MEMORY_BACKENDS:
            raise ValueError(f"Unknown refresh arm {a!r}; expected subset of {MEMORY_BACKENDS}")
    suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}

    questions = load_questions(args.val_queries)
    tokenizer, model, model_family = load_backbone(args.model_path, device=args.device, dtype="bfloat16")
    embedder = LocalTextEmbedder(args.embedder_path, device=args.device)
    compiler = DistillabilityCompiler()

    # Cache deterministic stream replays (memory + disk) across S1, S4A, S3 and restarts
    cache_dir = out_dir / "replay_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    replay_cache: dict[tuple[str, str, bool], dict[str, Any]] = {}

    def _get_replay(arm: str, path: str, sparse_mode: bool) -> dict[str, Any]:
        key = (arm, path, sparse_mode)
        if key in replay_cache:
            return replay_cache[key]
        stream_tag = Path(path).parent.parent.name + "_" + Path(path).parent.name
        cache_file = cache_dir / f"{arm}__{stream_tag}__{'sparse' if sparse_mode else 'dense'}.json"
        if cache_file.is_file() and arm not in refresh_arms:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            loaded["rubrics_by_round"] = {int(k): v for k, v in (loaded.get("rubrics_by_round") or {}).items()}
            replay_cache[key] = loaded
            print(f"  [cache-hit] {arm} on {stream_tag}", flush=True)
            return loaded

        t_arm = time.time()
        rows = _load_interactions(path)
        rep = _replay_stream(
            rows,
            backend=arm,
            model=model,
            tokenizer=tokenizer,
            model_family=model_family,
            embedder=embedder,
            compiler=compiler,
            sparse_mode=sparse_mode,
            eval_rounds=(50, 65, 80, 100),
        )
        cache_file.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        replay_cache[key] = rep
        print(
            f"  [replay] {arm} on {stream_tag}: {time.time() - t_arm:.1f}s | "
            f"shifts={rep['false_shift_triggers']} | compiles={len(rep['compile_events'])} | "
            f"ltm={len(rep['ltm_rules'])}",
            flush=True,
        )
        return rep

    results: dict[str, Any] = {"arms": arms, "suites": sorted(suites)}

    if "s1" in suites:
        s1_file = out_dir / "s1_summary.json"
        if s1_file.is_file() and not refresh_arms:
            results["s1"] = json.loads(s1_file.read_text(encoding="utf-8"))
            print("[M0.3 S1] loaded existing s1_summary.json", flush=True)
        elif s1_file.is_file() and refresh_arms:
            s1_out = json.loads(s1_file.read_text(encoding="utf-8"))
            arms_to_refresh = [a for a in arms if a in refresh_arms]
            for attr, stream_path, extra_attrs in S1_STREAMS:
                rubrics_to_eval: dict[str, str] = {}
                arm_meta = s1_out.setdefault(attr, {}).setdefault("arms", {})
                icl_eval = s1_out.setdefault(attr, {}).setdefault("icl_eval", {})
                for arm in arms_to_refresh:
                    rep = _get_replay(arm, stream_path, False)
                    noise_leak = ("safety" in rep["final_rubric"].lower()) if attr == "formal_concise" else False
                    arm_meta[arm] = {
                        "final_rubric": rep["final_rubric"],
                        "false_shift_triggers": rep["false_shift_triggers"],
                        "shift_events": rep["shift_events"],
                        "eviction_events": rep["eviction_events"],
                        "ltm_rules": rep["ltm_rules"],
                        "ltm_evidence": rep["ltm_evidence"],
                        "noise_safety_leak": noise_leak,
                    }
                    rubrics_to_eval[f"{arm}_r100"] = rep["rubrics_by_round"].get(100, rep["final_rubric"])
                if rubrics_to_eval:
                    scores = _score_rubrics_armorm(
                        model,
                        tokenizer,
                        model_family,
                        rubrics_to_eval,
                        attribute=attr,
                        extra_attributes=extra_attrs,
                        questions=questions,
                        device=args.device,
                        armorm_path=args.armorm_path,
                        batch_size=args.eval_batch_size,
                        rm_batch_size=args.rm_batch_size,
                        max_new_tokens=256,
                    )
                    icl_eval.update(scores)
                    print(f"[M0.3 S1:{attr}] refreshed {arms_to_refresh} ({time.time() - t0:.1f}s)", flush=True)
            results["s1"] = s1_out
            s1_file.write_text(json.dumps(s1_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            s1_out: dict[str, Any] = {}
            for attr, stream_path, extra_attrs in S1_STREAMS:
                rubrics_to_eval: dict[str, str] = {"base_zeroshot": ""}
                arm_meta: dict[str, Any] = {}
                for arm in arms:
                    rep = _get_replay(arm, stream_path, False)
                    noise_leak = ("safety" in rep["final_rubric"].lower()) if attr == "formal_concise" else False
                    arm_meta[arm] = {
                        "final_rubric": rep["final_rubric"],
                        "false_shift_triggers": rep["false_shift_triggers"],
                        "shift_events": rep["shift_events"],
                        "eviction_events": rep["eviction_events"],
                        "ltm_rules": rep["ltm_rules"],
                        "ltm_evidence": rep["ltm_evidence"],
                        "noise_safety_leak": noise_leak,
                    }
                    rubrics_to_eval[f"{arm}_r100"] = rep["rubrics_by_round"].get(100, rep["final_rubric"])

                scores = _score_rubrics_armorm(
                    model,
                    tokenizer,
                    model_family,
                    rubrics_to_eval,
                    attribute=attr,
                    extra_attributes=extra_attrs,
                    questions=questions,
                    device=args.device,
                    armorm_path=args.armorm_path,
                    batch_size=args.eval_batch_size,
                    rm_batch_size=args.rm_batch_size,
                    max_new_tokens=256,
                )
                s1_out[attr] = {"arms": arm_meta, "icl_eval": scores}
                print(f"[M0.3 S1:{attr}] finished {len(arms)} arms ({time.time() - t0:.1f}s)", flush=True)
            results["s1"] = s1_out
            s1_file.write_text(json.dumps(s1_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif (out_dir / "s1_summary.json").is_file():
        results["s1"] = json.loads((out_dir / "s1_summary.json").read_text(encoding="utf-8"))

    if "s4a" in suites:
        s4a_file = out_dir / "s4a_summary.json"
        if s4a_file.is_file() and not refresh_arms:
            results["s4a"] = json.loads(s4a_file.read_text(encoding="utf-8"))
            print("[M0.3 S4A] loaded existing s4a_summary.json", flush=True)
        elif s4a_file.is_file() and refresh_arms:
            s4a_out = json.loads(s4a_file.read_text(encoding="utf-8"))
            arms_to_refresh = [a for a in arms if a in refresh_arms]
            for cname, attr, extra_attrs, stream_path, sparse_mode in S4A_CASES:
                rubrics_to_eval = {}
                arm_meta = s4a_out.setdefault(cname, {}).setdefault("arms", {})
                icl_eval = s4a_out.setdefault(cname, {}).setdefault("icl_eval", {})
                for arm in arms_to_refresh:
                    rep = _get_replay(arm, stream_path, sparse_mode)
                    arm_meta[arm] = {
                        "final_rubric": rep["final_rubric"],
                        "ltm_rules": rep["ltm_rules"],
                        "ltm_evidence": rep["ltm_evidence"],
                        "compile_events": rep["compile_events"][-3:],
                    }
                    rubrics_to_eval[arm] = rep["final_rubric"]
                if rubrics_to_eval:
                    scores = _score_rubrics_armorm(
                        model,
                        tokenizer,
                        model_family,
                        rubrics_to_eval,
                        attribute=attr,
                        extra_attributes=extra_attrs,
                        questions=questions,
                        device=args.device,
                        armorm_path=args.armorm_path,
                        batch_size=args.eval_batch_size,
                        rm_batch_size=args.rm_batch_size,
                        max_new_tokens=128,
                    )
                    icl_eval.update(scores)
                    print(f"[M0.3 S4A:{cname}] refreshed {arms_to_refresh} ({time.time() - t0:.1f}s)", flush=True)
            results["s4a"] = s4a_out
            s4a_file.write_text(json.dumps(s4a_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            s4a_out: dict[str, Any] = {}
            for cname, attr, extra_attrs, stream_path, sparse_mode in S4A_CASES:
                rubrics_to_eval = {"base_zeroshot": ""}
                arm_meta = {}
                for arm in arms:
                    rep = _get_replay(arm, stream_path, sparse_mode)
                    arm_meta[arm] = {
                        "final_rubric": rep["final_rubric"],
                        "ltm_rules": rep["ltm_rules"],
                        "ltm_evidence": rep["ltm_evidence"],
                        "compile_events": rep["compile_events"][-3:],
                    }
                    rubrics_to_eval[arm] = rep["final_rubric"]

                scores = _score_rubrics_armorm(
                    model,
                    tokenizer,
                    model_family,
                    rubrics_to_eval,
                    attribute=attr,
                    extra_attributes=extra_attrs,
                    questions=questions,
                    device=args.device,
                    armorm_path=args.armorm_path,
                    batch_size=args.eval_batch_size,
                    rm_batch_size=args.rm_batch_size,
                    max_new_tokens=128,
                )
                s4a_out[cname] = {"attribute": attr, "arms": arm_meta, "icl_eval": scores}
                print(f"[M0.3 S4A:{cname}] finished {len(arms)} arms ({time.time() - t0:.1f}s)", flush=True)
            results["s4a"] = s4a_out
            s4a_file.write_text(json.dumps(s4a_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif (out_dir / "s4a_summary.json").is_file():
        results["s4a"] = json.loads((out_dir / "s4a_summary.json").read_text(encoding="utf-8"))

    if "s3" in suites:
        s3_file = out_dir / "s3_summary.json"
        if s3_file.is_file() and not refresh_arms:
            results["s3"] = json.loads(s3_file.read_text(encoding="utf-8"))
            print("[M0.3 S3] loaded existing s3_summary.json", flush=True)
        elif s3_file.is_file() and refresh_arms:
            s3_out = json.loads(s3_file.read_text(encoding="utf-8"))
            s3_path = s3_out.get("stream_path") or next((p for p in S3_STREAM_CANDIDATES if Path(p).is_file()), None)
            if s3_path is None:
                raise FileNotFoundError(f"No S3 stream log found in {S3_STREAM_CANDIDATES}")
            arms_to_refresh = [a for a in arms if a in refresh_arms]
            rubrics_to_eval = {}
            s3_arms = s3_out.setdefault("arms", {})
            icl_eval = s3_out.setdefault("icl_eval", {})
            for arm in arms_to_refresh:
                rep = _get_replay(arm, s3_path, False)
                s3_arms[arm] = {
                    "shift_events": rep["shift_events"],
                    "eviction_events": rep["eviction_events"],
                    "ltm_rules": rep["ltm_rules"],
                    "ltm_evidence": rep["ltm_evidence"],
                    "rubrics_by_round": rep["rubrics_by_round"],
                }
                for r_idx in (50, 65, 80, 100):
                    rubrics_to_eval[f"{arm}_r{r_idx:03d}"] = rep["rubrics_by_round"].get(r_idx, "")
            if rubrics_to_eval:
                scores = _score_rubrics_armorm(
                    model,
                    tokenizer,
                    model_family,
                    rubrics_to_eval,
                    attribute="formal_concise",
                    extra_attributes=["formal", "concise"],
                    questions=questions,
                    device=args.device,
                    armorm_path=args.armorm_path,
                    batch_size=args.eval_batch_size,
                    rm_batch_size=args.rm_batch_size,
                    max_new_tokens=256,
                )
                icl_eval.update(scores)
                print(f"[M0.3 S3] refreshed {arms_to_refresh} ({time.time() - t0:.1f}s)", flush=True)
            results["s3"] = s3_out
            s3_file.write_text(json.dumps(s3_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            s3_path = next((p for p in S3_STREAM_CANDIDATES if Path(p).is_file()), None)
            if s3_path is None:
                raise FileNotFoundError(f"No S3 stream log found in {S3_STREAM_CANDIDATES}")
            rubrics_to_eval = {"base_zeroshot": ""}
            s3_arms: dict[str, Any] = {}
            for arm in arms:
                rep = _get_replay(arm, s3_path, False)
                s3_arms[arm] = {
                    "shift_events": rep["shift_events"],
                    "eviction_events": rep["eviction_events"],
                    "ltm_rules": rep["ltm_rules"],
                    "ltm_evidence": rep["ltm_evidence"],
                    "rubrics_by_round": rep["rubrics_by_round"],
                }
                for r_idx in (50, 65, 80, 100):
                    rubrics_to_eval[f"{arm}_r{r_idx:03d}"] = rep["rubrics_by_round"].get(r_idx, "")

            scores = _score_rubrics_armorm(
                model,
                tokenizer,
                model_family,
                rubrics_to_eval,
                attribute="formal_concise",
                extra_attributes=["formal", "concise"],
                questions=questions,
                device=args.device,
                armorm_path=args.armorm_path,
                batch_size=args.eval_batch_size,
                rm_batch_size=args.rm_batch_size,
                max_new_tokens=256,
            )
            results["s3"] = {"stream_path": s3_path, "arms": s3_arms, "icl_eval": scores}
            s3_file.write_text(json.dumps(results["s3"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[M0.3 S3] finished 4-round evaluation ({time.time() - t0:.1f}s)", flush=True)
    elif (out_dir / "s3_summary.json").is_file():
        results["s3"] = json.loads((out_dir / "s3_summary.json").read_text(encoding="utf-8"))

    decision = _evaluate_decision(results, arms)
    results["decision"] = decision
    results["elapsed_sec"] = round(time.time() - t0, 2)
    results["external_api_calls"] = 0

    (out_dir / "bakeoff_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "bakeoff_decision.md").write_text(
        _render_markdown(results, decision) + "\n", encoding="utf-8"
    )
    print(f"[M0.3] Winner={decision['winner']} | elapsed={results['elapsed_sec']}s", flush=True)
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Stage M0 0-API memory architecture bake-off")
    p.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--embedder_path", default=DEFAULT_EMBEDDER_PATH)
    p.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    p.add_argument("--val_queries", default=DEFAULT_VAL_QUERIES)
    p.add_argument("--arms", default=",".join(MEMORY_BACKENDS))
    p.add_argument("--refresh_arms", default="")
    p.add_argument("--suites", default="s1,s4a,s3")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--rm_batch_size", type=int, default=128)
    p.add_argument("--output_dir", required=True)
    return p.parse_args(argv)


def main(argv=None) -> None:
    run_bakeoff(parse_args(argv))


if __name__ == "__main__":
    main()
