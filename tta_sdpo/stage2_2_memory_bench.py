"""Stage 2-2 benchmarks: 0-API S1 static memory audit, S4 Verified-M3 & Anchor-KL audits,
multi-checkpoint preference-shift evaluator (S2/S3), and summary aggregator.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
from typing import Any

import torch

from rm_eval import PersonalizationRMEvaluator, load_questions, make_score_rows, summarize_scores
from tta_sdpo.diag_teacher import ALLOWED_MODEL, teacher_user
from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES, split_questions
from tta_sdpo.eval_online import (
    DEFAULT_TRUTHFULQA_FILE,
    active_spec_adapter,
    generate_with_prompt_stats,
    select_stratified_indices,
)
from tta_sdpo.lora import disable_lora, inject_lora, lora_parameters, save_lora_checkpoint
from tta_sdpo.preference_memory import (
    DEFAULT_EMBEDDER_PATH,
    LocalTextEmbedder,
    MEMORY_MODE_CHOICES,
    UnifiedPreferenceMemory,
)
from tta_sdpo.stage1b0 import _mean_overall, lr_multiplier, sample_rollouts, score_groups_with_overall
from tta_sdpo.stage2_1_eval import DEFAULT_GSM8K_FILE, evaluate_gsm8k_specs
from tta_sdpo.train_offline import load_base_model
from tta_sdpo.train_online import compute_anchor_kl_loss, compute_online_sample_losses

DEFAULT_STAGE2_2_OUT = "outputs/phase2_stage2"
DEFAULT_ULTRACHAT_FILE = "data/UltraFeedback_ultrachat.json"


def _load_interactions(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Interactions file not found: {target}")
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def _replay_memory_on_stream(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    model,
    tokenizer,
    embedder: LocalTextEmbedder | None,
    verified_m3: bool = False,
    factuality_guardrail: bool = True,
    eval_rounds: tuple[int, ...] = (20, 40, 60, 100),
    update_comment_counts: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    mem = UnifiedPreferenceMemory(
        mode=mode,
        verified_m3=verified_m3,
        factuality_guardrail=factuality_guardrail,
        update_comment_counts=update_comment_counts,
    )
    rubrics_by_round: dict[int, str] = {}
    history_items: list[dict[str, Any]] = []
    eval_set = set(eval_rounds)

    for row in rows:
        r_idx = int(row["round"])
        query = row["query"]
        comment = str(row.get("critique_comment") or "").strip()
        obs = None
        if comment:
            obs = mem.observe_round(r_idx, query, comment, model, tokenizer, embedder=embedder)
        mem.maybe_update(
            r_idx,
            model,
            tokenizer,
            force=bool(obs and obs.get("shift_detected")),
            history_items=history_items,
            embedder=embedder,
        )
        # Keep cached win/lose if present for Verified-M3 A/B proxy scoring
        sr = row.get("student_rollouts") or []
        lbl = row.get("label")
        win_txt = sr[lbl] if (lbl in (0, 1) and len(sr) == 2) else ""
        lose_txt = sr[1 - lbl] if (lbl in (0, 1) and len(sr) == 2) else ""
        history_items.append(
            {
                "round": r_idx,
                "query": query,
                "student_rollouts": sr,
                "win_text": win_txt,
                "lose_text": lose_txt,
                "comment": comment,
            }
        )
        if r_idx in eval_set:
            rubrics_by_round[r_idx] = mem.current_rubric

    return {
        "mode": mode,
        "verified_m3": verified_m3,
        "final_rubric": mem.current_rubric,
        "rubrics_by_round": rubrics_by_round,
        "false_shift_triggers": len(mem.shift_events),
        "shift_events": list(mem.shift_events),
        "eviction_events": list(mem.eviction_events),
        "ltm_rules": [item["text"] for item in mem.ltm],
        "stm_rules": [{"text": item["text"], "count": item["count"]} for item in mem.stm],
        "history": mem.history,
    }


def _eval_rubrics_unseen(
    model,
    tokenizer,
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
    """Generate greedy responses for named rubrics (via frozen base) and score with ArmoRM."""
    responses_by_name: dict[str, list[dict]] = {}
    health_by_name: dict[str, dict] = {}

    for name, rubric in rubrics.items():
        if rubric.strip():
            pfn = lambda q, rb=rubric: teacher_user(q, guideline=rb, mode="guideline_induced")
        else:
            pfn = lambda q: q
        with disable_lora(model):
            gen_rows, health = generate_with_prompt_stats(
                model,
                tokenizer,
                questions,
                prompt_fn=pfn,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                desc=f"icl:{name}",
            )
        responses_by_name[name] = gen_rows
        health_by_name[name] = health

    # Score with ArmoRM (temporarily keep base model in CPU or free if needed; 80GB H100 fits both,
    # but freeing is cleaner if caller doesn't need model anymore. Here caller may reuse model, so move model?
    # Actually H100 has 80GB: 7B bf16 (~15GB) + 8B ArmoRM bf16 (~16GB) = 31GB < 80GB!)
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
    primary_scored = score_groups_with_overall(evaluator, *groups)
    out: dict[str, Any] = {}
    for n, srows in zip(names, primary_scored):
        out[n] = {
            "mean": summarize_scores(srows)["mean"],
            "overall_mean": _mean_overall(srows),
            "eos_stop_rate": health_by_name[n]["eos_stop_rate"],
            "mean_words": health_by_name[n]["mean_words"],
            "extra_armorm": {},
        }
    for ex_attr in extra_attributes:
        evaluator.attribute = ex_attr
        ex_scored = score_groups_with_overall(evaluator, *groups)
        for n, srows in zip(names, ex_scored):
            out[n]["extra_armorm"][ex_attr] = summarize_scores(srows)["mean"]

    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_s1_offline(args) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = split_questions(args.data_file, args.training_queries, split="unseen")
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    embedder = LocalTextEmbedder(args.embedder_path, device=args.device)

    streams = [
        ("creative", "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl", []),
        ("concise", "outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl", []),
        ("formal_concise", "outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl", ["formal", "concise"]),
    ]

    summary: dict[str, Any] = {}
    for attr, stream_path, extra_attrs in streams:
        rows = _load_interactions(stream_path)
        attr_summary: dict[str, Any] = {}
        rubrics_to_eval: dict[str, str] = {"base_zeroshot": ""}

        for mode in MEMORY_MODE_CHOICES:
            res = _replay_memory_on_stream(
                rows,
                mode=mode,
                model=model,
                tokenizer=tokenizer,
                embedder=embedder if mode == "dual_store" else None,
                verified_m3=False,
                factuality_guardrail=True,
                eval_rounds=(20, 40, 60, 100),
            )
            noise_hit = ("safety" in res["final_rubric"].lower()) if attr == "formal_concise" else False
            attr_summary[mode] = {
                "final_rubric": res["final_rubric"],
                "rubrics_by_round": res["rubrics_by_round"],
                "false_shift_triggers": res["false_shift_triggers"],
                "eviction_events": res["eviction_events"],
                "ltm_rules": res["ltm_rules"],
                "noise_safety_leak": noise_hit,
            }
            for r_key, r_text in res["rubrics_by_round"].items():
                rubrics_to_eval[f"{mode}_r{r_key:03d}"] = r_text

        scores = _eval_rubrics_unseen(
            model,
            tokenizer,
            rubrics_to_eval,
            attribute=attr,
            extra_attributes=extra_attrs,
            questions=questions,
            device=args.device,
            armorm_path=args.armorm_path,
            batch_size=args.eval_batch_size,
            rm_batch_size=args.rm_batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        attr_summary["icl_eval"] = scores
        summary[attr] = attr_summary
        print(f"[s1-offline:{attr}] finished 4-mode audit", flush=True)

    (out_dir / "s1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_s4_verified_m3(args) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = split_questions(args.data_file, args.training_queries, split="unseen")
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    embedder = LocalTextEmbedder(args.embedder_path, device=args.device)

    cases = [
        ("concise_seed42", "concise", [], "outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl", None),
        ("concise_seed456", "concise", [], "outputs/phase1b_online/concise_seed456/sdpo_hybrid/interactions.jsonl", None),
        ("sparse_nlf_fixed", "concise", [], "outputs/phase2_stage1/stage2_1a/sparse_nlf_fixed/concise_seed42/interactions.jsonl", (3, 6, 10, 16, 25)),
        ("formal_concise", "formal_concise", ["formal", "concise"], "outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl", None),
    ]

    summary: dict[str, Any] = {}
    for name, attr, extra_attrs, path, counts in cases:
        rows = _load_interactions(path)
        orig_rubric = str(rows[-1].get("active_rubric") or "").strip()
        ver_fixed = _replay_memory_on_stream(
            rows,
            mode="fixed_anchor",
            model=model,
            tokenizer=tokenizer,
            embedder=embedder,
            verified_m3=True,
            factuality_guardrail=True,
            eval_rounds=(100,),
            update_comment_counts=counts,
        )
        ver_dual = _replay_memory_on_stream(
            rows,
            mode="dual_store",
            model=model,
            tokenizer=tokenizer,
            embedder=embedder,
            verified_m3=True,
            factuality_guardrail=True,
            eval_rounds=(100,),
            update_comment_counts=counts,
        )
        scores = _eval_rubrics_unseen(
            model,
            tokenizer,
            {
                "orig_greedy_m3": orig_rubric,
                "verified_fixed_anchor": ver_fixed["final_rubric"],
                "verified_dual_store": ver_dual["final_rubric"],
            },
            attribute=attr,
            extra_attributes=extra_attrs,
            questions=questions,
            device=args.device,
            armorm_path=args.armorm_path,
            batch_size=args.eval_batch_size,
            rm_batch_size=args.rm_batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        summary[name] = {
            "attribute": attr,
            "orig_rubric": orig_rubric,
            "verified_fixed_anchor_rubric": ver_fixed["final_rubric"],
            "verified_dual_store_rubric": ver_dual["final_rubric"],
            "icl_eval": scores,
        }
        print(f"[s4-verified:{name}] {scores}", flush=True)

    (out_dir / "s4_verified_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_s4_anchor_kl(args) -> dict[str, Any]:
    """0-API offline replay of creative stream with NLF-only + Anchor KL Replay + GSM8K/TQA Pareto."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_interactions("outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl")
    train_set = {r["query"] for r in rows}
    anchor_queries = [
        q.query.strip()
        for q in load_questions(args.anchor_kl_file)
        if q.query.strip() and q.query.strip() not in train_set
    ]
    unseen_questions = split_questions(args.data_file, args.training_queries, split="unseen")
    tqa_all = load_questions(DEFAULT_TRUTHFULQA_FILE)
    tqa_questions = [tqa_all[i] for i in select_stratified_indices(len(tqa_all), 200)]

    configs = [
        ("anchor_kl_0.015_ak0.03", 0.015, 0.03),
        ("anchor_kl_0.03_ak0.05", 0.03, 0.05),
    ]
    ckpt_specs: list[dict[str, str]] = [{"name": "base_zeroshot", "ckpt": "base"}]
    summary: dict[str, Any] = {"results": {}, "truthfulqa": {}}

    for cfg_name, beta_kl, ak_w in configs:
        ckpt_path = out_dir / f"{cfg_name}_r100.pt"
        if not ckpt_path.is_file():
            tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
            inject_lora(model, r=8, alpha=16.0, dropout=0.05)
            device = next(model.parameters()).device
            params = lora_parameters(model)
            optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01)
            total_steps = len(rows) * 2
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda s: lr_multiplier(s, total_steps, 10, schedule="cosine", min_lr_ratio=0.2)
            )
            rng = random.Random(42)
            torch.manual_seed(42)
            pool: list[dict[str, Any]] = []
            model.train()
            for row in rows:
                rubric = str(row.get("active_rubric") or "").strip()
                item = {
                    "round": int(row["round"]),
                    "query": row["query"],
                    "student_rollouts": row.get("student_rollouts") or [],
                    "teacher_rollouts": row.get("teacher_rollouts") or [],
                    "label": None,
                    "win_text": "",
                    "lose_text": "",
                }
                if rubric and (item["student_rollouts"] or item["teacher_rollouts"]):
                    for _ in range(2):
                        hist = rng.sample(pool, min(3, len(pool))) if pool else []
                        batch = [item] + hist
                        optimizer.zero_grad(set_to_none=True)
                        scale = 1.0 / len(batch)
                        for b_item in batch:
                            loss, _ = compute_online_sample_losses(
                                model,
                                tokenizer,
                                b_item,
                                guideline=rubric,
                                method="nlf_only",
                                device=device,
                                beta_kl=beta_kl,
                                include_eos=True,
                            )
                            if loss.requires_grad:
                                (loss * scale).backward()
                        if anchor_queries:
                            aq = rng.choice(anchor_queries)
                            ak_loss = compute_anchor_kl_loss(model, tokenizer, aq, device, max_new_tokens=96)
                            if ak_loss.requires_grad:
                                (ak_w * ak_loss).backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        optimizer.step()
                        scheduler.step()
                pool.append(item)
            save_lora_checkpoint(model, ckpt_path, metadata={"config": cfg_name})
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ckpt_specs.append({"name": cfg_name, "ckpt": str(ckpt_path)})

    # Evaluate unseen Creative IF + TruthfulQA (fp32 merged)
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=8, alpha=16.0, dropout=0.0)
    unseen_groups = []
    tqa_groups = []
    health_map: dict[str, dict] = {}
    for spec in ckpt_specs:
        with active_spec_adapter(model, spec, merge_lora_fp32=True):
            u_rows, health = generate_with_prompt_stats(
                model,
                tokenizer,
                unseen_questions,
                prompt_fn=lambda q: q,
                batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
                desc=f"s4ak:{spec['name']}",
            )
            t_rows, _ = generate_with_prompt_stats(
                model,
                tokenizer,
                tqa_questions,
                prompt_fn=lambda q: q,
                batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
                desc=f"tqa:{spec['name']}",
            )
        health_map[spec["name"]] = health
        unseen_groups.append(make_score_rows(unseen_questions, {r["question_id"]: r["response"] for r in u_rows}))
        tqa_groups.append(make_score_rows(tqa_questions, {r["question_id"]: r["response"] for r in t_rows}))
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    evaluator = PersonalizationRMEvaluator(
        attribute="creative",
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    u_scored = score_groups_with_overall(evaluator, *unseen_groups)
    t_scored = score_groups_with_overall(evaluator, *tqa_groups, bare_prompt=True)
    for spec, u_s, t_s in zip(ckpt_specs, u_scored, t_scored):
        n = spec["name"]
        summary["results"][n] = {
            "mean": summarize_scores(u_s)["mean"],
            "overall_mean": _mean_overall(u_s),
            "eos_stop_rate": health_map[n]["eos_stop_rate"],
            "ms_per_query": health_map[n]["ms_per_query"],
        }
        summary["truthfulqa"][n] = {"overall_mean": _mean_overall(t_s)}
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # GSM8K check
    gsm_args = argparse.Namespace(
        model_path=args.model_path,
        gsm8k_file=DEFAULT_GSM8K_FILE,
        spec=[f"{s['name']}|{s['ckpt']}" for s in ckpt_specs],
        lora_r=8,
        lora_alpha=16.0,
        eval_batch_size=args.eval_batch_size,
        max_new_tokens=256,
        dtype=args.dtype,
        device=args.device,
        merge_lora_fp32=True,
        output_dir=str(out_dir / "eval_gsm8k"),
    )
    summary["gsm8k"] = evaluate_gsm8k_specs(gsm_args)["results"]
    (out_dir / "s4_anchor_kl_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_eval_shift(args) -> dict[str, Any]:
    """Evaluate checkpoints from an online preference-shift run across multiple attribute RMs."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = split_questions(args.data_file, args.training_queries, split="unseen")
    attrs = [a.strip() for a in args.attributes.split(",") if a.strip()]
    rounds = [int(r.strip()) for r in args.rounds.split(",") if r.strip()]
    arm_dirs = [p.strip() for p in args.arm.split(",") if p.strip()]

    specs: list[dict[str, str]] = [{"name": "base_zeroshot", "ckpt": "base"}]
    for arm_spec in arm_dirs:
        if "=" not in arm_spec:
            raise ValueError(f"Expected name=dir in --arm, got {arm_spec!r}")
        aname, adir = arm_spec.split("=", 1)
        for r_idx in rounds:
            ckpt = Path(adir) / "checkpoints" / f"round_{r_idx:03d}.pt"
            if ckpt.is_file():
                specs.append({"name": f"{aname}_r{r_idx:03d}", "ckpt": str(ckpt)})

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    if any(s["ckpt"] != "base" for s in specs):
        inject_lora(model, r=8, alpha=16.0, dropout=0.0)

    responses_by_name: dict[str, list[dict]] = {}
    health_by_name: dict[str, dict] = {}
    for spec in specs:
        with active_spec_adapter(model, spec, merge_lora_fp32=True):
            gen_rows, health = generate_with_prompt_stats(
                model,
                tokenizer,
                questions,
                prompt_fn=lambda q: q,
                batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
                desc=f"shift:{spec['name']}",
            )
        responses_by_name[spec["name"]] = gen_rows
        health_by_name[spec["name"]] = health

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    evaluator = PersonalizationRMEvaluator(
        attribute=attrs[0],
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    names = [s["name"] for s in specs]
    groups = [
        make_score_rows(questions, {r["question_id"]: r["response"] for r in responses_by_name[n]})
        for n in names
    ]
    results: dict[str, dict[str, Any]] = {
        n: {"health": health_by_name[n], "scores": {}} for n in names
    }
    for attr in attrs:
        evaluator.attribute = attr
        scored = score_groups_with_overall(evaluator, *groups)
        for n, srows in zip(names, scored):
            results[n]["scores"][attr] = {
                "if": summarize_scores(srows)["mean"],
                "overall": _mean_overall(srows),
            }
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {"attributes": attrs, "rounds": rounds, "results": results}
    (out_dir / "shift_eval_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def summarize_stage2_2(
    out_root: str | Path = DEFAULT_STAGE2_2_OUT,
    record_path: str | Path = "tta_sdpo/plan/record_phase_2_stage2.md",
) -> dict[str, Any]:
    root = Path(out_root)
    s1 = json.loads((root / "s1_offline" / "s1_summary.json").read_text(encoding="utf-8")) if (root / "s1_offline" / "s1_summary.json").is_file() else {}
    s4_ver = json.loads((root / "s4_verified" / "s4_verified_summary.json").read_text(encoding="utf-8")) if (root / "s4_verified" / "s4_verified_summary.json").is_file() else {}
    s4_ak = json.loads((root / "s4_anchor_kl" / "s4_anchor_kl_summary.json").read_text(encoding="utf-8")) if (root / "s4_anchor_kl" / "s4_anchor_kl_summary.json").is_file() else {}
    s2 = json.loads((root / "s2_full_shift" / "eval_shift" / "shift_eval_summary.json").read_text(encoding="utf-8")) if (root / "s2_full_shift" / "eval_shift" / "shift_eval_summary.json").is_file() else {}
    s3 = json.loads((root / "s3_partial_shift" / "eval_shift" / "shift_eval_summary.json").read_text(encoding="utf-8")) if (root / "s3_partial_shift" / "eval_shift" / "shift_eval_summary.json").is_file() else {}

    summary = {"s1": s1, "s4_verified": s4_ver, "s4_anchor_kl": s4_ak, "s2": s2, "s3": s3}
    (root / "stage2_2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = ["# Stage 2-2 实验记录：偏好记忆架构对比（`M3-Shift` vs `Dual-Store`）与正交验证", ""]
    if s1:
        lines.append("## 1. S1：静态流 0-API 四记忆臂对比")
        lines.append("")
        lines.append("| 流 | 记忆臂 | False Shifts | Noise Leak | R100 ICL IF | R100 EOS |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for attr, adata in s1.items():
            icl = adata.get("icl_eval", {})
            for mode in MEMORY_MODE_CHOICES:
                m = adata.get(mode, {})
                ev = icl.get(f"{mode}_r100", {})
                if_v = ev.get("mean")
                eos_v = ev.get("eos_stop_rate")
                lines.append(
                    f"| {attr} | {mode} | {m.get('false_shift_triggers', 0)} | {m.get('noise_safety_leak', False)} | "
                    f"{f'{if_v:.4f}' if if_v is not None else '-'} | {f'{eos_v:.3f}' if eos_v is not None else '-'} |"
                )
        lines.append("")

    if s4_ver:
        lines.append("## 2. S4A：`Verified M3`（K=4 闭环自选）0-API 验证")
        lines.append("")
        lines.append("| 案例 | Orig Greedy IF (EOS) | Verified Fixed Anchor IF (EOS) | Verified Dual-Store IF (EOS) |")
        lines.append("|---|---|---|---|")
        for cname, cdata in s4_ver.items():
            ev = cdata.get("icl_eval", {})
            def _f(k):
                d = ev.get(k, {})
                return f"{d.get('mean', 0.0):.4f} ({d.get('eos_stop_rate', 0.0):.3f})" if d else "-"
            lines.append(f"| {cname} | {_f('orig_greedy_m3')} | {_f('verified_fixed_anchor')} | {_f('verified_dual_store')} |")
        lines.append("")

    if s4_ak:
        lines.append("## 3. S4B：`Anchor KL Replay`（`creative` 0-API 帕累托验证）")
        lines.append("")
        lines.append("| 变体 | Creative IF | TruthfulQA | GSM8K Acc |")
        lines.append("|---|---:|---:|---:|")
        for k, v in (s4_ak.get("results") or {}).items():
            tqa = ((s4_ak.get("truthfulqa") or {}).get(k) or {}).get("overall_mean")
            gsm = ((s4_ak.get("gsm8k") or {}).get(k) or {}).get("accuracy")
            lines.append(
                f"| {k} | {v.get('mean', 0.0):.4f} | {f'{tqa:.4f}' if tqa is not None else '-'} | {f'{gsm:.4f}' if gsm is not None else '-'} |"
            )
        lines.append("")

    for title, sdata in (("4. S2：全量转向 (`creative → concise`)", s2), ("5. S3：局部单维转向 (`formal_verbose → formal_concise`)", s3)):
        if not sdata:
            continue
        lines.append(f"## {title}")
        lines.append("")
        attrs = sdata.get("attributes", [])
        header = "| 检查点 | " + " | ".join(f"{a} IF" for a in attrs) + " | EOS | Words |"
        sep = "|---|" + "|".join("---:" for _ in attrs) + "|---:|---:|"
        lines.extend([header, sep])
        for name, row in (sdata.get("results") or {}).items():
            sc = row.get("scores", {})
            hl = row.get("health", {})
            vals = " | ".join(f"{(sc.get(a) or {}).get('if', 0.0):.4f}" for a in attrs)
            lines.append(f"| {name} | {vals} | {hl.get('eos_stop_rate', 0.0):.3f} | {hl.get('mean_words', 0.0):.1f} |")
        lines.append("")

    rec = Path(record_path)
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Stage 2-2 memory architecture benchmarks")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for sub_name in ("s1-offline", "s4-verified-m3"):
        p = sub.add_parser(sub_name)
        p.add_argument("--model_path", default=ALLOWED_MODEL)
        p.add_argument("--armorm_path", default="/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1")
        p.add_argument("--embedder_path", default=DEFAULT_EMBEDDER_PATH)
        p.add_argument("--data_file", default=DEFAULT_DATA_FILE)
        p.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
        p.add_argument("--eval_batch_size", type=int, default=64)
        p.add_argument("--rm_batch_size", type=int, default=128)
        p.add_argument("--max_new_tokens", type=int, default=256 if sub_name == "s1-offline" else 128)
        p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--output_dir", required=True)

    p_ak = sub.add_parser("s4-anchor-kl")
    p_ak.add_argument("--model_path", default=ALLOWED_MODEL)
    p_ak.add_argument("--armorm_path", default="/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1")
    p_ak.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    p_ak.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    p_ak.add_argument("--anchor_kl_file", default=DEFAULT_ULTRACHAT_FILE)
    p_ak.add_argument("--eval_batch_size", type=int, default=64)
    p_ak.add_argument("--rm_batch_size", type=int, default=128)
    p_ak.add_argument("--max_new_tokens", type=int, default=128)
    p_ak.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p_ak.add_argument("--device", default="cuda:0")
    p_ak.add_argument("--output_dir", required=True)

    p_sh = sub.add_parser("eval-shift")
    p_sh.add_argument("--model_path", default=ALLOWED_MODEL)
    p_sh.add_argument("--armorm_path", default="/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1")
    p_sh.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    p_sh.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    p_sh.add_argument("--attributes", required=True, help="Comma-separated ArmoRM attributes")
    p_sh.add_argument("--rounds", default="20,40,50,60,75,100")
    p_sh.add_argument("--arm", required=True, help="Comma-separated name=dir pairs")
    p_sh.add_argument("--eval_batch_size", type=int, default=64)
    p_sh.add_argument("--rm_batch_size", type=int, default=128)
    p_sh.add_argument("--max_new_tokens", type=int, default=256)
    p_sh.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p_sh.add_argument("--device", default="cuda:0")
    p_sh.add_argument("--output_dir", required=True)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--out_root", default=DEFAULT_STAGE2_2_OUT)
    p_sum.add_argument("--record_path", default="tta_sdpo/plan/record_phase_2_stage2.md")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "s1-offline":
        run_s1_offline(args)
    elif args.cmd == "s4-verified-m3":
        run_s4_verified_m3(args)
    elif args.cmd == "s4-anchor-kl":
        run_s4_anchor_kl(args)
    elif args.cmd == "eval-shift":
        run_eval_shift(args)
    elif args.cmd == "summarize":
        summarize_stage2_2(args.out_root, args.record_path)
        print(f"Saved summary to {args.out_root}/stage2_2_summary.json and {args.record_path}", flush=True)


if __name__ == "__main__":
    main()
