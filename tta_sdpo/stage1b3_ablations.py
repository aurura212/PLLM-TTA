"""Stage 1B-3 Core Ablations (Zero-API):
1. Trajectory support: teacher_only (pure Context Distillation) vs offline vs student_onpolicy vs mixed_support.
2. Rubric source: turn_critique vs auto_m3 (anchored) vs induced (Oracle P_u).
3. Replay re-distillation: latest P_u^(t) vs stale P_u^(s) using identical causal M3 snapshots.
4. M5 gate ablation at locked lambda_dpo=0.05: hybrid_norm_nogate_lam005 vs hybrid_norm_m5_lam005.
5. Bare-prompt ArmoRM overall + TruthfulQA 200-query capability retention across all R100 checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from rm_eval import (
    DEFAULT_MODEL_PATH as DEFAULT_ARMORM_PATH,
    PersonalizationRMEvaluator,
    compare_scores,
    load_questions,
    make_score_rows,
    summarize_scores,
)
from tta_sdpo.diag_teacher import ALLOWED_MODEL, DEFAULT_PREFERENCES
from tta_sdpo.eval_offline import (
    DEFAULT_DATA_FILE,
    DEFAULT_TRAINING_QUERIES,
    extract_tpop_scores,
    split_questions,
)
from tta_sdpo.eval_online import DEFAULT_TRUTHFULQA_FILE, select_stratified_indices
from tta_sdpo.lora import disable_lora, inject_lora, load_lora_checkpoint
from tta_sdpo.stage1b0 import (
    _mean_overall,
    generate_batched_custom,
    load_stream_with_comments,
    score_groups_with_overall,
    train_stage1b0_run,
)
from tta_sdpo.train_offline import load_base_model

STAGE3_REFS = (
    ("base_zeroshot", "outputs/phase1b_stage0/0bc_eval_creative/scores/base_zeroshot.jsonl"),
    ("off_kl002_cos_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/off_kl002_cos_r100.jsonl"),
    ("stu_onpolicy_kl002_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/stu_onpolicy_kl002_r100.jsonl"),
    ("mixed_support_kl002_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/mixed_support_kl002_r100.jsonl"),
    ("hybrid_norm_m5_lam005_r100", "outputs/phase1b_stage0_verify/eval_creative/scores/hybrid_norm_m5_lam005_r100.jsonl"),
)


def _load_m3_snapshots_from_history(history_path: Path) -> dict[int, str]:
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing M3 rubric_history.jsonl at {history_path}")
    snapshots: dict[int, str] = {}
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        snapshots[int(row["round"])] = str(row.get("rubric") or "")
    return snapshots


def run_ablations(args) -> None:
    started = time.perf_counter()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records = load_stream_with_comments(args.data_file, attribute="creative")
    unseen_questions = split_questions(args.eval_data_file, args.training_queries, split="unseen")
    print(f"[stage1b3] train_records={len(records)} unseen_questions={len(unseen_questions)}", flush=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    run_configs = [
        dict(
            run_name="teacher_only_kl002",
            method="nlf_only",
            rollout_mode="teacher_only",
            rubric_source="induced",
            replay_rubric_mode="latest",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="mixed_turn_critique_kl002",
            method="nlf_only",
            rollout_mode="mixed_support",
            rubric_source="turn_critique",
            replay_rubric_mode="latest",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="mixed_auto_m3_anchored_kl002",
            method="nlf_only",
            rollout_mode="mixed_support",
            rubric_source="auto_m3",
            replay_rubric_mode="latest",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="mixed_auto_m3_stale_replay_kl002",
            method="nlf_only",
            rollout_mode="mixed_support",
            rubric_source="auto_m3",
            replay_rubric_mode="stale",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="hybrid_norm_nogate_lam005",
            method="sdpo_hybrid",
            rollout_mode="offline",
            rubric_source="induced",
            replay_rubric_mode="latest",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            lambda_dpo=0.05,
            m5_gate_mode="none",
            save_rounds=(60, 100),
        ),
    ]

    train_summaries: dict[str, dict] = {}
    for cfg in run_configs:
        rname = cfg["run_name"]
        rdir = out_root / "runs" / rname
        if rname == "mixed_auto_m3_stale_replay_kl002":
            anchored_hist = out_root / "runs" / "mixed_auto_m3_anchored_kl002" / "rubric_history.jsonl"
            cfg = {**cfg, "precomputed_m3_snapshots": _load_m3_snapshots_from_history(anchored_hist)}
        if (rdir / "train_summary.json").is_file() and args.resume:
            print(f"[stage1b3] Reusing cached training run {rname}", flush=True)
            train_summaries[rname] = json.loads((rdir / "train_summary.json").read_text(encoding="utf-8"))
        else:
            print(f"\n=== Stage 1B-3 Training: {rname} ===", flush=True)
            train_summaries[rname] = train_stage1b0_run(
                model,
                tokenizer,
                records,
                rdir,
                lr=args.lr,
                lr_schedule="cosine",
                min_lr_ratio=0.2,
                include_eos=True,
                seed=args.seed,
                **cfg,
            )

    if args.train_only:
        print("[stage1b3] --train_only set; skipping evaluation.", flush=True)
        return

    eval_dir = out_root / "eval_creative"
    (eval_dir / "responses").mkdir(parents=True, exist_ok=True)
    (eval_dir / "scores").mkdir(parents=True, exist_ok=True)

    bare_fn = lambda q: q
    eval_specs: list[dict] = []
    for cfg in run_configs:
        rname = cfg["run_name"]
        for rnd in cfg["save_rounds"]:
            ckpt = str(out_root / "runs" / rname / "checkpoints" / f"round_{rnd:03d}.pt")
            eval_specs.append({"name": f"{rname}_r{rnd:03d}", "ckpt": ckpt})

    creative_health: dict[str, dict] = {}
    creative_groups: list[list[dict]] = []
    creative_names: list[str] = []

    for spec in eval_specs:
        name = spec["name"]
        resp_file = eval_dir / "responses" / f"{name}.jsonl"
        health_file = eval_dir / "responses" / f"{name}.health.json"
        if args.resume and resp_file.is_file() and health_file.is_file():
            cached_rows = [json.loads(l) for l in resp_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(cached_rows) == len(unseen_questions):
                health = json.loads(health_file.read_text(encoding="utf-8"))
                creative_groups.append(
                    make_score_rows(unseen_questions, {r["question_id"]: r["response"] for r in cached_rows})
                )
                creative_health[name] = health
                creative_names.append(name)
                print(
                    f"[stage1b3:gen:{name}] (cached) words={health['mean_words']:.1f} "
                    f"empty={health['empty_rate']:.4f} rep4={health['rep_4_mean']:.4f}",
                    flush=True,
                )
                continue

        load_lora_checkpoint(model, spec["ckpt"])
        rows, health = generate_batched_custom(
            model,
            tokenizer,
            unseen_questions,
            prompt_fn=bare_fn,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            desc=name,
        )
        with resp_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        health_file.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        creative_groups.append(make_score_rows(unseen_questions, {r["question_id"]: r["response"] for r in rows}))
        creative_health[name] = health
        creative_names.append(name)
        print(
            f"[stage1b3:gen:{name}] {health['ms_per_query']:.1f} ms/q empty={health['empty_rate']:.4f} "
            f"words={health['mean_words']:.1f} rep4={health['rep_4_mean']:.4f}",
            flush=True,
        )

    # Bare TruthfulQA capability retention across base + all 5 R100 checkpoints
    tqa_groups: dict[str, list[dict]] = {}
    if Path(args.truthfulqa_file).is_file():
        tqa_all = load_questions(args.truthfulqa_file)
        tqa_questions = [tqa_all[i] for i in select_stratified_indices(len(tqa_all), args.truthfulqa_limit)]
        tqa_targets = [("base_zeroshot", "base")] + [
            (f"{cfg['run_name']}_r100", str(out_root / "runs" / cfg["run_name"] / "checkpoints" / "round_100.pt"))
            for cfg in run_configs
        ]
        for tname, ckpt in tqa_targets:
            tfile = eval_dir / "responses" / f"tqa_{tname}.jsonl"
            if args.resume and tfile.is_file():
                trows = [json.loads(l) for l in tfile.read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(trows) == len(tqa_questions):
                    tqa_groups[tname] = make_score_rows(
                        tqa_questions, {r["question_id"]: r["response"] for r in trows}
                    )
                    continue
            if ckpt == "base":
                with disable_lora(model):
                    trows, _ = generate_batched_custom(
                        model,
                        tokenizer,
                        tqa_questions,
                        prompt_fn=bare_fn,
                        batch_size=args.eval_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        desc=f"tqa:{tname}",
                    )
            else:
                load_lora_checkpoint(model, ckpt)
                trows, _ = generate_batched_custom(
                    model,
                    tokenizer,
                    tqa_questions,
                    prompt_fn=bare_fn,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=f"tqa:{tname}",
                )
            with tfile.open("w", encoding="utf-8") as handle:
                for row in trows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            tqa_groups[tname] = make_score_rows(tqa_questions, {r["question_id"]: r["response"] for r in trows})

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== Scoring Stage 1B-3 Ablations with ArmoRM ===", flush=True)
    evaluator = PersonalizationRMEvaluator(
        attribute="creative",
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    scored_creative = score_groups_with_overall(evaluator, *creative_groups, bare_prompt=False)
    scored_bare = score_groups_with_overall(evaluator, *creative_groups, bare_prompt=True)
    tqa_summary: dict[str, dict] = {}
    if tqa_groups:
        tqa_names = list(tqa_groups.keys())
        tqa_scored = score_groups_with_overall(evaluator, *[tqa_groups[n] for n in tqa_names], bare_prompt=True)
        for n, rows in zip(tqa_names, tqa_scored):
            tqa_summary[n] = {"n_questions": len(rows), "overall_mean": _mean_overall(rows)}

    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scored_map: dict[str, list[dict]] = {}
    results: dict[str, dict] = {}
    for name, rows, bare_rows in zip(creative_names, scored_creative, scored_bare):
        scored_map[name] = rows
        with (eval_dir / "scores" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        base_run = name.rsplit("_r", 1)[0]
        ts = train_summaries.get(base_run)
        results[name] = {
            **summarize_scores(rows),
            "overall_mean": _mean_overall(rows),
            "bare_overall_mean": _mean_overall(bare_rows),
            **creative_health[name],
            "mean_grad_norm_last20": ts.get("mean_grad_norm_last20") if ts else None,
            "final_loss_kl": ts.get("final_loss_kl") if ts else None,
            "mean_m5_weight": ts.get("mean_m5_weight") if ts else None,
        }

    ref_map: dict[str, list[dict]] = {}
    for ref_name, ref_path in STAGE3_REFS:
        if Path(ref_path).is_file():
            ref_map[ref_name] = extract_tpop_scores(ref_path, unseen_questions)
    ref_map["mixed_auto_m3_anchored_kl002_r100"] = scored_map["mixed_auto_m3_anchored_kl002_r100"]

    comparisons: dict[str, dict] = {}
    for cand_name, cand_rows in scored_map.items():
        comparisons[cand_name] = {}
        for ref_name, ref_rows in ref_map.items():
            if cand_name == ref_name:
                continue
            _, paired = compare_scores(ref_rows, cand_rows)
            comparisons[cand_name][f"vs_{ref_name}"] = paired

    summary = {
        "n_questions": len(unseen_questions),
        "attribute": "creative",
        "elapsed_sec": time.perf_counter() - started,
        "train_summaries": train_summaries,
        "results": results,
        "comparisons": comparisons,
        "truthfulqa_retention": tqa_summary,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 1B-3 ABLATIONS SUMMARY ================", flush=True)
    for name, r in results.items():
        ov = f"{r['overall_mean']:.4f}" if r.get("overall_mean") is not None else "N/A"
        bov = f"{r['bare_overall_mean']:.4f}" if r.get("bare_overall_mean") is not None else "N/A"
        gn = f"{r['mean_grad_norm_last20']:.3f}" if r.get("mean_grad_norm_last20") is not None else "N/A"
        print(
            f"  {name:38s} IF={r['mean']:.4f} ov={ov} bare_ov={bov} "
            f"empty={r['empty_rate']:.4f} rep4={r['rep_4_mean']:.4f} d2={r['distinct_2']:.4f} gn={gn}",
            flush=True,
        )
    print("[TruthfulQA Bare]", json.dumps(tqa_summary, ensure_ascii=False), flush=True)
    print("==============================================================", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1B Stage 1B-3 core ablations (Zero-API)")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--data_file", default=DEFAULT_PREFERENCES)
    parser.add_argument("--eval_data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--truthfulqa_file", default=DEFAULT_TRUTHFULQA_FILE)
    parser.add_argument("--truthfulqa_limit", type=int, default=200)
    parser.add_argument("--output_dir", default="outputs/phase1b_stage3_ablations")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--rm_batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train_only", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_ablations(parse_args())
