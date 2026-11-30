"""Zero-API counterfactual audit of M3 anchored sliding window on real sdpo_hybrid critiques."""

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
    make_score_rows,
    summarize_scores,
)
from tta_sdpo.diag_teacher import (
    ALLOWED_MODEL,
    DEFAULT_PREFERENCES,
    load_preferences,
    score_samples,
    summarize_rows as summarize_diag,
    teacher_user,
    to_builtin,
)
from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES, split_questions
from tta_sdpo.rubric_memory import DEFAULT_M3_UPDATE_ROUNDS, RubricMemory
from tta_sdpo.stage1b0 import _mean_overall, generate_batched_custom, score_groups_with_overall
from tta_sdpo.train_offline import load_base_model

DEFAULT_INTERACTIONS = "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid/interactions.jsonl"
DEFAULT_OLD_HISTORY = "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid/rubric_history.jsonl"
DEFAULT_OUTPUT_DIR = "outputs/phase1b_stage0_verify/hybrid_drift_fix"


def run_audit(args) -> None:
    started = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    interactions = [json.loads(l) for l in Path(args.interactions).read_text(encoding="utf-8").splitlines() if l.strip()]
    old_hist_rows = [json.loads(l) for l in Path(args.old_history).read_text(encoding="utf-8").splitlines() if l.strip()]
    old_by_round = {int(r["round"]): str(r["rubric"]) for r in old_hist_rows}

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)

    memory = RubricMemory(
        update_rounds=DEFAULT_M3_UPDATE_ROUNDS,
        max_rules=4,
        max_tokens=100,
        max_comments_per_update=args.max_comments,
        anchor_comments=args.anchor_comments,
    )
    new_by_round: dict[int, str] = {}
    for row in interactions:
        rnd = int(row["round"])
        cmt = str(row.get("critique_comment") or "").strip()
        if cmt:
            memory.add_comment(cmt)
        upd = memory.maybe_update(rnd, model, tokenizer)
        if upd is not None:
            new_by_round[rnd] = upd["rubric"]
            print(
                f"[audit:M3] round={rnd:03d} accepted={upd['accepted']} reason={upd['reason']} "
                f"raw={upd.get('n_raw_rules')} kept={upd['n_rules']} tok={upd['approx_tokens']}",
                flush=True,
            )
            if upd["accepted"]:
                print(upd["rubric"], flush=True)
        elif rnd in DEFAULT_M3_UPDATE_ROUNDS:
            new_by_round[rnd] = memory.current_rubric

    memory.save_history(out_dir / "anchored_rubric_history.jsonl")

    # 1. Held-out 80-pair self-teacher diagnostic for old vs anchored rubrics at r20, r40, r60, r80, r100
    heldout_samples, _ = load_preferences(
        args.prefs_file, attribute="creative", split_offset=20, teacher_mode="guideline_induced"
    )
    diag_results: dict[str, dict] = {}
    for rnd in (20, 40, 60, 80, 100):
        for tag, rubric_map in (("old", old_by_round), ("new", new_by_round)):
            rubric = rubric_map.get(rnd, "").strip()
            if not rubric:
                continue
            key = f"{tag}_r{rnd:03d}"
            overridden = [{**s, "guideline": rubric} for s in heldout_samples]
            rows, table, revisions = score_samples(
                model, tokenizer, overridden, teacher_mode="guideline_induced", topk=100
            )
            summary = to_builtin(summarize_diag(rows, table, revisions))
            summary["rubric"] = rubric
            diag_results[key] = summary
            print(
                f"[audit:diag:{key}] acc_sdpo_adv={summary['acc_sdpo_adv']:.4f} "
                f"auc={summary['auc_sdpo_adv']:.4f} margin={summary['mean_margin_adv']:.4f}",
                flush=True,
            )

    # 2. 448 unseen creative ICL comparison at r60 & r100 (teacher quality check)
    unseen_questions = split_questions(args.eval_data_file, args.training_queries, split="unseen")
    icl_specs = [
        ("old_r060_icl", old_by_round[60]),
        ("new_r060_icl", new_by_round[60]),
        ("old_r100_icl", old_by_round[100]),
        ("new_r100_icl", new_by_round[100]),
    ]
    icl_groups = []
    icl_health = {}
    icl_names = []
    for name, rubric in icl_specs:
        pfn = lambda q, r=rubric: teacher_user(q, guideline=r, mode="guideline_induced")
        rows, health = generate_batched_custom(
            model,
            tokenizer,
            unseen_questions,
            prompt_fn=pfn,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            desc=name,
        )
        with (out_dir / f"{name}.responses.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        icl_groups.append(make_score_rows(unseen_questions, {r["question_id"]: r["response"] for r in rows}))
        icl_health[name] = health
        icl_names.append(name)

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
    scored_creative = score_groups_with_overall(evaluator, *icl_groups, bare_prompt=False)
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    icl_scored_map = {}
    icl_results = {}
    for name, rows in zip(icl_names, scored_creative):
        icl_scored_map[name] = rows
        icl_results[name] = {
            **summarize_scores(rows),
            "overall_mean": _mean_overall(rows),
            **icl_health[name],
        }

    icl_comparisons = {}
    for rnd_tag in ("060", "100"):
        _, paired = compare_scores(icl_scored_map[f"old_r{rnd_tag}_icl"], icl_scored_map[f"new_r{rnd_tag}_icl"])
        icl_comparisons[f"new_vs_old_r{rnd_tag}"] = paired

    out = {
        "anchor_comments": args.anchor_comments,
        "max_comments": args.max_comments,
        "n_updates_attempted": len(memory.history),
        "n_updates_accepted": sum(1 for h in memory.history if h["accepted"]),
        "update_audit": [
            {
                "round": h["round"],
                "accepted": h["accepted"],
                "reason": h["reason"],
                "n_raw_rules": h.get("n_raw_rules"),
                "n_rules": h["n_rules"],
                "approx_tokens": h["approx_tokens"],
            }
            for h in memory.history
        ],
        "heldout_80_diag": diag_results,
        "icl_448_results": icl_results,
        "icl_comparisons": icl_comparisons,
        "elapsed_sec": time.perf_counter() - started,
    }
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== COUNTERFACTUAL M3 DRIFT AUDIT ===", flush=True)
    for rnd in (20, 40, 60, 80, 100):
        o = diag_results.get(f"old_r{rnd:03d}")
        n = diag_results.get(f"new_r{rnd:03d}")
        if o and n:
            print(
                f"  r{rnd:03d} diag: old(acc={o['acc_sdpo_adv']:.4f}, margin={o['mean_margin_adv']:.4f}) "
                f"-> new(acc={n['acc_sdpo_adv']:.4f}, margin={n['mean_margin_adv']:.4f})",
                flush=True,
            )
    for name, r in icl_results.items():
        print(f"  {name:14s} IF={r['mean']:.4f} ov={r['overall_mean']:.4f} d2={r['distinct_2']:.4f} rep4={r['rep_4_mean']:.4f}", flush=True)
    for k, v in icl_comparisons.items():
        print(f"  {k}: delta={v['paired_mean_delta']:+.4f} CI95={v['paired_delta_ci_95']}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Zero-API M3 drift counterfactual audit")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--prefs_file", default=DEFAULT_PREFERENCES)
    parser.add_argument("--eval_data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--interactions", default=DEFAULT_INTERACTIONS)
    parser.add_argument("--old_history", default=DEFAULT_OLD_HISTORY)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--anchor_comments", type=int, default=8)
    parser.add_argument("--max_comments", type=int, default=20)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--rm_batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_audit(parse_args())
