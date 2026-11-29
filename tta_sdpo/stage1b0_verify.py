"""Phase 1B Stage 1B-0 Follow-up Verification (Zero-API):
1. Re-run 0A M3 local-7B induction with strict 3-4 rule prompt & zero-truncation rejection.
2. Fine-tune 0C Hybrid (lambda_dpo in {0.05, 0.02}) + B1 Online-DPO fairness check (norm vs sum).
3. Verify fp32-add merge_lora forward logit equivalence and 448-query unseen generation.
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
    make_score_rows,
    summarize_scores,
)
from tta_sdpo.diag_teacher import ALLOWED_MODEL, DEFAULT_PREFERENCES, SYSTEM_PROMPT, teacher_user
from tta_sdpo.eval_offline import (
    DEFAULT_DATA_FILE,
    DEFAULT_TRAINING_QUERIES,
    compute_text_health,
    extract_tpop_scores,
    split_questions,
)
from tta_sdpo.lora import (
    disable_lora,
    inject_lora,
    iter_lora_modules,
    load_lora_checkpoint,
    merge_lora,
    unmerge_lora,
)
from tta_sdpo.stage1b0 import (
    _mean_overall,
    generate_batched_custom,
    load_stream_with_comments,
    run_0a_m3_diag,
    score_groups_with_overall,
    train_stage1b0_run,
)
from tta_sdpo.train_offline import load_base_model

STAGE0_M3_CKPT = "outputs/phase1b_stage0/runs/mixed_auto_m3_kl002/checkpoints/round_100.pt"
STAGE0_SCORE_REFS = (
    ("base_zeroshot", "outputs/phase1b_stage0/0bc_eval_creative/scores/base_zeroshot.jsonl"),
    ("off_kl002_cos_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/off_kl002_cos_r100.jsonl"),
    ("hybrid_norm_m5_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/hybrid_norm_m5_r100.jsonl"),
    ("online_icl_auto_m3", "outputs/phase1b_stage0/0bc_eval_creative/scores/online_icl_auto_m3.jsonl"),
    ("mixed_auto_m3_kl002_r100", "outputs/phase1b_stage0/0bc_eval_creative/scores/mixed_auto_m3_kl002_r100.jsonl"),
)


@torch.inference_mode()
def audit_merge_lora(model, tokenizer, questions, ckpt_path: str | Path, n_prompts: int = 8) -> dict:
    """Measure LoRA delta magnitude vs bf16 ULP and unmerged vs merged logit drift."""
    load_lora_checkpoint(model, ckpt_path)
    device = next(model.parameters()).device

    mean_deltas: list[float] = []
    max_deltas: list[float] = []
    below_ulp_fracs: list[float] = []
    for _, module in iter_lora_modules(model):
        delta = (module.lora_B.float() @ module.lora_A.float()) * module.scaling
        abs_d = delta.abs()
        mean_deltas.append(float(abs_d.mean().item()))
        max_deltas.append(float(abs_d.max().item()))
        below_ulp_fracs.append(float((abs_d < 6e-5).float().mean().item()))

    sample_qs = questions[:n_prompts]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q.query}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in sample_qs
    ]
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        model.eval()
        unmerged_logits = model(**encoded, use_cache=False).logits[:, -1, :].float()
        merge_lora(model)
        try:
            merged_logits = model(**encoded, use_cache=False).logits[:, -1, :].float()
        finally:
            unmerge_lora(model)
    finally:
        tokenizer.padding_side = prev_side

    diff = (unmerged_logits - merged_logits).abs()
    argmax_match = float((unmerged_logits.argmax(dim=-1) == merged_logits.argmax(dim=-1)).float().mean().item())
    return {
        "ckpt": str(ckpt_path),
        "n_prompts": len(sample_qs),
        "n_lora_modules": len(mean_deltas),
        "mean_abs_delta": sum(mean_deltas) / len(mean_deltas) if mean_deltas else 0.0,
        "max_abs_delta": max(max_deltas) if max_deltas else 0.0,
        "frac_delta_below_6e5": sum(below_ulp_fracs) / len(below_ulp_fracs) if below_ulp_fracs else 0.0,
        "last_token_logit_mean_abs_diff": float(diff.mean().item()),
        "last_token_logit_max_abs_diff": float(diff.max().item()),
        "last_token_argmax_agreement": argmax_match,
    }


def run_verify(args) -> None:
    started = time.perf_counter()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records = load_stream_with_comments(args.data_file, attribute="creative")
    unseen_questions = split_questions(args.eval_data_file, args.training_queries, split="unseen")
    print(f"[verify] train_records={len(records)} unseen_questions={len(unseen_questions)}", flush=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    # 1. Re-run 0A M3 diagnostic with updated prompt & strict >4 rule rejection
    dir_0a = out_root / "0a_m3_diag_v2"
    if (dir_0a / "summary.json").is_file() and args.resume:
        m3_summary = json.loads((dir_0a / "summary.json").read_text(encoding="utf-8"))
        print("[verify] Reusing cached 0A M3 v2 summary", flush=True)
    else:
        print("\n=== Stage 1B-0 Verify 0A: M3 Local-7B Re-run ===", flush=True)
        m3_summary = run_0a_m3_diag(model, tokenizer, args.data_file, dir_0a)

    final_auto_m3_rubric = str(m3_summary.get("final_rubric_r100") or "").strip()
    if not final_auto_m3_rubric:
        raise RuntimeError("0A M3 v2 produced an empty final_rubric_r100; aborting verification")

    # 2. 0C Fine-tuning + B1 Online-DPO Fairness Check (4 zero-API offline runs)
    run_configs = [
        dict(
            run_name="hybrid_norm_m5_lam005",
            method="sdpo_hybrid",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            lambda_dpo=0.05,
            m5_gate_mode="hard",
            m5_threshold=0.02,
            save_rounds=(60, 100),
        ),
        dict(
            run_name="hybrid_norm_m5_lam002",
            method="sdpo_hybrid",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            lambda_dpo=0.02,
            m5_gate_mode="hard",
            m5_threshold=0.02,
            save_rounds=(60, 100),
        ),
        dict(
            run_name="online_dpo_norm_b2",
            method="online_dpo",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            save_rounds=(60, 100),
        ),
        dict(
            run_name="online_dpo_sum_b01",
            method="online_dpo",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="sum",
            beta_dpo=0.1,
            save_rounds=(60, 100),
        ),
    ]

    train_summaries: dict[str, dict] = {}
    for cfg in run_configs:
        rname = cfg["run_name"]
        rdir = out_root / "runs" / rname
        if (rdir / "train_summary.json").is_file() and args.resume:
            print(f"[verify] Reusing cached training run {rname}", flush=True)
            train_summaries[rname] = json.loads((rdir / "train_summary.json").read_text(encoding="utf-8"))
        else:
            print(f"\n=== Stage 1B-0 Verify Training: {rname} ===", flush=True)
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

    # 3. 448 Unseen Creative Generation + Merge Diagnostic
    eval_dir = out_root / "eval_creative"
    (eval_dir / "responses").mkdir(parents=True, exist_ok=True)
    (eval_dir / "scores").mkdir(parents=True, exist_ok=True)

    merge_diag_file = eval_dir / "merge_diagnostic.json"
    if merge_diag_file.is_file() and args.resume:
        merge_diag = json.loads(merge_diag_file.read_text(encoding="utf-8"))
    elif Path(STAGE0_M3_CKPT).is_file():
        merge_diag = audit_merge_lora(model, tokenizer, unseen_questions, STAGE0_M3_CKPT, n_prompts=8)
        merge_diag_file.write_text(json.dumps(merge_diag, indent=2) + "\n", encoding="utf-8")
        print(
            f"[verify:merge] mean_delta={merge_diag['mean_abs_delta']:.6f} "
            f"frac<6e-5={merge_diag['frac_delta_below_6e5']:.3f} "
            f"logit_mean_diff={merge_diag['last_token_logit_mean_abs_diff']:.5f} "
            f"argmax_agree={merge_diag['last_token_argmax_agreement']:.3f}",
            flush=True,
        )
    else:
        merge_diag = {"skipped": f"missing {STAGE0_M3_CKPT}"}

    bare_fn = lambda q: q
    auto_m3_v2_fn = lambda q: teacher_user(q, guideline=final_auto_m3_rubric, mode="guideline_induced")

    eval_specs: list[dict] = [
        {"name": "online_icl_auto_m3_v2", "ckpt": "base", "prompt_fn": auto_m3_v2_fn, "merge": False},
    ]
    for cfg in run_configs:
        rname = cfg["run_name"]
        for rnd in cfg["save_rounds"]:
            ckpt = str(out_root / "runs" / rname / "checkpoints" / f"round_{rnd:03d}.pt")
            eval_specs.append({"name": f"{rname}_r{rnd:03d}", "ckpt": ckpt, "prompt_fn": bare_fn, "merge": False})
    if Path(STAGE0_M3_CKPT).is_file():
        eval_specs.append(
            {
                "name": "mixed_auto_m3_r100_merged_fp32add",
                "ckpt": STAGE0_M3_CKPT,
                "prompt_fn": bare_fn,
                "merge": True,
            }
        )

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
                answers = {r["question_id"]: r["response"] for r in cached_rows}
                creative_groups.append(make_score_rows(unseen_questions, answers))
                creative_health[name] = health
                creative_names.append(name)
                print(
                    f"[verify:gen:{name}] (cached) words={health['mean_words']:.1f} "
                    f"empty={health['empty_rate']:.4f} rep4={health['rep_4_mean']:.4f}",
                    flush=True,
                )
                continue

        if spec["ckpt"] == "base":
            with disable_lora(model):
                rows, health = generate_batched_custom(
                    model,
                    tokenizer,
                    unseen_questions,
                    prompt_fn=spec["prompt_fn"],
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=name,
                )
        else:
            load_lora_checkpoint(model, spec["ckpt"])
            if spec["merge"]:
                merge_lora(model)
            try:
                rows, health = generate_batched_custom(
                    model,
                    tokenizer,
                    unseen_questions,
                    prompt_fn=spec["prompt_fn"],
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=name,
                )
            finally:
                if spec["merge"]:
                    unmerge_lora(model)

        with resp_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        health_file.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        answers = {r["question_id"]: r["response"] for r in rows}
        creative_groups.append(make_score_rows(unseen_questions, answers))
        creative_health[name] = health
        creative_names.append(name)
        print(
            f"[verify:gen:{name}] {health['ms_per_query']:.1f} ms/q empty={health['empty_rate']:.4f} "
            f"words={health['mean_words']:.1f} eos={health['eos_stop_rate']:.3f} rep4={health['rep_4_mean']:.4f}",
            flush=True,
        )

    # Free Qwen2-7B before loading ArmoRM-8B
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. ArmoRM scoring: creative (IF + overall) and bare_overall
    print("\n=== Scoring Creative (IF + overall) and Bare-Prompt Overall with ArmoRM ===", flush=True)
    evaluator = PersonalizationRMEvaluator(
        attribute="creative",
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    scored_creative = score_groups_with_overall(evaluator, *creative_groups, bare_prompt=False)
    scored_bare = score_groups_with_overall(evaluator, *creative_groups, bare_prompt=True)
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
        base_run = name.rsplit("_r", 1)[0] if "_r" in name else name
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
    for ref_name, ref_path in STAGE0_SCORE_REFS:
        if Path(ref_path).is_file():
            ref_map[ref_name] = extract_tpop_scores(ref_path, unseen_questions)

    comparisons: dict[str, dict] = {}
    for cand_name, cand_rows in scored_map.items():
        comparisons[cand_name] = {}
        for ref_name, ref_rows in ref_map.items():
            _, paired = compare_scores(ref_rows, cand_rows)
            comparisons[cand_name][f"vs_{ref_name}"] = paired

    summary = {
        "n_questions": len(unseen_questions),
        "attribute": "creative",
        "elapsed_sec": time.perf_counter() - started,
        "merge_diagnostic": merge_diag,
        "train_summaries": train_summaries,
        "results": results,
        "comparisons": comparisons,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n================ STAGE 1B-0 VERIFY SUMMARY ================", flush=True)
    print("[0A M3 v2 Update Audit]", flush=True)
    for row in m3_summary.get("update_audit", []):
        print(
            f"  r{row['round']:03d} accepted={row['accepted']} reason={row['reason']} "
            f"raw={row['n_raw_rules']} kept={row['n_rules']} tok={row['approx_tokens']}",
            flush=True,
        )
    print("[0A M3 v2 Held-out 80 pairs]", flush=True)
    for k, v in m3_summary["heldout_80_diag"].items():
        print(
            f"  {k:28s} acc={v['acc_sdpo_adv']:.4f} auc={v['auc_sdpo_adv']:.4f} margin={v['mean_margin_adv']:.4f}",
            flush=True,
        )
    print("\n[0C / B1 / Merge Creative 448 Unseen]", flush=True)
    for name, r in results.items():
        ov = f"{r['overall_mean']:.4f}" if r.get("overall_mean") is not None else "N/A"
        bov = f"{r['bare_overall_mean']:.4f}" if r.get("bare_overall_mean") is not None else "N/A"
        gn = f"{r['mean_grad_norm_last20']:.3f}" if r.get("mean_grad_norm_last20") is not None else "N/A"
        kl = f"{r['final_loss_kl']:.3f}" if r.get("final_loss_kl") is not None else "N/A"
        print(
            f"  {name:34s} IF={r['mean']:.4f} ov={ov} bare_ov={bov} "
            f"scored={r['scored']}/{r['planned']} empty={r['empty_rate']:.4f} "
            f"rep4={r['rep_4_mean']:.4f} d2={r['distinct_2']:.4f} gn={gn} kl={kl}",
            flush=True,
        )
    print("===========================================================", flush=True)


def run_only_0a_v3(args) -> None:
    started = time.perf_counter()
    out_root = Path(args.output_dir)
    dir_0a = out_root / args.m3_subdir
    unseen_questions = split_questions(args.eval_data_file, args.training_queries, split="unseen")
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    print(f"\n=== Stage 1B-0 Verify 0A v3 ({args.m3_subdir}) ===", flush=True)
    m3_summary = run_0a_m3_diag(model, tokenizer, args.data_file, dir_0a)
    final_rubric = str(m3_summary.get("final_rubric_r100") or "").strip()
    if not final_rubric:
        raise RuntimeError(f"{args.m3_subdir} produced an empty final_rubric_r100")

    auto_m3_fn = lambda q: teacher_user(q, guideline=final_rubric, mode="guideline_induced")
    with disable_lora(model):
        rows, health = generate_batched_custom(
            model,
            tokenizer,
            unseen_questions,
            prompt_fn=auto_m3_fn,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            desc="online_icl_auto_m3_v3",
        )
    with (dir_0a / "online_icl_auto_m3_v3.responses.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    score_rows = make_score_rows(unseen_questions, {r["question_id"]: r["response"] for r in rows})
    evaluator = PersonalizationRMEvaluator(
        attribute="creative",
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    scored_creative = score_groups_with_overall(evaluator, score_rows, bare_prompt=False)[0]
    scored_bare = score_groups_with_overall(evaluator, score_rows, bare_prompt=True)[0]
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    comparisons = {}
    for ref_name, ref_path in (STAGE0_SCORE_REFS[0], STAGE0_SCORE_REFS[3]):
        if Path(ref_path).is_file():
            ref_rows = extract_tpop_scores(ref_path, unseen_questions)
            _, paired = compare_scores(ref_rows, scored_creative)
            comparisons[f"vs_{ref_name}"] = paired

    icl_eval = {
        "m3_subdir": args.m3_subdir,
        "final_rubric_r100": final_rubric,
        "elapsed_sec": time.perf_counter() - started,
        **summarize_scores(scored_creative),
        "overall_mean": _mean_overall(scored_creative),
        "bare_overall_mean": _mean_overall(scored_bare),
        **health,
        "comparisons": comparisons,
    }
    (dir_0a / "icl_eval.json").write_text(json.dumps(icl_eval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[0A:v3:icl] IF={icl_eval['mean']:.4f} ov={icl_eval['overall_mean']:.4f} "
        f"bare_ov={icl_eval['bare_overall_mean']:.4f} d2={icl_eval['distinct_2']:.4f} rep4={icl_eval['rep_4_mean']:.4f}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1B Stage 1B-0 follow-up verification (Zero-API)")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--data_file", default=DEFAULT_PREFERENCES)
    parser.add_argument("--eval_data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--output_dir", default="outputs/phase1b_stage0_verify")
    parser.add_argument("--m3_subdir", default="0a_m3_diag_v3")
    parser.add_argument("--only_0a_v3", action="store_true")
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
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.only_0a_v3:
        run_only_0a_v3(args)
    else:
        run_verify(args)


if __name__ == "__main__":
    main()
