"""Stage 1: MathDial 20-round nlf_only online LoRA training reusing tta_sdpo.train_online."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch

from tta_sdpo.diag_teacher import ALLOWED_MODEL
from tta_sdpo.lora import inject_lora
from tta_sdpo.mathdial_data import DEFAULT_SPLITS_DIR, VALID_STUDENTS, get_student_persona, load_jsonl
from tta_sdpo.mathdial_user import MathDialUserClient
from tta_sdpo.online_user import DEFAULT_USER_MODEL
from tta_sdpo.train_offline import load_base_model, parse_save_rounds
from tta_sdpo.train_online import run_online_training


def build_health_audit(output_dir: str | Path) -> dict[str, Any]:
    """Audit rubric validity and actual LoRA update rounds after training."""
    out_path = Path(output_dir)
    summary = json.loads((out_path / "train_summary.json").read_text(encoding="utf-8"))
    metrics_rows = load_jsonl(out_path / "train_metrics.jsonl")
    updated_rounds = [int(r["round"]) for r in metrics_rows if r.get("updated")]
    rubric_active_rounds = [int(r["round"]) for r in metrics_rows if r.get("rubric_active")]
    sdpo_losses = [float(r["loss_sdpo"]) for r in metrics_rows if r.get("updated")]
    grad_norms = [float(r["grad_norm"]) for r in metrics_rows if r.get("updated")]

    audit = {
        "student": summary.get("attribute"),
        "n_rounds": summary.get("n_rounds"),
        "nonempty_critiques": summary.get("nonempty_critiques"),
        "m3_updates_attempted": summary.get("m3_updates_attempted"),
        "m3_updates_accepted": summary.get("m3_updates_accepted"),
        "rubric_active_count": len(rubric_active_rounds),
        "updated_true_count": len(updated_rounds),
        "first_updated_round": updated_rounds[0] if updated_rounds else None,
        "mean_loss_sdpo_updated": (sum(sdpo_losses) / len(sdpo_losses)) if sdpo_losses else None,
        "mean_grad_norm_updated": (sum(grad_norms) / len(grad_norms)) if grad_norms else None,
        "final_rubric": summary.get("final_rubric", ""),
        "healthy": bool(
            summary.get("final_rubric", "").strip()
            and len(updated_rounds) >= max(1, int(summary.get("n_rounds", 20)) // 2)
        ),
    }
    (out_path / "health_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MathDial 20-round nlf_only SDPO trainer")
    parser.add_argument("--student", choices=VALID_STUDENTS, required=True)
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--adapt_file", default=str(DEFAULT_SPLITS_DIR / "adapt_20.jsonl"))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--api_cache_dir", default=None)
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--api_sleep_time", type=float, default=0.25)
    parser.add_argument("--m3_update_rounds", default="2,4,7,11,16,20")
    parser.add_argument("--m3_anchor_comments", type=int, default=8)
    parser.add_argument("--m3_max_rules", type=int, default=4)
    parser.add_argument("--m3_max_tokens", type=int, default=110)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lr_schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--min_lr_ratio", type=float, default=0.2)
    parser.add_argument("--steps_per_round", type=int, default=3)
    parser.add_argument("--replay_k", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=4)
    parser.add_argument("--beta_kl", type=float, default=0.015)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--save_rounds", default="0,10,20")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    persona = get_student_persona(args.student)
    records = load_jsonl(args.adapt_file)
    queries = [r["tutor_query"] for r in records]
    records_by_query = {r["tutor_query"]: r for r in records}

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = args.api_cache_dir or str(out_path / "api_cache")

    user_client = MathDialUserClient(
        records_by_query,
        model=args.user_model,
        base_url=args.api_base_url,
        cache_dir=cache_dir,
        sleep_time=args.api_sleep_time,
    )

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    try:
        run_online_training(
            model,
            tokenizer,
            queries,
            user_client,
            out_path,
            attribute=persona["id"],
            method="nlf_only",
            rollout_mode="mixed_support",
            m3_update_rounds=parse_save_rounds(args.m3_update_rounds),
            m3_anchor_comments=args.m3_anchor_comments,
            m3_max_rules=args.m3_max_rules,
            m3_max_tokens=args.m3_max_tokens,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
            min_lr_ratio=args.min_lr_ratio,
            steps_per_round=args.steps_per_round,
            replay_k=args.replay_k,
            warmup_steps=args.warmup_steps,
            beta_kl=args.beta_kl,
            max_new_tokens=args.max_new_tokens,
            save_rounds=parse_save_rounds(args.save_rounds),
            resume=not args.no_resume,
            seed=args.seed,
            max_rounds=len(queries),
        )
        audit = build_health_audit(out_path)
        print(f"[mathdial-train:{persona['id']}] HEALTH AUDIT:\n{json.dumps(audit, ensure_ascii=False, indent=2)}", flush=True)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
