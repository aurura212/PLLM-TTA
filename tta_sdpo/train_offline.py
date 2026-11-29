"""Phase 1A offline simulated-online LoRA trainer (zero API calls)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tta_sdpo.diag_teacher import (
    ALLOWED_MODEL,
    DEFAULT_PREFERENCES,
    GUIDELINE_INDUCED,
    GUIDELINE_SHORT,
    align_response,
    teacher_user,
)
from tta_sdpo.lora import count_parameters, disable_lora, inject_lora, lora_parameters, save_lora_checkpoint
from tta_sdpo.losses import dpo_loss, sequence_sum_logprob, student_teacher_topk_jsd, topk_kl_anchor

METHOD_CHOICES = ("online_dpo", "nlf_only", "sdpo_hybrid")
GUIDELINE_MODES = ("induced", "short")


def resolve_guideline(mode: str) -> str:
    if mode == "induced":
        return GUIDELINE_INDUCED
    if mode == "short":
        return GUIDELINE_SHORT
    raise ValueError(f"Unknown guideline_mode: {mode}")


def load_offline_stream(
    data_file: str | Path,
    attribute: str = "creative",
    guideline_mode: str = "induced",
) -> tuple[list[dict], int]:
    """Load offline interaction stream preserving original arrival order.

    r1/r2 are always stripped of the attribute instruction. label is stored only
    for methods that explicitly consume A/B feedback.
    """
    from judger import PREFERENCE_ATTRIBUTES

    instruction = PREFERENCE_ATTRIBUTES[attribute]
    guideline = resolve_guideline(guideline_mode)
    records: list[dict] = []
    skipped = 0
    with Path(data_file).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            y1 = raw.get("y1") or ""
            y2 = raw.get("y2") or ""
            pos1 = y1.find(instruction)
            pos2 = y2.find(instruction)
            label = raw.get("label")
            if pos1 < 0 or pos2 < 0 or label not in (0, 1):
                skipped += 1
                continue
            query = y1[:pos1].strip()
            r1 = y1[pos1 + len(instruction) :].strip()
            r2 = y2[pos2 + len(instruction) :].strip()
            if not query or not r1 or not r2:
                skipped += 1
                continue
            records.append(
                {
                    "id": int(raw.get("query_index", line_number - 1)),
                    "query": query,
                    "r1": r1,
                    "r2": r2,
                    "label": int(label),
                    "guideline": guideline,
                }
            )
    records.sort(key=lambda item: item["id"])
    return records, skipped


def _prepare_pair(tokenizer, record: dict, need_teacher: bool) -> dict:
    """Pre-tokenize both candidate responses with student and optional teacher prompts."""
    if record["label"] == 0:
        win_text, lose_text = record["r1"], record["r2"]
    else:
        win_text, lose_text = record["r2"], record["r1"]

    prepared = {
        "id": record["id"],
        "r1_student": align_response(tokenizer, record["query"], record["r1"]),
        "r2_student": align_response(tokenizer, record["query"], record["r2"]),
        "win_student": align_response(tokenizer, record["query"], win_text),
        "lose_student": align_response(tokenizer, record["query"], lose_text),
    }
    if need_teacher:
        t_user = teacher_user(record["query"], guideline=record["guideline"], mode="guideline_induced")
        r1_t = align_response(tokenizer, t_user, record["r1"])
        r2_t = align_response(tokenizer, t_user, record["r2"])
        if r1_t["response_ids"] != prepared["r1_student"]["response_ids"]:
            raise AssertionError(f"Student/teacher response tokenization mismatch on id={record['id']} r1")
        if r2_t["response_ids"] != prepared["r2_student"]["response_ids"]:
            raise AssertionError(f"Student/teacher response tokenization mismatch on id={record['id']} r2")
        prepared["r1_teacher"] = r1_t
        prepared["r2_teacher"] = r2_t
        prepared["win_teacher"] = r1_t if record["label"] == 0 else r2_t
        prepared["lose_teacher"] = r2_t if record["label"] == 0 else r1_t
    return prepared


def _response_logits(model, aligned: dict, device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def compute_sample_losses(
    model,
    sample: dict,
    method: str,
    device: torch.device,
    topk: int = 100,
    beta_dpo: float = 0.1,
    lambda_dpo: float = 0.2,
    beta_kl: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-sample scalar loss and diagnostic metrics.

    In nlf_only mode, only unordered (r1, r2) alignments are read; label/win/lose
    are never accessed.
    """
    use_sdpo = method in ("nlf_only", "sdpo_hybrid")
    use_dpo = method in ("online_dpo", "sdpo_hybrid")

    if method == "nlf_only":
        pairs = (
            ("r1", sample["r1_student"], sample["r1_teacher"]),
            ("r2", sample["r2_student"], sample["r2_teacher"]),
        )
    else:
        pairs = (
            ("win", sample["win_student"], sample.get("win_teacher")),
            ("lose", sample["lose_student"], sample.get("lose_teacher")),
        )

    jsd_terms = []
    kl_terms = []
    policy_lps = {}
    ref_lps = {}

    for role, stu_aligned, tea_aligned in pairs:
        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, stu_aligned, device)
            if use_dpo:
                ref_lps[role] = sequence_sum_logprob(ref_logits, stu_aligned["response_ids"])
            teacher_logits = _response_logits(model, tea_aligned, device) if use_sdpo else None

        policy_logits = _response_logits(model, stu_aligned, device)
        if use_dpo:
            policy_lps[role] = sequence_sum_logprob(policy_logits, stu_aligned["response_ids"])
        if use_sdpo:
            jsd_terms.append(student_teacher_topk_jsd(policy_logits, teacher_logits, topk=topk))
        if beta_kl > 0:
            kl_terms.append(topk_kl_anchor(policy_logits, ref_logits, topk=topk))

    zero = torch.zeros((), device=device, dtype=torch.float32)
    loss_sdpo = torch.stack(jsd_terms).mean() if jsd_terms else zero
    loss_kl = torch.stack(kl_terms).mean() if kl_terms else zero
    if use_dpo:
        loss_dpo = dpo_loss(
            policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo
        )
    else:
        loss_dpo = zero

    total = zero
    if use_sdpo:
        total = total + loss_sdpo
    if use_dpo:
        weight = lambda_dpo if method == "sdpo_hybrid" else 1.0
        total = total + weight * loss_dpo
    if beta_kl > 0:
        total = total + beta_kl * loss_kl

    metrics = {
        "loss": float(total.detach()),
        "loss_sdpo": float(loss_sdpo.detach()),
        "loss_dpo": float(loss_dpo.detach()),
        "loss_kl": float(loss_kl.detach()),
    }
    return total, metrics


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    return 1.0


def train_online_stream(
    model,
    tokenizer,
    records: list[dict],
    method: str,
    output_dir: str | Path,
    *,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    steps_per_round: int = 2,
    replay_k: int = 3,
    warmup_steps: int = 10,
    grad_clip: float = 1.0,
    topk: int = 100,
    beta_dpo: float = 0.1,
    lambda_dpo: float = 0.2,
    beta_kl: float = 0.05,
    save_rounds: tuple[int, ...] = (0, 10, 20, 40, 60, 100),
    seed: int = 42,
    max_rounds: int | None = None,
) -> dict:
    """Run simulated-online replay training on a stream of interactions."""
    if method not in METHOD_CHOICES:
        raise ValueError(f"Unknown method={method!r}; expected one of {METHOD_CHOICES}")

    started = time.perf_counter()
    out_path = Path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    need_teacher = method in ("nlf_only", "sdpo_hybrid")
    prepared = [_prepare_pair(tokenizer, rec, need_teacher=need_teacher) for rec in records]
    if max_rounds is not None:
        prepared = prepared[:max_rounds]

    params = lora_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = len(prepared) * steps_per_round
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_multiplier(step, total_steps, warmup_steps),
    )

    save_set = set(save_rounds)
    saved_checkpoints: dict[int, str] = {}
    if 0 in save_set:
        ckpt_path = save_lora_checkpoint(
            model, ckpt_dir / "round_000.pt", metadata={"round": 0, "method": method}
        )
        saved_checkpoints[0] = str(ckpt_path)

    model.train()
    replay_pool: list[dict] = []
    round_logs: list[dict] = []

    for round_idx, current in enumerate(prepared, start=1):
        round_metrics = {"round": round_idx, "id": current["id"], "loss": 0.0, "loss_sdpo": 0.0, "loss_dpo": 0.0, "loss_kl": 0.0, "grad_norm": 0.0}
        for _ in range(steps_per_round):
            history = (
                rng.sample(replay_pool, min(replay_k, len(replay_pool)))
                if replay_pool and replay_k > 0
                else []
            )
            batch = [current] + history
            optimizer.zero_grad(set_to_none=True)
            scale = 1.0 / len(batch)
            step_stats = {"loss": 0.0, "loss_sdpo": 0.0, "loss_dpo": 0.0, "loss_kl": 0.0}
            for sample in batch:
                sample_loss, stats = compute_sample_losses(
                    model,
                    sample,
                    method=method,
                    device=device,
                    topk=topk,
                    beta_dpo=beta_dpo,
                    lambda_dpo=lambda_dpo,
                    beta_kl=beta_kl,
                )
                (sample_loss * scale).backward()
                for key in step_stats:
                    step_stats[key] += stats[key] * scale

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
            optimizer.step()
            scheduler.step()
            for key in step_stats:
                round_metrics[key] += step_stats[key] / steps_per_round
            round_metrics["grad_norm"] += grad_norm / steps_per_round

        replay_pool.append(current)
        round_logs.append(round_metrics)

        if round_idx in save_set:
            ckpt_path = save_lora_checkpoint(
                model,
                ckpt_dir / f"round_{round_idx:03d}.pt",
                metadata={"round": round_idx, "method": method, "lr": lr},
            )
            saved_checkpoints[round_idx] = str(ckpt_path)

        if round_idx % 10 == 0 or round_idx == len(prepared):
            print(
                f"[{method}] round {round_idx}/{len(prepared)} "
                f"loss={round_metrics['loss']:.4f} sdpo={round_metrics['loss_sdpo']:.4f} "
                f"dpo={round_metrics['loss_dpo']:.4f} kl={round_metrics['loss_kl']:.4f} "
                f"gnorm={round_metrics['grad_norm']:.3f}",
                flush=True,
            )

    with (out_path / "train_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in round_logs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "method": method,
        "n_rounds": len(prepared),
        "steps_per_round": steps_per_round,
        "replay_k": replay_k,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "grad_clip": grad_clip,
        "topk": topk,
        "beta_dpo": beta_dpo,
        "lambda_dpo": lambda_dpo,
        "beta_kl": beta_kl,
        "seed": seed,
        "param_counts": count_parameters(model),
        "saved_checkpoints": {str(k): v for k, v in sorted(saved_checkpoints.items())},
        "final_loss": round_logs[-1]["loss"] if round_logs else None,
        "final_loss_sdpo": round_logs[-1]["loss_sdpo"] if round_logs else None,
        "final_loss_dpo": round_logs[-1]["loss_dpo"] if round_logs else None,
        "final_loss_kl": round_logs[-1]["loss_kl"] if round_logs else None,
        "mean_loss_kl_last10": (
            sum(r["loss_kl"] for r in round_logs[-10:]) / len(round_logs[-10:]) if round_logs else None
        ),
        "elapsed_sec": time.perf_counter() - started,
    }
    (out_path / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_base_model(model_path: str, dtype_name: str, device: str):
    resolved = str(Path(model_path).resolve())
    if resolved != str(Path(ALLOWED_MODEL).resolve()):
        raise SystemExit(f"Phase 1A only runs on {ALLOWED_MODEL}, got {resolved}")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        torch_dtype=dtype,
        device_map={"": device},
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    return tokenizer, model


def parse_save_rounds(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    return tuple(sorted({int(part.strip()) for part in text.split(",") if part.strip()}))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1A offline LoRA simulated-online trainer")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--data_file", default=DEFAULT_PREFERENCES)
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--guideline_mode", choices=GUIDELINE_MODES, default="induced")
    parser.add_argument("--method", choices=METHOD_CHOICES, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--steps_per_round", type=int, default=2)
    parser.add_argument("--replay_k", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--beta_dpo", type=float, default=0.1)
    parser.add_argument("--lambda_dpo", type=float, default=0.2)
    parser.add_argument("--beta_kl", type=float, default=0.05)
    parser.add_argument("--save_rounds", default="0,10,20,40,60,100")
    parser.add_argument("--max_rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records, skipped = load_offline_stream(args.data_file, args.attribute, args.guideline_mode)
    if not records:
        raise SystemExit("No training records loaded")
    print(f"Loaded {len(records)} interaction records (skipped={skipped})", flush=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    replaced = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    counts = count_parameters(model)
    print(
        f"Injected LoRA into {len(replaced)} linear layers "
        f"(trainable={counts['trainable']:,} / {counts['total']:,})",
        flush=True,
    )
    summary = train_online_stream(
        model,
        tokenizer,
        records,
        args.method,
        args.output_dir,
        lr=args.lr,
        weight_decay=args.weight_decay,
        steps_per_round=args.steps_per_round,
        replay_k=args.replay_k,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        topk=args.topk,
        beta_dpo=args.beta_dpo,
        lambda_dpo=args.lambda_dpo,
        beta_kl=args.beta_kl,
        save_rounds=parse_save_rounds(args.save_rounds),
        seed=args.seed,
        max_rounds=args.max_rounds,
    )
    print(json.dumps({"output_dir": args.output_dir, **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
