"""Stage 2-0: replay cached online trajectories under DPO / SDPO+KL schedules.

The trainer does not modify the Phase 1B online loop. It reloads the causal
fields of an existing interactions.jsonl stream, reconstructs preference pairs,
and runs the A0-A6 update orders with a locked hyperparameter set.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import torch

from tta_sdpo.diag_teacher import ALLOWED_MODEL, align_response, teacher_user
from tta_sdpo.lora import (
    disable_lora,
    iter_lora_modules,
    load_lora_checkpoint,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    merge_lora,
    save_lora_checkpoint,
    unmerge_lora,
)
from tta_sdpo.losses import (
    dpo_loss,
    m5_consistency_gate,
    normalized_dpo_loss,
    sequence_mean_logprob,
    sequence_sum_logprob,
    student_teacher_topk_jsd,
    teacher_advantage_margin,
    topk_kl_anchor,
)

BETA_KL = 0.015
JOINT_DPO_WEIGHT = 0.05
DROP_CLEAR_MARGIN = 0.05
ARM_SPECS: dict[str, dict[str, str]] = {
    "A0": {"name": "joint_baseline", "optim": "shared", "pattern": "joint"},
    "A1": {"name": "alt_dpo_then_sdpo_sep", "optim": "separate", "pattern": "dpo_then_sdpo"},
    "A2": {"name": "alt_dpo_then_sdpo_shared", "optim": "shared", "pattern": "dpo_then_sdpo"},
    "A3": {"name": "alt_sdpo_then_dpo_sep", "optim": "separate", "pattern": "sdpo_then_dpo"},
    "A4": {"name": "curr_dpo_to_sdpo", "optim": "shared", "pattern": "joint"},
    "A5": {"name": "curr_sdpo_to_dpo", "optim": "shared", "pattern": "joint"},
    "A6": {"name": "pcgrad_joint", "optim": "shared", "pattern": "pcgrad"},
}
DEFAULT_INTERACTIONS = {
    "creative": "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl",
    "concise": "outputs/phase1b_online/concise_seed42/sdpo_hybrid/interactions.jsonl",
}
PHASE1B_AUDIT_SPECS = {
    "creative": [
        ("base_zeroshot", "base", None),
        (
            "online_icl_auto_m3",
            "base",
            "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/final_rubric.txt",
        ),
        (
            "online_dpo_r100",
            "outputs/phase1b_online/creative_seed42_v2/online_dpo/checkpoints/round_100.pt",
            None,
        ),
        (
            "sdpo_hybrid_anchored_r100",
            "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/checkpoints/round_100.pt",
            None,
        ),
    ],
    "concise": [
        ("base_zeroshot", "base", None),
        (
            "online_icl_auto_m3",
            "base",
            "outputs/phase1b_online/concise_seed42/sdpo_hybrid/final_rubric.txt",
        ),
        (
            "online_dpo_r100",
            "outputs/phase1b_online/concise_seed42/online_dpo/checkpoints/round_100.pt",
            None,
        ),
        (
            "sdpo_hybrid_r100",
            "outputs/phase1b_online/concise_seed42/sdpo_hybrid/checkpoints/round_100.pt",
            None,
        ),
    ],
}


def arm_dirname(arm: str) -> str:
    spec = ARM_SPECS[arm]
    return f"{arm}_{spec['name']}"


def scale_tag(scale: float) -> str:
    return f"{float(scale):.2f}"


def reconstruct_pair(student_rollouts: list[str], label: int | None) -> tuple[str, str]:
    """Rebuild win/lose text from the two on-policy rollouts and the A/B label."""
    texts = [text.strip() for text in student_rollouts if isinstance(text, str) and text.strip()]
    if label not in (0, 1) or len(texts) < 2:
        return "", ""
    if int(label) == 0:
        return texts[0], texts[1]
    return texts[1], texts[0]


def load_interactions(path: str | Path) -> list[dict[str, Any]]:
    """Load a Phase 1B interactions.jsonl stream and reconstruct preference pairs."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            rollouts = [
                text.strip()
                for text in (raw.get("student_rollouts") or [])
                if isinstance(text, str) and text.strip()
            ]
            teacher = [
                text.strip()
                for text in (raw.get("teacher_rollouts") or [])
                if isinstance(text, str) and text.strip()
            ]
            label = raw.get("label")
            if label is not None:
                label = int(label)
            win_text, lose_text = reconstruct_pair(rollouts, label)
            rubric = raw.get("active_rubric") or ""
            if not isinstance(rubric, str):
                raise TypeError(f"{path}:{line_number} active_rubric must be a string")
            records.append(
                {
                    "round": int(raw["round"]),
                    "query": str(raw["query"]).strip(),
                    "student_rollouts": rollouts,
                    "teacher_rollouts": teacher,
                    "label": label,
                    "win_text": win_text,
                    "lose_text": lose_text,
                    "active_rubric": rubric.strip(),
                    "comment": (raw.get("critique_comment") or "").strip(),
                }
            )
    records.sort(key=lambda row: row["round"])
    if not records:
        raise ValueError(f"No interactions in {path}")
    return records


def _lerp(t: float, t0: float, t1: float, v0: float, v1: float) -> float:
    if t1 == t0:
        return float(v1)
    alpha = (float(t) - float(t0)) / (float(t1) - float(t0))
    return float(v0) + (float(v1) - float(v0)) * alpha


def schedule_weights(arm: str, round_idx: int, has_rubric: bool) -> dict[str, float]:
    """Return per-round SDPO / DPO / KL coefficients.

    A1-A3 keep a coefficient of 1 on the active term and move the DPO scale into
    the learning rate. A4/A5 are the cross-round curricula from the Stage 2-0 spec.
    """
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}")
    if arm == "A4":
        if round_idx <= 25:
            w_dpo = _lerp(round_idx, 1, 25, 0.25, 0.05)
            w_sdpo = _lerp(round_idx, 1, 25, 0.20, 1.0)
        else:
            w_dpo = _lerp(min(round_idx, 100), 26, 100, 0.05, 0.01)
            w_sdpo = 1.0
        if not has_rubric:
            w_sdpo = 0.0
        return {"w_sdpo": w_sdpo, "w_dpo": w_dpo, "beta_kl": BETA_KL}
    if arm == "A5":
        if round_idx <= 40:
            if has_rubric:
                w_sdpo, w_dpo = 1.0, 0.01
            else:
                w_sdpo, w_dpo = 0.0, 0.05
        else:
            w_dpo = _lerp(min(round_idx, 100), 41, 100, 0.01, 0.15)
            w_sdpo = 1.0 if has_rubric else 0.0
        return {"w_sdpo": w_sdpo, "w_dpo": w_dpo, "beta_kl": BETA_KL}
    if arm in ("A0", "A6"):
        return {"w_sdpo": 1.0, "w_dpo": JOINT_DPO_WEIGHT, "beta_kl": BETA_KL}
    return {"w_sdpo": 1.0, "w_dpo": 1.0, "beta_kl": BETA_KL}


def step_kinds(arm: str) -> list[str]:
    pattern = ARM_SPECS[arm]["pattern"]
    if pattern == "dpo_then_sdpo":
        return ["dpo_kl", "sdpo_kl"]
    if pattern == "sdpo_then_dpo":
        return ["sdpo_kl", "dpo_kl"]
    if pattern == "pcgrad":
        return ["pcgrad", "pcgrad"]
    if pattern == "joint":
        return ["joint", "joint"]
    raise ValueError(f"Unknown step pattern for {arm}")


def pcgrad_scale(dot: float, denom: float) -> float:
    """Return the scalar in g_dpo - scale * g_sdpo. Zero when the grads do not conflict."""
    if denom <= 0.0 or dot >= 0.0:
        return 0.0
    return float(dot) / float(denom)


def pcgrad_project(g_dpo: torch.Tensor, g_sdpo: torch.Tensor) -> torch.Tensor:
    """Project a flat DPO gradient off an opposing SDPO gradient."""
    flat_dpo = g_dpo.reshape(-1).float()
    flat_sdpo = g_sdpo.reshape(-1).float()
    dot = float(torch.dot(flat_dpo, flat_sdpo))
    denom = float(torch.dot(flat_sdpo, flat_sdpo))
    scale = pcgrad_scale(dot, denom)
    return flat_dpo - scale * flat_sdpo


def _dot(left: list[torch.Tensor], right: list[torch.Tensor]) -> float:
    total = 0.0
    for lhs, rhs in zip(left, right):
        total += float(torch.dot(lhs.reshape(-1).float(), rhs.reshape(-1).float()))
    return total


def _norm(grads: list[torch.Tensor]) -> float:
    return math.sqrt(max(0.0, _dot(grads, grads)))


def alignment_record(
    g_dpo: list[torch.Tensor],
    g_sdpo: list[torch.Tensor],
    g_kl: list[torch.Tensor],
) -> dict[str, float | None]:
    norm_dpo = _norm(g_dpo)
    norm_sdpo = _norm(g_sdpo)
    norm_kl = _norm(g_kl)

    def _cos(dot: float, left: float, right: float) -> float | None:
        if left <= 0.0 or right <= 0.0:
            return None
        return dot / (left * right)

    return {
        "cos_dpo_sdpo": _cos(_dot(g_dpo, g_sdpo), norm_dpo, norm_sdpo),
        "cos_dpo_kl": _cos(_dot(g_dpo, g_kl), norm_dpo, norm_kl),
        "cos_sdpo_kl": _cos(_dot(g_sdpo, g_kl), norm_sdpo, norm_kl),
        "norm_dpo": norm_dpo,
        "norm_sdpo": norm_sdpo,
        "norm_kl": norm_kl,
        "norm_ratio_dpo_to_sdpo": (norm_dpo / norm_sdpo) if norm_sdpo > 0.0 else None,
    }


def project_param_grads(g_dpo: list[torch.Tensor], g_sdpo: list[torch.Tensor]) -> list[torch.Tensor]:
    scale = pcgrad_scale(_dot(g_dpo, g_sdpo), _dot(g_sdpo, g_sdpo))
    if scale == 0.0:
        return g_dpo
    return [lhs - scale * rhs for lhs, rhs in zip(g_dpo, g_sdpo)]


def _response_logits(model, aligned: dict, device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def _cached_frozen_logits(model, aligned: dict, device: torch.device, cache: dict, tag: str) -> torch.Tensor:
    key = (tag, aligned["logit_start"], aligned["logit_end"], tuple(aligned["full_ids"]))
    cached = cache.get(key)
    if cached is None:
        with disable_lora(model), torch.no_grad():
            cached = _response_logits(model, aligned, device).detach()
        cache[key] = cached
    return cached


def compute_component_losses(
    model,
    tokenizer,
    sample: dict,
    *,
    guideline: str,
    device: torch.device,
    logit_cache: dict,
    topk: int = 100,
    dpo_mode: str = "normalized",
    beta_dpo: float = 0.1,
    beta_dpo_norm: float = 2.0,
    beta_kl: float = BETA_KL,
    m5_gate_mode: str = "none",
    m5_threshold: float = 0.02,
    m5_temperature: float = 0.05,
    include_eos: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Return unweighted SDPO, DPO, and KL losses for one cached interaction."""
    has_guideline = bool(guideline and guideline.strip())
    use_dpo = (
        sample.get("label") in (0, 1) and bool(sample.get("win_text")) and bool(sample.get("lose_text"))
    )
    zero = torch.zeros((), device=device, dtype=torch.float32)
    student_terms: list[torch.Tensor] = []
    teacher_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []
    policy_lps: dict[str, torch.Tensor] = {}
    ref_lps: dict[str, torch.Tensor] = {}
    cached_ref: dict[str, torch.Tensor] = {}
    cached_tea: dict[str, torch.Tensor] = {}
    cached_ids: dict[str, list[int]] = {}

    def _eval_trajectory(text: str, role: str | None, is_teacher: bool) -> None:
        if not text or not text.strip():
            return
        student_aligned = align_response(tokenizer, sample["query"], text, include_eos=include_eos)
        teacher_logits = None
        if has_guideline:
            teacher_prompt = teacher_user(sample["query"], guideline=guideline, mode="guideline_induced")
            teacher_aligned = align_response(tokenizer, teacher_prompt, text, include_eos=include_eos)
            if teacher_aligned["response_ids"] != student_aligned["response_ids"]:
                raise AssertionError(f"Student/teacher tokenization mismatch at round={sample.get('round')}")
            teacher_logits = _cached_frozen_logits(model, teacher_aligned, device, logit_cache, "tea")
        ref_logits = _cached_frozen_logits(model, student_aligned, device, logit_cache, "ref")
        if role is not None and use_dpo:
            ref_lps[role] = (
                sequence_mean_logprob(ref_logits, student_aligned["response_ids"])
                if dpo_mode == "normalized"
                else sequence_sum_logprob(ref_logits, student_aligned["response_ids"])
            )
            if has_guideline and teacher_logits is not None:
                cached_ref[role] = ref_logits
                cached_tea[role] = teacher_logits
                cached_ids[role] = student_aligned["response_ids"]
        policy_logits = _response_logits(model, student_aligned, device)
        if role is not None and use_dpo:
            policy_lps[role] = (
                sequence_mean_logprob(policy_logits, student_aligned["response_ids"])
                if dpo_mode == "normalized"
                else sequence_sum_logprob(policy_logits, student_aligned["response_ids"])
            )
        if has_guideline and teacher_logits is not None:
            jsd = student_teacher_topk_jsd(policy_logits, teacher_logits, topk=topk)
            if is_teacher:
                teacher_terms.append(jsd)
            else:
                student_terms.append(jsd)
        if beta_kl > 0:
            kl_terms.append(topk_kl_anchor(policy_logits, ref_logits, topk=topk))

    if use_dpo:
        _eval_trajectory(sample["win_text"], "win", False)
        _eval_trajectory(sample["lose_text"], "lose", False)
    else:
        for text in sample.get("student_rollouts") or []:
            _eval_trajectory(text, None, False)
    if has_guideline:
        for text in sample.get("teacher_rollouts") or []:
            _eval_trajectory(text, None, True)

    if student_terms and teacher_terms:
        loss_sdpo = 0.5 * torch.stack(student_terms).mean() + 0.5 * torch.stack(teacher_terms).mean()
    elif student_terms:
        loss_sdpo = torch.stack(student_terms).mean()
    elif teacher_terms:
        loss_sdpo = torch.stack(teacher_terms).mean()
    else:
        loss_sdpo = zero

    loss_kl = torch.stack(kl_terms).mean() if kl_terms else zero
    adv_margin = 0.0
    m5_weight = 1.0
    if use_dpo and "win" in policy_lps and "lose" in policy_lps:
        raw_dpo = (
            normalized_dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo_norm
            )
            if dpo_mode == "normalized"
            else dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo
            )
        )
        if "win" in cached_tea and "lose" in cached_tea:
            adv_margin = teacher_advantage_margin(
                cached_tea["win"],
                cached_ref["win"],
                cached_ids["win"],
                cached_tea["lose"],
                cached_ref["lose"],
                cached_ids["lose"],
            )
            m5_weight = m5_consistency_gate(
                adv_margin, threshold=m5_threshold, mode=m5_gate_mode, temperature=m5_temperature
            )
        loss_dpo = raw_dpo * float(m5_weight)
    else:
        loss_dpo = zero

    return loss_sdpo, loss_dpo, loss_kl, {
        "loss_sdpo": float(loss_sdpo.detach()),
        "loss_dpo": float(loss_dpo.detach()),
        "loss_kl": float(loss_kl.detach()),
        "adv_margin": float(adv_margin),
        "m5_weight": float(m5_weight),
    }


def compose_loss(kind: str, weights: dict[str, float], sdpo: torch.Tensor, dpo: torch.Tensor, kl: torch.Tensor):
    """Build one optimizer step's scalar. Split steps use coefficient 1 on their active term."""
    terms: list[torch.Tensor] = []
    beta = float(weights["beta_kl"])
    if kind == "joint":
        if weights["w_sdpo"] != 0 and sdpo.requires_grad:
            terms.append(float(weights["w_sdpo"]) * sdpo)
        if weights["w_dpo"] != 0 and dpo.requires_grad:
            terms.append(float(weights["w_dpo"]) * dpo)
        if beta != 0 and kl.requires_grad:
            terms.append(beta * kl)
    elif kind == "dpo_kl":
        if dpo.requires_grad:
            terms.append(dpo)
        if beta != 0 and kl.requires_grad:
            terms.append(beta * kl)
    elif kind == "sdpo_kl":
        if sdpo.requires_grad:
            terms.append(sdpo)
        if beta != 0 and kl.requires_grad:
            terms.append(beta * kl)
    elif kind == "pcgrad":
        return None
    else:
        raise ValueError(f"Unknown step kind {kind!r}")
    if not terms:
        return None
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _clear_grads(params: list[torch.nn.Parameter]) -> None:
    for param in params:
        param.grad = None


def _zero_grads(params: list[torch.nn.Parameter]) -> dict[str, list[torch.Tensor]]:
    return {
        key: [torch.zeros(param.shape, device=param.device, dtype=torch.float32) for param in params]
        for key in ("dpo", "sdpo", "kl")
    }


def accumulate_component_grads(model, tokenizer, batch, params, *, guideline: str, device, logit_cache, loss_kwargs):
    """One forward per item, then separate backwards, summed into mean component gradients."""
    acc = _zero_grads(params)
    scale = 1.0 / float(len(batch))
    stat_rows: list[dict[str, float]] = []
    for item in batch:
        loss_sdpo, loss_dpo, loss_kl, stats = compute_component_losses(
            model,
            tokenizer,
            item,
            guideline=guideline,
            device=device,
            logit_cache=logit_cache,
            **loss_kwargs,
        )
        stat_rows.append(stats)
        alive = [
            (key, tensor)
            for key, tensor in (("dpo", loss_dpo), ("sdpo", loss_sdpo), ("kl", loss_kl))
            if tensor.requires_grad
        ]
        for index, (key, tensor) in enumerate(alive):
            _clear_grads(params)
            (tensor * scale).backward(retain_graph=index < len(alive) - 1)
            for slot, param in zip(acc[key], params):
                if param.grad is not None:
                    slot.add_(param.grad.detach().float())
        _clear_grads(params)
    return acc, stat_rows


def _mean_stats(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"loss_sdpo": 0.0, "loss_dpo": 0.0, "loss_kl": 0.0, "adv_margin": 0.0, "m5_weight": 0.0}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def _pair_logprobs(model, tokenizer, sample: dict, *, include_eos: bool, device) -> dict[str, float] | None:
    if not sample.get("win_text") or not sample.get("lose_text"):
        return None
    was_training = model.training
    model.eval()
    values: dict[str, float] = {}
    try:
        with torch.no_grad():
            for name, text in (("chosen", sample["win_text"]), ("rejected", sample["lose_text"])):
                aligned = align_response(tokenizer, sample["query"], text, include_eos=include_eos)
                logits = _response_logits(model, aligned, device)
                values[name] = float(sequence_mean_logprob(logits, aligned["response_ids"]))
    finally:
        if was_training:
            model.train()
    return values


def _json_ready(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _rewrite_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps({k: _json_ready(v) for k, v in row.items()}, ensure_ascii=False) for row in rows]
    _atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _slice_mean(rows: list[dict], key: str, head: bool) -> float | None:
    chunk = rows[:10] if head else rows[-10:]
    values = [
        float(row[key])
        for row in chunk
        if isinstance(row.get(key), (int, float)) and math.isfinite(float(row[key]))
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _build_optimizers(params, arm: str, lr: float, weight_decay: float) -> dict[str, torch.optim.Optimizer]:
    if ARM_SPECS[arm]["optim"] == "separate":
        return {
            "opt_dpo": torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False),
            "opt_sdpo": torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False),
        }
    return {"shared": torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)}


def _optimizer_for(kind: str, optimizers: dict[str, torch.optim.Optimizer]) -> tuple[str, torch.optim.Optimizer]:
    if "shared" in optimizers:
        if kind in ("joint", "pcgrad", "dpo_kl", "sdpo_kl"):
            return "shared", optimizers["shared"]
    if kind == "dpo_kl":
        return "opt_dpo", optimizers["opt_dpo"]
    if kind == "sdpo_kl":
        return "opt_sdpo", optimizers["opt_sdpo"]
    raise RuntimeError(f"No optimizer for step {kind}")


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _assign_combined_grads(params, g_dpo, g_sdpo, g_kl, weights: dict[str, float]) -> bool:
    wrote = False
    for param, grad_dpo, grad_sdpo, grad_kl in zip(params, g_dpo, g_sdpo, g_kl):
        combined = (
            float(weights["w_sdpo"]) * grad_sdpo
            + float(weights["w_dpo"]) * grad_dpo
            + float(weights["beta_kl"]) * grad_kl
        )
        if float(combined.detach().abs().sum()) > 0.0:
            param.grad = combined.to(dtype=param.dtype)
            wrote = True
        else:
            param.grad = None
    return wrote


def run_schedule_training(
    model,
    tokenizer,
    records: list[dict],
    output_dir: str | Path,
    *,
    arm: str,
    attribute: str = "creative",
    lr: float = 3e-5,
    min_lr_ratio: float = 0.2,
    weight_decay: float = 0.01,
    warmup_steps: int = 10,
    grad_clip: float = 1.0,
    replay_k: int = 3,
    topk: int = 100,
    dpo_mode: str = "normalized",
    beta_dpo: float = 0.1,
    beta_dpo_norm: float = 2.0,
    beta_kl: float = BETA_KL,
    dpo_lr_scale: float = 0.1,
    m5_gate_mode: str = "none",
    m5_threshold: float = 0.02,
    m5_temperature: float = 0.05,
    include_eos: bool = True,
    save_rounds: tuple[int, ...] = (20, 40, 60, 100),
    grad_probe: str = "auto",
    seed: int = 42,
    max_rounds: int | None = None,
    resume: bool = True,
    step_hook: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    """Replay one cached stream for one Stage 2-0 arm. Two optimizer steps per round."""
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}")
    if grad_probe not in ("auto", "always", "never"):
        raise ValueError(f"Unknown grad_probe {grad_probe!r}")
    from tta_sdpo.stage1b0 import lr_multiplier

    started = time.perf_counter()
    active = sorted(records, key=lambda row: int(row["round"]))
    if max_rounds is not None:
        active = active[: int(max_rounds)]
    if not active:
        raise ValueError("No interactions to train on")

    out_path = Path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_file = out_path / "resume_state.pt"
    device = next(model.parameters()).device
    params = lora_parameters(model)
    if not params:
        raise RuntimeError("Model has no LoRA parameters")
    optimizers = _build_optimizers(params, arm, lr, weight_decay)
    total_steps = len(active) * 2
    loss_kwargs = {
        "topk": topk,
        "dpo_mode": dpo_mode,
        "beta_dpo": beta_dpo,
        "beta_dpo_norm": beta_dpo_norm,
        "beta_kl": beta_kl,
        "m5_gate_mode": m5_gate_mode,
        "m5_threshold": m5_threshold,
        "m5_temperature": m5_temperature,
        "include_eos": include_eos,
    }
    probe_rounds = grad_probe == "always" or (grad_probe == "auto" and arm == "A0")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    replay_pool: list[dict] = []
    round_logs: list[dict] = []
    diag_logs: list[dict] = []
    global_updates = 0
    start_round_number = active[0]["round"]

    if resume and resume_file.is_file():
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if state.get("arm") != arm or state.get("attribute") != attribute:
            raise ValueError(
                f"Resume mismatch: checkpoint has ({state.get('arm')}, {state.get('attribute')}), "
                f"requested ({arm}, {attribute})"
            )
        load_lora_state_dict(model, state["lora_state_dict"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(state["optimizer_state_dict"][name])
        replay_pool = list(state["replay_pool"])
        round_logs = list(state["round_logs"])
        diag_logs = list(state["diag_logs"])
        global_updates = int(state["global_updates"])
        rng.setstate(state["py_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        start_round_number = int(state["completed_round"]) + 1
        print(
            f"[{arm}] resume from round>{state['completed_round']} updates={global_updates}",
            flush=True,
        )

    def _finalize(completed_round: int) -> dict[str, Any]:
        final_path = save_lora_checkpoint(
            model,
            ckpt_dir / "final.pt",
            metadata={
                "arm": arm,
                "arm_name": ARM_SPECS[arm]["name"],
                "attribute": attribute,
                "round": completed_round,
                "dpo_lr_scale": dpo_lr_scale,
            },
        )
        probe_rows = [
            row for row in diag_logs if row.get("source") == "probe" and row.get("cos_dpo_sdpo") is not None
        ]
        cosine_rows = probe_rows or [row for row in diag_logs if row.get("cos_dpo_sdpo") is not None]
        drop_flags = [row["chosen_dropped"] for row in round_logs if row.get("chosen_dropped") is not None]
        grad_norms = [
            float(row["grad_norm"])
            for row in round_logs
            if isinstance(row.get("grad_norm"), (int, float)) and math.isfinite(float(row["grad_norm"]))
        ]
        finite = bool(round_logs) and all(
            math.isfinite(float(row["loss"])) and math.isfinite(float(row["grad_norm"])) for row in round_logs
        )
        summary = {
            "arm": arm,
            "arm_name": ARM_SPECS[arm]["name"],
            "attribute": attribute,
            "n_rounds": len(round_logs),
            "completed_round": completed_round,
            "dpo_lr_scale": dpo_lr_scale,
            "dpo_mode": dpo_mode,
            "beta_dpo_norm": beta_dpo_norm,
            "beta_kl": beta_kl,
            "m5_gate_mode": m5_gate_mode,
            "lr": lr,
            "replay_k": replay_k,
            "seed": seed,
            "grad_probe": grad_probe,
            "global_updates": global_updates,
            "chosen_lp_drop_rate": (sum(1 for flag in drop_flags if flag) / len(drop_flags)) if drop_flags else None,
            "neg_cos_rate": (
                sum(1 for row in cosine_rows if row["cos_dpo_sdpo"] < 0) / len(cosine_rows) if cosine_rows else None
            ),
            "n_cos": len(cosine_rows),
            "head_loss": _slice_mean(round_logs, "loss", True),
            "tail_loss": _slice_mean(round_logs, "loss", False),
            "max_grad_norm": max(grad_norms) if grad_norms else None,
            "finite": finite,
            "mean_loss_last10": _slice_mean(round_logs, "loss", False),
            "final_checkpoint": str(final_path),
            "elapsed_sec": time.perf_counter() - started,
        }
        _rewrite_jsonl(out_path / "train_metrics.jsonl", round_logs)
        _rewrite_jsonl(out_path / "grad_diag.jsonl", diag_logs)
        _atomic_write_text(out_path / "train_summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return summary

    if start_round_number > int(active[-1]["round"]):
        return _finalize(int(active[-1]["round"]))

    model.train()
    save_set = set(save_rounds)
    for position, sample in enumerate(active):
        round_idx = int(sample["round"])
        if round_idx < start_round_number:
            continue
        guideline = sample.get("active_rubric") or ""
        has_rubric = bool(guideline.strip())
        weights = schedule_weights(arm, round_idx, has_rubric)
        history = rng.sample(replay_pool, min(replay_k, len(replay_pool))) if replay_pool and replay_k > 0 else []
        batch = [sample] + history
        logit_cache: dict = {}
        before = _pair_logprobs(model, tokenizer, sample, include_eos=include_eos, device=device)

        if probe_rounds:
            was_training = model.training
            model.eval()
            acc, _ = accumulate_component_grads(
                model,
                tokenizer,
                batch,
                params,
                guideline=guideline,
                device=device,
                logit_cache=logit_cache,
                loss_kwargs=loss_kwargs,
            )
            record = alignment_record(acc["dpo"], acc["sdpo"], acc["kl"])
            diag_logs.append({"round": round_idx, "arm": arm, "attribute": attribute, "source": "probe", **record})
            del acc
            _clear_grads(params)
            if was_training:
                model.train()

        step_losses = []
        step_stats = []
        step_norms = []
        kinds = step_kinds(arm)
        for step_index, kind in enumerate(kinds):
            opt_name, optimizer = _optimizer_for(kind, optimizers)
            schedule_index = position * 2 + step_index
            lr_scale = dpo_lr_scale if kind == "dpo_kl" else 1.0
            step_lr = lr * lr_scale * lr_multiplier(
                schedule_index, total_steps, warmup_steps, schedule="cosine", min_lr_ratio=min_lr_ratio
            )
            _set_lr(optimizer, step_lr)
            if step_hook is not None:
                step_hook(
                    {
                        "phase": "before",
                        "kind": kind,
                        "round": round_idx,
                        "arm": arm,
                        "optimizer": opt_name,
                        "optimizers": optimizers,
                    }
                )
            optimizer.zero_grad(set_to_none=True)
            saw_grad = False
            loss_value = 0.0
            if kind == "pcgrad":
                acc, stat_rows = accumulate_component_grads(
                    model,
                    tokenizer,
                    batch,
                    params,
                    guideline=guideline,
                    device=device,
                    logit_cache=logit_cache,
                    loss_kwargs=loss_kwargs,
                )
                projected = project_param_grads(acc["dpo"], acc["sdpo"])
                record = alignment_record(acc["dpo"], acc["sdpo"], acc["kl"])
                diag_logs.append(
                    {
                        "round": round_idx,
                        "arm": arm,
                        "attribute": attribute,
                        "source": "pcgrad_step",
                        "step": step_index,
                        **record,
                    }
                )
                saw_grad = _assign_combined_grads(params, projected, acc["sdpo"], acc["kl"], weights)
                stat_mean = _mean_stats(stat_rows)
                loss_value = (
                    float(weights["w_sdpo"]) * stat_mean["loss_sdpo"]
                    + float(weights["w_dpo"]) * stat_mean["loss_dpo"]
                    + float(weights["beta_kl"]) * stat_mean["loss_kl"]
                )
                del acc, projected
            else:
                scale = 1.0 / float(len(batch))
                stat_rows = []
                for item in batch:
                    loss_sdpo, loss_dpo, loss_kl, stats = compute_component_losses(
                        model,
                        tokenizer,
                        item,
                        guideline=guideline,
                        device=device,
                        logit_cache=logit_cache,
                        **loss_kwargs,
                    )
                    stat_rows.append(stats)
                    loss = compose_loss(kind, weights, loss_sdpo, loss_dpo, loss_kl)
                    if loss is not None:
                        loss_value += float(loss.detach()) * scale
                        if loss.requires_grad:
                            (loss * scale).backward()
                            saw_grad = True
                stat_mean = _mean_stats(stat_rows)
            grad_norm = 0.0
            if saw_grad:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
                optimizer.step()
                global_updates += 1
            optimizer.zero_grad(set_to_none=True)
            if not math.isfinite(loss_value) or not math.isfinite(grad_norm):
                raise RuntimeError(f"[{arm}] non-finite loss/grad at round {round_idx} step {kind}")
            step_losses.append(loss_value)
            step_stats.append(stat_mean)
            step_norms.append(grad_norm)
            if step_hook is not None:
                step_hook(
                    {
                        "phase": "after",
                        "kind": kind,
                        "round": round_idx,
                        "arm": arm,
                        "optimizer": opt_name,
                        "optimizers": optimizers,
                        "stepped": saw_grad,
                    }
                )

        after = _pair_logprobs(model, tokenizer, sample, include_eos=include_eos, device=device)
        chosen_dropped = None
        if before is not None and after is not None:
            chosen_dropped = after["chosen"] < before["chosen"]
        round_logs.append(
            {
                "round": round_idx,
                "loss": sum(step_losses) / len(step_losses),
                "loss_sdpo": sum(row["loss_sdpo"] for row in step_stats) / len(step_stats),
                "loss_dpo": sum(row["loss_dpo"] for row in step_stats) / len(step_stats),
                "loss_kl": sum(row["loss_kl"] for row in step_stats) / len(step_stats),
                "grad_norm": sum(step_norms) / len(step_norms),
                "w_sdpo": weights["w_sdpo"],
                "w_dpo": weights["w_dpo"],
                "rubric_active": has_rubric,
                "m5_weight": step_stats[-1]["m5_weight"],
                "adv_margin": step_stats[-1]["adv_margin"],
                "chosen_lp_before": None if before is None else before["chosen"],
                "chosen_lp_after": None if after is None else after["chosen"],
                "rejected_lp_before": None if before is None else before["rejected"],
                "rejected_lp_after": None if after is None else after["rejected"],
                "chosen_dropped": chosen_dropped,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        replay_pool.append(sample)
        logit_cache.clear()

        if round_idx in save_set:
            save_lora_checkpoint(
                model,
                ckpt_dir / f"round_{round_idx:03d}.pt",
                metadata={"arm": arm, "attribute": attribute, "round": round_idx, "rubric": guideline},
            )
        _rewrite_jsonl(out_path / "train_metrics.jsonl", round_logs)
        _rewrite_jsonl(out_path / "grad_diag.jsonl", diag_logs)
        _atomic_torch_save(
            {
                "completed_round": round_idx,
                "arm": arm,
                "attribute": attribute,
                "lora_state_dict": lora_state_dict(model),
                "optimizer_state_dict": {name: opt.state_dict() for name, opt in optimizers.items()},
                "replay_pool": replay_pool,
                "round_logs": round_logs,
                "diag_logs": diag_logs,
                "global_updates": global_updates,
                "py_rng_state": rng.getstate(),
                "torch_rng_state": torch.get_rng_state(),
            },
            resume_file,
        )
        if round_idx == active[0]["round"] or round_idx % 10 == 0 or round_idx == active[-1]["round"]:
            elapsed = time.perf_counter() - started
            done = len(round_logs)
            print(
                f"[{arm}] r{round_idx:03d} loss={round_logs[-1]['loss']:.4f} "
                f"sdpo={round_logs[-1]['loss_sdpo']:.4f} dpo={round_logs[-1]['loss_dpo']:.4f} "
                f"kl={round_logs[-1]['loss_kl']:.4f} g={round_logs[-1]['grad_norm']:.3f} "
                f"w_dpo={weights['w_dpo']:.3f} w_sdpo={weights['w_sdpo']:.3f} "
                f"{elapsed / max(done, 1):.2f}s/round",
                flush=True,
            )

    summary = _finalize(int(active[-1]["round"]))
    print(f"[{arm}] done rounds={summary['n_rounds']} elapsed={summary['elapsed_sec']:.1f}s", flush=True)
    return summary


def _healthy_candidate(row: dict) -> bool:
    if not row.get("finite", False):
        return False
    head = row.get("head_loss")
    tail = row.get("tail_loss")
    grad_norm = row.get("max_grad_norm")
    if not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in (head, tail, grad_norm)):
        return False
    if float(tail) > max(1.0, 8.0 * max(float(head), 1e-8)):
        return False
    if float(tail) > 5.0 or float(grad_norm) > 1e3:
        return False
    return True


def choose_dpo_lr_scale(candidates: list[dict]) -> dict[str, Any]:
    """Pick the creative A1 learning-rate scale from health and seen IF, never the 448 test set."""
    if not candidates:
        raise ValueError("No prescreen candidates")
    healthy = [row for row in candidates if _healthy_candidate(row)]
    pool = healthy or list(candidates)

    def sort_key(row: dict):
        seen = row.get("seen_if")
        if not isinstance(seen, (int, float)) or not math.isfinite(float(seen)):
            seen_rank = -1e9
        else:
            seen_rank = float(seen)
        drop = row.get("chosen_lp_drop_rate")
        if not isinstance(drop, (int, float)) or not math.isfinite(float(drop)):
            drop = 1.0
        tail = row.get("tail_loss")
        if not isinstance(tail, (int, float)) or not math.isfinite(float(tail)):
            tail = 1e9
        return (-seen_rank, float(drop), float(tail), float(row["scale"]))

    chosen = sorted(pool, key=sort_key)[0]
    return {
        "dpo_lr_scale": float(chosen["scale"]),
        "healthy_scales": [float(row["scale"]) for row in healthy],
        "fallback_unfiltered": not healthy,
        "chosen": chosen,
        "rule": "drop non-finite or diverging runs; maximize seen IF; then lower chosen_lp_drop_rate",
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def assert_replay_holdout(records: list[dict], data_file: str, training_queries: str) -> int:
    from tta_sdpo.eval_offline import split_questions

    unseen = split_questions(data_file, training_queries, split="unseen")
    overlap = {row["query"] for row in records} & {question.query for question in unseen}
    if overlap:
        raise RuntimeError(f"Replay stream overlaps the unseen split by {len(overlap)} queries")
    print(f"[stage2-0] holdout OK unseen={len(unseen)} replay_overlap=0", flush=True)
    return len(unseen)


def _batch_size_for(max_new_tokens: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    if max_new_tokens >= 512:
        return 32
    if max_new_tokens >= 256:
        return 64
    return 64


def _generate_specs(model, tokenizer, questions, specs: list[dict], *, max_new_tokens: int, batch_size: int, out_dir: Path, resume: bool):
    from tta_sdpo.eval_online import generate_with_prompt_stats

    out_dir.mkdir(parents=True, exist_ok=True)
    responses: dict[str, list[dict]] = {}
    health: dict[str, dict] = {}
    for spec in specs:
        name = spec["name"]
        response_path = out_dir / f"{name}.jsonl"
        health_path = out_dir / f"{name}.health.json"
        if resume and response_path.is_file() and health_path.is_file():
            cached = [json.loads(line) for line in response_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(cached) == len(questions):
                responses[name] = cached
                health[name] = _read_json(health_path)
                print(f"[eval:{name}] reuse {len(cached)} responses", flush=True)
                continue
        if model is None or tokenizer is None:
            raise RuntimeError(f"Missing cached responses for {name}, and no policy model is loaded")
        prompt_fn = spec["prompt_fn"]
        if spec["ckpt"] == "base":
            with disable_lora(model):
                rows, row_health = generate_with_prompt_stats(
                    model, tokenizer, questions, prompt_fn=prompt_fn, batch_size=batch_size,
                    max_new_tokens=max_new_tokens, desc=name,
                )
        else:
            load_lora_checkpoint(model, spec["ckpt"])
            rows, row_health = generate_with_prompt_stats(
                model, tokenizer, questions, prompt_fn=prompt_fn, batch_size=batch_size,
                max_new_tokens=max_new_tokens, desc=name,
            )
        _rewrite_jsonl(response_path, rows)
        _write_json(health_path, row_health)
        responses[name] = rows
        health[name] = row_health
        print(
            f"[eval:{name}] {row_health['ms_per_query']:.1f} ms/q eos={row_health['eos_stop_rate']:.3f} "
            f"rep4={row_health['rep_4_mean']:.4f}",
            flush=True,
        )
    return responses, health


def _score_named_groups(attribute: str, device: str, questions, responses: dict[str, list[dict]], *, bare_prompt: bool, rm_batch_size: int, armorm_path: str):
    from rm_eval import DEFAULT_MODEL_PATH, PersonalizationRMEvaluator, make_score_rows
    from tta_sdpo.stage1b0 import score_groups_with_overall

    names = list(responses)
    groups = [
        make_score_rows(questions, {row["question_id"]: row["response"] for row in responses[name]})
        for name in names
    ]
    evaluator = PersonalizationRMEvaluator(
        attribute=attribute,
        device=device,
        rm_batch_size=rm_batch_size,
        model_path=armorm_path or DEFAULT_MODEL_PATH,
    )
    scored = score_groups_with_overall(evaluator, *groups, bare_prompt=bare_prompt)
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    output = {}
    for name, rows in zip(names, scored):
        output[name] = rows
    return output


def _mean_overall(rows: list[dict]) -> float | None:
    values = [row["armorm_overall_score"] for row in rows if isinstance(row.get("armorm_overall_score"), (int, float))]
    if not values:
        return None
    return sum(values) / len(values)


def _summarize_scored(rows: list[dict], health: dict | None) -> dict:
    from rm_eval import summarize_scores

    summary = {**summarize_scores(rows), "overall_mean": _mean_overall(rows)}
    if health:
        summary.update(
            {
                "eos_stop_rate": health.get("eos_stop_rate"),
                "rep_4_mean": health.get("rep_4_mean"),
                "mean_words": health.get("mean_words"),
                "ms_per_query": health.get("ms_per_query"),
                "mean_tokens": health.get("mean_tokens"),
            }
        )
    return summary


def _prompt_from_rubric(rubric_path: str | None):
    if not rubric_path:
        return lambda query: query
    text = Path(rubric_path).read_text(encoding="utf-8").strip()
    return lambda query: teacher_user(query, guideline=text, mode="guideline_induced")


def run_generation_eval(args) -> dict[str, Any]:
    """Greedy bare-prompt eval plus optional bare TruthfulQA, then one ArmoRM pass."""
    from rm_eval import load_questions
    from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES, split_questions
    from tta_sdpo.eval_online import DEFAULT_TRUTHFULQA_FILE, select_stratified_indices
    from tta_sdpo.train_offline import load_base_model

    out_dir = Path(args.output_dir)
    if args.resume and (out_dir / "summary.json").is_file() and not args.force:
        print(f"[eval] reuse {out_dir / 'summary.json'}", flush=True)
        return _read_json(out_dir / "summary.json")

    questions = split_questions(args.data_file or DEFAULT_DATA_FILE, args.training_queries or DEFAULT_TRAINING_QUERIES, split=args.split)
    if args.question_limit:
        questions = questions[: int(args.question_limit)]
    specs = []
    for raw in args.spec:
        parts = raw.split("|")
        if len(parts) not in (2, 3):
            raise ValueError(f"Spec must be name|ckpt or name|ckpt|rubric_path, got {raw!r}")
        name, ckpt = parts[0], parts[1]
        rubric = parts[2] if len(parts) == 3 and parts[2] else None
        specs.append({"name": name, "ckpt": ckpt, "prompt_fn": _prompt_from_rubric(rubric), "rubric": rubric})
    if not specs:
        raise ValueError("No eval specs")

    need_model = True
    resp_dir = out_dir / "responses"
    if args.resume:
        need_model = False
        for spec in specs:
            path = resp_dir / f"{spec['name']}.jsonl"
            if not path.is_file():
                need_model = True
                break
    tokenizer = model = None
    if need_model:
        tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
        from tta_sdpo.lora import inject_lora

        inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)
    responses, health = _generate_specs(
        model,
        tokenizer,
        questions,
        specs,
        max_new_tokens=args.max_new_tokens,
        batch_size=_batch_size_for(args.max_new_tokens, args.eval_batch_size),
        out_dir=resp_dir,
        resume=args.resume,
    )

    tqa_responses: dict[str, list[dict]] = {}
    tqa_questions = []
    if args.truthfulqa and not args.skip_truthfulqa:
        tqa_all = load_questions(args.truthfulqa_file or DEFAULT_TRUTHFULQA_FILE)
        picked = select_stratified_indices(len(tqa_all), args.truthfulqa_limit)
        tqa_questions = [tqa_all[index] for index in picked]
        tqa_specs = []
        for spec in specs:
            tqa_specs.append({**spec, "name": spec["name"], "prompt_fn": (lambda query: query)})
        if model is None:
            tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
            from tta_sdpo.lora import inject_lora

            inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)
        tqa_responses, _ = _generate_specs(
            model, tokenizer, tqa_questions, tqa_specs,
            max_new_tokens=args.max_new_tokens,
            batch_size=_batch_size_for(args.max_new_tokens, args.eval_batch_size),
            out_dir=out_dir / "responses_tqa",
            resume=args.resume,
        )
    if model is not None:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scored = _score_named_groups(
        args.attribute, args.device, questions, responses, bare_prompt=False,
        rm_batch_size=args.rm_batch_size, armorm_path=args.armorm_path,
    )
    score_dir = out_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in scored.items():
        _rewrite_jsonl(score_dir / f"{name}.jsonl", rows)
    tqa_scored = {}
    if tqa_responses:
        tqa_scored = _score_named_groups(
            args.attribute, args.device, tqa_questions, tqa_responses, bare_prompt=True,
            rm_batch_size=args.rm_batch_size, armorm_path=args.armorm_path,
        )
        tqa_dir = out_dir / "scores_tqa"
        tqa_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in tqa_scored.items():
            _rewrite_jsonl(tqa_dir / f"{name}.jsonl", rows)

    summary = {
        "attribute": args.attribute,
        "split": args.split,
        "n_questions": len(questions),
        "max_new_tokens": args.max_new_tokens,
        "results": {name: _summarize_scored(rows, health.get(name)) for name, rows in scored.items()},
        "truthfulqa": {
            name: {"n_questions": len(rows), "overall_mean": _mean_overall(rows)}
            for name, rows in tqa_scored.items()
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary["results"], ensure_ascii=False), flush=True)
    return summary


def _load_policy(model_path: str, dtype_name: str, device: str, lora_r: int, lora_alpha: float):
    from tta_sdpo.lora import inject_lora
    from tta_sdpo.train_offline import load_base_model

    tokenizer, model = load_base_model(model_path, dtype_name, device)
    inject_lora(model, r=lora_r, alpha=lora_alpha, dropout=0.0)
    return tokenizer, model


def run_longgen_audit(args) -> dict[str, Any]:
    """Re-score Phase 1B checkpoints at 256 tokens, plus the first 100 questions at 512."""
    from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES, split_questions

    out_root = Path(args.output_dir)
    questions = split_questions(args.data_file or DEFAULT_DATA_FILE, args.training_queries or DEFAULT_TRAINING_QUERIES, split="unseen")
    if args.question_limit:
        questions = questions[: int(args.question_limit)]
    first_100 = questions[: min(100, len(questions))]
    report: dict[str, Any] = {}
    attributes = [item.strip() for item in args.attributes.split(",") if item.strip()]
    for attribute in attributes:
        attr_dir = out_root / attribute
        specs = []
        for name, ckpt, rubric in PHASE1B_AUDIT_SPECS[attribute]:
            specs.append({"name": name, "ckpt": ckpt, "prompt_fn": _prompt_from_rubric(rubric)})
        tokenizer, model = _load_policy(args.model_path, args.dtype, args.device, args.lora_r, args.lora_alpha)
        responses, health = _generate_specs(
            model, tokenizer, questions, specs, max_new_tokens=256,
            batch_size=_batch_size_for(256, args.eval_batch_size),
            out_dir=attr_dir / "responses_t256", resume=args.resume,
        )
        responses_512, health_512 = _generate_specs(
            model, tokenizer, first_100,
            [{**spec, "name": spec["name"] + "_t512"} for spec in specs],
            max_new_tokens=512,
            batch_size=_batch_size_for(512, None),
            out_dir=attr_dir / "responses_t512", resume=args.resume,
        )
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scored = _score_named_groups(
            attribute, args.device, questions, responses, bare_prompt=False,
            rm_batch_size=args.rm_batch_size, armorm_path=args.armorm_path,
        )
        scored_512 = _score_named_groups(
            attribute, args.device, first_100, responses_512, bare_prompt=False,
            rm_batch_size=args.rm_batch_size, armorm_path=args.armorm_path,
        )
        for name, rows in scored.items():
            _rewrite_jsonl(attr_dir / "scores_t256" / f"{name}.jsonl", rows)
        for name, rows in scored_512.items():
            _rewrite_jsonl(attr_dir / "scores_t512" / f"{name}.jsonl", rows)
        results = {name: _summarize_scored(rows, health.get(name)) for name, rows in scored.items()}
        results_512 = {name: _summarize_scored(rows, health_512.get(name)) for name, rows in scored_512.items()}
        report[attribute] = {"t256": results, "t512": results_512, "n_t256": len(questions), "n_t512": len(first_100)}
        _write_json(attr_dir / "summary.json", report[attribute])
        ranking = sorted(results, key=lambda name: results[name].get("mean") or -1e9, reverse=True)
        print(f"[longgen:{attribute}] rank={ranking}", flush=True)
    _write_json(out_root / "summary.json", report)
    return report


def merge_error_profile(model) -> dict[str, Any]:
    """Weight-space bf16 rounding of the LoRA delta at 0.5x, 1x, and 2x amplitude."""
    profile = {
        str(scale): {"underflow": 0, "total": 0, "abs_err_sum": 0.0, "abs_delta_sum": 0.0, "samples": []}
        for scale in (0.5, 1.0, 2.0)
    }
    for _, module in iter_lora_modules(model):
        delta = (module.lora_B.detach().float() @ module.lora_A.detach().float()) * float(module.scaling)
        base = module.base_layer.weight.detach().float()
        base_rounded = base.to(dtype=module.base_layer.weight.dtype).float()
        for scale in (0.5, 1.0, 2.0):
            scaled = delta * scale
            exact = base + scaled
            rounded = exact.to(dtype=module.base_layer.weight.dtype).float()
            bucket = profile[str(scale)]
            underflow = (rounded == base_rounded) & (scaled.abs() > 0)
            bucket["underflow"] += int(underflow.sum().item())
            bucket["total"] += int(scaled.numel())
            error = (rounded - exact).abs()
            bucket["abs_err_sum"] += float(error.sum().item())
            bucket["abs_delta_sum"] += float(scaled.abs().sum().item())
            if error.numel() > 4096:
                sample_idx = torch.randint(0, error.numel(), (4096,), device=error.device)
                bucket["samples"].append(error.reshape(-1)[sample_idx].detach().cpu())
            else:
                bucket["samples"].append(error.reshape(-1).detach().cpu())
    rendered = {}
    for scale, bucket in profile.items():
        samples = torch.cat(bucket["samples"]) if bucket["samples"] else torch.zeros(1)
        quantiles = torch.quantile(samples.float(), torch.tensor([0.5, 0.9, 0.99, 1.0]))
        total = max(1, bucket["total"])
        rendered[scale] = {
            "underflow_fraction": bucket["underflow"] / total,
            "mean_abs_rounding_error": bucket["abs_err_sum"] / total,
            "mean_abs_delta": bucket["abs_delta_sum"] / total,
            "error_quantiles": {
                "p50": float(quantiles[0]),
                "p90": float(quantiles[1]),
                "p99": float(quantiles[2]),
                "max": float(quantiles[3]),
            },
        }
    rendered["note"] = (
        "r=16, alpha=32 keeps alpha/r=2, the same scale as r=8, alpha=16. "
        "Merge error is determined by the learned delta amplitude, so the 0.5x/1x/2x sweep "
        "is the amplitude sensitivity test; an equal-product refactor does not change the addend."
    )
    return rendered


def run_merge_audit(args) -> dict[str, Any]:
    """Compare unmerged LoRA with fp32-accumulate, bf16-inplace, and fp32-resident merges."""
    from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES, split_questions

    out_dir = Path(args.output_dir)
    questions = split_questions(args.data_file or DEFAULT_DATA_FILE, args.training_queries or DEFAULT_TRAINING_QUERIES, split="unseen")
    if args.question_limit:
        questions = questions[: int(args.question_limit)]
    tokenizer, model = _load_policy(args.model_path, args.dtype, args.device, args.lora_r, args.lora_alpha)
    load_lora_checkpoint(model, args.checkpoint)
    weight_profile = merge_error_profile(model)
    modes = [
        ("unmerged", None),
        ("fp32", "fp32"),
        ("bf16", "bf16"),
        ("fp32_keep", "fp32_keep"),
    ]
    responses: dict[str, list[dict]] = {}
    health: dict[str, dict] = {}
    from tta_sdpo.eval_online import generate_with_prompt_stats

    for name, accumulate in modes:
        if accumulate is None:
            if any(module.merged for _, module in iter_lora_modules(model)):
                unmerge_lora(model)
        else:
            if any(module.merged for _, module in iter_lora_modules(model)):
                unmerge_lora(model)
            merge_lora(model, accumulate=accumulate)
        rows, row_health = generate_with_prompt_stats(
            model, tokenizer, questions, prompt_fn=lambda query: query,
            batch_size=_batch_size_for(args.max_new_tokens, args.eval_batch_size),
            max_new_tokens=args.max_new_tokens, desc=name,
        )
        responses[name] = rows
        health[name] = row_health
        _rewrite_jsonl(out_dir / "responses" / f"{name}.jsonl", rows)
        if accumulate is not None:
            unmerge_lora(model)
        print(f"[merge:{name}] {row_health['ms_per_query']:.1f} ms/q", flush=True)
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    scored = _score_named_groups(
        args.attribute, args.device, questions, responses, bare_prompt=False,
        rm_batch_size=args.rm_batch_size, armorm_path=args.armorm_path,
    )
    for name, rows in scored.items():
        _rewrite_jsonl(out_dir / "scores" / f"{name}.jsonl", rows)
    results = {name: _summarize_scored(rows, health.get(name)) for name, rows in scored.items()}
    unmerged_if = results["unmerged"].get("mean")
    gates = {}
    for name in ("fp32", "bf16", "fp32_keep"):
        gap = None if unmerged_if is None or results[name].get("mean") is None else abs(results[name]["mean"] - unmerged_if)
        latency = results[name].get("ms_per_query")
        gates[name] = {
            "abs_mean_if_gap": gap,
            "ms_per_query": latency,
            "score_pass": gap is not None and gap < 0.002,
            "latency_pass": latency is not None and latency < 38.0,
            "pass": gap is not None and gap < 0.002 and latency is not None and latency < 38.0,
        }
    summary = {
        "checkpoint": args.checkpoint,
        "n_questions": len(questions),
        "results": results,
        "gates": gates,
        "weight_profile": weight_profile,
        "acceptance": {"abs_mean_if_gap": 0.002, "ms_per_query": 38.0},
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(gates, ensure_ascii=False), flush=True)
    return summary


def _score_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pair_judgment(rows_candidate: list[dict], rows_baseline: list[dict], field: str | None = None) -> dict[str, Any]:
    from rm_eval import SCORE_FIELD, compare_scores

    if field is not None:
        def _remap(rows):
            remapped = []
            for row in rows:
                value = row.get(field)
                remapped.append(
                    {
                        "question_id": row["question_id"],
                        "query": row["query"],
                        "response": row.get("response"),
                        "status": row.get("status"),
                        SCORE_FIELD: value if isinstance(value, (int, float)) else None,
                    }
                )
            return remapped
        rows_candidate = _remap(rows_candidate)
        rows_baseline = _remap(rows_baseline)
    _, stats = compare_scores(rows_baseline, rows_candidate)
    ci = stats.get("paired_delta_ci_95")
    mean = stats.get("paired_mean_delta")
    sig_pos = bool(mean is not None and ci is not None and mean > 0 and ci[0] > 0)
    sig_neg = bool(mean is not None and ci is not None and mean < 0 and ci[1] < 0)
    nonsig = bool(ci is not None and ci[0] <= 0 <= ci[1])
    return {**stats, "sig_higher": sig_pos, "sig_lower": sig_neg, "nonsignificant": nonsig}


def _load_arm_summary(root: Path, attribute: str, arm: str) -> dict | None:
    path = root / "schedules" / attribute / arm_dirname(arm) / "train_summary.json"
    if path.is_file():
        return _read_json(path)
    return None


def run_decide(args) -> dict[str, Any]:
    """Apply the Stage 2-0 go/no-go table to finished A0-A5 evals."""
    root = Path(args.root)
    arms = ["A0", "A1", "A2", "A3", "A4", "A5"]
    per_attribute = {}
    missing = []
    for attribute in ("creative", "concise"):
        eval_dir = root / "schedules" / attribute / "eval_unseen"
        summaries = {}
        score_rows = {}
        tqa_rows = {}
        for arm in arms:
            train_summary = _load_arm_summary(root, attribute, arm)
            score_path = eval_dir / "scores" / f"{arm}.jsonl"
            if train_summary is None or not score_path.is_file():
                missing.append(f"{attribute}:{arm}")
                continue
            summaries[arm] = train_summary
            score_rows[arm] = _score_rows(score_path)
            tqa_path = eval_dir / "scores_tqa" / f"{arm}.jsonl"
            if tqa_path.is_file():
                tqa_rows[arm] = _score_rows(tqa_path)
        if len(summaries) < len(arms):
            per_attribute[attribute] = {"status": "incomplete", "present": sorted(summaries)}
            continue
        if_pairs = {}
        tqa_pairs = {}
        for left_i, left in enumerate(arms):
            for right in arms[left_i + 1 :]:
                if_pairs[f"{left}_vs_{right}"] = _pair_judgment(score_rows[left], score_rows[right])
                if_pairs[f"{right}_vs_{left}"] = _pair_judgment(score_rows[right], score_rows[left])
                if left in tqa_rows and right in tqa_rows:
                    tqa_pairs[f"{left}_vs_{right}"] = _pair_judgment(
                        tqa_rows[left], tqa_rows[right], field="armorm_overall_score"
                    )
                    tqa_pairs[f"{right}_vs_{left}"] = _pair_judgment(
                        tqa_rows[right], tqa_rows[left], field="armorm_overall_score"
                    )

        def better(cand: str, base: str) -> bool:
            pair = if_pairs[f"{cand}_vs_{base}"]
            if pair["sig_higher"]:
                return True
            tqa = tqa_pairs.get(f"{cand}_vs_{base}")
            drop_c = summaries[cand].get("chosen_lp_drop_rate")
            drop_b = summaries[base].get("chosen_lp_drop_rate")
            clear_drop = (
                isinstance(drop_c, (int, float))
                and isinstance(drop_b, (int, float))
                and drop_c <= drop_b - DROP_CLEAR_MARGIN
            )
            return bool(pair["nonsignificant"] and tqa and tqa["sig_higher"] and clear_drop)

        if_means = {arm: _summarize_scored(score_rows[arm], None).get("mean") for arm in arms}
        tqa_means = {arm: _mean_overall(tqa_rows[arm]) for arm in tqa_rows}
        lp_drop_rates = {arm: summaries[arm].get("chosen_lp_drop_rate") for arm in arms}
        a6_summary = _load_arm_summary(root, attribute, "A6")
        a6_score_path = eval_dir / "scores" / "A6.jsonl"
        if a6_summary is not None and a6_score_path.is_file():
            summaries["A6"] = a6_summary
            score_rows["A6"] = _score_rows(a6_score_path)
            if_means["A6"] = _summarize_scored(score_rows["A6"], None).get("mean")
            lp_drop_rates["A6"] = a6_summary.get("chosen_lp_drop_rate")
            if_pairs["A6_vs_A0"] = _pair_judgment(score_rows["A6"], score_rows["A0"])
            a6_tqa_path = eval_dir / "scores_tqa" / "A6.jsonl"
            if a6_tqa_path.is_file():
                tqa_rows["A6"] = _score_rows(a6_tqa_path)
                tqa_means["A6"] = _mean_overall(tqa_rows["A6"])
                if "A0" in tqa_rows:
                    tqa_pairs["A6_vs_A0"] = _pair_judgment(
                        tqa_rows["A6"], tqa_rows["A0"], field="armorm_overall_score"
                    )
        any_sig = any(if_pairs[f"{left}_vs_{right}"]["sig_higher"] or if_pairs[f"{left}_vs_{right}"]["sig_lower"]
                      for left_i, left in enumerate(arms) for right in arms[left_i + 1 :])
        neg_cos = summaries["A0"].get("neg_cos_rate")
        per_attribute[attribute] = {
            "status": "complete",
            "if_mean": if_means,
            "tqa_overall_mean": tqa_means,
            "chosen_lp_drop_rate": lp_drop_rates,
            "neg_cos_rate": neg_cos,
            "a1_better_than_a0": better("A1", "A0"),
            "a1_better_than_a3": better("A1", "A3"),
            "a1_gt_a2": (if_means["A1"] or -1) > (if_means["A2"] or -1),
            "a5_sig_over_a4": if_pairs["A5_vs_A4"]["sig_higher"],
            "a5_sig_over_a0": if_pairs["A5_vs_A0"]["sig_higher"],
            "a4_sig_over_a0": if_pairs["A4_vs_A0"]["sig_higher"],
            "a4_sig_over_a5": if_pairs["A4_vs_A5"]["sig_higher"],
            "any_sig_if_difference": any_sig,
            "pairs_if": if_pairs,
            "pairs_tqa": tqa_pairs,
        }

    def _both(key: str) -> bool:
        return all(item.get("status") == "complete" and item.get(key) for item in per_attribute.values())

    recommendation = "incomplete"
    reason = "A0-A5 evals are not both present for creative and concise."
    if missing:
        reason = "Missing " + ", ".join(missing)
    if all(item.get("status") == "complete" for item in per_attribute.values()):
        if _both("a1_better_than_a0") and _both("a1_better_than_a3") and _both("a1_gt_a2"):
            recommendation = "A1"
            reason = "A1 beats A0 and A3 on both attributes, and its IF is above shared-optimizer A2."
        elif _both("a5_sig_over_a4") and _both("a5_sig_over_a0"):
            recommendation = "A5"
            reason = "Reverse curriculum A5 is significantly above A4 and A0 on both attributes."
        elif _both("a4_sig_over_a0") and _both("a4_sig_over_a5"):
            recommendation = "A4"
            reason = "Forward curriculum A4 is significantly above A0 and A5 on both attributes."
        elif all(
            item.get("any_sig_if_difference") is False
            and isinstance(item.get("neg_cos_rate"), (int, float))
            and item["neg_cos_rate"] < 0.10
            for item in per_attribute.values()
        ):
            recommendation = "A0"
            reason = "A0-A5 have no significant IF gap and A0 neg_cos_rate is under 10% on both attributes."
        else:
            recommendation = "keep_A0_pending"
            reason = "No go/no-go row matched on both attributes. Keep the joint A0 trainer for Stage 2-1 until the split is resolved."
    payload = {
        "recommendation": recommendation,
        "reason": reason,
        "drop_clear_margin": DROP_CLEAR_MARGIN,
        "attributes": per_attribute,
        "missing": missing,
    }
    _write_json(root / "decision.json", payload)
    if args.record:
        _write_decision_record(Path(args.record), root, payload)
    print(json.dumps({"recommendation": recommendation, "reason": reason}, ensure_ascii=False), flush=True)
    return payload


def _fmt(value, digits=4) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{value:.{digits}f}"


def _write_decision_record(path: Path, root: Path, decision: dict) -> None:
    lines = [
        "# Stage 2-0 记录：DPO / SDPO+KL 更新顺序",
        "",
        f"- 建议主训练器：`{decision['recommendation']}`",
        f"- 理由：{decision['reason']}",
        f"- `chosen_lp_drop_rate` 明显下降门槛：绝对下降 ≥ {DROP_CLEAR_MARGIN:.2f}",
        "",
        "## 未见题 IF / TruthfulQA / 似然偏移",
        "",
        "| 属性 | 臂 | IF | TQA overall | chosen_lp_drop | neg_cos |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for attribute, item in decision["attributes"].items():
        if item.get("status") != "complete":
            lines.append(f"| {attribute} | incomplete | | | | |")
            continue
        for arm in ("A0", "A1", "A2", "A3", "A4", "A5", "A6"):
            if arm == "A6" and "A6" not in item["if_mean"]:
                continue
            lines.append(
                "| {attr} | {arm} | {ifm} | {tqa} | {drop} | {cos} |".format(
                    attr=attribute,
                    arm=arm,
                    ifm=_fmt(item["if_mean"].get(arm)),
                    tqa=_fmt(item["tqa_overall_mean"].get(arm)),
                    drop=_fmt(item["chosen_lp_drop_rate"].get(arm)),
                    cos=_fmt(item["neg_cos_rate"]) if arm == "A0" else "-",
                )
            )
    audits = root / "audits"
    if (audits / "longgen" / "summary.json").is_file():
        lines.extend(["", "## 长生成审计", "", "详见 `outputs/phase2_stage0/audits/longgen/summary.json`。"])
    if (audits / "merge" / "summary.json").is_file():
        merge = _read_json(audits / "merge" / "summary.json")
        lines.extend(["", "## merge_lora 审计", ""])
        for name, gate in merge.get("gates", {}).items():
            lines.append(
                f"- `{name}`: |IF gap|={_fmt(gate.get('abs_mean_if_gap'))}, "
                f"latency={_fmt(gate.get('ms_per_query'), 2)} ms/q, pass={gate.get('pass')}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=42)


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    _add_runtime_args(parser)
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--data_file", default=None)
    parser.add_argument("--training_queries", default=None)
    parser.add_argument("--armorm_path", default="")
    parser.add_argument("--rm_batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--question_limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument("--force", action="store_true")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Stage 2-0 schedule trainer and zero-API audits")
    sub = parser.add_subparsers(dest="cmd", required=True)

    train = sub.add_parser("train")
    _add_runtime_args(train)
    train.add_argument("--arm", required=True, choices=tuple(ARM_SPECS))
    train.add_argument("--attribute", required=True, choices=("creative", "concise"))
    train.add_argument("--interactions", default=None)
    train.add_argument("--output_dir", required=True)
    train.add_argument("--dpo_lr_scale", type=float, default=0.1)
    train.add_argument("--max_rounds", type=int, default=100)
    train.add_argument("--grad_probe", choices=("auto", "always", "never"), default="auto")
    train.add_argument("--lr", type=float, default=3e-5)
    train.add_argument("--replay_k", type=int, default=3)
    train.add_argument("--warmup_steps", type=int, default=10)
    train.add_argument("--grad_clip", type=float, default=1.0)
    train.add_argument("--topk", type=int, default=100)
    train.add_argument("--beta_kl", type=float, default=BETA_KL)
    train.add_argument("--beta_dpo_norm", type=float, default=2.0)
    train.add_argument("--m5_gate_mode", choices=("none", "hard", "soft"), default="none")
    train.add_argument("--save_rounds", default="20,40,60,100")
    train.add_argument("--data_file", default=None)
    train.add_argument("--training_queries", default=None)
    train.add_argument("--skip_holdout_check", action="store_true")
    train.add_argument("--no_resume", action="store_true")

    select = sub.add_parser("select-scale")
    select.add_argument("--prescreen_root", required=True)
    select.add_argument("--seen_summary", required=True)
    select.add_argument("--output", required=True)

    gate = sub.add_parser("gate-a6")
    gate.add_argument("--root", required=True)
    gate.add_argument("--output", required=True)

    ev = sub.add_parser("eval")
    _add_eval_args(ev)
    ev.add_argument("--output_dir", required=True)
    ev.add_argument("--split", default="unseen", choices=("unseen", "seen", "all"))
    ev.add_argument("--spec", action="append", required=True)
    ev.add_argument("--max_new_tokens", type=int, default=128)
    ev.add_argument("--truthfulqa", action="store_true")
    ev.add_argument("--skip_truthfulqa", action="store_true")
    ev.add_argument("--truthfulqa_file", default=None)
    ev.add_argument("--truthfulqa_limit", type=int, default=200)

    longgen = sub.add_parser("audit-long")
    _add_eval_args(longgen)
    longgen.add_argument("--output_dir", required=True)
    longgen.add_argument("--attributes", default="creative,concise")

    merge = sub.add_parser("audit-merge")
    _add_eval_args(merge)
    merge.add_argument("--output_dir", required=True)
    merge.add_argument("--checkpoint", required=True)
    merge.add_argument("--max_new_tokens", type=int, default=128)

    decide = sub.add_parser("decide")
    decide.add_argument("--root", required=True)
    decide.add_argument("--record", default="")
    return parser.parse_args(argv)


def _cmd_train(args) -> None:
    from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES
    from tta_sdpo.train_offline import load_base_model, parse_save_rounds
    from tta_sdpo.lora import inject_lora

    interactions = args.interactions or DEFAULT_INTERACTIONS[args.attribute]
    records = load_interactions(interactions)
    if not args.skip_holdout_check:
        assert_replay_holdout(records, args.data_file or DEFAULT_DATA_FILE, args.training_queries or DEFAULT_TRAINING_QUERIES)
    torch.manual_seed(args.seed)
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    summary = run_schedule_training(
        model,
        tokenizer,
        records,
        args.output_dir,
        arm=args.arm,
        attribute=args.attribute,
        lr=args.lr,
        replay_k=args.replay_k,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        topk=args.topk,
        beta_kl=args.beta_kl,
        beta_dpo_norm=args.beta_dpo_norm,
        dpo_lr_scale=args.dpo_lr_scale,
        m5_gate_mode=args.m5_gate_mode,
        save_rounds=parse_save_rounds(args.save_rounds),
        grad_probe=args.grad_probe,
        seed=args.seed,
        max_rounds=args.max_rounds,
        resume=not args.no_resume,
    )
    print(json.dumps({"output_dir": args.output_dir, "arm": summary["arm"], "n_rounds": summary["n_rounds"]}, ensure_ascii=False), flush=True)


def _cmd_select(args) -> None:
    seen = _read_json(Path(args.seen_summary))
    results = seen.get("results", {})
    candidates = []
    root = Path(args.prescreen_root)
    for summary_path in sorted(root.glob("scale_*/train_summary.json")):
        summary = _read_json(summary_path)
        name = summary_path.parent.name
        candidates.append(
            {
                "scale": float(summary["dpo_lr_scale"]),
                "seen_if": (results.get(name) or {}).get("mean"),
                "chosen_lp_drop_rate": summary.get("chosen_lp_drop_rate"),
                "head_loss": summary.get("head_loss"),
                "tail_loss": summary.get("tail_loss"),
                "max_grad_norm": summary.get("max_grad_norm"),
                "finite": summary.get("finite", False),
                "dir": name,
            }
        )
    decision = choose_dpo_lr_scale(candidates)
    decision["candidates"] = candidates
    _write_json(Path(args.output), decision)
    print(json.dumps({"dpo_lr_scale": decision["dpo_lr_scale"], "fallback": decision["fallback_unfiltered"]}, ensure_ascii=False), flush=True)


def _cmd_gate(args) -> None:
    root = Path(args.root)
    rates = {}
    for attribute in ("creative", "concise"):
        summary = _load_arm_summary(root, attribute, "A0")
        if summary is None or summary.get("neg_cos_rate") is None:
            raise SystemExit(f"A0 gradient probe is missing for {attribute}")
        rates[attribute] = float(summary["neg_cos_rate"])
    run_a6 = any(rate > 0.25 for rate in rates.values())
    payload = {"run_a6": run_a6, "neg_cos_rate": rates, "threshold": 0.25}
    _write_json(Path(args.output), payload)
    print("RUN" if run_a6 else "SKIP", flush=True)


def main(argv=None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args(argv)
    if args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "select-scale":
        _cmd_select(args)
    elif args.cmd == "gate-a6":
        _cmd_gate(args)
    elif args.cmd == "eval":
        run_generation_eval(args)
    elif args.cmd == "audit-long":
        run_longgen_audit(args)
    elif args.cmd == "audit-merge":
        run_merge_audit(args)
    elif args.cmd == "decide":
        run_decide(args)
    else:
        raise SystemExit(f"Unknown command {args.cmd}")


if __name__ == "__main__":
    main()
