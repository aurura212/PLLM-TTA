"""Token-level Top-K distillation, KL anchor, and DPO loss functions in float32."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _topk_mixture_distributions(
    student_logits: torch.Tensor,
    target_logits: torch.Tensor,
    topk: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project [L, V] student and frozen target distributions onto their mixture's Top-K + tail."""
    if student_logits.ndim != 2 or target_logits.ndim != 2:
        raise ValueError("Expected 2D logits tensors of shape [length, vocab]")
    if student_logits.shape != target_logits.shape:
        raise ValueError(
            f"Logit shapes differ: {tuple(student_logits.shape)} vs {tuple(target_logits.shape)}"
        )

    student_probs = F.log_softmax(student_logits.float(), dim=-1).exp()
    with torch.no_grad():
        target_probs = F.log_softmax(target_logits.float(), dim=-1).exp()
        mix_probs = 0.5 * (student_probs.detach() + target_probs)
        k = min(int(topk), mix_probs.shape[-1])
        _, top_idx = torch.topk(mix_probs, k=k, dim=-1)
        q_top = target_probs.gather(-1, top_idx)
        q_tail = (1.0 - q_top.sum(dim=-1, keepdim=True)).clamp_min(0.0)
        q_dist = torch.cat([q_top, q_tail], dim=-1)
        q_dist = q_dist / q_dist.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    p_top = student_probs.gather(-1, top_idx)
    p_tail = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    p_dist = torch.cat([p_top, p_tail], dim=-1)
    p_dist = p_dist / p_dist.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return p_dist, q_dist


def _discrete_kl(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Row-wise KL(left || right) where zero-mass bins contribute 0."""
    positive = left > 0
    safe_left = left.clamp_min(1e-12)
    safe_right = right.clamp_min(1e-12)
    terms = torch.where(positive, left * (torch.log(safe_left) - torch.log(safe_right)), 0.0)
    return terms.sum(dim=-1)


def student_teacher_topk_jsd(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Mean Top-K mixture JSD between trainable student and frozen self-teacher."""
    p_dist, q_dist = _topk_mixture_distributions(student_logits, teacher_logits, topk=topk)
    m_dist = 0.5 * (p_dist + q_dist)
    jsd = 0.5 * _discrete_kl(p_dist, m_dist) + 0.5 * _discrete_kl(q_dist, m_dist)
    return jsd.mean()


def topk_kl_anchor(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Mean Top-K mixture KL(student || ref) to prevent distribution collapse."""
    p_dist, ref_dist = _topk_mixture_distributions(student_logits, ref_logits, topk=topk)
    return _discrete_kl(p_dist, ref_dist).mean()


def sequence_sum_logprob(logits: torch.Tensor, target_ids: torch.Tensor | list[int]) -> torch.Tensor:
    """Total log-probability of target token ids under [L, V] logits."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=log_probs.device)
    if targets.shape[0] != log_probs.shape[0]:
        raise ValueError(
            f"Target length {targets.shape[0]} does not match logit length {log_probs.shape[0]}"
        )
    chosen = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return chosen.sum()


def sequence_mean_logprob(logits: torch.Tensor, target_ids: torch.Tensor | list[int]) -> torch.Tensor:
    """Length-normalized mean log-probability of target token ids under [L, V] logits."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=log_probs.device)
    if targets.shape[0] != log_probs.shape[0]:
        raise ValueError(
            f"Target length {targets.shape[0]} does not match logit length {log_probs.shape[0]}"
        )
    chosen = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return chosen.mean()


def dpo_loss(
    policy_win_lp: torch.Tensor,
    policy_lose_lp: torch.Tensor,
    ref_win_lp: torch.Tensor,
    ref_lose_lp: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Standard DPO pairwise logistic loss over sequence sum log-probabilities."""
    policy_margin = policy_win_lp - policy_lose_lp
    ref_margin = ref_win_lp.detach() - ref_lose_lp.detach()
    return -F.logsigmoid(float(beta) * (policy_margin - ref_margin))


def normalized_dpo_loss(
    policy_win_mlp: torch.Tensor,
    policy_lose_mlp: torch.Tensor,
    ref_win_mlp: torch.Tensor,
    ref_lose_mlp: torch.Tensor,
    beta: float = 2.0,
) -> torch.Tensor:
    """Length-normalized DPO loss over mean token log-probabilities.

    Matches the gradient scale of token-mean Top-K JSD so DPO gradients do not
    overwhelm self-distillation in hybrid training.
    """
    policy_margin = policy_win_mlp - policy_lose_mlp
    ref_margin = ref_win_mlp.detach() - ref_lose_mlp.detach()
    return -F.logsigmoid(float(beta) * (policy_margin - ref_margin))


@torch.no_grad()
def teacher_advantage_margin(
    teacher_win_logits: torch.Tensor,
    ref_win_logits: torch.Tensor,
    win_ids: torch.Tensor | list[int],
    teacher_lose_logits: torch.Tensor,
    ref_lose_logits: torch.Tensor,
    lose_ids: torch.Tensor | list[int],
) -> float:
    """Compute mean-advantage margin A(y_win) - A(y_lose) under frozen self-teacher."""
    adv_win = sequence_mean_logprob(teacher_win_logits, win_ids) - sequence_mean_logprob(
        ref_win_logits, win_ids
    )
    adv_lose = sequence_mean_logprob(teacher_lose_logits, lose_ids) - sequence_mean_logprob(
        ref_lose_logits, lose_ids
    )
    return float((adv_win - adv_lose).item())


def m5_consistency_gate(
    adv_margin: float,
    threshold: float = 0.02,
    mode: str = "hard",
    temperature: float = 0.05,
) -> float:
    """M5 direction-consistency gate between A/B label and self-teacher rubric P_u.

    mode="none": always 1.0
    mode="hard": 0.0 if adv_margin < -threshold else 1.0
    mode="soft": sigmoid((adv_margin + threshold) / temperature)
    """
    if mode == "none":
        return 1.0
    if mode == "hard":
        return 0.0 if adv_margin < -float(threshold) else 1.0
    if mode == "soft":
        scaled = (float(adv_margin) + float(threshold)) / max(float(temperature), 1e-6)
        return float(torch.sigmoid(torch.tensor(scaled, dtype=torch.float32)).item())
    raise ValueError(f"Unknown M5 gate mode: {mode!r}")
