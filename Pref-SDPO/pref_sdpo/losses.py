"""Float32 Top-K Mixture JSD, Anchor-KL, length-normalized DPO, and 3D probe primitives."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def _topk_mixture_distributions(
    student_logits: torch.Tensor,
    target_logits: torch.Tensor,
    topk: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project [L, V] distributions onto mixture support 0.5*(p_S + p_T) Top-K + tail bin in float32."""
    if student_logits.ndim != 2 or target_logits.ndim != 2:
        raise ValueError("Expected 2D logits tensors of shape [length, vocab]")
    if student_logits.shape != target_logits.shape:
        raise ValueError(
            f"Logit shapes differ: {tuple(student_logits.shape)} vs {tuple(target_logits.shape)}"
        )

    student_probs = F.softmax(student_logits.float(), dim=-1)
    with torch.no_grad():
        target_probs = F.softmax(target_logits.float(), dim=-1)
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
    """Row-wise KL(left || right) with 0 * log(0) = 0."""
    positive = left > 0
    safe_left = left.clamp_min(1e-12)
    safe_right = right.clamp_min(1e-12)
    terms = torch.where(positive, left * (torch.log(safe_left) - torch.log(safe_right)), 0.0)
    return terms.sum(dim=-1)


def token_jsd(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Per-token Top-K mixture JSD in float32 (exact 0 when student_logits == teacher_logits)."""
    p_dist, q_dist = _topk_mixture_distributions(student_logits, teacher_logits, topk=topk)
    m_dist = 0.5 * (p_dist + q_dist)
    jsd = 0.5 * _discrete_kl(p_dist, m_dist) + 0.5 * _discrete_kl(q_dist, m_dist)
    return jsd.clamp_min(0.0)


def topk_mixture_jsd(student_logits, teacher_logits, topk=100):
    return token_jsd(student_logits, teacher_logits.detach(), topk).mean()


@torch.no_grad()
def disagreement_weights(teacher, reference, topk=100, alpha=0.5, shuffle_seed=None):
    d = token_jsd(teacher, reference, topk)
    raw = (1 + alpha * d / (d.mean() + 1e-8)).clamp_max(3)
    weights = raw / raw.mean()
    if shuffle_seed is not None:
        generator = torch.Generator().manual_seed(shuffle_seed)
        weights = weights[torch.randperm(weights.numel(), generator=generator).to(weights.device)]
    return weights, d


def distillation_jsd(student, teacher, reference, *, topk, weighting, seed, diagnostics=None):
    if weighting == "uniform" and diagnostics is None:
        return topk_mixture_jsd(student, teacher, topk)
    if weighting not in ("uniform", "disagreement", "shuffled"):
        raise ValueError("Unknown weighting")
    weights, d = disagreement_weights(teacher, reference, topk,
                                      alpha=0 if weighting == "uniform" else 0.5,
                                      shuffle_seed=seed if weighting == "shuffled" else None)
    js = token_jsd(student, teacher.detach(), topk)
    if diagnostics is not None:
        ix = d.topk(max(1, math.ceil(d.numel() / 10))).indices
        def share(x):
            return float(x[ix].sum() / x.sum().clamp_min(1e-12))
        with torch.no_grad():
            diagnostics.update(teacher_base_js=float(d.mean()), student_teacher_js=float(js.mean()),
                               top_decile_js_share=share(js))
        def log_gradient(grad):
            diagnostics["top_decile_logit_grad_share"] = share(grad.float().norm(dim=-1))
        if student.requires_grad:
            student.register_hook(log_gradient)
    return (weights * js).mean()


def topk_kl_anchor(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Mean Top-K mixture KL(student || ref) in float32."""
    p_dist, ref_dist = _topk_mixture_distributions(student_logits, ref_logits, topk=topk)
    return _discrete_kl(p_dist, ref_dist).clamp_min(0.0).mean()


def topk_forward_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Mean Top-K mixture KL(teacher || student) in float32 (used by GRASP-RTV)."""
    p_dist, q_dist = _topk_mixture_distributions(student_logits, teacher_logits, topk=topk)
    return _discrete_kl(q_dist, p_dist).clamp_min(0.0).mean()


def topk_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    topk: int = 100,
) -> torch.Tensor:
    """Mean Top-K mixture KL(student || teacher) in float32 (used by HypReflect)."""
    p_dist, q_dist = _topk_mixture_distributions(student_logits, teacher_logits, topk=topk)
    return _discrete_kl(p_dist, q_dist).clamp_min(0.0).mean()


def sequence_sum_logprob(logits: torch.Tensor, target_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=log_probs.device)
    if targets.shape[0] != log_probs.shape[0]:
        raise ValueError(
            f"Target length {targets.shape[0]} does not match logit length {log_probs.shape[0]}"
        )
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum()


def sequence_mean_logprob(logits: torch.Tensor, target_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=log_probs.device)
    if targets.shape[0] != log_probs.shape[0]:
        raise ValueError(
            f"Target length {targets.shape[0]} does not match logit length {log_probs.shape[0]}"
        )
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


def sft_cross_entropy_loss(logits: torch.Tensor, target_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
    return -sequence_mean_logprob(logits, target_ids)


def normalized_dpo_loss(
    policy_win_mlp: torch.Tensor,
    policy_lose_mlp: torch.Tensor,
    ref_win_mlp: torch.Tensor,
    ref_lose_mlp: torch.Tensor,
    beta: float = 2.0,
) -> torch.Tensor:
    """Length-normalized DPO loss over mean token log-probabilities (float32)."""
    policy_margin = policy_win_mlp.float() - policy_lose_mlp.float()
    ref_margin = ref_win_mlp.detach().float() - ref_lose_mlp.detach().float()
    return -F.logsigmoid(float(beta) * (policy_margin - ref_margin))


@torch.no_grad()
def mean_log_advantage(
    teacher_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    target_ids: torch.Tensor | Sequence[int],
) -> float:
    """Compute A_bar(y | x, P_u) = mean_k (log q(y_k|x,P_u) - log pi_0(y_k|x))."""
    tea_lp = sequence_mean_logprob(teacher_logits, target_ids)
    ref_lp = sequence_mean_logprob(ref_logits, target_ids)
    return float((tea_lp - ref_lp).item())


@torch.no_grad()
def pairwise_advantage_margin(
    teacher_pos_logits: torch.Tensor,
    ref_pos_logits: torch.Tensor,
    pos_ids: torch.Tensor | Sequence[int],
    teacher_neg_logits: torch.Tensor,
    ref_neg_logits: torch.Tensor,
    neg_ids: torch.Tensor | Sequence[int],
) -> float:
    """Compute M_adv pair margin A_bar(y^+) - A_bar(y^-)."""
    adv_pos = mean_log_advantage(teacher_pos_logits, ref_pos_logits, pos_ids)
    adv_neg = mean_log_advantage(teacher_neg_logits, ref_neg_logits, neg_ids)
    return float(adv_pos - adv_neg)


@torch.no_grad()
def high_entropy_advantage_ratio(
    teacher_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    target_ids: torch.Tensor | Sequence[int],
    *,
    top_frac: float = 0.10,
    eps: float = 1e-8,
) -> float:
    """Compute M_ent: fraction of total |Delta_k| concentrated on Top-10% base-entropy tokens."""
    if teacher_logits.ndim != 2 or ref_logits.ndim != 2:
        raise ValueError("Expected 2D logits tensors of shape [length, vocab]")
    if teacher_logits.shape != ref_logits.shape:
        raise ValueError("Teacher and ref logit shapes must match")
    targets = torch.as_tensor(target_ids, dtype=torch.long, device=ref_logits.device)
    length = targets.shape[0]
    if length == 0:
        return 0.0

    ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
    tea_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    ref_probs = ref_log_probs.exp()
    entropy = -(ref_probs * ref_log_probs).sum(dim=-1)  # [L]

    ref_tok_lp = ref_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    tea_tok_lp = tea_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    abs_delta = (tea_tok_lp - ref_tok_lp).abs()

    total_mass = float(abs_delta.sum().item())
    if total_mass <= eps:
        return 0.0

    k_top = max(1, int(math.ceil(float(top_frac) * length)))
    _, top_idx = torch.topk(entropy, k=min(k_top, length))
    top_mass = float(abs_delta.index_select(0, top_idx).sum().item())
    return float(min(1.0, max(0.0, top_mass / (total_mass + eps))))
