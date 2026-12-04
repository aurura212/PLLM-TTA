"""Phase-0 zero-API historical A/B verifier & Bayesian hypothesis committee.

Evaluates candidate rubrics purely by scoring accumulated historical (query, win, lose)
pairs under the frozen backbone LLM (`disable_lora(model)`):
  delta_adv_i = (lp_tea_win - lp_base_win) - (lp_tea_lose - lp_base_lose)

This closes the induction loop without extra API calls, prevents early spurious
correlations from locking into `anchor_pairs`, and builds a diverse committee H_t
with Bradley-Terry posterior weights for BALD disagreement exploration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from tta_sdpo.diag_teacher import align_response, teacher_user
from tta_sdpo.lora import disable_lora
from tta_sdpo.losses import sequence_mean_logprob


@dataclass
class RubricVerificationResult:
    rubric: str
    n_pairs: int
    acc_adv: float
    mean_margin: float
    bt_score: float
    per_pair_deltas: list[float] = field(default_factory=list)
    hard_pair_rounds: list[int] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rubric": self.rubric,
            "n_pairs": int(self.n_pairs),
            "acc_adv": float(self.acc_adv),
            "mean_margin": float(self.mean_margin),
            "bt_score": float(self.bt_score),
            "n_hard_pairs": len(self.hard_pair_rounds),
            "hard_pair_rounds": list(self.hard_pair_rounds),
        }


def _single_item_mean_logprob(model, aligned: dict, device: torch.device) -> float:
    ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0]
    span = logits[aligned["logit_start"] : aligned["logit_end"]]
    return float(sequence_mean_logprob(span, aligned["response_ids"]).item())


@torch.inference_mode()
def batched_mean_logprobs(
    model,
    tokenizer,
    user_texts: Sequence[str],
    responses: Sequence[str],
    *,
    include_eos: bool = True,
    batch_size: int = 16,
) -> list[float]:
    """Compute exact per-sequence mean log-prob for `(user_text, response)` pairs.

    Uses right-padded batches with explicit `attention_mask` so causal positions
    [logit_start : logit_end] align 1-to-1 with unpadded single-item forward passes.
    Falls back gracefully to single-item forward if a mock model rejects `attention_mask`.
    """
    if len(user_texts) != len(responses):
        raise ValueError("user_texts and responses must have the same length")
    if not user_texts:
        return []

    device = next(model.parameters()).device
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    if pad_id is None:
        pad_id = 0

    aligned_list: list[dict | None] = []
    for u_txt, resp in zip(user_texts, responses):
        try:
            aligned_list.append(align_response(tokenizer, u_txt, resp, include_eos=include_eos))
        except AssertionError:
            aligned_list.append(None)

    scores: list[float] = [0.0] * len(user_texts)
    valid_indices = [idx for idx, al in enumerate(aligned_list) if al is not None]
    if not valid_indices:
        return scores

    bs = max(1, int(batch_size))
    for start in range(0, len(valid_indices), bs):
        chunk_indices = valid_indices[start : start + bs]
        if len(chunk_indices) == 1:
            idx = chunk_indices[0]
            al = aligned_list[idx]
            assert al is not None
            scores[idx] = _single_item_mean_logprob(model, al, device)
            continue

        max_len = max(len(aligned_list[idx]["full_ids"]) for idx in chunk_indices)  # type: ignore[index]
        input_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        for idx in chunk_indices:
            full_ids = aligned_list[idx]["full_ids"]  # type: ignore[index]
            pad_len = max_len - len(full_ids)
            input_rows.append(full_ids + [int(pad_id)] * pad_len)
            mask_rows.append([1] * len(full_ids) + [0] * pad_len)

        input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
        attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        try:
            logits_batch = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
        except TypeError:
            # Mock models in lightweight unit tests may not accept `attention_mask`
            for idx in chunk_indices:
                al = aligned_list[idx]
                assert al is not None
                scores[idx] = _single_item_mean_logprob(model, al, device)
            continue

        for row_i, idx in enumerate(chunk_indices):
            al = aligned_list[idx]
            assert al is not None
            span = logits_batch[row_i, al["logit_start"] : al["logit_end"]]
            scores[idx] = float(sequence_mean_logprob(span, al["response_ids"]).item())

    return scores


@torch.inference_mode()
def ensure_base_logprobs_cached(
    model,
    tokenizer,
    records: Sequence[dict[str, Any]],
    *,
    include_eos: bool = True,
    batch_size: int = 16,
) -> int:
    """Lazily compute and cache frozen base `lp_base_win` / `lp_base_lose` once per record."""
    missing_win = [rec for rec in records if rec.get("lp_base_win") is None]
    missing_lose = [rec for rec in records if rec.get("lp_base_lose") is None]
    if not missing_win and not missing_lose:
        return 0

    was_training = model.training
    model.eval()
    n_computed = 0
    try:
        with disable_lora(model):
            if missing_win:
                vals = batched_mean_logprobs(
                    model,
                    tokenizer,
                    [str(r.get("query") or "") for r in missing_win],
                    [str(r.get("chosen") or "") for r in missing_win],
                    include_eos=include_eos,
                    batch_size=batch_size,
                )
                for rec, val in zip(missing_win, vals):
                    rec["lp_base_win"] = float(val)
                n_computed += len(missing_win)
            if missing_lose:
                vals = batched_mean_logprobs(
                    model,
                    tokenizer,
                    [str(r.get("query") or "") for r in missing_lose],
                    [str(r.get("rejected") or "") for r in missing_lose],
                    include_eos=include_eos,
                    batch_size=batch_size,
                )
                for rec, val in zip(missing_lose, vals):
                    rec["lp_base_lose"] = float(val)
                n_computed += len(missing_lose)
    finally:
        if was_training:
            model.train()
    return n_computed


@torch.inference_mode()
def score_rubric_on_pairs(
    model,
    tokenizer,
    rubric: str,
    pairs: Sequence[dict[str, Any]],
    *,
    gamma: float = 5.0,
    include_eos: bool = True,
    batch_size: int = 16,
) -> RubricVerificationResult:
    """Evaluate a candidate rubric on historical A/B pairs under frozen self-teacher."""
    clean_rubric = (rubric or "").strip()
    if not pairs or not clean_rubric:
        return RubricVerificationResult(
            rubric=clean_rubric,
            n_pairs=len(pairs),
            acc_adv=0.5 if pairs else 0.0,
            mean_margin=0.0,
            bt_score=math.log(0.5),
            per_pair_deltas=[0.0] * len(pairs),
            hard_pair_rounds=[],
        )

    ensure_base_logprobs_cached(
        model, tokenizer, pairs, include_eos=include_eos, batch_size=batch_size
    )

    t_users = [
        teacher_user(str(r.get("query") or ""), guideline=clean_rubric, mode="guideline_induced")
        for r in pairs
    ]
    win_texts = [str(r.get("chosen") or "") for r in pairs]
    lose_texts = [str(r.get("rejected") or "") for r in pairs]

    was_training = model.training
    model.eval()
    try:
        with disable_lora(model):
            tea_win = batched_mean_logprobs(
                model, tokenizer, t_users, win_texts, include_eos=include_eos, batch_size=batch_size
            )
            tea_lose = batched_mean_logprobs(
                model, tokenizer, t_users, lose_texts, include_eos=include_eos, batch_size=batch_size
            )
    finally:
        if was_training:
            model.train()

    deltas: list[float] = []
    hard_rounds: list[int] = []
    correct = 0
    bt_sum = 0.0
    g = float(gamma)
    for rec, tw, tl in zip(pairs, tea_win, tea_lose):
        bw = float(rec["lp_base_win"])
        bl = float(rec["lp_base_lose"])
        delta = (float(tw) - bw) - (float(tl) - bl)
        deltas.append(delta)
        if delta > 0.0:
            correct += 1
        else:
            if "round" in rec:
                hard_rounds.append(int(rec["round"]))
        bt_sum += -float(F.softplus(torch.tensor(-g * delta, dtype=torch.float64)).item())

    n = len(pairs)
    return RubricVerificationResult(
        rubric=clean_rubric,
        n_pairs=n,
        acc_adv=float(correct) / float(n),
        mean_margin=sum(deltas) / float(n),
        bt_score=bt_sum / float(n),
        per_pair_deltas=deltas,
        hard_pair_rounds=hard_rounds,
    )


def _word_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


def build_hypothesis_committee(
    scored_results: Sequence[RubricVerificationResult],
    *,
    committee_size: int = 3,
    jaccard_max: float = 0.75,
    eta: float = 1.0,
) -> list[dict[str, Any]]:
    """Select up to `committee_size` diverse, plausible hypotheses with BT posterior weights."""
    if not scored_results or committee_size < 1:
        return []
    ranked = sorted(
        scored_results,
        key=lambda r: (r.acc_adv, r.bt_score, r.mean_margin),
        reverse=True,
    )
    best_acc = ranked[0].acc_adv
    acc_floor = max(0.55, best_acc - 0.15)
    eligible = [r for r in ranked if r.acc_adv >= acc_floor and r.mean_margin > -0.02]
    if not eligible:
        eligible = [ranked[0]]

    selected: list[RubricVerificationResult] = []
    selected_tokens: list[set[str]] = []
    for res in eligible:
        toks = _word_set(res.rubric)
        if any(_jaccard(toks, prev) >= jaccard_max for prev in selected_tokens):
            continue
        selected.append(res)
        selected_tokens.append(toks)
        if len(selected) >= int(committee_size):
            break

    n_eff = min(max(1, selected[0].n_pairs), 20)
    logits = torch.tensor([float(eta) * n_eff * r.bt_score for r in selected], dtype=torch.float64)
    probs = F.softmax(logits, dim=0).tolist()

    return [
        {
            "rubric": res.rubric,
            "weight": float(w),
            "acc_adv": float(res.acc_adv),
            "mean_margin": float(res.mean_margin),
            "bt_score": float(res.bt_score),
        }
        for res, w in zip(selected, probs)
    ]


def select_verified_rubric_and_committee(
    candidates: Sequence[str],
    incumbent: str,
    model,
    tokenizer,
    verify_pairs: Sequence[dict[str, Any]],
    *,
    min_verify_pairs: int = 5,
    min_accept_acc: float = 0.60,
    min_bt_improve: float = 0.005,
    gamma: float = 5.0,
    committee_size: int = 3,
    jaccard_max: float = 0.75,
    include_eos: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Score deduplicated candidates + incumbent on `verify_pairs` and apply gating."""
    clean_incumbent = (incumbent or "").strip()
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in list(candidates) + ([clean_incumbent] if clean_incumbent else []):
        c = (raw or "").strip()
        if c and c not in seen:
            seen.add(c)
            deduped.append(c)

    if not deduped or len(verify_pairs) < int(min_verify_pairs):
        return {
            "accepted": False,
            "reason": f"insufficient_verify_pairs:{len(verify_pairs)}<{min_verify_pairs}",
            "chosen_rubric": clean_incumbent,
            "switched": False,
            "chosen_stats": {},
            "incumbent_stats": {},
            "committee": (
                [{"rubric": clean_incumbent, "weight": 1.0, "acc_adv": 0.5, "mean_margin": 0.0, "bt_score": math.log(0.5)}]
                if clean_incumbent
                else []
            ),
            "candidate_results": [],
        }

    scored = [
        score_rubric_on_pairs(
            model,
            tokenizer,
            cand,
            verify_pairs,
            gamma=gamma,
            include_eos=include_eos,
            batch_size=batch_size,
        )
        for cand in deduped
    ]
    by_rubric = {res.rubric: res for res in scored}
    ranked = sorted(scored, key=lambda r: (r.acc_adv, r.bt_score, r.mean_margin), reverse=True)
    eligible = [
        r for r in ranked if r.acc_adv >= float(min_accept_acc) and r.mean_margin > 0.0
    ]
    best = eligible[0] if eligible else ranked[0]
    inc_res = by_rubric.get(clean_incumbent) if clean_incumbent else None

    if not clean_incumbent:
        if eligible:
            accepted = True
            switched = True
            chosen_res = best
            reason = "cold_start_verified"
        else:
            accepted = False
            switched = False
            chosen_res = None
            if best.acc_adv < float(min_accept_acc):
                reason = f"cold_start_rejected:acc={best.acc_adv:.3f}<{min_accept_acc:.3f}"
            else:
                reason = f"cold_start_rejected:margin={best.mean_margin:+.4f}<=0"
    else:
        assert inc_res is not None
        beats_incumbent = (
            best.rubric != clean_incumbent
            and best in eligible
            and (
                best.acc_adv > inc_res.acc_adv + 1e-9
                or (
                    abs(best.acc_adv - inc_res.acc_adv) <= 1e-9
                    and best.bt_score > inc_res.bt_score + float(min_bt_improve)
                )
            )
        )
        if beats_incumbent:
            accepted = True
            switched = True
            chosen_res = best
            reason = (
                f"verified_upgrade:acc={inc_res.acc_adv:.3f}->{best.acc_adv:.3f},"
                f"bt_delta={best.bt_score - inc_res.bt_score:+.4f}"
            )
        elif inc_res.acc_adv >= float(min_accept_acc):
            accepted = True
            switched = False
            chosen_res = inc_res
            reason = "kept_incumbent"
        else:
            if eligible and best.rubric != clean_incumbent:
                accepted = True
                switched = True
                chosen_res = best
                reason = "recovered_from_weak_incumbent"
            else:
                accepted = False
                switched = False
                chosen_res = inc_res
                reason = f"kept_incumbent_below_floor:best_acc={best.acc_adv:.3f}"

    committee = (
        build_hypothesis_committee(
            scored, committee_size=committee_size, jaccard_max=jaccard_max
        )
        if chosen_res is not None
        else []
    )
    return {
        "accepted": bool(accepted),
        "switched": bool(switched),
        "reason": reason,
        "chosen_rubric": chosen_res.rubric if chosen_res is not None else "",
        "chosen_stats": chosen_res.to_summary_dict() if chosen_res is not None else {},
        "incumbent_stats": inc_res.to_summary_dict() if inc_res is not None else {},
        "committee": committee,
        "candidate_results": [r.to_summary_dict() for r in ranked],
    }
