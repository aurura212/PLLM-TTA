"""Unified baseline abstractions (Base, Online-ICL, Online-DPO, Teacher-SFT, HypReflect, GRASP-RTV)."""

from __future__ import annotations

import re
from typing import Any, Sequence

import torch

from pref_sdpo.lora import disable_lora
from pref_sdpo.repro import attention
from pref_sdpo.losses import (
    normalized_dpo_loss,
    sequence_mean_logprob,
    sft_cross_entropy_loss,
    topk_forward_kl,
    topk_kl_anchor,
    distillation_jsd,
    topk_reverse_kl,
)
from pref_sdpo.memory import local_frozen_chat
from pref_sdpo.templates import align_response, resolve_include_eos, teacher_user

ALL_METHODS = (
    "base",
    "online_icl",
    "online_dpo",
    "teacher_sft",
    "teacher_only_jsd",
    "gkd_style",
    "hyp_reflect",
    "grasp_rtv",
    "mirror",
    "pref_sdpo",
)

# Paper Table 1 (5 strictly zero-prompt methods x 3 backbones = 15 rows):
# Base, Teacher-SFT (controlled teacher imitation), GRASP-RTV, MIRROR, Pref-SDPO.
PAPER_TABLE1_METHODS = (
    "base",
    "teacher_sft",
    "grasp_rtv",
    "mirror",
    "pref_sdpo",
)

# Full evaluation registry (includes Online-ICL for Table 3, Teacher-Only JSD for Table 2a,
# Online-DPO for Qwen2 Appendix / Shift, and legacy GKD-style).
TABLE1_METHODS = (
    "base",
    "online_icl",
    "online_dpo",
    "teacher_sft",
    "teacher_only_jsd",
    "gkd_style",
    "grasp_rtv",
    "mirror",
    "pref_sdpo",
)

# Official prompt wrapper from external/MIRROR/train/train_mirror.py
MIRROR_REF_HEAD = "Here is a reference solution:\n"
MIRROR_REF_HINT = (
    "\nAfter understanding the reference solution, please try to "
    "solve this problem using your own approach below:\n"
)

# Neutral critique-to-reference revision prompt for independent online MIRROR on HelpSteer2
# (deliberately avoids any fixed brevity/conciseness bias across creative/verbose/concise streams).
MIRROR_REVISION_SYSTEM_PROMPT = (
    "You revise an assistant draft strictly according to a user's feedback while preserving "
    "task correctness and factual consistency."
)
MIRROR_REVISION_USER_TEMPLATE = """Revise the response according to the user's feedback while preserving task correctness and factual consistency.

[Question]
{query}

[Original Response]
{response}

[User Feedback]
{feedback}

Output ONLY the revised response:"""


def build_mirror_teacher_user(query: str, reference_text: str) -> str:
    """Construct MIRROR's reference-conditioned teacher user prompt (REF_MODE='full')."""
    ref = str(reference_text or "").strip()
    if not ref:
        return query
    return f"{query}{MIRROR_REF_HEAD}{ref}{MIRROR_REF_HINT}"

MEMORY_PROMPT_METHODS = frozenset({"online_icl", "hyp_reflect"})


def uses_memory_prompt(method: str) -> bool:
    """Return True ONLY for Online-ICL and HypReflect (zero-preference-prompt contract for others)."""
    return method in MEMORY_PROMPT_METHODS


def is_parametric_method(method: str) -> bool:
    return method not in ("base", "online_icl")


def _response_logits(model, aligned: dict[str, Any], device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def update_hyp_reflect_memory(
    hypotheses: list[dict[str, Any]],
    feedback_text: str,
    round_idx: int,
    *,
    model=None,
    tokenizer=None,
    model_family: str = "qwen2",
    max_hypotheses: int = 4,
) -> tuple[list[dict[str, Any]], str]:
    """Maintain confidence-weighted hypothesis window (1-5) for HypReflect baseline."""
    raw_fb = re.sub(r"\s+", " ", str(feedback_text or "").strip())
    if raw_fb:
        clean = raw_fb[:160]
        if model is not None and tokenizer is not None:
            distilled = local_frozen_chat(
                model,
                tokenizer,
                model_family,
                "Distill the user feedback into one short, topic-agnostic style hypothesis (max 18 words).",
                f"Feedback: {raw_fb}\nOutput one concise rule without bullet or quotes:",
                max_new_tokens=48,
            )
            cand = re.sub(r"^\s*[-*•\"']+", "", distilled).strip().strip("\"'")
            cand = re.sub(r"\s+", " ", cand)
            if 8 <= len(cand) <= 180:
                clean = cand

        matched = False
        for h in hypotheses:
            if h["text"].lower() == clean.lower():
                h["confidence"] = min(5, int(h["confidence"]) + 1)
                h["last_round"] = round_idx
                matched = True
                break
        if not matched:
            hypotheses.append({"text": clean, "confidence": 3, "last_round": round_idx})

    # Periodic reflective consolidation via frozen base model
    if model is not None and tokenizer is not None and hypotheses and (round_idx % 5 == 0 or len(hypotheses) > max_hypotheses):
        listing = "\n".join(
            f"- [Confidence {h['confidence']}/5] {h['text']}" for h in hypotheses
        )
        reflected = local_frozen_chat(
            model,
            tokenizer,
            model_family,
            "Merge redundant hypotheses and keep the top 1 to 4 general preference rules with confidence scores 1-5.",
            f"{listing}\n\nOutput lines strictly formatted as: - [Confidence k/5] <rule>",
            max_new_tokens=140,
        )
        parsed_hyps: list[dict[str, Any]] = []
        seen_txt: set[str] = set()
        for line in reflected.splitlines():
            m = re.match(r"^\s*[-*•]?\s*\[Confidence\s+([1-5])(?:/5)?\]\s+(.+\S)\s*$", line.strip(), re.IGNORECASE)
            if not m:
                continue
            conf = int(m.group(1))
            txt = re.sub(r"\s+", " ", m.group(2)).strip()
            low = txt.lower()
            if len(txt) >= 8 and low not in seen_txt:
                seen_txt.add(low)
                parsed_hyps.append({"text": txt[:180], "confidence": conf, "last_round": round_idx})
        if parsed_hyps:
            hypotheses[:] = parsed_hyps

    hypotheses.sort(key=lambda x: (int(x["confidence"]), int(x["last_round"])), reverse=True)
    hypotheses[:] = hypotheses[:max_hypotheses]

    if not hypotheses:
        return hypotheses, ""
    rubric = "\n".join(f"- [Confidence {h['confidence']}/5] {h['text']}" for h in hypotheses)
    return hypotheses, rubric


def open_loop_summarize(
    comments: Sequence[str],
    *,
    model=None,
    tokenizer=None,
    model_family: str = "qwen2",
) -> str:
    """Open-loop summarization for GRASP-RTV (no 3D student-trajectory probe or rewrite)."""
    recent = [c.strip() for c in comments[-12:] if c and c.strip()]
    if not recent:
        return ""
    if model is not None and tokenizer is not None:
        raw = local_frozen_chat(
            model,
            tokenizer,
            model_family,
            "Summarize recurring user preferences into 3 short bullet points.",
            "\n".join(f"- {c}" for c in recent),
            max_new_tokens=110,
        )
        lines = [l.strip() for l in raw.splitlines() if l.strip().startswith(("-", "*"))][:4]
        if lines:
            return "\n".join(lines)
    return "\n".join(f"- {c[:120]}" for c in recent[-3:])


def _deterministic_rtv_fallback(txt: str, guideline: str) -> bool:
    low_g = str(guideline or "").lower()
    if any(k in low_g for k in ("concise", "brief", "short", "3-4")) and len(txt.split()) > 170:
        return False
    return True


def grasp_rtv_filter(
    teacher_text: str,
    guideline: str,
    *,
    model=None,
    tokenizer=None,
    model_family: str = "qwen2",
    tau: float = 0.75,
) -> bool:
    """Rubric-based Teacher Validation (RTV): LLM-as-judge aspect coverage check when model is provided."""
    txt = str(teacher_text or "").strip()
    if not txt:
        return False
    clean_g = str(guideline or "").strip()
    if not clean_g:
        return False
    if model is not None and tokenizer is not None:
        aspects = [
            re.sub(r"^\s*[-*•\d.)]+\s*", "", ln).strip()
            for ln in clean_g.splitlines()
            if ln.strip()
        ][:4]
        rubric_block = "\n".join(f"{i}. {a}" for i, a in enumerate(aspects, start=1)) if aspects else clean_g
        n_aspects = max(len(aspects), 1)
        verdict = local_frozen_chat(
            model,
            tokenizer,
            model_family,
            "You are a strict rubric validator. Check whether the candidate response satisfies the user preference guidelines.",
            (
                f"Guidelines ({n_aspects} items):\n{rubric_block}\n\n"
                f"Candidate response:\n{txt[:1200]}\n\n"
                f"Score how many of the guidelines are clearly satisfied in the exact format: "
                f"SCORE: <satisfied>/{n_aspects}"
            ),
            max_new_tokens=32,
        )
        m = re.search(r"SCORE\s*:\s*(\d+)\s*/\s*(\d+)", verdict, re.IGNORECASE)
        if m:
            num, den = int(m.group(1)), max(int(m.group(2)), 1)
            return (num / den) >= float(tau)
        low_v = verdict.strip().lower()
        if re.search(r"\b(pass|yes)\b", low_v) and not re.search(r"\b(fail|no)\b", low_v):
            return True
        if re.search(r"\b(fail|no)\b", low_v) and not re.search(r"\b(pass|yes)\b", low_v):
            return False
    return _deterministic_rtv_fallback(txt, clean_g)


def compute_method_sample_loss(
    model,
    tokenizer,
    model_family: str,
    sample: dict[str, Any],
    *,
    method: str,
    guideline: str,
    device: torch.device,
    topk: int = 100,
    beta_kl: float = 0.015,
    beta_dpo: float = 2.0,
    confidence_weight: float = 1.0,
    teacher_support_weight: float = 0.7,
    jsd_scale: float = 2.0,
    weighting: str = "uniform",
    weight_seed: int = 0,
    diagnostics: list | None = None,
    attention_policy: str = "default",
    max_new_tokens: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-sample training loss for Pref-SDPO and all parametric baselines."""
    def policy(model, aligned, device):
        with attention(attention_policy):
            return _response_logits(model, aligned, device)

    zero = torch.zeros((), device=device, dtype=torch.float32)
    q = sample["query"]
    has_g = bool(guideline and guideline.strip())
    eff_max_tok = sample.get("max_new_tokens") or max_new_tokens
    stu_eos_hits = sample.get("student_eos_hits") or ()
    tea_eos_hits = sample.get("teacher_eos_hits") or ()

    if method == "online_dpo":
        win_txt = str(sample.get("win_text") or "").strip()
        lose_txt = str(sample.get("lose_text") or "").strip()
        if not win_txt or not lose_txt:
            return zero, {"loss_dpo": 0.0, "loss_kl": 0.0}
        w_eos = resolve_include_eos(
            tokenizer, win_txt, eos_hit=sample.get("win_eos_hit"), max_new_tokens=eff_max_tok
        )
        l_eos = resolve_include_eos(
            tokenizer, lose_txt, eos_hit=sample.get("lose_eos_hit"), max_new_tokens=eff_max_tok
        )
        w_al = align_response(tokenizer, model_family, q, win_txt, include_eos=w_eos)
        l_al = align_response(tokenizer, model_family, q, lose_txt, include_eos=l_eos)
        with disable_lora(model), torch.no_grad():
            ref_w = _response_logits(model, w_al, device)
            ref_l = _response_logits(model, l_al, device)
            ref_w_mlp = sequence_mean_logprob(ref_w, w_al["response_ids"])
            ref_l_mlp = sequence_mean_logprob(ref_l, l_al["response_ids"])
        pol_w = policy(model, w_al, device)
        pol_l = policy(model, l_al, device)
        pol_w_mlp = sequence_mean_logprob(pol_w, w_al["response_ids"])
        pol_l_mlp = sequence_mean_logprob(pol_l, l_al["response_ids"])
        l_dpo = normalized_dpo_loss(pol_w_mlp, pol_l_mlp, ref_w_mlp, ref_l_mlp, beta=beta_dpo)
        l_kl = 0.5 * (topk_kl_anchor(pol_w, ref_w, topk=topk) + topk_kl_anchor(pol_l, ref_l, topk=topk))
        total = l_dpo + beta_kl * l_kl
        return total, {"loss_dpo": float(l_dpo.item()), "loss_kl": float(l_kl.item())}

    if method == "teacher_sft":
        tea_rollouts = [t for t in (sample.get("teacher_rollouts") or []) if t and t.strip()]
        if not tea_rollouts:
            return zero, {"loss_sft": 0.0, "loss_kl": 0.0}
        t_txt = tea_rollouts[0]
        t_eos = resolve_include_eos(
            tokenizer,
            t_txt,
            eos_hit=tea_eos_hits[0] if len(tea_eos_hits) > 0 else None,
            max_new_tokens=eff_max_tok,
        )
        al = align_response(tokenizer, model_family, q, t_txt, include_eos=t_eos)
        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, al, device)
        pol_logits = policy(model, al, device)
        l_sft = sft_cross_entropy_loss(pol_logits, al["response_ids"])
        l_kl = topk_kl_anchor(pol_logits, ref_logits, topk=topk)
        total = l_sft + beta_kl * l_kl
        return total, {"loss_sft": float(l_sft.item()), "loss_kl": float(l_kl.item())}

    if not has_g and method != "mirror":
        return zero, {"loss_distill": 0.0, "loss_kl": 0.0}

    stu_rollouts = [t for t in (sample.get("student_rollouts") or []) if t and t.strip()]
    tea_rollouts = [t for t in (sample.get("teacher_rollouts") or []) if t and t.strip()]

    # HypReflect: bilateral reverse-KL between hypothesis-guided student and hindsight-feedback teacher
    if method == "hyp_reflect":
        fb = re.sub(r"\s+", " ", str(sample.get("critique_comment") or "").strip())
        if fb.lower().rstrip(".") == "accepted":
            fb = ""
        if not fb:
            pos_txt = re.sub(r"\s+", " ", str(sample.get("pos_text") or "").strip())
            if pos_txt:
                fb = f"User revised the draft to match preferred style: {pos_txt[:240]}"
        if not fb:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        s_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        t_guideline = f"{guideline}\n- Turn-specific user feedback to satisfy: {fb[:240]}"
        t_prompt = teacher_user(q, guideline=t_guideline, mode="guideline_induced")
        terms: list[torch.Tensor] = []
        kl_terms: list[torch.Tensor] = []
        for txt, hit in (
            [(stu_rollouts[0], stu_eos_hits[0] if len(stu_eos_hits) > 0 else None)] if stu_rollouts else []
        ) + (
            [(tea_rollouts[0], tea_eos_hits[0] if len(tea_eos_hits) > 0 else None)] if tea_rollouts else []
        ):
            inc_eos = resolve_include_eos(tokenizer, txt, eos_hit=hit, max_new_tokens=eff_max_tok)
            s_al = align_response(tokenizer, model_family, s_prompt, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = policy(model, s_al, device)
            terms.append(topk_reverse_kl(pol_l, tea_l, topk=topk))
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        if not terms:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    # GRASP-RTV: open-loop + RTV filter on teacher + On-Policy Forward-KL on student rollout
    if method == "grasp_rtv":
        if "rtv_passed" in sample:
            rtv_ok = bool(sample["rtv_passed"])
        else:
            rtv_ok = any(grasp_rtv_filter(t, guideline) for t in tea_rollouts)
        if not rtv_ok:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        if stu_rollouts:
            rollout_pairs = [(stu_rollouts[0], stu_eos_hits[0] if len(stu_eos_hits) > 0 else None)]
        elif tea_rollouts:
            rollout_pairs = [(tea_rollouts[0], tea_eos_hits[0] if len(tea_eos_hits) > 0 else None)]
        else:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        terms = []
        kl_terms = []
        for txt, hit in rollout_pairs:
            inc_eos = resolve_include_eos(tokenizer, txt, eos_hit=hit, max_new_tokens=eff_max_tok)
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = policy(model, s_al, device)
            terms.append(topk_forward_kl(pol_l, tea_l, topk=topk))
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    # Teacher-only JSD: Top-K JSD + task KL on teacher rollouts only (isolates student trajectory JSD)
    if method == "teacher_only_jsd":
        if not tea_rollouts:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        tea_jsd = []
        kl_terms = []
        for i, txt in enumerate(tea_rollouts):
            inc_eos = resolve_include_eos(
                tokenizer,
                txt,
                eos_hit=tea_eos_hits[i] if i < len(tea_eos_hits) else None,
                max_new_tokens=eff_max_tok,
            )
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            if s_al["response_ids"] != t_al["response_ids"]:
                raise AssertionError(f"Student/teacher EOS tokenization mismatch on round={sample.get('round')}")
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = policy(model, s_al, device)
            tea_jsd.append(
                distillation_jsd(
                    pol_l, tea_l, ref_l, topk=topk, weighting=weighting, seed=weight_seed + 1
                )
            )
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        l_sdpo = torch.stack(tea_jsd).mean()
        l_kl = torch.stack(kl_terms).mean()
        total = float(jsd_scale) * float(confidence_weight) * l_sdpo + beta_kl * l_kl
        return total, {"loss_distill": float(l_sdpo.item()), "loss_kl": float(l_kl.item())}

    # GKD-style: on-policy student-trajectory JSD (no teacher rollout JSD, no confidence gating)
    if method == "gkd_style":
        if not stu_rollouts:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        stu_jsd = []
        kl_terms = []
        for i, txt in enumerate(stu_rollouts):
            inc_eos = resolve_include_eos(
                tokenizer,
                txt,
                eos_hit=stu_eos_hits[i] if i < len(stu_eos_hits) else None,
                max_new_tokens=eff_max_tok,
            )
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            if s_al["response_ids"] != t_al["response_ids"]:
                raise AssertionError(f"Student/teacher EOS tokenization mismatch on round={sample.get('round')}")
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = policy(model, s_al, device)
            stu_jsd.append(
                distillation_jsd(
                    pol_l, tea_l, ref_l, topk=topk, weighting=weighting, seed=weight_seed
                )
            )
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        l_sdpo = torch.stack(stu_jsd).mean()
        l_kl = torch.stack(kl_terms).mean()
        total = float(jsd_scale) * l_sdpo + beta_kl * l_kl
        return total, {"loss_distill": float(l_sdpo.item()), "loss_kl": float(l_kl.item())}

    # MIRROR (official main-table setting, Appendix A.4 & Table 12): frozen initial base teacher
    # pi_theta0(.|c_T) conditioned on the reference solution, pure generalized JSD (beta=0.5) on
    # the student's own online rollout, no SFT, no confidence gate, no task KL.
    if method == "mirror":
        ref_txt = str(sample.get("pos_text") or "").strip() or (tea_rollouts[0] if tea_rollouts else "")
        if not stu_rollouts or not ref_txt:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        t_prompt = build_mirror_teacher_user(q, ref_txt)
        was_training = model.training
        terms = []
        for i, txt in enumerate(stu_rollouts[:1]):
            inc_eos = resolve_include_eos(
                tokenizer,
                txt,
                eos_hit=stu_eos_hits[i] if i < len(stu_eos_hits) else None,
                max_new_tokens=eff_max_tok,
            )
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            if s_al["response_ids"] != t_al["response_ids"]:
                raise AssertionError(f"MIRROR tokenization mismatch on round={sample.get('round')}")
            model.eval()
            try:
                with disable_lora(model), torch.no_grad():
                    tea_l = _response_logits(model, t_al, device)
            finally:
                if was_training:
                    model.train()
            pol_l = policy(model, s_al, device)
            terms.append(distillation_jsd(pol_l, tea_l, tea_l, topk=topk, weighting="uniform", seed=weight_seed))
        l_dist = torch.stack(terms).mean()
        return l_dist, {"loss_distill": float(l_dist.item()), "loss_kl": 0.0}

    # Ours (Pref-SDPO): Mixed-support Top-K Mixture JSD + confidence gate + KL anchor
    t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
    stu_jsd: list[torch.Tensor] = []
    tea_jsd: list[torch.Tensor] = []
    kl_terms = []
    for is_tea, rollouts, eos_list in (
        (False, stu_rollouts, stu_eos_hits),
        (True, tea_rollouts, tea_eos_hits),
    ):
        for i, txt in enumerate(rollouts):
            inc_eos = resolve_include_eos(
                tokenizer,
                txt,
                eos_hit=eos_list[i] if i < len(eos_list) else None,
                max_new_tokens=eff_max_tok,
            )
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=inc_eos)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos)
            if s_al["response_ids"] != t_al["response_ids"]:
                raise AssertionError(f"Student/teacher EOS tokenization mismatch on round={sample.get('round')}")
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = policy(model, s_al, device)
            info = {"support": "teacher" if is_tea else "student"} if diagnostics is not None else None
            jsd = distillation_jsd(pol_l, tea_l, ref_l, topk=topk, weighting=weighting,
                                   seed=weight_seed + int(is_tea), diagnostics=info)
            if info is not None:
                with torch.no_grad():
                    info["logprob_gain"] = float(sequence_mean_logprob(pol_l, s_al["response_ids"])
                                                 - sequence_mean_logprob(ref_l, s_al["response_ids"]))
                diagnostics.append(info)
            (tea_jsd if is_tea else stu_jsd).append(jsd)
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))

    if stu_jsd and tea_jsd:
        w_tea = float(min(1.0, max(0.0, teacher_support_weight)))
        l_sdpo = (1.0 - w_tea) * torch.stack(stu_jsd).mean() + w_tea * torch.stack(tea_jsd).mean()
    elif stu_jsd:
        l_sdpo = torch.stack(stu_jsd).mean()
    elif tea_jsd:
        l_sdpo = torch.stack(tea_jsd).mean()
    else:
        return zero, {"loss_distill": 0.0, "loss_kl": 0.0}

    l_kl = torch.stack(kl_terms).mean() if kl_terms else zero
    total = float(jsd_scale) * float(confidence_weight) * l_sdpo + beta_kl * l_kl
    return total, {"loss_distill": float(l_sdpo.item()), "loss_kl": float(l_kl.item())}
