"""Unified baseline abstractions (Base, Online-ICL, Online-DPO, Teacher-SFT, HypReflect, GRASP-RTV)."""

from __future__ import annotations

import re
from typing import Any, Sequence

import torch

from pref_sdpo.lora import disable_lora
from pref_sdpo.losses import (
    normalized_dpo_loss,
    sequence_mean_logprob,
    sft_cross_entropy_loss,
    topk_forward_kl,
    topk_kl_anchor,
    topk_mixture_jsd,
    topk_reverse_kl,
)
from pref_sdpo.memory import local_frozen_chat
from pref_sdpo.templates import align_response, teacher_user

ALL_METHODS = (
    "base",
    "online_icl",
    "online_dpo",
    "teacher_sft",
    "hyp_reflect",
    "grasp_rtv",
    "pref_sdpo",
)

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


def grasp_rtv_filter(teacher_text: str, guideline: str) -> bool:
    """Original passive RTV filter: check whether teacher's single response satisfies key constraints."""
    txt = str(teacher_text or "").strip()
    if not txt:
        return False
    low_g = str(guideline or "").lower()
    if any(k in low_g for k in ("concise", "brief", "short", "3-4")) and len(txt.split()) > 170:
        return False
    return True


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
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-sample training loss for Pref-SDPO and all parametric baselines."""
    zero = torch.zeros((), device=device, dtype=torch.float32)
    q = sample["query"]
    has_g = bool(guideline and guideline.strip())

    if method == "online_dpo":
        win_txt = str(sample.get("win_text") or "").strip()
        lose_txt = str(sample.get("lose_text") or "").strip()
        if not win_txt or not lose_txt:
            return zero, {"loss_dpo": 0.0, "loss_kl": 0.0}
        w_al = align_response(tokenizer, model_family, q, win_txt, include_eos=True)
        l_al = align_response(tokenizer, model_family, q, lose_txt, include_eos=True)
        with disable_lora(model), torch.no_grad():
            ref_w = _response_logits(model, w_al, device)
            ref_l = _response_logits(model, l_al, device)
            ref_w_mlp = sequence_mean_logprob(ref_w, w_al["response_ids"])
            ref_l_mlp = sequence_mean_logprob(ref_l, l_al["response_ids"])
        pol_w = _response_logits(model, w_al, device)
        pol_l = _response_logits(model, l_al, device)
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
        al = align_response(tokenizer, model_family, q, t_txt, include_eos=True)
        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, al, device)
        pol_logits = _response_logits(model, al, device)
        l_sft = sft_cross_entropy_loss(pol_logits, al["response_ids"])
        l_kl = topk_kl_anchor(pol_logits, ref_logits, topk=topk)
        total = l_sft + beta_kl * l_kl
        return total, {"loss_sft": float(l_sft.item()), "loss_kl": float(l_kl.item())}

    if not has_g:
        return zero, {"loss_distill": 0.0, "loss_kl": 0.0}

    stu_rollouts = [t for t in (sample.get("student_rollouts") or []) if t and t.strip()]
    tea_rollouts = [t for t in (sample.get("teacher_rollouts") or []) if t and t.strip()]

    # HypReflect: bilateral reverse-KL with hypothesis fed to BOTH teacher and student
    if method == "hyp_reflect":
        s_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        terms: list[torch.Tensor] = []
        kl_terms: list[torch.Tensor] = []
        for txt in (stu_rollouts + tea_rollouts)[:2]:
            s_al = align_response(tokenizer, model_family, s_prompt, txt, include_eos=True)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=True)
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = _response_logits(model, s_al, device)
            terms.append(topk_reverse_kl(pol_l, tea_l, topk=topk))
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        if not terms:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    # GRASP-RTV: open-loop + RTV filter + Forward-KL
    if method == "grasp_rtv":
        filtered = [t for t in tea_rollouts if grasp_rtv_filter(t, guideline)]
        if not filtered:
            return zero, {"loss_distill": 0.0, "loss_kl": 0.0}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        terms = []
        kl_terms = []
        for txt in filtered[:1]:
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=True)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=True)
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = _response_logits(model, s_al, device)
            terms.append(topk_forward_kl(pol_l, tea_l, topk=topk))
            kl_terms.append(topk_kl_anchor(pol_l, ref_l, topk=topk))
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    # Ours (Pref-SDPO): Mixed-support Top-K Mixture JSD + confidence gate + KL anchor
    t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
    stu_jsd: list[torch.Tensor] = []
    tea_jsd: list[torch.Tensor] = []
    kl_terms = []
    for is_tea, rollouts in ((False, stu_rollouts), (True, tea_rollouts)):
        for txt in rollouts:
            s_al = align_response(tokenizer, model_family, q, txt, include_eos=True)
            t_al = align_response(tokenizer, model_family, t_prompt, txt, include_eos=True)
            if s_al["response_ids"] != t_al["response_ids"]:
                raise AssertionError(f"Student/teacher EOS tokenization mismatch on round={sample.get('round')}")
            with disable_lora(model), torch.no_grad():
                ref_l = _response_logits(model, s_al, device)
                tea_l = _response_logits(model, t_al, device)
            pol_l = _response_logits(model, s_al, device)
            jsd = topk_mixture_jsd(pol_l, tea_l, topk=topk)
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
