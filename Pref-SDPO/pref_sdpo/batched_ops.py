"""Batched Anchor response cache, microbatched forward/backward, and unified optimizer step."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

import torch

from pref_sdpo.baselines import build_mirror_teacher_user, grasp_rtv_filter
from pref_sdpo.gpu_guard import require_gpu_guard
from pref_sdpo.lora import disable_lora
from pref_sdpo.losses import (
    distillation_jsd,
    normalized_dpo_loss,
    sequence_mean_logprob,
    sft_cross_entropy_loss,
    topk_forward_kl,
    topk_kl_anchor,
    topk_reverse_kl,
)
from pref_sdpo.repro import attention
from pref_sdpo.templates import (
    DEFAULT_SYSTEM_PROMPT,
    align_response,
    apply_chat_template_safe,
    assert_no_thinking_leak,
    get_pad_token_id,
    resolve_include_eos,
    teacher_user,
)


def _rubric_hash(text: str) -> str:
    import hashlib

    clean = str(text or "").strip()
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12] if clean else ""


class AnchorResponseCache:
    """Disk-backed frozen-base response cache for Anchor KL queries."""

    def __init__(
        self,
        cache_path: str | Path | None,
        *,
        backbone: str,
        model_family: str,
        max_new_tokens: int = 96,
    ) -> None:
        self.backbone = str(backbone)
        self.model_family = str(model_family)
        self.max_new_tokens = int(max_new_tokens)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.responses: dict[str, str] = {}
        self.eos_hits: dict[str, bool | None] = {}
        self.aligned: dict[str, dict[str, Any] | None] = {}
        self._load()

    def _load(self) -> None:
        if self.cache_path is None or not self.cache_path.is_file():
            return
        with self.cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    row.get("backbone") == self.backbone
                    and int(row.get("max_new_tokens", -1)) == self.max_new_tokens
                ):
                    q = str(row["query"])
                    self.responses[q] = str(row.get("response", ""))
                    if "eos_hit" in row:
                        self.eos_hits[q] = bool(row["eos_hit"])

    def _append_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        if self.cache_path is None or not rows:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def get_aligned(self, query: str, tokenizer) -> dict[str, Any] | None:
        if query in self.aligned:
            return self.aligned[query]
        if query not in self.responses:
            raise KeyError(f"Anchor query missing from cache: {query[:60]!r}")
        ans = self.responses[query]
        if not ans:
            self.aligned[query] = None
            return None
        inc_eos = resolve_include_eos(
            tokenizer,
            ans,
            eos_hit=self.eos_hits.get(query),
            max_new_tokens=self.max_new_tokens,
        )
        al = align_response(tokenizer, self.model_family, query, ans, include_eos=inc_eos)
        self.aligned[query] = al
        return al

    def warm_queries(
        self,
        model,
        tokenizer,
        queries: Sequence[str],
        *,
        device: torch.device,
        batch_size: int = 64,
    ) -> int:
        require_gpu_guard(device, locked=True)
        missing: list[str] = []
        seen: set[str] = set()
        for q in queries:
            if q not in self.responses and q not in seen:
                seen.add(q)
                missing.append(q)
        if not missing:
            return 0

        prev_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        pad_id = get_pad_token_id(tokenizer)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        was_training = model.training
        model.eval()
        added_rows: list[dict[str, Any]] = []
        try:
            with disable_lora(model), torch.inference_mode():
                for start in range(0, len(missing), max(1, int(batch_size))):
                    chunk = missing[start : start + max(1, int(batch_size))]
                    prompts = [
                        apply_chat_template_safe(
                            tokenizer,
                            self.model_family,
                            [
                                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                                {"role": "user", "content": q},
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for q in chunk
                    ]
                    encoded = tokenizer(
                        prompts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    ).to(device)
                    p_width = encoded["input_ids"].shape[1]
                    gen = model.generate(
                        **encoded,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=self.max_new_tokens,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                    for q, seq in zip(chunk, gen[:, p_width:]):
                        toks = seq.tolist()
                        eos_hit = (eos_id is not None) and (eos_id in toks)
                        if eos_hit:
                            toks = toks[: toks.index(eos_id) + 1]
                        txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                        if self.model_family == "qwen3":
                            assert_no_thinking_leak(txt, toks, tokenizer)
                        self.responses[q] = txt
                        self.eos_hits[q] = bool(eos_hit)
                        added_rows.append(
                            {
                                "backbone": self.backbone,
                                "model_family": self.model_family,
                                "max_new_tokens": self.max_new_tokens,
                                "query": q,
                                "response": txt,
                                "eos_hit": bool(eos_hit),
                            }
                        )
        finally:
            tokenizer.padding_side = prev_side
            if was_training:
                model.train()

        self._append_rows(added_rows)
        return len(added_rows)


def _pack_microbatches(
    lengths: Sequence[int],
    *,
    max_tokens: int,
    max_seqs: int,
) -> list[list[int]]:
    """Group sequence indices sorted by length so each microbatch fits token/seq limits."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        seq_len = lengths[idx]
        if cur:
            new_max_len = max(seq_len, lengths[cur[-1]])
            if len(cur) + 1 > max_seqs or (len(cur) + 1) * new_max_len > max_tokens:
                batches.append(cur)
                cur = []
        cur.append(idx)
    if cur:
        batches.append(cur)
    return batches


def batched_forward_response_logits(
    model,
    aligned_list: Sequence[dict[str, Any]],
    *,
    pad_id: int,
    device: torch.device,
    max_tokens_per_microbatch: int = 4096,
    max_seqs_per_microbatch: int = 16,
    grad_enabled: bool = False,
    attention_policy: str = "default",
) -> list[torch.Tensor]:
    """Run microbatched causal forward passes and slice exact response logits."""
    require_gpu_guard(device, locked=True)
    if not aligned_list:
        return []

    lengths = [len(al["full_ids"]) for al in aligned_list]
    microbatches = _pack_microbatches(
        lengths,
        max_tokens=max(1, int(max_tokens_per_microbatch)),
        max_seqs=max(1, int(max_seqs_per_microbatch)),
    )
    results: list[torch.Tensor | None] = [None] * len(aligned_list)

    for chunk_indices in microbatches:
        max_len = max(lengths[i] for i in chunk_indices)
        bsz = len(chunk_indices)
        input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for row_i, orig_idx in enumerate(chunk_indices):
            seq = aligned_list[orig_idx]["full_ids"]
            seq_len = len(seq)
            input_ids[row_i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[row_i, :seq_len] = 1
        pos_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

        if grad_enabled:
            with attention(attention_policy):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                ).logits
        else:
            with torch.no_grad():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                ).logits

        for row_i, orig_idx in enumerate(chunk_indices):
            al = aligned_list[orig_idx]
            sl = logits[row_i, al["logit_start"] : al["logit_end"]]
            results[orig_idx] = sl if grad_enabled else sl.clone()
        del logits

    return [r for r in results if r is not None]


def _build_slot_spec(
    b_item: dict[str, Any],
    *,
    method: str,
    guideline: str,
    confidence: float,
    tokenizer,
    model_family: str,
    weight_seed: int,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    q = b_item["query"]
    has_g = bool(guideline and guideline.strip())
    eff_max_tok = b_item.get("max_new_tokens") or max_new_tokens
    stu_eos_hits = b_item.get("student_eos_hits") or ()
    tea_eos_hits = b_item.get("teacher_eos_hits") or ()

    if method == "online_dpo":
        win_txt = str(b_item.get("win_text") or "").strip()
        lose_txt = str(b_item.get("lose_text") or "").strip()
        if not win_txt or not lose_txt:
            return {"active": False, "zero_keys": ("loss_dpo", "loss_kl")}
        w_eos = resolve_include_eos(
            tokenizer, win_txt, eos_hit=b_item.get("win_eos_hit"), max_new_tokens=eff_max_tok
        )
        l_eos = resolve_include_eos(
            tokenizer, lose_txt, eos_hit=b_item.get("lose_eos_hit"), max_new_tokens=eff_max_tok
        )
        w_al = align_response(tokenizer, model_family, q, win_txt, include_eos=w_eos)
        l_al = align_response(tokenizer, model_family, q, lose_txt, include_eos=l_eos)
        return {
            "active": True,
            "kind": "online_dpo",
            "w_al": w_al,
            "l_al": l_al,
            "pol_als": [w_al, l_al],
            "ref_als": [w_al, l_al],
            "tea_als": [],
        }

    if method == "teacher_sft":
        tea_rollouts = [t for t in (b_item.get("teacher_rollouts") or []) if t and t.strip()]
        if not tea_rollouts:
            return {"active": False, "zero_keys": ("loss_sft", "loss_kl")}
        t_eos = resolve_include_eos(
            tokenizer,
            tea_rollouts[0],
            eos_hit=tea_eos_hits[0] if len(tea_eos_hits) > 0 else None,
            max_new_tokens=eff_max_tok,
        )
        al = align_response(tokenizer, model_family, q, tea_rollouts[0], include_eos=t_eos)
        return {
            "active": True,
            "kind": "teacher_sft",
            "al": al,
            "pol_als": [al],
            "ref_als": [al],
            "tea_als": [],
        }

    if not has_g and method != "mirror":
        return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}

    stu_rollouts = [t for t in (b_item.get("student_rollouts") or []) if t and t.strip()]
    tea_rollouts = [t for t in (b_item.get("teacher_rollouts") or []) if t and t.strip()]

    if method == "hyp_reflect":
        fb = re.sub(r"\s+", " ", str(b_item.get("critique_comment") or "").strip())
        if fb.lower().rstrip(".") == "accepted":
            fb = ""
        if not fb:
            pos_txt = re.sub(r"\s+", " ", str(b_item.get("pos_text") or "").strip())
            if pos_txt:
                fb = f"User revised the draft to match preferred style: {pos_txt[:240]}"
        if not fb:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        rollout_pairs = (
            [(stu_rollouts[0], stu_eos_hits[0] if len(stu_eos_hits) > 0 else None)] if stu_rollouts else []
        ) + (
            [(tea_rollouts[0], tea_eos_hits[0] if len(tea_eos_hits) > 0 else None)] if tea_rollouts else []
        )
        if not rollout_pairs:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        s_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        t_guideline = f"{guideline}\n- Turn-specific user feedback to satisfy: {fb[:240]}"
        t_prompt = teacher_user(q, guideline=t_guideline, mode="guideline_induced")
        s_als = []
        t_als = []
        for txt, hit in rollout_pairs:
            inc_eos = resolve_include_eos(tokenizer, txt, eos_hit=hit, max_new_tokens=eff_max_tok)
            s_als.append(align_response(tokenizer, model_family, s_prompt, txt, include_eos=inc_eos))
            t_als.append(align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos))
        return {
            "active": True,
            "kind": "hyp_reflect",
            "pol_als": s_als,
            "ref_als": s_als,
            "tea_als": t_als,
        }

    if method == "grasp_rtv":
        if "rtv_passed" in b_item:
            rtv_ok = bool(b_item["rtv_passed"])
        else:
            rtv_ok = any(grasp_rtv_filter(t, guideline) for t in tea_rollouts)
        if stu_rollouts:
            rollout_pairs = [(stu_rollouts[0], stu_eos_hits[0] if len(stu_eos_hits) > 0 else None)]
        elif tea_rollouts:
            rollout_pairs = [(tea_rollouts[0], tea_eos_hits[0] if len(tea_eos_hits) > 0 else None)]
        else:
            rollout_pairs = []
        if not rtv_ok or not rollout_pairs:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        s_als = []
        t_als = []
        for txt, hit in rollout_pairs:
            inc_eos = resolve_include_eos(tokenizer, txt, eos_hit=hit, max_new_tokens=eff_max_tok)
            s_als.append(align_response(tokenizer, model_family, q, txt, include_eos=inc_eos))
            t_als.append(align_response(tokenizer, model_family, t_prompt, txt, include_eos=inc_eos))
        return {
            "active": True,
            "kind": "grasp_rtv",
            "pol_als": s_als,
            "ref_als": s_als,
            "tea_als": t_als,
        }

    if method == "teacher_only_jsd":
        if not tea_rollouts:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        s_als = []
        t_als = []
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
                raise AssertionError(
                    f"Student/teacher EOS tokenization mismatch on round={b_item.get('round')}"
                )
            s_als.append(s_al)
            t_als.append(t_al)
        return {
            "active": True,
            "kind": "teacher_only_jsd",
            "confidence": float(confidence),
            "weight_seed": int(weight_seed) + 1,
            "pol_als": s_als,
            "ref_als": s_als,
            "tea_als": t_als,
        }

    if method == "gkd_style":
        if not stu_rollouts:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
        s_als = []
        t_als = []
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
                raise AssertionError(
                    f"Student/teacher EOS tokenization mismatch on round={b_item.get('round')}"
                )
            s_als.append(s_al)
            t_als.append(t_al)
        return {
            "active": True,
            "kind": "gkd_style",
            "weight_seed": int(weight_seed),
            "pol_als": s_als,
            "ref_als": s_als,
            "tea_als": t_als,
        }

    if method == "mirror":
        ref_txt = str(b_item.get("pos_text") or "").strip() or (tea_rollouts[0] if tea_rollouts else "")
        if not stu_rollouts or not ref_txt:
            return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}
        t_prompt = build_mirror_teacher_user(q, ref_txt)
        s_als = []
        t_als = []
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
                raise AssertionError(
                    f"MIRROR tokenization mismatch on round={b_item.get('round')}"
                )
            s_als.append(s_al)
            t_als.append(t_al)
        return {
            "active": True,
            "kind": "mirror",
            "weight_seed": int(weight_seed),
            "pol_als": s_als,
            "ref_als": [],
            "tea_als": t_als,
            "self_teacher": False,
        }

    # pref_sdpo
    t_prompt = teacher_user(q, guideline=guideline, mode="guideline_induced")
    stu_s_als: list[dict[str, Any]] = []
    stu_t_als: list[dict[str, Any]] = []
    tea_s_als: list[dict[str, Any]] = []
    tea_t_als: list[dict[str, Any]] = []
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
                raise AssertionError(
                    f"Student/teacher EOS tokenization mismatch on round={b_item.get('round')}"
                )
            if is_tea:
                tea_s_als.append(s_al)
                tea_t_als.append(t_al)
            else:
                stu_s_als.append(s_al)
                stu_t_als.append(t_al)

    if not stu_s_als and not tea_s_als:
        return {"active": False, "zero_keys": ("loss_distill", "loss_kl")}

    return {
        "active": True,
        "kind": "pref_sdpo",
        "stu_count": len(stu_s_als),
        "tea_count": len(tea_s_als),
        "confidence": float(confidence),
        "weight_seed": int(weight_seed),
        "pol_als": stu_s_als + tea_s_als,
        "ref_als": stu_s_als + tea_s_als,
        "tea_als": stu_t_als + tea_t_als,
    }


def _compute_slot_loss_from_logits(
    spec: dict[str, Any],
    pol_logits: Sequence[torch.Tensor],
    ref_logits: Sequence[torch.Tensor],
    tea_logits: Sequence[torch.Tensor],
    *,
    topk: int,
    beta_kl: float,
    beta_dpo: float,
    teacher_support_weight: float,
    jsd_scale: float,
    weighting: str,
    diagnostics: list | None,
    task_kl_scope: str = "all",
) -> tuple[torch.Tensor, dict[str, float]]:
    kind = spec["kind"]
    if kind == "online_dpo":
        pol_w, pol_l = pol_logits[0], pol_logits[1]
        ref_w, ref_l = ref_logits[0], ref_logits[1]
        with torch.no_grad():
            ref_w_mlp = sequence_mean_logprob(ref_w, spec["w_al"]["response_ids"])
            ref_l_mlp = sequence_mean_logprob(ref_l, spec["l_al"]["response_ids"])
        pol_w_mlp = sequence_mean_logprob(pol_w, spec["w_al"]["response_ids"])
        pol_l_mlp = sequence_mean_logprob(pol_l, spec["l_al"]["response_ids"])
        l_dpo = normalized_dpo_loss(pol_w_mlp, pol_l_mlp, ref_w_mlp, ref_l_mlp, beta=beta_dpo)
        l_kl = 0.5 * (topk_kl_anchor(pol_w, ref_w, topk=topk) + topk_kl_anchor(pol_l, ref_l, topk=topk))
        return l_dpo + beta_kl * l_kl, {"loss_dpo": float(l_dpo.item()), "loss_kl": float(l_kl.item())}

    if kind == "teacher_sft":
        pol_l = pol_logits[0]
        ref_l = ref_logits[0]
        l_sft = sft_cross_entropy_loss(pol_l, spec["al"]["response_ids"])
        l_kl = topk_kl_anchor(pol_l, ref_l, topk=topk)
        return l_sft + beta_kl * l_kl, {"loss_sft": float(l_sft.item()), "loss_kl": float(l_kl.item())}

    if kind == "hyp_reflect":
        terms = [topk_reverse_kl(p, t, topk=topk) for p, t in zip(pol_logits, tea_logits)]
        kl_terms = [topk_kl_anchor(p, r, topk=topk) for p, r in zip(pol_logits, ref_logits)]
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    if kind == "grasp_rtv":
        terms = [topk_forward_kl(p, t, topk=topk) for p, t in zip(pol_logits, tea_logits)]
        kl_terms = [topk_kl_anchor(p, r, topk=topk) for p, r in zip(pol_logits, ref_logits)]
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        return l_dist + beta_kl * l_kl, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    if kind == "teacher_only_jsd":
        terms = [
            distillation_jsd(
                p, t, r, topk=topk, weighting=weighting, seed=spec["weight_seed"]
            )
            for p, t, r in zip(pol_logits, tea_logits, ref_logits)
        ]
        kl_terms = [topk_kl_anchor(p, r, topk=topk) for p, r in zip(pol_logits, ref_logits)]
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        total = float(jsd_scale) * float(spec["confidence"]) * l_dist + beta_kl * l_kl
        return total, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    if kind == "gkd_style":
        terms = [
            distillation_jsd(
                p, t, r, topk=topk, weighting=weighting, seed=spec["weight_seed"]
            )
            for p, t, r in zip(pol_logits, tea_logits, ref_logits)
        ]
        kl_terms = [topk_kl_anchor(p, r, topk=topk) for p, r in zip(pol_logits, ref_logits)]
        l_dist = torch.stack(terms).mean()
        l_kl = torch.stack(kl_terms).mean()
        total = float(jsd_scale) * l_dist + beta_kl * l_kl
        return total, {"loss_distill": float(l_dist.item()), "loss_kl": float(l_kl.item())}

    if kind == "mirror":
        terms = [
            distillation_jsd(
                p, t, t, topk=topk, weighting="uniform", seed=spec["weight_seed"]
            )
            for p, t in zip(pol_logits, tea_logits)
        ]
        l_dist = torch.stack(terms).mean()
        return l_dist, {"loss_distill": float(l_dist.item()), "loss_kl": 0.0}

    # pref_sdpo
    if task_kl_scope not in ("all", "teacher_only"):
        raise ValueError(f"Unsupported task_kl_scope={task_kl_scope!r}")
    n_stu = spec["stu_count"]
    w_tea = float(min(1.0, max(0.0, teacher_support_weight)))
    skip_tea_jsd = n_stu > 0 and spec.get("tea_count", 0) > 0 and w_tea <= 0.0
    skip_stu_jsd = n_stu > 0 and spec.get("tea_count", 0) > 0 and w_tea >= 1.0
    stu_jsd: list[torch.Tensor] = []
    tea_jsd: list[torch.Tensor] = []
    stu_kl: list[torch.Tensor] = []
    tea_kl: list[torch.Tensor] = []
    for pos, (p, t, r, s_al) in enumerate(zip(pol_logits, tea_logits, ref_logits, spec["pol_als"])):
        is_tea = pos >= n_stu
        if not (skip_tea_jsd if is_tea else skip_stu_jsd):
            info = {"support": "teacher" if is_tea else "student"} if diagnostics is not None else None
            jsd = distillation_jsd(
                p,
                t,
                r,
                topk=topk,
                weighting=weighting,
                seed=spec["weight_seed"] + int(is_tea),
                diagnostics=info,
            )
            if info is not None:
                with torch.no_grad():
                    info["logprob_gain"] = float(
                        sequence_mean_logprob(p, s_al["response_ids"])
                        - sequence_mean_logprob(r, s_al["response_ids"])
                    )
                diagnostics.append(info)
            (tea_jsd if is_tea else stu_jsd).append(jsd)
        if task_kl_scope == "all" or is_tea:
            (tea_kl if is_tea else stu_kl).append(topk_kl_anchor(p, r, topk=topk))

    if stu_jsd and tea_jsd:
        l_sdpo = (1.0 - w_tea) * torch.stack(stu_jsd).mean() + w_tea * torch.stack(tea_jsd).mean()
    elif stu_jsd:
        l_sdpo = torch.stack(stu_jsd).mean()
    else:
        l_sdpo = torch.stack(tea_jsd).mean()

    kl_terms = tea_kl if task_kl_scope == "teacher_only" else (stu_kl + tea_kl)
    l_kl = torch.stack(kl_terms).mean()
    total = float(jsd_scale) * float(spec["confidence"]) * l_sdpo + beta_kl * l_kl
    return total, {
        "loss_distill": float(l_sdpo.item()),
        "loss_kl": float(l_kl.item()),
        "weighted_jsd_teacher": float(jsd_scale * spec["confidence"] * (w_tea if n_stu else 1) * torch.stack(tea_jsd).mean().item()) if tea_jsd else 0.0,
        "weighted_jsd_student": float(jsd_scale * spec["confidence"] * (1 - w_tea if tea_jsd or skip_tea_jsd else 1) * torch.stack(stu_jsd).mean().item()) if stu_jsd else 0.0,
        "weighted_kl_teacher": beta_kl * sum(x.item() for x in tea_kl) / len(kl_terms),
        "weighted_kl_student": beta_kl * sum(x.item() for x in stu_kl) / len(kl_terms),
        "loss_jsd_teacher": float(torch.stack(tea_jsd).mean().item()) if tea_jsd else 0.0,
        "loss_jsd_student": float(torch.stack(stu_jsd).mean().item()) if stu_jsd else 0.0,
        "loss_kl_teacher": float(torch.stack(tea_kl).mean().item()) if tea_kl else 0.0,
        "loss_kl_student": float(torch.stack(stu_kl).mean().item()) if stu_kl else 0.0,
    }


def execute_batched_optimizer_step(
    model,
    tokenizer,
    model_family: str,
    *,
    sample_record: dict[str, Any],
    batch: Sequence[dict[str, Any]],
    method: str,
    current_rubric: str,
    confidence_weight: float,
    device: torch.device,
    seed: int,
    round_idx: int,
    attempt: int,
    actual_steps: int,
    effective_lr: float,
    beta_kl: float = 0.015,
    beta_anc: float = 0.03,
    beta_dpo: float = 2.0,
    topk: int = 100,
    teacher_support_weight: float = 0.7,
    jsd_scale: float = 2.0,
    weighting: str = "uniform",
    attention_policy: str = "default",
    v4: bool = False,
    support=None,
    historical_probe: bool = False,
    anchor_pool: Sequence[str] = (),
    anchor_cache: AnchorResponseCache | None = None,
    rng: random.Random | None = None,
    anchor_rng: random.Random | None = None,
    max_tokens_per_microbatch: int = 4096,
    max_seqs_per_microbatch: int = 16,
    task_kl_scope: str = "all",
    max_new_tokens: int | None = None,
) -> tuple[bool, float, dict[str, Any], int]:
    """Execute one optimizer accumulation step across batch items using microbatched forward/backward."""
    require_gpu_guard(device, locked=True)
    scale = 1.0 / max(1, len(batch))
    stats: dict[str, Any] = {
        "round": round_idx,
        "attempt": attempt,
        "effective_lr": effective_lr,
        "loss_distill": 0.0,
        "loss_kl": 0.0,
        "loss_anchor": 0.0,
        "gradient_norm": 0.0,
        "diagnostics": [],
    }
    specs: list[dict[str, Any]] = []
    for slot_idx, raw_item in enumerate(batch):
        b_item = raw_item
        guideline, confidence = current_rubric, confidence_weight
        if historical_probe:
            guideline, confidence = b_item["active_rubric"], b_item["confidence_weight"]
        elif support is not None:
            b_item, guideline, confidence = support.resolve(
                b_item, sample_record, attempt, slot_idx, actual_steps + 1
            )
        elif v4 and method == "grasp_rtv":
            guideline = b_item["active_rubric"]
            if b_item.get("rtv_passed") and b_item["teacher_rubric_hash"] != _rubric_hash(guideline):
                raise ValueError("Invalid RTV source version")
        spec = _build_slot_spec(
            b_item,
            method=method,
            guideline=guideline,
            confidence=confidence if method in ("pref_sdpo", "teacher_only_jsd") else 1.0,
            tokenizer=tokenizer,
            model_family=model_family,
            weight_seed=seed * 100000 + round_idx * 100 + attempt * 10 + slot_idx * 2,
            max_new_tokens=max_new_tokens,
        )
        spec["slot_idx"] = slot_idx
        specs.append(spec)

    active_specs = [s for s in specs if s["active"]]
    for s in specs:
        if not s["active"]:
            for k in s["zero_keys"]:
                stats[k] = stats.get(k, 0.0)

    if not active_specs:
        return False, 0.0, stats, 0

    # Prepare Anchor KL alignment before frozen pass so reference logits run together in one batch
    anc_al: dict[str, Any] | None = None
    eff_anchor_rng = anchor_rng if anchor_rng is not None else rng
    if beta_anc > 0 and anchor_pool and eff_anchor_rng is not None:
        aq = eff_anchor_rng.choice(anchor_pool)
        if support is not None and getattr(support, "record_anchor", False):
            from pref_sdpo.replay import fingerprint
            stats["anchor_id"] = fingerprint(aq)
            stats["response_tokens"] = [[len(al["response_ids"]) for al in item["pol_als"]] for item in specs]
        if anchor_cache is None:
            raise ValueError("anchor_cache is required when beta_anc > 0")
        if aq not in anchor_cache.responses:
            anchor_cache.warm_queries(model, tokenizer, [aq], device=device, batch_size=1)
        anc_al = anchor_cache.get_aligned(aq, tokenizer)

    # Deduplicated frozen forward pass across ref + tea + anchor sequences (with LoRA disabled).
    # MIRROR uses the frozen initial base snapshot pi_theta0 (Appendix A.4 / Table 12), so it
    # shares frozen_als; self_tea_als remains supported only for explicit opt-in specs.
    frozen_als: list[dict[str, Any]] = []
    frozen_key_to_idx: dict[tuple[int, ...], int] = {}
    self_tea_als: list[dict[str, Any]] = []
    self_tea_key_to_idx: dict[tuple[int, ...], int] = {}

    def _register_frozen(al: dict[str, Any]) -> int:
        key = tuple(al["full_ids"])
        if key not in frozen_key_to_idx:
            frozen_key_to_idx[key] = len(frozen_als)
            frozen_als.append(al)
        return frozen_key_to_idx[key]

    def _register_self_tea(al: dict[str, Any]) -> int:
        key = tuple(al["full_ids"])
        if key not in self_tea_key_to_idx:
            self_tea_key_to_idx[key] = len(self_tea_als)
            self_tea_als.append(al)
        return self_tea_key_to_idx[key]

    for spec in active_specs:
        spec["ref_indices"] = [_register_frozen(al) for al in spec["ref_als"]]
        if spec.get("self_teacher"):
            spec["tea_indices"] = [_register_self_tea(al) for al in spec["tea_als"]]
        else:
            spec["tea_indices"] = [_register_frozen(al) for al in spec["tea_als"]]
    anc_frozen_idx = _register_frozen(anc_al) if anc_al is not None else None

    pad_id = get_pad_token_id(tokenizer)
    was_training = model.training
    model.eval()
    try:
        frozen_logits: list[torch.Tensor] = []
        if frozen_als:
            with disable_lora(model):
                frozen_logits = batched_forward_response_logits(
                    model,
                    frozen_als,
                    pad_id=pad_id,
                    device=device,
                    max_tokens_per_microbatch=max_tokens_per_microbatch,
                    max_seqs_per_microbatch=max_seqs_per_microbatch,
                    grad_enabled=False,
                    attention_policy=attention_policy,
                )
        self_tea_logits: list[torch.Tensor] = []
        if self_tea_als:
            self_tea_logits = batched_forward_response_logits(
                model,
                self_tea_als,
                pad_id=pad_id,
                device=device,
                max_tokens_per_microbatch=max_tokens_per_microbatch,
                max_seqs_per_microbatch=max_seqs_per_microbatch,
                grad_enabled=False,
                attention_policy=attention_policy,
            )
    finally:
        if was_training:
            model.train()

    # Pack active slots into policy-token-bounded microbatches (never splitting a single slot across microbatches)
    slot_groups: list[list[dict[str, Any]]] = []
    cur_group: list[dict[str, Any]] = []
    cur_max_len = 0
    cur_seqs = 0
    for spec in active_specs:
        s_seqs = len(spec["pol_als"])
        s_max_len = max(len(al["full_ids"]) for al in spec["pol_als"])
        new_max_len = max(cur_max_len, s_max_len)
        new_seqs = cur_seqs + s_seqs
        if cur_group and (new_seqs > max_seqs_per_microbatch or new_seqs * new_max_len > max_tokens_per_microbatch):
            slot_groups.append(cur_group)
            cur_group = []
            cur_max_len = 0
            cur_seqs = 0
        cur_group.append(spec)
        cur_max_len = max(cur_max_len, s_max_len)
        cur_seqs += s_seqs
    if cur_group:
        slot_groups.append(cur_group)

    did_backward = False
    batch_loss_val = 0.0
    nan_delta = 0

    for g_idx, group in enumerate(slot_groups):
        pol_als_group: list[dict[str, Any]] = []
        slices: list[tuple[int, int]] = []
        for spec in group:
            st = len(pol_als_group)
            pol_als_group.extend(spec["pol_als"])
            slices.append((st, len(pol_als_group)))

        fused_anchor = False
        if (
            anc_al is not None
            and anc_frozen_idx is not None
            and g_idx == len(slot_groups) - 1
        ):
            total_seqs = len(pol_als_group) + 1
            max_len_with_anc = max([len(al["full_ids"]) for al in pol_als_group] + [len(anc_al["full_ids"])])
            if total_seqs <= max_seqs_per_microbatch and total_seqs * max_len_with_anc <= max_tokens_per_microbatch:
                pol_als_group.append(anc_al)
                fused_anchor = True

        pol_logits_group = batched_forward_response_logits(
            model,
            pol_als_group,
            pad_id=pad_id,
            device=device,
            max_tokens_per_microbatch=max_tokens_per_microbatch,
            max_seqs_per_microbatch=max_seqs_per_microbatch,
            grad_enabled=True,
            attention_policy=attention_policy,
        )

        mb_terms: list[torch.Tensor] = []
        for spec, (st, ed) in zip(group, slices):
            diag = stats["diagnostics"] if (v4 and round_idx % 10 == 0 and spec["slot_idx"] == 0 and attempt == 0) else None
            loss, details = _compute_slot_loss_from_logits(
                spec,
                pol_logits_group[st:ed],
                [frozen_logits[i] for i in spec["ref_indices"]],
                [
                    (self_tea_logits[i] if spec.get("self_teacher") else frozen_logits[i])
                    for i in spec["tea_indices"]
                ],
                topk=topk,
                beta_kl=beta_kl,
                beta_dpo=beta_dpo,
                teacher_support_weight=teacher_support_weight,
                jsd_scale=jsd_scale,
                weighting=weighting,
                diagnostics=diag,
                task_kl_scope=task_kl_scope,
            )
            for key, val in details.items():
                stats[key] = stats.get(key, 0.0) + val * scale
            if not torch.isfinite(loss):
                if v4:
                    raise FloatingPointError("Non-finite loss")
                nan_delta += 1
                continue
            if loss.requires_grad:
                mb_terms.append(loss * scale)
                batch_loss_val += float(loss.item()) * scale

        if fused_anchor and (did_backward or mb_terms):
            anc_pol = pol_logits_group[-1]
            ak_loss = topk_kl_anchor(anc_pol, frozen_logits[anc_frozen_idx], topk=topk)
            if v4 and not torch.isfinite(ak_loss):
                raise FloatingPointError("Non-finite anchor")
            stats["loss_anchor"] = float(ak_loss.detach())
            if torch.isfinite(ak_loss) and ak_loss.requires_grad:
                mb_terms.append(beta_anc * ak_loss)
            anc_frozen_idx = None

        if mb_terms:
            total_mb = torch.stack(mb_terms).sum()
            total_mb.backward()
            did_backward = True

    if anc_al is not None and anc_frozen_idx is not None and did_backward:
        anc_pol = batched_forward_response_logits(
            model,
            [anc_al],
            pad_id=pad_id,
            device=device,
            max_tokens_per_microbatch=max_tokens_per_microbatch,
            max_seqs_per_microbatch=max_seqs_per_microbatch,
            grad_enabled=True,
            attention_policy=attention_policy,
        )[0]
        ak_loss = topk_kl_anchor(anc_pol, frozen_logits[anc_frozen_idx], topk=topk)
        if v4 and not torch.isfinite(ak_loss):
            raise FloatingPointError("Non-finite anchor")
        stats["loss_anchor"] = float(ak_loss.detach())
        if torch.isfinite(ak_loss) and ak_loss.requires_grad:
            (beta_anc * ak_loss).backward()

    return did_backward, batch_loss_val, stats, nan_delta
