"""Unit tests for teacher_only_jsd, gkd_style, and MIRROR baselines."""

from __future__ import annotations

import torch
import torch.nn as nn

from pref_sdpo.baselines import (
    ALL_METHODS,
    MIRROR_REF_HEAD,
    MIRROR_REF_HINT,
    TABLE1_METHODS,
    build_mirror_teacher_user,
    compute_method_sample_loss,
)
from pref_sdpo.batched_ops import _build_slot_spec, _compute_slot_loss_from_logits
from pref_sdpo.lora import LoRALinear, disable_lora


class _ToyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok):
        if tok == "<|im_end|>":
            return self.eos_token_id
        return self.pad_token_id

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        txt = "".join(f"{m['role']}:{m['content']}$" for m in messages)
        if add_generation_prompt:
            txt += "assistant:"
        return txt

    def encode(self, text, add_special_tokens=False):
        return [2 if ch == "$" else (3 + (ord(ch) % 25)) for ch in text]

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = LoRALinear(nn.Linear(dim, vocab, bias=False), r=2, alpha=4.0, dropout=0.0)
        with torch.no_grad():
            self.head.lora_A.normal_(0.0, 0.5)
            self.head.lora_B.normal_(0.0, 0.5)
        self.config = type("Cfg", (), {"eos_token_id": 2})()

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.emb(input_ids)
        # Simple causal prefix mixing so logits depend on the prompt context
        pos = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        h = h + 0.5 * (h.cumsum(dim=1) / pos)
        return type("Out", (), {"logits": self.head(h)})()


def _sample():
    return {
        "round": 1,
        "query": "hi",
        "student_rollouts": ["ab"],
        "teacher_rollouts": ["cd"],
        "pos_text": "ef",
    }


def test_method_registration():
    for m in ("teacher_only_jsd", "gkd_style", "mirror"):
        assert m in ALL_METHODS
        assert m in TABLE1_METHODS


def test_mirror_prompt_wrapper():
    prompt = build_mirror_teacher_user("Q:", "ref ans")
    assert prompt == f"Q:{MIRROR_REF_HEAD}ref ans{MIRROR_REF_HINT}"
    assert build_mirror_teacher_user("Q:", "") == "Q:"


def test_new_baselines_loss_and_grads():
    torch.manual_seed(0)
    tok = _ToyTokenizer()
    model = _ToyLM()
    dev = torch.device("cpu")
    sample = _sample()

    for m in ("teacher_only_jsd", "gkd_style", "mirror"):
        model.zero_grad()
        loss, info = compute_method_sample_loss(
            model,
            tok,
            "qwen2",
            sample,
            method=m,
            guideline="be concise",
            device=dev,
            topk=8,
            beta_kl=0.015,
            confidence_weight=0.5,
            jsd_scale=2.0,
        )
        assert torch.isfinite(loss)
        assert loss.item() > 0.0
        assert "loss_distill" in info and "loss_kl" in info
        loss.backward()
        assert model.head.lora_B.grad is not None
        assert float(model.head.lora_B.grad.abs().sum()) > 0.0

    # MIRROR has no task KL penalty
    assert info["loss_kl"] == 0.0


def test_mirror_uses_self_teacher_with_lora_active():
    torch.manual_seed(1)
    tok = _ToyTokenizer()
    model = _ToyLM()
    dev = torch.device("cpu")
    sample = _sample()

    # With active LoRA, MIRROR teacher logits differ from frozen base logits.
    with torch.no_grad():
        loss_active, _ = compute_method_sample_loss(
            model, tok, "qwen2", sample, method="mirror", guideline="g", device=dev, topk=8
        )
        with disable_lora(model):
            loss_base, _ = compute_method_sample_loss(
                model, tok, "qwen2", sample, method="mirror", guideline="g", device=dev, topk=8
            )
    assert abs(loss_active.item() - loss_base.item()) > 1e-6


def test_batched_slot_spec_matches_baselines():
    tok = _ToyTokenizer()
    sample = _sample()

    spec_t = _build_slot_spec(
        sample, method="teacher_only_jsd", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_t["active"] and spec_t["kind"] == "teacher_only_jsd"
    assert spec_t["confidence"] == 0.6
    assert len(spec_t["pol_als"]) == 1 and len(spec_t["tea_als"]) == 1

    spec_g = _build_slot_spec(
        sample, method="gkd_style", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_g["active"] and spec_g["kind"] == "gkd_style"
    assert "confidence" not in spec_g

    spec_m = _build_slot_spec(
        sample, method="mirror", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_m["active"] and spec_m["kind"] == "mirror"
    assert spec_m["self_teacher"] is True
    assert spec_m["ref_als"] == []

    # Verify slot loss math runs cleanly
    p = torch.randn(4, 16, requires_grad=True)
    t = torch.randn(4, 16)
    r = torch.randn(4, 16)
    for spec, refs in ((spec_t, [r]), (spec_g, [r]), (spec_m, [])):
        loss, info = _compute_slot_loss_from_logits(
            spec, [p], refs, [t],
            topk=8, beta_kl=0.015, beta_dpo=2.0,
            teacher_support_weight=0.5, jsd_scale=2.0,
            weighting="uniform", diagnostics=None,
        )
        assert torch.isfinite(loss)
        if spec["kind"] == "mirror":
            assert info["loss_kl"] == 0.0
