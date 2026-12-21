"""Pure-CPU tests for calibrated GRASP-RTV and HypReflect baselines."""

from __future__ import annotations

import torch
from torch import nn

from pref_sdpo.baselines import compute_method_sample_loss, grasp_rtv_filter
from pref_sdpo.lora import inject_lora, lora_parameters


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.head = nn.Linear(dim, vocab, bias=False, dtype=torch.float32)

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        x = torch.tanh(self.emb(input_ids))
        pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        ctx = torch.cumsum(x, dim=1) / pos
        h = self.q_proj(x + 0.5 * ctx)
        logits = self.head(h)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class _CharTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            if m["role"] == "assistant":
                parts.append(f"<assistant>{m['content']}\x01\n")
            else:
                parts.append(f"<{m['role']}>{m['content']}</{m['role']}>\x01\n")
        if add_generation_prompt:
            parts.append("<assistant>")
        txt = "".join(parts)
        return self.encode(txt) if tokenize else txt

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 if c == "\x01" else 2 + (ord(c) % 28) for c in text]


def test_grasp_rtv_filter_llm_and_fallback(monkeypatch):
    # Deterministic fallback when model is None
    assert grasp_rtv_filter("Short clean answer.", "- Be concise and brief.") is True
    long_txt = " ".join(["word"] * 180)
    assert grasp_rtv_filter(long_txt, "- Be concise and brief.") is False
    assert grasp_rtv_filter("Anything", "") is False

    # LLM-as-judge RTV with mocked local_frozen_chat
    replies = iter(["SCORE: 3/3", "SCORE: 1/3", "PASS", "FAIL"])
    monkeypatch.setattr("pref_sdpo.baselines.local_frozen_chat", lambda *args, **kwargs: next(replies))
    g = "- Concise.\n- Formal.\n- Accurate."
    assert grasp_rtv_filter("Resp", g, model=object(), tokenizer=object(), tau=0.75) is True
    assert grasp_rtv_filter("Resp", g, model=object(), tokenizer=object(), tau=0.75) is False
    assert grasp_rtv_filter("Resp", g, model=object(), tokenizer=object(), tau=0.75) is True
    assert grasp_rtv_filter("Resp", g, model=object(), tokenizer=object(), tau=0.75) is False


def test_grasp_rtv_uses_on_policy_student_rollout_and_respects_rtv_gate():
    torch.manual_seed(0)
    model = _TinyLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj",))
    tok = _CharTokenizer()
    device = torch.device("cpu")
    guideline = "- Keep it concise.\n- Use formal tone."

    sample_rejected = {
        "round": 1,
        "query": "Explain gravity.",
        "student_rollouts": ["Gravity pulls objects."],
        "teacher_rollouts": ["Gravity is a fundamental force."],
        "rtv_passed": False,
    }
    loss_rej, info_rej = compute_method_sample_loss(
        model, tok, "qwen2", sample_rejected, method="grasp_rtv", guideline=guideline, device=device
    )
    assert float(loss_rej.item()) == 0.0
    assert info_rej["loss_distill"] == 0.0

    # When rtv_passed=True, must distill along student_rollouts (on-policy), even if teacher_rollouts is empty
    sample_on_policy = {
        "round": 2,
        "query": "Explain gravity.",
        "student_rollouts": ["Gravity attracts mass."],
        "teacher_rollouts": [],
        "rtv_passed": True,
    }
    loss_ok, info_ok = compute_method_sample_loss(
        model, tok, "qwen2", sample_on_policy, method="grasp_rtv", guideline=guideline, device=device
    )
    assert info_ok["loss_distill"] > 0.0
    assert loss_ok.requires_grad
    loss_ok.backward()
    grads = [p.grad for p in lora_parameters(model) if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_hyp_reflect_uses_hindsight_teacher_and_skips_when_no_feedback():
    torch.manual_seed(1)
    model = _TinyLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj",))
    tok = _CharTokenizer()
    device = torch.device("cpu")
    guideline = "- [Confidence 4/5] Keep responses concise."

    # Accepted / empty feedback -> clean skip (no degenerate identical-prompt self-KL)
    sample_acc = {
        "round": 1,
        "query": "What is light?",
        "student_rollouts": ["Light is electromagnetic radiation."],
        "teacher_rollouts": [],
        "critique_comment": "Accepted.",
    }
    loss_acc, info_acc = compute_method_sample_loss(
        model, tok, "qwen2", sample_acc, method="hyp_reflect", guideline=guideline, device=device
    )
    assert float(loss_acc.item()) == 0.0 and info_acc["loss_distill"] == 0.0

    # With per-turn critique -> teacher prompt differs from student prompt, yielding non-zero KL at init
    sample_fb = {
        "round": 2,
        "query": "What is light?",
        "student_rollouts": ["Light is electromagnetic radiation."],
        "teacher_rollouts": [],
        "critique_comment": "Use a vivid metaphor and keep it under 2 sentences.",
    }
    loss_fb, info_fb = compute_method_sample_loss(
        model, tok, "qwen2", sample_fb, method="hyp_reflect", guideline=guideline, device=device
    )
    assert info_fb["loss_distill"] > 0.0
    assert loss_fb.requires_grad
    loss_fb.backward()
    grads = [p.grad for p in lora_parameters(model) if p.grad is not None]
    assert grads and any(float(g.abs().sum().item()) > 0.0 for g in grads)
