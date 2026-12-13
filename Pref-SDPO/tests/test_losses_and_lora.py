"""Pure-CPU tests for Top-K JSD, entropy probe, LoRA disable/merge_fp32, and dataset zero-overlap."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from pref_sdpo.datasets import (
    _assert_zero_overlap,
    load_helpsteer2_split,
    load_prelude_split,
)
from pref_sdpo.lora import disable_lora, inject_lora, merge_lora_fp32, unmerge_lora
from pref_sdpo.losses import high_entropy_advantage_ratio, topk_kl_anchor, topk_mixture_jsd


class _TinyDecoderBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(torch.relu(self.q_proj(x)))


def test_lora_disable_and_merge_fp32_cpu_precision():
    torch.manual_seed(0)
    block = _TinyDecoderBlock(dim=16)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        base_out = block(x).clone()

    inject_lora(block, r=8, alpha=16.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
    with torch.no_grad():
        for name, p in block.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=0.02)

    block.eval()
    with disable_lora(block), torch.no_grad():
        disabled_out = block(x)
    assert torch.equal(disabled_out, base_out)

    # Float32 precision check for merge_lora_fp32 on float32 base linear layer
    lin_fp32 = _TinyDecoderBlock(dim=16).float()
    x_fp32 = torch.randn(2, 5, 16, dtype=torch.float32)
    inject_lora(lin_fp32, r=8, alpha=16.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
    with torch.no_grad():
        for name, p in lin_fp32.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=0.05)
    lin_fp32.eval()
    with torch.no_grad():
        unmerged_out = lin_fp32(x_fp32)
    merge_lora_fp32(lin_fp32)
    with torch.no_grad():
        merged_out = lin_fp32(x_fp32)
    max_diff = float((unmerged_out - merged_out).abs().max().item())
    assert max_diff < 1e-5

    unmerge_lora(lin_fp32)
    with torch.no_grad():
        restored_out = lin_fp32(x_fp32)
    assert float((unmerged_out - restored_out).abs().max().item()) < 1e-5


def test_topk_jsd_properties_and_float32_grad():
    torch.manual_seed(7)
    tea_logits = torch.randn(12, 250, dtype=torch.bfloat16)
    # Identical distributions -> exact 0
    jsd_zero = topk_mixture_jsd(tea_logits, tea_logits, topk=100)
    assert jsd_zero.dtype == torch.float32
    assert float(jsd_zero.item()) == pytest.approx(0.0, abs=1e-7)

    # Trainable student logits -> non-negative, finite float32 gradients
    stu_logits = (tea_logits.float() + 0.5 * torch.randn_like(tea_logits.float())).detach().requires_grad_(True)
    loss = topk_mixture_jsd(stu_logits, tea_logits, topk=100) + 0.015 * topk_kl_anchor(stu_logits, tea_logits, topk=100)
    assert loss.dtype == torch.float32
    assert float(loss.item()) >= 0.0
    loss.backward()
    assert stu_logits.grad is not None
    assert torch.isfinite(stu_logits.grad).all()

    ratio = high_entropy_advantage_ratio(tea_logits, stu_logits.detach(), torch.randint(0, 250, (12,)))
    assert 0.0 <= ratio <= 1.0


@pytest.mark.parametrize("seed", [42, 123, 456])
def test_datasets_zero_overlap_across_seeds(seed: int):
    for ds in ("prelude_summ", "prelude_email"):
        sp = load_prelude_split(ds, seed, data_root="/data/zhujiajun/PLLM-TTA/data/prelude")
        train_ids = {x["id"] for x in sp["train"]}
        test_ids = {x["id"] for x in sp["test"]}
        assert train_ids.isdisjoint(test_ids)
        assert len(sp["train"]) == 200
        assert len(sp["test"]) == 200

    for ds in ("hs2_creative", "hs2_concise", "hs2_creative_concise", "hs2_formal_concise"):
        sp = load_helpsteer2_split(ds, seed, num_train=100, data_root="/data/zhujiajun/PLLM-TTA/data/helpsteer2")
        assert len(sp["train"]) == 100
        assert len(sp["test"]) == 447
        assert {x["id"] for x in sp["train"]}.isdisjoint({x["id"] for x in sp["test"]})

    # Negative check: overlap must raise AssertionError
    with pytest.raises(AssertionError):
        _assert_zero_overlap(
            [{"id": 1, "text": "a"}],
            [{"id": 1, "text": "b"}],
            id_key="id",
            text_key="text",
            context="neg_test",
        )
