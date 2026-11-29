"""Pure-PyTorch LoRA helpers so Qwen2-7B-Instruct runs without external peft."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank r must be >= 1")
        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.enabled = True
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        device = base_layer.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base_layer.in_features, device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, self.r, device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.enabled:
            return base_out
        dropped = self.dropout(x)
        delta = F.linear(F.linear(dropped.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return base_out + delta.to(base_out.dtype) * self.scaling


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def inject_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: Iterable[str] = DEFAULT_TARGET_MODULES,
) -> list[str]:
    """Freeze all base parameters and wrap matching nn.Linear submodules with LoRA."""
    targets = set(target_modules)
    for param in model.parameters():
        param.requires_grad_(False)

    matches = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    ]
    if not matches:
        raise ValueError(f"No nn.Linear modules matched target_modules={sorted(targets)}")

    replaced = []
    for name, module in matches:
        _set_submodule(model, name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced.append(name)
    return replaced


def iter_lora_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, module in iter_lora_modules(model):
        params.extend((module.lora_A, module.lora_B))
    return params


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@contextmanager
def disable_lora(model: nn.Module):
    """Temporarily evaluate the frozen base model with all LoRA adapters bypassed."""
    modules = [module for _, module in iter_lora_modules(model)]
    previous = [module.enabled for module in modules]
    for module in modules:
        module.enabled = False
    try:
        yield
    finally:
        for module, state in zip(modules, previous):
            module.enabled = state


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in iter_lora_modules(model):
        state[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
        state[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return state


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = set()
    for name, module in iter_lora_modules(model):
        key_a = f"{name}.lora_A"
        key_b = f"{name}.lora_B"
        if key_a not in state or key_b not in state:
            raise KeyError(f"Missing LoRA weights for module {name}")
        with torch.no_grad():
            module.lora_A.copy_(state[key_a].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
            module.lora_B.copy_(state[key_b].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
        expected.add(key_a)
        expected.add(key_b)
    unexpected = set(state) - expected
    if unexpected:
        raise KeyError(f"Unexpected LoRA keys in checkpoint: {sorted(unexpected)[:5]}")


def save_lora_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lora_state_dict": lora_state_dict(model),
        "metadata": metadata or {},
    }
    torch.save(payload, target)
    return target


def load_lora_checkpoint(model: nn.Module, path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "lora_state_dict" in payload:
        load_lora_state_dict(model, payload["lora_state_dict"])
        return payload.get("metadata", {})
    load_lora_state_dict(model, payload)
    return {}
