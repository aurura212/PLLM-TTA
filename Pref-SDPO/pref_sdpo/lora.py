"""Pure-PyTorch LoRA injection, disable_lora context, and fp32 lossless merge."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer (parameters stored in float32)."""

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
        self.merged = False
        self._orig_weight: torch.Tensor | None = None
        self._batch_A: torch.Tensor | None = None
        self._batch_B: torch.Tensor | None = None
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

    @torch.no_grad()
    def merge_fp32(self) -> None:
        """Merge LoRA into base_layer in float32, then cast back to base dtype."""
        if self.merged:
            return
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self._orig_weight = self.base_layer.weight.data.detach().cpu().clone()
        merged_fp32 = self.base_layer.weight.data.float() + delta.to(
            device=self.base_layer.weight.device, dtype=torch.float32
        )
        self.base_layer.weight.data.copy_(merged_fp32.to(dtype=self.base_layer.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Restore original base weights cached prior to merge_fp32."""
        if not self.merged:
            return
        if self._orig_weight is None:
            raise RuntimeError("Missing cached original weight for LoRALinear.unmerge()")
        self.base_layer.weight.data.copy_(
            self._orig_weight.to(device=self.base_layer.weight.device, dtype=self.base_layer.weight.dtype)
        )
        self._orig_weight = None
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.enabled or self.merged:
            return base_out
        if self._batch_A is not None and self._batch_B is not None:
            if x.ndim != 3 or x.shape[0] != self._batch_A.shape[0]:
                raise ValueError(
                    f"Batched LoRA expected 3D input with batch={self._batch_A.shape[0]}, got {tuple(x.shape)}"
                )
            dropped = self.dropout(x).to(self._batch_A.dtype)
            hidden = torch.bmm(dropped, self._batch_A.transpose(1, 2))
            delta = torch.bmm(hidden, self._batch_B.transpose(1, 2))
            return base_out + delta.to(base_out.dtype) * self.scaling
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
    """Freeze all base weights and wrap matching nn.Linear layers with LoRALinear."""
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

    replaced: list[str] = []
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
    """Temporarily evaluate frozen base model with all LoRA adapters disabled."""
    modules = [module for _, module in iter_lora_modules(model)]
    if any(module.merged for module in modules):
        raise RuntimeError("Cannot disable_lora while LoRA weights are merged; call unmerge_lora first")
    previous = [module.enabled for module in modules]
    for module in modules:
        module.enabled = False
    try:
        yield
    finally:
        for module, state in zip(modules, previous):
            module.enabled = state


def merge_lora_fp32(model: nn.Module) -> int:
    """Fold LoRA weights into base weights in float32, then cast back to base dtype."""
    count = 0
    for _, module in iter_lora_modules(model):
        module.merge_fp32()
        count += 1
    return count


def unmerge_lora(model: nn.Module) -> int:
    """Restore base weights before further training or unmerged evaluation."""
    count = 0
    for _, module in iter_lora_modules(model):
        module.unmerge()
        count += 1
    return count


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in iter_lora_modules(model):
        state[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
        state[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return state


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected: set[str] = set()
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
    metadata: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lora_state_dict": lora_state_dict(model),
        "metadata": metadata or {},
    }
    torch.save(payload, target)
    return target


def load_lora_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "lora_state_dict" in payload:
        load_lora_state_dict(model, payload["lora_state_dict"])
        return dict(payload.get("metadata", {}))
    load_lora_state_dict(model, payload)
    return {}


def create_lora_parameter_dict(
    model: nn.Module,
) -> dict[str, tuple[nn.Parameter, nn.Parameter]]:
    """Allocate a fresh set of float32 LoRA parameter pairs matching the model's LoRALinear modules."""
    params: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
    for name, module in iter_lora_modules(model):
        device = module.base_layer.weight.device
        a_param = nn.Parameter(
            torch.empty(module.r, module.base_layer.in_features, device=device, dtype=torch.float32)
        )
        b_param = nn.Parameter(
            torch.zeros(module.base_layer.out_features, module.r, device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(a_param, a=math.sqrt(5))
        params[name] = (a_param, b_param)
    return params


def bind_lora_parameters(
    model: nn.Module,
    param_dict: dict[str, tuple[nn.Parameter, nn.Parameter]],
) -> list[nn.Parameter]:
    """Zero-copy pointer swap of active LoRA parameters on every LoRALinear module."""
    bound: list[nn.Parameter] = []
    for name, module in iter_lora_modules(model):
        if module.merged:
            raise RuntimeError("Cannot bind LoRA parameters while weights are merged")
        if name not in param_dict:
            raise KeyError(f"Missing LoRA parameter pair for module {name}")
        a_param, b_param = param_dict[name]
        module.lora_A = a_param
        module.lora_B = b_param
        bound.extend((a_param, b_param))
    return bound


def param_dict_to_state_dict(
    param_dict: dict[str, tuple[nn.Parameter, nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Snapshot a slot's LoRA parameter dict to CPU tensors."""
    state: dict[str, torch.Tensor] = {}
    for name, (a_param, b_param) in param_dict.items():
        state[f"{name}.lora_A"] = a_param.detach().cpu().clone()
        state[f"{name}.lora_B"] = b_param.detach().cpu().clone()
    return state


def load_state_dict_into_param_dict(
    param_dict: dict[str, tuple[nn.Parameter, nn.Parameter]],
    state: dict[str, torch.Tensor],
) -> None:
    """Restore saved CPU LoRA tensors into an existing slot parameter dict."""
    expected: set[str] = set()
    for name, (a_param, b_param) in param_dict.items():
        key_a = f"{name}.lora_A"
        key_b = f"{name}.lora_B"
        if key_a not in state or key_b not in state:
            raise KeyError(f"Missing LoRA weights for module {name}")
        with torch.no_grad():
            a_param.copy_(state[key_a].to(device=a_param.device, dtype=a_param.dtype))
            b_param.copy_(state[key_b].to(device=b_param.device, dtype=b_param.dtype))
        expected.add(key_a)
        expected.add(key_b)
    unexpected = set(state) - expected
    if unexpected:
        raise KeyError(f"Unexpected LoRA keys in checkpoint: {sorted(unexpected)[:5]}")


@contextmanager
def batch_lora_adapters(
    model: nn.Module,
    param_dicts: Sequence[dict[str, tuple[nn.Parameter, nn.Parameter]]],
):
    """Enable batched multi-adapter bmm forward pass across B independent slots."""
    if not param_dicts:
        raise ValueError("param_dicts must be non-empty")
    modules = list(iter_lora_modules(model))
    if any(module.merged for _, module in modules):
        raise RuntimeError("Cannot use batch_lora_adapters while weights are merged")
    prev_enabled = [module.enabled for _, module in modules]
    for name, module in modules:
        module.enabled = True
        module._batch_A = torch.stack([d[name][0].detach() for d in param_dicts], dim=0)
        module._batch_B = torch.stack([d[name][1].detach() for d in param_dicts], dim=0)
    try:
        yield
    finally:
        for (_, module), was_enabled in zip(modules, prev_enabled):
            module._batch_A = None
            module._batch_B = None
            module.enabled = was_enabled


@torch.no_grad()
def verify_merge_lora_fp32_equivalence(
    model: nn.Module,
    input_ids_list: Sequence[torch.Tensor],
    *,
    max_abs_tol: float = 0.002,
) -> dict[str, Any]:
    """Compare unmerged LoRA forward logits vs merge_lora_fp32 pure-base logits."""
    was_training = model.training
    model.eval()
    unmerged_logits: list[torch.Tensor] = []
    merged_logits: list[torch.Tensor] = []
    try:
        for ids in input_ids_list:
            out = model(input_ids=ids, use_cache=False).logits
            unmerged_logits.append(out.float().cpu())

        merge_lora_fp32(model)
        for ids in input_ids_list:
            out = model(input_ids=ids, use_cache=False).logits
            merged_logits.append(out.float().cpu())
    finally:
        unmerge_lora(model)
        if was_training:
            model.train()

    total_abs = 0.0
    total_elems = 0
    max_abs = 0.0
    top1_matches = 0
    top1_total = 0

    for u, m in zip(unmerged_logits, merged_logits):
        diff = (u - m).abs()
        total_abs += float(diff.sum().item())
        total_elems += int(diff.numel())
        max_abs = max(max_abs, float(diff.max().item()))
        u_top = u.argmax(dim=-1)
        m_top = m.argmax(dim=-1)
        top1_matches += int((u_top == m_top).sum().item())
        top1_total += int(u_top.numel())

    mean_abs = total_abs / max(total_elems, 1)
    top1_agree = top1_matches / max(top1_total, 1)
    return {
        "num_sequences": len(input_ids_list),
        "mean_abs_diff": float(mean_abs),
        "max_abs_diff": float(max_abs),
        "top1_agreement": float(top1_agree),
        "tolerance": float(max_abs_tol),
        "passed": bool(max_abs < max_abs_tol),
    }
