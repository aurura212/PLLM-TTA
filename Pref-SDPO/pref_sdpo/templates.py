"""Cross-family chat template formatting, EOS alignment, and backbone loading."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

import torch

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

BACKBONE_REGISTRY: dict[str, dict[str, str]] = {
    "qwen2_7b": {
        "family": "qwen2",
        "model_path": "/data/zhujiajun/LLM/Qwen2-7B-Instruct",
    },
    "qwen3_8b": {
        "family": "qwen3",
        "model_path": "/data/zhujiajun/LLM/Qwen3-8B",
    },
    "llama31_8b": {
        "family": "llama31",
        "model_path": "/data/zhujiajun/LLM/Llama-3.1-8B-Instruct",
    },
}

_THINK_TAGS = ("<think>", "</think>")


def infer_model_family(name_or_path: str) -> str:
    """Infer model family ('qwen2', 'qwen3', 'llama31') from backbone key or path."""
    raw = str(name_or_path or "").strip()
    if raw in BACKBONE_REGISTRY:
        return BACKBONE_REGISTRY[raw]["family"]
    low = raw.lower()
    if "qwen3" in low:
        return "qwen3"
    if "qwen2" in low or "qwen" in low:
        return "qwen2"
    if "llama-3" in low or "llama3" in low or "llama_3" in low or "llama31" in low:
        return "llama31"
    raise ValueError(f"Cannot infer model family from {name_or_path!r}")


def resolve_backbone_path(backbone_or_path: str) -> tuple[str, str]:
    """Return (model_path, model_family) for a registry key or filesystem path."""
    raw = str(backbone_or_path or "").strip()
    if raw in BACKBONE_REGISTRY:
        spec = BACKBONE_REGISTRY[raw]
        return spec["model_path"], spec["family"]
    return raw, infer_model_family(raw)


def get_pad_token_id(tokenizer) -> int:
    """Return pad_token_id, falling back to eos_token_id (required for Llama-3.1)."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
    return int(eos_id)


def _supports_kwarg(fn, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def apply_chat_template_safe(
    tokenizer,
    model_family: str,
    messages: Sequence[dict[str, str]],
    *,
    tokenize: bool = False,
    add_generation_prompt: bool = True,
) -> Any:
    """Apply chat template uniformly across Qwen2, Qwen3 (enable_thinking=False), and Llama-3.1."""
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    if model_family == "qwen3":
        if not _supports_kwarg(tokenizer.apply_chat_template, "enable_thinking"):
            raise TypeError("Qwen3 tokenizer.apply_chat_template must accept enable_thinking=False")
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(list(messages), **kwargs)


def as_id_list(value: Any) -> list[int]:
    """Normalize tensor / BatchEncoding / nested list token output to flat list[int]."""
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict) and "input_ids" in value:
        value = value["input_ids"]
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(tok) for tok in value]


def teacher_user(
    query: str,
    guideline: str | None = None,
    comment: str | None = None,
    mode: str = "guideline_induced",
) -> str:
    """Format privileged teacher input (never exposed to zero-prompt student inference)."""
    if mode == "turn_critique":
        return f"{query}\n\n[Feedback on Previous Attempt]\n{comment or ''}"
    return f"{query}\n\n[User Preference Guidelines]\n{guideline or ''}"


def assert_no_thinking_leak(
    text: str,
    token_ids: Sequence[int] | None = None,
    tokenizer=None,
) -> None:
    """Raise AssertionError if <think> or </think> appears in generated text or decoded tokens."""
    for tag in _THINK_TAGS:
        if tag in (text or ""):
            raise AssertionError(f"Thinking tag {tag!r} leaked in text: {text[:120]!r}")
    if token_ids is not None and tokenizer is not None:
        raw_decoded = tokenizer.decode(list(token_ids), skip_special_tokens=False)
        for tag in _THINK_TAGS:
            if tag in raw_decoded:
                raise AssertionError(f"Thinking tag {tag!r} leaked in raw token decode: {raw_decoded[:120]!r}")


def resolve_include_eos(
    tokenizer,
    response: str,
    *,
    eos_hit: bool | None = None,
    max_new_tokens: int | None = None,
) -> bool:
    """Return False when a response was truncated at max_new_tokens without natural EOS."""
    if eos_hit is not None:
        return bool(eos_hit)
    if max_new_tokens is not None and int(max_new_tokens) > 0:
        tok_ids = as_id_list(tokenizer.encode(str(response), add_special_tokens=False))
        return len(tok_ids) < int(max_new_tokens)
    return True


def align_response(
    tokenizer,
    model_family: str,
    user_text: str,
    response: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    include_eos: bool = True,
) -> dict[str, Any]:
    """Align prompt and assistant response token IDs up to the first EOS token.

    - Qwen2 / Qwen3: strips trailing '\\n' after '<|im_end|>' while keeping '<|im_end|>' when include_eos=True.
    - Llama-3.1: keeps '<|eot_id|>' intact (no trailing '\\n' exists, never drops an extra token).
    """
    if response is None or not str(response):
        raise ValueError("Cannot align an empty response")

    base_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    full_msgs = base_msgs + [{"role": "assistant", "content": response}]

    prompt_str = apply_chat_template_safe(
        tokenizer, model_family, base_msgs, tokenize=False, add_generation_prompt=True
    )
    full_str = apply_chat_template_safe(
        tokenizer, model_family, full_msgs, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = as_id_list(tokenizer.encode(prompt_str, add_special_tokens=False))
    raw_full_ids = as_id_list(tokenizer.encode(full_str, add_special_tokens=False))

    if raw_full_ids[: len(prompt_ids)] != prompt_ids:
        raise AssertionError(
            f"Chat template prefix drifted for family={model_family!r}: "
            f"len(prompt)={len(prompt_ids)}, len(full)={len(raw_full_ids)}"
        )

    tail = raw_full_ids[len(prompt_ids) :]
    if not tail:
        raise AssertionError("Assistant response tokenized to zero tokens")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        if eos_id not in tail:
            raise AssertionError(
                f"EOS token id {eos_id} not found in assistant tail for family={model_family!r}"
            )
        eos_pos = tail.index(eos_id)
        response_ids = tail[: eos_pos + 1] if include_eos else tail[:eos_pos]
    else:
        response_ids = list(tail)

    if not response_ids:
        raise AssertionError("Sliced response_ids is empty")

    start = len(prompt_ids)
    full_ids = prompt_ids + response_ids
    return {
        "prompt_ids": prompt_ids,
        "full_ids": full_ids,
        "response_ids": response_ids,
        "start": start,
        "logit_start": start - 1,
        "logit_end": start - 1 + len(response_ids),
    }


def load_backbone(
    backbone_or_path: str,
    *,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
):
    """Load local HF causal LM and tokenizer cleanly with Pad/EOS configured."""
    from pref_sdpo.gpu_guard import require_gpu_guard
    require_gpu_guard(device,locked=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path, family = resolve_backbone_path(backbone_or_path)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype={dtype!r}")
    torch_dtype = dtype_map[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()
    return tokenizer, model, family
