"""Pure-CPU mock tests for Qwen2, Qwen3 (enable_thinking=False), and Llama-3.1 EOS alignment."""

from __future__ import annotations

import pytest

from pref_sdpo.templates import (
    align_response,
    apply_chat_template_safe,
    assert_no_thinking_leak,
    get_pad_token_id,
    infer_model_family,
)


class _MockTokenizer:
    """Lightweight deterministic tokenizer simulating Qwen2, Qwen3, and Llama-3.1 chat templates."""

    def __init__(self, family: str) -> None:
        self.family = family
        self.vocab: dict[str, int] = {}
        self.id_to_tok: dict[int, str] = {}
        self.called_kwargs: list[dict] = []

        if family in ("qwen2", "qwen3"):
            self.eos_token = "<|im_end|>"
            self.eos_token_id = 151645
            self.pad_token_id = 151643
        elif family == "llama31":
            self.eos_token = "<|eot_id|>"
            self.eos_token_id = 128009
            self.pad_token_id = None
        else:
            raise ValueError(family)

        self._register(self.eos_token, self.eos_token_id)
        if self.pad_token_id is not None:
            self._register("<|endoftext|>", self.pad_token_id)
        for tok, idx in [
            ("\n", 198),
            ("<think>", 151667),
            ("</think>", 151668),
            ("<|im_start|>", 151644),
            ("<|begin_of_text|>", 128000),
            ("<|start_header_id|>", 128006),
            ("<|end_header_id|>", 128007),
        ]:
            self._register(tok, idx)

    def _register(self, tok: str, idx: int) -> None:
        self.vocab[tok] = idx
        self.id_to_tok[idx] = tok

    def _tok_id(self, piece: str) -> int:
        if piece not in self.vocab:
            new_id = 1000 + len(self.vocab)
            self._register(piece, new_id)
        return self.vocab[piece]

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ):
        self.called_kwargs.append(
            {
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        parts: list[str] = []
        if self.family in ("qwen2", "qwen3"):
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                if self.family == "qwen3":
                    if enable_thinking:
                        parts.append("<|im_start|>assistant\n")
                    else:
                        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                else:
                    parts.append("<|im_start|>assistant\n")
            elif self.family == "qwen3" and not enable_thinking:
                # Mirror Qwen3 HuggingFace template when assistant turn is rendered with enable_thinking=False
                last = parts.pop()
                role_hdr = "<|im_start|>assistant\n"
                assert last.startswith(role_hdr)
                body = last[len(role_hdr) :]
                parts.append(f"{role_hdr}<think>\n\n</think>\n\n{body}")
        else:
            parts.append("<|begin_of_text|>")
            for m in messages:
                parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")

        out = "".join(parts)
        if tokenize:
            return self.encode(out, add_special_tokens=False)
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        specials = sorted(
            [k for k in self.vocab if k.startswith("<") or k == "\n"],
            key=len,
            reverse=True,
        )
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._tok_id(matched))
                i += len(matched)
                continue
            j = i
            while j < len(text) and not any(text.startswith(sp, j) for sp in specials) and text[j] != " ":
                j += 1
            if j > i:
                ids.append(self._tok_id(text[i:j]))
                i = j
            if i < len(text) and text[i] == " ":
                ids.append(self._tok_id(" "))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out = []
        for idx in ids:
            tok = self.id_to_tok.get(int(idx), "")
            if skip_special_tokens and idx in (
                self.eos_token_id,
                self.pad_token_id,
                151644,
                128000,
                128006,
                128007,
            ):
                continue
            out.append(tok)
        return "".join(out)


def test_infer_model_family():
    assert infer_model_family("qwen2_7b") == "qwen2"
    assert infer_model_family("/data/zhujiajun/LLM/Qwen3-8B") == "qwen3"
    assert infer_model_family("/data/zhujiajun/LLM/Llama-3.1-8B-Instruct") == "llama31"


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama31"])
def test_align_response_prefix_eos_and_logit_span(family: str):
    tok = _MockTokenizer(family)
    al = align_response(tok, family, "Summarize briefly.", "Short clean answer.", include_eos=True)

    prompt_ids = al["prompt_ids"]
    full_ids = al["full_ids"]
    resp_ids = al["response_ids"]

    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert resp_ids[-1] == tok.eos_token_id
    assert full_ids == prompt_ids + resp_ids
    assert al["logit_start"] == len(prompt_ids) - 1
    assert al["logit_end"] - al["logit_start"] == len(resp_ids)

    # Confirm Qwen2/Qwen3 dropped trailing '\n', while Llama-3.1 kept '<|eot_id|>' intact
    if family in ("qwen2", "qwen3"):
        assert tok.id_to_tok[resp_ids[-1]] == "<|im_end|>"
        assert tok.id_to_tok[full_ids[-1]] == "<|im_end|>"
    else:
        assert tok.id_to_tok[resp_ids[-1]] == "<|eot_id|>"
        assert get_pad_token_id(tok) == tok.eos_token_id


def test_qwen3_forces_enable_thinking_false_and_no_leak():
    tok = _MockTokenizer("qwen3")
    al = align_response(tok, "qwen3", "Give three tips.", "1. Keep it short.", include_eos=True)
    assert all(call["enable_thinking"] is False for call in tok.called_kwargs)

    # Decoded assistant response tokens must not contain <think> or </think>
    decoded_resp = tok.decode(al["response_ids"], skip_special_tokens=False)
    assert_no_thinking_leak(decoded_resp, al["response_ids"], tok)

    with pytest.raises(AssertionError):
        assert_no_thinking_leak("<think>oops</think>Answer", None, None)

    # Direct apply_chat_template_safe check
    prompt_str = apply_chat_template_safe(
        tok, "qwen3", [{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True
    )
    assert prompt_str.endswith("<think>\n\n</think>\n\n")
