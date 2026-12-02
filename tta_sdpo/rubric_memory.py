"""M3: Local frozen-LLM online preference rubric memory (zero extra API calls).

Incrementally distills recurring, cross-query user preferences from accumulated
natural-language critique comments into a compact 3-5 bullet profile P_u^(t),
with strict format/length validation and rollback to the previous valid profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Sequence

import torch

from tta_sdpo.lora import disable_lora

M3_SYSTEM_PROMPT = (
    "You are a concise user-preference analyst. "
    "Distill recurring, cross-topic user feedback into short, actionable, "
    "topic-agnostic style and strategy guidelines."
)

M3_USER_TEMPLATE = """Update the user's cross-topic preference profile based on the accumulated feedback comments.

[Current Preference Profile]
{current_profile}

[Recent User Feedback Comments]
{comments_block}

[Strict Rules]
1. Output strictly 3 to 4 concise bullet points (NEVER more than 4), each starting with "- ".
2. Capture ONLY recurring, cross-topic patterns supported by multiple comments—including both what to do and what to avoid (style, tone, structure, length, phrasing, framing).
3. Every bullet MUST be 100% topic-agnostic and apply to ANY unrelated question: NEVER mention concrete topics, activities, or example nouns from individual comments (e.g., hobbies, workouts, recipes, travel, episodes, mindfulness, dice, safety notes).
4. Preserve core preference rules from [Current Preference Profile] unless directly contradicted; treat late refinements as secondary adjustments rather than replacing the primary preference.
5. Keep each bullet under 18 words and output ONLY the bullet list with no introduction, title, or explanation."""

_META_PREFIXES = (
    "here are",
    "here is",
    "updated preference",
    "based on",
    "as an ai",
    "sure,",
    "certainly",
    "note:",
    "below are",
)

_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+(.*\S)\s*$")


M3_FACTUALITY_RULE = (
    "\n6. Preserve factual accuracy on objective or real-world questions: "
    "never invent fictional brands, entities, statistics, or false claims."
)


def build_m3_messages(
    current_rubric: str,
    recent_comments: Sequence[str],
    *,
    factuality_guardrail: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for local frozen-7B rubric induction."""
    cleaned = [c.strip() for c in recent_comments if c and c.strip()]
    if not cleaned:
        raise ValueError("Cannot build M3 prompt without at least one non-empty comment")
    profile_text = current_rubric.strip() if current_rubric and current_rubric.strip() else "(None yet)"
    comments_block = "\n".join(f"{idx}. {comment}" for idx, comment in enumerate(cleaned, start=1))
    user_content = M3_USER_TEMPLATE.format(
        current_profile=profile_text,
        comments_block=comments_block,
    )
    if factuality_guardrail:
        user_content = user_content + M3_FACTUALITY_RULE
    return [
        {"role": "system", "content": M3_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": user_content,
        },
    ]


def _estimate_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(ids)
        except Exception:
            pass
    return int(round(len(text.split()) * 1.3))


def _strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def _count_raw_bullets(raw_text: str) -> int:
    text = _strip_code_fences(raw_text)
    if not text:
        return 0
    return sum(1 for raw_line in text.splitlines() if raw_line.strip() and _BULLET_RE.match(raw_line.strip()))


def parse_and_validate_rubric(
    raw_text: str,
    *,
    tokenizer=None,
    min_rules: int = 1,
    max_rules: int = 4,
    max_tokens: int = 100,
    min_rule_chars: int = 12,
    max_rule_chars: int = 180,
    reject_over_max_rules: bool = True,
) -> tuple[str | None, list[str], str]:
    """Extract, normalize, and validate bullet rules from model output.

    Returns (formatted_rubric_or_none, rules_list, status_reason).
    """
    text = _strip_code_fences(raw_text)
    if not text:
        return None, [], "empty_output"

    rules: list[str] = []
    seen_lower: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _BULLET_RE.match(line)
        if not match:
            continue
        rule = re.sub(r"\s+", " ", match.group(1)).strip()
        # Strip bold markdown wrappers around leading phrases if any, keeping clean text.
        rule = rule.replace("**", "").strip()
        lowered = rule.lower()
        if any(lowered.startswith(prefix) for prefix in _META_PREFIXES):
            continue
        if len(rule) < min_rule_chars or len(rule) > max_rule_chars:
            continue
        if lowered in seen_lower:
            continue
        seen_lower.add(lowered)
        rules.append(rule)

    if len(rules) < min_rules:
        return None, [], f"too_few_valid_rules:{len(rules)}"

    if reject_over_max_rules:
        if len(rules) > max_rules:
            return None, [], f"too_many_rules:{len(rules)}>{max_rules}"
        formatted = "\n".join(f"- {r}" for r in rules)
        tok_count = _estimate_tokens(formatted, tokenizer)
        if tok_count > max_tokens:
            return None, [], f"exceeds_token_budget:{tok_count}>{max_tokens}"
        return formatted, rules, "ok"

    # Legacy truncation mode (only when reject_over_max_rules=False).
    rules = rules[:max_rules]
    while rules:
        formatted = "\n".join(f"- {r}" for r in rules)
        if _estimate_tokens(formatted, tokenizer) <= max_tokens:
            return formatted, rules, "ok"
        rules.pop()

    return None, [], "exceeds_token_budget"


@torch.inference_mode()
def generate_rubric_update(
    model,
    tokenizer,
    current_rubric: str,
    recent_comments: Sequence[str],
    *,
    max_new_tokens: int = 180,
    factuality_guardrail: bool = False,
) -> str:
    """Run deterministic local frozen-base induction (LoRA bypassed if present)."""
    messages = build_m3_messages(
        current_rubric,
        recent_comments,
        factuality_guardrail=factuality_guardrail,
    )
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = encoded["input_ids"].shape[1]

    was_training = model.training
    model.eval()
    try:
        with disable_lora(model):
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id
                ),
                eos_token_id=tokenizer.eos_token_id,
            )
    finally:
        if was_training:
            model.train()

    new_ids = generated[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


DEFAULT_M3_UPDATE_ROUNDS = (3, 6, 10, 15, 20, 30, 40, 60, 80, 100)


@dataclass
class RubricMemory:
    """Stateful online preference rubric manager with rollback and audit log."""

    update_rounds: tuple[int, ...] = DEFAULT_M3_UPDATE_ROUNDS
    update_comment_counts: tuple[int, ...] | None = None
    max_rules: int = 4
    min_rules: int = 1
    max_tokens: int = 100
    max_comments_per_update: int = 20
    anchor_comments: int = 8
    factuality_guardrail: bool = False
    reject_over_max_rules: bool = True
    current_rubric: str = ""
    pending_comments: list[str] = field(default_factory=list)
    all_comments: list[str] = field(default_factory=list)
    last_attempted_comment_count: int = 0
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "update_rounds": list(self.update_rounds),
            "update_comment_counts": list(self.update_comment_counts) if self.update_comment_counts is not None else None,
            "max_rules": int(self.max_rules),
            "min_rules": int(self.min_rules),
            "max_tokens": int(self.max_tokens),
            "max_comments_per_update": int(self.max_comments_per_update),
            "anchor_comments": int(self.anchor_comments),
            "factuality_guardrail": bool(self.factuality_guardrail),
            "reject_over_max_rules": bool(self.reject_over_max_rules),
            "current_rubric": self.current_rubric,
            "pending_comments": list(self.pending_comments),
            "all_comments": list(self.all_comments),
            "last_attempted_comment_count": int(self.last_attempted_comment_count),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RubricMemory":
        raw_counts = payload.get("update_comment_counts")
        counts = tuple(int(x) for x in raw_counts) if raw_counts is not None else None
        return cls(
            update_rounds=tuple(int(x) for x in payload.get("update_rounds", DEFAULT_M3_UPDATE_ROUNDS)),
            update_comment_counts=counts,
            max_rules=int(payload.get("max_rules", 4)),
            min_rules=int(payload.get("min_rules", 1)),
            max_tokens=int(payload.get("max_tokens", 100)),
            max_comments_per_update=int(payload.get("max_comments_per_update", 20)),
            anchor_comments=int(payload.get("anchor_comments", 8)),
            factuality_guardrail=bool(payload.get("factuality_guardrail", False)),
            reject_over_max_rules=bool(payload.get("reject_over_max_rules", True)),
            current_rubric=str(payload.get("current_rubric", "")),
            pending_comments=list(payload.get("pending_comments", [])),
            all_comments=list(payload.get("all_comments", [])),
            last_attempted_comment_count=int(payload.get("last_attempted_comment_count", 0)),
            history=list(payload.get("history", [])),
        )

    def select_comment_batch(self) -> list[str]:
        """Select anchored early comments + recent sliding window to prevent residual critique drift."""
        limit = max(1, int(self.max_comments_per_update))
        if len(self.all_comments) <= limit or self.anchor_comments <= 0:
            return list(self.all_comments[-limit:])
        anchor_k = min(int(self.anchor_comments), limit // 2)
        recent_k = limit - anchor_k
        if anchor_k <= 0 or recent_k <= 0:
            return list(self.all_comments[-limit:])
        return list(self.all_comments[:anchor_k]) + list(self.all_comments[-recent_k:])

    def add_comment(self, comment: str) -> None:
        cleaned = (comment or "").strip()
        if cleaned:
            self.pending_comments.append(cleaned)
            self.all_comments.append(cleaned)

    def should_update(self, round_idx: int) -> bool:
        if self.update_comment_counts is not None:
            total = len(self.all_comments)
            return (
                total in self.update_comment_counts
                and len(self.pending_comments) > 0
                and total > self.last_attempted_comment_count
            )
        return round_idx in self.update_rounds and len(self.pending_comments) > 0

    def apply_raw_update(
        self,
        round_idx: int,
        raw_output: str,
        *,
        tokenizer=None,
        num_comments_used: int = 0,
    ) -> dict:
        """Validate raw induction text and either commit or roll back."""
        self.last_attempted_comment_count = len(self.all_comments)
        n_raw_rules = _count_raw_bullets(raw_output)
        formatted, rules, reason = parse_and_validate_rubric(
            raw_output,
            tokenizer=tokenizer,
            min_rules=self.min_rules,
            max_rules=self.max_rules,
            max_tokens=self.max_tokens,
            reject_over_max_rules=self.reject_over_max_rules,
        )
        accepted = formatted is not None
        if accepted:
            self.current_rubric = formatted
            self.pending_comments.clear()
        record = {
            "round": int(round_idx),
            "accepted": accepted,
            "reason": reason,
            "num_comments_used": int(num_comments_used),
            "total_comments_seen": len(self.all_comments),
            "n_raw_rules": int(n_raw_rules),
            "n_rules": len(rules),
            "approx_tokens": _estimate_tokens(self.current_rubric, tokenizer) if self.current_rubric else 0,
            "rubric": self.current_rubric,
            "raw_output": raw_output,
        }
        self.history.append(record)
        return record

    def maybe_update(
        self,
        round_idx: int,
        model,
        tokenizer,
        *,
        force: bool = False,
        max_new_tokens: int = 180,
    ) -> dict | None:
        """Trigger local frozen-7B rubric induction when scheduled."""
        if not force and not self.should_update(round_idx):
            return None
        if not self.pending_comments:
            return None
        batch = self.select_comment_batch()
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if self.factuality_guardrail:
            gen_kwargs["factuality_guardrail"] = True
        raw = generate_rubric_update(
            model,
            tokenizer,
            self.current_rubric,
            batch,
            **gen_kwargs,
        )
        return self.apply_raw_update(
            round_idx,
            raw,
            tokenizer=tokenizer,
            num_comments_used=len(batch),
        )

    def save_history(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in self.history:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return target
