"""Choice-driven local frozen-LLM preference rubric memory (zero user critiques).

Supports two induction architectures:
  - v1 (verification_mode="none"):
      1. Extract a single concise, topic-agnostic style/strategy observation per choice record
         ('contrastive' or 'chosen_only').
      2. Synthesize up to 20 anchored style notes into 3-4 compact cross-topic rules P_u^(t).
  - v2 (verification_mode="ab_verified"):
      Supports 4 preference extractors:
        * contrastive   : contrasts (Question, Chosen, Rejected)
        * chosen_only   : summarizes (Question, Selected Answer)
        * armorm_19d    : ArmoRM-Llama3-8B-v0.1 19-dim bare-query delta statistics
        * llm_self_19d  : local frozen backbone 19-dim bare-query delta statistics
      Generates M multi-view candidates (incremental + fresh re-induction + sampled),
      verifies them zero-API against historical A/B pairs via `choice_sdpo.verifier`,
      gates updates monotonically, and maintains a Bayesian hypothesis committee H_t.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Sequence

import torch

from tta_sdpo.lora import disable_lora
from tta_sdpo.rubric_memory import (
    M3_FACTUALITY_RULE,
    _count_raw_bullets,
    _estimate_tokens,
    parse_and_validate_rubric,
)

from choice_sdpo.dim_scorer import (
    LLMSelf19DimScorer,
    aggregate_dim_preferences,
    ensure_dim_scores_cached,
    format_dim_summary_for_rubric,
)
from choice_sdpo.verifier import select_verified_rubric_and_committee

CHOICE_INDUCTION_MODES = ("contrastive", "chosen_only", "armorm_19d", "llm_self_19d")
VERIFICATION_MODES = ("none", "ab_verified")
WINDOW_MODES = ("anchored", "hard_recent")

PAIR_CONTRAST_NOTE_SYSTEM = (
    "You are a concise writing-style analyst. "
    "Identify the transferable style, tone, framing, or structure difference "
    "that made Chosen preferable to Rejected, without mentioning the question topic."
)

PAIR_CONTRAST_NOTE_TEMPLATE = """Question: {query}

Chosen: {chosen}

Rejected: {rejected}

Task: In ONE concise topic-agnostic sentence (under 22 words), state the main style, tone, imagery, framing, structure, or length difference that made Chosen preferable to Rejected. NEVER mention concrete topic nouns from the question; describe ONLY transferable writing style or strategy."""

CHOSEN_ONLY_NOTE_SYSTEM = (
    "You are a concise writing-style analyst. "
    "Identify the transferable style, tone, framing, or structure trait "
    "of the Selected Answer, without mentioning the question topic."
)

CHOSEN_ONLY_NOTE_TEMPLATE = """Question: {query}

Selected Answer: {chosen}

Task: In ONE concise topic-agnostic sentence (under 22 words), state the main style, tone, imagery, framing, structure, or length trait of Selected Answer. NEVER mention concrete topic nouns from the question; describe ONLY transferable writing style or strategy."""

CHOICE_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a concise user-preference analyst. "
    "Distill recurring, cross-topic style observations from user choices into "
    "short, actionable, topic-agnostic style and strategy guidelines."
)

CHOICE_SYNTHESIS_USER_TEMPLATE = """Update the user's cross-topic preference profile based on the accumulated style observations from their selections.

[Current Preference Profile]
{current_profile}

[Accumulated Choice Style Observations]
{notes_block}

[Strict Rules]
1. Output strictly 3 to 4 concise bullet points (NEVER more than 4), each starting with "- ".
2. Capture ONLY recurring, cross-topic patterns supported by multiple observations—including both what to do and what to avoid (style, tone, structure, length, phrasing, framing).
3. Every bullet MUST be 100% topic-agnostic and apply to ANY unrelated question: NEVER mention concrete topics, activities, or example nouns.
4. Preserve core preference rules from [Current Preference Profile] unless directly contradicted; treat late refinements as secondary adjustments rather than replacing the primary preference.
5. Keep each bullet under 18 words and output ONLY the 3 to 4 "- " lines with no introduction, title, or explanation."""

DIM_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a concise user-preference analyst. "
    "Translate quantitative multi-dimensional preference statistics from user A/B choices "
    "into short, actionable, topic-agnostic writing guidelines."
)

DIM_SYNTHESIS_USER_TEMPLATE = """Translate the quantitative preference profile below into concise, actionable writing guidelines.

[Current Preference Profile]
{current_profile}

[Quantitative 19-Attribute Preference Evidence]
{dim_summary_block}

[Strict Rules]
1. Output strictly 3 to 4 concise bullet points (NEVER more than 4), each starting with "- ".
2. Directly operationalize the strongest positive AND negative attribute signals (e.g., if verbosity is strongly negative, enforce strict brevity and zero preamble; if complexity/quality is strongly positive, enforce rich/distinctive depth).
3. Every bullet MUST be 100% topic-agnostic and apply to ANY unrelated question.
4. Preserve supported rules from [Current Preference Profile] unless contradicted by the quantitative evidence.
5. Keep each bullet under 18 words and output ONLY the 3 to 4 "- " lines with no introduction, title, or explanation."""

CONSOLIDATE_SYSTEM_PROMPT = (
    "You are a strict editor. Condense draft preference guidelines into strictly 3 to 4 "
    "topic-agnostic bullet lines starting with '- ', with zero extra text."
)

CONSOLIDATE_USER_TEMPLATE = """Condense and merge the draft guidelines below into a compact cross-topic preference profile.

[Current Preference Profile]
{current_profile}

[Draft Guidelines]
{draft_text}

[Strict Rules]
1. Output ONLY 3 to 4 bullet lines, each starting with "- " and under 16 words.
2. Remove all topic-specific nouns (e.g., travel, hobbies, workouts, food, career) and merge overlapping points.
3. Preserve core rules from [Current Preference Profile] unless directly contradicted.
4. Output ONLY the 3 to 4 "- " lines with no introduction, title, or explanation."""


def build_interval_update_rounds(interval: int, max_rounds: int = 100) -> tuple[int, ...]:
    """Generate periodic update round indices 1..max_rounds with step `interval`."""
    interval_i = int(interval)
    max_r = int(max_rounds)
    if interval_i < 1:
        raise ValueError(f"interval must be >= 1, got {interval}")
    if max_r < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
    if interval_i > max_r:
        return (max_r,)
    return tuple(range(interval_i, max_r + 1, interval_i))


def truncate_excerpt(text: str, max_chars: int = 500) -> str:
    """Collapse whitespace and cleanly bound excerpt length for prompt budget safety."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    cut = cleaned[: max_chars - 3].rsplit(" ", 1)[0]
    if len(cut) < max_chars // 2:
        cut = cleaned[: max_chars - 3]
    return cut.rstrip() + "..."


def _clean_style_note(raw_text: str, max_chars: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_text or "")).strip()
    cleaned = re.sub(r"^[-*•\d.)\s]+", "", cleaned).strip()
    cleaned = cleaned.strip("\"'")
    return truncate_excerpt(cleaned, max_chars=max_chars)


def build_choice_note_messages(
    record: dict,
    *,
    induction_mode: str = "contrastive",
    max_response_chars: int = 500,
) -> list[dict[str, str]]:
    """Build chat messages to extract one topic-agnostic style note from one choice."""
    if induction_mode not in ("contrastive", "chosen_only"):
        raise ValueError(
            f"Note extraction only supports contrastive/chosen_only, got {induction_mode!r}"
        )
    q_txt = truncate_excerpt(str(record.get("query") or ""), max_chars=220)
    c_txt = truncate_excerpt(str(record.get("chosen") or ""), max_chars=max_response_chars)
    if not q_txt or not c_txt:
        raise ValueError("Choice record must include non-empty query and chosen")

    if induction_mode == "contrastive":
        r_txt = truncate_excerpt(str(record.get("rejected") or ""), max_chars=max_response_chars)
        return [
            {"role": "system", "content": PAIR_CONTRAST_NOTE_SYSTEM},
            {
                "role": "user",
                "content": PAIR_CONTRAST_NOTE_TEMPLATE.format(
                    query=q_txt, chosen=c_txt, rejected=r_txt
                ),
            },
        ]

    return [
        {"role": "system", "content": CHOSEN_ONLY_NOTE_SYSTEM},
        {
            "role": "user",
            "content": CHOSEN_ONLY_NOTE_TEMPLATE.format(query=q_txt, chosen=c_txt),
        },
    ]


@torch.inference_mode()
def extract_choice_style_notes_batch(
    model,
    tokenizer,
    records: Sequence[dict],
    *,
    induction_mode: str = "contrastive",
    max_response_chars: int = 500,
    batch_size: int = 8,
    max_new_tokens: int = 48,
) -> list[str]:
    """Extract 1-sentence topic-agnostic style notes in batches using frozen base model."""
    if not records:
        return []
    device = next(model.parameters()).device
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    was_training = model.training
    model.eval()
    notes: list[str] = []
    try:
        with disable_lora(model):
            for start in range(0, len(records), max(1, int(batch_size))):
                chunk = records[start : start + max(1, int(batch_size))]
                prompts = [
                    tokenizer.apply_chat_template(
                        build_choice_note_messages(
                            rec,
                            induction_mode=induction_mode,
                            max_response_chars=max_response_chars,
                        ),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for rec in chunk
                ]
                encoded = tokenizer(
                    prompts, return_tensors="pt", padding=True, add_special_tokens=False
                ).to(device)
                prompt_width = encoded["input_ids"].shape[1]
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
                for seq in generated[:, prompt_width:]:
                    decoded = tokenizer.decode(seq, skip_special_tokens=True)
                    note = _clean_style_note(decoded)
                    notes.append(note or "Prefers clear, engaging, well-structured phrasing.")
    finally:
        tokenizer.padding_side = prev_padding_side
        if was_training:
            model.train()
    return notes


def build_choice_m3_messages(
    current_rubric: str,
    style_notes: Sequence[str] | Sequence[dict],
    *,
    factuality_guardrail: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages to synthesize compact style notes into 3-4 preference rules."""
    cleaned: list[str] = []
    for item in style_notes:
        if isinstance(item, dict):
            txt = str(item.get("style_note") or "").strip()
        else:
            txt = str(item or "").strip()
        if txt:
            cleaned.append(txt)
    if not cleaned:
        raise ValueError("Cannot build synthesis prompt without at least one style note")

    profile_text = current_rubric.strip() if current_rubric and current_rubric.strip() else "(None yet)"
    notes_block = "\n".join(f"{idx}. {note}" for idx, note in enumerate(cleaned, start=1))
    user_content = CHOICE_SYNTHESIS_USER_TEMPLATE.format(
        current_profile=profile_text,
        notes_block=notes_block,
    )
    if factuality_guardrail:
        user_content = user_content + M3_FACTUALITY_RULE
    return [
        {"role": "system", "content": CHOICE_SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_dim_synthesis_messages(
    current_rubric: str,
    dim_summary_block: str,
    *,
    factuality_guardrail: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages to translate 19-dim statistics into 3-4 preference rules."""
    profile_text = current_rubric.strip() if current_rubric and current_rubric.strip() else "(None yet)"
    user_content = DIM_SYNTHESIS_USER_TEMPLATE.format(
        current_profile=profile_text,
        dim_summary_block=dim_summary_block.strip(),
    )
    if factuality_guardrail:
        user_content = user_content + M3_FACTUALITY_RULE
    return [
        {"role": "system", "content": DIM_SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


@torch.inference_mode()
def _generate_from_messages(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 160,
    do_sample: bool = False,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = encoded["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "do_sample": bool(do_sample),
        "num_beams": 1,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    was_training = model.training
    model.eval()
    try:
        with disable_lora(model):
            generated = model.generate(**encoded, **gen_kwargs)
    finally:
        if was_training:
            model.train()

    new_ids = generated[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


@torch.inference_mode()
def generate_choice_rubric_update(
    model,
    tokenizer,
    current_rubric: str,
    style_notes: Sequence[str],
    *,
    max_new_tokens: int = 160,
    factuality_guardrail: bool = False,
    do_sample: bool = False,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> str:
    """Synthesize style observations into 3-4 rubric bullets using frozen base model."""
    messages = build_choice_m3_messages(
        current_rubric,
        style_notes,
        factuality_guardrail=factuality_guardrail,
    )
    return _generate_from_messages(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
    )


@torch.inference_mode()
def generate_dim_rubric_update(
    model,
    tokenizer,
    current_rubric: str,
    dim_summary_block: str,
    *,
    max_new_tokens: int = 160,
    factuality_guardrail: bool = False,
    do_sample: bool = False,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> str:
    """Synthesize 19-dim quantitative stats into 3-4 rubric bullets using frozen base model."""
    messages = build_dim_synthesis_messages(
        current_rubric,
        dim_summary_block,
        factuality_guardrail=factuality_guardrail,
    )
    return _generate_from_messages(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
    )


@torch.inference_mode()
def consolidate_rubric_output(
    model,
    tokenizer,
    current_rubric: str,
    draft_text: str,
    *,
    max_new_tokens: int = 140,
    factuality_guardrail: bool = False,
) -> str:
    """Short second-pass consolidation when initial synthesis violates rule/token caps."""
    profile_text = current_rubric.strip() if current_rubric and current_rubric.strip() else "(None yet)"
    user_content = CONSOLIDATE_USER_TEMPLATE.format(
        current_profile=profile_text,
        draft_text=draft_text.strip(),
    )
    if factuality_guardrail:
        user_content = user_content + M3_FACTUALITY_RULE
    messages = [
        {"role": "system", "content": CONSOLIDATE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return _generate_from_messages(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )


@dataclass
class ChoiceRubricMemory:
    """Stateful online preference rubric manager driven strictly by 1-bit A/B choices."""

    induction_mode: str = "contrastive"
    verification_mode: str = "none"
    window_mode: str = "anchored"
    update_rounds: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
    max_rules: int = 4
    min_rules: int = 1
    max_tokens: int = 100
    max_pairs_per_update: int = 20
    anchor_pairs: int = 8
    max_response_chars: int = 500
    factuality_guardrail: bool = False
    reject_over_max_rules: bool = True
    enable_format_retry: bool = True
    n_candidates: int = 6
    max_verify_pairs: int = 40
    min_verify_pairs: int = 5
    min_accept_acc: float = 0.60
    min_bt_improve: float = 0.005
    verify_gamma: float = 5.0
    committee_size: int = 3
    include_eos: bool = True
    current_rubric: str = ""
    current_rubric_stats: dict[str, Any] = field(default_factory=dict)
    committee: list[dict[str, Any]] = field(default_factory=list)
    hard_pair_rounds: list[int] = field(default_factory=list)
    pending_choices: list[dict] = field(default_factory=list)
    all_choices: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.induction_mode not in CHOICE_INDUCTION_MODES:
            raise ValueError(
                f"Unknown induction_mode={self.induction_mode!r}; expected one of {CHOICE_INDUCTION_MODES}"
            )
        if self.verification_mode not in VERIFICATION_MODES:
            raise ValueError(
                f"Unknown verification_mode={self.verification_mode!r}; expected one of {VERIFICATION_MODES}"
            )
        if self.window_mode not in WINDOW_MODES:
            raise ValueError(
                f"Unknown window_mode={self.window_mode!r}; expected one of {WINDOW_MODES}"
            )
        self.update_rounds = tuple(int(x) for x in self.update_rounds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "induction_mode": self.induction_mode,
            "verification_mode": self.verification_mode,
            "window_mode": self.window_mode,
            "update_rounds": list(self.update_rounds),
            "max_rules": int(self.max_rules),
            "min_rules": int(self.min_rules),
            "max_tokens": int(self.max_tokens),
            "max_pairs_per_update": int(self.max_pairs_per_update),
            "anchor_pairs": int(self.anchor_pairs),
            "max_response_chars": int(self.max_response_chars),
            "factuality_guardrail": bool(self.factuality_guardrail),
            "reject_over_max_rules": bool(self.reject_over_max_rules),
            "enable_format_retry": bool(self.enable_format_retry),
            "n_candidates": int(self.n_candidates),
            "max_verify_pairs": int(self.max_verify_pairs),
            "min_verify_pairs": int(self.min_verify_pairs),
            "min_accept_acc": float(self.min_accept_acc),
            "min_bt_improve": float(self.min_bt_improve),
            "verify_gamma": float(self.verify_gamma),
            "committee_size": int(self.committee_size),
            "include_eos": bool(self.include_eos),
            "current_rubric": self.current_rubric,
            "current_rubric_stats": dict(self.current_rubric_stats),
            "committee": [dict(c) for c in self.committee],
            "hard_pair_rounds": list(self.hard_pair_rounds),
            "pending_choices": list(self.pending_choices),
            "all_choices": list(self.all_choices),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChoiceRubricMemory":
        return cls(
            induction_mode=str(payload.get("induction_mode", "contrastive")),
            verification_mode=str(payload.get("verification_mode", "none")),
            window_mode=str(payload.get("window_mode", "anchored")),
            update_rounds=tuple(
                int(x) for x in payload.get("update_rounds", (10, 20, 30, 40, 50, 60, 70, 80, 90, 100))
            ),
            max_rules=int(payload.get("max_rules", 4)),
            min_rules=int(payload.get("min_rules", 1)),
            max_tokens=int(payload.get("max_tokens", 100)),
            max_pairs_per_update=int(payload.get("max_pairs_per_update", 20)),
            anchor_pairs=int(payload.get("anchor_pairs", 8)),
            max_response_chars=int(payload.get("max_response_chars", 500)),
            factuality_guardrail=bool(payload.get("factuality_guardrail", False)),
            reject_over_max_rules=bool(payload.get("reject_over_max_rules", True)),
            enable_format_retry=bool(payload.get("enable_format_retry", True)),
            n_candidates=int(payload.get("n_candidates", 6)),
            max_verify_pairs=int(payload.get("max_verify_pairs", 40)),
            min_verify_pairs=int(payload.get("min_verify_pairs", 5)),
            min_accept_acc=float(payload.get("min_accept_acc", 0.60)),
            min_bt_improve=float(payload.get("min_bt_improve", 0.005)),
            verify_gamma=float(payload.get("verify_gamma", 5.0)),
            committee_size=int(payload.get("committee_size", 3)),
            include_eos=bool(payload.get("include_eos", True)),
            current_rubric=str(payload.get("current_rubric", "")),
            current_rubric_stats=dict(payload.get("current_rubric_stats", {})),
            committee=[dict(c) for c in payload.get("committee", [])],
            hard_pair_rounds=[int(r) for r in payload.get("hard_pair_rounds", [])],
            pending_choices=list(payload.get("pending_choices", [])),
            all_choices=list(payload.get("all_choices", [])),
            history=list(payload.get("history", [])),
        )

    def add_choice(self, round_idx: int, query: str, chosen: str, rejected: str) -> None:
        q = (query or "").strip()
        c = (chosen or "").strip()
        r = (rejected or "").strip()
        if not q or not c or not r:
            return
        entry = {
            "round": int(round_idx),
            "query": q,
            "chosen": c,
            "rejected": r,
            "style_note": "",
        }
        self.pending_choices.append(entry)
        self.all_choices.append(entry)

    def select_choice_batch(self, *, hard_focus: bool = False) -> list[dict]:
        """Select batch for synthesis: v1 'anchored' or v2 'hard_recent' (misclassified + recent)."""
        limit = max(1, int(self.max_pairs_per_update))
        if len(self.all_choices) <= limit:
            return list(self.all_choices)

        if self.window_mode == "anchored" and not hard_focus:
            if self.anchor_pairs <= 0:
                return list(self.all_choices[-limit:])
            anchor_k = min(int(self.anchor_pairs), limit // 2)
            recent_k = limit - anchor_k
            if anchor_k <= 0 or recent_k <= 0:
                return list(self.all_choices[-limit:])
            return list(self.all_choices[:anchor_k]) + list(self.all_choices[-recent_k:])

        # v2 hard_recent dynamic window: recent 12 + up to 8 misclassified earlier records
        recent_k = min(12, limit)
        earlier_quota = limit - recent_k
        recent = list(self.all_choices[-recent_k:])
        if earlier_quota <= 0:
            return recent
        earlier = list(self.all_choices[:-recent_k])
        hard_set = set(self.hard_pair_rounds)
        hard_items = [rec for rec in earlier if int(rec.get("round", -1)) in hard_set]
        chosen_earlier: list[dict] = []
        chosen_rounds: set[int] = set()
        for rec in reversed(hard_items):
            if len(chosen_earlier) >= earlier_quota:
                break
            chosen_earlier.append(rec)
            chosen_rounds.add(int(rec.get("round", -1)))
        chosen_earlier.reverse()

        remaining = [rec for rec in earlier if int(rec.get("round", -1)) not in chosen_rounds]
        need = earlier_quota - len(chosen_earlier)
        if need > 0 and remaining:
            if need >= len(remaining):
                chosen_earlier = chosen_earlier + remaining
            else:
                step = len(remaining) / float(need)
                picked = [remaining[min(len(remaining) - 1, int(i * step))] for i in range(need)]
                chosen_earlier = chosen_earlier + picked
            chosen_earlier.sort(key=lambda r: int(r.get("round", 0)))

        return chosen_earlier + recent

    def should_update(self, round_idx: int) -> bool:
        return int(round_idx) in self.update_rounds and len(self.pending_choices) > 0

    def _validate(self, raw_output: str, tokenizer=None) -> tuple[str | None, list[str], str]:
        return parse_and_validate_rubric(
            raw_output,
            tokenizer=tokenizer,
            min_rules=self.min_rules,
            max_rules=self.max_rules,
            max_tokens=self.max_tokens,
            reject_over_max_rules=self.reject_over_max_rules,
        )

    def _validate_or_consolidate(
        self, model, tokenizer, current_profile: str, raw_text: str
    ) -> tuple[str | None, list[str], str, bool, str]:
        formatted, rules, reason = self._validate(raw_text, tokenizer=tokenizer)
        retry_used = False
        final_raw = raw_text
        if formatted is None and self.enable_format_retry and raw_text.strip():
            retry_used = True
            final_raw = consolidate_rubric_output(
                model,
                tokenizer,
                current_profile,
                raw_text,
                max_new_tokens=140,
                factuality_guardrail=self.factuality_guardrail,
            )
            formatted, rules, reason = self._validate(final_raw, tokenizer=tokenizer)
        return formatted, rules, reason, retry_used, final_raw

    def apply_raw_update(
        self,
        round_idx: int,
        raw_output: str,
        *,
        tokenizer=None,
        num_pairs_used: int = 0,
        retry_used: bool = False,
        style_notes_used: Sequence[str] = (),
        extra_record: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate raw induction output and commit or roll back cleanly (v1 path)."""
        n_raw_rules = _count_raw_bullets(raw_output)
        formatted, rules, reason = self._validate(raw_output, tokenizer=tokenizer)
        accepted = formatted is not None
        if accepted:
            assert formatted is not None
            self.current_rubric = formatted
            self.pending_choices.clear()
        record: dict[str, Any] = {
            "round": int(round_idx),
            "induction_mode": self.induction_mode,
            "verification_mode": self.verification_mode,
            "accepted": accepted,
            "reason": reason,
            "retry_used": bool(retry_used),
            "num_pairs_used": int(num_pairs_used),
            "total_choices_seen": len(self.all_choices),
            "n_raw_rules": int(n_raw_rules),
            "n_rules": len(rules),
            "approx_tokens": _estimate_tokens(self.current_rubric, tokenizer) if self.current_rubric else 0,
            "rubric": self.current_rubric,
            "style_notes_sample": list(style_notes_used[:4]),
            "raw_output": raw_output,
        }
        if extra_record:
            record.update(extra_record)
        self.history.append(record)
        return record

    def _ensure_notes_for_batch(self, model, tokenizer, batch: list[dict]) -> list[str]:
        missing = [rec for rec in batch if not str(rec.get("style_note") or "").strip()]
        if missing:
            note_mode = self.induction_mode if self.induction_mode in ("contrastive", "chosen_only") else "contrastive"
            extracted = extract_choice_style_notes_batch(
                model,
                tokenizer,
                missing,
                induction_mode=note_mode,
                max_response_chars=self.max_response_chars,
            )
            for rec, note in zip(missing, extracted):
                rec["style_note"] = note
        return [str(rec.get("style_note") or "").strip() for rec in batch]

    def _generate_candidate_rubrics(
        self,
        model,
        tokenizer,
        *,
        max_new_tokens: int = 160,
        dim_summary_text: str = "",
    ) -> tuple[list[str], list[str], int, int]:
        """Generate M diverse validated candidate rubrics (incremental + fresh + sampled)."""
        n_cand = max(1, int(self.n_candidates))
        is_dim_mode = self.induction_mode in ("armorm_19d", "llm_self_19d")

        default_batch = self.select_choice_batch(hard_focus=False)
        hard_batch = self.select_choice_batch(hard_focus=True) if not is_dim_mode else []
        default_notes = self._ensure_notes_for_batch(model, tokenizer, default_batch) if not is_dim_mode else []
        hard_notes = self._ensure_notes_for_batch(model, tokenizer, hard_batch) if (not is_dim_mode and hard_batch) else default_notes

        candidates: list[str] = []
        seen: set[str] = set()
        retries_used = 0

        for idx in range(n_cand):
            if idx == 0:
                profile_arg = self.current_rubric
                do_sample = False
                notes_arg = default_notes
            elif idx == 1:
                profile_arg = ""
                do_sample = False
                notes_arg = default_notes
            else:
                do_sample = True
                profile_arg = "" if (idx % 2 == 0) else self.current_rubric
                notes_arg = hard_notes if (idx % 2 == 1) else default_notes

            if is_dim_mode:
                raw = generate_dim_rubric_update(
                    model,
                    tokenizer,
                    profile_arg,
                    dim_summary_text,
                    max_new_tokens=max_new_tokens,
                    factuality_guardrail=self.factuality_guardrail,
                    do_sample=do_sample,
                    temperature=0.75,
                    top_p=0.92,
                )
            else:
                raw = generate_choice_rubric_update(
                    model,
                    tokenizer,
                    profile_arg,
                    notes_arg,
                    max_new_tokens=max_new_tokens,
                    factuality_guardrail=self.factuality_guardrail,
                    do_sample=do_sample,
                    temperature=0.75,
                    top_p=0.92,
                )

            formatted, _, _, retried, _ = self._validate_or_consolidate(
                model, tokenizer, profile_arg, raw
            )
            if retried:
                retries_used += 1
            if formatted is not None and formatted not in seen:
                seen.add(formatted)
                candidates.append(formatted)

        return candidates, default_notes, len(default_batch), retries_used

    def maybe_update(
        self,
        round_idx: int,
        model,
        tokenizer,
        *,
        force: bool = False,
        max_new_tokens: int = 160,
        dim_scorer=None,
    ) -> dict[str, Any] | None:
        """Run preference extraction + induction (+ Phase-0 A/B verification in v2)."""
        if not force and not self.should_update(round_idx):
            return None
        if not self.pending_choices:
            return None

        dim_summary_text = ""
        dim_diag: dict[str, Any] = {}
        if self.induction_mode in ("armorm_19d", "llm_self_19d"):
            active_scorer = dim_scorer
            if active_scorer is None:
                if self.induction_mode == "llm_self_19d":
                    active_scorer = LLMSelf19DimScorer(model, tokenizer)
                else:
                    raise ValueError("dim_scorer must be supplied when induction_mode='armorm_19d'")
            score_diag = ensure_dim_scores_cached(self.all_choices, active_scorer)
            agg = aggregate_dim_preferences(self.all_choices)
            dim_summary_text = format_dim_summary_for_rubric(agg, top_k=8)
            dim_diag = {
                "score_diag": score_diag,
                "n_dim_pairs": agg["n_pairs"],
                "bt_weights": agg["bt_weights"],
                "dim_summary_preview": dim_summary_text,
            }

        if self.verification_mode == "none":
            if self.induction_mode in ("armorm_19d", "llm_self_19d"):
                raw = generate_dim_rubric_update(
                    model,
                    tokenizer,
                    self.current_rubric,
                    dim_summary_text,
                    max_new_tokens=max_new_tokens,
                    factuality_guardrail=self.factuality_guardrail,
                )
                notes_used: list[str] = [dim_summary_text]
                num_used = len(self.all_choices)
            else:
                batch = self.select_choice_batch()
                notes_used = self._ensure_notes_for_batch(model, tokenizer, batch)
                num_used = len(batch)
                raw = generate_choice_rubric_update(
                    model,
                    tokenizer,
                    self.current_rubric,
                    notes_used,
                    max_new_tokens=max_new_tokens,
                    factuality_guardrail=self.factuality_guardrail,
                )
            formatted, _, _, retry_used, final_raw = self._validate_or_consolidate(
                model, tokenizer, self.current_rubric, raw
            )
            if formatted is not None:
                self.committee = [{"rubric": formatted, "weight": 1.0}]
            return self.apply_raw_update(
                round_idx,
                final_raw,
                tokenizer=tokenizer,
                num_pairs_used=num_used,
                retry_used=retry_used,
                style_notes_used=notes_used,
                extra_record=dim_diag or None,
            )

        candidates, default_notes, num_used, retries_used = self._generate_candidate_rubrics(
            model,
            tokenizer,
            max_new_tokens=max_new_tokens,
            dim_summary_text=dim_summary_text,
        )
        verify_pairs = self.all_choices[-max(1, int(self.max_verify_pairs)) :]
        ver = select_verified_rubric_and_committee(
            candidates,
            self.current_rubric,
            model,
            tokenizer,
            verify_pairs,
            min_verify_pairs=self.min_verify_pairs,
            min_accept_acc=self.min_accept_acc,
            min_bt_improve=self.min_bt_improve,
            gamma=self.verify_gamma,
            committee_size=self.committee_size,
            include_eos=self.include_eos,
        )

        accepted = bool(ver["accepted"])
        if accepted and ver["chosen_rubric"]:
            self.current_rubric = str(ver["chosen_rubric"])
            self.current_rubric_stats = dict(ver["chosen_stats"])
            self.committee = [dict(c) for c in ver["committee"]]
            self.hard_pair_rounds = list(ver["chosen_stats"].get("hard_pair_rounds", []))
            self.pending_choices.clear()
        elif not self.current_rubric:
            self.current_rubric_stats = {}
            self.committee = []
        else:
            if ver.get("chosen_stats"):
                self.current_rubric_stats = dict(ver["chosen_stats"])
                self.hard_pair_rounds = list(ver["chosen_stats"].get("hard_pair_rounds", []))
            if ver.get("committee"):
                self.committee = [dict(c) for c in ver["committee"]]
            self.pending_choices.clear()

        rules_count = len(self._validate(self.current_rubric, tokenizer=tokenizer)[1]) if self.current_rubric else 0
        record: dict[str, Any] = {
            "round": int(round_idx),
            "induction_mode": self.induction_mode,
            "verification_mode": self.verification_mode,
            "window_mode": self.window_mode,
            "accepted": accepted,
            "switched": bool(ver["switched"]),
            "reason": str(ver["reason"]),
            "retry_used": retries_used > 0,
            "retries_count": int(retries_used),
            "n_generated_candidates": len(candidates),
            "num_pairs_used": int(num_used),
            "num_verify_pairs": len(verify_pairs),
            "total_choices_seen": len(self.all_choices),
            "n_raw_rules": _count_raw_bullets(self.current_rubric) if self.current_rubric else 0,
            "n_rules": int(rules_count),
            "approx_tokens": _estimate_tokens(self.current_rubric, tokenizer) if self.current_rubric else 0,
            "rubric": self.current_rubric,
            "chosen_stats": dict(self.current_rubric_stats),
            "committee": [dict(c) for c in self.committee],
            "candidate_results": list(ver.get("candidate_results", [])),
            "style_notes_sample": list(default_notes[:4]) if default_notes else [dim_summary_text],
            "raw_output": self.current_rubric,
        }
        if dim_diag:
            record.update(dim_diag)
        self.history.append(record)
        return record

    def save_history(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in self.history:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return target
