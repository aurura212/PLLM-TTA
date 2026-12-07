"""Unified preference memory architectures & Verified M3 rubric compiler (zero extra API calls).

Supports four strictly controlled memory modes for Stage 2-2 head-to-head comparison:
  - sliding      (M1): Pure recent sliding window (W=20)
  - fixed_anchor (M2): Phase 1B anchored sliding window (first 8 + recent 12)
  - m3_shift     (M3): Contradiction-aware adaptive anchor (resets anchor_start on detected shift)
  - dual_store   (M4): Two-tier STM (FIFO capacity C=10) + LTM (frequency promotion + item-level contradiction eviction)
Plus VerifiedRubricCompiler (K=4 local candidate generation + 0-API closed-loop proxy selection).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from tta_sdpo.diag_teacher import align_response, teacher_user
from tta_sdpo.lora import disable_lora
from tta_sdpo.losses import teacher_advantage_margin
from tta_sdpo.rubric_memory import (
    DEFAULT_M3_UPDATE_ROUNDS,
    M3_FACTUALITY_RULE,
    M3_SYSTEM_PROMPT,
    M3_USER_TEMPLATE,
    RubricMemory,
    _estimate_tokens,
    generate_rubric_update,
    parse_and_validate_rubric,
)

MEMORY_MODE_CHOICES = ("sliding", "fixed_anchor", "m3_shift", "dual_store")
DEFAULT_EMBEDDER_PATH = "/data/zhujiajun/LLM/Qwen3-Embedding-0.6B"

_CONCISE_HINT_RE = re.compile(
    r"\b(?:concise|brief|short|succinct|compact|bullet|bullets|omit|skip|trim|stop|fewer|limit|3-4)\b",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+(.*\S)\s*$")

CONTRADICT_SYSTEM_PROMPT = (
    "You judge whether a new user feedback comment directly contradicts an existing preference profile."
)
CONTRADICT_USER_TEMPLATE = """Decide if the new user feedback DIRECTLY REVERSES a core rule in the current profile.

Examples:
- Profile: "Use imaginative metaphors." | Feedback: "Ground the creative ideas in practical real-world steps." -> ALIGN (compatible refinement)
- Profile: "Be concise and actionable." | Feedback: "Include a concrete example or avoid vague wording." -> ALIGN (compatible refinement)
- Profile: "Use imaginative metaphors and playful tone." | Feedback: "Drop all metaphors and give a plain, ultra-short 3-bullet answer." -> CONTRADICT (direct reversal)
- Profile: "Provide thorough, detailed explanations." | Feedback: "Too long—keep answers brief and concise." -> CONTRADICT (direct reversal)

[Current Preference Profile]
{current_profile}

[New User Feedback Comment]
{comment}

Reply with strictly one word: CONTRADICT or ALIGN."""

ATOMIC_EXTRACT_SYSTEM_PROMPT = (
    "You extract 1 to 2 short, topic-agnostic preference rules from a single user critique."
)
ATOMIC_EXTRACT_USER_TEMPLATE = """Distill the user feedback below into 1 or 2 short, general style/structure/tone rules.
Rules:
- Each line must start with "- " and be under 15 words.
- Must be 100% topic-agnostic: remove any concrete topic nouns (e.g., travel, food, hotel, workout, coding, finance).
- Output ONLY the bullet lines.

[User Feedback]
{comment}"""

LTM_CONTRADICT_SYSTEM_PROMPT = (
    "You check whether a newly promoted preference rule directly contradicts any existing long-term rule."
)
LTM_CONTRADICT_USER_TEMPLATE = """Decide if the new candidate rule is STRICTLY MUTUALLY EXCLUSIVE with any existing long-term rule.

Examples:
- Existing: "1. Introduce unconventional, engaging strategies." | New: "Ground creative elements in reality." -> NONE (compatible balance)
- Existing: "1. Avoid lengthy introductions." | New: "Start with concise action steps." -> NONE (compatible refinement)
- Existing: "1. Use formal professional tone." | New: "Provide concise bullet points." -> NONE (independent dimensions)
- Existing: "1. Provide verbose, detailed explanations." | New: "Keep answers brief and concise." -> REPLACE 1 (opposite poles)
- Existing: "1. Use playful metaphors and stories." | New: "Avoid metaphors; write strictly literal facts." -> REPLACE 1 (opposite poles)

[Existing Long-Term Rules]
{ltm_block}

[New Candidate Rule]
{candidate_rule}

Only if strictly mutually exclusive with rule k, reply: REPLACE k
Otherwise reply strictly: NONE"""


class LocalTextEmbedder:
    """Lazy-loaded local Qwen3-Embedding-0.6B encoder (0 API, last-token pooling + L2 norm)."""

    def __init__(
        self,
        model_path: str = DEFAULT_EMBEDDER_PATH,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=True
        )
        dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        self._model = AutoModel.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [str(t or "").strip() for t in texts]
        if not cleaned:
            return []
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        prev_side = getattr(self._tokenizer, "padding_side", "right")
        self._tokenizer.padding_side = "left"
        try:
            batch = self._tokenizer(
                cleaned,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            outputs = self._model(**batch)
            hidden = outputs.last_hidden_state
            # Left-padded last token is always index -1
            emb = hidden[:, -1, :].float()
            emb = F.normalize(emb, p=2, dim=-1)
            return emb.cpu().tolist()
        finally:
            self._tokenizer.padding_side = prev_side


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(dot / (na * nb))


@torch.inference_mode()
def _local_frozen_chat(
    model,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    *,
    max_new_tokens: int = 64,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = encoded["input_ids"].shape[1]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    was_training = model.training
    model.eval()
    try:
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs.update({"do_sample": False, "num_beams": 1})
        with disable_lora(model):
            generated = model.generate(**encoded, **gen_kwargs)
    finally:
        if was_training:
            model.train()
    return tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()


def classify_critique_contradiction(
    model,
    tokenizer,
    current_rubric: str,
    comment: str,
) -> str:
    """Return 'contradict' or 'align' using local frozen 7B."""
    if not current_rubric or not current_rubric.strip() or not comment or not comment.strip():
        return "align"
    raw = _local_frozen_chat(
        model,
        tokenizer,
        CONTRADICT_SYSTEM_PROMPT,
        CONTRADICT_USER_TEMPLATE.format(current_profile=current_rubric.strip(), comment=comment.strip()),
        max_new_tokens=12,
        do_sample=False,
    )
    upper = raw.upper()
    if "CONTRADICT" in upper and "ALIGN" not in upper:
        return "contradict"
    if upper.startswith("CONTRADICT"):
        return "contradict"
    return "align"


def extract_atomic_preferences(model, tokenizer, comment: str) -> list[str]:
    """Extract 1-2 topic-agnostic atomic preference rules from a single critique."""
    cleaned = (comment or "").strip()
    if not cleaned:
        return []
    raw = _local_frozen_chat(
        model,
        tokenizer,
        ATOMIC_EXTRACT_SYSTEM_PROMPT,
        ATOMIC_EXTRACT_USER_TEMPLATE.format(comment=cleaned),
        max_new_tokens=96,
        do_sample=False,
    )
    rules: list[str] = []
    for line in raw.splitlines():
        m = _BULLET_LINE_RE.match(line.strip())
        if not m:
            continue
        r = re.sub(r"\s+", " ", m.group(1)).replace("**", "").strip()
        if 8 <= len(r) <= 160:
            rules.append(r)
        if len(rules) >= 2:
            break
    if not rules:
        # Fallback to cleaned first sentence
        fallback = re.sub(r"\s+", " ", cleaned)[:150].strip()
        if fallback:
            rules.append(fallback)
    return rules


def check_rule_contradiction(
    model,
    tokenizer,
    candidate_rule: str,
    ltm_rules: Sequence[str],
) -> int | None:
    """Return 0-based LTM index contradicted by candidate_rule, or None."""
    if not ltm_rules:
        return None
    ltm_block = "\n".join(f"{idx}. {r}" for idx, r in enumerate(ltm_rules, start=1))
    raw = _local_frozen_chat(
        model,
        tokenizer,
        LTM_CONTRADICT_SYSTEM_PROMPT,
        LTM_CONTRADICT_USER_TEMPLATE.format(ltm_block=ltm_block, candidate_rule=candidate_rule),
        max_new_tokens=16,
        do_sample=False,
    )
    m = re.search(r"REPLACE\s+(\d+)", raw, re.IGNORECASE)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(ltm_rules):
            return idx
    return None


def _select_anchored_batch(comments: Sequence[str], anchor_k: int, limit: int) -> list[str]:
    if len(comments) <= limit or anchor_k <= 0:
        return list(comments[-limit:])
    ak = min(int(anchor_k), limit // 2)
    rk = limit - ak
    if ak <= 0 or rk <= 0:
        return list(comments[-limit:])
    return list(comments[:ak]) + list(comments[-rk:])


class VerifiedRubricCompiler:
    """Closed-loop K=4 local rubric candidate generator & 0-API self-selector."""

    def __init__(
        self,
        *,
        num_candidates: int = 4,
        temperature: float = 0.6,
        max_rules: int = 4,
        min_rules: int = 1,
        max_tokens: int = 100,
        factuality_guardrail: bool = True,
    ) -> None:
        self.num_candidates = max(1, int(num_candidates))
        self.temperature = float(temperature)
        self.max_rules = int(max_rules)
        self.min_rules = int(min_rules)
        self.max_tokens = int(max_tokens)
        self.factuality_guardrail = bool(factuality_guardrail)

    def generate_candidates(
        self,
        model,
        tokenizer,
        current_rubric: str,
        comments_batch: Sequence[str],
        *,
        max_new_tokens: int = 180,
    ) -> list[dict[str, Any]]:
        """Generate 1 greedy + (K-1) sampled candidate rubrics locally (0 API)."""
        messages = [
            {"role": "system", "content": M3_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": M3_USER_TEMPLATE.format(
                    current_profile=current_rubric.strip() if current_rubric.strip() else "(None yet)",
                    comments_block="\n".join(f"{i}. {c}" for i, c in enumerate(comments_batch, start=1)),
                )
                + (M3_FACTUALITY_RULE if self.factuality_guardrail else ""),
            },
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        device = next(model.parameters()).device
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_len = encoded["input_ids"].shape[1]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        raw_outputs: list[str] = []
        was_training = model.training
        model.eval()
        try:
            with disable_lora(model):
                g0 = model.generate(
                    **encoded,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                raw_outputs.append(tokenizer.decode(g0[0, prompt_len:], skip_special_tokens=True).strip())
                if self.num_candidates > 1:
                    gk = model.generate(
                        **encoded,
                        do_sample=True,
                        temperature=self.temperature,
                        top_p=0.9,
                        num_return_sequences=self.num_candidates - 1,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=pad_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    for row in gk:
                        raw_outputs.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip())
        finally:
            if was_training:
                model.train()

        candidates: list[dict[str, Any]] = []
        seen_formatted: set[str] = set()
        for idx, raw in enumerate(raw_outputs):
            formatted, rules, reason = parse_and_validate_rubric(
                raw,
                tokenizer=tokenizer,
                min_rules=self.min_rules,
                max_rules=self.max_rules,
                max_tokens=self.max_tokens,
                reject_over_max_rules=True,
            )
            if formatted is None or formatted in seen_formatted:
                continue
            seen_formatted.add(formatted)
            candidates.append(
                {
                    "cand_idx": idx,
                    "rubric": formatted,
                    "rules": rules,
                    "n_rules": len(rules),
                    "approx_tokens": _estimate_tokens(formatted, tokenizer),
                    "reason": reason,
                }
            )
        return candidates

    @torch.inference_mode()
    def score_candidate(
        self,
        model,
        tokenizer,
        candidate: dict[str, Any],
        *,
        comments_batch: Sequence[str],
        required_rules: Sequence[str] = (),
        history_items: Sequence[dict[str, Any]] = (),
        embedder: LocalTextEmbedder | None = None,
    ) -> dict[str, float]:
        """Score a candidate rubric locally using A/B margin (if any) + semantic coverage + EOS/length health."""
        rubric = candidate["rubric"]
        rules = candidate["rules"]
        device = next(model.parameters()).device

        # 1) Semantic coverage of required LTM rules (or comment hints)
        coverage = 0.0
        targets = list(required_rules) if required_rules else []
        if targets and embedder is not None:
            t_embs = embedder.encode(targets)
            r_embs = embedder.encode(rules)
            sims = [max((cosine_sim(te, re_) for re_ in r_embs), default=0.0) for te in t_embs]
            coverage = sum(sims) / len(sims)
        elif targets:
            # Token-overlap fallback when embedder is not supplied
            scores = []
            for t in targets:
                tw = set(re.findall(r"[a-z]{3,}", t.lower()))
                best = 0.0
                for r in rules:
                    rw = set(re.findall(r"[a-z]{3,}", r.lower()))
                    if tw:
                        best = max(best, len(tw & rw) / len(tw))
                scores.append(best)
            coverage = sum(scores) / len(scores)

        # 2) Check if comments/rules imply conciseness/early stopping
        wants_concise = any(_CONCISE_HINT_RE.search(c) for c in list(comments_batch) + list(targets))
        eos_rate = 0.0
        mean_gen_len = 0.0
        ab_acc = 0.0
        ab_margin = 0.0
        ab_count = 0

        # 3) Optional A/B discrimination check on cached history pairs
        ab_pairs = [h for h in history_items if h.get("win_text") and h.get("lose_text")][-8:]
        if ab_pairs:
            was_training = model.training
            model.eval()
            margins: list[float] = []
            try:
                with disable_lora(model):
                    for item in ab_pairs:
                        q = item["query"]
                        t_user = teacher_user(q, guideline=rubric, mode="guideline_induced")
                        for key, text in (("win", item["win_text"]), ("lose", item["lose_text"])):
                            s_al = align_response(tokenizer, q, text, include_eos=True)
                            t_al = align_response(tokenizer, t_user, text, include_eos=True)
                            s_ids = torch.tensor([s_al["full_ids"]], dtype=torch.long, device=device)
                            t_ids = torch.tensor([t_al["full_ids"]], dtype=torch.long, device=device)
                            r_logits = model(input_ids=s_ids, use_cache=False).logits[
                                0, s_al["logit_start"] : s_al["logit_end"]
                            ]
                            t_logits = model(input_ids=t_ids, use_cache=False).logits[
                                0, t_al["logit_start"] : t_al["logit_end"]
                            ]
                            if key == "win":
                                w_t, w_r, w_ids = t_logits, r_logits, s_al["response_ids"]
                            else:
                                l_t, l_r, l_ids = t_logits, r_logits, s_al["response_ids"]
                        m = teacher_advantage_margin(w_t, w_r, w_ids, l_t, l_r, l_ids)
                        margins.append(float(m))
            finally:
                if was_training:
                    model.train()
            ab_count = len(margins)
            ab_acc = sum(1 for m in margins if m > 0) / ab_count
            ab_margin = sum(margins) / ab_count

        # 4) Self-teacher rollout health check on up to 3 recent queries when concise/EOS matters
        probe_queries = [h["query"] for h in history_items[-3:] if h.get("query")]
        if wants_concise and probe_queries:
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": teacher_user(q, guideline=rubric, mode="guideline_induced")},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in probe_queries
            ]
            prev_side = getattr(tokenizer, "padding_side", "right")
            tokenizer.padding_side = "left"
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            was_training = model.training
            model.eval()
            try:
                encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                p_width = encoded["input_ids"].shape[1]
                with disable_lora(model):
                    gen = model.generate(
                        **encoded,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=96,
                        pad_token_id=pad_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                stops = 0
                lens: list[int] = []
                for seq in gen[:, p_width:]:
                    ids = seq.tolist()
                    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in ids:
                        stops += 1
                        lens.append(ids.index(tokenizer.eos_token_id))
                    else:
                        lens.append(len(ids))
                eos_rate = stops / len(probe_queries)
                mean_gen_len = sum(lens) / len(lens)
            finally:
                tokenizer.padding_side = prev_side
                if was_training:
                    model.train()

        # Combined scalar selection score
        total_score = coverage
        if ab_count > 0:
            total_score += ab_acc + 2.0 * max(-0.2, min(0.2, ab_margin))
        if wants_concise and probe_queries:
            total_score += 0.8 * eos_rate - 0.3 * (mean_gen_len / 96.0)
            if any(re.search(r"\b(?:3-4|three|four|under \d+|max|limit)\b", r, re.IGNORECASE) for r in rules):
                total_score += 0.15
        if len(rules) >= 3:
            total_score += 0.05

        return {
            "total_score": float(total_score),
            "coverage": float(coverage),
            "eos_rate": float(eos_rate),
            "mean_gen_len": float(mean_gen_len),
            "ab_acc": float(ab_acc),
            "ab_margin": float(ab_margin),
        }

    def compile_and_select(
        self,
        model,
        tokenizer,
        current_rubric: str,
        comments_batch: Sequence[str],
        *,
        required_rules: Sequence[str] = (),
        history_items: Sequence[dict[str, Any]] = (),
        embedder: LocalTextEmbedder | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        candidates = self.generate_candidates(model, tokenizer, current_rubric, comments_batch)
        if not candidates:
            return None, []
        if len(candidates) == 1 and not required_rules and not history_items:
            candidates[0]["score_details"] = {"total_score": 0.0}
            return candidates[0], candidates
        for cand in candidates:
            cand["score_details"] = self.score_candidate(
                model,
                tokenizer,
                cand,
                comments_batch=comments_batch,
                required_rules=required_rules,
                history_items=history_items,
                embedder=embedder,
            )
        best = max(candidates, key=lambda c: c["score_details"]["total_score"])
        return best, candidates


@dataclass
class UnifiedPreferenceMemory:
    """Unified preference memory implementing M1 (sliding), M2 (fixed_anchor), M3 (m3_shift), and M4 (dual_store)."""

    mode: str = "fixed_anchor"
    update_rounds: tuple[int, ...] = DEFAULT_M3_UPDATE_ROUNDS
    update_comment_counts: tuple[int, ...] | None = None
    max_rules: int = 4
    min_rules: int = 1
    max_tokens: int = 100
    max_comments_per_update: int = 20
    anchor_comments: int = 8
    factuality_guardrail: bool = True
    verified_m3: bool = False
    verified_k: int = 4

    # M3-Shift parameters
    shift_window: int = 6
    shift_threshold: int = 5
    anchor_start: int = 0
    recent_contradictions: list[bool] = field(default_factory=list)
    shift_events: list[int] = field(default_factory=list)

    # M4 Dual-Store parameters
    stm_capacity: int = 10
    ltm_capacity: int = 5
    ltm_promote_count: int = 3
    stm_merge_threshold: float = 0.78
    stm: list[dict[str, Any]] = field(default_factory=list)
    ltm: list[dict[str, Any]] = field(default_factory=list)
    next_item_id: int = 1
    ltm_dirty: bool = False
    eviction_events: list[dict[str, Any]] = field(default_factory=list)

    # Shared state
    current_rubric: str = ""
    pending_comments: list[str] = field(default_factory=list)
    all_comments: list[str] = field(default_factory=list)
    last_attempted_comment_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in MEMORY_MODE_CHOICES:
            raise ValueError(f"Unknown memory mode={self.mode!r}; expected one of {MEMORY_MODE_CHOICES}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "update_rounds": list(self.update_rounds),
            "update_comment_counts": list(self.update_comment_counts) if self.update_comment_counts is not None else None,
            "max_rules": int(self.max_rules),
            "min_rules": int(self.min_rules),
            "max_tokens": int(self.max_tokens),
            "max_comments_per_update": int(self.max_comments_per_update),
            "anchor_comments": int(self.anchor_comments),
            "factuality_guardrail": bool(self.factuality_guardrail),
            "verified_m3": bool(self.verified_m3),
            "verified_k": int(self.verified_k),
            "shift_window": int(self.shift_window),
            "shift_threshold": int(self.shift_threshold),
            "anchor_start": int(self.anchor_start),
            "recent_contradictions": list(self.recent_contradictions),
            "shift_events": list(self.shift_events),
            "stm_capacity": int(self.stm_capacity),
            "ltm_capacity": int(self.ltm_capacity),
            "ltm_promote_count": int(self.ltm_promote_count),
            "stm_merge_threshold": float(self.stm_merge_threshold),
            "stm": list(self.stm),
            "ltm": list(self.ltm),
            "next_item_id": int(self.next_item_id),
            "ltm_dirty": bool(self.ltm_dirty),
            "eviction_events": list(self.eviction_events),
            "current_rubric": self.current_rubric,
            "pending_comments": list(self.pending_comments),
            "all_comments": list(self.all_comments),
            "last_attempted_comment_count": int(self.last_attempted_comment_count),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UnifiedPreferenceMemory":
        raw_counts = payload.get("update_comment_counts")
        return cls(
            mode=str(payload.get("mode", "fixed_anchor")),
            update_rounds=tuple(int(x) for x in payload.get("update_rounds", DEFAULT_M3_UPDATE_ROUNDS)),
            update_comment_counts=tuple(int(x) for x in raw_counts) if raw_counts is not None else None,
            max_rules=int(payload.get("max_rules", 4)),
            min_rules=int(payload.get("min_rules", 1)),
            max_tokens=int(payload.get("max_tokens", 100)),
            max_comments_per_update=int(payload.get("max_comments_per_update", 20)),
            anchor_comments=int(payload.get("anchor_comments", 8)),
            factuality_guardrail=bool(payload.get("factuality_guardrail", True)),
            verified_m3=bool(payload.get("verified_m3", False)),
            verified_k=int(payload.get("verified_k", 4)),
            shift_window=int(payload.get("shift_window", 6)),
            shift_threshold=int(payload.get("shift_threshold", 4)),
            anchor_start=int(payload.get("anchor_start", 0)),
            recent_contradictions=list(payload.get("recent_contradictions", [])),
            shift_events=list(payload.get("shift_events", [])),
            stm_capacity=int(payload.get("stm_capacity", 10)),
            ltm_capacity=int(payload.get("ltm_capacity", 5)),
            ltm_promote_count=int(payload.get("ltm_promote_count", 3)),
            stm_merge_threshold=float(payload.get("stm_merge_threshold", 0.78)),
            stm=list(payload.get("stm", [])),
            ltm=list(payload.get("ltm", [])),
            next_item_id=int(payload.get("next_item_id", 1)),
            ltm_dirty=bool(payload.get("ltm_dirty", False)),
            eviction_events=list(payload.get("eviction_events", [])),
            current_rubric=str(payload.get("current_rubric", "")),
            pending_comments=list(payload.get("pending_comments", [])),
            all_comments=list(payload.get("all_comments", [])),
            last_attempted_comment_count=int(payload.get("last_attempted_comment_count", 0)),
            history=list(payload.get("history", [])),
        )

    def observe_round(
        self,
        round_idx: int,
        query: str,
        comment: str,
        model=None,
        tokenizer=None,
        *,
        embedder: LocalTextEmbedder | None = None,
        classifier_fn: Callable[[str, str], str] | None = None,
        extractor_fn: Callable[[str], list[str]] | None = None,
        ltm_contradict_fn: Callable[[str, Sequence[str]], int | None] | None = None,
    ) -> dict[str, Any]:
        """Ingest one round's critique and update STM/LTM or contradiction-shift state."""
        cleaned = (comment or "").strip()
        event: dict[str, Any] = {
            "round": int(round_idx),
            "shift_detected": False,
            "evicted_ltm": [],
            "promoted": [],
            "contradict_label": "align",
        }
        if not cleaned:
            return event

        self.pending_comments.append(cleaned)
        self.all_comments.append(cleaned)

        if self.mode == "m3_shift" and self.current_rubric:
            if classifier_fn is not None:
                verdict = classifier_fn(self.current_rubric, cleaned)
            elif model is not None and tokenizer is not None:
                verdict = classify_critique_contradiction(model, tokenizer, self.current_rubric, cleaned)
            else:
                verdict = "align"
            event["contradict_label"] = verdict
            self.recent_contradictions.append(verdict == "contradict")
            if len(self.recent_contradictions) > self.shift_window:
                self.recent_contradictions = self.recent_contradictions[-self.shift_window :]
            if sum(self.recent_contradictions) >= self.shift_threshold:
                self.anchor_start = max(0, len(self.all_comments) - self.shift_window)
                self.recent_contradictions.clear()
                self.shift_events.append(int(round_idx))
                event["shift_detected"] = True

        elif self.mode == "dual_store":
            if extractor_fn is not None:
                atoms = extractor_fn(cleaned)
            elif model is not None and tokenizer is not None:
                atoms = extract_atomic_preferences(model, tokenizer, cleaned)
            else:
                atoms = [cleaned[:150]]

            if atoms:
                if embedder is not None:
                    embs = embedder.encode(atoms)
                else:
                    embs = [[] for _ in atoms]

                for atom, emb in zip(atoms, embs):
                    self._ingest_atom_dual_store(
                        round_idx=round_idx,
                        query=query,
                        atom=atom,
                        emb=emb,
                        model=model,
                        tokenizer=tokenizer,
                        ltm_contradict_fn=ltm_contradict_fn,
                        event=event,
                    )

        return event

    def _ingest_atom_dual_store(
        self,
        *,
        round_idx: int,
        query: str,
        atom: str,
        emb: list[float],
        model,
        tokenizer,
        ltm_contradict_fn: Callable[[str, Sequence[str]], int | None] | None,
        event: dict[str, Any],
    ) -> None:
        # 1) Check LTM match first (reinforce existing long-term preference)
        best_ltm_idx, best_ltm_sim = self._best_match(atom, emb, self.ltm)
        if best_ltm_idx is not None and best_ltm_sim >= self.stm_merge_threshold:
            self.ltm[best_ltm_idx]["support_count"] += 1
            return

        # 2) Check STM match (aggregate across distinct queries)
        best_stm_idx, best_stm_sim = self._best_match(atom, emb, self.stm)
        if best_stm_idx is not None and best_stm_sim >= self.stm_merge_threshold:
            entry = self.stm[best_stm_idx]
            if query not in entry["queries"]:
                entry["queries"].append(query)
                entry["count"] += 1
            entry["last_round"] = int(round_idx)
            # Keep the slightly richer/newer phrasing if similar length
            if len(atom) <= 140:
                entry["text"] = atom
                if emb:
                    entry["embedding"] = emb
            target_idx = best_stm_idx
        else:
            new_entry = {
                "id": self.next_item_id,
                "text": atom,
                "count": 1,
                "queries": [query],
                "first_round": int(round_idx),
                "last_round": int(round_idx),
                "embedding": emb,
            }
            self.next_item_id += 1
            self.stm.append(new_entry)
            while len(self.stm) > self.stm_capacity:
                # Evict oldest item (FIFO by insertion/last_round)
                self.stm.pop(0)
            target_idx = len(self.stm) - 1

        # 3) Frequency-based promotion STM -> LTM with item-level contradiction eviction
        if self.stm[target_idx]["count"] >= self.ltm_promote_count:
            promoted = self.stm.pop(target_idx)
            ltm_texts = [item["text"] for item in self.ltm]
            if ltm_contradict_fn is not None:
                c_idx = ltm_contradict_fn(promoted["text"], ltm_texts)
            elif model is not None and tokenizer is not None:
                c_idx = check_rule_contradiction(model, tokenizer, promoted["text"], ltm_texts)
            else:
                c_idx = None

            if c_idx is not None and 0 <= c_idx < len(self.ltm):
                evicted_text = self.ltm[c_idx]["text"]
                event["evicted_ltm"].append(evicted_text)
                self.eviction_events.append(
                    {"round": int(round_idx), "evicted": evicted_text, "replaced_by": promoted["text"]}
                )
                self.ltm[c_idx] = {
                    "id": promoted["id"],
                    "text": promoted["text"],
                    "support_count": promoted["count"],
                    "promoted_round": int(round_idx),
                    "embedding": promoted["embedding"],
                }
            else:
                self.ltm.append(
                    {
                        "id": promoted["id"],
                        "text": promoted["text"],
                        "support_count": promoted["count"],
                        "promoted_round": int(round_idx),
                        "embedding": promoted["embedding"],
                    }
                )
                if len(self.ltm) > self.ltm_capacity:
                    # Drop lowest support_count (oldest on tie)
                    drop_idx = min(range(len(self.ltm)), key=lambda i: (self.ltm[i]["support_count"], i))
                    self.ltm.pop(drop_idx)

            event["promoted"].append(promoted["text"])
            self.ltm_dirty = True

    def _best_match(
        self, text: str, emb: list[float], pool: Sequence[dict[str, Any]]
    ) -> tuple[int | None, float]:
        if not pool:
            return None, 0.0
        best_idx = None
        best_sim = -1.0
        for idx, item in enumerate(pool):
            item_emb = item.get("embedding") or []
            if emb and item_emb:
                sim = cosine_sim(emb, item_emb)
            else:
                # Token Jaccard fallback for embedding-free unit tests
                wa = set(re.findall(r"[a-z]{2,}", text.lower()))
                wb = set(re.findall(r"[a-z]{2,}", item["text"].lower()))
                sim = (len(wa & wb) / len(wa | wb)) if (wa and wb) else 0.0
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_idx, best_sim

    def select_comment_batch(self) -> list[str]:
        limit = max(1, int(self.max_comments_per_update))
        if self.mode == "sliding":
            return list(self.all_comments[-limit:])
        if self.mode == "fixed_anchor":
            return _select_anchored_batch(self.all_comments, self.anchor_comments, limit)
        if self.mode == "m3_shift":
            active_slice = self.all_comments[self.anchor_start :]
            return _select_anchored_batch(active_slice, self.anchor_comments, limit)
        if self.mode == "dual_store":
            # Compile LTM core rules + top supporting STM rules so M3 keeps rich phrasing without topic noise
            ltm_lines = [f"[Core Preference x{item['support_count']}] {item['text']}" for item in self.ltm]
            if self.stm:
                top_stm = sorted(self.stm, key=lambda x: (-x["count"], -x["last_round"]))
                stm_budget = max(2, 6 - len(ltm_lines))
                for s in top_stm[:stm_budget]:
                    if s["count"] >= 2 or len(ltm_lines) < 3:
                        ltm_lines.append(f"[Supporting Preference x{s['count']}] {s['text']}")
            return ltm_lines if ltm_lines else list(self.all_comments[-limit:])
        return list(self.all_comments[-limit:])

    def should_update(self, round_idx: int, *, force: bool = False) -> bool:
        if force:
            return bool(self.pending_comments or self.ltm or self.stm)
        if self.mode == "dual_store" and self.ltm_dirty:
            return True
        if self.update_comment_counts is not None:
            total = len(self.all_comments)
            return (
                total in self.update_comment_counts
                and len(self.pending_comments) > 0
                and total > self.last_attempted_comment_count
            )
        return round_idx in self.update_rounds and len(self.pending_comments) > 0

    def maybe_update(
        self,
        round_idx: int,
        model,
        tokenizer,
        *,
        force: bool = False,
        history_items: Sequence[dict[str, Any]] = (),
        embedder: LocalTextEmbedder | None = None,
        max_new_tokens: int = 180,
    ) -> dict[str, Any] | None:
        if not self.should_update(round_idx, force=force):
            return None
        batch = self.select_comment_batch()
        if not batch:
            return None
        self.last_attempted_comment_count = len(self.all_comments)
        required_rules = [item["text"] for item in self.ltm] if self.mode == "dual_store" else []

        if self.verified_m3:
            compiler = VerifiedRubricCompiler(
                num_candidates=self.verified_k,
                max_rules=self.max_rules,
                min_rules=self.min_rules,
                max_tokens=self.max_tokens,
                factuality_guardrail=self.factuality_guardrail,
            )
            best, candidates = compiler.compile_and_select(
                model,
                tokenizer,
                self.current_rubric,
                batch,
                required_rules=required_rules,
                history_items=history_items,
                embedder=embedder,
            )
            accepted = best is not None
            if accepted and best is not None:
                self.current_rubric = best["rubric"]
                self.pending_comments.clear()
                self.ltm_dirty = False
            record = {
                "round": int(round_idx),
                "mode": self.mode,
                "verified_m3": True,
                "accepted": accepted,
                "reason": best["reason"] if best else "all_candidates_invalid",
                "num_candidates_valid": len(candidates),
                "num_comments_used": len(batch),
                "total_comments_seen": len(self.all_comments),
                "n_rules": best["n_rules"] if best else 0,
                "approx_tokens": best["approx_tokens"] if best else 0,
                "rubric": self.current_rubric,
                "ltm_count": len(self.ltm),
                "stm_count": len(self.stm),
                "anchor_start": self.anchor_start,
            }
            self.history.append(record)
            return record

        raw = generate_rubric_update(
            model,
            tokenizer,
            self.current_rubric,
            batch,
            max_new_tokens=max_new_tokens,
            factuality_guardrail=self.factuality_guardrail,
        )
        formatted, rules, reason = parse_and_validate_rubric(
            raw,
            tokenizer=tokenizer,
            min_rules=self.min_rules,
            max_rules=self.max_rules,
            max_tokens=self.max_tokens,
            reject_over_max_rules=True,
        )
        accepted = formatted is not None
        if accepted and formatted is not None:
            self.current_rubric = formatted
            self.pending_comments.clear()
            self.ltm_dirty = False
        elif self.mode == "dual_store" and self.ltm:
            # Direct deterministic fallback from LTM rules if LLM reformatting failed
            fallback_lines = [f"- {item['text']}" for item in self.ltm[: self.max_rules]]
            self.current_rubric = "\n".join(fallback_lines)
            self.pending_comments.clear()
            self.ltm_dirty = False
            accepted = True
            reason = "ltm_direct_fallback"
            rules = [item["text"] for item in self.ltm[: self.max_rules]]

        record = {
            "round": int(round_idx),
            "mode": self.mode,
            "verified_m3": False,
            "accepted": accepted,
            "reason": reason,
            "num_comments_used": len(batch),
            "total_comments_seen": len(self.all_comments),
            "n_rules": len(rules),
            "approx_tokens": _estimate_tokens(self.current_rubric, tokenizer) if self.current_rubric else 0,
            "rubric": self.current_rubric,
            "raw_output": raw,
            "ltm_count": len(self.ltm),
            "stm_count": len(self.stm),
            "anchor_start": self.anchor_start,
        }
        self.history.append(record)
        return record

    def save_history(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in self.history:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return target
