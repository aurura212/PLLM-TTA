"""Topic-agnostic preference memory backends for Pref-SDPO and M0 bake-off."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from pref_sdpo.evidence import filter_pairs
from pref_sdpo.datasets import normalized_edit_cost
from pref_sdpo.templates import apply_chat_template_safe, as_id_list, get_pad_token_id

DEFAULT_EMBEDDER_PATH = "/data/zhujiajun/LLM/Qwen3-Embedding-0.6B"
MEMORY_BACKENDS = (
    "evidence_dual_store",
    "anti_drift_m3_shift",
    "legacy_dual_store",
    "legacy_m3_shift",
)

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+(.*\S)\s*$")

_AXIS_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "length",
        "concise",
        re.compile(
            r"\b(?:concise|brief|short|succinct|compact|condense|trim|omit|cut|fewer|limit|"
            r"3-4|two to three|three to four|stop immediately|direct|no filler|avoid lengthy|unnecessary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "length",
        "verbose",
        re.compile(
            r"\b(?:verbose|detailed|thorough|comprehensive|elaborate|expand|in-depth|exhaustive|"
            r"longer|extensive|step-by-step details)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "formality",
        "formal",
        re.compile(
            r"\b(?:formal|professional|polished|objective|academic|respectful|courteous|"
            r"complete sentences|avoid slang|avoid contractions|business-like)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "formality",
        "casual",
        re.compile(
            r"\b(?:casual|informal|conversational|colloquial|chatty|relaxed|no closing|friendly slang)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "creativity",
        "creative",
        re.compile(
            r"\b(?:creative|imaginative|playful|metaphor|metaphors|novel|unconventional|original|"
            r"whimsical|vivid|storytelling|inventive|unexpected)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "creativity",
        "literal",
        re.compile(
            r"\b(?:strictly literal|plain factual|no metaphors|drop all metaphors|avoid metaphors|"
            r"strictly factual|literal facts)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "structure",
        "bullets",
        re.compile(r"\b(?:bullet|bullets|bulleted|numbered list|checklist|parallel structure|headings)\b", re.IGNORECASE),
    ),
    (
        "structure",
        "prose",
        re.compile(r"\b(?:continuous prose|narrative paragraph|no bullets|avoid lists)\b", re.IGNORECASE),
    ),
)

_OPPOSITE_POLARITY = {
    ("length", "concise"): ("length", "verbose"),
    ("length", "verbose"): ("length", "concise"),
    ("formality", "formal"): ("formality", "casual"),
    ("formality", "casual"): ("formality", "formal"),
    ("creativity", "creative"): ("creativity", "literal"),
    ("creativity", "literal"): ("creativity", "creative"),
    ("structure", "bullets"): ("structure", "prose"),
    ("structure", "prose"): ("structure", "bullets"),
}

_CONCISE_CUE_RE = re.compile(
    r"\b(?:concise|brief|succinct|compact|condense|3-4 sentences|trim filler)\b",
    re.IGNORECASE,
)
_FORMAL_CUE_RE = re.compile(
    r"\b(?:formal|professional|polished|respectful|complete sentences)\b",
    re.IGNORECASE,
)
_TOPIC_NOISE_RE = re.compile(
    r"\b(?:safety tips?|safety note|travel|hotel|workout|recipe|cooking|finance|stock|wardrobe|"
    r"voice-command|mindfulness|dice|episode)\b",
    re.IGNORECASE,
)
_RULE_EV_PREFIX_RE = re.compile(r"^(?:rule|preference|evidence|constraint)\s*:\s*", re.IGNORECASE)
_META_LEAK_RE = re.compile(
    r"(?:topic-specific nouns|topic-agnostic|strip all topic|focus on style,\s*structure,\s*tone|"
    r"style and structure over content|without specifying topic|eliminate all topic|never copy specific|"
    r"format each line|max \d+ words|<general style|concrete revision pattern|"
    r"ground every rule strictly|short behavioral cue observed)",
    re.IGNORECASE,
)

# Prompts
CRITIQUE_EXTRACT_SYSTEM = (
    "You extract 1 to 2 concise, topic-agnostic preference rules and behavioral evidence phrases from one user critique."
)
CRITIQUE_EXTRACT_USER = """Distill the user critique below into 1 or 2 general style, tone, structure, or length rules, each paired with a short behavioral evidence phrase separated by " || ".

Format (1 or 2 lines, each starting with "- "):
- <general style, tone, structure, or length rule> || <short behavioral cue observed in the critique>

Requirements:
- Ground every rule strictly in the user critique below; NEVER invent sentence counts, word counts, bullet-list formats, or style rules that are absent from the critique.
- Do NOT write labels like "Rule:" or "Evidence:", and do NOT repeat these instructions or placeholder brackets.
- Strip all domain/topic nouns (e.g., travel, food, hotel, workout, finance, coding).
- If the critique specifies multiple distinct axes (e.g., BOTH tone/register AND length/structure), output TWO separate lines (one per axis).

[User Critique]
{comment}"""

EDIT_EXTRACT_SYSTEM = (
    "You infer 1 to 2 topic-agnostic style, tone, structure, framing, or length rules from a user's edit pair."
)
EDIT_EXTRACT_USER = """Compare the Original Draft and User Revised Version below.
Identify 1 or 2 systematic stylistic changes actually present between them, separated by " || ".

Format (1 or 2 lines, each starting with "- "):
- <general style, tone, structure, framing, or length rule> || <concrete revision pattern observed between Original and Revised>

Requirements:
- Observe all systematic differences between Original and Revised, including tone/register, framing (such as greetings, closings, or calls to action when present), structure/formatting, perspective, and length.
- Ground every rule strictly in the observed edits; NEVER invent formatting, structural, framing, sentence-count, or tone rules that contradict or are absent from the User Revised Version.
- Do NOT write labels like "Rule:" or "Evidence:", and do NOT repeat these instructions, placeholder brackets, or any names, places, organizations, or examples from the article/notes.

[Original Draft]
{original}

[User Revised Version]
{edited}"""

REWRITE_SINGLE_SYSTEM = (
    "You rewrite a single user feedback into one topic-agnostic behavioral constraint sentence."
)
REWRITE_SINGLE_USER = """Rewrite the user feedback below into ONE concise, complete, 100% topic-agnostic behavioral constraint sentence (max 26 words).
Rules:
- Remove all specific topic nouns (e.g., travel, recipes, hotels, safety tips, workouts, coding, wardrobe).
- Preserve all actionable tone, framing, formatting, length, and stopping cues explicitly stated in the feedback without inventing unsupported constraints.
- Output ONLY the single rewritten sentence.

[Feedback]
{feedback}"""

REWRITE_EDIT_USER = """Summarize the user's systematic revision preference between Original and Revised below into ONE concise, topic-agnostic behavioral constraint sentence (max 26 words).
Output ONLY the single sentence with zero topic nouns.

[Original]
{original}

[Revised]
{edited}"""

LEGACY_ATOMIC_SYSTEM = (
    "You extract 1 to 2 short, topic-agnostic preference rules from a single user critique."
)
LEGACY_ATOMIC_USER = """Distill the user feedback below into 1 or 2 short, general style/structure/tone rules.
Rules:
- Each line must start with "- " and be under 15 words.
- Must be 100% topic-agnostic: remove any concrete topic nouns (e.g., travel, food, hotel, workout, coding, finance).
- Output ONLY the bullet lines.

[User Feedback]
{comment}"""

CONTRADICT_SYSTEM = (
    "You judge whether a new user feedback directly reverses an existing preference profile."
)
CONTRADICT_USER = """Decide if the new user constraint DIRECTLY REVERSES a core rule in the current profile.

Examples:
- Profile: "Use imaginative metaphors." | Constraint: "Ground creative ideas in practical steps." -> ALIGN
- Profile: "Use formal professional tone." | Constraint: "Keep answers brief and omit filler." -> ALIGN
- Profile: "Provide detailed, thorough explanations." | Constraint: "Keep answers brief and omit details." -> CONTRADICT
- Profile: "Use playful metaphors and stories." | Constraint: "Avoid all metaphors and state literal facts." -> CONTRADICT

[Current Profile]
{current_profile}

[New Constraint]
{comment}

Reply with strictly one word: CONTRADICT or ALIGN."""

LTM_CONTRADICT_SYSTEM = (
    "You check whether a newly promoted preference rule strictly contradicts any existing long-term rule."
)
LTM_CONTRADICT_USER = """Decide if the new candidate rule is STRICTLY MUTUALLY EXCLUSIVE with any existing long-term rule.

Examples:
- Existing: "1. Use formal professional tone." | New: "Keep answers brief and concise." -> NONE
- Existing: "1. Provide verbose detailed explanations." | New: "Keep answers brief and concise." -> REPLACE 1
- Existing: "1. Use playful metaphors." | New: "Avoid metaphors; write strictly literal facts." -> REPLACE 1

[Existing Long-Term Rules]
{ltm_block}

[New Candidate Rule]
{candidate_rule}

Only if strictly mutually exclusive with rule k, reply: REPLACE k
Otherwise reply strictly: NONE"""


_CONTRAST_NEG_CLAUSE_RE = re.compile(
    r"\b(?:instead of|rather than|as opposed to)\b[^.,;:\n]*",
    re.IGNORECASE,
)
_DIRECT_POS_NEG_RE = re.compile(
    r"\b(?:not|never|no|avoid|avoiding|without|don't|do not|skip|omit|less)\s+"
    r"(?:too\s+|overly\s+|being\s+|using\s+|use\s+|writing\s+|write\s+|any\s+)?"
    r"(?:concise|brief|short|succinct|compact|verbose|detailed|formal|casual|creative|playful|"
    r"bullet|bullets|bulleted|numbered\s+list|lists?)\b",
    re.IGNORECASE,
)
_NEGATIVE_POLARITY_DIMS = frozenset(
    {("creativity", "literal"), ("structure", "prose"), ("formality", "casual")}
)


def _strip_contrast_negations(text: str) -> str:
    """Remove contrast/negation clauses so negated examples do not trigger positive cues."""
    cleaned = _CONTRAST_NEG_CLAUSE_RE.sub(" ", str(text or ""))
    cleaned = _DIRECT_POS_NEG_RE.sub(" ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def infer_dimension_and_polarity(text: str) -> tuple[str, str]:
    """Return primary (axis, polarity) for a rule or feedback text, or ('other', 'neutral')."""
    matches = infer_all_dimensions(text)
    return matches[0] if matches else ("other", "neutral")


def infer_all_dimensions(text: str) -> list[tuple[str, str]]:
    """Return all detected unique (axis, polarity) pairs in a text."""
    clean = str(text or "")
    pos_clean = _strip_contrast_negations(clean)
    found: list[tuple[str, str]] = []
    for axis, pol, pattern in _AXIS_PATTERNS:
        target = clean if (axis, pol) in _NEGATIVE_POLARITY_DIMS else pos_clean
        if pattern.search(target) and (axis, pol) not in found:
            found.append((axis, pol))
    return found


def infer_rule_axes(rule: str, evidence: str = "") -> list[tuple[str, str]]:
    """Infer preference axes from rule first, falling back to evidence only if rule has no known axis."""
    rule_axes = infer_all_dimensions(rule)
    if rule_axes:
        return rule_axes
    return infer_all_dimensions(evidence)


def are_opposite_polarities(a: tuple[str, str], b: tuple[str, str]) -> bool:
    return _OPPOSITE_POLARITY.get(a) == b


_PROPER_NAME_RE = re.compile(r"\b(?:[A-Z][a-z]{2,}(?:[ -][A-Z][a-z]{2,})+|[A-Z]{3,})\b")
_MID_SENT_CAP_RE = re.compile(r"(?<=[a-z,;:]\s)([A-Z][a-z]{3,})\b")
_GENERIC_CAP_TERMS = frozenset(
    {
        "FAQ", "CTA", "TLDR", "HTML", "JSON", "SQL", "CSV", "PDF", "API", "URL",
        "CEO", "USA", "EOS", "English", "User", "Original", "Revised", "Draft",
        "Summary", "Email", "Article", "Notes", "Version", "List", "Bullet",
    }
)


def _extract_source_proper_names(source_text: str) -> list[str]:
    src = str(source_text or "")
    names: list[str] = []
    seen: set[str] = set()
    for m in _PROPER_NAME_RE.findall(src) + _MID_SENT_CAP_RE.findall(src):
        if m in _GENERIC_CAP_TERMS or len(m) < 3:
            continue
        low = m.lower()
        if low not in seen:
            seen.add(low)
            names.append(m)
    return names


def strip_source_proper_names(text: str, source_text: str) -> str:
    """Remove source-specific proper nouns/acronyms and parenthetical examples citing them."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    names = _extract_source_proper_names(source_text)
    if not names:
        return cleaned

    def _has_name(chunk: str) -> bool:
        for name in names:
            flags = 0 if name.isupper() else re.IGNORECASE
            if re.search(rf"\b{re.escape(name)}\b", chunk, flags):
                return True
        return False

    # Drop parenthetical examples that cite a source proper name
    cleaned = re.sub(r"\([^)]*\)", lambda m: "" if _has_name(m.group(0)) else m.group(0), cleaned)
    for name in names:
        flags = 0 if name.isupper() else re.IGNORECASE
        cleaned = re.sub(rf"\b{re.escape(name)}\b", "", cleaned, flags=flags)
    cleaned = re.sub(r"\b(?:such as|like|including|mentioning|e\.g\.)\s*(?=[,.;]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-")
    return cleaned


def sanitize_topic_noise(text: str) -> str:
    cleaned = _TOPIC_NOISE_RE.sub("", str(text or ""))
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-")


class LocalTextEmbedder:
    """Lazy-loaded local Qwen3-Embedding-0.6B encoder (0 API, last-token pooling + L2 norm)."""

    def __init__(self, model_path: str = DEFAULT_EMBEDDER_PATH, device: str = "cpu") -> None:
        self.model_path = model_path
        self.device = device
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from pref_sdpo.gpu_guard import require_gpu_guard
        require_gpu_guard(self.device,locked=True)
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
            emb = outputs.last_hidden_state[:, -1, :].float()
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
def local_frozen_chat(
    model,
    tokenizer,
    model_family: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_new_tokens: int = 96,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> str:
    """Run local frozen base generation with LoRA disabled if present."""
    from pref_sdpo.lora import disable_lora

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_str = apply_chat_template_safe(
        tokenizer, model_family, messages, tokenize=False, add_generation_prompt=True
    )
    device = next(model.parameters()).device
    prompt_ids = as_id_list(tokenizer.encode(prompt_str, add_special_tokens=False))
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    pad_id = get_pad_token_id(tokenizer)

    was_training = model.training
    model.eval()
    try:
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs.update({"do_sample": False, "num_beams": 1})
        with disable_lora(model):
            out = model.generate(**gen_kwargs)
    finally:
        if was_training:
            model.train()
    return tokenizer.decode(out[0, len(prompt_ids) :], skip_special_tokens=True).strip()


def _clean_extracted_clause(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).replace("**", "").strip()
    while True:
        new_s = _RULE_EV_PREFIX_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    s = s.strip(" \t\"'`")
    return sanitize_topic_noise(s)


def _parse_rule_evidence_lines(raw: str, fallback_text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw_line in str(raw or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _BULLET_LINE_RE.match(line)
        body = m.group(1).replace("**", "").strip() if m else line

        # Handle split "Evidence: ..." continuation lines without "||"
        if "||" not in body and re.match(r"^evidence\s*:\s*", body, re.IGNORECASE):
            ev_cont = _clean_extracted_clause(body)
            if pairs and ev_cont and not _META_LEAK_RE.search(ev_cont):
                prev_rule, prev_ev = pairs[-1]
                merged_ev = f"{prev_ev}; {ev_cont}" if (prev_ev and prev_ev != prev_rule) else ev_cont
                pairs[-1] = (prev_rule, merged_ev[:180])
            continue

        if not m and "||" not in body:
            continue

        if "||" in body:
            rule_part, ev_part = body.split("||", 1)
            ev_part = ev_part.split("||", 1)[0]
        else:
            rule_part, ev_part = body, body

        rule = _clean_extracted_clause(rule_part)
        evidence = _clean_extracted_clause(ev_part)
        if not rule or len(rule) < 8 or _META_LEAK_RE.search(rule):
            continue
        if _META_LEAK_RE.search(evidence):
            evidence = rule
        pairs.append((rule[:140], (evidence or rule)[:180]))
        if len(pairs) >= 2:
            break

    if not pairs and fallback_text:
        clean = sanitize_topic_noise(re.sub(r"\s+", " ", fallback_text))
        if clean and not _META_LEAK_RE.search(clean):
            pairs.append((clean[:120], clean[:160]))
    return pairs


def _parse_legacy_bullets(raw: str, fallback_text: str) -> list[str]:
    rules: list[str] = []
    for line in str(raw or "").splitlines():
        m = _BULLET_LINE_RE.match(line.strip())
        if not m:
            continue
        r = re.sub(r"\s+", " ", m.group(1)).replace("**", "").strip()
        if 8 <= len(r) <= 160:
            rules.append(r)
        if len(rules) >= 2:
            break
    if not rules and fallback_text:
        rules.append(re.sub(r"\s+", " ", fallback_text)[:150].strip())
    return rules


def _evidence_specificity_score(text: str) -> int:
    score = 0
    if re.search(r"\b(?:3-4|2-3|3-5|two|three|four|sentence|sentences|word|words)\b", text, re.I):
        score += 3
    if re.search(r"\b(?:stop|immediately|omit|bullet|numbered|formal|polished|complete|metaphor)\b", text, re.I):
        score += 2
    return score


def _jaccard_sim(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z]{2,}", a.lower()))
    wb = set(re.findall(r"[a-z]{2,}", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


@dataclass
class PreferenceMemory:
    """Unified topic-agnostic preference memory supporting Opt-A, Opt-B, and Legacy controls."""

    backend: str = "evidence_dual_store"
    stm_capacity: int = 10
    ltm_capacity: int = 5
    ltm_promote_count: int = 3
    stm_merge_threshold: float = 0.78
    same_dim_merge_threshold: float = 0.52
    anchor_comments: int = 8
    max_comments_per_update: int = 20
    # Legacy M3-Shift params
    legacy_shift_window: int = 6
    legacy_shift_threshold: int = 5
    # Option B Anti-Drift M3-Shift params
    consec_shift_threshold: int = 4
    anchor_align_guard: float = 0.72

    # Mutable state
    current_rubric: str = ""
    stm: list[dict[str, Any]] = field(default_factory=list)
    ltm: list[dict[str, Any]] = field(default_factory=list)
    next_item_id: int = 1
    ltm_dirty: bool = False
    eviction_events: list[dict[str, Any]] = field(default_factory=list)

    # Shift-window state (Opt-B / Legacy M3-Shift)
    all_comments: list[str] = field(default_factory=list)
    rewritten_entries: list[dict[str, Any]] = field(default_factory=list)
    anchor_start: int = 0
    recent_contradictions: list[bool] = field(default_factory=list)
    consec_contradictions: int = 0
    shift_events: list[int] = field(default_factory=list)

    evidence_guard: bool = False
    evidence_support: dict = field(default_factory=dict)
    strict_semantics: bool = False
    semantic_sources: list = field(default_factory=list)

    # Shared bookkeeping
    pending_count: int = 0
    positive_accepts: int = 0
    compile_history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.backend not in MEMORY_BACKENDS:
            raise ValueError(f"Unknown memory backend={self.backend!r}; expected {MEMORY_BACKENDS}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "evidence_guard": self.evidence_guard,
            "evidence_support": self.evidence_support,
            "strict_semantics": self.strict_semantics,
            "semantic_sources": self.semantic_sources,
            "stm_capacity": int(self.stm_capacity),
            "ltm_capacity": int(self.ltm_capacity),
            "ltm_promote_count": int(self.ltm_promote_count),
            "stm_merge_threshold": float(self.stm_merge_threshold),
            "same_dim_merge_threshold": float(self.same_dim_merge_threshold),
            "anchor_comments": int(self.anchor_comments),
            "max_comments_per_update": int(self.max_comments_per_update),
            "legacy_shift_window": int(self.legacy_shift_window),
            "legacy_shift_threshold": int(self.legacy_shift_threshold),
            "consec_shift_threshold": int(self.consec_shift_threshold),
            "anchor_align_guard": float(self.anchor_align_guard),
            "current_rubric": self.current_rubric,
            "stm": list(self.stm),
            "ltm": list(self.ltm),
            "next_item_id": int(self.next_item_id),
            "ltm_dirty": bool(self.ltm_dirty),
            "eviction_events": list(self.eviction_events),
            "all_comments": list(self.all_comments),
            "rewritten_entries": list(self.rewritten_entries),
            "anchor_start": int(self.anchor_start),
            "recent_contradictions": list(self.recent_contradictions),
            "consec_contradictions": int(self.consec_contradictions),
            "shift_events": list(self.shift_events),
            "pending_count": int(self.pending_count),
            "positive_accepts": int(self.positive_accepts),
            "compile_history": list(self.compile_history),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PreferenceMemory":
        return cls(**payload)

    def ingest_feedback(
        self,
        round_idx: int,
        query: str,
        feedback: Any,
        *,
        feedback_type: str = "critique",
        student_answer: str = "",
        model=None,
        tokenizer=None,
        model_family: str = "qwen2",
        embedder: LocalTextEmbedder | None = None,
        extractor_fn: Callable[[str, str], list[tuple[str, str]]] | None = None,
        rewrite_fn: Callable[[str, str], str] | None = None,
        classifier_fn: Callable[[str, str], str] | None = None,
        ltm_contradict_fn: Callable[[str, Sequence[str]], int | None] | None = None,
    ) -> dict[str, Any]:
        """Ingest one round of feedback ('critique' or 'edit_pair') and update memory state."""
        event: dict[str, Any] = {
            "round": int(round_idx),
            "feedback_type": feedback_type,
            "skipped_accept": False,
            "shift_detected": False,
            "promoted": [],
            "consolidated_ltm": [],
            "evicted_ltm": [],
            "contradict_label": "align",
        }

        orig_text = ""
        edit_text = ""
        comment_text = ""

        if feedback_type == "edit_pair":
            if isinstance(feedback, dict):
                accepted = bool(feedback.get("accepted", False))
                orig_text = str(feedback.get("original", ""))
                edit_text = str(feedback.get("edited", ""))
            elif isinstance(feedback, (tuple, list)) and len(feedback) >= 2:
                orig_text, edit_text = str(feedback[0]), str(feedback[1])
                accepted = orig_text.strip() == edit_text.strip()
            else:
                raise ValueError("edit_pair feedback must be dict or (original, edited) tuple")

            if accepted or normalized_edit_cost(orig_text, edit_text) <= 5.0:
                self.positive_accepts += 1
                for item in self.ltm:
                    item["support_count"] = int(item.get("support_count", 1)) + 1
                event["skipped_accept"] = True
                return event
            comment_text = f"Edit revision changed draft style/structure: {edit_text[:220]}"
        elif feedback_type == "critique":
            orig_text = student_answer if self.evidence_guard else ""
            comment_text = str(feedback or "").strip()
            if not comment_text:
                return event
        else:
            raise ValueError(f"Unknown feedback_type={feedback_type!r}")

        if self.strict_semantics:
            from pref_sdpo.semantics import active, observe
            if feedback_type != "critique" or self.backend != "evidence_dual_store":
                raise ValueError("Strict feedback requires raw critique evidence")
            before = {str(f) for r in active(self.semantic_sources) for f in r["facts"]}
            observe(self, event, query, orig_text, comment_text)
            after = {str(f) for r in active(self.semantic_sources) for f in r["facts"]}
            if before != after:
                self.ltm_dirty = True
        self.pending_count += 1

        if self.backend in ("evidence_dual_store", "legacy_dual_store"):
            self._ingest_dual_store(
                round_idx=round_idx,
                query=query,
                feedback_type=feedback_type,
                comment_text=comment_text,
                orig_text=orig_text,
                edit_text=edit_text,
                model=model,
                tokenizer=tokenizer,
                model_family=model_family,
                embedder=embedder,
                extractor_fn=extractor_fn,
                ltm_contradict_fn=ltm_contradict_fn,
                event=event,
            )
        else:
            self._ingest_shift_window(
                round_idx=round_idx,
                feedback_type=feedback_type,
                comment_text=comment_text,
                orig_text=orig_text,
                edit_text=edit_text,
                model=model,
                tokenizer=tokenizer,
                model_family=model_family,
                embedder=embedder,
                rewrite_fn=rewrite_fn,
                classifier_fn=classifier_fn,
                event=event,
            )

        return event

    def _ingest_dual_store(
        self,
        *,
        round_idx: int,
        query: str,
        feedback_type: str,
        comment_text: str,
        orig_text: str,
        edit_text: str,
        model,
        tokenizer,
        model_family: str,
        embedder: LocalTextEmbedder | None,
        extractor_fn: Callable[[str, str], list[tuple[str, str]]] | None,
        ltm_contradict_fn: Callable[[str, Sequence[str]], int | None] | None,
        event: dict[str, Any],
    ) -> None:
        is_opt_a = self.backend == "evidence_dual_store"
        if extractor_fn is not None:
            raw_pairs = extractor_fn(comment_text, feedback_type)
        elif model is not None and tokenizer is not None:
            if is_opt_a:
                if feedback_type == "edit_pair":
                    user_p = EDIT_EXTRACT_USER.format(original=orig_text[:700], edited=edit_text[:700])
                    raw = local_frozen_chat(
                        model, tokenizer, model_family, EDIT_EXTRACT_SYSTEM, user_p, max_new_tokens=72
                    )
                else:
                    user_p = CRITIQUE_EXTRACT_USER.format(comment=comment_text)
                    raw = local_frozen_chat(
                        model, tokenizer, model_family, CRITIQUE_EXTRACT_SYSTEM, user_p, max_new_tokens=72
                    )
                fallback = "" if feedback_type == "edit_pair" else comment_text
                raw_pairs = _parse_rule_evidence_lines(raw, fallback)
                if raw_pairs:
                    src_blob = "\n".join(x for x in (query, orig_text, edit_text) if x)
                    src_names = _extract_source_proper_names(src_blob)
                    sanitized_pairs: list[tuple[str, str]] = []
                    for r_txt, ev_txt in raw_pairs:
                        r_clean = strip_source_proper_names(r_txt, src_blob)
                        ev_clean = strip_source_proper_names(ev_txt, src_blob)
                        if len(r_clean) < 10:
                            continue
                        if any(
                            re.search(rf"\b{re.escape(n)}\b", f"{r_clean} {ev_clean}", 0 if n.isupper() else re.IGNORECASE)
                            for n in src_names
                        ):
                            continue
                        sanitized_pairs.append((r_clean, ev_clean))
                    raw_pairs = sanitized_pairs
            else:
                src = comment_text if feedback_type == "critique" else f"Revise draft from '{orig_text[:200]}' to '{edit_text[:200]}'"
                raw = local_frozen_chat(
                    model,
                    tokenizer,
                    model_family,
                    LEGACY_ATOMIC_SYSTEM,
                    LEGACY_ATOMIC_USER.format(comment=src),
                    max_new_tokens=64,
                )
                raw_pairs = [(r, "") for r in _parse_legacy_bullets(raw, src)]
        else:
            clean = sanitize_topic_noise(comment_text) if is_opt_a else comment_text
            raw_pairs = [(clean[:120], clean[:160] if is_opt_a else "")]

        if self.strict_semantics:
            from pref_sdpo.semantics import active, validate, clean_feedback
            sources = active(self.semantic_sources)
            audit = event["semantic_audit"] = []
            # Keep topic and quoted-example checks. Structured checks replace
            # the legacy number + next-word heuristic.
            from pref_sdpo.evidence import content_pairs, QUOTE, GLOBAL
            local = content_pairs(query) | (content_pairs(orig_text) - content_pairs(clean_feedback(comment_text)))
            raw_pairs = [(r, ev) for r, ev in raw_pairs if not QUOTE.search(r)
                         and (GLOBAL.search(comment_text) or not content_pairs(r+" "+ev) & local)
                         and validate(r+" "+ev, sources, "extraction", audit, complete=False)]
        elif self.evidence_guard and is_opt_a:
            raw_pairs, event["evidence_audit"] = filter_pairs(
                raw_pairs, query, orig_text, edit_text or comment_text, self.evidence_support,
                infer_all_dimensions)
        if feedback_type == "edit_pair":
            event["extracted_pairs"] = raw_pairs
        if not raw_pairs:
            return
        self.all_comments.extend(r for r, _ in raw_pairs)

        rule_texts = [r for r, _ in raw_pairs]
        embs = embedder.encode(rule_texts) if embedder is not None else [[] for _ in rule_texts]

        for (rule, evidence), emb in zip(raw_pairs, embs):
            axes = infer_rule_axes(rule, evidence)
            if not is_opt_a:
                axes = axes[:1]
            dim_pol = axes[0] if axes else ("other", "neutral")

            # 1) Opt-A multi-axis protection: credit every covered LTM axis and only forward uncovered axes
            if is_opt_a and len(axes) >= 2 and self.ltm:
                uncovered_axes: list[tuple[str, str]] = []
                credited_slots: set[int] = set()
                for ax in axes:
                    ltm_idx = None
                    ltm_reason = ""
                    for idx, item in enumerate(self.ltm):
                        if ax in self._slot_axes(item):
                            ltm_idx = idx
                            ltm_reason = "axis_covered"
                            break
                    if ltm_idx is not None:
                        if ltm_idx not in credited_slots:
                            slot = self.ltm[ltm_idx]
                            slot["support_count"] = int(slot.get("support_count", 1)) + 1
                            if evidence:
                                self._attach_evidence(slot, evidence)
                            event["consolidated_ltm"].append(
                                {"slot_id": slot["id"], "reason": ltm_reason, "rule": rule}
                            )
                            credited_slots.add(ltm_idx)
                    else:
                        uncovered_axes.append(ax)
                if not uncovered_axes:
                    continue
                eff_axes = uncovered_axes
                eff_dim = eff_axes[0]
            else:
                eff_axes = axes
                eff_dim = dim_pol
                # 1b) Single-axis or legacy LTM match
                ltm_idx, ltm_reason = self._match_ltm_slot(
                    rule, emb, eff_dim, allow_same_dim=is_opt_a, axes=eff_axes
                )
                if ltm_idx is not None:
                    slot = self.ltm[ltm_idx]
                    slot["support_count"] = int(slot.get("support_count", 1)) + 1
                    if is_opt_a and evidence:
                        self._attach_evidence(slot, evidence)
                    event["consolidated_ltm"].append({"slot_id": slot["id"], "reason": ltm_reason, "rule": rule})
                    continue

            # 2) Check STM match
            stm_idx = self._match_stm_slot(rule, emb, eff_dim, allow_same_dim=is_opt_a, axes=eff_axes)
            if stm_idx is not None:
                entry = self.stm[stm_idx]
                if query not in entry["queries"]:
                    entry["queries"].append(query)
                    entry["count"] += 1
                entry["last_round"] = int(round_idx)
                if is_opt_a and evidence:
                    self._attach_evidence(entry, evidence)
                if len(rule) <= 140 and (not is_opt_a or _evidence_specificity_score(rule) >= _evidence_specificity_score(entry["text"])):
                    entry["text"] = rule
                    entry["dim_pol"] = list(eff_dim)
                    entry["axes"] = [list(a) for a in eff_axes]
                    if emb:
                        entry["embedding"] = emb
                target_idx = stm_idx
            else:
                new_entry = {
                    "id": self.next_item_id,
                    "text": rule,
                    "evidence_phrases": [evidence] if (is_opt_a and evidence) else [],
                    "dim_pol": list(eff_dim),
                    "axes": [list(a) for a in eff_axes],
                    "count": 1,
                    "queries": [query],
                    "first_round": int(round_idx),
                    "last_round": int(round_idx),
                    "embedding": emb,
                }
                self.next_item_id += 1
                self.stm.append(new_entry)
                while len(self.stm) > self.stm_capacity:
                    self.stm.pop(0)
                target_idx = len(self.stm) - 1

            # 3) Promotion STM -> LTM
            if self.stm[target_idx]["count"] >= self.ltm_promote_count:
                promoted = self.stm.pop(target_idx)
                if self.strict_semantics and not validate(promoted["text"], sources, "promotion", audit, complete=False):
                    continue
                self._promote_to_ltm(
                    promoted=promoted,
                    round_idx=round_idx,
                    is_opt_a=is_opt_a,
                    model=model,
                    tokenizer=tokenizer,
                    model_family=model_family,
                    ltm_contradict_fn=ltm_contradict_fn,
                    event=event,
                )

    def _attach_evidence(self, slot: dict[str, Any], evidence: str) -> None:
        ev = str(evidence or "").strip()
        if not ev:
            return
        existing = list(slot.get("evidence_phrases") or [])
        if any(_jaccard_sim(ev, ex) >= 0.80 for ex in existing):
            return
        existing.append(ev)
        existing.sort(key=lambda s: (_evidence_specificity_score(s), len(s)), reverse=True)
        slot["evidence_phrases"] = existing[:2]

    @staticmethod
    def _slot_axes(item: dict[str, Any]) -> list[tuple[str, str]]:
        raw_axes = item.get("axes")
        if raw_axes:
            return [tuple(a) for a in raw_axes]
        inferred = infer_rule_axes(item.get("text", ""))
        if inferred:
            return inferred
        dp = item.get("dim_pol")
        if dp and dp[0] != "other":
            return [tuple(dp)]
        return []

    def _match_ltm_slot(
        self,
        rule: str,
        emb: list[float],
        dim_pol: tuple[str, str],
        *,
        allow_same_dim: bool,
        axes: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[int | None, str]:
        best_cos_idx = None
        best_cos = -1.0
        best_dim_idx = None
        best_dim_score = -1.0
        cur_axes = list(axes) if axes is not None else ([dim_pol] if dim_pol[0] != "other" else [])

        for idx, item in enumerate(self.ltm):
            item_axes = self._slot_axes(item)
            item_dim = item_axes[0] if item_axes else tuple(item.get("dim_pol") or infer_dimension_and_polarity(item["text"]))
            if any(are_opposite_polarities(a, ia) for a in (cur_axes or [dim_pol]) for ia in (item_axes or [item_dim])):
                continue
            item_emb = item.get("embedding") or []
            sim = cosine_sim(emb, item_emb) if (emb and item_emb) else _jaccard_sim(rule, item["text"])
            if sim >= self.stm_merge_threshold:
                if not allow_same_dim or not cur_axes or not item_axes or set(cur_axes) == set(item_axes):
                    if sim > best_cos:
                        best_cos = sim
                        best_cos_idx = idx
            if allow_same_dim and cur_axes and item_axes and set(cur_axes) == set(item_axes):
                if sim > best_dim_score:
                    best_dim_score = sim
                    best_dim_idx = idx

        if best_cos_idx is not None and best_cos >= self.stm_merge_threshold:
            return best_cos_idx, "cosine_merge"
        if allow_same_dim and best_dim_idx is not None:
            return best_dim_idx, "same_dim_consolidate"
        return None, ""

    def _match_stm_slot(
        self,
        rule: str,
        emb: list[float],
        dim_pol: tuple[str, str],
        *,
        allow_same_dim: bool,
        axes: Sequence[tuple[str, str]] | None = None,
    ) -> int | None:
        best_idx = None
        best_sim = -1.0
        cur_axes = list(axes) if axes is not None else ([dim_pol] if dim_pol[0] != "other" else [])

        for idx, item in enumerate(self.stm):
            item_axes = self._slot_axes(item)
            item_dim = item_axes[0] if item_axes else tuple(item.get("dim_pol") or infer_dimension_and_polarity(item["text"]))
            if any(are_opposite_polarities(a, ia) for a in (cur_axes or [dim_pol]) for ia in (item_axes or [item_dim])):
                continue
            item_emb = item.get("embedding") or []
            sim = cosine_sim(emb, item_emb) if (emb and item_emb) else _jaccard_sim(rule, item["text"])
            same_axes = bool(cur_axes and item_axes and set(cur_axes) == set(item_axes))
            if sim >= self.stm_merge_threshold and (not allow_same_dim or not cur_axes or not item_axes or same_axes) and sim > best_sim:
                best_sim = sim
                best_idx = idx
            elif (
                allow_same_dim
                and same_axes
                and (sim >= self.same_dim_merge_threshold or not emb or not item_emb)
                and sim > best_sim
            ):
                best_sim = sim
                best_idx = idx
        return best_idx

    def _promote_to_ltm(
        self,
        *,
        promoted: dict[str, Any],
        round_idx: int,
        is_opt_a: bool,
        model,
        tokenizer,
        model_family: str,
        ltm_contradict_fn: Callable[[str, Sequence[str]], int | None] | None,
        event: dict[str, Any],
    ) -> None:
        p_axes = self._slot_axes(promoted)
        p_dim = tuple(promoted.get("dim_pol") or (p_axes[0] if p_axes else ("other", "neutral")))
        c_idx: int | None = None

        # Deterministic opposite-polarity check across all active axes first
        for idx, item in enumerate(self.ltm):
            i_axes = self._slot_axes(item)
            i_dim = tuple(item.get("dim_pol") or (i_axes[0] if i_axes else ("other", "neutral")))
            p_check = p_axes or [p_dim]
            i_check = i_axes or [i_dim]
            has_opp = any(are_opposite_polarities(pa, ia) for pa in p_check for ia in i_check)
            if not has_opp:
                continue
            if is_opt_a and i_axes:
                # Never evict an LTM slot that holds an uncontradicted orthogonal axis
                uncontradicted_orth = [
                    ia for ia in i_axes if not any(are_opposite_polarities(pa, ia) for pa in p_check)
                ]
                if uncontradicted_orth:
                    continue
            c_idx = idx
            break

        if c_idx is None and self.ltm:
            ltm_texts = [item["text"] for item in self.ltm]
            if ltm_contradict_fn is not None:
                c_idx = ltm_contradict_fn(promoted["text"], ltm_texts)
            elif model is not None and tokenizer is not None:
                ltm_block = "\n".join(f"{i}. {t}" for i, t in enumerate(ltm_texts, start=1))
                raw = local_frozen_chat(
                    model,
                    tokenizer,
                    model_family,
                    LTM_CONTRADICT_SYSTEM,
                    LTM_CONTRADICT_USER.format(ltm_block=ltm_block, candidate_rule=promoted["text"]),
                    max_new_tokens=16,
                )
                m = re.search(r"REPLACE\s+(\d+)", raw, re.IGNORECASE)
                if m:
                    cand = int(m.group(1)) - 1
                    if 0 <= cand < len(self.ltm):
                        # Option A orthogonal protection: do not allow cross-axis replacement
                        target_axes = self._slot_axes(self.ltm[cand])
                        target_axis_names = {a[0] for a in target_axes if a[0] != "other"}
                        p_axis_names = {a[0] for a in p_axes if a[0] != "other"}
                        if not is_opt_a or not p_axis_names or not target_axis_names or (p_axis_names & target_axis_names):
                            c_idx = cand

        if c_idx is not None and 0 <= c_idx < len(self.ltm):
            evicted_text = self.ltm[c_idx]["text"]
            event["evicted_ltm"].append(evicted_text)
            self.eviction_events.append(
                {"round": int(round_idx), "evicted": evicted_text, "replaced_by": promoted["text"]}
            )
            self.ltm[c_idx] = {
                "id": promoted["id"],
                "text": promoted["text"],
                "evidence_phrases": list(promoted.get("evidence_phrases") or []),
                "dim_pol": list(p_dim),
                "axes": [list(a) for a in p_axes],
                "support_count": promoted["count"],
                "promoted_round": int(round_idx),
                "embedding": promoted.get("embedding") or [],
            }
        else:
            # Check same-dim consolidation one last time before adding a new slot
            if is_opt_a:
                match_idx, _ = self._match_ltm_slot(
                    promoted["text"], promoted.get("embedding") or [], p_dim, allow_same_dim=True, axes=p_axes
                )
                if match_idx is not None:
                    slot = self.ltm[match_idx]
                    slot["support_count"] = int(slot.get("support_count", 1)) + int(promoted["count"])
                    for ev in promoted.get("evidence_phrases") or []:
                        self._attach_evidence(slot, ev)
                    event["promoted"].append(promoted["text"])
                    self.ltm_dirty = True
                    return

            self.ltm.append(
                {
                    "id": promoted["id"],
                    "text": promoted["text"],
                    "evidence_phrases": list(promoted.get("evidence_phrases") or []),
                    "dim_pol": list(p_dim),
                    "axes": [list(a) for a in p_axes],
                    "support_count": promoted["count"],
                    "promoted_round": int(round_idx),
                    "embedding": promoted.get("embedding") or [],
                }
            )
            if len(self.ltm) > self.ltm_capacity:
                drop_idx = min(range(len(self.ltm)), key=lambda i: (self.ltm[i]["support_count"], i))
                dropped = self.ltm.pop(drop_idx)
                event["evicted_ltm"].append(dropped["text"])
                self.eviction_events.append(
                    {"round": int(round_idx), "evicted": dropped["text"], "replaced_by": "capacity_evict"}
                )

        event["promoted"].append(promoted["text"])
        self.ltm_dirty = True

    def _ingest_shift_window(
        self,
        *,
        round_idx: int,
        feedback_type: str,
        comment_text: str,
        orig_text: str,
        edit_text: str,
        model,
        tokenizer,
        model_family: str,
        embedder: LocalTextEmbedder | None,
        rewrite_fn: Callable[[str, str], str] | None,
        classifier_fn: Callable[[str, str], str] | None,
        event: dict[str, Any],
    ) -> None:
        is_opt_b = self.backend == "anti_drift_m3_shift"
        if is_opt_b:
            if rewrite_fn is not None:
                rewritten = rewrite_fn(comment_text, feedback_type)
            elif model is not None and tokenizer is not None:
                if feedback_type == "edit_pair":
                    up = REWRITE_EDIT_USER.format(original=orig_text[:600], edited=edit_text[:600])
                else:
                    up = REWRITE_SINGLE_USER.format(feedback=comment_text)
                rewritten = local_frozen_chat(
                    model, tokenizer, model_family, REWRITE_SINGLE_SYSTEM, up, max_new_tokens=48
                )
            else:
                rewritten = sanitize_topic_noise(comment_text)
            rewritten = sanitize_topic_noise(re.sub(r"\s+", " ", rewritten).strip()) or sanitize_topic_noise(comment_text)
        else:
            rewritten = comment_text

        self.all_comments.append(rewritten)
        emb = embedder.encode([rewritten])[0] if (is_opt_b and embedder is not None) else []
        dims = infer_all_dimensions(rewritten)
        self.rewritten_entries.append(
            {
                "round": int(round_idx),
                "text": rewritten,
                "embedding": emb,
                "dims": [list(d) for d in dims],
            }
        )

        if not self.current_rubric:
            return

        if classifier_fn is not None:
            verdict = classifier_fn(self.current_rubric, rewritten)
        elif model is not None and tokenizer is not None:
            raw = local_frozen_chat(
                model,
                tokenizer,
                model_family,
                CONTRADICT_SYSTEM,
                CONTRADICT_USER.format(current_profile=self.current_rubric.strip(), comment=rewritten),
                max_new_tokens=12,
            ).upper()
            verdict = "contradict" if ("CONTRADICT" in raw and "ALIGN" not in raw) or raw.startswith("CONTRADICT") else "align"
        else:
            verdict = "align"

        if is_opt_b:
            verdict = self._apply_opt_b_anti_drift_gates(
                rewritten=rewritten,
                emb=emb,
                dims=dims,
                llm_verdict=verdict,
                embedder=embedder,
            )
            event["contradict_label"] = verdict
            if verdict == "contradict":
                self.consec_contradictions += 1
            else:
                self.consec_contradictions = 0

            if self.consec_contradictions >= self.consec_shift_threshold:
                self._prune_contradicted_anchors(dims)
                self.consec_contradictions = 0
                self.shift_events.append(int(round_idx))
                event["shift_detected"] = True
        else:
            # Legacy M3-Shift behavior
            event["contradict_label"] = verdict
            self.recent_contradictions.append(verdict == "contradict")
            if len(self.recent_contradictions) > self.legacy_shift_window:
                self.recent_contradictions = self.recent_contradictions[-self.legacy_shift_window :]
            if sum(self.recent_contradictions) >= self.legacy_shift_threshold:
                self.anchor_start = max(0, len(self.all_comments) - self.legacy_shift_window)
                self.recent_contradictions.clear()
                self.shift_events.append(int(round_idx))
                event["shift_detected"] = True

    def _apply_opt_b_anti_drift_gates(
        self,
        *,
        rewritten: str,
        emb: list[float],
        dims: list[tuple[str, str]],
        llm_verdict: str,
        embedder: LocalTextEmbedder | None,
    ) -> str:
        rubric_dims = infer_all_dimensions(self.current_rubric)
        # Explicit opposite polarity always confirms conflict
        has_axis_reversal = any(are_opposite_polarities(d, rd) for d in dims for rd in rubric_dims)
        if has_axis_reversal:
            return "contradict"

        if llm_verdict != "contradict":
            return "align"

        # Gate 1: Cross-check LLM 'contradict' against embeddings & dimensions to eliminate static false shifts
        rubric_lines = [l.lstrip("- ").strip() for l in self.current_rubric.splitlines() if l.strip()]
        if emb and embedder is not None and rubric_lines:
            r_embs = embedder.encode(rubric_lines)
            max_sim = max((cosine_sim(emb, re_) for re_ in r_embs), default=0.0)
            if max_sim >= self.anchor_align_guard:
                return "align"
        if dims and rubric_dims:
            # If feedback only reinforces existing rubric axes (same polarity) or adds an orthogonal axis, it is ALIGN
            shares_same_pol = any(d in rubric_dims for d in dims)
            if shares_same_pol:
                return "align"
            # If neither shares an opposing axis nor triggers high conflict, require genuine polarity reversal
            return "align"
        return llm_verdict

    def _prune_contradicted_anchors(self, trigger_dims: list[tuple[str, str]]) -> None:
        if not self.rewritten_entries:
            self.anchor_start = max(0, len(self.all_comments) - self.consec_shift_threshold)
            return
        # Drop old entries whose polarity opposes the new shift dimensions; keep orthogonal dimensions!
        if trigger_dims:
            kept: list[dict[str, Any]] = []
            cutoff = max(0, len(self.rewritten_entries) - self.consec_shift_threshold)
            for idx, entry in enumerate(self.rewritten_entries):
                if idx >= cutoff:
                    kept.append(entry)
                    continue
                e_dims = [tuple(d) for d in (entry.get("dims") or [])]
                if any(are_opposite_polarities(td, ed) for td in trigger_dims for ed in e_dims):
                    continue
                kept.append(entry)
            self.rewritten_entries = kept
            self.all_comments = [e["text"] for e in kept]
            self.anchor_start = 0
        else:
            self.anchor_start = max(0, len(self.all_comments) - self.consec_shift_threshold)

    def build_compiler_context(self) -> dict[str, Any]:
        """Build structured context consumed by DistillabilityCompiler."""
        if self.backend in ("evidence_dual_store", "legacy_dual_store"):
            core_rules = [item["text"] for item in self.ltm]
            core_embs = [item.get("embedding") or [] for item in self.ltm]
            evidence_phrases: list[str] = []
            compiler_lines: list[str] = []
            for item in self.ltm:
                evs = list(item.get("evidence_phrases") or [])
                evidence_phrases.extend(evs)
                ev_str = f" | Behavioral Evidence: {'; '.join(evs)}" if (self.backend == "evidence_dual_store" and evs) else ""
                compiler_lines.append(f"[Core Preference x{item['support_count']}] {item['text']}{ev_str}")

            supporting_rules: list[str] = []
            if self.stm:
                top_stm = sorted(self.stm, key=lambda x: (-x["count"], -x["last_round"]))
                budget = max(2, 6 - len(compiler_lines))
                multi_stm = [s for s in top_stm if s["count"] >= 2]
                chosen_stm = multi_stm[:budget]
                if not chosen_stm and not self.ltm:
                    # Cold-start fallback before any LTM promotion: keep at most the single top STM candidate
                    chosen_stm = top_stm[:1]
                for s in chosen_stm:
                    supporting_rules.append(s["text"])
                    if not self.ltm and s["text"] not in core_rules:
                        core_rules.append(s["text"])
                        core_embs.append(s.get("embedding") or [])
                    evs = list(s.get("evidence_phrases") or [])
                    ev_str = f" | Evidence: {'; '.join(evs)}" if (self.backend == "evidence_dual_store" and evs) else ""
                    compiler_lines.append(f"[Supporting Preference x{s['count']}] {s['text']}{ev_str}")

            if not compiler_lines and not self.evidence_guard:
                compiler_lines = list(self.all_comments[-self.max_comments_per_update :])
        else:
            active_slice = self.all_comments[self.anchor_start :]
            limit = max(1, int(self.max_comments_per_update))
            if len(active_slice) <= limit or self.anchor_comments <= 0:
                compiler_lines = list(active_slice[-limit:])
            else:
                ak = min(int(self.anchor_comments), limit // 2)
                rk = limit - ak
                compiler_lines = list(active_slice[:ak]) + list(active_slice[-rk:])

            # Derive active dimension anchor core rules for Opt-B coverage checking
            core_rules = []
            core_embs = []
            seen_axes: set[tuple[str, str]] = set()
            entries = self.rewritten_entries[self.anchor_start :] if self.backend == "anti_drift_m3_shift" else []
            for entry in entries:
                for d in entry.get("dims") or []:
                    key = (d[0], d[1])
                    if key not in seen_axes and d[0] != "other":
                        seen_axes.add(key)
                        core_rules.append(entry["text"])
                        core_embs.append(entry.get("embedding") or [])
            if not core_rules and compiler_lines:
                core_rules = list(compiler_lines[:3])
            evidence_phrases = list(compiler_lines)
            supporting_rules = []

        signal_texts = (core_rules + supporting_rules) or compiler_lines
        signal_joined = " ".join(signal_texts)
        pos_signal_joined = _strip_contrast_negations(signal_joined)
        dims_all = set(infer_all_dimensions(signal_joined))
        axis_ref_texts = core_rules or signal_texts
        concise_hits = sum(1 for t in axis_ref_texts if ("length", "concise") in infer_all_dimensions(t))
        verbose_hits = sum(1 for t in axis_ref_texts if ("length", "verbose") in infer_all_dimensions(t))
        wants_concise = (
            ("length", "concise") in dims_all or bool(_CONCISE_CUE_RE.search(pos_signal_joined))
        ) and not (verbose_hits > concise_hits)
        return {
            "backend": self.backend,
            "current_rubric": self.current_rubric,
            "core_rules": core_rules,
            "core_embeddings": core_embs,
            "evidence_phrases": evidence_phrases,
            "supporting_rules": supporting_rules,
            "compiler_lines": compiler_lines,
            "wants_concise": wants_concise,
            "wants_formal": ("formality", "formal") in dims_all or bool(_FORMAL_CUE_RE.search(pos_signal_joined)),
            "wants_bullets": ("structure", "bullets") in dims_all,
            "wants_creative": ("creativity", "creative") in dims_all,
            "active_dimensions": sorted(f"{a}:{p}" for a, p in dims_all),
        }


def create_memory(backend: str = "evidence_dual_store", **kwargs) -> PreferenceMemory:
    """Factory instantiating PreferenceMemory with one of the 4 supported backends."""
    return PreferenceMemory(backend=backend, **kwargs)
