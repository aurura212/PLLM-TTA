"""Closed-loop 3D distillability compiler (K=4 candidates, M_adv/M_ent/M_ctrl probes, 1-round diagnostic rewrite)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

import torch

from pref_sdpo.losses import (
    high_entropy_advantage_ratio,
    pairwise_advantage_margin,
)
from pref_sdpo.memory import LocalTextEmbedder, PreferenceMemory, cosine_sim
from pref_sdpo.templates import (
    DEFAULT_SYSTEM_PROMPT,
    apply_chat_template_safe,
    align_response,
    as_id_list,
    get_pad_token_id,
    teacher_user,
)

COMPILER_SYSTEM_PROMPT = (
    "You are a concise preference-compiler that turns user preference memory into a compact, "
    "high-precision, topic-agnostic instruction profile."
)

COMPILER_USER_TEMPLATE = """Compile the user's preference memory below into an actionable instruction profile.

[Current Profile]
{current_profile}

[Preference Memory & Behavioral Evidence]
{memory_block}
{diagnostic_block}
[Strict Constraints]
1. Write strictly {min_rules} to {max_rules} concise English guideline lines, each starting with "- ".
2. Keep each guideline short and direct; NEVER mention profile length limits or token counts in any rule.
3. Every rule MUST be 100% topic-agnostic: NEVER include specific topic nouns (e.g., travel, recipes, hotels, safety tips, workouts).
4. Preserve ALL active core dimensions and retain concrete behavioral cues actually present in Behavioral Evidence (such as tone, framing, formatting, or stopping cues); NEVER invent word/sentence counts or list formats not supported by the memory.
5. On factual or objective questions, remain accurate and never fabricate brands, names, or facts.
6. Output ONLY the guideline lines with no title, preamble, or explanation."""

REVISION_SYSTEM_PROMPT = (
    "You minimally revise an assistant draft so it satisfies a single user critique while staying faithful to the prompt."
)
REVISION_USER_TEMPLATE = """Revise the assistant response below so it directly addresses the user's feedback. Keep it natural and concise.

[Question]
{query}

[Original Response]
{response}

[User Feedback]
{feedback}

Output ONLY the revised response:"""

_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+(.*\S)\s*$")
_META_PROMPT_LEAK_RE = re.compile(
    r"(?:under\s+65\s+words|entire\s+profile|starting\s+with\s+[\"']?-[\"']?|avoiding\s+bullet\s+counts|"
    r"plain\s+dash\s+bullets|concise\s+english\s+(?:bullet|guideline)|behavioral\s+evidence|topic-agnostic)",
    re.IGNORECASE,
)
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


def _estimate_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(as_id_list(tokenizer.encode(text, add_special_tokens=False)))
        except Exception:
            pass
    return int(round(len(text.split()) * 1.3))


def parse_and_validate_rubric(
    raw_text: str,
    *,
    tokenizer=None,
    min_rules: int = 3,
    max_rules: int = 4,
    max_tokens: int = 100,
) -> tuple[str | None, list[str], str]:
    """Validate 3-4 English bullet rules within token budget."""
    text = str(raw_text or "").strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    if not text:
        return None, [], "empty_output"

    rules: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _BULLET_RE.match(line)
        if not m:
            continue
        rule = re.sub(r"\s+", " ", m.group(1)).replace("**", "").strip()
        low = rule.lower()
        if any(low.startswith(p) for p in _META_PREFIXES):
            continue
        if len(rule) < 10 or len(rule) > 200:
            continue
        if low in seen:
            continue
        seen.add(low)
        rules.append(rule)

    if len(rules) < min_rules:
        return None, [], f"too_few_rules:{len(rules)}<{min_rules}"
    if len(rules) > max_rules:
        return None, [], f"too_many_rules:{len(rules)}>{max_rules}"
    formatted = "\n".join(f"- {r}" for r in rules)
    if re.search(r"\btokens?\b", formatted, re.IGNORECASE):
        return None, [], "meta_token_leak"
    if _META_PROMPT_LEAK_RE.search(formatted):
        return None, [], "meta_prompt_leak"
    toks = _estimate_tokens(formatted, tokenizer)
    if toks > max_tokens:
        return None, [], f"exceeds_token_budget:{toks}>{max_tokens}"
    return formatted, rules, "ok"


def _lexical_coverage(target: str, cand_rules: Sequence[str]) -> float:
    tw = set(re.findall(r"[a-z]{3,}", target.lower()))
    if not tw:
        return 1.0
    best = 0.0
    for r in cand_rules:
        rw = set(re.findall(r"[a-z]{3,}", r.lower()))
        best = max(best, len(tw & rw) / len(tw))
    return float(best)


@dataclass
class CompiledRubricResult:
    rubric_text: str
    rules: list[str]
    distillability_score: float
    m_adv: float
    m_ent: float
    m_ctrl: float
    c_sem: float
    c_sem_mean: float
    c_sem_min: float
    c_dist: float
    teacher_eos_rate: float
    teacher_mean_words: float
    did_rewrite: bool
    used_fallback: bool
    passed_gates: bool
    confidence_weight: float
    failed_gates: list[str] = field(default_factory=list)
    num_candidates: int = 0


class DistillabilityCompiler:
    """Closed-loop K=4 compiler with 3D student-trajectory probes and 1-round diagnostic rewrite."""

    def __init__(
        self,
        *,
        num_candidates: int = 4,
        rewrite_candidates: int = 2,
        temperature: float = 0.6,
        top_p: float = 0.9,
        min_rules: int = 3,
        max_rules: int = 4,
        max_tokens: int = 100,
        lambda_e: float = 0.5,
        lambda_c: float = 1.0,
        max_ent_ratio: float = 0.45,
        theta_cov: float = 0.55,
        min_concise_eos_rate: float = 0.25,
        max_probe_items: int = 16,
        max_dist_queries: int = 4,
        probe_tokens: int = 160,
        smooth_gates: bool = False,
    ) -> None:
        self.num_candidates = max(1, int(num_candidates))
        self.rewrite_candidates = max(1, int(rewrite_candidates))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.min_rules = int(min_rules)
        self.max_rules = int(max_rules)
        self.max_tokens = int(max_tokens)
        self.lambda_e = float(lambda_e)
        self.lambda_c = float(lambda_c)
        self.max_ent_ratio = float(max_ent_ratio)
        self.theta_cov = float(theta_cov)
        self.min_concise_eos_rate = float(min_concise_eos_rate)
        self.max_probe_items = int(max_probe_items)
        self.max_dist_queries = int(max_dist_queries)
        self.probe_tokens = probe_tokens
        self.smooth_gates = smooth_gates
        self.previous_probe = {}
        self.last_gate = {}

    def _generate_candidates(
        self,
        model,
        tokenizer,
        model_family: str,
        ctx: dict[str, Any],
        *,
        num_cands: int,
        diagnostics: Sequence[str] = (),
        cand_generator_fn=None,
    ) -> list[dict[str, Any]]:
        eff_min = 1 if len(ctx.get("compiler_lines", [])) < 2 else min(self.min_rules, max(2, len(ctx.get("core_rules", []))))
        diag_block = ""
        if diagnostics:
            diag_block = "\n[Diagnostic Feedback — Fix These Issues]\n" + "\n".join(diagnostics) + "\n"
            cur_profile_str = "(Rewrite cleanly from Preference Memory and Diagnostic Feedback; discard flawed rules from previous draft)"
        else:
            cur_profile_str = (ctx.get("current_rubric") or "").strip() or "(None yet)"

        user_prompt = COMPILER_USER_TEMPLATE.format(
            current_profile=cur_profile_str,
            memory_block="\n".join(f"{i}. {line}" for i, line in enumerate(ctx.get("compiler_lines", []), start=1)),
            diagnostic_block=diag_block,
            min_rules=eff_min,
            max_rules=self.max_rules,
        )

        if cand_generator_fn is not None:
            raw_outputs = list(cand_generator_fn(user_prompt, num_cands, list(diagnostics)))
        else:
            from pref_sdpo.lora import disable_lora

            messages = [
                {"role": "system", "content": COMPILER_SYSTEM_PROMPT},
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

            raw_outputs = []
            was_training = model.training
            model.eval()
            try:
                with disable_lora(model), torch.inference_mode():
                    g0 = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=180,
                        pad_token_id=pad_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    raw_outputs.append(tokenizer.decode(g0[0, len(prompt_ids) :], skip_special_tokens=True).strip())
                    if num_cands > 1:
                        gk = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            do_sample=True,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            num_return_sequences=num_cands - 1,
                            max_new_tokens=180,
                            pad_token_id=pad_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                        for row in gk:
                            raw_outputs.append(tokenizer.decode(row[len(prompt_ids) :], skip_special_tokens=True).strip())
            finally:
                if was_training:
                    model.train()

        valid: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_outputs:
            formatted, rules, reason = parse_and_validate_rubric(
                raw,
                tokenizer=tokenizer,
                min_rules=eff_min,
                max_rules=self.max_rules,
                max_tokens=self.max_tokens,
            )
            if formatted is None or formatted in seen:
                continue
            seen.add(formatted)
            valid.append({"rubric": formatted, "rules": rules, "reason": reason, "is_incumbent": False})
        return valid

    def _prepare_probe_pairs(
        self,
        model,
        tokenizer,
        model_family: str,
        probe_buffer: Sequence[dict[str, Any]],
        probe_fn=None,
    ) -> list[dict[str, Any]]:
        """Normalize recent probe items into (query, pos_text, neg_text) pairs (0 API)."""
        if probe_fn is not None:
            return []
        if len(probe_buffer) > self.max_probe_items:
            half = self.max_probe_items // 2
            recent = list(probe_buffer[:half]) + list(probe_buffer[-(self.max_probe_items - half) :])
        else:
            recent = list(probe_buffer)
        pending_rev: list[tuple[dict[str, Any], str, str, str]] = []
        pre_pairs: list[tuple[dict[str, Any], str, str, str]] = []

        for item in recent:
            q = str(item.get("query") or "").strip()
            if not q:
                continue
            pos = str(item.get("pos_text") or item.get("edited_text") or item.get("win_text") or "").strip()
            neg = str(item.get("neg_text") or item.get("orig_text") or item.get("lose_text") or "").strip()
            if not neg:
                sr = item.get("student_rollouts") or []
                if sr:
                    neg = str(sr[0]).strip()
            if not neg:
                continue
            if not pos and item.get("cached_pos_text"):
                pos = str(item["cached_pos_text"]).strip()
            if not pos:
                fb = str(item.get("critique_comment") or item.get("feedback") or "").strip()
                if fb and model is not None and tokenizer is not None:
                    pending_rev.append((item, q, neg, fb))
            else:
                pre_pairs.append((item, q, pos, neg))

        if pending_rev and model is not None and tokenizer is not None:
            from pref_sdpo.lora import disable_lora

            device = next(model.parameters()).device
            prev_side = getattr(tokenizer, "padding_side", "right")
            tokenizer.padding_side = "left"
            pad_id = get_pad_token_id(tokenizer)
            was_training = model.training
            model.eval()
            try:
                for start in range(0, len(pending_rev), 8):
                    chunk = pending_rev[start : start + 8]
                    prompts = [
                        apply_chat_template_safe(
                            tokenizer,
                            model_family,
                            [
                                {"role": "system", "content": REVISION_SYSTEM_PROMPT},
                                {
                                    "role": "user",
                                    "content": REVISION_USER_TEMPLATE.format(
                                        query=q[:400], response=neg[:800], feedback=fb[:300]
                                    ),
                                },
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for _, q, neg, fb in chunk
                    ]
                    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    p_width = encoded["input_ids"].shape[1]
                    with disable_lora(model), torch.inference_mode():
                        gen = model.generate(
                            **encoded,
                            do_sample=False,
                            num_beams=1,
                            max_new_tokens=96,
                            pad_token_id=pad_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    for (item, q, neg, _), seq in zip(chunk, gen[:, p_width:]):
                        pos = tokenizer.decode(seq, skip_special_tokens=True).strip()
                        if pos:
                            item["cached_pos_text"] = pos
                            pre_pairs.append((item, q, pos, neg))
            finally:
                tokenizer.padding_side = prev_side
                if was_training:
                    model.train()

        return [{"query": q, "pos_text": pos, "neg_text": neg} for _, q, pos, neg in pre_pairs if pos and neg and pos != neg]

    @staticmethod
    def _batched_response_logits(
        model,
        aligned_list: Sequence[dict[str, Any]],
        pad_id: int,
        device: torch.device,
        batch_size: int = 8,
    ) -> list[torch.Tensor]:
        """Compute per-item response logits via right-padded causal batches."""
        out_logits: list[torch.Tensor] = []
        for start in range(0, len(aligned_list), batch_size):
            chunk = aligned_list[start : start + batch_size]
            max_len = max(len(al["full_ids"]) for al in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for i, al in enumerate(chunk):
                seq = al["full_ids"]
                input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[i, : len(seq)] = 1
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            for i, al in enumerate(chunk):
                out_logits.append(logits[i, al["logit_start"] : al["logit_end"]].float())
        return out_logits

    def _probe_candidate(
        self,
        model,
        tokenizer,
        model_family: str,
        embedder: LocalTextEmbedder | None,
        cand: dict[str, Any],
        ctx: dict[str, Any],
        probe_pairs: Sequence[dict[str, Any]],
        probe_queries: Sequence[str],
        ref_cache: dict[tuple[str, str], tuple[torch.Tensor, list[int]]],
        probe_fn=None,
    ) -> dict[str, Any]:
        rubric = cand["rubric"]
        rules = cand["rules"]
        core_rules: list[str] = list(ctx.get("core_rules") or [])
        core_embs: list[list[float]] = list(ctx.get("core_embeddings") or [])

        # 1) Semantic coverage C_sem (mean + min bottleneck)
        per_rule_covs: list[float] = []
        missing_rules: list[str] = []
        if core_rules:
            if embedder is not None:
                c_embs = embedder.encode(rules)
                t_embs = (
                    core_embs
                    if (len(core_embs) == len(core_rules) and all(core_embs))
                    else embedder.encode(core_rules)
                )
                for r_txt, te in zip(core_rules, t_embs):
                    sim = max((cosine_sim(te, ce) for ce in c_embs), default=0.0)
                    per_rule_covs.append(sim)
                    if sim < self.theta_cov:
                        missing_rules.append(r_txt)
            else:
                for r_txt in core_rules:
                    sim = _lexical_coverage(r_txt, rules)
                    per_rule_covs.append(sim)
                    if sim < self.theta_cov:
                        missing_rules.append(r_txt)
            c_sem_mean = sum(per_rule_covs) / len(per_rule_covs)
            c_sem_min = min(per_rule_covs)
        else:
            c_sem_mean = 1.0
            c_sem_min = 1.0
        c_sem = 0.5 * c_sem_mean + 0.5 * c_sem_min

        # Allow pure-CPU test injection via probe_fn
        if probe_fn is not None:
            metrics = dict(probe_fn(cand, ctx))
            m_adv = float(metrics.get("m_adv", 0.05))
            m_ent = float(metrics.get("m_ent", 0.20))
            eos_rate = float(metrics.get("teacher_eos_rate", 1.0 if not ctx.get("wants_concise") else 0.5))
            mean_words = float(metrics.get("teacher_mean_words", 100.0))
            bullet_rate = float(metrics.get("teacher_bullet_rate", 0.0))
            c_dist = float(metrics.get("c_dist", eos_rate if ctx.get("wants_concise") else 0.8))
            c_sem_mean = float(metrics.get("c_sem_mean", c_sem_mean))
            c_sem_min = float(metrics.get("c_sem_min", c_sem_min))
            c_sem = 0.5 * c_sem_mean + 0.5 * c_sem_min
            m_ctrl = 0.5 * c_sem + 0.5 * c_dist
            return {
                "m_adv": m_adv,
                "m_ent": m_ent,
                "m_ctrl": float(m_ctrl),
                "c_sem": float(c_sem),
                "c_sem_mean": float(c_sem_mean),
                "c_sem_min": float(c_sem_min),
                "c_dist": float(c_dist),
                "teacher_eos_rate": float(eos_rate),
                "teacher_mean_words": float(mean_words),
                "teacher_bullet_rate": float(bullet_rate),
                "missing_rules": missing_rules,
                "has_pairs": True,
            }

        # 2) Trajectory probes M_adv and M_ent (batched float32, disable_lora)
        from pref_sdpo.lora import disable_lora

        m_adv_list: list[float] = []
        m_ent_list: list[float] = []
        if probe_pairs:
            device = next(model.parameters()).device
            pad_id = get_pad_token_id(tokenizer)
            was_training = model.training
            model.eval()
            try:
                with disable_lora(model), torch.inference_mode():
                    # Populate ref_cache in batches for any uncached (query, text)
                    uncached_keys: list[tuple[str, str]] = []
                    uncached_als: list[dict[str, Any]] = []
                    for pair in probe_pairs:
                        q = pair["query"]
                        for text in (pair["pos_text"], pair["neg_text"]):
                            key = (q, text)
                            if key not in ref_cache and key not in uncached_keys:
                                uncached_keys.append(key)
                                uncached_als.append(align_response(tokenizer, model_family, q, text, include_eos=True))
                    if uncached_als:
                        r_logits_list = self._batched_response_logits(model, uncached_als, pad_id, device, batch_size=8)
                        for key, al, r_log in zip(uncached_keys, uncached_als, r_logits_list):
                            ref_cache[key] = (r_log.cpu(), al["response_ids"])

                    tea_pos_als = [
                        align_response(
                            tokenizer,
                            model_family,
                            teacher_user(pair["query"], guideline=rubric, mode="guideline_induced"),
                            pair["pos_text"],
                            include_eos=True,
                        )
                        for pair in probe_pairs
                    ]
                    tea_neg_als = [
                        align_response(
                            tokenizer,
                            model_family,
                            teacher_user(pair["query"], guideline=rubric, mode="guideline_induced"),
                            pair["neg_text"],
                            include_eos=True,
                        )
                        for pair in probe_pairs
                    ]
                    tea_pos_logits = self._batched_response_logits(model, tea_pos_als, pad_id, device, batch_size=8)
                    tea_neg_logits = self._batched_response_logits(model, tea_neg_als, pad_id, device, batch_size=8)

                    for pair, tp_log, tn_log in zip(probe_pairs, tea_pos_logits, tea_neg_logits):
                        q = pair["query"]
                        rp_log, pos_ids = ref_cache[(q, pair["pos_text"])]
                        rn_log, neg_ids = ref_cache[(q, pair["neg_text"])]
                        rp_dev = rp_log.to(device)
                        rn_dev = rn_log.to(device)
                        m_adv_list.append(
                            pairwise_advantage_margin(tp_log, rp_dev, pos_ids, tn_log, rn_dev, neg_ids)
                        )
                        m_ent_list.append(high_entropy_advantage_ratio(tn_log, rn_dev, neg_ids))
            finally:
                if was_training:
                    model.train()

        m_adv = sum(m_adv_list) / len(m_adv_list) if m_adv_list else 0.05
        m_ent = sum(m_ent_list) / len(m_ent_list) if m_ent_list else 0.20

        # 3) C_dist: Self-teacher rollout distribution calibration on m<=4 recent queries
        eos_rate = 1.0
        mean_words = 100.0
        bullet_rate = 0.0
        c_dist = 0.85
        sample_queries = list(probe_queries[-self.max_dist_queries :])
        if sample_queries and (ctx.get("wants_concise") or ctx.get("wants_bullets")):
            prompts = [
                apply_chat_template_safe(
                    tokenizer,
                    model_family,
                    [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": teacher_user(q, guideline=rubric, mode="guideline_induced")},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in sample_queries
            ]
            prev_side = getattr(tokenizer, "padding_side", "right")
            tokenizer.padding_side = "left"
            pad_id = get_pad_token_id(tokenizer)
            was_training = model.training
            model.eval()
            try:
                probe_max_new = self.probe_tokens
                encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                p_width = encoded["input_ids"].shape[1]
                with disable_lora(model), torch.inference_mode():
                    gen = model.generate(
                        **encoded,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=probe_max_new,
                        pad_token_id=pad_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                stops = 0
                word_counts: list[int] = []
                bullet_hits = 0
                for seq in gen[:, p_width:]:
                    ids = seq.tolist()
                    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in ids:
                        stops += 1
                    txt = tokenizer.decode(seq, skip_special_tokens=True).strip()
                    word_counts.append(len(txt.split()))
                    if re.search(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+", txt):
                        bullet_hits += 1
                eos_rate = stops / len(sample_queries)
                mean_words = sum(word_counts) / len(word_counts)
                bullet_rate = bullet_hits / len(sample_queries)
                if ctx.get("wants_concise") and ctx.get("wants_bullets"):
                    c_dist = 0.5 * eos_rate + 0.5 * bullet_rate
                elif ctx.get("wants_concise"):
                    c_dist = float(eos_rate)
                elif ctx.get("wants_bullets"):
                    c_dist = float(bullet_rate)
                else:
                    c_dist = 0.85
            finally:
                tokenizer.padding_side = prev_side
                if was_training:
                    model.train()

        m_ctrl = 0.5 * c_sem + 0.5 * c_dist
        return {
            "m_adv": float(m_adv),
            "m_ent": float(m_ent),
            "m_ctrl": float(m_ctrl),
            "c_sem": float(c_sem),
            "c_sem_mean": float(c_sem_mean),
            "c_sem_min": float(c_sem_min),
            "c_dist": float(c_dist),
            "teacher_eos_rate": float(eos_rate),
            "teacher_mean_words": float(mean_words),
            "teacher_bullet_rate": float(bullet_rate),
            "missing_rules": missing_rules,
            "has_pairs": bool(probe_pairs),
        }

    def _evaluate_gate(self, candidate, ctx, n):
        probe = candidate["probe"]
        candidate["raw_failed"] = self._check_gates(probe, ctx)[1]
        candidate["raw_probe"] = {k: probe[k] for k in ("teacher_eos_rate", "c_dist")}
        old = self.previous_probe
        if self.smooth_gates and n and old.get("rubric") == candidate["rubric"]:
            for k in ("teacher_eos_rate", "c_dist"):
                probe[k] = (probe[k] * n + old[k] * old["n"]) / (n + old["n"])
            probe["m_ctrl"] = 0.5 * (probe["c_sem"] + probe["c_dist"])
        return self._check_gates(probe, ctx)

    def _check_gates(self, probe: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
        failed: list[str] = []
        diags: list[str] = []

        if probe.get("has_pairs") and probe["m_adv"] <= 0.0:
            failed.append("m_adv<=0")
            diags.append(
                f"[Diagnostic] Advantage margin M_adv={probe['m_adv']:.4f} <= 0. Align rules directly with concrete style differences from user feedback."
            )
        if probe["m_ent"] > self.max_ent_ratio:
            failed.append("m_ent>0.45")
            diags.append(
                f"[Diagnostic] High-entropy penalty M_ent={probe['m_ent']:.3f} > {self.max_ent_ratio}. Replace vague adjectives with concrete structural or phrasing constraints."
            )
        if ctx.get("core_rules") and probe["c_sem_min"] < self.theta_cov:
            failed.append("c_sem_min<theta")
            missing = probe.get("missing_rules") or ctx.get("core_rules")[:1]
            diags.append(
                f"[Diagnostic] Missing core dimension (C_sem_min={probe['c_sem_min']:.3f} < {self.theta_cov}): \"{missing[0]}\". Explicitly retain this requirement."
            )
        if ctx.get("wants_concise") and probe["teacher_eos_rate"] < self.min_concise_eos_rate:
            failed.append("eos_rate<0.25")
            diags.append(
                f"[Diagnostic] Rule set fails to trigger early stopping (teacher eos_rate={probe['teacher_eos_rate']:.2f}). "
                "Make the conciseness and direct stopping guidance more actionable using cues from the user's feedback, "
                "without inventing unsupported numerical limits."
            )
        return len(failed) == 0, failed, diags

    def _score_pool(self, candidates: list[dict[str, Any]]) -> None:
        if len(candidates) == 1:
            p = candidates[0]["probe"]
            candidates[0]["s_distill"] = float(p["m_adv"] - self.lambda_e * p["m_ent"] + self.lambda_c * p["m_ctrl"])
            return

        def _minmax(vals: list[float]) -> list[float]:
            lo, hi = min(vals), max(vals)
            if hi - lo <= 1e-8:
                return [0.5 for _ in vals]
            return [(v - lo) / (hi - lo) for v in vals]

        adv_n = _minmax([c["probe"]["m_adv"] for c in candidates])
        ent_n = _minmax([c["probe"]["m_ent"] for c in candidates])
        ctrl_n = _minmax([c["probe"]["m_ctrl"] for c in candidates])
        for c, a, e, cr in zip(candidates, adv_n, ent_n, ctrl_n):
            c["s_distill"] = float(a - self.lambda_e * e + self.lambda_c * cr)

    def compile(
        self,
        model,
        tokenizer,
        embedder: LocalTextEmbedder | None,
        memory: PreferenceMemory,
        probe_buffer: Sequence[dict[str, Any]],
        *,
        model_family: str = "qwen2",
        cand_generator_fn=None,
        probe_fn=None,
    ) -> CompiledRubricResult:
        """Compile K=4 candidates, evaluate 3D probes, run 1-round diagnostic rewrite if gated, or fall back."""
        from pref_sdpo.evidence import supported
        from pref_sdpo.memory import infer_all_dimensions
        ctx = memory.build_compiler_context()
        self.last_gate = {}
        evidence = " ".join(ctx["core_rules"] + ctx["supporting_rules"] + ctx["evidence_phrases"])
        from pref_sdpo.semantics import active, validate
        strict = getattr(memory, "strict_semantics", False)
        self.semantic_audit = []
        sources = active(memory.semantic_sources) if strict else []
        if strict:
            ctx["compiler_lines"] = list(dict.fromkeys(r["text"] for r in sources))[-self.max_rules:]
        def allowed(c, stage="candidate"):
            if strict:
                return validate(c["rubric"], sources, "incumbent" if c.get("is_incumbent") else stage,
                                self.semantic_audit)
            if not memory.evidence_guard:
                return True
            if c.get("is_incumbent") and c["rubric"] == memory.current_rubric:
                return True
            return bool(evidence) and supported(c["rubric"], evidence, infer_all_dimensions)

        probe_pairs = self._prepare_probe_pairs(model, tokenizer, model_family, probe_buffer, probe_fn=probe_fn)
        probe_queries = [str(item.get("query") or "").strip() for item in probe_buffer if item.get("query")]
        ref_cache: dict[tuple[str, str], tuple[torch.Tensor, list[int]]] = {}

        candidates = self._generate_candidates(
            model,
            tokenizer,
            model_family,
            ctx,
            num_cands=self.num_candidates,
            cand_generator_fn=cand_generator_fn,
        )

        incumbent_raw = (ctx.get("current_rubric") or "").strip()
        if incumbent_raw:
            inc_fmt, inc_rules, _ = parse_and_validate_rubric(
                incumbent_raw,
                tokenizer=tokenizer,
                min_rules=1,
                max_rules=self.max_rules,
                max_tokens=self.max_tokens,
            )
            if inc_fmt is not None:
                matched = False
                for c in candidates:
                    if c["rubric"] == inc_fmt:
                        c["is_incumbent"] = True
                        matched = True
                        break
                if not matched:
                    candidates.append(
                        {"rubric": inc_fmt, "rules": inc_rules, "reason": "incumbent", "is_incumbent": True}
                    )

        candidates = [c for c in candidates if allowed(c)]
        probe_count = min(len(probe_queries), self.max_dist_queries)
        incumbent_bonus = 0.15 if not getattr(memory, "ltm_dirty", False) else 0.0

        def _select_best(pool: list[dict[str, Any]]) -> dict[str, Any]:
            return max(
                pool,
                key=lambda c: (
                    1 if c["passed_gates"] else 0,
                    -len(c.get("failed_gates") or ()),
                    1 if (c.get("is_incumbent") and not c["passed_gates"] and not getattr(memory, "ltm_dirty", False)) else 0,
                    c["s_distill"] + (incumbent_bonus if (c.get("is_incumbent") and c["passed_gates"]) else 0.0),
                ),
            )

        did_rewrite = False
        if strict and not candidates and sources:
            did_rewrite = True
            rewrite = self._generate_candidates(model, tokenizer, model_family, ctx,
                num_cands=self.rewrite_candidates,
                diagnostics=["Preserve the evidence exactly, including bounds, units, scope and polarity."],
                cand_generator_fn=cand_generator_fn)
            candidates = [c for c in rewrite if allowed(c, "rewrite")]
        if candidates:
            for c in candidates:
                c["probe"] = self._probe_candidate(
                    model,
                    tokenizer,
                    model_family,
                    embedder,
                    c,
                    ctx,
                    probe_pairs,
                    probe_queries,
                    ref_cache,
                    probe_fn=probe_fn,
                )
                passed, failed, diags = self._evaluate_gate(c, ctx, probe_count)
                c["passed_gates"] = passed
                c["failed_gates"] = failed
                c["diagnostics"] = diags

            self._score_pool(candidates)
            best = _select_best(candidates)

            if not best["passed_gates"] and not did_rewrite:
                did_rewrite = True
                rw_cands = self._generate_candidates(
                    model,
                    tokenizer,
                    model_family,
                    ctx,
                    num_cands=self.rewrite_candidates,
                    diagnostics=best["diagnostics"],
                    cand_generator_fn=cand_generator_fn,
                )
                rw_cands = [c for c in rw_cands if allowed(c, "rewrite")]
                for c in rw_cands:
                    c["probe"] = self._probe_candidate(
                        model,
                        tokenizer,
                        model_family,
                        embedder,
                        c,
                        ctx,
                        probe_pairs,
                        probe_queries,
                        ref_cache,
                        probe_fn=probe_fn,
                    )
                    passed, failed, diags = self._evaluate_gate(c, ctx, probe_count)
                    c["passed_gates"] = passed
                    c["failed_gates"] = failed
                    c["diagnostics"] = diags
                all_cands = candidates + rw_cands
                self._score_pool(all_cands)
                best = _select_best(all_cands)
                num_total = len(all_cands)
            else:
                num_total = len(candidates)

            p = best["probe"]
            self.previous_probe = dict(best["raw_probe"], rubric=best["rubric"], n=probe_count)
            self.last_gate = dict(raw_failed=best["raw_failed"], raw=best["raw_probe"],
                                  applied_eos=p["teacher_eos_rate"])
            if best["passed_gates"]:
                conf = max(0.45, min(1.0, 0.65 + 0.35 * p["m_ctrl"]))
            else:
                conf = max(0.20, min(0.45, 0.20 + 0.25 * p["m_ctrl"]))
            return CompiledRubricResult(
                rubric_text=best["rubric"],
                rules=best["rules"],
                distillability_score=float(best["s_distill"]),
                m_adv=p["m_adv"],
                m_ent=p["m_ent"],
                m_ctrl=p["m_ctrl"],
                c_sem=p["c_sem"],
                c_sem_mean=p["c_sem_mean"],
                c_sem_min=p["c_sem_min"],
                c_dist=p["c_dist"],
                teacher_eos_rate=p["teacher_eos_rate"],
                teacher_mean_words=p["teacher_mean_words"],
                did_rewrite=did_rewrite,
                used_fallback=False,
                passed_gates=bool(best["passed_gates"]),
                confidence_weight=float(conf),
                failed_gates=list(best["failed_gates"]),
                num_candidates=num_total,
            )

        # Deterministic fallback to core rules / compiler lines
        fallback_items = ctx.get("core_rules") or ctx.get("compiler_lines") or ["Keep answers clear and helpful."]
        self.previous_probe = {}
        if memory.evidence_guard:
            fallback_items = ctx.get("core_rules") or ctx.get("supporting_rules") or []
        fb_rules = [re.sub(r"^\[[^\]]+\]\s*", "", r).split("|")[0].strip() for r in fallback_items[: self.max_rules]]
        fb_text = "\n".join(f"- {r}" for r in fb_rules if r)
        if strict:
            ordered = sorted(reversed(sources), key=lambda r: not bool(r["facts"]))
            snippets = list(dict.fromkeys(r["text"] for r in ordered))
            selected = [s for i,s in enumerate(snippets) if not any(s in longer for longer in snippets[:i])]
            fb_text, fb_rules, _ = parse_and_validate_rubric(
                "\n".join("- "+s for s in selected[:self.max_rules]), tokenizer=tokenizer,
                min_rules=1, max_rules=self.max_rules, max_tokens=self.max_tokens)
            fb_text = fb_text or ""
            if not validate(fb_text, sources, "fallback", self.semantic_audit):
                fb_text, fb_rules = "", []
        return CompiledRubricResult(
            rubric_text=fb_text,
            rules=fb_rules,
            distillability_score=0.0,
            m_adv=0.0,
            m_ent=0.0,
            m_ctrl=0.5,
            c_sem=0.5,
            c_sem_mean=0.5,
            c_sem_min=0.5,
            c_dist=0.5,
            teacher_eos_rate=0.0,
            teacher_mean_words=0.0,
            did_rewrite=did_rewrite,
            used_fallback=True,
            passed_gates=False,
            confidence_weight=0.35,
            failed_gates=["all_candidates_invalid"],
            num_candidates=0,
        )
