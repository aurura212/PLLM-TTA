"""Pure-CPU mock tests for Opt-A / Opt-B memory architectures and DistillabilityCompiler."""

from __future__ import annotations

import math

import pytest

from pref_sdpo.compiler import COMPILER_USER_TEMPLATE, DistillabilityCompiler, parse_and_validate_rubric
from pref_sdpo.memory import (
    CRITIQUE_EXTRACT_USER,
    EDIT_EXTRACT_USER,
    REWRITE_SINGLE_USER,
    _parse_rule_evidence_lines,
    create_memory,
    infer_all_dimensions,
    strip_source_proper_names,
)


class _MockEmbedder:
    """Deterministic bag-of-concept embedding mock on CPU (no GPU / model weights)."""

    CONCEPTS = (
        ("concise", ("concise", "brief", "short", "3-4", "sentences", "stop", "limit", "omit", "trim")),
        ("formal", ("formal", "professional", "polished", "objective", "complete", "respectful")),
        ("creative", ("creative", "imaginative", "metaphor", "playful", "story", "novel")),
        ("verbose", ("verbose", "detailed", "thorough", "expand", "comprehensive")),
        ("bullets", ("bullet", "bullets", "list", "numbered", "structured")),
    )

    def encode(self, texts):
        vecs = []
        for t in texts:
            low = str(t).lower()
            v = []
            for _, kws in self.CONCEPTS:
                score = sum(1.0 for k in kws if k in low)
                v.append(score)
            if sum(v) == 0.0:
                v.append(1.0)
            else:
                v.append(0.1)
            norm = math.sqrt(sum(x * x for x in v))
            vecs.append([x / norm for x in v])
        return vecs


def test_opt_a_evidence_retention_dedup_and_same_dim_consolidation():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_capacity=5, ltm_promote_count=3)

    # 1) Promote orthogonal 'formal' dimension first
    for r in (1, 2, 3):
        mem.ingest_feedback(
            r,
            f"Query formal {r}",
            "Use a formal, polished, professional tone.",
            feedback_type="critique",
            embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal, polished, professional tone.", "formal complete sentences")],
        )
    assert len(mem.ltm) == 1
    assert "formal" in mem.ltm[0]["text"].lower()

    # 2) Same-query duplicate spam must NOT promote STM item prematurely
    mem.ingest_feedback(
        4,
        "Repeated query",
        "Keep it brief in 3-4 sentences.",
        feedback_type="critique",
        embedder=emb,
        extractor_fn=lambda c, ft: [("Keep answers concise and brief.", "limit to 3-4 sentences, stop immediately")],
    )
    mem.ingest_feedback(
        5,
        "Repeated query",
        "Keep it brief in 3-4 sentences.",
        feedback_type="critique",
        embedder=emb,
        extractor_fn=lambda c, ft: [("Keep answers concise and brief.", "limit to 3-4 sentences, stop immediately")],
    )
    assert len(mem.ltm) == 1  # count stayed 1 due to identical query

    # 3) Flood 6 distinct concise variants -> must consolidate into ONE LTM slot, never evicting 'formal'
    concise_variants = [
        ("Keep answers concise and brief.", "limit to 3-4 sentences, stop immediately"),
        ("Omit lengthy introductions and filler.", "omit intros, 3-4 short sentences"),
        ("Trim redundant explanations.", "condense to brief direct points"),
        ("Use short direct sentences.", "stop directly after core points"),
        ("Keep responses compact and succinct.", "3-4 crisp sentences max"),
        ("Avoid unnecessary details.", "limit to 3-4 sentences"),
    ]
    for idx, pair in enumerate(concise_variants, start=6):
        mem.ingest_feedback(
            idx,
            f"Query concise {idx}",
            pair[0],
            feedback_type="critique",
            embedder=emb,
            extractor_fn=lambda c, ft, p=pair: [p],
        )

    assert len(mem.ltm) == 2
    ltm_joined = " ".join(x["text"].lower() for x in mem.ltm)
    assert "formal" in ltm_joined
    assert any("3-4" in ev for item in mem.ltm for ev in item.get("evidence_phrases", []))

    # 4) edit_pair routing: accepted edit skips extraction, non-accepted extracts
    ev_acc = mem.ingest_feedback(
        12,
        "Article prompt",
        {"original": "Short draft.", "edited": "Short draft.", "accepted": True},
        feedback_type="edit_pair",
        embedder=emb,
    )
    assert ev_acc["skipped_accept"] is True

    ev_edit = mem.ingest_feedback(
        13,
        "Article prompt 2",
        {"original": "Long verbose draft with many paragraphs.", "edited": "- Point one.\n- Point two.", "accepted": False},
        feedback_type="edit_pair",
        embedder=emb,
        extractor_fn=lambda c, ft: [("Use concise bullet points.", "bulleted list format")],
    )
    assert ev_edit["skipped_accept"] is False
    ctx = mem.build_compiler_context()
    assert ctx["wants_formal"] is True
    assert ctx["wants_concise"] is True


def test_opt_a_opposite_polarity_inplace_replacement():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_capacity=5, ltm_promote_count=2)

    for r in (1, 2):
        mem.ingest_feedback(
            r, f"q_f_{r}", "formal", embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal professional tone.", "formal complete sentences")],
        )
    for r in (3, 4):
        mem.ingest_feedback(
            r, f"q_v_{r}", "verbose", embedder=emb,
            extractor_fn=lambda c, ft: [("Provide thorough, detailed, verbose explanations.", "comprehensive detailed elaboration")],
        )
    assert len(mem.ltm) == 2

    # Shift length polarity from verbose -> concise; 'formal' stays untouched, 'verbose' replaced in-place
    for r in (5, 6):
        mem.ingest_feedback(
            r, f"q_c_{r}", "concise", embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers brief and concise.", "limit to 3-4 sentences")],
        )
    assert len(mem.ltm) == 2
    texts = [x["text"].lower() for x in mem.ltm]
    assert any("formal" in t for t in texts)
    assert any("concise" in t for t in texts)
    assert not any("verbose" in t for t in texts)


def test_opt_b_anti_drift_zero_false_shifts_and_selective_prune():
    emb = _MockEmbedder()
    mem = create_memory("anti_drift_m3_shift", consec_shift_threshold=4)
    mem.current_rubric = "- Use a formal professional tone.\n- Provide detailed thorough explanations."

    # Isolated static noise / compatible refinement must yield 0 shifts even if classifier flickers once
    noisy_stream = [
        ("Use a polished formal tone with clear details.", "contradict"),  # false LLM alarm -> blocked by same-pol/sim gate
        ("Maintain formal tone and thorough explanations.", "align"),
        ("Include a formal professional structure.", "contradict"),       # isolated flicker -> blocked + reset
        ("Add concrete details while keeping formal tone.", "align"),
    ]
    for r, (txt, verdict) in enumerate(noisy_stream, start=1):
        ev = mem.ingest_feedback(
            r, f"q_{r}", txt, embedder=emb,
            rewrite_fn=lambda fb, ft, t=txt: t,
            classifier_fn=lambda cur, new, v=verdict: v,
        )
        assert ev["shift_detected"] is False
    assert len(mem.shift_events) == 0

    # Genuine 4 consecutive opposite-polarity feedbacks (verbose -> concise) trigger shift & keep formal
    for r in range(5, 9):
        ev = mem.ingest_feedback(
            r, f"q_{r}", "Keep answers concise and brief in 3-4 sentences.", embedder=emb,
            rewrite_fn=lambda fb, ft: "Keep answers concise and brief in 3-4 sentences.",
            classifier_fn=lambda cur, new: "contradict",
        )
    assert len(mem.shift_events) == 1
    ctx = mem.build_compiler_context()
    assert ctx["wants_formal"] is True
    assert ctx["wants_concise"] is True


def test_compiler_gates_trigger_diagnostic_rewrite_and_fallback():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r, f"qf_{r}", "formal", embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal, polished, professional tone.", "formal complete sentences")],
        )
    for r in (3, 4):
        mem.ingest_feedback(
            r, f"qc_{r}", "concise", embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers concise and brief.", "limit to 3-4 sentences, stop immediately")],
        )

    compiler = DistillabilityCompiler(theta_cov=0.55, max_ent_ratio=0.45, min_concise_eos_rate=0.25)

    # Case 1: Initial candidates miss 'formal' (low C_sem_min) OR fail eos_rate == 0 -> triggers diagnostic rewrite
    def mock_cand_gen(user_prompt, num_cands, diagnostics):
        if not diagnostics:
            return [
                "- Keep responses brief.\n- Avoid filler.\n- Use short phrases.",
            ]
        return [
            "- Use a formal, polished, professional tone.\n- Keep answers concise in 3-4 sentences and stop immediately.\n- Stay factually accurate."
        ]

    def mock_probe(cand, ctx):
        txt = cand["rubric"].lower()
        has_formal = "formal" in txt
        has_34 = "3-4" in txt
        return {
            "m_adv": 0.12 if has_formal else -0.02,
            "m_ent": 0.25 if has_formal else 0.60,  # > 0.45 initially
            "teacher_eos_rate": 0.90 if has_34 else 0.0,
            "teacher_mean_words": 95.0,
            "c_dist": 0.90 if has_34 else 0.10,
        }

    res = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=mock_cand_gen,
        probe_fn=mock_probe,
    )
    assert res.did_rewrite is True
    assert res.passed_gates is True
    assert "formal" in res.rubric_text.lower()
    assert "3-4" in res.rubric_text.lower()

    # Case 2: All invalid candidates -> deterministic fallback
    res_fb = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=lambda p, n, d: ["Invalid unbulleted output"],
        probe_fn=mock_probe,
    )
    assert res_fb.used_fallback is True
    assert "formal" in res_fb.rubric_text.lower()


def test_parse_strips_labels_attaches_split_evidence_and_drops_meta_leak():
    raw = """
- Rule: Eliminate all topic-specific nouns; focus on style, structure, tone, and length.
- Rule: Maintain formal professionalism in complete sentences.
  Evidence: avoid casual contractions and slang
- Rule: Condense explanations to brief points || limit to 3-4 concise sentences
"""
    pairs = _parse_rule_evidence_lines(raw, fallback_text="fallback")
    assert len(pairs) == 2
    assert pairs[0][0] == "Maintain formal professionalism in complete sentences."
    assert pairs[0][1] == "avoid casual contractions and slang"
    assert pairs[1][0] == "Condense explanations to brief points"
    assert pairs[1][1] == "limit to 3-4 concise sentences"


def test_opt_a_multiaxis_rule_does_not_starve_formal_ltm_slot():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_capacity=5, ltm_promote_count=2)

    # First promote a concise LTM slot
    for r in (1, 2):
        mem.ingest_feedback(
            r,
            f"qc_{r}",
            "Keep answers concise.",
            embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers concise and brief.", "limit to 3-4 sentences")],
        )
    assert len(mem.ltm) == 1

    # Now feed dual-axis formal + concise critiques with high cosine overlap to concise
    for r in (3, 4):
        mem.ingest_feedback(
            r,
            f"qfc_{r}",
            "Keep responses concise and maintain a formal professional tone.",
            embedder=emb,
            extractor_fn=lambda c, ft: [
                ("Keep responses concise with a formal professional tone.", "3-4 formal complete sentences")
            ],
        )

    assert len(mem.ltm) == 2
    axes_in_ltm = [tuple(ax) for item in mem.ltm for ax in item.get("axes", [])]
    assert ("length", "concise") in axes_in_ltm
    assert ("formality", "formal") in axes_in_ltm


def test_rubric_parser_rejects_token_leak_and_extra_pipes():
    bad_tok = "- Maintain formal tone.\n- Keep explanations concise, limiting sentences to 3-4 tokens each.\n- Use bullet points."
    fmt, rules, reason = parse_and_validate_rubric(bad_tok)
    assert fmt is None and reason == "meta_token_leak"

    bad_max_tok = "- Maintain formal tone.\n- Keep total length <= 100 tokens.\n- Avoid filler."
    fmt2, _, reason2 = parse_and_validate_rubric(bad_max_tok)
    assert fmt2 is None and reason2 == "meta_token_leak"

    raw = '- Maintain professional tone || use a compact list || Avoid lengthy summaries'
    pairs = _parse_rule_evidence_lines(raw, fallback_text="fallback")
    assert len(pairs) == 1
    assert "||" not in pairs[0][1]
    assert pairs[0][1] == "use a compact list"


def test_compiler_retains_passing_incumbent_and_replaces_failing_incumbent():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r, f"qf_{r}", "formal", embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal, polished, professional tone.", "formal complete sentences")],
        )
    for r in (3, 4):
        mem.ingest_feedback(
            r, f"qc_{r}", "concise", embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers concise and brief.", "4-5 complete sentences")],
        )

    good_incumbent = (
        "- Use a formal, polished, professional tone in complete sentences.\n"
        "- Keep answers concise and brief in 4-5 complete sentences.\n"
        "- Stay accurate on facts."
    )
    noisy_cand = (
        "- Use a formal tone with direct bullet answers.\n"
        "- Keep answers concise in 3-4 sentences.\n"
        "- Stay factual."
    )
    mem.current_rubric = good_incumbent
    mem.ltm_dirty = False

    compiler = DistillabilityCompiler(theta_cov=0.55, max_ent_ratio=0.45, min_concise_eos_rate=0.25)

    def probe_incumbent_better(cand, ctx):
        is_good = "prose" in cand["rubric"] or "complete sentences" in cand["rubric"]
        return {
            "m_adv": 0.10 if is_good else 0.08,
            "m_ent": 0.20,
            "teacher_eos_rate": 0.80,
            "teacher_mean_words": 120.0 if is_good else 95.0,
            "c_dist": 0.95 if is_good else 0.85,
        }

    res_keep = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=lambda p, n, d: [noisy_cand],
        probe_fn=probe_incumbent_better,
    )
    assert res_keep.passed_gates is True
    assert res_keep.rubric_text == good_incumbent

    # Now simulate post-shift where incumbent fails a gate (e.g. eos_rate=0 -> failing gate)
    bad_incumbent = (
        "- Provide comprehensive verbose explanations in every paragraph.\n"
        "- Elaborate thoroughly on every sub-point.\n"
        "- Stay accurate."
    )
    mem.current_rubric = bad_incumbent
    mem.ltm_dirty = True

    def probe_shift(cand, ctx):
        txt = cand["rubric"].lower()
        is_new = "concise" in txt and "formal" in txt
        return {
            "m_adv": 0.12 if is_new else -0.02,
            "m_ent": 0.20,
            "teacher_eos_rate": 0.85 if is_new else 0.0,
            "teacher_mean_words": 115.0,
            "c_dist": 0.95 if is_new else 0.10,
        }

    res_replace = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=lambda p, n, d: [good_incumbent],
        probe_fn=probe_shift,
    )
    assert res_replace.passed_gates is True
    assert res_replace.rubric_text == good_incumbent


def test_compiler_prompts_and_diagnostics_have_no_unfounded_numerical_or_format_priors():
    banned_fragments = (
        "3-4 sentences",
        "4-5 complete sentences",
        "105-135 words",
        "zero preamble",
        "action bullets",
        "plain dash bullets",
    )
    for tmpl in (CRITIQUE_EXTRACT_USER, EDIT_EXTRACT_USER, REWRITE_SINGLE_USER, COMPILER_USER_TEMPLATE):
        low = tmpl.lower()
        for frag in banned_fragments:
            assert frag not in low, f"Found banned prior {frag!r} in prompt template"

    captured_prompts: list[str] = []
    compiler = DistillabilityCompiler(theta_cov=0.55, max_ent_ratio=0.45, min_concise_eos_rate=0.25)
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r, f"qf_{r}", "formal", embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal, professional tone.", "formal register")],
        )
    for r in (3, 4):
        mem.ingest_feedback(
            r, f"qc_{r}", "concise", embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers concise.", "direct answers")],
        )

    def _cap_gen(prompt, n, diags):
        captured_prompts.append(prompt)
        return ["- Use a formal, professional tone.\n- Keep answers concise.\n- Stop directly after answering."]

    def _fail_once_probe(cand, ctx):
        eos = 0.0 if len(captured_prompts) == 1 else 0.90
        return {
            "m_adv": 0.10,
            "m_ent": 0.20,
            "teacher_eos_rate": eos,
            "teacher_mean_words": 80.0,
            "teacher_bullet_rate": 0.0,
            "c_dist": eos,
        }

    res = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=_cap_gen,
        probe_fn=_fail_once_probe,
    )
    assert res.did_rewrite is True
    assert res.passed_gates is True
    assert len(captured_prompts) == 2
    for prompt in captured_prompts:
        low = prompt.lower()
        for frag in banned_fragments:
            assert frag not in low, f"Found banned prior {frag!r} in generated compiler prompt"


def test_compiler_rejects_under_65_words_and_meta_prompt_leak():
    leak_65 = (
        "- Use vivid metaphors.\n"
        "- Limit output to 3-4 bullet points, under 65 words total.\n"
        "- Stay factually accurate."
    )
    fmt1, _, reason1 = parse_and_validate_rubric(leak_65)
    assert fmt1 is None and reason1 == "meta_prompt_leak"

    leak_prof = (
        "- Keep the entire profile brief and direct.\n"
        "- Avoid clichés.\n"
        "- Stay accurate."
    )
    fmt2, _, reason2 = parse_and_validate_rubric(leak_prof)
    assert fmt2 is None and reason2 == "meta_prompt_leak"


def test_compiler_blocks_plain_dash_bullets_meta_leak():
    leak_dash = (
        "- Use clear transitions.\n"
        "- Format the reply using plain dash bullets.\n"
        "- Stay factually accurate."
    )
    fmt, _, reason = parse_and_validate_rubric(leak_dash)
    assert fmt is None and reason == "meta_prompt_leak"


def test_compiler_hard_gate_retains_incumbent_and_downweights_failure():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r, f"qc_{r}", "concise", embedder=emb,
            extractor_fn=lambda c, ft: [("Keep answers concise.", "direct stopping")],
        )
    inc = "- Keep answers concise.\n- Stop directly after answering.\n- Stay accurate."
    mem.current_rubric = inc
    mem.ltm_dirty = False
    compiler = DistillabilityCompiler(theta_cov=0.55, max_ent_ratio=0.45, min_concise_eos_rate=0.25)

    def probe_all_fail(cand, ctx):
        return {
            "m_adv": -0.05,
            "m_ent": 0.60,
            "teacher_eos_rate": 0.10 if cand["rubric"] == inc else 0.0,
            "teacher_mean_words": 100.0,
            "c_dist": 0.10,
        }

    res = compiler.compile(
        model=None,
        tokenizer=None,
        embedder=emb,
        memory=mem,
        probe_buffer=[{"query": "Explain gravity."}],
        cand_generator_fn=lambda p, n, d: ["- Write long expansive essays.\n- Never shorten answers.\n- Be thorough."],
        probe_fn=probe_all_fail,
    )
    assert res.passed_gates is False
    assert res.confidence_weight <= 0.45
    assert res.failed_gates


def test_negation_stripping_prevents_false_wants_concise_on_creative_feedback():
    dims = set(infer_all_dimensions("Use longer, flowing sentences instead of concise summaries."))
    assert ("length", "concise") not in dims
    assert ("length", "verbose") in dims
    assert ("creativity", "literal") in infer_all_dimensions("Avoid metaphors and state strictly factual claims.")
    assert ("structure", "prose") in infer_all_dimensions("Write continuous prose with no bullets.")

    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r,
            f"q_crea_{r}",
            "Use vivid metaphors and flowing imagery instead of concise summaries.",
            embedder=emb,
            extractor_fn=lambda c, ft: [
                ("Use vivid metaphors and expressive imagery instead of concise summaries.", "flowing creative prose")
            ],
        )
    ctx = mem.build_compiler_context()
    assert ctx["wants_creative"] is True
    assert ctx["wants_concise"] is False


def test_stm_single_occurrence_does_not_pollute_core_rules_when_ltm_exists():
    emb = _MockEmbedder()
    mem = create_memory("evidence_dual_store", ltm_promote_count=2)
    for r in (1, 2):
        mem.ingest_feedback(
            r,
            f"qf_{r}",
            "formal",
            embedder=emb,
            extractor_fn=lambda c, ft: [("Use a formal professional tone.", "formal register")],
        )
    mem.ingest_feedback(
        3,
        "q_noise",
        "concise",
        embedder=emb,
        extractor_fn=lambda c, ft: [("Use flow diagrams for rock types.", "single topic quirk")],
    )
    ctx = mem.build_compiler_context()
    assert len(mem.ltm) == 1
    assert len(ctx["core_rules"]) == 1
    assert ctx["supporting_rules"] == []
    assert all("flow diagrams" not in r.lower() for r in ctx["core_rules"] + ctx["compiler_lines"])


def test_strip_source_proper_names_blocks_article_entity_leak():
    source = "In the 1990s, Yasser Arafat and bands like Nirvana shaped history alongside Bill Clinton."
    raw_rule = "Include specific figures (e.g., mentioning Yasser Arafat) and cultural icons like Nirvana in bullet summaries"
    cleaned = strip_source_proper_names(raw_rule, source)
    assert "Yasser Arafat" not in cleaned
    assert "Nirvana" not in cleaned
    assert "bullet summaries" in cleaned

