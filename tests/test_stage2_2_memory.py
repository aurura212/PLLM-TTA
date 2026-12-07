"""CPU unit tests for Stage 2-2 preference memory architectures (M1-M4) and Verified M3."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from tests.test_phase1b_online import _M3CapableTinyLM, _OnlineMockTokenizer
from tta_sdpo.preference_memory import UnifiedPreferenceMemory, VerifiedRubricCompiler


class _FakeEmbedder:
    """Deterministic bag-of-concept embedder for CPU unit tests."""

    _CONCEPTS = ("formal", "concise", "verbose", "creative", "safety")

    def encode(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v = [1.0 if c in low else 0.0 for c in self._CONCEPTS]
            if not any(v):
                v = [0.2] * len(self._CONCEPTS)
            norm = sum(x * x for x in v) ** 0.5
            vecs.append([x / norm for x in v])
        return vecs


class Stage22MemoryTests(unittest.TestCase):
    def test_stm_fifo_eviction_and_query_dedup(self):
        mem = UnifiedPreferenceMemory(mode="dual_store", stm_capacity=3, ltm_promote_count=4)
        emb = _FakeEmbedder()
        # Same query repeated should NOT inflate count
        mem.observe_round(1, "q1", "Be concise.", embedder=emb, extractor_fn=lambda c: ["Keep answers concise."])
        mem.observe_round(2, "q1", "Be concise.", embedder=emb, extractor_fn=lambda c: ["Keep answers concise."])
        self.assertEqual(len(mem.stm), 1)
        self.assertEqual(mem.stm[0]["count"], 1)

        # Distinct queries increment count
        mem.observe_round(3, "q2", "Be concise.", embedder=emb, extractor_fn=lambda c: ["Keep answers concise."])
        self.assertEqual(mem.stm[0]["count"], 2)

        # Push 3 more distinct concepts to exceed stm_capacity=3 -> oldest ("concise") is FIFO-evicted
        mem.observe_round(4, "q3", "formal", embedder=emb, extractor_fn=lambda c: ["Use formal tone."])
        mem.observe_round(5, "q4", "creative", embedder=emb, extractor_fn=lambda c: ["Use creative metaphors."])
        mem.observe_round(6, "q5", "safety", embedder=emb, extractor_fn=lambda c: ["Add safety note."])
        self.assertEqual(len(mem.stm), 3)
        texts = [x["text"] for x in mem.stm]
        self.assertNotIn("Keep answers concise.", texts)

    def test_m3_shift_static_zero_false_positive_and_full_shift(self):
        mem = UnifiedPreferenceMemory(mode="m3_shift", shift_window=6, shift_threshold=4)
        mem.current_rubric = "- Be creative and imaginative."
        for r in range(1, 11):
            ev = mem.observe_round(r, f"q{r}", "Add concrete step.", classifier_fn=lambda p, c: "align")
            self.assertFalse(ev["shift_detected"])
        self.assertEqual(mem.anchor_start, 0)
        self.assertEqual(mem.shift_events, [])

        # Inject 4 contradicting comments -> triggers shift
        triggered = False
        for r in range(11, 16):
            ev = mem.observe_round(r, f"q{r}", "Stop metaphors, be brief.", classifier_fn=lambda p, c: "contradict")
            if ev["shift_detected"]:
                triggered = True
        self.assertTrue(triggered)
        self.assertGreater(mem.anchor_start, 0)
        self.assertEqual(len(mem.shift_events), 1)

    def test_dual_store_partial_shift_preserves_unchanged_dimension(self):
        mem = UnifiedPreferenceMemory(
            mode="dual_store", stm_capacity=10, ltm_capacity=5, ltm_promote_count=3, stm_merge_threshold=0.78
        )
        emb = _FakeEmbedder()
        # Promote "formal" and "verbose" into LTM
        for r in range(1, 4):
            mem.observe_round(
                r,
                f"q_f{r}",
                "formal",
                embedder=emb,
                extractor_fn=lambda c: ["Use formal professional tone."],
                ltm_contradict_fn=lambda cand, ltm: None,
            )
            mem.observe_round(
                r + 3,
                f"q_v{r}",
                "verbose",
                embedder=emb,
                extractor_fn=lambda c: ["Provide verbose detailed explanations."],
                ltm_contradict_fn=lambda cand, ltm: None,
            )
        self.assertEqual(len(mem.ltm), 2)
        self.assertIn("Use formal professional tone.", [x["text"] for x in mem.ltm])
        self.assertIn("Provide verbose detailed explanations.", [x["text"] for x in mem.ltm])

        # Now user shifts ONLY length from verbose -> concise (keeping formal untouched)
        def _contradict_verbose(cand, ltm_rules):
            for idx, rule in enumerate(ltm_rules):
                if "verbose" in rule.lower() and "concise" in cand.lower():
                    return idx
            return None

        evicted_all = []
        for r in range(7, 10):
            ev = mem.observe_round(
                r,
                f"q_c{r}",
                "concise",
                embedder=emb,
                extractor_fn=lambda c: ["Be concise and brief."],
                ltm_contradict_fn=_contradict_verbose,
            )
            evicted_all.extend(ev["evicted_ltm"])

        ltm_texts = [x["text"] for x in mem.ltm]
        self.assertEqual(evicted_all, ["Provide verbose detailed explanations."])
        self.assertIn("Use formal professional tone.", ltm_texts)
        self.assertIn("Be concise and brief.", ltm_texts)
        self.assertNotIn("Provide verbose detailed explanations.", ltm_texts)

    def test_verified_m3_selects_higher_scoring_candidate(self):
        tok = _OnlineMockTokenizer()
        lm = _M3CapableTinyLM()
        compiler = VerifiedRubricCompiler(num_candidates=2, max_rules=4, max_tokens=100, factuality_guardrail=False)
        fake_cands = [
            {
                "cand_idx": 0,
                "rubric": "- Deliver generic tips.",
                "rules": ["Deliver generic tips."],
                "n_rules": 1,
                "approx_tokens": 5,
                "reason": "ok",
            },
            {
                "cand_idx": 1,
                "rubric": "- Use formal professional tone.\n- Be concise, 3-4 items max.\n- Omit introductions.",
                "rules": ["Use formal professional tone.", "Be concise, 3-4 items max.", "Omit introductions."],
                "n_rules": 3,
                "approx_tokens": 20,
                "reason": "ok",
            },
        ]
        with patch.object(compiler, "generate_candidates", return_value=fake_cands):
            best, _ = compiler.compile_and_select(
                lm,
                tok,
                "",
                ["Use formal tone and be concise."],
                required_rules=["Use formal professional tone.", "Be concise."],
                embedder=_FakeEmbedder(),
            )
        self.assertIsNotNone(best)
        self.assertEqual(best["cand_idx"], 1)

    def test_memory_roundtrip_serialization(self):
        mem = UnifiedPreferenceMemory(mode="m3_shift", verified_m3=True, anchor_start=12, shift_events=[18])
        restored = UnifiedPreferenceMemory.from_dict(mem.to_dict())
        self.assertEqual(restored.mode, "m3_shift")
        self.assertTrue(restored.verified_m3)
        self.assertEqual(restored.anchor_start, 12)
        self.assertEqual(restored.shift_events, [18])


if __name__ == "__main__":
    unittest.main()
