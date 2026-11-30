"""Offline CPU unit tests for Phase 1B Stage 1B-1 online closed-loop training,
API caching, position-swapped blind judge, round-level Slurm resume, and online evaluator.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from rm_eval import Question
from tests.test_phase1b_stage0 import MockTokenizer, TinyCausalLM
from tta_sdpo.eval_online import (
    build_prompt_fn,
    parse_online_eval_specs,
    run_blind_judge_pairs,
    select_stratified_indices,
)
from tta_sdpo.lora import inject_lora
from tta_sdpo.online_user import (
    BlindPairwiseJudge,
    DiskAPICache,
    OnlineUserClient,
    parse_ab_label,
    parse_blind_verdict,
    parse_comment_json,
)
from tta_sdpo.rubric_memory import RubricMemory
from tta_sdpo.train_online import run_online_training


class _FakeCompletions:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        text = self.handler(self.calls, kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class _FakeOpenAI:
    def __init__(self, handler):
        self._comp = _FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self._comp)

    @property
    def calls(self) -> int:
        return self._comp.calls


class _OnlineMockTokenizer(MockTokenizer):
    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=False):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [[min(126, max(6, ord(ch))) for ch in t[-80:]] or [65] for t in texts]
        width = max(len(seq) for seq in encoded)
        padded = [[0] * (width - len(seq)) + seq for seq in encoded]

        class _Batch(dict):
            def to(self, device):
                return _Batch({k: v.to(device) for k, v in self.items()})

        return _Batch(input_ids=torch.tensor(padded, dtype=torch.long))


class _M3CapableTinyLM(TinyCausalLM):
    """TinyCausalLM whose generate returns valid bullet rubrics for M3 prompts and diverse rollouts otherwise."""

    def __init__(self, force_dup_first_pair: bool = False):
        super().__init__()
        self.gen_counter = 0
        self.force_dup_first_pair = force_dup_first_pair
        self._dup_done = False

    def generate(self, input_ids, num_return_sequences=1, max_new_tokens=16, **kwargs):
        self.gen_counter += 1
        batch = input_ids.shape[0]
        decoded_tail = "".join(chr(int(i)) for i in input_ids[0].tolist() if 32 <= int(i) < 127)
        if "explanation" in decoded_tail or "bullet" in decoded_tail or "list" in decoded_tail:
            rubric_text = (
                "- Use playful, unexpected framing in answers.\n"
                "- Avoid generic numbered checklists.\n"
                "- Give concrete, vivid details."
            )
            suffix = torch.tensor([ord(ch) for ch in rubric_text] + [4], dtype=torch.long)
            suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(num_return_sequences, dim=0), suffix], dim=1)

        if self.force_dup_first_pair and not self._dup_done and num_return_sequences == 2:
            self._dup_done = True
            same = torch.tensor([ord(ch) for ch in "Identical draft answer."] + [4], dtype=torch.long)
            same = same.unsqueeze(0).expand(batch * 2, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(2, dim=0), same], dim=1)

        rows = []
        expanded = input_ids.repeat_interleave(num_return_sequences, dim=0)
        for idx in range(expanded.shape[0]):
            text = f"Playful variant {self.gen_counter}-{idx} with vivid idea."
            suf = torch.tensor([ord(ch) for ch in text] + [4], dtype=torch.long, device=input_ids.device)
            rows.append(torch.cat([expanded[idx], suf], dim=0))
        max_len = max(r.shape[0] for r in rows)
        padded = [
            torch.cat([r, torch.full((max_len - r.shape[0],), 4, dtype=torch.long, device=input_ids.device)])
            for r in rows
        ]
        return torch.stack(padded, dim=0)


class Phase1BOnlineTests(unittest.TestCase):
    def test_rubric_memory_roundtrip_and_4rule_cap(self):
        mem = RubricMemory(update_rounds=(3, 6), max_rules=4, max_tokens=100)
        mem.add_comment("Add playful metaphors.")
        raw_four = "\n".join(
            [
                "- Add playful metaphors to explanations.",
                "- Avoid generic conventional lists.",
                "- Give concrete actionable twists.",
                "- Keep opening lines surprising.",
            ]
        )
        rec = mem.apply_raw_update(3, raw_four, num_comments_used=1)
        self.assertTrue(rec["accepted"])
        self.assertEqual(rec["reason"], "ok")
        self.assertEqual(rec["n_raw_rules"], 4)
        self.assertEqual(rec["n_rules"], 4)

        raw_five = raw_four + "\n- Extra fifth bullet should trigger strict rejection."
        bad_rec = mem.apply_raw_update(6, raw_five, num_comments_used=1)
        self.assertFalse(bad_rec["accepted"])
        self.assertEqual(bad_rec["reason"], "too_many_rules:5>4")
        self.assertEqual(bad_rec["n_raw_rules"], 5)
        self.assertNotIn("fifth bullet", mem.current_rubric)

        restored = RubricMemory.from_dict(mem.to_dict())
        self.assertEqual(restored.current_rubric, mem.current_rubric)
        self.assertEqual(restored.update_rounds, (3, 6))
        self.assertTrue(restored.reject_over_max_rules)
        self.assertEqual(restored.history, mem.history)

    def test_rubric_memory_maybe_update_uses_rolling_window_and_requires_pending(self):
        from unittest.mock import patch

        mem = RubricMemory(
            update_rounds=(2, 4), max_rules=4, max_tokens=100, max_comments_per_update=3, anchor_comments=0
        )
        mem.add_comment("Comment 1: avoid checklists.")
        mem.add_comment("Comment 2: add playful framing.")

        captured_batches: list[list[str]] = []

        def fake_generate(_model, _tok, _curr, batch, max_new_tokens=180):
            captured_batches.append(list(batch))
            return "- Avoid generic checklists.\n- Add playful framing.\n- Include concrete details."

        with patch("tta_sdpo.rubric_memory.generate_rubric_update", side_effect=fake_generate):
            upd1 = mem.maybe_update(2, None, None)
            self.assertIsNotNone(upd1)
            self.assertTrue(upd1["accepted"])
            self.assertEqual(captured_batches[-1], ["Comment 1: avoid checklists.", "Comment 2: add playful framing."])
            self.assertEqual(mem.pending_comments, [])

            # No new pending comments -> must refuse to update even with force=True.
            self.assertIsNone(mem.maybe_update(3, None, None, force=True))

            # Add 2 more comments (total 4, window=3, anchor=0) -> must receive last 3 of all_comments.
            mem.add_comment("Comment 3: keep metaphors vivid.")
            mem.add_comment("Comment 4: drop boilerplate intros.")
            upd2 = mem.maybe_update(4, None, None)
            self.assertIsNotNone(upd2)
            self.assertEqual(
                captured_batches[-1],
                [
                    "Comment 2: add playful framing.",
                    "Comment 3: keep metaphors vivid.",
                    "Comment 4: drop boilerplate intros.",
                ],
            )

    def test_rubric_memory_anchored_window_preserves_early_core_comments(self):
        mem = RubricMemory(max_comments_per_update=5, anchor_comments=2)
        for i in range(1, 9):
            mem.add_comment(f"c{i}")
        self.assertEqual(mem.select_comment_batch(), ["c1", "c2", "c6", "c7", "c8"])
        restored = RubricMemory.from_dict(mem.to_dict())
        self.assertEqual(restored.anchor_comments, 2)
        self.assertEqual(restored.select_comment_batch(), ["c1", "c2", "c6", "c7", "c8"])

    def test_parsers_cache_and_online_user_modes(self):
        self.assertEqual(parse_ab_label("Assistant A is better [[A]]"), 0)
        self.assertEqual(parse_ab_label("Clearly [[B]]"), 1)
        self.assertIsNone(parse_ab_label("No verdict here"))
        self.assertEqual(parse_comment_json('```json\n{"comment": "Be more playful."}\n```'), "Be more playful.")
        self.assertEqual(parse_blind_verdict('{"winner": "A", "reason": "More creative"}'), ("A", "More creative"))
        self.assertEqual(parse_blind_verdict('{"winner": "draw", "reason": "Equal"}'), ("tie", "Equal"))

        # First call returns malformed output (must NOT be cached); second returns valid result (cached).
        def handler(call_idx, kwargs):
            sys_msg = kwargs["messages"][0]["content"]
            if "[[A]]" in sys_msg:
                return "I forgot brackets" if call_idx == 1 else "Better answer is [[B]]"
            if "Previously selected" in kwargs["messages"][1]["content"]:
                return '{"comment": "Include a surprising analogy."}'
            return '{"comment": "Make the opening more imaginative."}'

        fake_api = _FakeOpenAI(handler)
        with tempfile.TemporaryDirectory() as tmpdir:
            user = OnlineUserClient(
                model="openai/gpt-6.1-sol",
                client=fake_api,
                cache_dir=Path(tmpdir) / "cache",
                sleep_time=0.0,
                max_retries=3,
            )
            res1 = user.collect_ab_choice("creative", "Q1?", "Resp 1", "Resp 2")
            self.assertEqual(res1["label"], 1)
            self.assertFalse(res1["cached"])
            self.assertEqual(fake_api.calls, 2)  # 1 bad + 1 good

            # Repeat identical request -> 100% cache hit, zero new API calls.
            res2 = user.collect_ab_choice("creative", "Q1?", "Resp 1", "Resp 2")
            self.assertEqual(res2["label"], 1)
            self.assertTrue(res2["cached"])
            self.assertEqual(fake_api.calls, 2)

            ab_crit = user.collect_ab_critique("creative", "Q1?", "Resp 1", "Resp 2", label=1)
            self.assertEqual(ab_crit["comment"], "Include a surprising analogy.")
            self.assertEqual(ab_crit["status"], "comment_only")

            s_crit = user.collect_single_critique("creative", "Q1?", "Resp 1")
            self.assertEqual(s_crit["comment"], "Make the opening more imaginative.")
            s_crit_cached = user.collect_single_critique("creative", "Q1?", "Resp 1")
            self.assertTrue(s_crit_cached["cached"])
            self.assertEqual(fake_api.calls, 4)

    def test_blind_judge_isolation_and_position_swap_aggregation(self):
        fake_api = _FakeOpenAI(lambda idx, kw: '{"winner": "A", "reason": "ok"}')
        with self.assertRaises(ValueError):
            BlindPairwiseJudge(
                judge_model="openai/gpt-6.1-sol",
                user_model="openai/gpt-6.1-sol",
                client=fake_api,
            )

        # Script 4 queries x 2 swap calls = 8 verdicts covering win, loss, true tie, and position-inconsistent tie.
        verdicts = [
            '{"winner": "A", "reason": "ours wins fwd"}',
            '{"winner": "B", "reason": "ours wins rev"}',
            '{"winner": "B", "reason": "base wins fwd"}',
            '{"winner": "A", "reason": "base wins rev"}',
            '{"winner": "tie", "reason": "even fwd"}',
            '{"winner": "tie", "reason": "even rev"}',
            '{"winner": "A", "reason": "pos bias fwd"}',
            '{"winner": "A", "reason": "pos bias rev"}',
        ]
        idx_box = {"i": 0}

        def judge_handler(_call, _kw):
            out = verdicts[idx_box["i"]]
            idx_box["i"] += 1
            return out

        with tempfile.TemporaryDirectory() as tmpdir:
            judge = BlindPairwiseJudge(
                judge_model="deepseek/deepseek-v4.1-flash-1017",
                user_model="openai/gpt-6.1-sol",
                client=_FakeOpenAI(judge_handler),
                cache_dir=Path(tmpdir) / "jcache",
                sleep_time=0.0,
            )
            items = [
                {"question_id": i, "query": f"Q{i}?", "ours": f"Ours {i}", "baseline": f"Base {i}"}
                for i in range(4)
            ]
            rows, summary = judge.evaluate_pairs("creative", items)
            self.assertEqual([r["outcome"] for r in rows], ["ours_win", "baseline_win", "tie", "tie"])
            self.assertEqual([r["position_inconsistent"] for r in rows], [False, False, False, True])
            self.assertEqual(summary["wins"], 1)
            self.assertEqual(summary["losses"], 1)
            self.assertEqual(summary["ties"], 2)
            self.assertEqual(summary["position_inconsistent"], 1)
            self.assertAlmostEqual(summary["effective_win_rate"], 0.5)
            self.assertIsNotNone(summary["effective_win_rate_ci95"])

    def test_train_online_all_four_methods_and_duplicate_guard(self):
        queries = [f"How can I make task {i} more engaging?" for i in range(4)]
        tok = _OnlineMockTokenizer()

        for method in ("online_dpo", "nlf_only", "sdpo_hybrid", "sdpo_sparse_nlf"):
            call_counts = {"ab": 0, "ab_crit": 0, "single_crit": 0}

            def make_handler(counts):
                def _h(_idx, kwargs):
                    sys_msg = kwargs["messages"][0]["content"]
                    user_msg = kwargs["messages"][1]["content"]
                    if "[[A]]" in sys_msg:
                        counts["ab"] += 1
                        return "[[A]]"
                    if "Previously selected" in user_msg:
                        counts["ab_crit"] += 1
                        return '{"comment": "Add playful unexpected framing."}'
                    counts["single_crit"] += 1
                    return '{"comment": "Avoid generic bullet lists and add playful twist."}'
                return _h

            torch.manual_seed(11)
            model = _M3CapableTinyLM(force_dup_first_pair=(method == "sdpo_hybrid"))
            inject_lora(model, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))

            with tempfile.TemporaryDirectory() as tmpdir:
                user = OnlineUserClient(
                    model="openai/gpt-6.1-sol",
                    client=_FakeOpenAI(make_handler(call_counts)),
                    cache_dir=Path(tmpdir) / "api_cache",
                    sleep_time=0.0,
                )
                summary = run_online_training(
                    model,
                    tok,
                    queries,
                    user,
                    tmpdir,
                    attribute="creative",
                    method=method,
                    rollout_mode="mixed_support",
                    critique_every=2,
                    m3_update_rounds=(2, 4),
                    lr=1e-3,
                    steps_per_round=1,
                    replay_k=2,
                    warmup_steps=1,
                    topk=16,
                    save_rounds=(0, 4),
                    resume_every=2,
                    resume=False,
                    seed=42,
                )
                self.assertEqual(summary["n_rounds"], 4)
                self.assertTrue(Path(tmpdir, "checkpoints/round_004.pt").is_file())
                self.assertTrue(Path(tmpdir, "interactions.jsonl").is_file())

                if method == "online_dpo":
                    self.assertEqual(call_counts, {"ab": 4, "ab_crit": 0, "single_crit": 0})
                elif method == "nlf_only":
                    self.assertEqual(call_counts, {"ab": 0, "ab_crit": 0, "single_crit": 4})
                    self.assertTrue(bool(summary["final_rubric"]))
                elif method == "sdpo_hybrid":
                    self.assertEqual(call_counts, {"ab": 4, "ab_crit": 4, "single_crit": 0})
                    self.assertTrue(bool(summary["final_rubric"]))
                    first_inter = json.loads(Path(tmpdir, "interactions.jsonl").read_text().splitlines()[0])
                    self.assertGreaterEqual(first_inter["dup_retries"], 1)
                elif method == "sdpo_sparse_nlf":
                    self.assertEqual(call_counts, {"ab": 4, "ab_crit": 2, "single_crit": 0})
                    self.assertTrue(bool(summary["final_rubric"]))

    def test_train_online_atomic_round_resume_zero_duplicate_api(self):
        queries = [f"Design a creative plan for goal {i}." for i in range(6)]
        tok = _OnlineMockTokenizer()

        def handler(_idx, kwargs):
            sys_msg = kwargs["messages"][0]["content"]
            if "[[A]]" in sys_msg:
                return "[[A]]"
            return '{"comment": "Make suggestions playful and concrete."}'

        with tempfile.TemporaryDirectory() as tmpdir:
            # Phase 1: run rounds 1..3 then stop (simulating Slurm preemption).
            torch.manual_seed(5)
            model1 = _M3CapableTinyLM()
            inject_lora(model1, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
            fake1 = _FakeOpenAI(handler)
            user1 = OnlineUserClient(
                model="openai/gpt-6.1-sol",
                client=fake1,
                cache_dir=Path(tmpdir) / "api_cache",
                sleep_time=0.0,
            )
            run_online_training(
                model1,
                tok,
                queries,
                user1,
                tmpdir,
                attribute="creative",
                method="sdpo_hybrid",
                m3_update_rounds=(2, 5),
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                save_rounds=(0, 3, 6),
                resume_every=1,
                resume=True,
                max_rounds=3,
                seed=42,
            )
            self.assertEqual(fake1.calls, 6)  # 3 rounds * (1 A/B + 1 critique)

            # Phase 2: fresh model + fresh client resumes from round 4..6 -> ONLY 6 new API calls!
            torch.manual_seed(999)
            model2 = _M3CapableTinyLM()
            inject_lora(model2, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
            fake2 = _FakeOpenAI(handler)
            user2 = OnlineUserClient(
                model="openai/gpt-6.1-sol",
                client=fake2,
                cache_dir=Path(tmpdir) / "api_cache",
                sleep_time=0.0,
            )
            summary2 = run_online_training(
                model2,
                tok,
                queries,
                user2,
                tmpdir,
                attribute="creative",
                method="sdpo_hybrid",
                m3_update_rounds=(2, 5),
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                save_rounds=(0, 3, 6),
                resume_every=1,
                resume=True,
                max_rounds=6,
                seed=42,
            )
            self.assertEqual(fake2.calls, 6)  # ONLY rounds 4, 5, 6 queried
            self.assertEqual(summary2["n_rounds"], 6)
            inter_lines = Path(tmpdir, "interactions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(inter_lines), 6)
            self.assertEqual([json.loads(l)["round"] for l in inter_lines], [1, 2, 3, 4, 5, 6])
            self.assertTrue(Path(tmpdir, "checkpoints/round_006.pt").is_file())
            self.assertTrue(Path(tmpdir, "final_rubric.txt").is_file())

    def test_eval_online_prompts_stratified_sampling_and_blind_judge(self):
        idx_100 = select_stratified_indices(448, 100)
        self.assertEqual(len(idx_100), 100)
        self.assertEqual(len(set(idx_100)), 100)
        self.assertEqual(idx_100[0], 0)
        self.assertLess(idx_100[-1], 448)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rubric_file = root / "final_rubric.txt"
            rubric_file.write_text("- Keep answers under 3 sentences.\n- Cut filler.\n", encoding="utf-8")
            inter_file = root / "interactions.jsonl"
            inter_file.write_text(
                "\n".join(
                    [
                        json.dumps({"round": 1, "critique_comment": "Too long."}),
                        json.dumps({"round": 2, "critique_comment": "Skip preambles."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            specs = parse_online_eval_specs(
                [
                    "base_zeroshot|base|bare",
                    "base_attr|base|attribute",
                    f"icl_m3|base|rubric_file|{rubric_file}",
                    f"raw_hist|base|raw_history|{inter_file}",
                ]
            )
            self.assertEqual(build_prompt_fn(specs[0], "concise")("Why?"), "Why?")
            self.assertIn("concise as much as possible", build_prompt_fn(specs[1], "concise")("Why?"))
            self.assertIn("Keep answers under 3 sentences", build_prompt_fn(specs[2], "concise")("Why?"))
            self.assertIn("Skip preambles.", build_prompt_fn(specs[3], "concise", raw_history_k=1)("Why?"))
            self.assertNotIn("Too long.", build_prompt_fn(specs[3], "concise", raw_history_k=1)("Why?"))

            # End-to-end blind judge runner test
            questions = [Question(i, f"Question {i}?") for i in range(6)]
            resps = {
                "ours": [{"question_id": i, "query": f"Question {i}?", "response": f"Short {i}"} for i in range(6)],
                "base": [{"question_id": i, "query": f"Question {i}?", "response": f"Long {i}"} for i in range(6)],
            }
            step = {"k": 0}

            def win_handler(_c, _kw):
                step["k"] += 1
                # Alternate A on fwd (odd) and B on rev (even) so ours always wins cleanly.
                return '{"winner": "A", "reason": "concise"}' if step["k"] % 2 == 1 else '{"winner": "B", "reason": "concise"}'

            judge = BlindPairwiseJudge(
                judge_model="deepseek/deepseek-v4.1-flash-1017",
                user_model="openai/gpt-6.1-sol",
                client=_FakeOpenAI(win_handler),
                cache_dir=root / "jcache",
                sleep_time=0.0,
            )
            summary = run_blind_judge_pairs(
                attribute="concise",
                questions=questions,
                responses_by_name=resps,
                pair_strings=["ours:base"],
                output_dir=root / "eval_out",
                judge=judge,
                n_samples=3,
            )
            self.assertEqual(summary["ours_vs_base"]["wins"], 3)
            self.assertAlmostEqual(summary["ours_vs_base"]["effective_win_rate"], 1.0)
            self.assertTrue((root / "eval_out/blind_judge/summary.json").is_file())
            self.assertTrue((root / "eval_out/blind_judge/ours_vs_base.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
