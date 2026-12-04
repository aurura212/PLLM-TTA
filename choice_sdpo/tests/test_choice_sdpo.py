"""Offline CPU unit tests for isolated Choice-SDPO package."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_phase1b_online import _FakeOpenAI, _OnlineMockTokenizer
from tests.test_phase1b_stage0 import TinyCausalLM
from tta_sdpo.lora import inject_lora
from tta_sdpo.online_user import OnlineUserClient

from choice_sdpo.dim_scorer import (
    ARMORM_19_ATTRIBUTES,
    ArmoRM19DimScorer,
    LLMSelf19DimScorer,
    aggregate_dim_preferences,
    ensure_dim_scores_cached,
    eval_linear_bt_accuracy,
    format_dim_summary_for_rubric,
    parse_self_19d_json,
)
from choice_sdpo.explorer import (
    DisagreementExplorer,
    RubricConstrainedExplorer,
    build_orthogonal_projector,
    sherman_morrison_update,
)
from choice_sdpo.rubric import (
    ChoiceRubricMemory,
    build_choice_m3_messages,
    build_choice_note_messages,
    build_interval_update_rounds,
)
from choice_sdpo.train import compute_choice_sample_losses, compute_sdpo_confidence_weight, run_choice_training
from choice_sdpo.verifier import (
    batched_mean_logprobs,
    score_rubric_on_pairs,
    select_verified_rubric_and_committee,
)


class _ChoiceMockTokenizer(_OnlineMockTokenizer):
    def decode(self, ids, skip_special_tokens=False):
        if list(ids) == [5]:
            return "\n"
        return "".join(chr(int(i)) for i in ids if int(i) == 10 or 32 <= int(i) < 127)

    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=False):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [[min(126, max(6, ord(ch))) for ch in t[-260:]] or [65] for t in texts]
        width = max(len(seq) for seq in encoded)
        padded = [[0] * (width - len(seq)) + seq for seq in encoded]

        class _Batch(dict):
            def to(self, device):
                return _Batch({k: v.to(device) for k, v in self.items()})

        return _Batch(input_ids=torch.tensor(padded, dtype=torch.long))


class _ChoiceM3CapableTinyLM(TinyCausalLM):
    """TinyCausalLM supporting causal context, Choice-M3 induction, format-retry, and rollouts."""

    def __init__(self, fail_first_m3: bool = False):
        super().__init__()
        self.gen_counter = 0
        self.fail_first_m3 = fail_first_m3
        self.m3_calls = 0

    def forward(self, input_ids, use_cache=False, output_hidden_states=False):
        h = self.embed(input_ids)
        h = h + self.o_proj(torch.tanh(self.q_proj(h)))
        positions = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        ctx = h.cumsum(dim=1) / positions
        out_h = h + 0.35 * ctx
        logits = self.lm_head(out_h)
        if output_hidden_states:
            return __import__("types").SimpleNamespace(logits=logits, hidden_states=(out_h,))
        return __import__("types").SimpleNamespace(logits=logits)

    def generate(self, input_ids, num_return_sequences=1, max_new_tokens=16, **kwargs):
        self.gen_counter += 1
        batch = input_ids.shape[0]
        decoded_tail = "".join(chr(int(i)) for i in input_ids[0].tolist() if 32 <= int(i) < 127)
        is_19d_score = (
            "Rate the Assistant Response below on each of the 19 dimensions" in decoded_tail
            or "mapping all 19 exact dimension keys" in decoded_tail
        )
        is_note = "transferable writing style or strategy" in decoded_tail
        is_consolidate = "[Draft Guidelines]" in decoded_tail or "Condense and merge" in decoded_tail
        is_m3 = (
            "Accumulated Choice Style Observations" in decoded_tail
            or "Quantitative 19-Attribute Preference Evidence" in decoded_tail
            or ("no introduction, title, or explanation" in decoded_tail and not is_consolidate)
        )
        if is_19d_score:
            import json

            scores = {k: (2.0 if "verbosity" in k else 4.2) for k in ARMORM_19_ATTRIBUTES[:14]}
            for k in ARMORM_19_ATTRIBUTES[14:]:
                scores[k] = None
            json_text = json.dumps(scores)
            suffix = torch.tensor([ord(ch) for ch in json_text] + [4], dtype=torch.long)
            suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(num_return_sequences, dim=0), suffix], dim=1)
        if is_note:
            note_text = "Chosen uses playful vivid metaphors instead of dry conventional phrasing."
            suffix = torch.tensor([ord(ch) for ch in note_text] + [4], dtype=torch.long)
            suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(num_return_sequences, dim=0), suffix], dim=1)
        if is_consolidate:
            rubric_text = (
                "- Use playful metaphors and unexpected framing.\n"
                "- Avoid generic numbered checklists.\n"
                "- Provide concrete imaginative details."
            )
            suffix = torch.tensor([ord(ch) for ch in rubric_text] + [4], dtype=torch.long)
            suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(num_return_sequences, dim=0), suffix], dim=1)
        if is_m3:
            self.m3_calls += 1
            if self.fail_first_m3 and self.m3_calls == 1:
                rubric_text = "\n".join(f"- Rule {i} is overly detailed for testing." for i in range(1, 6))
            elif kwargs.get("do_sample"):
                variants = [
                    "- Include unexpected imagery and storytelling.\n- Avoid dry boilerplate lists.\n- Ground advice in vivid examples.",
                    "- Keep prose crisp and direct.\n- Skip introductory filler.\n- Highlight concrete takeaways.",
                ]
                rubric_text = variants[self.m3_calls % len(variants)]
            else:
                rubric_text = (
                    "- Use playful metaphors and unexpected framing.\n"
                    "- Avoid generic numbered checklists.\n"
                    "- Provide concrete imaginative details."
                )
            suffix = torch.tensor([ord(ch) for ch in rubric_text] + [4], dtype=torch.long)
            suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
            return torch.cat([input_ids.repeat_interleave(num_return_sequences, dim=0), suffix], dim=1)

        rows = []
        expanded = input_ids.repeat_interleave(num_return_sequences, dim=0)
        for idx in range(expanded.shape[0]):
            text = f"Creative variant {self.gen_counter}-{idx} with vivid idea."
            suf = torch.tensor([ord(ch) for ch in text] + [4], dtype=torch.long, device=input_ids.device)
            rows.append(torch.cat([expanded[idx], suf], dim=0))
        max_len = max(r.shape[0] for r in rows)
        padded = [
            torch.cat([r, torch.full((max_len - r.shape[0],), 4, dtype=torch.long, device=input_ids.device)])
            for r in rows
        ]
        return torch.stack(padded, dim=0)


class ChoiceSDPOTests(unittest.TestCase):
    def test_build_interval_update_rounds(self):
        self.assertEqual(build_interval_update_rounds(3, 10), (3, 6, 9))
        self.assertEqual(build_interval_update_rounds(5, 100)[0], 5)
        self.assertEqual(build_interval_update_rounds(5, 100)[-1], 100)
        self.assertEqual(len(build_interval_update_rounds(10, 100)), 10)
        self.assertEqual(build_interval_update_rounds(20, 100), (20, 40, 60, 80, 100))
        self.assertEqual(build_interval_update_rounds(50, 100), (50, 100))

    def test_choice_rubric_memory_anchored_window(self):
        mem = ChoiceRubricMemory(
            induction_mode="contrastive",
            update_rounds=(10, 20, 30),
            max_pairs_per_update=20,
            anchor_pairs=8,
        )
        for i in range(1, 31):
            mem.add_choice(i, f"Question {i}", f"Chosen {i}", f"Rejected {i}")
        batch = mem.select_choice_batch()
        self.assertEqual(len(batch), 20)
        self.assertEqual([b["round"] for b in batch[:8]], list(range(1, 9)))
        self.assertEqual([b["round"] for b in batch[8:]], list(range(19, 31)))

    def test_contrastive_vs_chosen_only_prompt_isolation(self):
        rec = {"round": 1, "query": "How to cook pasta?", "chosen": "Use salt.", "rejected": "Generic list."}
        c_msgs = build_choice_note_messages(rec, induction_mode="contrastive")
        o_msgs = build_choice_note_messages(rec, induction_mode="chosen_only")

        self.assertIn("Chosen: Use salt.", c_msgs[1]["content"])
        self.assertIn("Rejected: Generic list.", c_msgs[1]["content"])
        self.assertIn("Selected Answer: Use salt.", o_msgs[1]["content"])
        self.assertNotIn("Rejected:", o_msgs[1]["content"])
        self.assertNotIn("Generic list.", o_msgs[1]["content"])

        syn_msgs = build_choice_m3_messages("", ["Use vivid metaphors."])
        self.assertIn("1. Use vivid metaphors.", syn_msgs[1]["content"])

    def test_format_retry_recovers_deterministic(self):
        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM(fail_first_m3=True)
        mem = ChoiceRubricMemory(
            induction_mode="contrastive",
            update_rounds=(5,),
            enable_format_retry=True,
        )
        for r in range(1, 6):
            mem.add_choice(r, f"Q{r}", f"Good {r}", f"Bad {r}")
        evt = mem.maybe_update(5, lm, tok)
        self.assertIsNotNone(evt)
        assert evt is not None
        self.assertTrue(evt["accepted"])
        self.assertTrue(evt["retry_used"])
        self.assertEqual(evt["n_rules"], 3)

    def test_asymmetric_v_matrix_suppresses_bad_and_gates_compliance(self):
        explorer = RubricConstrainedExplorer(
            proj_dim=8,
            lambda_reg=1.0,
            gamma_ok=1.0,
            gamma_bad=5.0,
            gate_kappa=10.0,
            feasible_margin=0.05,
            rubric_floor=0.0,
        )
        explorer.ensure_initialized(8)
        assert explorer.v_inv is not None

        phi_arm1 = torch.zeros(8, dtype=torch.float64)
        phi_arm1[0] = 1.0
        arm1 = {"text": "arm1", "source": "arm1", "phi": phi_arm1, "s_rubric": 0.05}

        phi_bad = torch.zeros(8, dtype=torch.float64)
        phi_bad[1] = 1.0
        bad_cand = {"text": "bad_c", "source": "onpolicy", "phi": phi_bad, "s_rubric": -0.4}

        phi_ok_explored = torch.zeros(8, dtype=torch.float64)
        phi_ok_explored[2] = 1.0
        explorer.v_inv = sherman_morrison_update(explorer.v_inv, phi_ok_explored - phi_arm1, 1.0)

        phi_ok_fresh = torch.zeros(8, dtype=torch.float64)
        phi_ok_fresh[3] = 1.0
        fresh_cand = {"text": "fresh_c", "source": "rubric_guided", "phi": phi_ok_fresh, "s_rubric": 0.35}
        stale_cand = {"text": "stale_c", "source": "onpolicy", "phi": phi_ok_explored, "s_rubric": 0.35}

        best, telemetry = explorer.select_exploration_arm(
            arm1, [bad_cand, stale_cand, fresh_cand], has_rubric=True
        )
        self.assertEqual(best["text"], "fresh_c")
        self.assertEqual(telemetry["n_violating_damped"], 1)
        self.assertEqual(telemetry["n_filtered_conflict"], 1)

        # Verify V_inv along bad direction is damped MORE than along ok_explored, and both < fresh orthogonal
        phi_ortho = torch.zeros(8, dtype=torch.float64)
        phi_ortho[4] = 1.0
        nov_bad = explorer.mahalanobis_novelty(phi_bad, phi_arm1)
        nov_stale = explorer.mahalanobis_novelty(phi_ok_explored, phi_arm1)
        nov_ortho = explorer.mahalanobis_novelty(phi_ortho, phi_arm1)
        self.assertLess(nov_bad, nov_stale)
        self.assertLess(nov_stale, nov_ortho)

        proj = build_orthogonal_projector(16, 8, seed=7)
        self.assertEqual(proj.shape, (16, 8))
        gram = proj.T @ proj
        self.assertTrue(torch.allclose(gram, torch.eye(8), atol=1e-5))

    def test_choice_sdpo_end_to_end_zero_critique_no_dpo(self):
        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        fake = _FakeOpenAI(lambda call_idx, kwargs: "[[A]]" if call_idx % 2 == 1 else "[[B]]")

        with tempfile.TemporaryDirectory() as tmp:
            client = OnlineUserClient(client=fake, cache_dir=Path(tmp) / "cache", sleep_time=0.0)
            out_dir = Path(tmp) / "run_pure"
            summary = run_choice_training(
                lm,
                tok,
                [f"Question {i}?" for i in range(1, 11)],
                client,
                out_dir,
                method="choice_sdpo",
                induction_mode="contrastive",
                exploration_mode="rc_explore",
                summary_interval=5,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5, 10),
                seed=42,
                max_rounds=10,
            )
            self.assertEqual(fake.calls, 10)
            self.assertEqual(summary["nonempty_critiques"], 0)
            self.assertEqual(summary["valid_ab_labels"], 10)
            self.assertEqual(summary["m3_updates_accepted"], 2)
            self.assertTrue((out_dir / "final_rubric.txt").is_file())

            metrics = [
                eval(line) if False else __import__("json").loads(line)
                for line in (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(metrics), 10)
            # Cold start rounds 1..4 do not update
            for r in metrics[:4]:
                self.assertFalse(r["updated"])
                self.assertEqual(r["loss_dpo"], 0.0)
            # Rounds 5..10 update purely via SDPO + KL (zero DPO)
            for r in metrics[4:]:
                self.assertTrue(r["updated"])
                self.assertTrue(r["rubric_active"])
                self.assertGreater(r["loss_sdpo"], 0.0)
                self.assertEqual(r["loss_dpo"], 0.0)

    def test_choice_sdpo_hybrid_uses_dpo_and_sdpo_zero_critique(self):
        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        fake = _FakeOpenAI(lambda call_idx, kwargs: "[[A]]")

        with tempfile.TemporaryDirectory() as tmp:
            client = OnlineUserClient(client=fake, cache_dir=Path(tmp) / "cache", sleep_time=0.0)
            out_dir = Path(tmp) / "run_hybrid"
            summary = run_choice_training(
                lm,
                tok,
                [f"Question {i}?" for i in range(1, 11)],
                client,
                out_dir,
                method="choice_sdpo_hybrid",
                induction_mode="contrastive",
                exploration_mode="rc_explore",
                summary_interval=5,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 10),
                seed=42,
                max_rounds=10,
            )
            self.assertEqual(fake.calls, 10)
            self.assertEqual(summary["nonempty_critiques"], 0)
            import json

            metrics = [
                json.loads(line)
                for line in (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # Cold start rounds 1..4 already train via DPO
            self.assertTrue(metrics[0]["updated"])
            self.assertGreater(metrics[0]["loss_dpo"], 0.0)
            # Post-induction rounds 5..10 train via SDPO + M5-gated DPO
            self.assertGreater(metrics[-1]["loss_sdpo"], 0.0)

    def test_choice_sdpo_atomic_resume_exact_state(self):
        import json

        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        fake = _FakeOpenAI(lambda call_idx, kwargs: "[[A]]")
        queries = [f"Question {i}?" for i in range(1, 11)]

        with tempfile.TemporaryDirectory() as tmp:
            client = OnlineUserClient(client=fake, cache_dir=Path(tmp) / "cache", sleep_time=0.0)
            out_dir = Path(tmp) / "run_resume"
            run_choice_training(
                lm,
                tok,
                queries,
                client,
                out_dir,
                method="choice_sdpo",
                summary_interval=5,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5),
                seed=42,
                max_rounds=5,
            )
            # Remove train_summary.json written at max_rounds=5 to simulate crash before round 10
            (out_dir / "train_summary.json").unlink()
            lm2 = _ChoiceM3CapableTinyLM()
            inject_lora(lm2, r=2, alpha=4.0, dropout=0.0)
            summary2 = run_choice_training(
                lm2,
                tok,
                queries,
                client,
                out_dir,
                method="choice_sdpo",
                summary_interval=5,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5, 10),
                seed=42,
                max_rounds=10,
            )
            self.assertEqual(summary2["n_rounds"], 10)
            self.assertEqual(summary2["m3_updates_accepted"], 2)
            rows = [
                json.loads(line)
                for line in (out_dir / "interactions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[-1]["round"], 10)
            self.assertEqual(fake.calls, 10)

            # Re-running after completion is an immediate no-op
            summary3 = run_choice_training(
                lm2,
                tok,
                queries,
                client,
                out_dir,
                method="choice_sdpo",
                summary_interval=5,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5, 10),
                seed=42,
                max_rounds=10,
            )
            self.assertEqual(summary3["elapsed_sec"], summary2["elapsed_sec"])

    def test_api_failure_circuit_breaker(self):
        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        fake = _FakeOpenAI(lambda call_idx, kwargs: "unparseable response")

        with tempfile.TemporaryDirectory() as tmp:
            client = OnlineUserClient(
                client=fake, cache_dir=Path(tmp) / "cache", sleep_time=0.0, max_retries=1
            )
            out_dir = Path(tmp) / "run_abort"
            with self.assertRaises(RuntimeError) as ctx:
                run_choice_training(
                    lm,
                    tok,
                    [f"Question {i}?" for i in range(1, 6)],
                    client,
                    out_dir,
                    method="choice_sdpo",
                    summary_interval=5,
                    steps_per_round=1,
                    replay_k=1,
                    max_new_tokens=16,
                    save_rounds=(0,),
                    seed=42,
                    max_rounds=5,
                )
            self.assertIn("consecutive A/B API failures", str(ctx.exception))
            self.assertFalse((out_dir / "train_summary.json").exists())

    def test_batch_scoring_matches_single_forward(self):
        tok = _ChoiceMockTokenizer()

        class _MaskAwareLM(_ChoiceM3CapableTinyLM):
            def forward(self, input_ids, attention_mask=None, use_cache=False, output_hidden_states=False):
                return super().forward(input_ids, use_cache=use_cache, output_hidden_states=output_hidden_states)

        lm = _MaskAwareLM()
        lm.eval()
        users = ["Question one?", "Much longer question number two with details?"]
        resps = ["Short answer.", "A noticeably longer answer with more words."]
        batched = batched_mean_logprobs(lm, tok, users, resps, include_eos=True, batch_size=2)
        single = [
            batched_mean_logprobs(lm, tok, [u], [r], include_eos=True, batch_size=1)[0]
            for u, r in zip(users, resps)
        ]
        for b, s in zip(batched, single):
            self.assertAlmostEqual(b, s, places=4)

    def test_verifier_rejects_inverted_rubric_and_keeps_incumbent(self):
        tok = _ChoiceMockTokenizer()

        class _BiasRuleLM(_ChoiceM3CapableTinyLM):
            def forward(self, input_ids, attention_mask=None, use_cache=False, output_hidden_states=False):
                logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 256), dtype=torch.float32)
                for b in range(input_ids.shape[0]):
                    txt = "".join(chr(int(i)) for i in input_ids[b].tolist() if 32 <= int(i) < 127)
                    good_rule = "GOOD_CREATIVE_RULE" in txt
                    bad_rule = "BAD_INVERTED_RULE" in txt
                    # Put positive logprob on chosen ('W') or rejected ('L') depending on rubric
                    if good_rule:
                        logits[b, :, ord("W")] = 4.0
                        logits[b, :, ord("L")] = -1.0
                    elif bad_rule:
                        logits[b, :, ord("W")] = -1.0
                        logits[b, :, ord("L")] = 4.0
                return __import__("types").SimpleNamespace(logits=logits)

        lm = _BiasRuleLM()
        pairs = [
            {"round": i, "query": f"Q{i}", "chosen": "WWWWWWWW", "rejected": "LLLLLLLL"}
            for i in range(1, 7)
        ]
        res_bad_only = select_verified_rubric_and_committee(
            ["- BAD_INVERTED_RULE"],
            "",
            lm,
            tok,
            pairs,
            min_verify_pairs=5,
            min_accept_acc=0.60,
        )
        self.assertFalse(res_bad_only["accepted"])
        self.assertEqual(res_bad_only["chosen_rubric"], "")

        res_both = select_verified_rubric_and_committee(
            ["- BAD_INVERTED_RULE", "- GOOD_CREATIVE_RULE"],
            "",
            lm,
            tok,
            pairs,
            min_verify_pairs=5,
            min_accept_acc=0.60,
        )
        self.assertTrue(res_both["accepted"])
        self.assertEqual(res_both["chosen_rubric"], "- GOOD_CREATIVE_RULE")
        self.assertGreaterEqual(res_both["chosen_stats"]["acc_adv"], 0.99)

        # Should keep good incumbent rather than switching to bad candidate
        res_keep = select_verified_rubric_and_committee(
            ["- BAD_INVERTED_RULE"],
            "- GOOD_CREATIVE_RULE",
            lm,
            tok,
            pairs,
            min_verify_pairs=5,
            min_accept_acc=0.60,
        )
        self.assertTrue(res_keep["accepted"])
        self.assertFalse(res_keep["switched"])
        self.assertEqual(res_keep["chosen_rubric"], "- GOOD_CREATIVE_RULE")

    def test_hard_recent_window_includes_misclassified_pairs(self):
        mem = ChoiceRubricMemory(
            induction_mode="contrastive",
            verification_mode="ab_verified",
            window_mode="hard_recent",
            max_pairs_per_update=20,
        )
        for i in range(1, 31):
            mem.add_choice(i, f"Q{i}", f"C{i}", f"R{i}")
        mem.hard_pair_rounds = [3, 11, 15]
        batch = mem.select_choice_batch()
        rounds = [b["round"] for b in batch]
        self.assertEqual(len(batch), 20)
        for hr in (3, 11, 15):
            self.assertIn(hr, rounds)
        self.assertEqual(rounds[-12:], list(range(19, 31)))

    def test_disagreement_explorer_picks_max_bald_candidate(self):
        explorer = DisagreementExplorer(proj_dim=8, verify_gamma=5.0)
        explorer.ensure_initialized(8)

        phi_arm1 = torch.zeros(8, dtype=torch.float64)
        phi_arm1[0] = 1.0
        arm1 = {"text": "arm1", "source": "arm1", "phi": phi_arm1, "s_rubrics": [0.0, 0.0]}

        phi_agree = torch.zeros(8, dtype=torch.float64)
        phi_agree[1] = 1.0
        # Both hypotheses strongly agree -> low BALD
        agree_cand = {"text": "agree", "source": "onpolicy", "phi": phi_agree, "s_rubrics": [1.5, 1.5]}

        phi_disagree = torch.zeros(8, dtype=torch.float64)
        phi_disagree[2] = 1.0
        # H1 prefers cand (+1.5), H2 prefers arm1 (-1.5) -> high BALD
        disagree_cand = {
            "text": "disagree",
            "source": "rubric_guided_0",
            "phi": phi_disagree,
            "s_rubrics": [1.5, -1.5],
        }

        committee = [
            {"rubric": "H1", "weight": 0.5},
            {"rubric": "H2", "weight": 0.5},
        ]
        best, tele = explorer.select_exploration_arm(
            arm1, [agree_cand, disagree_cand], committee=committee
        )
        self.assertEqual(best["text"], "disagree")
        self.assertEqual(tele["explore_regime"], "disagreement")
        self.assertGreater(tele["bald_arm2"], 0.5)
        self.assertEqual(tele["n_filtered_conflict"], 0)
        self.assertEqual(tele["n_violating_damped"], 0)

    def test_confidence_gate_and_residual_dpo_activation(self):
        self.assertAlmostEqual(compute_sdpo_confidence_weight(0.50, enabled=True), 0.0)
        self.assertAlmostEqual(compute_sdpo_confidence_weight(0.65, enabled=True), 0.5)
        self.assertAlmostEqual(compute_sdpo_confidence_weight(0.85, enabled=True), 1.0)

        tok = _ChoiceMockTokenizer()

        class _MarginLM(_ChoiceM3CapableTinyLM):
            def forward(self, input_ids, attention_mask=None, use_cache=False, output_hidden_states=False):
                h = self.embed(input_ids)
                h = h + self.o_proj(torch.tanh(self.q_proj(h)))
                logits = self.lm_head(h)
                for b in range(input_ids.shape[0]):
                    txt = "".join(chr(int(i)) for i in input_ids[b].tolist() if 32 <= int(i) < 127)
                    if "[User Preference Guidelines]" in txt:
                        logits[b, :, ord("W")] = logits[b, :, ord("W")] + 2.0
                return __import__("types").SimpleNamespace(logits=logits)

        lm = _MarginLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        sample = {
            "round": 35,
            "query": "Test question?",
            "student_rollouts": ["WWWWWW"],
            "teacher_rollouts": ["LLLLLL"],
            "label": 0,
            "win_text": "WWWWWW",
            "lose_text": "LLLLLL",
        }
        # Large adv_margin (~2.0) exceeds tau=0.06 -> residual_only skips DPO
        _, stats_skip = compute_choice_sample_losses(
            lm,
            tok,
            sample,
            guideline="- Be creative.",
            method="choice_sdpo_hybrid",
            device=torch.device("cpu"),
            dpo_residual_mode="residual_only",
            residual_active=True,
            residual_margin_tau=0.06,
        )
        self.assertEqual(stats_skip["dpo_active"], 0.0)
        self.assertEqual(stats_skip["loss_dpo"], 0.0)

        # With large tau=5.0 -> activates residual DPO
        _, stats_act = compute_choice_sample_losses(
            lm,
            tok,
            sample,
            guideline="- Be creative.",
            method="choice_sdpo_hybrid",
            device=torch.device("cpu"),
            dpo_residual_mode="residual_only",
            residual_active=True,
            residual_margin_tau=5.0,
        )
        self.assertEqual(stats_act["dpo_active"], 1.0)
        self.assertGreater(stats_act["loss_dpo"], 0.0)

    def test_armorm_19d_zero_leakage_and_aggregation(self):
        seen_queries: list[str] = []

        def fake_score_fn(pairs):
            out = []
            for q, r in pairs:
                seen_queries.append(q)
                self.assertNotIn("concise as much as possible", q)
                self.assertNotIn("creative as much as possible", q)
                is_short = "short" in r.lower()
                vec = [0.5] * len(ARMORM_19_ATTRIBUTES)
                # verbosity dim index 4: lower for short
                vec[4] = 0.1 if is_short else 0.9
                vec[0] = 0.8 if is_short else 0.4
                out.append(vec)
            return out

        scorer = ArmoRM19DimScorer(score_fn=fake_score_fn)
        records = [
            {"round": i, "query": f"Bare question {i}?", "chosen": "Short concise text.", "rejected": "Long verbose text."}
            for i in range(1, 9)
        ]
        ensure_dim_scores_cached(records, scorer)
        self.assertEqual(len(seen_queries), 16)
        agg = aggregate_dim_preferences(records)
        self.assertEqual(agg["n_pairs"], 8)
        verb_stat = [s for s in agg["dim_stats"] if s["name"] == "helpsteer-verbosity"][0]
        self.assertLess(verb_stat["mean_delta"], -0.5)
        self.assertEqual(verb_stat["win_rate"], 0.0)
        eval_bt = eval_linear_bt_accuracy(agg["bt_weights"], records)
        self.assertEqual(eval_bt["acc_bt"], 1.0)
        summary_txt = format_dim_summary_for_rubric(agg)
        self.assertIn("helpsteer-verbosity", summary_txt)

    def test_llm_self_19d_json_parser_and_missing_dims(self):
        raw = """```json
        {
          "helpsteer-helpfulness": 4.5,
          "helpsteer-verbosity": 1.2,
          "code-complexity": null,
          "code-style": null
        }
        ```"""
        scores, diag = parse_self_19d_json(raw)
        self.assertEqual(diag["parse_mode"], "json")
        self.assertEqual(scores[0], 4.5)
        self.assertEqual(scores[4], 1.2)
        self.assertIsNone(scores[14])
        self.assertIsNone(scores[18])

        # Regex fallback on malformed JSON
        malformed = '"helpsteer-helpfulness": 3.5, "helpsteer-verbosity": 4.0, "ultrafeedback-overall_score": 4.2, "helpsteer-coherence": 4.0, "helpsteer-correctness": 4.1'
        scores2, diag2 = parse_self_19d_json(malformed)
        self.assertEqual(diag2["parse_mode"], "regex")
        self.assertTrue(diag2["parse_ok"])
        self.assertEqual(scores2[4], 4.0)

        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        self_scorer = LLMSelf19DimScorer(lm, tok, batch_size=2)
        vecs, sdiag = self_scorer.score_pairs([("Q1?", "R1"), ("Q2?", "R2")])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(sdiag["parse_ok_rate"], 1.0)

    def test_choice_sdpo_v2_end_to_end_and_atomic_resume(self):
        import json

        tok = _ChoiceMockTokenizer()
        lm = _ChoiceM3CapableTinyLM()
        inject_lora(lm, r=2, alpha=4.0, dropout=0.0)
        fake = _FakeOpenAI(lambda call_idx, kwargs: "[[A]]" if call_idx % 2 == 1 else "[[B]]")
        queries = [f"Question {i}?" for i in range(1, 11)]

        with tempfile.TemporaryDirectory() as tmp:
            client = OnlineUserClient(client=fake, cache_dir=Path(tmp) / "cache", sleep_time=0.0)
            out_dir = Path(tmp) / "run_v2"
            run_choice_training(
                lm,
                tok,
                queries,
                client,
                out_dir,
                method="choice_sdpo_hybrid",
                induction_mode="contrastive",
                verification_mode="ab_verified",
                window_mode="hard_recent",
                exploration_mode="disagree_explore",
                summary_interval=5,
                m3_n_candidates=3,
                m3_min_accept_acc=0.0,
                m3_min_bt_improve=-10.0,
                confidence_gate_sdpo=True,
                dpo_residual_mode="residual_only",
                residual_start_round=6,
                residual_min_acc=0.0,
                cold_dpo_weight=0.25,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5),
                seed=42,
                max_rounds=5,
            )
            (out_dir / "train_summary.json").unlink()
            lm2 = _ChoiceM3CapableTinyLM()
            inject_lora(lm2, r=2, alpha=4.0, dropout=0.0)
            summary2 = run_choice_training(
                lm2,
                tok,
                queries,
                client,
                out_dir,
                method="choice_sdpo_hybrid",
                induction_mode="contrastive",
                verification_mode="ab_verified",
                window_mode="hard_recent",
                exploration_mode="disagree_explore",
                summary_interval=5,
                m3_n_candidates=3,
                m3_min_accept_acc=0.0,
                m3_min_bt_improve=-10.0,
                confidence_gate_sdpo=True,
                dpo_residual_mode="residual_only",
                residual_start_round=6,
                residual_min_acc=0.0,
                cold_dpo_weight=0.25,
                steps_per_round=1,
                replay_k=1,
                max_new_tokens=16,
                save_rounds=(0, 5, 10),
                seed=42,
                max_rounds=10,
            )
            self.assertEqual(summary2["verification_mode"], "ab_verified")
            self.assertEqual(summary2["exploration_mode"], "disagree_explore")
            self.assertEqual(summary2["dpo_residual_mode"], "residual_only")
            self.assertEqual(fake.calls, 10)
            rows = [
                json.loads(line)
                for line in (out_dir / "interactions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 10)

    def test_v1_backward_compatibility(self):
        mem = ChoiceRubricMemory()
        self.assertEqual(mem.induction_mode, "contrastive")
        self.assertEqual(mem.verification_mode, "none")
        self.assertEqual(mem.window_mode, "anchored")
        restored = ChoiceRubricMemory.from_dict(
            {"induction_mode": "contrastive", "current_rubric": "- Keep it vivid."}
        )
        self.assertEqual(restored.verification_mode, "none")
        self.assertEqual(restored.window_mode, "anchored")


if __name__ == "__main__":
    unittest.main()
