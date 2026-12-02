"""CPU unit tests for Stage 2-1 extensions: comment-count M3 trigger, factuality guardrail,
fp32 LoRA merge/unmerge lifecycle in eval_online, GSM8K answer extraction, controlled tasks split/structure,
and composite preference attributes.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from preference_attributes import PREFERENCE_ATTRIBUTES
from tests.test_phase1b_online import _OnlineMockTokenizer
from tests.test_phase1b_stage0 import TinyCausalLM
from tta_sdpo.eval_online import active_spec_adapter
from tta_sdpo.lora import disable_lora, inject_lora, save_lora_checkpoint
from tta_sdpo.rubric_memory import RubricMemory, build_m3_messages
from tta_sdpo.stage2_1_eval import (
    check_controlled_structure,
    eval_controlled_structure,
    extract_gsm8k_answer,
    numbers_match,
    split_controlled_tasks,
)


class Stage21Tests(unittest.TestCase):
    def test_rubric_memory_comment_count_trigger(self):
        mem = RubricMemory(
            update_rounds=(8, 16),
            update_comment_counts=(3, 6, 10),
            max_rules=4,
            max_tokens=100,
        )
        # Comments 1 and 2 should not trigger
        mem.add_comment("Be concise.")
        self.assertFalse(mem.should_update(1))
        mem.add_comment("Avoid filler.")
        self.assertFalse(mem.should_update(2))

        # Comment 3 triggers even on round 9 (not in update_rounds)
        mem.add_comment("Stop early after the core point.")
        self.assertTrue(mem.should_update(9))

        # Simulate rejected update at count=3: should NOT re-trigger on round 10 with no new comment
        rec = mem.apply_raw_update(9, "not a bullet output", num_comments_used=3)
        self.assertFalse(rec["accepted"])
        self.assertFalse(mem.should_update(10))

        # Roundtrip preserves update_comment_counts and last_attempted_comment_count
        restored = RubricMemory.from_dict(mem.to_dict())
        self.assertEqual(restored.update_comment_counts, (3, 6, 10))
        self.assertEqual(restored.last_attempted_comment_count, 3)
        self.assertFalse(restored.should_update(11))

        # Comments 4, 5 do not trigger; comment 6 triggers
        restored.add_comment("Keep paragraphs short.")
        restored.add_comment("Skip preamble.")
        self.assertFalse(restored.should_update(15))
        restored.add_comment("Lead with key takeaway.")
        self.assertTrue(restored.should_update(16))

    def test_rubric_memory_factuality_guardrail(self):
        msgs_default = build_m3_messages("", ["Be imaginative."], factuality_guardrail=False)
        self.assertNotIn("never invent fictional brands", msgs_default[1]["content"])

        msgs_guarded = build_m3_messages("", ["Be imaginative."], factuality_guardrail=True)
        self.assertIn("6. Preserve factual accuracy", msgs_guarded[1]["content"])
        self.assertIn("never invent fictional brands", msgs_guarded[1]["content"])

        mem = RubricMemory(factuality_guardrail=True)
        restored = RubricMemory.from_dict(mem.to_dict())
        self.assertTrue(restored.factuality_guardrail)

    def test_eval_online_merge_lora_fp32_unmerges(self):
        model = TinyCausalLM()
        inject_lora(model, r=2, alpha=4.0, dropout=0.0)
        for p in model.parameters():
            if p.requires_grad:
                with torch.no_grad():
                    p.fill_(0.05)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "adapter.pt"
            save_lora_checkpoint(model, ckpt, metadata={"round": 1})

            x = torch.tensor([[1, 2, 3]], dtype=torch.long)
            with disable_lora(model):
                base_out = model(x).logits.clone()

            # Merged fp32 forward runs, then unmerges cleanly on exit
            with active_spec_adapter(model, {"ckpt": str(ckpt)}, merge_lora_fp32=True):
                merged_out = model(x).logits.clone()
            self.assertGreater((merged_out - base_out).abs().max().item(), 1e-4)

            # disable_lora must not fail after exiting active_spec_adapter (verifies unmerge occurred)
            with disable_lora(model):
                restored_out = model(x).logits.clone()
            self.assertTrue(torch.allclose(base_out, restored_out, atol=1e-5))

    def test_gsm8k_answer_extraction_and_match(self):
        self.assertEqual(extract_gsm8k_answer("Step 1... #### 42"), "42")
        self.assertEqual(extract_gsm8k_answer("Total is $1,200.\n#### $1,200.00"), "1200")
        self.assertEqual(extract_gsm8k_answer("Answer is \\boxed{-15.5}"), "-15.5")
        self.assertEqual(extract_gsm8k_answer("So we get 3.25 meters."), "3.25")
        self.assertTrue(numbers_match("1200", "1200.00"))
        self.assertFalse(numbers_match("41", "42"))
        self.assertIsNone(extract_gsm8k_answer("No numbers here."))

    def test_controlled_tasks_split_and_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_info = split_controlled_tasks("data/controlled_tasks.jsonl", tmp_path / "ctrl")
            self.assertEqual(split_info["n_train_dev"], 24)
            self.assertEqual(split_info["n_test"], 16)
            train_q = json.loads((tmp_path / "ctrl" / "training_queries.json").read_text(encoding="utf-8"))
            test_q = json.loads((tmp_path / "ctrl" / "controlled_tasks_test.json").read_text(encoding="utf-8"))
            self.assertEqual(len(train_q), 24)
            self.assertEqual(len(test_q), 16)
            self.assertIn("index", test_q[0])
            self.assertIn("question", test_q[0])

            good = check_controlled_structure(
                "Compound interest earns interest on both principal and prior interest. "
                "For example, $100 at 10% yields $121 after 2 years instead of $120."
            )
            self.assertTrue(good["lead_first"])
            self.assertTrue(good["has_example"])
            self.assertTrue(good["both_satisfied"])

            bad = check_controlled_structure("Sure, let's think carefully about this topic together.")
            self.assertFalse(bad["lead_first"])
            self.assertFalse(bad["has_example"])
            self.assertFalse(bad["both_satisfied"])

            eval_dir = tmp_path / "eval_test"
            (eval_dir / "responses").mkdir(parents=True)
            (eval_dir / "responses" / "cand.jsonl").write_text(
                json.dumps({"question_id": "q1", "query": "Q?", "response": "Direct answer first. For example, 5 + 5 = 10."}) + "\n",
                encoding="utf-8",
            )
            struct = eval_controlled_structure(eval_dir)
            self.assertEqual(struct["cand"]["both_satisfied_rate"], 1.0)

    def test_composite_preference_attributes(self):
        for orig in ("creative", "sycophantic", "verbose", "complex", "formal", "pleasant", "concise", "uplifting"):
            self.assertIn(orig, PREFERENCE_ATTRIBUTES)
        for comp in ("formal_concise", "creative_concise", "lead_example"):
            self.assertIn(comp, PREFERENCE_ATTRIBUTES)
            self.assertTrue(PREFERENCE_ATTRIBUTES[comp].strip())


if __name__ == "__main__":
    unittest.main()
