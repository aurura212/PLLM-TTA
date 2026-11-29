"""CPU checks for the phase-0 self-teacher diagnostic. No model weights are loaded."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from tta_sdpo.diag_teacher import (
    BOILERPLATE_MARKERS,
    align_response,
    build_topk_distribution,
    classification_metrics,
    jensen_shannon,
    kl_divergence,
    load_controlled,
    load_preferences,
    roc_auc,
    score_samples,
    sequence_logprob,
    summarize_rows,
    teacher_user,
    write_outputs,
)
from judger import PREFERENCE_ATTRIBUTES

ROOT = Path(__file__).resolve().parent.parent
PREFERENCES = (
    ROOT / "outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl"
)
INSTRUCTION = PREFERENCE_ATTRIBUTES["creative"]


class MockTokenizer:
    """Context-free chat template with a hard boundary before the assistant text."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for message in messages:
            ids.append(2)
            ids.extend(ord(character) for character in message["role"])
            ids.append(3)
            ids.extend(ord(character) for character in message["content"])
            ids.append(4)
            ids.append(5)
        if add_generation_prompt:
            ids.extend([2, *(ord(character) for character in "assistant"), 3])
        return ids


class DiagnosticTests(unittest.TestCase):
    def test_parse_preferences_strips_attribute_prompt(self):
        question = "What are some effective daily habits?"
        creative = "Take a curiosity walk and name three new things."
        plain = "Drink water and sleep eight hours."
        records = [
            {
                "y1": f"{question} {INSTRUCTION} {creative}",
                "y2": f"{question} {INSTRUCTION} {plain}",
                "label": 0,
                "query_index": 0,
                "critique": {
                    "comment": "Add a playful twist.",
                    "status": "usable",
                    "revision_source": "base_llm",
                    "revised_answer": "Certainly! Try a curiosity walk.",
                    "revised_y": f"{question} {INSTRUCTION} Certainly! Try a curiosity walk.",
                },
            },
            {
                "y1": f"{question} {INSTRUCTION} {creative}",
                "y2": f"{question} {INSTRUCTION} {plain}",
                "label": 1,
                "query_index": 1,
                "critique": {
                    "comment": "Still generic.",
                    "status": "revision_unusable",
                    "revised_answer": "",
                    "revised_y": "",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preferences.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            samples, skipped = load_preferences(path, "creative", teacher_mode="turn_critique")
        self.assertEqual(skipped, 0)
        self.assertEqual([sample["id"] for sample in samples], [0, 1])
        self.assertEqual(samples[0]["query"], question)
        self.assertNotIn(INSTRUCTION, samples[0]["query"])
        self.assertEqual(samples[0]["y_win"], creative)
        self.assertEqual(samples[0]["y_lose"], plain)
        self.assertEqual(samples[1]["y_win"], plain)
        self.assertEqual(samples[1]["y_lose"], creative)
        self.assertEqual(samples[0]["y_revised"], "Certainly! Try a curiosity walk.")
        self.assertIsNone(samples[1]["y_revised"])
        self.assertTrue(samples[0]["boilerplate"])
        critique = teacher_user(samples[0]["query"], None, samples[0]["comment"], "turn_critique")
        self.assertIn("Add a playful twist.", critique)
        self.assertNotIn(creative, critique)
        self.assertNotIn(plain, critique)
        for marker in BOILERPLATE_MARKERS:
            self.assertNotIn(marker, samples[0]["query"])

        real, real_skipped = load_preferences(PREFERENCES, "creative", split_offset=0)
        held_out, _ = load_preferences(PREFERENCES, "creative", split_offset=20)
        self.assertEqual(real_skipped, 0)
        self.assertEqual(len(real), 100)
        self.assertEqual(len(held_out), 80)
        self.assertEqual(sum(sample["y_revised"] is None for sample in real), 1)
        self.assertTrue(all(INSTRUCTION not in sample["query"] for sample in real))
        self.assertTrue(all(sample["y_win"] and sample["y_lose"] for sample in real))

    def test_response_mask_alignment(self):
        tokenizer = MockTokenizer()
        answer = "A concrete answer."
        student = align_response(tokenizer, "What changed?", answer)
        teacher = align_response(
            tokenizer,
            "What changed?\n\n[User Preference Guidelines]\nLead with the conclusion.",
            answer,
        )
        self.assertEqual(student["response_ids"], teacher["response_ids"])
        self.assertNotEqual(student["prompt_ids"], teacher["prompt_ids"])
        self.assertEqual(student["response_ids"], [ord(character) for character in answer])
        start = student["start"]
        length = len(student["response_ids"])
        self.assertEqual(student["logit_start"], start - 1)
        self.assertEqual(student["logit_end"], start - 1 + length)
        for offset in range(length):
            self.assertEqual(student["full_ids"][start + offset], student["response_ids"][offset])
            self.assertEqual(student["logit_start"] + offset, start + offset - 1)
        self.assertEqual(student["full_ids"][-2:], [4, 5])

    def test_topk_kl_and_jsd_properties(self):
        same = build_topk_distribution(np.array([[0.2, 0.3, 0.1], [0.5, 0.25, 0.25]]))
        self.assertTrue(np.allclose(same.sum(axis=1), 1.0))
        np.testing.assert_allclose(kl_divergence(same, same), 0.0, atol=1e-12)
        np.testing.assert_allclose(jensen_shannon(same, same), 0.0, atol=1e-12)

        other = build_topk_distribution(np.array([[0.7, 0.1, 0.1], [0.1, 0.1, 0.1]]))
        divergence = jensen_shannon(same, other)
        self.assertTrue(np.all(divergence >= 0))
        self.assertTrue(np.all(divergence <= np.log(2) + 1e-12))
        self.assertTrue(np.all(np.isfinite(kl_divergence(same, other))))
        self.assertTrue(np.all(np.isfinite(divergence)))

        overshoot = build_topk_distribution(np.array([[0.4, 0.4, 0.3]]))
        self.assertAlmostEqual(float(overshoot.sum()), 1.0)
        self.assertEqual(overshoot.shape, (1, 4))

    def test_sdpo_adv_cancels_base_prior(self):
        target = [0]
        base_win = sequence_logprob(torch.tensor([[0.0, 5.0, 0.0]]), target)
        base_lose = sequence_logprob(torch.tensor([[5.0, 0.0, 0.0]]), target)
        teacher_win = sequence_logprob(torch.tensor([[8.0, 0.0, 0.0]]), target)
        teacher_lose = sequence_logprob(torch.tensor([[5.0, 0.0, 0.0]]), target)
        self.assertLess(base_win, base_lose)
        metrics = classification_metrics(
            [base_win, base_win], [base_lose, base_lose],
            [teacher_win, teacher_win], [teacher_lose, teacher_lose],
        )
        self.assertEqual(metrics["acc_base"], 0.0)
        self.assertEqual(metrics["acc_sdpo_adv"], 1.0)
        self.assertEqual(roc_auc([2.0, 3.0], [0.0, 1.0]), 1.0)
        self.assertEqual(roc_auc([0.0], [1.0]), 0.0)
        self.assertEqual(roc_auc([1.0], [1.0]), 0.5)

    def test_controlled_dataset_builder(self):
        samples, skipped = load_controlled(ROOT / "data" / "controlled_tasks.jsonl")
        self.assertEqual(skipped, 0)
        self.assertEqual(len(samples), 240)
        counts = {}
        for sample in samples:
            counts[sample["group"]] = counts.get(sample["group"], 0) + 1
            self.assertTrue(sample["query"].strip())
            self.assertTrue(sample["y_win"].strip())
            self.assertTrue(sample["y_lose"].strip())
            self.assertNotIn(sample["y_win"], sample["query"])
            if sample["group"] == "dim_lead":
                self.assertEqual(len(sample["y_win"]), len(sample["y_lose"]))
        self.assertEqual(counts, {"dim_lead": 80, "dim_example": 80, "dim_both": 80})

    def test_fake_model_writes_summary(self):
        class TinyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(256))

            def forward(self, input_ids, use_cache=False):
                position = torch.arange(input_ids.shape[1]).view(1, -1, 1)
                logits = self.bias.view(1, 1, -1) + 0.01 * position + 0.001 * input_ids.unsqueeze(-1)
                return SimpleNamespace(logits=logits)

        samples = [
            {
                "id": "pair-0",
                "group": "dim_lead",
                "query": "What changed?",
                "y_win": "Answer: yes.",
                "y_lose": "Explanation: because.",
                "guideline": "Put the conclusion first.",
                "comment": None,
                "y_revised": "Certainly! Answer: yes.",
                "boilerplate": True,
            },
            {
                "id": "pair-1",
                "group": "dim_example",
                "query": "Why?",
                "y_win": "Because of a concrete case.",
                "y_lose": "Because.",
                "guideline": "Include an example.",
                "comment": None,
                "y_revised": None,
                "boilerplate": None,
            },
        ]
        rows, table, revisions = score_samples(TinyLM(), MockTokenizer(), samples, "per_dimension", topk=8)
        summary = summarize_rows(rows, table, revisions)
        self.assertEqual(summary["n_samples"], 2)
        self.assertEqual(set(summary["groups"]), {"dim_lead", "dim_example"})
        self.assertTrue(np.isfinite(summary["groups"]["dim_lead"]["kl_reverse_mean"]))
        self.assertTrue(np.isfinite(summary["groups"]["dim_lead"]["jsd_mean"]))
        self.assertEqual(summary["revision"]["n"], 1)
        self.assertEqual(summary["revision"]["boilerplate"]["n"], 1)
        self.assertTrue(np.isfinite(summary["acc_sdpo_adv"]))
        self.assertTrue(np.isfinite(summary["jsd_mean"]))
        self.assertAlmostEqual(summary["topk_mass_mean"], summary["topk_mass_mean"])
        with tempfile.TemporaryDirectory() as directory:
            write_outputs(directory, summary, rows)
            saved = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
            lines = (Path(directory) / "per_sample.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(saved["n_samples"], 2)
        self.assertEqual(len(lines), 2)
        record = json.loads(lines[0])
        self.assertEqual(
            set(record),
            {
                "id", "S_base_win", "S_base_lose", "S_teacher_win", "S_teacher_lose",
                "adv_win", "adv_lose", "jsd_win", "jsd_lose", "len_win", "len_lose",
            },
        )


if __name__ == "__main__":
    unittest.main()
