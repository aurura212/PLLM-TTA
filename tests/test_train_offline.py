"""CPU unit tests for Phase 1A LoRA, losses, offline stream trainer, and 448-query split."""

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tta_sdpo.eval_offline import compute_text_health, format_eval_prompt, split_questions
from tta_sdpo.lora import (
    LoRALinear,
    count_parameters,
    disable_lora,
    inject_lora,
    load_lora_checkpoint,
    save_lora_checkpoint,
)
from tta_sdpo.losses import dpo_loss, sequence_sum_logprob, student_teacher_topk_jsd, topk_kl_anchor
from tta_sdpo.train_offline import load_offline_stream, train_online_stream

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data/personal_preference_eval_preference_data.json"
TRAIN_QUERIES = ROOT / "outputs/tpop-increment/20261127_162707/assistant-critique/training_queries.json"
PREFERENCES = ROOT / "outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl"


class MockTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for message in messages:
            ids.append(2)
            ids.extend(ord(ch) for ch in message["role"])
            ids.append(3)
            ids.extend(ord(ch) for ch in message["content"])
            ids.append(4)
            ids.append(5)
        if add_generation_prompt:
            ids.extend([2, *(ord(ch) for ch in "assistant"), 3])
        return ids

    def convert_ids_to_tokens(self, token_id):
        return "<|im_end|>" if token_id == 4 else f"tok_{token_id}"

    def decode(self, ids, skip_special_tokens=False):
        if ids == [5]:
            return "\n"
        return "".join(chr(i) for i in ids if 32 <= i < 127)


class TinyTransformerLike(nn.Module):
    def __init__(self, hidden=16, vocab=256):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        h = self.embed(input_ids)
        h = h + self.o_proj(torch.tanh(self.q_proj(h)))
        return SimpleNamespace(logits=self.lm_head(h))


class Phase1ATests(unittest.TestCase):
    def test_lora_zero_init_disable_and_roundtrip(self):
        torch.manual_seed(0)
        model = TinyTransformerLike()
        x = torch.randint(0, 100, (1, 8))
        base_out = model(x).logits.detach().clone()

        replaced = inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
        self.assertEqual(replaced, ["q_proj", "o_proj"])
        counts = count_parameters(model)
        self.assertGreater(counts["trainable"], 0)
        self.assertLess(counts["trainable"], counts["total"])

        # B=0 guarantees exact identity at initialization.
        init_out = model(x).logits.detach()
        self.assertTrue(torch.allclose(base_out, init_out, atol=1e-6))

        # Perturb B so LoRA diverges from base, then verify disable_lora and checkpoint round-trip.
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.fill_(0.25)

        lora_out = model(x).logits.detach()
        self.assertFalse(torch.allclose(base_out, lora_out, atol=1e-4))
        with disable_lora(model):
            disabled_out = model(x).logits.detach()
        self.assertTrue(torch.allclose(base_out, disabled_out, atol=1e-6))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = save_lora_checkpoint(model, Path(tmpdir) / "adapter.pt", metadata={"round": 10})
            with torch.no_grad():
                for module in model.modules():
                    if isinstance(module, LoRALinear):
                        module.lora_B.zero_()
            self.assertTrue(torch.allclose(base_out, model(x).logits.detach(), atol=1e-6))
            meta = load_lora_checkpoint(model, ckpt)
            self.assertEqual(meta["round"], 10)
            self.assertTrue(torch.allclose(lora_out, model(x).logits.detach(), atol=1e-6))

    def test_topk_jsd_kl_and_dpo_properties(self):
        logits_a = torch.tensor([[2.0, 0.5, -1.0, 0.0, -2.0], [0.1, 1.2, 0.3, -0.5, 0.0]], requires_grad=True)
        logits_b = torch.tensor([[0.0, 2.0, 1.5, -1.0, -2.0], [1.5, 0.1, -0.4, 0.8, 0.0]])

        jsd_same = student_teacher_topk_jsd(logits_a, logits_a.detach(), topk=3)
        self.assertAlmostEqual(float(jsd_same), 0.0, places=6)

        jsd_diff = student_teacher_topk_jsd(logits_a, logits_b, topk=3)
        self.assertGreater(float(jsd_diff), 0.0)
        self.assertLessEqual(float(jsd_diff), math.log(2) + 1e-6)
        jsd_diff.backward()
        self.assertIsNotNone(logits_a.grad)
        self.assertTrue(torch.isfinite(logits_a.grad).all())

        kl_same = topk_kl_anchor(logits_b, logits_b, topk=3)
        self.assertAlmostEqual(float(kl_same), 0.0, places=6)

        # DPO loss decreases when policy raises win over lose relative to ref.
        win_lp_good = sequence_sum_logprob(torch.tensor([[4.0, 0.0]]), [0])
        lose_lp_good = sequence_sum_logprob(torch.tensor([[0.0, 4.0]]), [0])
        ref_win = torch.tensor(0.0)
        ref_lose = torch.tensor(0.0)
        loss_good = dpo_loss(win_lp_good, lose_lp_good, ref_win, ref_lose, beta=0.1)
        loss_bad = dpo_loss(lose_lp_good, win_lp_good, ref_win, ref_lose, beta=0.1)
        self.assertLess(float(loss_good), float(loss_bad))

    def test_split_448_unseen_and_no_attribute_leak(self):
        seen = split_questions(DATA_FILE, TRAIN_QUERIES, split="seen")
        unseen = split_questions(DATA_FILE, TRAIN_QUERIES, split="unseen")
        self.assertEqual(len(seen), 100)
        self.assertEqual(len(unseen), 448)
        self.assertEqual({q.question_id for q in seen} & {q.question_id for q in unseen}, set())

        records, skipped = load_offline_stream(PREFERENCES, attribute="creative", guideline_mode="induced")
        self.assertEqual(skipped, 0)
        self.assertEqual(len(records), 100)
        self.assertTrue(all("creative as much as possible" not in r["query"] for r in records))
        self.assertNotIn("creative as much as possible", format_eval_prompt("Hello?", "bare"))
        self.assertIn("creative as much as possible", format_eval_prompt("Hello?", "attribute"))

    def test_simulated_online_training_smoke_all_methods(self):
        records, _ = load_offline_stream(PREFERENCES, attribute="creative", guideline_mode="induced")
        short_records = records[:3]
        tokenizer = MockTokenizer()

        for method in ("online_dpo", "nlf_only", "sdpo_hybrid"):
            torch.manual_seed(1)
            model = TinyTransformerLike()
            inject_lora(model, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
            with tempfile.TemporaryDirectory() as tmpdir:
                summary = train_online_stream(
                    model,
                    tokenizer,
                    short_records,
                    method=method,
                    output_dir=tmpdir,
                    lr=1e-3,
                    steps_per_round=1,
                    replay_k=2,
                    warmup_steps=1,
                    topk=16,
                    save_rounds=(0, 3),
                )
                self.assertEqual(summary["n_rounds"], 3)
                self.assertTrue(Path(tmpdir, "checkpoints/round_000.pt").is_file())
                self.assertTrue(Path(tmpdir, "checkpoints/round_003.pt").is_file())
                self.assertTrue(math.isfinite(summary["final_loss"]))
                if method == "nlf_only":
                    self.assertEqual(summary["final_loss_dpo"], 0.0)
                if method == "online_dpo":
                    self.assertEqual(summary["final_loss_sdpo"], 0.0)

    def test_text_health_detects_repetition(self):
        clean = ["One two three four five six seven eight.", "Alpha beta gamma delta epsilon zeta."]
        rep = ["hello world foo bar hello world foo bar hello world foo bar"]
        clean_h = compute_text_health(clean, [8, 6], [True, True])
        rep_h = compute_text_health(rep, [12], [False])
        self.assertEqual(clean_h["rep_4_mean"], 0.0)
        self.assertGreater(rep_h["rep_4_mean"], 0.5)
        self.assertEqual(clean_h["eos_stop_rate"], 1.0)
        self.assertEqual(rep_h["eos_stop_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
