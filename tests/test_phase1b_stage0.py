"""CPU unit tests for Phase 1B Stage 1B-0: LoRA merge, EOS alignment, norm-DPO, M5 gate, M3 memory, and trainer."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tta_sdpo.diag_teacher import align_response
from tta_sdpo.lora import (
    LoRALinear,
    disable_lora,
    inject_lora,
    merge_lora,
    unmerge_lora,
)
from tta_sdpo.losses import (
    dpo_loss,
    m5_consistency_gate,
    normalized_dpo_loss,
    sequence_mean_logprob,
    sequence_sum_logprob,
    teacher_advantage_margin,
)
from tta_sdpo.rubric_memory import RubricMemory, build_m3_messages, parse_and_validate_rubric
from tta_sdpo.stage1b0 import (
    load_stream_with_comments,
    lr_multiplier,
    reset_lora_weights,
    train_stage1b0_run,
)

ROOT = Path(__file__).resolve().parent.parent
PREFERENCES = ROOT / "outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl"


class MockTokenizer:
    eos_token_id = 4
    pad_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        if not tokenize:
            chunks = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                chunks.append("<assistant>")
            return "\n".join(chunks)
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

    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=False):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [[min(126, max(6, ord(ch))) for ch in t[-24:]] or [65] for t in texts]
        width = max(len(seq) for seq in encoded)
        padded = [[0] * (width - len(seq)) + seq for seq in encoded]

        class _Batch(dict):
            def to(self, device):
                return _Batch({k: v.to(device) for k, v in self.items()})

        return _Batch(input_ids=torch.tensor(padded, dtype=torch.long))

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def convert_ids_to_tokens(self, token_id):
        return "<|im_end|>" if token_id == 4 else f"tok_{token_id}"

    def decode(self, ids, skip_special_tokens=False):
        if list(ids) == [5]:
            return "\n"
        return "".join(chr(i) for i in ids if 32 <= i < 127)


class TinyCausalLM(nn.Module):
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

    def generate(self, input_ids, num_return_sequences=1, max_new_tokens=16, **kwargs):
        batch = input_ids.shape[0]
        expanded = input_ids.repeat_interleave(num_return_sequences, dim=0)
        suffix = torch.tensor([ord(ch) for ch in "Creative playful answer."] + [4], dtype=torch.long)
        suffix = suffix.unsqueeze(0).expand(batch * num_return_sequences, -1).to(input_ids.device)
        return torch.cat([expanded, suffix], dim=1)


class Phase1BStage0Tests(unittest.TestCase):
    def test_lora_merge_unmerge_exact_equivalence(self):
        torch.manual_seed(0)
        model = TinyCausalLM()
        inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.normal_(std=0.2)

        x = torch.randint(6, 120, (2, 10))
        unmerged_out = model(x).logits.detach().clone()
        with disable_lora(model):
            base_out = model(x).logits.detach().clone()

        self.assertEqual(merge_lora(model), 2)
        merged_out = model(x).logits.detach().clone()
        self.assertTrue(torch.allclose(unmerged_out, merged_out, atol=1e-5))

        with self.assertRaises(RuntimeError):
            with disable_lora(model):
                pass

        self.assertEqual(unmerge_lora(model), 2)
        with disable_lora(model):
            restored_base = model(x).logits.detach().clone()
        self.assertTrue(torch.allclose(base_out, restored_base, atol=1e-6))

        reset_lora_weights(model, seed=42)
        reset_out = model(x).logits.detach().clone()
        self.assertTrue(torch.allclose(base_out, reset_out, atol=1e-6))

    def test_lora_bf16_merge_unmerge_bit_exact_restore(self):
        torch.manual_seed(3)
        model = TinyCausalLM().to(dtype=torch.bfloat16)
        inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.normal_(std=0.02)
        orig_q = model.q_proj.base_layer.weight.detach().clone()
        orig_o = model.o_proj.base_layer.weight.detach().clone()

        self.assertEqual(merge_lora(model), 2)
        self.assertEqual(unmerge_lora(model), 2)
        self.assertTrue(torch.equal(orig_q, model.q_proj.base_layer.weight))
        self.assertTrue(torch.equal(orig_o, model.o_proj.base_layer.weight))

    def test_align_response_include_eos(self):
        tok = MockTokenizer()
        no_eos = align_response(tok, "Question?", "Short reply.", include_eos=False)
        with_eos = align_response(tok, "Question?", "Short reply.", include_eos=True)
        self.assertEqual(len(with_eos["response_ids"]), len(no_eos["response_ids"]) + 1)
        self.assertEqual(with_eos["response_ids"][:-1], no_eos["response_ids"])
        self.assertEqual(with_eos["response_ids"][-1], 4)  # <|im_end|>
        self.assertEqual(with_eos["logit_end"] - with_eos["logit_start"], len(with_eos["response_ids"]))

    def test_normalized_dpo_gradient_scale_and_m5_gate(self):
        torch.manual_seed(7)
        length, vocab = 80, 16
        w_sum = torch.randn(length, vocab, requires_grad=True)
        l_sum = torch.randn(length, vocab, requires_grad=True)
        ref_w = torch.randn(length, vocab)
        ref_l = torch.randn(length, vocab)
        ids = torch.randint(0, vocab, (length,))

        loss_sum = dpo_loss(
            sequence_sum_logprob(w_sum, ids),
            sequence_sum_logprob(l_sum, ids),
            sequence_sum_logprob(ref_w, ids),
            sequence_sum_logprob(ref_l, ids),
            beta=0.1,
        )
        loss_sum.backward()
        sum_gnorm = float(w_sum.grad.norm())

        w_norm = w_sum.detach().clone().requires_grad_(True)
        l_norm = l_sum.detach().clone().requires_grad_(True)
        loss_norm = normalized_dpo_loss(
            sequence_mean_logprob(w_norm, ids),
            sequence_mean_logprob(l_norm, ids),
            sequence_mean_logprob(ref_w, ids),
            sequence_mean_logprob(ref_l, ids),
            beta=2.0,
        )
        loss_norm.backward()
        norm_gnorm = float(w_norm.grad.norm())
        # Length normalization must dramatically lower gradient magnitude vs sequence sum.
        self.assertLess(norm_gnorm, sum_gnorm * 0.5)

        # M5 consistency gate behavior.
        tea_w = torch.zeros(4, 5)
        tea_w[:, 0] = 3.0
        tea_l = torch.zeros(4, 5)
        tea_l[:, 1] = 3.0
        ref_zero = torch.zeros(4, 5)
        margin_pos = teacher_advantage_margin(tea_w, ref_zero, [0, 0, 0, 0], tea_l, ref_zero, [0, 0, 0, 0])
        self.assertGreater(margin_pos, 0.5)
        self.assertEqual(m5_consistency_gate(margin_pos, threshold=0.02, mode="hard"), 1.0)
        self.assertEqual(m5_consistency_gate(-0.10, threshold=0.02, mode="hard"), 0.0)
        self.assertEqual(m5_consistency_gate(-0.10, threshold=0.02, mode="none"), 1.0)
        soft_low = m5_consistency_gate(-0.10, threshold=0.02, mode="soft", temperature=0.05)
        soft_high = m5_consistency_gate(0.10, threshold=0.02, mode="soft", temperature=0.05)
        self.assertGreater(soft_high, soft_low)
        self.assertGreater(soft_low, 0.0)
        self.assertLess(soft_high, 1.0)

    def test_rubric_memory_parse_validate_and_rollback(self):
        msgs = build_m3_messages("", ["Add playful framing.", "Avoid generic checklists."])
        self.assertEqual(len(msgs), 2)

        raw = (
            "Here are the updated rules:\n"
            "- Avoid generic, conventional bullet lists.\n"
            "- **Playful twist**: Include an unexpected, imaginative framing.\n"
            "- Avoid generic, conventional bullet lists.\n"
            "- Ground ideas in concrete, actionable steps.\n"
        )
        formatted, rules, reason = parse_and_validate_rubric(raw, max_rules=5, max_tokens=120)
        self.assertEqual(reason, "ok")
        self.assertEqual(len(rules), 3)
        self.assertIsNotNone(formatted)
        self.assertNotIn("**", formatted)

        mem = RubricMemory(update_rounds=(3, 6))
        mem.add_comment("Comment one")
        mem.add_comment("Comment two")
        self.assertFalse(mem.should_update(2))
        mem.add_comment("Comment three")
        self.assertTrue(mem.should_update(3))

        ok_rec = mem.apply_raw_update(3, raw, num_comments_used=3)
        self.assertTrue(ok_rec["accepted"])
        saved_rubric = mem.current_rubric

        # Invalid output must roll back to previous valid rubric without corrupting state.
        bad_rec = mem.apply_raw_update(6, "Sorry, I cannot summarize this.", num_comments_used=1)
        self.assertFalse(bad_rec["accepted"])
        self.assertEqual(mem.current_rubric, saved_rubric)

    def test_cosine_schedule_and_stage1b0_smoke(self):
        self.assertAlmostEqual(lr_multiplier(0, 100, 10, "cosine", 0.2), 0.1)
        self.assertAlmostEqual(lr_multiplier(9, 100, 10, "cosine", 0.2), 1.0)
        self.assertAlmostEqual(lr_multiplier(100, 100, 10, "cosine", 0.2), 0.2)

        records = load_stream_with_comments(PREFERENCES, attribute="creative")[:4]
        self.assertEqual(len(records), 4)
        self.assertTrue(all(r["comment"] for r in records))

        tok = MockTokenizer()
        model = TinyCausalLM()
        inject_lora(model, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))

        # Test causal auto_m3 + mixed_support and hybrid_norm_m5
        snapshots = {3: "- Include playful, imaginative twists.\n- Avoid generic bullet lists."}
        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = train_stage1b0_run(
                model,
                tok,
                records,
                Path(tmpdir) / "mixed_m3",
                run_name="mixed_m3",
                method="nlf_only",
                rollout_mode="mixed_support",
                rubric_source="auto_m3",
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                beta_kl=0.02,
                include_eos=True,
                save_rounds=(4,),
                precomputed_m3_snapshots=snapshots,
            )
            self.assertTrue(math.isfinite(s1["final_loss"]))
            self.assertTrue(Path(tmpdir, "mixed_m3/checkpoints/round_004.pt").is_file())
            self.assertEqual(s1["final_rubric"], snapshots[3])

            s2 = train_stage1b0_run(
                model,
                tok,
                records,
                Path(tmpdir) / "hybrid_m5",
                run_name="hybrid_m5",
                method="sdpo_hybrid",
                rollout_mode="offline",
                rubric_source="induced",
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                dpo_mode="normalized",
                beta_dpo_norm=2.0,
                lambda_dpo=0.5,
                beta_kl=0.02,
                m5_gate_mode="hard",
                m5_threshold=0.02,
                include_eos=True,
                save_rounds=(4,),
            )
            self.assertTrue(math.isfinite(s2["final_loss"]))
            self.assertIsNotNone(s2["mean_m5_weight"])

    def test_stage1b3_ablation_modes_teacher_only_turn_critique_and_stale_replay(self):
        records = load_stream_with_comments(PREFERENCES, attribute="creative")[:4]
        tok = MockTokenizer()
        model = TinyCausalLM()
        inject_lora(model, r=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "o_proj"))

        with tempfile.TemporaryDirectory() as tmpdir:
            s_tea = train_stage1b0_run(
                model,
                tok,
                records,
                Path(tmpdir) / "teacher_only",
                run_name="teacher_only",
                method="nlf_only",
                rollout_mode="teacher_only",
                rubric_source="induced",
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                save_rounds=(4,),
            )
            self.assertTrue(math.isfinite(s_tea["final_loss"]))
            self.assertEqual(s_tea["rollout_mode"], "teacher_only")

            s_turn = train_stage1b0_run(
                model,
                tok,
                records,
                Path(tmpdir) / "turn_critique",
                run_name="turn_critique",
                method="nlf_only",
                rollout_mode="mixed_support",
                rubric_source="turn_critique",
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                save_rounds=(4,),
            )
            self.assertTrue(math.isfinite(s_turn["final_loss"]))
            self.assertEqual(s_turn["rubric_source"], "turn_critique")

            snapshots = {
                2: "- Use playful framing.",
                4: "- Include concrete twists.\n- Avoid generic lists.",
            }
            s_stale = train_stage1b0_run(
                model,
                tok,
                records,
                Path(tmpdir) / "stale_replay",
                run_name="stale_replay",
                method="nlf_only",
                rollout_mode="mixed_support",
                rubric_source="auto_m3",
                replay_rubric_mode="stale",
                lr=1e-3,
                steps_per_round=1,
                replay_k=2,
                warmup_steps=1,
                topk=16,
                save_rounds=(4,),
                precomputed_m3_snapshots=snapshots,
            )
            self.assertTrue(math.isfinite(s_stale["final_loss"]))
            self.assertEqual(s_stale["replay_rubric_mode"], "stale")
            self.assertEqual(s_stale["final_rubric"], snapshots[4])


if __name__ == "__main__":
    unittest.main()
