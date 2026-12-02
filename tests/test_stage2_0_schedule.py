"""CPU tests for Stage 2-0 replay loading, gradient probes, optimizer isolation, and curricula."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_phase1b_stage0 import MockTokenizer, TinyCausalLM
from tta_sdpo.lora import LoRALinear, inject_lora, merge_lora, unmerge_lora
from tta_sdpo.stage2_0_schedule import (
    alignment_record,
    choose_dpo_lr_scale,
    load_interactions,
    pcgrad_project,
    run_schedule_training,
    schedule_weights,
    step_kinds,
)

ROOT = Path(__file__).resolve().parent.parent
CREATIVE_STREAM = (
    ROOT / "outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl"
)


def _toy_record() -> dict:
    return {
        "round": 1,
        "query": "What is a playful habit?",
        "student_rollouts": ["Alpha vivid answer.", "Beta plain answer."],
        "teacher_rollouts": ["Gamma imaginative answer."],
        "label": 0,
        "win_text": "Alpha vivid answer.",
        "lose_text": "Beta plain answer.",
        "active_rubric": "- Be playful and concrete.",
        "comment": "Add a concrete image.",
    }


def _run_arm(arm: str, hook):
    torch.manual_seed(0)
    model = TinyCausalLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
    with tempfile.TemporaryDirectory() as tmp:
        return run_schedule_training(
            model,
            MockTokenizer(),
            [_toy_record()],
            tmp,
            arm=arm,
            attribute="creative",
            grad_probe="never",
            max_rounds=1,
            replay_k=0,
            warmup_steps=0,
            resume=False,
            step_hook=hook,
            save_rounds=(),
            dpo_lr_scale=0.1,
        )


class Stage20ScheduleTests(unittest.TestCase):
    def test_load_interactions_reconstructs_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "interactions.jsonl"
            rows = [
                {
                    "round": 2,
                    "query": "Second question",
                    "student_rollouts": ["left answer", "right answer"],
                    "teacher_rollouts": ["teacher answer"],
                    "label": 1,
                    "critique_comment": "Be specific.",
                    "active_rubric": "- Use a concrete detail.",
                },
                {
                    "round": 1,
                    "query": "First question",
                    "student_rollouts": ["winner", "loser"],
                    "teacher_rollouts": [],
                    "label": 0,
                    "critique_comment": "",
                    "active_rubric": "",
                },
                {
                    "round": 3,
                    "query": "Broken question",
                    "student_rollouts": ["only one"],
                    "teacher_rollouts": [],
                    "label": 0,
                    "active_rubric": "",
                },
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            loaded = load_interactions(path)

        self.assertEqual([row["round"] for row in loaded], [1, 2, 3])
        self.assertEqual(loaded[0]["win_text"], "winner")
        self.assertEqual(loaded[0]["lose_text"], "loser")
        self.assertEqual(loaded[0]["active_rubric"], "")
        self.assertEqual(loaded[0]["teacher_rollouts"], [])
        self.assertEqual(loaded[1]["win_text"], "right answer")
        self.assertEqual(loaded[1]["lose_text"], "left answer")
        self.assertEqual(loaded[1]["teacher_rollouts"], ["teacher answer"])
        self.assertEqual(loaded[1]["active_rubric"], "- Use a concrete detail.")
        self.assertEqual(loaded[1]["comment"], "Be specific.")
        self.assertEqual(loaded[2]["win_text"], "")
        self.assertEqual(loaded[2]["lose_text"], "")

        if CREATIVE_STREAM.is_file():
            real = load_interactions(CREATIVE_STREAM)
            self.assertEqual(len(real), 100)
            for row in real:
                self.assertEqual(len(row["student_rollouts"]), 2)
                if row["label"] == 0:
                    self.assertEqual(row["win_text"], row["student_rollouts"][0])
                    self.assertEqual(row["lose_text"], row["student_rollouts"][1])
                else:
                    self.assertEqual(row["label"], 1)
                    self.assertEqual(row["win_text"], row["student_rollouts"][1])
                    self.assertEqual(row["lose_text"], row["student_rollouts"][0])

    def test_gradient_cosine_probe_exact(self):
        parallel_a = [torch.tensor([3.0, 0.0]), torch.tensor([0.0])]
        parallel_b = [torch.tensor([6.0, 0.0]), torch.tensor([0.0])]
        orthogonal = [torch.tensor([0.0, 4.0]), torch.tensor([0.0])]
        opposite = [torch.tensor([-3.0, 0.0]), torch.tensor([0.0])]
        same_direction = alignment_record(parallel_a, parallel_b, orthogonal)
        reverse = alignment_record(parallel_a, opposite, orthogonal)
        self.assertEqual(same_direction["cos_dpo_sdpo"], 1.0)
        self.assertEqual(same_direction["cos_dpo_kl"], 0.0)
        self.assertEqual(reverse["cos_dpo_sdpo"], -1.0)
        self.assertEqual(same_direction["norm_dpo"], 3.0)
        self.assertEqual(same_direction["norm_sdpo"], 6.0)
        self.assertEqual(same_direction["norm_ratio_dpo_to_sdpo"], 0.5)

    def test_separate_vs_shared_adamw_isolation(self):
        observed = {}

        def hook(event):
            if event["phase"] != "after" or event["kind"] != "dpo_kl":
                return
            opt_sdpo = event["optimizers"]["opt_sdpo"]
            opt_dpo = event["optimizers"]["opt_dpo"]
            dpo_sq = [
                float(state["exp_avg_sq"].abs().sum())
                for state in opt_dpo.state.values()
                if "exp_avg_sq" in state
            ]
            observed["sdpo_state"] = len(opt_sdpo.state)
            observed["dpo_sq"] = max(dpo_sq) if dpo_sq else 0.0

        _run_arm("A1", hook)
        self.assertEqual(observed["sdpo_state"], 0)
        self.assertGreater(observed["dpo_sq"], 0.0)

        shared = {}

        def shared_hook(event):
            if event["phase"] == "after" and event["kind"] == "dpo_kl":
                optimizer = event["optimizers"]["shared"]
                shared["state"] = len(optimizer.state)
                shared["sq"] = max(
                    float(state["exp_avg_sq"].abs().sum())
                    for state in optimizer.state.values()
                    if "exp_avg_sq" in state
                )

        _run_arm("A2", shared_hook)
        self.assertGreater(shared["state"], 0)
        self.assertGreater(shared["sq"], 0.0)

    def test_intra_round_execution_order(self):
        self.assertEqual(step_kinds("A1"), ["dpo_kl", "sdpo_kl"])
        self.assertEqual(step_kinds("A3"), ["sdpo_kl", "dpo_kl"])
        a1_order = []
        a3_order = []
        _run_arm("A1", lambda event: a1_order.append(event["kind"]) if event["phase"] == "before" else None)
        _run_arm("A3", lambda event: a3_order.append(event["kind"]) if event["phase"] == "before" else None)
        self.assertEqual(a1_order, ["dpo_kl", "sdpo_kl"])
        self.assertEqual(a3_order, ["sdpo_kl", "dpo_kl"])

    def test_curriculum_schedule_weights(self):
        a4_r1 = schedule_weights("A4", 1, True)
        a4_r25 = schedule_weights("A4", 25, True)
        a4_r40 = schedule_weights("A4", 40, True)
        a4_r100 = schedule_weights("A4", 100, True)
        a4_cold = schedule_weights("A4", 1, False)
        self.assertAlmostEqual(a4_r1["w_dpo"], 0.25)
        self.assertAlmostEqual(a4_r1["w_sdpo"], 0.20)
        self.assertAlmostEqual(a4_r25["w_dpo"], 0.05)
        self.assertAlmostEqual(a4_r25["w_sdpo"], 1.0)
        self.assertAlmostEqual(a4_r40["w_dpo"], 0.05 + (0.01 - 0.05) * (14 / 74))
        self.assertAlmostEqual(a4_r40["w_sdpo"], 1.0)
        self.assertAlmostEqual(a4_r100["w_dpo"], 0.01)
        self.assertAlmostEqual(a4_r100["w_sdpo"], 1.0)
        self.assertEqual(a4_cold["w_sdpo"], 0.0)
        self.assertAlmostEqual(a4_cold["w_dpo"], 0.25)

        for round_idx in (1, 25, 40):
            weights = schedule_weights("A5", round_idx, True)
            self.assertAlmostEqual(weights["w_dpo"], 0.01)
            self.assertAlmostEqual(weights["w_sdpo"], 1.0)
        a5_end = schedule_weights("A5", 100, True)
        self.assertAlmostEqual(a5_end["w_dpo"], 0.15)
        self.assertAlmostEqual(a5_end["w_sdpo"], 1.0)
        a5_cold = schedule_weights("A5", 1, False)
        self.assertEqual(a5_cold["w_sdpo"], 0.0)
        self.assertAlmostEqual(a5_cold["w_dpo"], 0.05)
        self.assertAlmostEqual(schedule_weights("A5", 40, False)["w_dpo"], 0.05)
        self.assertEqual(schedule_weights("A5", 40, False)["w_sdpo"], 0.0)

    def test_pcgrad_projection_orthogonality(self):
        conflicting_dpo = torch.tensor([1.0, 1.0])
        conflicting_sdpo = torch.tensor([-1.0, 0.0])
        projected = pcgrad_project(conflicting_dpo, conflicting_sdpo)
        self.assertAlmostEqual(float(torch.dot(projected, conflicting_sdpo.float())), 0.0, places=5)

        aligned_dpo = torch.tensor([2.0, 0.0])
        aligned_sdpo = torch.tensor([1.0, 0.0])
        kept = pcgrad_project(aligned_dpo, aligned_sdpo)
        self.assertTrue(torch.equal(kept, aligned_dpo.float()))

        orthogonal_dpo = torch.tensor([1.0, 0.0])
        orthogonal_sdpo = torch.tensor([0.0, 3.0])
        unchanged = pcgrad_project(orthogonal_dpo, orthogonal_sdpo)
        self.assertTrue(torch.equal(unchanged, orthogonal_dpo.float()))

    def test_select_dpo_lr_scale_prefers_healthy_seen_if(self):
        chosen = choose_dpo_lr_scale(
            [
                {
                    "scale": 0.20,
                    "seen_if": 0.80,
                    "chosen_lp_drop_rate": 0.1,
                    "head_loss": 0.2,
                    "tail_loss": 9.0,
                    "max_grad_norm": 2.0,
                    "finite": True,
                },
                {
                    "scale": 0.10,
                    "seen_if": 0.55,
                    "chosen_lp_drop_rate": 0.2,
                    "head_loss": 0.4,
                    "tail_loss": 0.3,
                    "max_grad_norm": 1.0,
                    "finite": True,
                },
                {
                    "scale": 0.05,
                    "seen_if": 0.50,
                    "chosen_lp_drop_rate": 0.05,
                    "head_loss": 0.4,
                    "tail_loss": 0.3,
                    "max_grad_norm": 1.0,
                    "finite": True,
                },
            ]
        )
        self.assertEqual(chosen["dpo_lr_scale"], 0.10)
        self.assertNotIn(0.20, chosen["healthy_scales"])

    def test_lora_alternate_merge_restores_base_weight(self):
        torch.manual_seed(3)
        model = TinyCausalLM().to(dtype=torch.bfloat16)
        inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "o_proj"))
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.normal_(std=0.02)
        original = model.q_proj.base_layer.weight.detach().clone()
        self.assertEqual(merge_lora(model, accumulate="bf16"), 2)
        self.assertEqual(unmerge_lora(model), 2)
        self.assertTrue(torch.equal(original, model.q_proj.base_layer.weight))

        self.assertEqual(merge_lora(model, accumulate="fp32_keep"), 2)
        self.assertEqual(model.q_proj.base_layer.weight.dtype, torch.float32)
        self.assertEqual(unmerge_lora(model), 2)
        self.assertEqual(model.q_proj.base_layer.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(original, model.q_proj.base_layer.weight))

    def test_lora_fp32_keep_forward_with_bias_bf16(self):
        torch.manual_seed(7)
        layer = torch.nn.Linear(8, 8, bias=True).to(dtype=torch.bfloat16)
        wrapper = LoRALinear(layer, r=4, alpha=8.0, dropout=0.0)
        with torch.no_grad():
            wrapper.lora_B.normal_(std=0.05)
        orig_weight = wrapper.base_layer.weight.detach().clone()
        orig_bias = wrapper.base_layer.bias.detach().clone()
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        with torch.no_grad():
            unmerged_out = wrapper(x)
        wrapper.merge(accumulate="fp32_keep")
        with torch.no_grad():
            merged_out = wrapper(x)
        self.assertEqual(merged_out.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(merged_out.float(), unmerged_out.float(), atol=1e-2, rtol=1e-2))
        wrapper.unmerge()
        self.assertEqual(wrapper.base_layer.weight.dtype, torch.bfloat16)
        self.assertEqual(wrapper.base_layer.bias.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(wrapper.base_layer.weight, orig_weight))
        self.assertTrue(torch.equal(wrapper.base_layer.bias, orig_bias))


if __name__ == "__main__":
    unittest.main()
