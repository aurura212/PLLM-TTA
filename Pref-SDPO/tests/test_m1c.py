"""CPU unit tests for Stage M1c 2x2 JSD/KL decoupling."""

from __future__ import annotations

import json
import torch
import pytest

from pref_sdpo import m1c
from pref_sdpo.batched_ops import _compute_slot_loss_from_logits
from pref_sdpo.resident_engine import _prepare_next_round


def _make_pref_sdpo_spec():
    s_al = {"response_ids": [1, 2, 3]}
    t_al = {"response_ids": [4, 5, 6]}
    return {
        "active": True,
        "kind": "pref_sdpo",
        "stu_count": 1,
        "tea_count": 1,
        "confidence": 1.0,
        "weight_seed": 42,
        "pol_als": [s_al, t_al],
        "ref_als": [s_al, t_al],
        "tea_als": [t_al, t_al],
    }


def test_c_arm_zeroes_student_jsd_but_keeps_student_kl_grad():
    spec = _make_pref_sdpo_spec()
    torch.manual_seed(0)
    pol_s = torch.randn(3, 120, requires_grad=True)
    pol_t = torch.randn(3, 120, requires_grad=True)
    ref_s = torch.randn(3, 120)
    ref_t = torch.randn(3, 120)
    tea_s1 = torch.randn(3, 120)
    tea_s2 = torch.randn(3, 120)  # completely different teacher logits on student trajectory
    tea_t = torch.randn(3, 120)

    loss1, det1 = _compute_slot_loss_from_logits(
        spec, [pol_s, pol_t], [ref_s, ref_t], [tea_s1, tea_t],
        topk=100, beta_kl=0.015, beta_dpo=2.0,
        teacher_support_weight=1.0, jsd_scale=2.0, weighting="uniform",
        diagnostics=None, task_kl_scope="all",
    )
    loss1.backward()
    grad1 = pol_s.grad.clone()

    pol_s.grad.zero_()
    pol_t.grad.zero_()
    loss2, _ = _compute_slot_loss_from_logits(
        spec, [pol_s, pol_t], [ref_s, ref_t], [tea_s2, tea_t],
        topk=100, beta_kl=0.015, beta_dpo=2.0,
        teacher_support_weight=1.0, jsd_scale=2.0, weighting="uniform",
        diagnostics=None, task_kl_scope="all",
    )
    loss2.backward()
    grad2 = pol_s.grad.clone()

    assert det1["loss_jsd_student"] == 0.0
    assert det1["loss_jsd_teacher"] > 0.0
    assert det1["loss_kl_student"] > 0.0
    assert det1["loss_kl_teacher"] > 0.0
    assert grad1.abs().max().item() > 0.0
    assert torch.allclose(grad1, grad2, atol=1e-7)


def test_e_arm_zeroes_student_kl_grad_but_keeps_student_jsd_grad():
    spec = _make_pref_sdpo_spec()
    torch.manual_seed(1)
    pol_s = torch.randn(3, 120, requires_grad=True)
    pol_t = torch.randn(3, 120, requires_grad=True)
    ref_s = torch.randn(3, 120)
    ref_t = torch.randn(3, 120)
    tea_s = torch.randn(3, 120)
    tea_t = torch.randn(3, 120)

    loss1, det1 = _compute_slot_loss_from_logits(
        spec, [pol_s, pol_t], [ref_s, ref_t], [tea_s, tea_t],
        topk=100, beta_kl=0.015, beta_dpo=2.0,
        teacher_support_weight=0.5, jsd_scale=2.0, weighting="uniform",
        diagnostics=None, task_kl_scope="teacher_only",
    )
    loss1.backward()
    grad_s_kl = pol_s.grad.clone()
    grad_t_kl = pol_t.grad.clone()

    pol_s.grad.zero_()
    pol_t.grad.zero_()
    loss2, _ = _compute_slot_loss_from_logits(
        spec, [pol_s, pol_t], [ref_s, ref_t], [tea_s, tea_t],
        topk=100, beta_kl=5.0, beta_dpo=2.0,
        teacher_support_weight=0.5, jsd_scale=2.0, weighting="uniform",
        diagnostics=None, task_kl_scope="teacher_only",
    )
    loss2.backward()
    grad_s_bigkl = pol_s.grad.clone()
    grad_t_bigkl = pol_t.grad.clone()

    assert det1["loss_kl_student"] == 0.0
    assert det1["loss_jsd_student"] > 0.0
    assert det1["loss_jsd_teacher"] > 0.0
    assert det1["loss_kl_teacher"] > 0.0
    assert grad_s_kl.abs().max().item() > 0.0
    assert torch.allclose(grad_s_kl, grad_s_bigkl, atol=1e-7)
    assert not torch.allclose(grad_t_kl, grad_t_bigkl, atol=1e-4)


def test_invalid_task_kl_scope_rejected():
    spec = _make_pref_sdpo_spec()
    pol = [torch.randn(3, 120), torch.randn(3, 120)]
    with pytest.raises(ValueError, match="task_kl_scope"):
        _compute_slot_loss_from_logits(
            spec, pol, pol, pol,
            topk=100, beta_kl=0.015, beta_dpo=2.0,
            teacher_support_weight=0.5, jsd_scale=2.0, weighting="uniform",
            diagnostics=None, task_kl_scope="invalid_scope",
        )


def test_m1c_units_and_guard_rejection(monkeypatch, tmp_path):
    specs = m1c.units(tmp_path, 50)
    assert len(specs) == 24
    assert len({u.unit_id for u in specs}) == 24
    assert {u.fixed_arm: (u.teacher_support_weight, u.task_kl_scope) for u in specs} == {
        "TeacherJSD_MixedKL": (1.0, "all"),
        "Mixed50JSD_TeacherKL": (0.5, "teacher_only"),
    }

    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    with pytest.raises(RuntimeError):
        m1c.guard_entry(m1c.PROD)


def test_verify_train_catches_decoupling_leak(monkeypatch, tmp_path):
    run = tmp_path / "c_run"
    src = tmp_path / "src"
    run.mkdir()
    src.mkdir()
    (run / "train_summary.json").write_text(json.dumps({
        "total_optimizer_steps": 3, "scheduler_steps": 3, "nan_count": 0,
        "empty_response_count": 0, "think_leak_count": 0, "external_api_calls": 0,
        "cache_hits": 0, "skipped_optimizer_steps": 0,
    }))
    row = {
        "round": 1, "query": "q", "confidence_weight": 1.0, "active_rubric": "r",
        "teacher_rollouts": ["t"], "student_rollouts": ["s"],
    }
    (run / "interactions.jsonl").write_text(json.dumps(row) + "\n")
    (src / "interactions.jsonl").write_text(json.dumps(row) + "\n")
    (run / "replay_audit.jsonl").write_text(json.dumps({"round": 1}) + "\n")
    (src / "replay_audit.jsonl").write_text(json.dumps({"round": 1}) + "\n")
    (run / "step_metrics.jsonl").write_text(
        "\n".join([json.dumps({"loss_jsd_student": 0.1, "loss_kl_student": 0.2})] * 3) + "\n"
    )
    u = m1c.DecoupledFixed(
        backbone="qwen2_7b", dataset="hs2_creative", method="pref_sdpo", seed=42,
        output_dir=str(run), fixed_arm="TeacherJSD_MixedKL",
        reuse_profile_from=str(src), max_rounds=1,
    )
    with pytest.raises(RuntimeError, match="Student JSD gradient leak"):
        m1c.verify_train(u)


@pytest.mark.parametrize("arm", ("TeacherJSD_MixedKL", "Mixed50JSD_TeacherKL"))
def test_m1c_arms_load_both_trajectories_in_prepare_next_round(arm):
    from types import SimpleNamespace
    from pref_sdpo.replay import rubric_hash

    row = dict(
        query="q",
        active_rubric="r",
        teacher_rubric_hash=rubric_hash("r"),
        teacher_rollouts=["t"],
        student_rollouts=["s"],
        confidence_weight=0.8,
    )
    spec = SimpleNamespace(fixed_arm=arm, method="pref_sdpo")
    ctx = SimpleNamespace(
        spec=spec,
        last_completed_round=0,
        train_items=[row],
        reused_schedule=["r"],
        is_prelude=False,
        source_rows=[row],
        reused_dir="src",
    )
    _prepare_next_round(ctx)
    assert ctx.phase == "need_update"
    assert ctx.round_teacher_rollouts == ["t"]
    assert ctx.round_student_rollouts == ["s"]
