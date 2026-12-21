"""Pure-CPU unit tests for fairness guardrails and M1.2/M1.3 code remediations."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from pref_sdpo.eval_main import _generate_and_save, parse_args as parse_eval_args
from pref_sdpo.memory import create_memory
from pref_sdpo.summarize_table1 import summarize_directory
from pref_sdpo.train_online import (
    TrainConfig,
    _consolidation_freeze_round,
    _rubric_hash,
    _train as _run_train,
    _should_compile_round,
    run as run_train,
)


def test_should_compile_round_freezes_in_final_consolidation_window():
    assert _consolidation_freeze_round(50) == 40
    assert _consolidation_freeze_round(40) == 32
    assert _consolidation_freeze_round(100) == 80
    assert _consolidation_freeze_round(5) == 5

    mem = create_memory("evidence_dual_store", ltm_promote_count=3)
    mem.current_rubric = "- Keep answers concise.\n- Stop cleanly."
    mem.ltm_dirty = True
    mem.pending_count = 3

    # Active up to R40, frozen on R41..R50 unless shift_detected
    assert _should_compile_round(40, 50, mem, None) is True
    assert _should_compile_round(41, 50, mem, None) is False
    assert _should_compile_round(50, 50, mem, None) is False
    assert _should_compile_round(50, 50, mem, {"shift_detected": True}) is True

    # 40-round PRELUDE Summ freezes after R32
    assert _should_compile_round(32, 40, mem, None) is True
    assert _should_compile_round(33, 40, mem, None) is False
    assert _should_compile_round(40, 40, mem, None) is False

    # Cold-start still compiles if current_rubric is empty
    mem_empty = create_memory("evidence_dual_store", ltm_promote_count=3)
    mem_empty.pending_count = 2
    assert _should_compile_round(45, 50, mem_empty, None) is True


def test_compile_happens_before_teacher_rollout_and_hashes_match(tmp_path: Path, monkeypatch):
    # Static ordering check inside train_online._train
    src = inspect.getsource(_run_train)
    assert src.index("Closed-loop distillability compilation BEFORE teacher rollout") < src.index(
        "4) Teacher support rollout"
    )
    assert src.index("torch.manual_seed(cfg.seed)") < src.index("inject_lora(model")

    # End-to-end 1-round mock check verifying teacher prompt receives the newly compiled rubric
    import torch

    class _DummyTokenizer:
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    monkeypatch.setattr("pref_sdpo.train_online.load_backbone", lambda *a, **kw: (_DummyTokenizer(), _DummyModel(), "qwen2"))
    monkeypatch.setattr("pref_sdpo.train_online.inject_lora", lambda *a, **kw: None)
    monkeypatch.setattr("pref_sdpo.train_online.lora_parameters", lambda m: [m.w])
    monkeypatch.setattr("pref_sdpo.train_online.lora_state_dict", lambda m: m.state_dict())
    monkeypatch.setattr("pref_sdpo.train_online.load_anchor_pool", lambda **kw: [])
    monkeypatch.setattr("pref_sdpo.train_online.LocalTextEmbedder", lambda *a, **kw: None)
    monkeypatch.setattr("pref_sdpo.train_online.load_helpsteer2_split", lambda ds, seed, num_train=100: {
        "attribute": "concise",
        "train": [{"query": "Explain tides.", "attribute": "concise"}],
        "test": [{"id": "q0", "query": "Test?"}],
    })
    monkeypatch.setattr(
        "pref_sdpo.train_online.UserSimulatorClient.simulate_helpsteer_critique",
        lambda self, q, r, attr: "Keep answers concise.",
    )
    monkeypatch.setattr(
        "pref_sdpo.memory.PreferenceMemory.ingest_feedback",
        lambda self, *a, **kw: (
            setattr(self, "ltm_dirty", True),
            {"shift_detected": False, "extracted_pairs": [("Keep answers concise.", "concise")]},
        )[1],
    )

    class _FakeCompileRes:
        rubric_text = "- Compiled fresh rubric line.\n- Stop concisely."
        distillability_score = 0.9
        m_adv = 0.2
        m_ent = 0.1
        m_ctrl = 0.9
        c_sem_min = 0.9
        did_rewrite = False
        used_fallback = False
        passed_gates = True
        failed_gates = []
        confidence_weight = 0.9

    monkeypatch.setattr(
        "pref_sdpo.compiler.DistillabilityCompiler.compile",
        lambda self, *a, **kw: _FakeCompileRes(),
    )

    seen_prompts: list[str] = []

    def _fake_gen(model, tokenizer, model_family, prompt_text, **kwargs):
        seen_prompts.append(prompt_text)
        return ["Mock answer."], 0

    monkeypatch.setattr("pref_sdpo.train_online._generate_one", _fake_gen)
    monkeypatch.setattr(
        "pref_sdpo.train_online.compute_method_sample_loss",
        lambda *a, **kw: (torch.zeros((), requires_grad=False), {}),
    )

    out_dir = tmp_path / "run_order"
    summary = run_train(
        TrainConfig(
            backbone="qwen2_7b",
            dataset="hs2_concise",
            method="pref_sdpo",
            seed=42,
            device="cpu",
            max_rounds=1,
            steps_per_round=3,
            offline_mock_sim=True,
            output_dir=str(out_dir),
        )
    )
    assert summary["planned_optimizer_steps"] == summary["skipped_optimizer_steps"] == 3
    assert summary["total_optimizer_steps"] == summary["scheduler_steps"] == 0
    # First generation = student (raw query), second generation = teacher (must contain compiled rubric!)
    assert len(seen_prompts) == 2
    assert "Compiled fresh rubric line." not in seen_prompts[0]
    assert "Compiled fresh rubric line." in seen_prompts[1]

    with (out_dir / "interactions.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 1
    expected_hash = _rubric_hash(_FakeCompileRes.rubric_text)
    assert rows[0]["active_rubric_hash"] == expected_hash
    assert rows[0]["teacher_rubric_hash"] == expected_hash


def test_eval_main_inherits_max_new_tokens_from_train_summary(tmp_path: Path, monkeypatch):
    args = parse_eval_args(["--run_dir", str(tmp_path), "--gen_only", "--device", "cpu"])
    assert args.max_new_tokens is None

    captured_max_new: list[int] = []
    monkeypatch.setattr("pref_sdpo.eval_main.load_backbone", lambda *a, **kw: (object(), object(), "qwen2"))
    monkeypatch.setattr(
        "pref_sdpo.eval_main.load_prelude_split",
        lambda ds, seed, user_id=None: {
            "user_ids": ["ccby"],
            "users": {
                "ccby": {
                    "test": [
                        {
                            "id": "e0",
                            "prompt": "Write email.",
                            "user_id": "ccby",
                            "task_kind": "email",
                            "article": "Notes",
                            "user_pref": "polite",
                        }
                    ]
                }
            },
        },
    )

    def _fake_batch(model, tokenizer, model_family, eval_prompts, *, batch_size=32, max_new_tokens=256):
        captured_max_new.append(int(max_new_tokens))
        return ["Email body."], 1.0, 0, 20.0, [True], [20]

    monkeypatch.setattr("pref_sdpo.eval_main._generate_batch", _fake_batch)

    train_summary = {
        "backbone": "qwen2_7b",
        "dataset": "prelude_email",
        "user_id": "ccby",
        "method": "base",
        "seed": 42,
        "final_rubric": "",
        "config": {"max_new_tokens": 384},
    }
    _, meta = _generate_and_save(
        args,
        tmp_path,
        train_summary,
        backbone="qwen2_7b",
        dataset="prelude_email",
        method="base",
        seed=42,
    )
    assert captured_max_new == [384]
    assert meta["max_new_tokens"] == 384


def test_summarize_table1_skips_incomplete_prelude_and_aligns_bootstrap_by_seed(tmp_path: Path):
    root = tmp_path / "qwen2_7b"

    def _w(rel: str, payload: dict):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Seed 42 complete (5/5 summ, 4/4 email) for pref_sdpo & online_icl
    summ_users = ["cnn_dailymail", "slf5k", "wikipedia", "CShorten__ML-ArXiv-Papers", "imdb"]
    email_users = ["ccby", "slf5k", "ampere", "paper_tweet"]
    for method, base_acc in (("pref_sdpo", 85.0), ("online_icl", 75.0)):
        for u in summ_users:
            _w(
                f"prelude_summ/{method}/seed_42/users/{u}/eval_summary.json",
                {
                    "backbone": "qwen2_7b",
                    "dataset": "prelude_summ",
                    "user_id": u.replace("__", "/"),
                    "method": method,
                    "seed": 42,
                    "num_eval": 40,
                    "metrics": {"edit_cost": 20.0, "pref_acc": base_acc},
                },
            )
        for u in email_users:
            _w(
                f"prelude_email/{method}/seed_42/users/{u}/eval_summary.json",
                {
                    "backbone": "qwen2_7b",
                    "dataset": "prelude_email",
                    "user_id": u,
                    "method": method,
                    "seed": 42,
                    "num_eval": 50,
                    "metrics": {"edit_cost": 25.0, "pref_acc": base_acc - 5.0},
                },
            )
        # Seed 123 has only 2/4 email users (incomplete!) -> MUST be skipped in strict formal summary
        for u in email_users[:2]:
            _w(
                f"prelude_email/{method}/seed_123/users/{u}/eval_summary.json",
                {
                    "backbone": "qwen2_7b",
                    "dataset": "prelude_email",
                    "user_id": u,
                    "method": method,
                    "seed": 123,
                    "num_eval": 50,
                    "metrics": {"edit_cost": 1.0, "pref_acc": 99.0},
                },
            )

    # Seed alignment check on hs2_concise:
    # pref_sdpo has seeds {42: 70.0, 456: 90.0}; online_icl has seeds {42: 60.0, 123: 95.0}
    # Only common seed 42 should be paired (mean_diff = 70 - 60 = +10.0), NOT index-paired against 123!
    _w(
        "hs2_concise/pref_sdpo/seed_42/eval_summary.json",
        {"backbone": "qwen2_7b", "dataset": "hs2_concise", "method": "pref_sdpo", "seed": 42, "metrics": {"armorm_if_100": 70.0}},
    )
    _w(
        "hs2_concise/pref_sdpo/seed_456/eval_summary.json",
        {"backbone": "qwen2_7b", "dataset": "hs2_concise", "method": "pref_sdpo", "seed": 456, "metrics": {"armorm_if_100": 90.0}},
    )
    _w(
        "hs2_concise/online_icl/seed_42/eval_summary.json",
        {"backbone": "qwen2_7b", "dataset": "hs2_concise", "method": "online_icl", "seed": 42, "metrics": {"armorm_if_100": 60.0}},
    )
    _w(
        "hs2_concise/online_icl/seed_123/eval_summary.json",
        {"backbone": "qwen2_7b", "dataset": "hs2_concise", "method": "online_icl", "seed": 123, "metrics": {"armorm_if_100": 95.0}},
    )

    payload = summarize_directory(root, root / "summary_strict", strict_complete=True)
    assert len(payload["skipped_incomplete"]) == 2
    assert all(x["seed"] == 123 and x["dataset"] == "prelude_email" for x in payload["skipped_incomplete"])

    pref_row = next(r for r in payload["rows"] if r["method"] == "pref_sdpo")
    # Incomplete seed 123 email must NOT pull prelude_email down from 25.0
    assert pref_row["prelude_email"][0] == pytest.approx(25.0)
    assert pref_row["prelude_acc"][0] == pytest.approx(82.5)

    sig = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_online_icl::hs2_conc"]
    assert sig["seeds"] == [42]
    assert sig["mean_diff"] == pytest.approx(10.0)
