"""CPU unit tests for pref_sdpo.decomp_eval."""

from __future__ import annotations

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from pref_sdpo import decomp_eval as de


def test_ols_treatment_effect_recovers_true_signal_with_confounders():
    rows = []
    # True model: score = 50 + 4.0 * treat + 2.0 * (chars / 1000) - 5.0 * is_trunc
    for i in range(40):
        treat = float(i % 2)
        chars = 600 + (i * 37) % 700 + (300 if treat else 0)
        eos = (i % 3) != 0 if treat else (i % 2) == 0
        is_trunc = 0.0 if eos else 1.0
        score = 50.0 + 4.0 * treat + 2.0 * (chars / 1000.0) - 5.0 * is_trunc
        rows.append((treat, chars, eos, score))
    assert de.ols_treatment_effect(rows) == pytest.approx(4.0, abs=1e-6)


def test_compute_jsr_weighted_kappa_and_calibration_gate():
    assert de.compute_jsr([70.0, 55.0, 80.0, 60.0], [65.0, 75.0, 50.0, 60.0], 60.0, 60.0) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        de.compute_jsr([70.0], [70.0, 80.0], 60.0, 60.0)

    assert de.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert de.weighted_kappa([1, 2, 4, 5], [1, 2, 4, 4]) > 0.80

    blocked = de.check_calibration_gate(pairwise_reversal_rate=0.21, pointwise_kappa=0.65)
    assert not blocked["approved"]
    ok_pair = de.check_calibration_gate(pairwise_reversal_rate=0.08)
    assert ok_pair["approved"] and ok_pair["pairwise_ok"]
    ok_point = de.check_calibration_gate(pointwise_kappa=0.82)
    assert ok_point["approved"] and ok_point["pointwise_ok"]


def test_layer2_full_eval_blocked_if_calibration_fails(tmp_path):
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"gate": {"approved": False}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="blocked"):
        de.run_layer2_full_eval(calibration_path=cal, out_dir=tmp_path / "full")


def test_summarize_armorm_dims_computes_delta_correlations(tmp_path, monkeypatch):
    out_root = tmp_path / "dims"
    specs = []
    for arm, vals_a, vals_b in (
        ("Teacher", [60.0, 62.0, 64.0], [65.0, 66.0, 67.0]),
        ("Mixed50", [62.0, 66.0, 70.0], [64.0, 68.0, 72.0]),
    ):
        for ds, (da, db) in de.COMPOSITE_DIMS.items():
            for s in (42, 123, 456):
                p = out_root / arm / ds / str(s)
                p.mkdir(parents=True)
                (p / f"{da}.json").write_text(json.dumps({"scores_100": vals_a}))
                (p / f"{db}.json").write_text(json.dumps({"scores_100": vals_b}))
                specs.append(SimpleNamespace(fixed_arm=arm, dataset=ds, seed=s, unit_id=f"{arm}:{ds}:{s}", output_dir=str(p)))
    monkeypatch.setattr(de, "_all_unit_specs", lambda *a, **kw: specs)
    rep = de.summarize_armorm_dims(out_root=out_root)
    d = rep["delta_correlations"]["Mixed50-Teacher"]["hs2_creative_concise"]
    assert d["delta_creative"] == pytest.approx(4.0)
    assert d["delta_concise"] == pytest.approx(2.0)
    assert d["delta_dim_pearson_mean"] == pytest.approx(1.0)
    assert d["delta_jsr_pp"]["60"] == pytest.approx(0.0)


def test_score_single_dim_armorm_rejects_without_guard(monkeypatch):
    def reject(*args, **kwargs):
        raise RuntimeError("Missing GPU guard")

    monkeypatch.setattr(de, "require_gpu_guard", reject)
    with pytest.raises(RuntimeError, match="Missing GPU guard"):
        de.score_single_dim_armorm()


def test_score_single_dim_armorm_uses_score_field(monkeypatch, tmp_path):
    import rm_eval

    runs_root = tmp_path / "runs"
    out_root = tmp_path / "out"
    unit_dir = runs_root / "Mixed50" / "hs2_creative_concise" / "42"
    unit_dir.mkdir(parents=True)
    (unit_dir / "eval_generations.jsonl").write_text(
        json.dumps({"id": "q1", "query": "hi", "response": "ok"}) + "\n", encoding="utf-8"
    )
    fake_spec = SimpleNamespace(
        unit_id="Mixed50:qwen2_7b/hs2_creative_concise/-/pref_sdpo/seed_42",
        fixed_arm="Mixed50",
        dataset="hs2_creative_concise",
        seed=42,
        output_dir=str(unit_dir),
    )

    class FakeJudge:
        def __init__(self, **kw):
            self.attribute = kw["attribute"]

        def score_groups(self, *groups):
            val = 0.72 if self.attribute == "creative" else 0.65
            return [[{**row, "status": "scored", rm_eval.SCORE_FIELD: val} for row in g] for g in groups]

    monkeypatch.setattr(de, "require_gpu_guard", lambda *a, **kw: None)
    monkeypatch.setattr(de, "GpuSlot", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(de, "boundary", lambda: None)
    monkeypatch.setattr(de, "progress", lambda **kw: None)
    monkeypatch.setattr(de, "staged_weights", lambda p: p)
    monkeypatch.setattr(de, "_all_unit_specs", lambda *a, **kw: [fake_spec])
    monkeypatch.setattr(rm_eval, "PersonalizationRMEvaluator", FakeJudge)

    res = de.score_single_dim_armorm(runs_root=runs_root, out_root=out_root)
    assert res[fake_spec.unit_id]["creative"] == 72.0
    assert res[fake_spec.unit_id]["concise"] == 65.0
    assert res[fake_spec.unit_id]["jsr_60"] == 100.0
    assert res[fake_spec.unit_id]["jsr_70"] == 0.0
