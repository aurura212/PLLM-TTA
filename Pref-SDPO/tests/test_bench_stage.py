"""CPU unit tests for pref_sdpo.bench_stage."""

from __future__ import annotations

import json
import time

import pytest

from pref_sdpo import bench_stage as bs


def test_kv_bytes_and_tail_efficiency():
    qwen2 = bs.MODEL_SPECS["qwen2_7b"]
    # 2 * 28 * 4 * 128 * 2 bytes = 57,344 bytes / token
    assert bs.kv_bytes_per_token(qwen2, dtype_bytes=2) == 57344
    assert bs.tail_efficiency(200, 64) == pytest.approx(200 / 256)
    assert bs.tail_efficiency(200, 200) == pytest.approx(1.0)
    assert bs.tail_efficiency(50, 200) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bs.tail_efficiency(0, 64)


def test_estimate_stage_flags_small_samples_and_recommends_no_tail():
    est = bs.estimate_stage(
        model="qwen2_7b",
        stage="all",
        num_samples=200,
        candidates=(64, 128, 200, 256),
        coresident_mib=15050,
    )
    assert est["generate"]["recommended"]["eval_batch_size"] == 200
    assert est["generate"]["recommended"]["tail_efficiency"] == 1.0
    assert "train" in est and "score" in est

    small = bs.estimate_stage(model="qwen2_7b", stage="generate", num_samples=50)
    assert any("cross-adapter" in note for note in small["notes"])


def test_telemetry_sampler_and_summarize():
    values = iter([(0.0, 30000.0), (5.0, 30000.0), (95.0, 58000.0), (100.0, 60000.0)])

    def reader():
        return next(values, (100.0, 60000.0))

    with bs.TelemetrySampler(reader, interval_sec=0.05) as sampler:
        time.sleep(0.18)
    s = sampler.summary()
    assert s["peak_mem_mib"] == 60000.0
    assert s["min_mem_mib"] == 30000.0
    assert s["idle_pct"] > 0.0
    assert 0.0 <= s["p10_util_pct"] <= s["mean_util_pct"] <= 100.0


def test_select_best_normal_oom_and_idle_diagnosis():
    c_slow = bs.CandidateResult("generate", {"eval_batch_size": 64}, 200, 60.0, 3.3, 55.0, 10.0, 25.0, 40000.0, 41000.0)
    c_fast = bs.CandidateResult("generate", {"eval_batch_size": 200}, 200, 30.0, 6.7, 82.0, 40.0, 8.0, 45000.0, 60000.0)
    res = bs.select_best([c_slow, c_fast], max_peak_mib=68000.0, target_util_pct=70.0)
    assert res["status"] == "ok"
    assert res["recommended"]["params"] == {"eval_batch_size": 200}

    # All OOM
    oom = bs.select_best(
        [bs.CandidateResult("generate", {"eval_batch_size": 512}, 200, 20.0, 10.0, 95.0, 90.0, 0.0, 70000.0, 79000.0)],
        max_peak_mib=68000.0,
    )
    assert oom["status"] == "oom_risk" and oom["recommended"] is None

    # High idle gap diagnosis (mirrors job 122178)
    idle = bs.select_best([c_slow], max_peak_mib=68000.0, target_util_pct=70.0)
    assert idle["status"] == "suboptimal"
    assert any("idle gap" in d for d in idle["diagnosis"])


def test_probe_rejects_without_guard(monkeypatch):
    def reject(*args, **kwargs):
        raise RuntimeError("Missing GPU guard")

    monkeypatch.setattr(bs, "require_gpu_guard", reject)
    args = bs.parse_args(["probe", "--stage", "generate"])
    with pytest.raises(RuntimeError, match="Missing GPU guard"):
        bs.probe_gpu(args)


def test_cli_estimate_writes_json(tmp_path):
    out = tmp_path / "est.json"
    bs.main(["estimate", "--model", "qwen2_7b", "--num-samples", "200", "--output", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["generate"]["recommended"]["eval_batch_size"] == 200
