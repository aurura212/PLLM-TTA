import csv
from concurrent.futures import FIRST_EXCEPTION, wait
import json
import os
from pathlib import Path
from threading import Barrier

import pytest

from pref_sdpo import m1_overlap


def test_gpu_selection_uses_slurm_assignment_when_multiple_devices_are_visible(monkeypatch):
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_JOB_GPUS", "2")
    monkeypatch.setattr(m1_overlap.subprocess, "check_output", lambda *a, **kw: "0, GPU-other\n2, GPU-assigned\n")
    assert m1_overlap._allocated_gpu_uuid() == "GPU-assigned"
    monkeypatch.delenv("SLURM_JOB_GPUS")
    with pytest.raises(RuntimeError, match="single Slurm-allocated GPU"):
        m1_overlap._allocated_gpu_uuid()


def test_gpu_selection_handles_cgroup_index_remapping(monkeypatch):
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_JOB_GPUS", "2")
    monkeypatch.setattr(m1_overlap.subprocess, "check_output", lambda *a, **kw: "0, GPU-assigned\n")
    assert m1_overlap._allocated_gpu_uuid() == "GPU-assigned"


def test_gpu_telemetry_report_covers_complete_rolling_windows(tmp_path):
    csv_path = tmp_path / "samples.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(m1_overlap.SAMPLE_COLUMNS)
        for seconds in range(0, 1806, 5):
            writer.writerow((seconds, "GPU-assigned", 40 if seconds < 900 else 80, 41000, 81920))
    summary = m1_overlap.summarize_gpu_samples(csv_path)
    assert summary["rolling_windows"] == 2
    assert summary["min_rolling_30min_pct"] == 60
    assert summary["last_rolling_30min_pct"] == 60.11
    assert summary["peak_memory_mib"] == 41000


def test_interleaved_workers_share_a_lock_and_record_telemetry(tmp_path, monkeypatch):
    monkeypatch.setenv(m1_overlap.GPU_LOCK_ENV, "previous")
    monkeypatch.setattr(m1_overlap, "_allocated_gpu_uuid", lambda: "GPU-assigned")
    monkeypatch.setattr(m1_overlap.subprocess, "check_output", lambda *a, **kw: "65, 41000, 81920")
    barrier = Barrier(2, timeout=5)
    locks = []

    def run_one(dataset, method):
        path = Path(os.environ[m1_overlap.GPU_LOCK_ENV])
        assert path.parent.exists()
        locks.append(path)
        if dataset != "after":
            barrier.wait()

    units = [("first", "hyp_reflect"), ("second", "grasp_rtv"), ("after", "grasp_rtv")]
    summary = m1_overlap.run_interleaved(units, run_one, log_dir=tmp_path, job_id="1")
    assert len(locks) == 3 and len(set(locks)) == 1
    assert not locks[0].parent.exists()
    assert os.environ[m1_overlap.GPU_LOCK_ENV] == "previous"
    assert summary["rolling_windows"] == 0
    assert json.loads((tmp_path / "m1_gpu_usage_1.json").read_text()) == summary


def test_failed_worker_does_not_start_queued_unit(monkeypatch):
    monkeypatch.setattr(m1_overlap, "wait", lambda futures, **kwargs: wait(futures, return_when=FIRST_EXCEPTION))
    barrier = Barrier(2, timeout=5)
    seen = []

    def run_one(dataset, method):
        seen.append(dataset)
        barrier.wait()
        if dataset == "broken":
            raise RuntimeError("unit failed")

    units = [("broken", "hyp_reflect"), ("active", "grasp_rtv"), ("queued", "grasp_rtv")]
    with pytest.raises(RuntimeError, match="unit failed"):
        m1_overlap._run_units(units, run_one)
    assert set(seen) == {"broken", "active"}
