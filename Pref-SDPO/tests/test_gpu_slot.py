import fcntl
from types import SimpleNamespace

import pytest

from pref_sdpo import gpu_slot


def test_gpu_slot_yields_only_after_flushing_and_reacquires_on_feedback_failure(tmp_path, monkeypatch):
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", str(lock_path))
    monkeypatch.setattr(gpu_slot.torch.cuda, "is_initialized", lambda: True)
    events = []

    with lock_path.open("a", encoding="utf-8") as other_worker:
        def assert_locked():
            with pytest.raises(BlockingIOError):
                fcntl.flock(other_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def synchronize(device):
            assert device == "cuda:0"
            assert_locked()
            events.append("synchronize")

        def empty_cache():
            assert_locked()
            events.append("empty_cache")

        monkeypatch.setattr(gpu_slot.torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(gpu_slot.torch.cuda, "empty_cache", empty_cache)

        with gpu_slot.GpuSlot("cuda:0") as slot:
            assert_locked()
            with pytest.raises(ValueError, match="simulator stopped"):
                with slot.simulator_wait():
                    assert events == ["synchronize", "empty_cache"]
                    fcntl.flock(other_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(other_worker, fcntl.LOCK_UN)
                    raise ValueError("simulator stopped")
            assert_locked()
            assert slot.timing()["handoffs"] == 1

        assert events == ["synchronize", "empty_cache"] * 2
        fcntl.flock(other_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_gpu_slot_is_opt_in_and_leaves_cpu_work_unlocked(tmp_path, monkeypatch):
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", str(lock_path))
    with gpu_slot.GpuSlot("cpu") as slot:
        with slot.simulator_wait():
            assert not slot.enabled
    assert not lock_path.exists()

    monkeypatch.delenv("PREF_SDPO_GPU_LOCK")
    with gpu_slot.GpuSlot("cuda:0") as slot:
        assert not slot.enabled


def test_phase_timing_excludes_simulator_wait(tmp_path, monkeypatch):
    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(gpu_slot.torch.cuda, "is_initialized", lambda: False)
    now = 0.0
    monkeypatch.setattr(gpu_slot, "time", SimpleNamespace(monotonic=lambda: now))

    with gpu_slot.GpuSlot("cuda:0") as slot:
        started = slot.phase_start()
        now = 2.0
        with slot.simulator_wait():
            now = 9.0
        now = 12.0
        slot.finish_phase("student_generation_wall_sec", started)

    assert slot.timing()["student_generation_wall_sec"] == 5.0
    assert slot.timing()["simulator_sec"] == 7.0
