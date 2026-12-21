import concurrent.futures
import fcntl
import sys

import pytest

from pref_sdpo import gpu_guard as guard, gpu_slot, guard_pilot


def test_new_gate_is_not_retroactive():
    report = dict(duration_sec=2700, coverage=.99, mean_utilization_pct=55,
                  min_rolling_30min_pct=53, min_memory_30min_mib=26624,
                  state="WATCH", exit_code=0)
    assert guard.qualifies(report, campaign="m0d")
    assert not guard.qualifies(report)
    for key, value in (("state", "CRITICAL"), ("state", "DRAINING"),
                       ("min_rolling_30min_pct", 52.54), ("mean_utilization_pct", 54.9),
                       ("duration_sec", 2699), ("exit_code", 75), ("coverage", .98),
                       ("min_memory_30min_mib", 26623)):
        assert not guard.qualifies({**report, key: value}, campaign="m0d")


def test_restricted_command():
    base = [sys.executable, "-B", "-m", "pref_sdpo.guard_pilot", "execute"]
    guard.validate_launch("m0d", base + ["--campaign", "m0d"])
    with pytest.raises(RuntimeError):
        guard.validate_launch("m0d", base)
    with pytest.raises(RuntimeError):
        guard.validate_launch("m0d", base + ["--campaign", "m0d", "--stream", "hs2_creative"])


@pytest.fixture
def slots(tmp_path, monkeypatch):
    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", str(tmp_path / "lock"))
    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path))
    monkeypatch.setattr(gpu_slot, "progress", lambda **kw: None)
    monkeypatch.setattr(gpu_slot.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(gpu_slot.torch.cuda, "mem_get_info", lambda device: (32 << 30, 80 << 30))
    return tmp_path


def test_readers_and_exclusive_writer(slots):
    from threading import Event
    ready, release = Event(), Event()

    def other():
        slot = gpu_slot.GpuSlot("cuda")
        slot.concurrent = True
        with open(slot.path, "a") as slot_handle:
            slot.handle = slot_handle
            slot._acquire("student")
            assert slot.reader
            ready.set()
            release.wait(3)
            slot._release()

    with gpu_slot.GpuSlot("cuda") as slot, concurrent.futures.ThreadPoolExecutor() as pool:
        slot.concurrent = True
        with slot.teacher_generation():
            future = pool.submit(other)
            assert ready.wait(2)
            assert slot._permit() is None
            with open(slot.path, "a") as third, pytest.raises(BlockingIOError):
                fcntl.flock(third, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release.set()
            future.result(timeout=3)
        assert slot.reader is None
        with open(slot.path, "a") as third, pytest.raises(BlockingIOError):
            fcntl.flock(third, fcntl.LOCK_SH | fcntl.LOCK_NB)


def test_low_memory_and_exception_restore_exclusive(slots, monkeypatch):
    monkeypatch.setattr(gpu_slot.torch.cuda, "mem_get_info", lambda device: (27 << 30, 80 << 30))
    with gpu_slot.GpuSlot("cuda") as slot:
        slot.concurrent = True
        with pytest.raises(ValueError):
            with slot.teacher_generation():
                assert slot.reader is None
                raise ValueError()
        assert slot.held_since is not None
        with open(slot.path, "a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)


def test_student_then_api_then_exclusive(slots):
    with gpu_slot.GpuSlot("cuda") as slot:
        slot.concurrent = True
        with slot.cpu_phase("write_round", next_student=True):
            assert slot.held_since is None
        assert slot.reader
        with slot.simulator_wait():
            assert slot.held_since is None and slot.reader is None
        assert slot.reader is None and slot.held_since is not None
    assert guard_pilot.shared_seconds(slots) == 0


def test_overlap_requires_distinct_processes(slots):
    for pid in (1, 2):
        guard.write(slots / f"shared-{pid}.jsonl", dict(pid=pid, phase="student",
                    start=pid, end=pid+2, free_mib=30000))
    assert guard_pilot.shared_seconds(slots) == 1
