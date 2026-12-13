"""Opt-in GPU handoff among workers that share a Slurm GPU allocation."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
import time

import torch


class GpuSlot:
    """Hold an exclusive GPU phase lock and yield it during synchronous simulator calls."""

    def __init__(self, device: str):
        self.device = device
        self.path = os.environ.get("PREF_SDPO_GPU_LOCK")
        if self.path and torch.device(device).type != "cuda":
            self.path = None
        self.handle = None
        self.held_since = None
        self.held_sec = 0.0
        self.wait_sec = 0.0
        self.simulator_sec = 0.0
        self.handoffs = 0
        self.phase_sec = {
            "student_generation_wall_sec": 0.0,
            "teacher_generation_wall_sec": 0.0,
            "lora_update_wall_sec": 0.0,
        }

    @property
    def enabled(self) -> bool:
        return self.handle is not None

    def _acquire(self) -> None:
        started = time.monotonic()
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        self.held_since = time.monotonic()
        self.wait_sec += self.held_since - started

    def _prepare_handoff(self) -> None:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def _release(self) -> None:
        self.held_sec += time.monotonic() - self.held_since
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.held_since = None

    def __enter__(self) -> GpuSlot:
        if self.path:
            self.handle = open(self.path, "a", encoding="utf-8")
            try:
                self._acquire()
            except BaseException:
                self.handle.close()
                self.handle = None
                raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if not self.enabled:
            return
        try:
            if self.held_since is not None:
                try:
                    self._prepare_handoff()
                except RuntimeError:
                    if exc_type is None:
                        raise
        finally:
            if self.held_since is not None:
                self.held_sec += time.monotonic() - self.held_since
                self.held_since = None
            self.handle.close()
            self.handle = None

    @contextmanager
    def simulator_wait(self):
        if not self.enabled:
            yield
            return
        self._prepare_handoff()
        self._release()
        started = time.monotonic()
        try:
            yield
        finally:
            self.simulator_sec += time.monotonic() - started
            self.handoffs += 1
            self._acquire()

    def _held_elapsed(self) -> float:
        held_sec = self.held_sec
        if self.held_since is not None:
            held_sec += time.monotonic() - self.held_since
        return held_sec

    def phase_start(self) -> float | None:
        return self._held_elapsed() if self.enabled else None

    def finish_phase(self, name: str, started: float | None) -> None:
        if started is not None:
            self.phase_sec[name] += self._held_elapsed() - started

    def timing(self) -> dict[str, float | int]:
        return {
            "lock_held_sec": round(self._held_elapsed(), 3),
            "lock_wait_sec": round(self.wait_sec, 3),
            "simulator_sec": round(self.simulator_sec, 3),
            "handoffs": self.handoffs,
            **{name: round(seconds, 3) for name, seconds in self.phase_sec.items()},
        }
