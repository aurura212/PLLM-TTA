"""Opt-in GPU handoff among workers that share a Slurm GPU allocation."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import time

import torch
from contextvars import ContextVar
from pref_sdpo.gpu_guard import progress, home

CURRENT = ContextVar("gpu_slot", default=None)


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
        self.concurrent = False
        self.reader = None
        self.phase_sec = {
            "student_generation_wall_sec": 0.0,
            "teacher_generation_wall_sec": 0.0,
            "lora_update_wall_sec": 0.0,
        }

    @property
    def enabled(self) -> bool:
        return self.handle is not None

    def _permit(self):
        # The turnstile serializes admission. Kernel locks expire on process exit.
        for index in range(2):
            handle = open(f"{self.path}.reader{index}", "a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                handle.close()
        return None

    def _acquire(self, generation=None) -> None:
        started = time.monotonic()
        progress(phase="waiting_gpu")
        if self.concurrent:
            # Never wait for this gate while holding a device lock. A queued
            # writer retains the gate until all existing readers have finished.
            with open(self.path + ".gate", "a") as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                if generation:
                    fcntl.flock(self.handle, fcntl.LOCK_SH)
                    free = torch.cuda.mem_get_info(self.device)[0] // (1 << 20)
                    if free >= 2 * 12288 + 4096:
                        self.reader = self._permit()
                    if self.reader is None:
                        fcntl.flock(self.handle, fcntl.LOCK_UN)
                    else:
                        self.admission = dict(phase=generation, free_mib=free, arm=os.getenv("PREF_DIAG_ARM"),
                                              pid=os.getpid(), start=time.monotonic())
                if self.reader is None:
                    fcntl.flock(self.handle, fcntl.LOCK_EX)
        else:
            fcntl.flock(self.handle, fcntl.LOCK_EX)
        self.held_since = time.monotonic()
        self.wait_sec += self.held_since - started
        progress(phase=generation or "gpu", timing=self.timing())

    @contextmanager
    def teacher_generation(self):
        if not self.concurrent:
            yield
            return
        self._prepare_handoff()
        self._release()
        self._acquire("teacher")
        try:
            yield
        finally:
            self._prepare_handoff()
            self._release()
            self._acquire()

    def _prepare_handoff(self) -> None:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def _release(self) -> None:
        self.held_sec += time.monotonic() - self.held_since
        if self.reader is not None:
            self.reader.close()
            self.reader = None
            with (home() / f"shared-{os.getpid()}.jsonl").open("a") as log:
                print(json.dumps(dict(self.admission, end=time.monotonic())), file=log)
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.held_since = None

    def __enter__(self) -> GpuSlot:
        if self.path:
            self.handle = open(self.path, "a", encoding="utf-8")
            try:
                self._acquire()
                self.token = CURRENT.set(self)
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
            if self.reader is not None:
                self.reader.close()
                self.reader = None
            CURRENT.reset(self.token)
            self.handle.close()
            self.handle = None

    @contextmanager
    def cpu_phase(self, name, *, next_student=False):
        if not home() or not self.enabled or self.held_since is None:
            yield
            return
        self._prepare_handoff()
        self._release()
        try:
            progress(phase=name, timing=self.timing())
            yield
        finally:
            self._acquire("student" if next_student else None)

    @contextmanager
    def simulator_wait(self):
        if not self.enabled:
            yield
            return
        self._prepare_handoff()
        self._release()
        started = time.monotonic()
        try:
            progress(phase="api", timing=self.timing())
            delay = os.getenv("PREF_PILOT_DELAY")
            if delay and home():
                blocks = delay.split(",")
                time.sleep(float(blocks[min(self.handoffs // 10, len(blocks) - 1)]))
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


def staged_weights(path):
    """Share a byte-checked node-local copy for this allocation, never across jobs."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import hashlib
    from pathlib import Path
    import shutil
    import tempfile

    scratch = os.environ.get("PREF_GUARD_SCRATCH")
    source = Path(path)
    from pref_sdpo.templates import BACKBONE_REGISTRY

    if path in BACKBONE_REGISTRY:
        source = Path(BACKBONE_REGISTRY[path]["model_path"])
    if not home() or not scratch or not source.is_dir():
        return path
    root = Path(scratch)
    target = root / source.name
    slot = CURRENT.get()
    with slot.cpu_phase("stage_weights") if slot else nullcontext():
        with (root / "stage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            files = [
                p
                for p in source.iterdir()
                if p.is_file()
                and p.suffix
                in (".safetensors", ".json", ".py", ".txt", ".model", ".tiktoken")
            ]
            if not any(p.suffix == ".safetensors" for p in files):
                return path
            identity = [
                (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(files)
            ]
            key = hashlib.sha256(repr(identity).encode()).hexdigest()
            if target.exists():
                if not (target / key).is_file():
                    raise ValueError("Weight source changed in allocation")
                return str(target)
            size = sum(x[1] for x in identity)
            if shutil.disk_usage(root).free < size + (8 << 30):
                print(
                    "[guard] insufficient local disk, using original weights",
                    flush=True,
                )
                return path
            start = time.monotonic()
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                dest = Path(tmp) / source.name
                dest.mkdir()

                def copy(p):
                    from pref_sdpo.gpu_guard import sha

                    h = hashlib.sha256()
                    with p.open("rb") as reader, (dest / p.name).open("wb") as writer:
                        for block in iter(lambda: reader.read(4 << 20), b""):
                            h.update(block)
                            writer.write(block)
                    if h.hexdigest() != sha(dest / p.name):
                        raise ValueError("Local weight checksum mismatch")

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(copy, files))
                (dest / key).touch()
                dest.rename(target)
            print(
                f"[guard] staged {source.name} bytes={size} sec={time.monotonic() - start:.2f}",
                flush=True,
            )
    return str(target)
