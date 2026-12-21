"""Run independent M1 recovery units on one allocated GPU and record its usage."""

from bisect import bisect_right
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Thread
import time


GPU_LOCK_ENV = "PREF_SDPO_GPU_LOCK"
SAMPLE_INTERVAL_SECONDS = 5
SAMPLE_COLUMNS = ("timestamp", "gpu_uuid", "utilization_pct", "memory_mib", "total_memory_mib")


def _allocated_gpu_uuid() -> str:
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True, timeout=15,
    )
    devices = {index.strip(): uuid.strip() for index, uuid in csv.reader(inventory.splitlines())}
    assigned = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if "," in assigned or (visible is not None and (not visible or "," in visible)):
        raise RuntimeError("M1 recovery requires exactly one allocated GPU")
    if visible and visible.startswith("GPU-"):
        if visible not in devices.values():
            raise RuntimeError("The CUDA recovery GPU is absent from the device inventory")
        if len(devices) > 1 and assigned and devices.get(assigned, assigned) != visible:
            raise RuntimeError("CUDA_VISIBLE_DEVICES and Slurm disagree about the recovery GPU")
        return visible
    if assigned.startswith("GPU-"):
        if assigned not in devices.values():
            raise RuntimeError("The Slurm recovery GPU is absent from the device inventory")
        return assigned
    if len(devices) == 1 and (assigned or visible):
        return next(iter(devices.values()))
    if assigned in devices:
        return devices[assigned]
    raise RuntimeError("Unable to identify the single Slurm-allocated GPU for telemetry")


def _sample_gpu(gpu_uuid: str, csv_path: Path, stop: Event) -> None:
    request = [
        "nvidia-smi", "--id=" + gpu_uuid, "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    logged_failure = False
    with csv_path.open("a", encoding="utf-8", newline="", buffering=1) as handle:
        writer = csv.writer(handle)
        while not stop.is_set():
            started = time.monotonic()
            try:
                output = subprocess.check_output(request, text=True, stderr=subprocess.PIPE, timeout=10)
                utilization, used, total = (int(value) for value in output.strip().split(","))
                writer.writerow((f"{time.time():.3f}", gpu_uuid, utilization, used, total))
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if not logged_failure:
                    print(f"[M1 GPU] Sampling failed for {gpu_uuid}: {exc}", flush=True)
                    logged_failure = True
            stop.wait(max(0.0, SAMPLE_INTERVAL_SECONDS - (time.monotonic() - started)))


def summarize_gpu_samples(csv_path: Path) -> dict:
    """Summarize samples, including any complete sampled 30-minute windows."""
    samples = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                values = (float(row["timestamp"]), int(row["utilization_pct"]),
                          int(row["memory_mib"]), int(row["total_memory_mib"]))
            except (TypeError, ValueError):
                continue
            if not samples or values[0] > samples[-1][0]:
                samples.append(values)

    times = [row[0] for row in samples]
    utilizations = [row[1] for row in samples]
    cumulative = [0.0]
    incomplete_before = times[0] if times else 0.0
    rolling = []
    max_gap = 0.0
    sampled_duration = 0.0
    for i in range(1, len(times)):
        gap = times[i] - times[i - 1]
        max_gap = max(max_gap, gap)
        if gap > 3 * SAMPLE_INTERVAL_SECONDS:
            incomplete_before = times[i]
            cumulative.append(cumulative[-1])
        else:
            sampled_duration += gap
            cumulative.append(cumulative[-1] + utilizations[i - 1] * gap)
        cutoff = times[i] - 1800
        if cutoff >= incomplete_before:
            left = bisect_right(times, cutoff, hi=i) - 1
            area_at_cutoff = cumulative[left] + utilizations[left] * (cutoff - times[left])
            rolling.append((cumulative[i] - area_at_cutoff) / 1800)

    duration = times[-1] - times[0] if times else 0.0
    return {
        "samples": len(samples),
        "duration_sec": round(duration, 2),
        "max_sample_gap_sec": round(max_gap, 2),
        "mean_utilization_pct": round(cumulative[-1] / sampled_duration, 2) if sampled_duration else None,
        "min_rolling_30min_pct": round(min(rolling), 2) if rolling else None,
        "last_rolling_30min_pct": round(rolling[-1], 2) if rolling else None,
        "rolling_windows": len(rolling),
        "peak_memory_mib": max((row[2] for row in samples), default=None),
        "total_memory_mib": max((row[3] for row in samples), default=None),
    }


def _run_units(units: list[tuple[str, str]], run_one: Callable[[str, str], None]) -> None:
    pending = iter(units[2:])
    with ThreadPoolExecutor(max_workers=2) as workers:
        running = {workers.submit(run_one, *unit) for unit in units[:2]}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
            for _ in finished:
                unit = next(pending, None)
                if unit is not None:
                    running.add(workers.submit(run_one, *unit))


def run_interleaved(units: list[tuple[str, str]], run_one: Callable[[str, str], None], *,
                    log_dir: Path, job_id: str) -> dict:
    """Run up to two units, sharing a GPU phase lock across their subprocesses."""
    if not units or len(units) != len(set(units)):
        raise ValueError("M1 recovery unit list must be nonempty and contain unique units")
    if not job_id.isdecimal():
        raise ValueError("Expected a numeric Slurm job ID")

    if os.getenv("PREF_GUARD_DIR"):
        from pref_sdpo.gpu_guard import boundary
        def checked(*args):
            boundary()
            run_one(*args)
        _run_units(units, checked)
        return {"supervised":True}
    gpu_uuid = _allocated_gpu_uuid()
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"m1_gpu_usage_{job_id}.csv"
    report_path = csv_path.with_suffix(".json")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(SAMPLE_COLUMNS)
    sample_stop = Event()
    sampler = Thread(target=_sample_gpu, args=(gpu_uuid, csv_path, sample_stop), daemon=True)

    with tempfile.TemporaryDirectory(prefix=f"m1-{job_id}-", dir=os.environ.get("SLURM_TMPDIR") or None) as temp:
        prior_lock = os.environ.get(GPU_LOCK_ENV)
        os.environ[GPU_LOCK_ENV] = str(Path(temp) / "gpu.lock")
        sampler.start()
        try:
            _run_units(units, run_one)
        finally:
            sample_stop.set()
            sampler.join()
            if prior_lock is None:
                os.environ.pop(GPU_LOCK_ENV, None)
            else:
                os.environ[GPU_LOCK_ENV] = prior_lock
            report = summarize_gpu_samples(csv_path)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[M1 GPU] {gpu_uuid} samples at {csv_path}, summary {json.dumps(report)}", flush=True)
    return report
