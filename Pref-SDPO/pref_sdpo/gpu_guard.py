"""One resource supervisor per single-GPU allocation. No CUDA context in the supervisor."""

from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from pref_sdpo.m1_overlap import SAMPLE_COLUMNS, _allocated_gpu_uuid

ROOT = Path("outputs/pref_sdpo_main/_gpu_guard")
LEVELS = ("NORMAL", "WATCH", "WARNING", "CRITICAL", "DRAINING")
WINDOWS = (5, 10, 15, 20, 30)
PAUSE = 75


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def read(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            if attempt == 4 or not path.parent.exists():
                raise
            time.sleep(0.02 * (attempt + 1))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def home():
    name = os.getenv("PREF_GUARD_DIR")
    return Path(name) if name else None


def observation_complete():
    return bool(home() and (home() / "end_observation").exists())


def draining():
    folder = home()
    return bool(folder and (folder / "drain").exists())


def boundary():
    if draining():
        raise SystemExit(PAUSE)
    if observation_complete():
        raise SystemExit(0)


def progress(**fields):
    folder = home()
    if folder:
        path = folder / "workers" / f"{os.getpid()}.json"
        prev = read(path) if path.exists() else {}
        write(path, dict(prev, pid=os.getpid(), timestamp=time.time(), **fields))


class Policy:
    """Time-weighted sample-and-hold, reset continuity across missing intervals."""

    def __init__(self, util=50, memory=24576):
        if not 0 < util < 100 or not 0 < memory < 81920:
            raise ValueError("Invalid guard limits")
        self.limits = (util, memory)
        self.series = deque()
        self.start = self.last = None
        self.covered = self.integral = self.peak = self.gap = self.count = 0
        self.minimum = [None, None]
        self.level = self.candidate = 0
        self.since = self.bad = None
        self.events = []
        self.status = {}

    def transition(self, t, level, reason):
        if self.level == 4 or level == self.level:
            return
        self.level = level
        self.events.append(dict(timestamp=t, state=LEVELS[level], reason=reason))
        self.status.update(state=LEVELS[level], reason=reason)

    def missing(self, t):
        since = self.last if self.last is not None else self.start
        if since is None:
            self.start = t
            return
        if t - since > 30:
            self.status["valid"] = False
            self.bad = self.since = None
            if t - since >= 120:
                self.transition(t, 4, "telemetry lost")

    def average(self, seconds):
        # Cumulative integrals allow exact clipping at arbitrary window edges.
        t, _, _, a, b = self.series[-1]
        cutoff = t - seconds
        if cutoff < self.series[0][0] or seconds <= 0:
            return None
        for s, u, m, x, y in reversed(self.series):
            if s <= cutoff:
                return (
                    (a - x - u * (cutoff - s)) / seconds,
                    (b - y - m * (cutoff - s)) / seconds,
                )

    def push(self, t, u, m, total):
        if not (0 <= u <= 100 and 0 <= m <= total and total > 0):
            raise ValueError("Invalid GPU sample")
        if self.start is None:
            self.start = t
        a = b = 0.0
        if self.series:
            s, old_u, old_m, a, b = self.series[-1]
            d = t - s
            if d <= 0:
                raise ValueError("Non-monotonic GPU samples")
            self.gap = max(self.gap, d)
            if d > 15:
                self.missing(t)
                self.series.clear()
                a = b = 0.0
            else:
                self.covered += d
                self.integral += d * old_u
                a += d * old_u
                b += d * old_m
        self.last = t
        self.count += 1
        self.peak = max(self.peak, m)
        self.series.append((t, u, m, a, b))
        while len(self.series) > 1 and self.series[1][0] <= t - 1800:
            self.series.popleft()
        duration = t - self.series[0][0]
        w = {k: self.average(k * 60) for k in WINDOWS}
        if w[30]:
            self.minimum = [
                x if y is None else min(x, y) for x, y in zip(w[30], self.minimum)
            ]
        self.status.update(
            timestamp=t,
            state=LEVELS[self.level],
            valid=True,
            utilization_pct=u,
            memory_mib=m,
            total_memory_mib=total,
            windows=w,
            forecast=None,
            required=None,
        )
        if duration < 600 or self.level == 4:
            return self.status
        horizon = 1800 - duration if duration < 1800 else 300
        prior = self.average(1800 - horizon)
        future = [
            (x * (1800 - horizon) + y * horizon) / 1800 for x, y in zip(prior, w[5])
        ]
        required = [
            (limit * 1800 - x * (1800 - horizon)) / horizon
            for x, limit in zip(prior, self.limits)
        ]
        self.status.update(forecast=future, required=required)
        risks = (future[0] <= self.limits[0], future[1] < self.limits[1])
        target = 0
        for level, (minutes, bound) in enumerate(((10, 65), (15, 60), (20, 55)), 1):
            avg = w[minutes]
            if avg and (
                avg[0] < max(bound, self.limits[0])
                or avg[1] < max(26624, self.limits[1])
            ):
                target = level
        if any(risks) and w[20]:
            target = 3
        if target != self.candidate or self.since is None:
            self.candidate, self.since = target, t
        if t - self.since >= (60 if target > self.level else 120):
            self.transition(
                t, target, "rolling resource risk" if target else "recovered"
            )
        # Treat an upward trend as recovery only if it can close the gap.
        stagnant = any(
            risk and (w[5][j] <= w[10][j] or 2 * w[5][j] - w[10][j] < required[j])
            for j, risk in enumerate(risks)
        )
        if self.level == 3 and target == 3 and stagnant:
            if self.bad is None:
                self.bad = t
            if t - self.bad >= 120:
                self.transition(t, 4, "persistent forecast violation")
        else:
            self.bad = None
        return self.status

    def report(self):
        duration = self.last - self.start if self.last is not None else 0
        return dict(
            samples=self.count,
            duration_sec=duration,
            max_gap_sec=self.gap,
            coverage=self.covered / duration if duration else 0,
            mean_utilization_pct=self.integral / self.covered if self.covered else None,
            min_rolling_30min_pct=self.minimum[0],
            min_memory_30min_mib=self.minimum[1],
            peak_memory_mib=self.peak,
            events=self.events,
            state=LEVELS[self.level],
        )


def replay(path, **limits):
    p = Policy(**limits)
    uuid = None
    with path.open() as f:
        for row in csv.DictReader(f):
            uuid = uuid or row["gpu_uuid"]
            if uuid != row["gpu_uuid"]:
                raise ValueError("Mixed GPUs")
            p.push(float(row["timestamp"]), *(int(row[k]) for k in SAMPLE_COLUMNS[2:]))
    return p.report()


def qualifies(report, *, campaign="m0b"):
    if campaign not in ("m0b", "m0d"):
        raise ValueError("Unknown qualification campaign")
    shared = campaign == "m0d"
    return (
        report["duration_sec"] >= 2700
        and report["coverage"] >= 0.99
        and report["mean_utilization_pct"] >= (55 if shared else 65)
        and (report["min_rolling_30min_pct"] or 0) >= (53 if shared else 60)
        and (report["min_memory_30min_mib"] or 0) >= 26624
        and report["state"] in (LEVELS[:3] if shared else LEVELS[:4])
        and report["exit_code"] == 0
    )


def config(profile):
    return dict(
        profile=profile,
        util=float(os.getenv("PREF_GUARD_UTIL_LIMIT", "50")),
        memory=int(os.getenv("PREF_GUARD_MEMORY_LIMIT", "24576")),
    )


_EXEMPT_PROFILES = (
    "pilot",
    "smoke",
    "m0d",
    "m0e",
    "m0fb",
    "m0fc",
    "m0g_hs2_pilot",
    "m1b_fixed_qual",
    "m0g_prelude_pilot",
    "qwen2_hs2_m1d_qual",
    "qwen2_hs2_m1e_qual",
    "qwen2_hs2_m1e_diag",
)


def _compact_summary(summary):
    return {
        k: summary.get(k)
        for k in (
            "mean_utilization_pct",
            "min_rolling_30min_pct",
            "min_memory_30min_mib",
            "exit_code",
            "state",
        )
    }


def qualification_status(cfg):
    from pref_sdpo.replay import source_digest

    profile = cfg["profile"]
    current = source_digest()
    if profile in _EXEMPT_PROFILES:
        return {"status": "exempt", "profile": profile}
    proof_path = ROOT / "qualified" / (profile + ".json")
    try:
        if not proof_path.exists():
            raise FileNotFoundError(proof_path)
        proof = read(proof_path)
    except FileNotFoundError:
        return {
            "status": "missing",
            "profile": profile,
            "current_source": current,
            "reason": "Missing qualification proof",
        }
    except (OSError, ValueError) as exc:
        return {
            "status": "invalid",
            "profile": profile,
            "current_source": current,
            "reason": f"Invalid qualification proof: {exc}",
        }
    job = proof.get("job_id")
    if not isinstance(job, str) or not job.isdecimal():
        return {
            "status": "invalid",
            "profile": profile,
            "current_source": current,
            "reason": "Invalid qualification job ID",
        }
    try:
        run = read(ROOT / job / "config.json")
        summary = read(ROOT / job / "summary.json")
    except (FileNotFoundError, OSError, ValueError) as exc:
        return {
            "status": "invalid",
            "profile": profile,
            "job_id": job,
            "current_source": current,
            "reason": f"Invalid qualification record: {exc}",
        }
    allowed_pilot_cfgs = (
        dict(cfg, profile="pilot"),
        dict(cfg, profile="m0g_hs2_pilot"),
        dict(cfg, profile="m1b_fixed_qual"),
        dict(cfg, profile="m0g_prelude_pilot"),
        dict(cfg, profile="qwen2_hs2_m1d_qual"),
        dict(cfg, profile="qwen2_hs2_m1e_qual"),
    )
    identity_ok = (
        run.get("job_id") == job
        and run.get("qualification_for") == profile
        and run.get("source") == proof.get("source")
        and run.get("config") in allowed_pilot_cfgs
        and (profile != "qwen2_hs2_m1e" or run["config"]["profile"] == "qwen2_hs2_m1e_qual")
        and proof.get("config") == cfg
    )
    source_ok = proof.get("source") == current
    gate_ok = qualifies(summary)
    if identity_ok and source_ok and gate_ok:
        return {
            "status": "matched",
            "profile": profile,
            "job_id": job,
            "source": proof["source"],
            "summary": _compact_summary(summary),
        }
    if identity_ok and gate_ok and not source_ok:
        status = "stale_source"
    elif identity_ok and source_ok and not gate_ok:
        status = "failed_gate"
    else:
        status = "mismatch"
    return {
        "status": status,
        "profile": profile,
        "job_id": job,
        "qualified_source": proof.get("source"),
        "current_source": current,
        "reason": "Workload needs a matching GPU qualification",
        "summary": _compact_summary(summary),
    }


_ADVISORY_LOGGED: set[tuple] = set()


def preflight(cfg, *, strict=None):
    profile = cfg["profile"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", profile):
        raise ValueError("Invalid workload profile")
    Policy(cfg["util"], cfg["memory"])
    if cfg["util"] < 50 or cfg["memory"] < 24576:
        raise ValueError("Cannot lower cluster protection thresholds")
    q = qualification_status(cfg)
    enforce = (
        (os.getenv("PREF_GUARD_STRICT_QUAL") == "1") if strict is None else bool(strict)
    )
    if q["status"] not in ("exempt", "matched"):
        if enforce or profile == "qwen2_hs2_m1e":
            if q["status"] == "missing":
                raise FileNotFoundError(q["reason"])
            raise RuntimeError(q["reason"])
        key = (profile, q["status"], q.get("job_id"), q.get("reason"))
        if key not in _ADVISORY_LOGGED:
            _ADVISORY_LOGGED.add(key)
            print(
                f"[guard][advisory] profile={profile} qualification={q['status']} "
                f"job_id={q.get('job_id')} reason={q.get('reason')}",
                file=sys.stderr,
                flush=True,
            )
    return cfg


def workers(folder):
    return [read(p) for p in (folder / "workers").glob("*.json")]


def validate_launch(profile, command):
    """No arbitrary command may borrow the offline qualification exceptions."""
    command = list(command)
    restricted = {
        "m1b_fixed_qual": ["pref_sdpo.m1b", "qualify"],
        "qwen2_hs2_fixed": ["pref_sdpo.m1b", "execute"],
        "qwen2_hs2_m1d_qual": ["pref_sdpo.m1d", "qualify"],
        "qwen2_hs2_m1e_qual": ["pref_sdpo.m1e", "qualify"],
        "qwen2_hs2_m1e_diag": ["pref_sdpo.m1e", "diag-run"],
        "qwen2_hs2_m1d": ["pref_sdpo.m1d", "execute"],
        "qwen2_hs2_m1e": ["pref_sdpo.m1e", "execute"],
        "pilot": ["pref_sdpo.guard_pilot", "execute"],
        "m0fb": ["pref_sdpo.m0f", "execute", "B"],
        "m0fc": ["pref_sdpo.m0f", "execute", "C"],
        "m0e": ["pref_sdpo.diagnosis", "execute"],
        "m0d": ["pref_sdpo.guard_pilot", "execute", "--campaign", "m0d"],
        "m0g_hs2_pilot": ["pref_sdpo.m0g_qual", "execute", "--workload", "qwen2_hs2"],
        "m0g_prelude_pilot": ["pref_sdpo.m0g_qual", "execute", "--workload", "qwen2_prelude"],
        "smoke": ["pref_sdpo.v4", "--stage", "smoke"],
    }
    if profile in restricted and command != [
        sys.executable,
        "-B",
        "-m",
        *restricted[profile],
    ]:
        raise RuntimeError("Invalid offline workload command")


def launch_digest(cfg, command, source):
    """Bind the reviewed argv and launcher contents across the queue wait."""
    from pref_sdpo.replay import fingerprint

    scripts = {}
    for arg in command:
        if (
            len(arg) < 4096
            and arg.endswith((".py", ".sh", ".bash"))
            and Path(arg).is_file()
        ):
            scripts[arg] = sha(Path(arg))
    return fingerprint([cfg, command, source, scripts])


def _ancestor(pid):
    parent = os.getppid()
    while parent > 1:
        fields = Path(f"/proc/{parent}/stat").read_text().rsplit(")", 1)[1].split()
        if parent == pid:
            return int(fields[19])  # /proc/PID/stat field 22, start time since boot
        parent = int(fields[1])
    raise RuntimeError("GPU supervisor is not a live ancestor")


def _supervisor_argv(pid):
    return [
        os.fsdecode(item)
        for item in Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    ]


@lru_cache(maxsize=8)
def _binding(pid, folder, visible, assigned, step):
    from pref_sdpo.replay import source_digest

    return _allocated_gpu_uuid(), source_digest()


def require_gpu_guard(device, *, locked=False, backbone=None, dataset=None):
    """Fail before CUDA initialization, including direct Python API callers."""
    import torch
    from pref_sdpo.gpu_slot import CURRENT

    target = torch.device(device)
    if target.type == "cpu":
        return
    if target.type != "cuda" or target.index not in (None, 0):
        raise RuntimeError("Only the allocated CUDA device is allowed")
    job = os.getenv("SLURM_JOB_ID", "")
    folder = home()
    if not job.isdecimal() or not folder or folder.resolve() != (ROOT / job).resolve():
        raise RuntimeError("GPU work requires a supervised Slurm job")
    lock = f"/tmp/pref_sdpo_{job}.lock"
    if os.getenv("PREF_SDPO_GPU_LOCK") != lock:
        raise RuntimeError("Missing or mismatched GPU lock")
    try:
        info = read(folder / "config.json")
        if info["job_id"] != job or _ancestor(info["pid"]) != info["start_ticks"]:
            raise RuntimeError("GPU supervisor identity mismatch")
        expected = [
            "-B",
            "-m",
            "pref_sdpo.gpu_guard",
            "run",
            "--profile",
            info["config"]["profile"],
            "--",
            *info["argv"],
        ]
        if _supervisor_argv(info["pid"])[1:] != expected:
            raise RuntimeError("Supervisor command does not match the GPU launch")
        status = read(folder / "status.json")
        if (
            not status["valid"]
            or not -1 <= time.time() - status["timestamp"] <= 30
            or (folder / "summary.json").exists()
        ):
            raise RuntimeError("GPU monitor unavailable or stale")
        uuid, source = _binding(
            os.getpid(),
            str(folder),
            os.getenv("CUDA_VISIBLE_DEVICES"),
            os.getenv("SLURM_JOB_GPUS"),
            os.getenv("SLURM_STEP_GPUS"),
        )
        if uuid != info["gpu_uuid"] or source != info["source"]:
            raise RuntimeError("GPU assignment or source mismatch")
        profile = info["config"]["profile"]
        if config(profile) != info["config"]:
            raise RuntimeError("Guard configuration mismatch")
        validate_launch(profile, info["argv"])
        # Optional fixed-run advisory was checked at submission and launch.
        # UUID, bound source, live supervisor, device lock and boundary still apply.
        if profile != "qwen2_hs2_fixed" or os.getenv("PREF_GUARD_STRICT_QUAL") == "1":
            preflight(info["config"])
        if profile in (
            "smoke",
            "pilot",
            "m0d",
            "m0e",
            "m0fb",
            "m0fc",
            "m0g_hs2_pilot",
            "m1b_fixed_qual",
            "m0g_prelude_pilot",
            "qwen2_hs2_m1d_qual",
            "qwen2_hs2_m1e_qual",
            "qwen2_hs2_m1e_diag",
        ):
            expected_prefix = "prelude_" if profile == "m0g_prelude_pilot" else "hs2_"
            if (
                backbone
                and backbone != "qwen2_7b"
                or dataset
                and not dataset.startswith(expected_prefix)
            ):
                raise RuntimeError("Offline profile mismatch")
        else:
            if backbone and not profile.startswith(backbone.split("_")[0] + "_"):
                raise RuntimeError("Unqualified backbone")
            if dataset and (dataset.startswith("prelude_") != ("prelude" in profile)):
                raise RuntimeError("Unqualified workload")
        if locked:
            slot = CURRENT.get()
            if (
                not slot
                or slot.path != lock
                or slot.held_since is None
                or not slot.enabled
                or not os.path.samestat(os.fstat(slot.handle.fileno()), os.stat(lock))
            ):
                raise RuntimeError("A held GpuSlot is required")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise RuntimeError("Invalid GPU supervisor or qualification evidence") from exc
    boundary()


def _query_nvidia_smi(uuid, *, retries=2, timeout=8):
    last_exc = None
    for attempt in range(retries):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=" + uuid,
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=timeout,
            )
            return tuple(map(int, out.strip().split(",")))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5)
    raise last_exc


def supervise(cfg, cmd):
    from pref_sdpo.replay import source_digest

    job = os.environ["SLURM_JOB_ID"]
    if not job.isdecimal() or not cmd:
        raise ValueError("Missing job or command")
    validate_launch(cfg["profile"], cmd)
    source = source_digest()
    if os.getenv("PREF_GUARD_SOURCE") != source or os.getenv(
        "PREF_GUARD_LAUNCH"
    ) != launch_digest(cfg, cmd, source):
        raise RuntimeError(
            "Missing or changed GPU submission. Use pref_sdpo.gpu_submit"
        )
    if home():
        raise RuntimeError("Nested GPU supervisors are forbidden")
    preflight(cfg)
    uuid = _allocated_gpu_uuid()
    folder = (ROOT / job).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "workers").mkdir()
    policy = Policy(cfg["util"], cfg["memory"])
    policy.start = time.time()
    deadline = int(os.getenv("SLURM_JOB_END_TIME", "0"))
    qual_for = {
        "pilot": "qwen2_hs2",
        "m0g_hs2_pilot": "qwen2_hs2",
        "m1b_fixed_qual": "qwen2_hs2_fixed",
        "m0g_prelude_pilot": "qwen2_prelude",
        "qwen2_hs2_m1d_qual": "qwen2_hs2_m1d",
        "qwen2_hs2_m1e_qual": "qwen2_hs2_m1e",
    }.get(cfg["profile"])
    manifest = dict(
        config=cfg,
        job_id=job,
        pid=os.getpid(),
        start_ticks=int(
            Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        ),
        source=source_digest(),
        gpu_uuid=uuid,
        argv=cmd,
        stage=os.getenv("PREF_GUARD_STAGE"),
        qualification_for=qual_for,
    )
    write(folder / "config.json", manifest)
    if qual_for is None:
        write(folder / "qualification_advisory.json", qualification_status(cfg))
    env = dict(
        os.environ,
        PREF_GUARD_DIR=str(folder),
        PREF_SDPO_GPU_LOCK=f"/tmp/pref_sdpo_{job}.lock",
    )
    with (
        tempfile.TemporaryDirectory(
            prefix=f"pref-{job}-", dir=os.getenv("SLURM_TMPDIR") or "/tmp"
        ) as scratch,
        (folder / "samples.csv").open("w", buffering=1) as f,
        (folder / "events.jsonl").open("w", buffering=1) as log,
    ):
        env["PREF_GUARD_SCRATCH"] = scratch
        writer = csv.writer(f)
        writer.writerow(SAMPLE_COLUMNS)
        # Publish a real first sample before the child can check the supervisor.
        first = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + uuid,
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        )
        initial = tuple(map(int, first.strip().split(",")))
        now = time.time()
        policy.push(now, *initial)
        writer.writerow((now, uuid, *initial))
        write(folder / "status.json", policy.status)
        child = subprocess.Popen(cmd, env=env, start_new_session=True)
        count = 0
        consecutive_failures = 0
        try:
            while child.poll() is None:
                tick = time.monotonic()
                try:
                    u, m, total = _query_nvidia_smi(uuid, retries=2, timeout=8)
                    now = time.time()
                    consecutive_failures = 0
                    policy.push(now, u, m, total)
                    writer.writerow((now, uuid, u, m, total))
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    consecutive_failures += 1
                    policy.missing(time.time())
                    if consecutive_failures >= 3:
                        policy.status["valid"] = False
                    print(
                        f"[guard] sampler {type(exc).__name__} (consecutive={consecutive_failures})",
                        flush=True,
                    )
                if (
                    cfg["profile"]
                    in (
                        "pilot",
                        "m0g_hs2_pilot",
                        "m0g_prelude_pilot",
                        "m1b_fixed_qual",
                        "qwen2_hs2_m1d_qual",
                        "qwen2_hs2_m1e_qual",
                    )
                    and time.time() - policy.start >= 2940
                ):
                    (folder / "end_observation").touch()
                if deadline and time.time() >= deadline - 180:
                    policy.transition(time.time(), 4, "walltime reserve")
                for event in policy.events[count:]:
                    print(json.dumps(event), file=log)
                    print("[guard]", event, flush=True)
                count = len(policy.events)
                if policy.level == 4:
                    (folder / "drain").touch()
                write(folder / "worker_states.json", workers(folder))
                write(folder / "status.json", policy.status)
                try:
                    child.wait(timeout=max(0.0, 5 - (time.monotonic() - tick)))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                import signal

                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
            code = child.returncode
            if code == 0 and policy.level == 4:
                code = PAUSE
            report = dict(policy.report(), exit_code=code)
            write(folder / "summary.json", report)
            if code == PAUSE:
                manifest["queue"] = (
                    read(folder / "queue.json")
                    if (folder / "queue.json").exists()
                    else {}
                )
                manifest["checkpoints"] = {
                    w["checkpoint"]: sha(Path(w["checkpoint"]))
                    for w in workers(folder)
                    if "checkpoint" in w and Path(w["checkpoint"]).is_file()
                }
                write(
                    folder / "resume_manifest.json",
                    dict(
                        manifest,
                        workers=workers(folder),
                        command=f"python -m pref_sdpo.gpu_guard resume --job-id {job} --submit",
                    ),
                )
            print("[guard]", report, flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("status", "report", "replay", "preflight", "resume", "run")
    )
    parser.add_argument("--job-id", type=int)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--submit", action="store_true")
    args, cmd = parser.parse_known_args()
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    folder = ROOT / str(args.job_id)
    if args.action == "run":
        return supervise(config(args.profile), cmd)
    if cmd:
        parser.error("Unexpected arguments")
    if args.action == "replay":
        result = replay(args.csv)
    elif args.action == "preflight":
        result = preflight(
            read(args.manifest) if args.manifest else config(args.profile)
        )
    elif args.action == "resume":
        from pref_sdpo.replay import source_digest

        result = read(folder / "resume_manifest.json")
        if (
            result["source"] != source_digest()
            or read(folder / "summary.json")["exit_code"] != PAUSE
        ):
            raise ValueError("Incompatible resume")
        from pref_sdpo.guard_checkpoint import verify

        for name, digest in result["checkpoints"].items():
            path = Path(name)
            if sha(path) != digest:
                raise ValueError("Checkpoint changed")
            verify(path.parent, read(path))
        preflight(result["config"])
        if args.submit:
            from pref_sdpo.gpu_scheduler import resubmit

            resubmit(result)
    else:
        result = read(
            folder / ("status.json" if args.action == "status" else "summary.json")
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
