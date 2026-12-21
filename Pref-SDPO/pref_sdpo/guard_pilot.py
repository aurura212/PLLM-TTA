"""M0b isolated GPU qualification, invoked from the repository root."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from pref_sdpo.gpu_guard import (
    ROOT,
    PAUSE,
    config,
    home,
    read,
    write,
    sha,
    qualifies,
    boundary,
)
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.m1_gate import STREAMS
from pref_sdpo.v4_audit import MANIFEST
from pref_sdpo.replay import source_digest

BASE = [sys.executable, "-B", "-m"]
PLAN = dict(zip(STREAMS, [10, 20, 50, 50]))
# Per-interaction averages in successive 10-round blocks of job 115864.
DELAYS = [
    [3.3125, 3.4022, 2.9392, 3.2098, 3.5096],
    [1.7513, 2.1446, 2.3506, 2.1922, 2.6675],
]
M0B = Path("Pref-SDPO/experiment_steps/Stage_M0b_gpu_guard")


M0D = M0B.parent / "Stage_M0d_gpu_efficiency"


def inputs(campaign="m0b"):
    return {
        str(p): sha(p)
        for p in (
            MANIFEST,
            (M0D if campaign == "m0d" else M0B) / "01_instruction.md",
            Path("data/helpsteer2/helpsteer2_train_queries.json"),
            Path("data/UltraFeedback_ultrachat.json"),
        )
    }


def submit(previous=None, *, campaign="m0b"):
    from pref_sdpo.v4_submit import snapshot

    shared = campaign == "m0d"
    tests = (ROOT / ("pytest_m0d.log" if shared else "pytest.log")).read_text()
    if shared and (previous or read(ROOT / "m0d_checks.json")["source"] != source_digest()):
        raise ValueError("M0d requires a fresh, tested snapshot")
    if " passed" not in tests or " failed" in tests or " skipped" in tests:
        raise ValueError("Missing successful CPU regression")
    if not read(ROOT / "replay.json")["passed"]:
        raise ValueError("Replay blocked")
    with (ROOT / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = ROOT / ("m0d_jobs.json" if shared else "pilot_jobs.json")
        jobs = read(ledger) if ledger.exists() else []
        if shared and jobs:
            raise ValueError("M0d single allocation spent")
        if len(jobs) >= 2 or (previous and previous not in jobs):
            raise ValueError("M0b allocation limit or unknown job")
        if jobs and not previous and not (ROOT / jobs[-1] / "diagnosis.md").is_file():
            raise ValueError("Record the first attempt diagnosis before retrying")
        from pref_sdpo.gpu_submit import submit_job
        root = snapshot()
        data = inputs(campaign)
        cmd = BASE + ["pref_sdpo.guard_pilot", "execute"]
        if shared:
            cmd += ["--campaign", campaign]
        job = submit_job("pref_" + campaign, cmd, profile="m0d" if shared else "pilot",
                         walltime="01:00:00",output=ROOT/"pilot_%j.log",snapshot=root)
        write(ledger, jobs + [job])
        work = read(ROOT / (previous + ".json"))["work"] if previous else job
        write(
            ROOT / (job + ".json"),
            dict(
                source=source_digest(),
                work=work, campaign=campaign,
                inputs=data,
                plan=PLAN,
                snapshot=str(root),
                max_gpu_hours=1,
                api_limit=0,
            ),
        )
        print(job)


def worker(ds, folder):
    from pref_sdpo.v4 import check_training
    from pref_sdpo.v4_gpu import evaluate_stream

    rounds = PLAN[ds]
    folder.mkdir(parents=True, exist_ok=True)
    cmd = BASE + [
        "pref_sdpo.train_online",
        "--dataset",
        ds,
        "--backbone",
        "qwen2_7b",
        "--seed",
        "42",
        "--protocol",
        "v4",
        "--method",
        "pref_sdpo",
        "--max_rounds",
        str(rounds),
        "--save_every",
        "10",
        "--gradient_checkpointing",
        "--resume",
        "--require_valid_feedback",
        "--offline_mock_sim",
        "--max_new_tokens",
        "256",
        "--dev_manifest",
        str(MANIFEST.resolve()),
        "--output_dir",
        str(folder.resolve()),
    ]
    env = dict(
        os.environ, PREF_PILOT_DELAY=",".join(map(str, DELAYS[STREAMS.index(ds) % 2]))
    )
    marker = folder / "drill.json"
    if ds == STREAMS[0] and not marker.exists():
        code = subprocess.call(cmd, env=dict(env, PREF_PILOT_DRILL="3"))
        boundary()
        if (
            code != PAUSE
            or read(folder / "checkpoints/resume_state.json")["last_completed_round"]
            != 3
        ):
            raise RuntimeError("Checkpoint exercise failed")
        write(marker, dict(round=3, code=code))
    if not (folder / "train_summary.json").is_file():
        code = subprocess.call(cmd, env=env)
        if code:
            raise SystemExit(code)
    boundary()
    check_training(folder, "pref_sdpo", rounds)
    if read(folder / "train_summary.json")["external_api_calls"]:
        raise ValueError("Unexpected external API usage")
    evaluate_stream([(folder, 16)], ds, 42)
    if read(folder / "eval_summary.json")["num_eval"] != 16:
        raise ValueError("Incomplete pilot evaluation")


def execute(ds=None, campaign="m0b"):
    job = home().name
    manifest = read(ROOT / (job + ".json"))
    if (
        manifest["source"] != source_digest()
        or manifest.get("campaign", "m0b") != campaign
        or manifest["inputs"] != inputs(campaign)
        or (campaign == "m0d" and (read(ROOT / "m0d_jobs.json") != [job]
            or read(home() / "config.json")["config"] != config("m0d")))
        or manifest["plan"] != PLAN
    ):
        raise ValueError("Pilot input mismatch")
    folder = ROOT / manifest["work"] / "pilot"
    if ds:
        worker(ds, folder / ds)
        return
    schedule(
        [
            Task(
                f"{campaign}/qwen2_7b/{name}/pref_sdpo/42",
                tuple(BASE + ["pref_sdpo.guard_pilot", "execute", "--campaign", campaign, "--stream", name]),
            )
            for name in PLAN
        ]
    )


def shared_seconds(folder):
    import json

    events = []
    for path in folder.glob("shared-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if (row["phase"] not in ("teacher", "student")
                    or row["free_mib"] < 28672 or not row["start"] < row["end"]):
                raise ValueError("Invalid shared interval")
            events.extend([(row["start"], 1, row["pid"]), (row["end"], -1, row["pid"])])
    active = set()
    previous = overlap = 0.
    for stamp, delta, pid in sorted(events):
        if len(active) == 2:
            overlap += stamp - previous
        if delta == 1:
            if pid in active or len(active) >= 2:
                raise ValueError("Invalid shared concurrency")
            active.add(pid)
        else:
            active.remove(pid)
        previous = stamp
    return overlap


def audit_shared(job):
    """Issue an isolated resource record only, never qualify frozen V4."""
    import torch
    from pref_sdpo.v4 import check_training
    from pref_sdpo.m1_gate import read_jsonl

    folder = ROOT / job
    meta = read(ROOT / (job + ".json"))
    info = read(folder / "config.json")
    if (read(ROOT / "m0d_jobs.json") != [job] or meta["work"] != job
            or info["job_id"] != job or info["config"] != config("m0d")
            or meta["campaign"] != "m0d" or meta["plan"] != PLAN
            or not info["source"] == meta["source"] == source_digest()
            or meta["inputs"] != inputs("m0d")):
        raise ValueError("M0d evidence mismatch")
    overlap = shared_seconds(folder)
    report = read(folder / "summary.json")
    if not overlap or not qualifies(report, campaign="m0d"):
        raise ValueError(f"M0d qualification failed, overlap={overlap:.2f}s")
    if read(folder / "pilot" / STREAMS[0] / "drill.json") != dict(round=3, code=75):
        raise ValueError("Missing checkpoint exercise")
    for ds, rounds in PLAN.items():
        run = folder / "pilot" / ds
        ref = ROOT / "116396" / "pilot" / ds
        check_training(run, "pref_sdpo", rounds)
        if (read(run / "train_summary.json")["external_api_calls"]
                or read(run / "eval_summary.json")["num_eval"] != 16):
            raise ValueError("Unexpected budget or evaluation count")
        for name in ("interactions", "step_metrics", "replay_audit", "eval_generations"):
            rows, expected = [read_jsonl(path / (name + ".jsonl")) for path in (run, ref)]
            for i, (actual, baseline) in enumerate(zip(rows, expected, strict=True)):
                if name == "replay_audit":  # cache identity includes the source digest
                    actual.pop("key")
                    baseline.pop("key")
                if actual != baseline:
                    raise ValueError(f"First divergence: {ds}/{name} row {i+1}")
        weights = [torch.load(path / "checkpoints" / f"round_{rounds:03d}.pt",
                              map_location="cpu", weights_only=True)["lora_state_dict"]
                   for path in (run, ref)]
        a, b = weights
        if not a or a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"LoRA mismatch: {ds}")
    write(folder / "m0d_audit.json", dict(job_id=job, source=info["source"],
          overlap_sec=overlap, frozen_v4_qualified=False, profile="m0d"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("submit", "execute", "accept"))
    p.add_argument("--campaign", choices=("m0b", "m0d"), default="m0b")
    p.add_argument("--stream", choices=STREAMS)
    p.add_argument("--job-id", type=int)
    args = p.parse_args()
    if args.action == "submit":
        submit(campaign=args.campaign)
    elif args.action == "execute":
        execute(args.stream, args.campaign)
    else:
        job = str(args.job_id)
        if args.campaign == "m0d":
            audit_shared(job)
            return
        meta = read(ROOT / (job + ".json"))
        info = read(ROOT / job / "config.json")
        if (info["job_id"] != job or info["config"] != config("pilot")
                or info.get("qualification_for") != "qwen2_hs2"
                or info["source"] != meta["source"]):
            raise ValueError("Pilot identity or workload mismatch")
        folder = ROOT / meta["work"] / "pilot"
        if (
            not qualifies(read(ROOT / job / "summary.json"))
            or meta["source"] != source_digest()
            or meta["inputs"] != inputs()
        ):
            raise ValueError("Resource qualification failed")
        if (
            not (folder / STREAMS[0] / "drill.json").exists()
            or not (folder / STREAMS[0] / "eval_summary.json").exists()
        ):
            raise ValueError("Missing recovery or scoring evidence")
        profile = "qwen2_hs2"
        write(
            ROOT / "qualified" / (profile + ".json"),
            dict(config=config(profile), source=source_digest(), job_id=job),
        )


if __name__ == "__main__":
    main()
