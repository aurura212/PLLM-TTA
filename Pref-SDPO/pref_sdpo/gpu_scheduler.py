"""Two independent worker processes with dependency-aware admission."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time

from pref_sdpo.gpu_guard import (
    PAUSE,
    boundary,
    draining,
    home,
    read,
    write,
    observation_complete,
)


@dataclass(frozen=True)
class Task:
    name: str
    argv: tuple
    needs: tuple = ()
    # Conservative single-H100 envelope including model, gradients and activations.
    peak_mib: int = 52224
    resident_mib: int = 21504
    gpu_ready: bool = False


def choose(tasks, done, active, status):
    total = status.get("total_memory_mib", 81559)
    candidates = []
    for task in tasks:
        if set(task.needs) - done:
            continue
        pair = active + [task]
        # Only one worker may allocate transient GPU storage at a time.
        bound = sum(x.resident_mib for x in pair) + max(
            x.peak_mib - x.resident_mib for x in pair
        )
        if (
            bound + 4096 <= total
            and status.get("memory_mib", 0) + task.resident_mib + 4096 <= total
        ):
            candidates.append(task)
    if status.get("state") in ("WARNING", "CRITICAL"):
        candidates.sort(key=lambda x: not x.gpu_ready)
    return candidates[0] if candidates else None


def schedule(tasks):
    folder = home()
    if folder is None:
        raise RuntimeError("Launch the task queue via gpu_guard run")
    pending = list(tasks)
    ids = {t.name for t in tasks}
    if len(ids) != len(tasks) or any(set(t.needs) - ids for t in tasks):
        raise ValueError("Duplicate task or missing dependency")
    done, running = set(), {}
    failure = 0
    while pending or running:
        for proc, task in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[proc]
            if code:
                if failure in (0, PAUSE):
                    failure = code
                (folder / "drain").touch()
            else:
                done.add(task.name)
        status = (
            read(folder / "status.json") if (folder / "status.json").exists() else {}
        )
        while (
            pending
            and len(running) < 2
            and not draining()
            and not observation_complete()
            and not failure
        ):
            task = choose(pending, done, list(running.values()), status)
            if task is None:
                if not running:
                    if not any(set(t.needs) <= done for t in pending):
                        raise ValueError("Circular dependencies")
                    (folder / "drain").touch()
                break
            pending.remove(task)
            print("[queue] dispatch", task.name, flush=True)
            proc = subprocess.Popen(
                task.argv, env=dict(os.environ, PREF_GUARD_TASK=task.name)
            )
            running[proc] = task
        state = dict(
            done=sorted(done),
            pending=[t.name for t in pending],
            active={p.pid: t.name for p, t in running.items()},
        )
        if state != getattr(schedule, "last", None):
            write(folder / "queue.json", state)
            schedule.last = state
        if not running:
            break
        time.sleep(1)
    if failure:
        raise SystemExit(failure)
    boundary()


def resubmit(info):
    """Only known launchers can restore a job. Never execute a stored shell command."""
    profile = info["config"]["profile"]
    if profile == "pilot":
        from pref_sdpo.guard_pilot import submit

        return submit(info["job_id"])
    argv = info["argv"]
    if info.get("stage"):
        from pref_sdpo.v4_submit import submit

        return submit(info["stage"])
    for script, name in (
        ("run_m1_hs2.sh", "hs2"),
        ("run_m1_prelude_gpu.sh", "prelude"),
    ):
        if len(argv) >= 2 and Path(argv[1]).name == script:
            from pref_sdpo.gpu_submit import submit_job
            return submit_job(f"resume_{name}",["bash","Pref-SDPO/scripts/"+script,*argv[2:]],
                              profile=profile,api=True,walltime="08:00:00",
                              output=f"outputs/pref_sdpo_main/_logs/resume_{name}_%j.out")
    raise ValueError("Resume via the original experiment's budget-aware launcher")


def main():
    script, *args = sys.argv[1:]
    if Path(script).name == "run_m1_hs2.sh":
        (seed,) = args
        units = [
            "hs2_creative",
            "hs2_concise",
            "hs2_creative_concise",
            "hs2_formal_concise",
        ]
        prefix = ("bash", script, seed)
    else:
        dataset, seed, *given = args
        units = (
            [x for group in given for x in group.split(",") if x]
            if any(given)
            else (
                [
                    "cnn_dailymail",
                    "CShorten/ML-ArXiv-Papers",
                    "slf5k",
                    "imdb",
                    "wikipedia",
                ]
                if dataset == "prelude_summ"
                else ["ccby", "ampere", "slf5k", "paper_tweet"]
            )
        )
        prefix = ("bash", script, dataset, seed)
    if not units:
        raise ValueError("Empty queue")
    schedule([Task("/".join((*prefix[2:], unit)), (*prefix, unit)) for unit in units])


if __name__ == "__main__":
    main()
