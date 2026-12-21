"""Isolated offline, short reproducibility, and full semantic qualification."""

import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time

from pref_sdpo import gpu_guard as guard, semantics
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.guard_pilot import DELAYS, MANIFEST, PLAN, STREAMS
from pref_sdpo.replay import source_digest

ROOT = guard.ROOT
STAGE = Path("Pref-SDPO/experiment_steps/Stage_M0f_reproducibility_semantics")
ARMS = ("N0", "N1", "N1R", "N2", "N2R", "N3", "N3R")
BASE = (sys.executable, "-B", "-m", "pref_sdpo.m0f")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs():
    paths = [
        MANIFEST,
        STAGE / "01_instruction.md",
        Path("data/helpsteer2/helpsteer2_train_queries.json"),
        Path("data/UltraFeedback_ultrachat.json"),
    ]
    return {str(path): guard.sha(path) for path in paths}


def offline():
    from pref_sdpo.memory import create_memory, infer_all_dimensions
    from pref_sdpo.evidence import supported

    results = {}
    for job in ("116317", "116396", "116848", "117264"):
        folders = (
            (ROOT / job / "pilot").glob("hs2_*")
            if job != "117264"
            else (ROOT / job / "diagnosis").glob("*/*")
        )
        for folder in sorted(folders):
            memory = create_memory(strict_semantics=True)
            report = []
            for row in rows(folder / "interactions.jsonl"):
                semantics.observe(
                    memory,
                    dict(round=row["round"]),
                    row["query"],
                    row["student_rollouts"][0],
                    row["critique_comment"],
                )
                text = row["active_rubric"]
                reason = semantics.decision(
                    text, semantics.active(memory.semantic_sources)
                )
                report.append(
                    dict(
                        round=row["round"],
                        reason=reason,
                        legacy=supported(
                            text, row["critique_comment"], infer_all_dimensions
                        ),
                    )
                )
            results[str(folder.relative_to(ROOT))] = report
    bad = results["116396/pilot/hs2_creative_concise"]
    require(
        len(bad) == 50
        and all(r["reason"] == "unsupported_constraint" for r in bad[31:]),
        "Historical scope error not rejected",
    )
    for job in ("116317", "116396", "116848", "117264"):
        require(
            any(k.startswith(job + "/") and r for k, r in results.items()),
            "Incomplete replay",
        )
    tests = ROOT / "pytest_m0f.log"
    report = tests.read_text()
    require(
        " passed" in report
        and not any(x in report for x in (" failed", " skipped", " error ")),
        "Incomplete regression",
    )
    require(report.count("test_m0f.py::") >= 100, "Missing semantic case matrix")
    guard.write(
        ROOT / "m0f_A.json",
        dict(
            source=source_digest(),
            inputs=inputs(),
            tests=guard.sha(tests),
            results=results,
        ),
    )
    print("A passed", len(results), "historical paths")


def ledger(stage):
    if stage == "B" and (ROOT / "m0f_B_retry_job.json").exists():
        return ROOT / "m0f_B_retry_job.json"
    return ROOT / f"m0f_{stage}_job.json"


def identity(stage):
    record = guard.read(ledger(stage))
    require(
        record["source"] == source_digest() and record["inputs"] == inputs(),
        "Changed job identity",
    )
    return ROOT / record["job"]


def submit(stage, *, retry=False):
    from pref_sdpo.gpu_submit import submit_job
    from pref_sdpo.v4_submit import snapshot

    proof = guard.read(ROOT / "m0f_A.json")
    require(
        proof["source"] == source_digest()
        and proof["inputs"] == inputs()
        and proof["tests"] == guard.sha(ROOT / "pytest_m0f.log"),
        "Stale A evidence",
    )
    for path, value in guard.read(ROOT / "116848.json")["inputs"].items():
        if not path.endswith(".md"):
            require(proof["inputs"][path] == value, "Changed reference inputs")
    if stage == "C":
        audit("B")
    with (ROOT / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = ledger(stage)
        if retry:
            require(stage == "B" and guard.read(ROOT / "m0f_B_job.json")["job"] == "117272"
                    and guard.read(ROOT / "117272/summary.json")["exit_code"] == 1,
                    "Unexpected retry")
            target = ROOT / "m0f_B_retry_job.json"
        require(not target.exists(), "Allocation spent")
        src = snapshot()
        job = submit_job(
            "pref_m0f_" + stage,
            BASE + ("execute", stage),
            profile="m0f" + stage.lower(),
            walltime="00:48:00" if retry else "01:00:00",
            output=ROOT / "m0f_%j.log",
            snapshot=src,
        )
        guard.write(
            target, dict(job=job, source=src.name, inputs=proof["inputs"], api=0)
        )
        print(job)


def run_cell(folder, arm, ds):
    from pref_sdpo import train_online, guard_checkpoint
    from pref_sdpo.gpu_slot import GpuSlot
    from pref_sdpo.v4 import check_training
    from pref_sdpo.v4_gpu import evaluate_stream

    guard.require_gpu_guard("cuda:0", backbone="qwen2_7b", dataset=ds)
    dest = folder / arm / ds
    dest.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        PREF_DIAG_ARM=arm,
        PREF_PILOT_DELAY=",".join(map(str, DELAYS[STREAMS.index(ds) % 2])),
    )
    args = [
        "--dataset",
        ds,
        "--backbone",
        "qwen2_7b",
        "--seed",
        "42",
        "--method",
        "pref_sdpo",
        "--protocol",
        "v4",
        "--max_rounds",
        str(PLAN[ds]),
        "--max_new_tokens",
        "256",
        "--save_every",
        "10",
        "--gradient_checkpointing",
        "--resume",
        "--require_valid_feedback",
        "--offline_mock_sim",
        "--dev_manifest",
        str(MANIFEST.resolve()),
        "--output_dir",
        str(dest.resolve()),
        "--attention_policy",
        "default" if arm == "N0" else "policy_math",
        "--semantic_guard",
        "strict" if arm in ("N3", "N3R", "C") else "legacy",
    ]
    if arm == "C":
        train_online.main(args)
        guard.boundary()
        check_training(dest, "pref_sdpo", 50)
        require(
            not guard.read(dest / "train_summary.json")["external_api_calls"], "API use"
        )
        evaluate_stream([(dest, 16)], ds, 42)
        return
    for stop in [2, 3] if arm == "N3R" else [3]:
        os.environ["PREF_PILOT_DRILL"] = str(stop)
        try:
            train_online.main(args + ["--repro_audit"])
        except SystemExit as exc:
            guard.boundary()
            require(exc.code == guard.PAUSE, "Unexpected exit")
        else:
            raise ValueError("Missing diagnostic boundary")
        state = guard.read(dest / "checkpoints/resume_state.json")
        guard_checkpoint.verify(dest / "checkpoints", state)
        require(
            state["last_completed_round"] == stop
            and not any(
                state[k]
                for k in (
                    "nan_count",
                    "empty_count",
                    "think_leaks",
                    "external_api_calls",
                )
            ),
            "Invalid diagnostic state",
        )
        with GpuSlot("cuda:0"):
            gc.collect()
    guard.write(dest / "done.json", dict(rounds=3, steps=state["actual_steps"]))


def execute(stage, ds):
    folder = identity(stage)
    require(
        guard.home() == folder.resolve()
        and guard.read(folder / "config.json")["config"]
        == guard.config("m0f" + stage.lower()),
        "Invalid supervision",
    )
    data = STREAMS if stage == "B" else STREAMS[2:]
    if ds is None:
        tasks = []
        for i, stream in enumerate(data):
            deps = tuple(t.name for t in tasks[:2]) if i >= 2 else ()
            tasks.append(
                Task(
                    f"m0f/qwen2_7b/{stream}/pref_sdpo/42/{stage}",
                    BASE + ("worker", stage, stream),
                    needs=deps,
                )
            )
        schedule(tasks)
        return
    require(ds in data, "Unexpected dataset")
    for arm in ARMS if stage == "B" else ("C",):
        guard.boundary()
        run_cell(folder, arm, ds)
        if stage == "B":
            peer = STREAMS[STREAMS.index(ds) ^ 1]
            start = time.monotonic()
            while not (folder / arm / peer / "done.json").exists():
                guard.boundary()
                require(time.monotonic() - start < 300, "Missing peer")
                time.sleep(0.5)


def overlap(folder):
    intervals = [
        r for p in folder.glob("shared-*.jsonl") for r in rows(p) if r["arm"] == "N2"
    ]
    return sum(
        max(0, min(x["end"], y["end"]) - max(x["start"], y["start"]))
        for x in intervals
        for y in intervals
        if x["pid"] < y["pid"]
    )


def check_semantic(dest, n):
    data = rows(dest / "interactions.jsonl")
    audit_rows = rows(dest / "semantic_audit.jsonl")
    require(len(data) == len(audit_rows) == n, "Incomplete semantic audit")
    history = rows(dest / "compile_history.jsonl")
    compiled = {item["round"]: item["rubric"] for item in history}
    require(compiled and min(compiled) <= 3 and len(compiled) == len(history),
            "Missing or duplicate compilation")
    active = ""
    for idx, (r, a) in enumerate(zip(data, audit_rows), 1):
        active = compiled.get(idx, active)
        deferred = idx < min(compiled)
        semantics.verify(r)
        require(
            a["accepted"] is (not deferred)
            and a["deferred"] is deferred and r["semantic_deferred"] is deferred
            and a["evidence"] == r["semantic_sources"]
            and r["round"] == idx and active == r["active_rubric"]
            and a["rubric"] == r["active_rubric"]
            and a["round"] == r["round"],
            "Invalid semantic decision",
        )


def audit(stage):
    folder = identity(stage)
    status = guard.read(folder / "summary.json")
    require(
        status["exit_code"] == 0 and not (folder / "drain").exists(), "Run not complete"
    )
    if stage == "B":
        for ds in STREAMS:
            for arm in ARMS:
                dest = folder / arm / ds
                require(guard.read(dest / "done.json")["rounds"] == 3, "Missing R3")
                require(
                    len(rows(dest / "step_metrics.jsonl")) == 9
                    and rows(dest / "trace.jsonl"),
                    "Missing steps",
                )
                if arm.startswith("N3"):
                    check_semantic(dest, 3)
            fixed = guard.read(folder / "N0" / ds / "fixed_probe.json")
            require(
                fixed["default"]["rng"] == fixed["policy_math"]["rng"],
                "R2 RNG mismatch",
            )
            for l, r in (("N1", "N1R"), ("N1", "N2"), ("N2", "N2R"), ("N3", "N3R")):
                for file in (
                    "trace",
                    "step_metrics",
                    "interactions",
                    "replay_audit",
                    "compile_history",
                ):
                    left, right = [
                        rows(folder / t / ds / (file + ".jsonl")) for t in (l, r)
                    ]
                    require(left == right, f"Divergence {ds}/{l}/{r}/{file}")
            first = next(
                r["round"]
                for r in rows(folder / "N0" / ds / "step_metrics.jsonl")
                if r["updated"]
            )
            for x, y in zip(
                *(
                    rows(folder / t / ds / "interactions.jsonl")[:first]
                    for t in ("N0", "N1")
                ),
                strict=True,
            ):
                require(
                    all(
                        x[k] == y[k]
                        for k in (
                            "query",
                            "student_rollouts",
                            "teacher_rollouts",
                            "active_rubric",
                        )
                    ),
                    "Changed cold-start generation",
                )
        require(overlap(folder) > 0, "No N2 overlap")
    else:
        from pref_sdpo.v4 import check_training

        for ds in STREAMS[2:]:
            dest = folder / "C" / ds
            check_training(dest, "pref_sdpo", 50)
            check_semantic(dest, 50)
            require(
                guard.read(dest / "eval_summary.json")["num_eval"] == 16
                and all(
                    r["response"].strip() for r in rows(dest / "eval_generations.jsonl")
                ),
                "Invalid evaluation",
            )
        require(
            guard.qualifies(status, campaign="m0d"), "Insufficient resource evidence"
        )
    guard.write(
        folder / "m0f_audit.json",
        dict(stage=stage, source=source_digest(), production=False),
    )
    print(stage, "passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("offline", "submit", "execute", "worker", "audit")
    )
    p.add_argument("stage", nargs="?", choices=("B", "C"))
    p.add_argument("dataset", nargs="?", choices=STREAMS)
    p.add_argument("--retry", action="store_true")
    args = p.parse_args()
    if args.retry and (args.action, args.stage) != ("submit", "B"):
        p.error("Retry only applies to submit B")
    if args.action == "offline":
        return offline()
    if not args.stage or (args.action == "worker") != bool(args.dataset):
        p.error("Invalid stage or worker")
    if args.action == "submit":
        return submit(args.stage, retry=args.retry)
    if args.action == "audit":
        return audit(args.stage)
    execute(args.stage, args.dataset)


if __name__ == "__main__":
    main()
