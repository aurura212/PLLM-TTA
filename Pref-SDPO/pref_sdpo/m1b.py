"""Frozen D0 supervision, four-arm paired ablation."""

import sys, random, fcntl, math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from pref_sdpo import gpu_guard as guard
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.v4 import (
    STREAMS,
    BACKBONE,
    SEEDS,
    DEV,
    MANIFEST,
    require,
    read_json,
    read_jsonl,
    write_json,
    load_dev,
    check_training,
    UnitSpec,
    run_training,
)
from pref_sdpo.v4_gpu import evaluate_streams, valid_generation
from pref_sdpo.templates import DEFAULT_SYSTEM_PROMPT
from pref_sdpo.datasets import load_anchor_pool, load_helpsteer2_split
from pref_sdpo.train_online import _load_roundwise_rubrics
from pref_sdpo.replay import fingerprint, source_digest, rubric_hash

ROOT = DEV.parent / "_m1b_fixed"
DOC = Path("Pref-SDPO/experiment_steps/Stage_M1b_student_trajectory")
QUAL = "m1b_fixed_qual"
PROD = "qwen2_hs2_fixed"
CMD = (sys.executable, "-B", "-m", "pref_sdpo.m1b")
TEACHER_WEIGHTS = {"SFT": 1.0, "Teacher": 1.0, "Mixed": 0.7, "Mixed50": 0.5}
ARMS = tuple(TEACHER_WEIGHTS)
AUDIT_FILE = "audit_four_prod.json"


@dataclass
class Fixed(UnitSpec):
    fixed_arm: str = ""
    producer_digest: str = ""


def source(ds, seed):
    return DEV / "D0_aligned" / ds / "pref_sdpo" / f"seed_{seed}"


def producer(seed):
    return Path(
        read_json(DEV / "manifests" / ("119698.json" if seed == 42 else "120293.json"))[
            "snapshot"
        ]
    ).name


def audit():
    result = {}
    for seed in SEEDS:
        code = producer(seed)
        folder = DEV / "snapshots" / code / "pref_sdpo"
        require(
            fingerprint({p.name: guard.sha(p) for p in folder.glob("*.py")}) == code,
            "Snapshot mismatch",
        )
        for ds in STREAMS:
            src = source(ds, seed)
            data = load_helpsteer2_split(ds, seed, num_train=100)
            dev = load_dev(MANIFEST, ds)
            pool = load_anchor_pool(
                exclude_queries=[r["query"] for r in data["train"] + data["test"] + dev]
            )
            rows = read_jsonl(src / "interactions.jsonl")
            summary = read_json(src / "train_summary.json")
            schedule0 = _load_roundwise_rubrics(src, 50, summary["final_rubric"])
            require(
                [r["query"] for r in rows] == [r["query"] for r in data["train"][:50]],
                "Training order",
            )
            cache = {
                r["key"]: r["texts"] for r in read_jsonl(src / "teacher_support.jsonl")
            }
            records = read_jsonl(src / "replay_audit.jsonl")
            require(
                len(records) == 582
                and len(cache) == 50
                and summary["total_optimizer_steps"] == 150,
                "Incomplete supervision",
            )
            rng = random.Random(seed)
            anchors = []
            it = iter(records)
            for n, row in enumerate(rows, 1):
                require(
                    row["round"] == n
                    and row["active_rubric"] == schedule0[n - 1]
                    and 0 < row["confidence_weight"] <= 1,
                    "Round mismatch",
                )
                for name in ("student_rollouts", "teacher_rollouts"):
                    require(
                        len(row[name]) == 1 and row[name][0].strip(),
                        "Missing trajectory",
                    )
                for a in range(3):
                    for slot, r in enumerate(
                        [row] + rng.sample(rows[: n - 1], min(3, n - 1))
                    ):
                        rec = next(it)
                        scope = [
                            BACKBONE,
                            "bfloat16",
                            256,
                            DEFAULT_SYSTEM_PROMPT,
                            code,
                            "default",
                            "legacy",
                        ]
                        key = fingerprint([scope, r["query"], r["active_rubric"]])
                        require(
                            (
                                rec["round"],
                                rec["attempt"],
                                rec["slot"],
                                rec["source_round"],
                                rec["optimizer_step"],
                            )
                            == (n, a, slot, r["round"], 3 * (n - 1) + a + 1),
                            "Replay order",
                        )
                        require(
                            key == rec["key"]
                            and cache[key] == r["teacher_rollouts"]
                            and rec["teacher_rollout_hash"] == fingerprint(cache[key]),
                            "Teacher mismatch",
                        )
                        require(
                            rubric_hash(r["active_rubric"])
                            == r["teacher_rubric_hash"]
                            == r["active_rubric_hash"]
                            == rec["supervision_rubric_hash"]
                            == rec["teacher_rubric_hash"],
                            "Stale rubric",
                        )
                    anchors.append(rng.choice(pool))
            result[f"{seed}/{ds}"] = dict(
                producer=code,
                anchors=fingerprint(anchors),
                inputs=fingerprint([rows, records, cache, schedule0, summary]),
            )
    return dict(
        units=result,
        teacher_weights=TEACHER_WEIGHTS,
        dev=guard.sha(MANIFEST),
        protocol=guard.sha(DOC / "01_instruction.md"),
    )


def units(root, rounds):
    return [
        Fixed(
            backbone=BACKBONE,
            dataset=ds,
            method="teacher_sft" if arm == "SFT" else "pref_sdpo",
            seed=seed,
            output_dir=str((root / arm / ds / str(seed)).resolve()),
            fixed_arm=arm,
            producer_digest=producer(seed),
            reuse_profile_from=str(source(ds, seed).resolve()),
            teacher_support_weight=TEACHER_WEIGHTS[arm],
            offline_mock_sim=True,
            protocol="v4",
            max_rounds=rounds,
            max_new_tokens=256,
            dev_manifest=str(MANIFEST.resolve()),
            unit_id_prefix=arm,
        )
        for seed in SEEDS
        for ds in STREAMS
        for arm in ARMS
    ]


def verify_train(u):
    p = Path(u.output_dir)
    t = read_json(p / "train_summary.json")
    n = u.max_rounds
    require(
        t["total_optimizer_steps"] == t["scheduler_steps"] == 3 * n
        and not any(
            t[k]
            for k in [
                "nan_count",
                "empty_response_count",
                "think_leak_count",
                "external_api_calls",
                "cache_hits",
                "skipped_optimizer_steps",
            ]
        ),
        "Training failure",
    )
    if n == 50:
        check_training(p, u.method, n)
    src = Path(u.reuse_profile_from)
    rows = read_jsonl(p / "interactions.jsonl")
    require(len(rows) == n, "Missing rows")
    for a, b in zip(rows, read_jsonl(src / "interactions.jsonl")):
        require(
            all(
                a[k] == b[k]
                for k in [
                    "round",
                    "query",
                    "confidence_weight",
                    "active_rubric",
                    "teacher_rollouts",
                ]
            )
            and a["student_rollouts"]
            == (b["student_rollouts"] if u.fixed_arm in ("Mixed", "Mixed50") else []),
            "Trajectory mismatch",
        )
    replay = read_jsonl(p / "replay_audit.jsonl")
    require(
        replay
        == [r for r in read_jsonl(src / "replay_audit.jsonl") if r["round"] <= n],
        "Replay drift",
    )
    return t


def evaluations(specs, qual, run=True):
    jobs = []
    for u in specs:
        p = Path(u.output_dir)
        t = verify_train(u)
        fs = [(p, 16 if qual else 0)]
        if not qual:
            for n in (10, 20, 30, 40):
                d = p / "curve" / str(n)
                if run:
                    write_json(
                        d / "train_summary.json",
                        dict(
                            t,
                            checkpoint_path=str(p / f"checkpoints/round_{n:03d}.pt"),
                            rounds_completed=n,
                        ),
                    )
                fs.append((d, 50))
        jobs.append((fs, u.dataset, u.seed))
    if run:
        evaluate_streams(jobs)
    results = {}
    for u, (fs, ds, seed) in zip(specs, jobs):
        items = load_dev(MANIFEST, ds)
        curve = {}
        for d, limit in fs:
            metrics = read_json(d / "eval_summary.json")["metrics"]
            require(
                valid_generation(
                    d, read_json(d / "train_summary.json"), items[: limit or None]
                )
                and math.isfinite(metrics["armorm_if_100"])
                and not metrics["think_leak_count"],
                "Invalid eval",
            )
            if not limit and ds == "hs2_concise":
                require(metrics["eos_stop_rate"] >= 0.10, "EOS collapse")
            curve[str(u.max_rounds) if qual or not limit else d.name] = metrics
        results[u.unit_id] = curve
    return results


def learning_curve(folder, ds, metrics):
    """Use the same 50 queries at all checkpoints, including the full R50 eval."""
    from preference_attributes import PREFERENCE_ATTRIBUTES

    rows = read_jsonl(folder / "eval_generations.jsonl")
    preference = PREFERENCE_ATTRIBUTES[ds[4:]]
    messages = [
        [
            dict(role="user", content=r["query"] + " " + preference),
            dict(role="assistant", content=r["response"]),
        ]
        for r in rows[:64]
    ]
    key = fingerprint(messages)
    (part,) = (folder / ".score").glob("*/" + key + ".json")
    scores = read_json(part)
    require(
        len(scores) == 64 and all(math.isfinite(x) for x in scores), "Invalid RM cache"
    )
    points = [metrics[str(n)]["armorm_if_100"] for n in (10, 20, 30, 40)] + [
        100 * mean(scores[:50])
    ]
    return dict(
        first50=points,
        auc=(sum(points) - 0.5 * (points[0] + points[-1])) / 4,
        mean_chars=mean(len(r["response"]) for r in rows),
        truncation_rate=1 - metrics["50"]["eos_stop_rate"],
    )


def report():
    specs = units(ROOT / "resume_121996", 50)
    results = evaluations(specs, False, False)
    curves = {
        u.unit_id: learning_curve(Path(u.output_dir), u.dataset, results[u.unit_id])
        for u in specs
    }
    scores = {
        (u.fixed_arm, u.seed, u.dataset): results[u.unit_id]["50"]["armorm_if_100"]
        for u in specs
    }
    table = {}
    for left, right in [(a, None) for a in ARMS] + [
        ("Mixed", "Teacher"),
        ("Teacher", "SFT"),
        ("Mixed", "SFT"),
        ("Mixed50", "Mixed"),
        ("Mixed50", "Teacher"),
        ("Mixed50", "SFT"),
    ]:
        rows = []
        for seed in SEEDS:
            row = [
                scores[left, seed, s] - (scores[right, seed, s] if right else 0)
                for s in STREAMS
            ]
            rows.append(row + [mean(row[2:]), mean(row)])
        avg = list(map(mean, zip(*rows)))
        pos = sum(r[4] > 0 for r in rows)
        decision = (
            "positive"
            if avg[4] >= 1 and pos >= 2 and avg[5] >= 0 and min(avg[:4]) >= -1
            else "negative"
            if avg[4] <= -1 and sum(r[4] < 0 for r in rows) >= 2
            else "inconclusive"
        )
        table[left + ("-" + right if right else "")] = dict(
            seeds=dict(zip(SEEDS, rows)),
            mean=avg,
            std=list(map(stdev, zip(*rows))),
            decision=decision if right else None,
        )
    write_json(
        ROOT / "report.json",
        dict(
            columns=[*STREAMS, "2D", "4Mean"],
            table=table,
            metrics=results,
            curves=curves,
        ),
    )
    print(table)


def guard_entry(profile):
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=STREAMS[0])
    folder = guard.home()
    require(
        guard.read(folder / "config.json")["config"] == guard.config(profile),
        "Wrong fixed workload",
    )
    return folder


def worker(qual):
    folder = guard_entry(QUAL if qual else PROD)
    require(audit() == read_json(ROOT / AUDIT_FILE), "Inputs changed")
    if qual:
        specs = units(folder / "test", 5)[:8]
        run_training(specs)
        write_json(folder / "verified.json", evaluations(specs, True))
        load = units(folder / "load", 45)[8:]
        run_training(load)
        # Fast nodes may finish the training prefixes before end_observation.
        # Exercise held-out generation on those adapters, without reusing them.
        guard.boundary()
        write_json(folder / "load_eval.json", evaluations(load, True))
        guard.boundary()
        raise RuntimeError("Observation too short")
    specs = units(ROOT / "resume_121996", 50)
    if not all((Path(u.output_dir) / "train_summary.json").exists() for u in specs):
        run_training(specs)
    evaluations(specs, False)
    report()


def accept(job):
    require(job.isdecimal(), "Job ID")
    path = guard.ROOT / job
    info = guard.read(path / "config.json")
    r = guard.read(path / "summary.json")
    require(
        info["job_id"] == job
        and info["config"] == guard.config(QUAL)
        and info["source"] == source_digest()
        and info["qualification_for"] == PROD
        and guard.qualifies(r),
        "Qualification failed",
    )
    require(
        len(guard.read(path / "verified.json")) == 8
        and (path / "end_observation").exists(),
        "Incomplete drill",
    )
    require(audit() == read_json(ROOT / AUDIT_FILE), "Input drift")
    guard.write(
        guard.ROOT / "qualified" / f"{PROD}.json",
        dict(job_id=job, source=source_digest(), config=guard.config(PROD)),
    )


def submit(qual, recovery=False, eval_resume=False):
    tests = (ROOT / "pytest.log").read_text()
    require(
        " passed" in tests
        and not any(x in tests for x in [" failed", " skipped", " error in "]),
        "CPU gate",
    )
    require(audit() == read_json(ROOT / AUDIT_FILE), "Input drift")
    profile = QUAL if qual else PROD
    with (ROOT / "submit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ledger = ROOT / "jobs.json"
        jobs = read_json(ledger) if ledger.exists() else {}
        if recovery:
            from pref_sdpo.m1b_resume import verify_copy

            require(
                not qual
                and [k for k, v in jobs.items() if v["profile"] == PROD] == ["121996"],
                "Unexpected production history",
            )
            verify_copy()
        if eval_resume:
            require(
                not qual
                and not recovery
                and [k for k, v in jobs.items() if v["profile"] == PROD]
                == ["121996", "122062", "122178"],
                "Unexpected production history",
            )
            for u in units(ROOT / "resume_121996", 50):
                verify_train(u)
        require(
            sum(j["profile"] == profile for j in jobs.values())
            < (4 if eval_resume else (2 if qual or recovery else 1)),
            "Budget reserved",
        )
        job = submit_job(
            "m1b_" + profile,
            [*CMD, "qualify" if qual else "execute"],
            profile=profile,
            walltime="01:00:00"
            if qual
            else ("03:00:00" if eval_resume else ("13:35:00" if recovery else "14:00:00")),
            output=ROOT / "job_%j.log",
            snapshot=snapshot(),
        )
        jobs[job] = dict(profile=profile, source=source_digest())
        write_json(ledger, jobs)
        print(job)


def main(action):
    if action == "audit":
        data = audit()
        path = ROOT / AUDIT_FILE
        if path.exists():
            require(read_json(path) == data, "Audit drift")
        else:
            write_json(path, data)
        print("Verified", len(data["units"]))
    elif action in ("submit-qual", "submit"):
        submit(action == "submit-qual")
    elif action == "resume-121996":
        submit(False, recovery=True)
    elif action == "resume-122062":
        submit(False, eval_resume=True)
    elif action == "resume-122178":
        submit(False, eval_resume=True)
    elif action == "accept":
        accept(sys.argv[2])
    elif action == "report":
        report()
    elif action in ("qualify", "execute"):
        q = action == "qualify"
        guard_entry(QUAL if q else PROD)
        schedule(
            [
                Task(
                    f"M1b/{action}/qwen2/hs2/all-seeds/SFT-Teacher-Mixed-Mixed50",
                    (*CMD, "qual-worker" if q else "worker"),
                    peak_mib=65000,
                    gpu_ready=True,
                )
            ]
        )
    elif action in ("qual-worker", "worker"):
        worker(action == "qual-worker")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1])
