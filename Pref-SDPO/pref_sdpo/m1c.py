"""Stage M1c: 2x2 factorial decoupling of student JSD vs student task KL."""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from pref_sdpo import gpu_guard as guard
from pref_sdpo import m1b
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.replay import source_digest
from pref_sdpo.v4 import (
    BACKBONE,
    DEV,
    MANIFEST,
    SEEDS,
    STREAMS,
    UnitSpec,
    load_dev,
    read_json,
    read_jsonl,
    require,
    run_training,
    write_json,
)
from pref_sdpo.v4_gpu import evaluate_streams, valid_generation

ROOT = DEV.parent / "_m1c_decouple"
M1B_RUNS = m1b.ROOT / "resume_121996"
DOC = Path("Pref-SDPO/experiment_steps/Stage_M1c_jsd_kl_decoupling")
QUAL = "qwen2_hs2_m1c_qual"
PROD = "qwen2_hs2_m1c"
CMD = (sys.executable, "-B", "-m", "pref_sdpo.m1c")

# New arms C and E; B (Teacher) and D50 (Mixed50) are reused read-only from M1b.
NEW_ARMS = {
    "TeacherJSD_MixedKL": dict(teacher_support_weight=1.0, task_kl_scope="all"),
    "Mixed50JSD_TeacherKL": dict(teacher_support_weight=0.5, task_kl_scope="teacher_only"),
}
ALL_ARMS = ("Teacher", "TeacherJSD_MixedKL", "Mixed50JSD_TeacherKL", "Mixed50")


@dataclass
class DecoupledFixed(UnitSpec):
    fixed_arm: str = ""
    producer_digest: str = ""


def units(root: Path, rounds: int = 50) -> list[DecoupledFixed]:
    return [
        DecoupledFixed(
            backbone=BACKBONE,
            dataset=ds,
            method="pref_sdpo",
            seed=seed,
            output_dir=str((root / arm / ds / str(seed)).resolve()),
            fixed_arm=arm,
            producer_digest=m1b.producer(seed),
            reuse_profile_from=str(m1b.source(ds, seed).resolve()),
            teacher_support_weight=cfg["teacher_support_weight"],
            task_kl_scope=cfg["task_kl_scope"],
            offline_mock_sim=True,
            protocol="v4",
            max_rounds=rounds,
            max_new_tokens=256,
            dev_manifest=str(MANIFEST.resolve()),
            unit_id_prefix=arm,
        )
        for seed in SEEDS
        for ds in STREAMS
        for arm, cfg in NEW_ARMS.items()
    ]


def verify_train(u: DecoupledFixed) -> dict:
    p = Path(u.output_dir)
    t = read_json(p / "train_summary.json")
    n = u.max_rounds
    require(
        t["total_optimizer_steps"] == t["scheduler_steps"] == 3 * n
        and not any(
            t[k]
            for k in (
                "nan_count",
                "empty_response_count",
                "think_leak_count",
                "external_api_calls",
                "cache_hits",
                "skipped_optimizer_steps",
            )
        ),
        f"Training failure in {u.unit_id}",
    )
    if n == 50:
        from pref_sdpo.v4 import check_training

        check_training(p, u.method, n)
    src = Path(u.reuse_profile_from)
    rows = read_jsonl(p / "interactions.jsonl")
    require(len(rows) == n, f"Missing rows in {u.unit_id}")
    for a, b in zip(rows, read_jsonl(src / "interactions.jsonl")):
        require(
            all(
                a[k] == b[k]
                for k in ("round", "query", "confidence_weight", "active_rubric", "teacher_rollouts")
            )
            and a["student_rollouts"] == b["student_rollouts"],
            f"Trajectory mismatch in {u.unit_id}",
        )
    replay = read_jsonl(p / "replay_audit.jsonl")
    require(
        replay == [r for r in read_jsonl(src / "replay_audit.jsonl") if r["round"] <= n],
        f"Replay drift in {u.unit_id}",
    )
    step_rows = read_jsonl(p / "step_metrics.jsonl")
    require(len(step_rows) == 3 * n, f"Step count mismatch in {u.unit_id}")
    if u.fixed_arm == "TeacherJSD_MixedKL":
        require(
            all(float(r.get("loss_jsd_student", 0.0)) == 0.0 for r in step_rows),
            f"Student JSD gradient leak in C arm {u.unit_id}",
        )
    elif u.fixed_arm == "Mixed50JSD_TeacherKL":
        require(
            all(float(r.get("loss_kl_student", 0.0)) == 0.0 for r in step_rows),
            f"Student KL gradient leak in E arm {u.unit_id}",
        )
    return t


def audit() -> dict:
    base_audit = m1b.audit()
    m1b_audit_path = m1b.ROOT / m1b.AUDIT_FILE
    if m1b_audit_path.exists():
        require(read_json(m1b_audit_path) == base_audit, "M1b audit drift")
    baseline_specs = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm in ("Teacher", "Mixed50")]
    baseline_evals = {}
    for u in baseline_specs:
        m1b.verify_train(u)
        ev = read_json(Path(u.output_dir) / "eval_summary.json")["metrics"]
        require(math.isfinite(ev["armorm_if_100"]) and not ev["think_leak_count"], "Invalid M1b baseline")
        baseline_evals[u.unit_id] = ev["armorm_if_100"]
    return dict(
        m1b_audit=base_audit,
        new_arms=NEW_ARMS,
        reused_baselines=baseline_evals,
        protocol=guard.sha(DOC / "01_instruction.md"),
    )


def evaluations(specs: list[DecoupledFixed], qual: bool, run: bool = True) -> tuple[dict, list[dict]]:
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
                        dict(t, checkpoint_path=str(p / f"checkpoints/round_{n:03d}.pt"), rounds_completed=n),
                    )
                fs.append((d, 50))
        jobs.append((fs, u.dataset, u.seed))
    if run:
        evaluate_streams(jobs)
    results = {}
    curve_exceptions = []
    for u, (fs, ds, seed) in zip(specs, jobs):
        items = load_dev(MANIFEST, ds)
        curve = {}
        for d, limit in fs:
            metrics = read_json(d / "eval_summary.json")["metrics"]
            vg = valid_generation(d, read_json(d / "train_summary.json"), items[: limit or None])
            require(
                math.isfinite(metrics["armorm_if_100"]) and not metrics["think_leak_count"],
                f"Invalid metrics at {d}",
            )
            if not limit:
                require(vg, f"Invalid R50 generation at {d}")
                if ds == "hs2_concise":
                    require(metrics["eos_stop_rate"] >= 0.10, f"EOS collapse at {d}")
            elif not vg:
                rows = read_jsonl(d / "eval_generations.jsonl")
                empty_ids = [r["id"] for r in rows if not r["response"].strip()]
                require(len(empty_ids) <= 2, f"Excessive curve empty responses at {d}: {empty_ids}")
                curve_exceptions.append({"checkpoint": str(d), "empty_ids": empty_ids})
            curve[str(u.max_rounds) if qual or not limit else d.name] = metrics
        results[u.unit_id] = curve
    return results, curve_exceptions


def report() -> dict:
    specs = units(ROOT / "runs", 50)
    new_results, curve_exceptions = evaluations(specs, False, False)
    base_specs = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm in ("Teacher", "Mixed50")]
    base_results = {}
    for u in base_specs:
        p = Path(u.output_dir)
        m1b.verify_train(u)
        base_results[u.unit_id] = {
            "50": read_json(p / "eval_summary.json")["metrics"],
            **{str(n): read_json(p / "curve" / str(n) / "eval_summary.json")["metrics"] for n in (10, 20, 30, 40)},
        }

    scores = {}
    for u in base_specs:
        scores[u.fixed_arm, u.seed, u.dataset] = base_results[u.unit_id]["50"]["armorm_if_100"]
    for u in specs:
        scores[u.fixed_arm, u.seed, u.dataset] = new_results[u.unit_id]["50"]["armorm_if_100"]

    def _contrast(expr_fn):
        rows = []
        for seed in SEEDS:
            row = [expr_fn(seed, s) for s in STREAMS]
            rows.append(row + [mean(row[2:]), mean(row)])
        return dict(
            seeds=dict(zip(SEEDS, rows)),
            mean=list(map(mean, zip(*rows))),
            std=list(map(stdev, zip(*rows))),
        )

    table = {arm: _contrast(lambda sd, s, a=arm: scores[a, sd, s]) for arm in ALL_ARMS}
    contrasts = {
        "C-B": _contrast(lambda sd, s: scores["TeacherJSD_MixedKL", sd, s] - scores["Teacher", sd, s]),
        "E-B": _contrast(lambda sd, s: scores["Mixed50JSD_TeacherKL", sd, s] - scores["Teacher", sd, s]),
        "D50-C": _contrast(lambda sd, s: scores["Mixed50", sd, s] - scores["TeacherJSD_MixedKL", sd, s]),
        "D50-E": _contrast(lambda sd, s: scores["Mixed50", sd, s] - scores["Mixed50JSD_TeacherKL", sd, s]),
        "D50-B": _contrast(lambda sd, s: scores["Mixed50", sd, s] - scores["Teacher", sd, s]),
        "Delta_JSD": _contrast(
            lambda sd, s: 0.5 * (
                (scores["Mixed50JSD_TeacherKL", sd, s] - scores["Teacher", sd, s])
                + (scores["Mixed50", sd, s] - scores["TeacherJSD_MixedKL", sd, s])
            )
        ),
        "Delta_KL": _contrast(
            lambda sd, s: 0.5 * (
                (scores["TeacherJSD_MixedKL", sd, s] - scores["Teacher", sd, s])
                + (scores["Mixed50", sd, s] - scores["Mixed50JSD_TeacherKL", sd, s])
            )
        ),
        "Delta_int": _contrast(
            lambda sd, s: (
                (scores["Mixed50", sd, s] - scores["Mixed50JSD_TeacherKL", sd, s])
                - (scores["TeacherJSD_MixedKL", sd, s] - scores["Teacher", sd, s])
            )
        ),
    }
    out = dict(
        columns=[*STREAMS, "2D", "4Mean"],
        table=table,
        contrasts=contrasts,
        new_metrics=new_results,
        curve_exceptions=curve_exceptions,
    )
    write_json(ROOT / "report.json", out)
    print(contrasts)
    return out


def guard_entry(profile: str) -> Path:
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=STREAMS[0])
    folder = guard.home()
    require(
        guard.read(folder / "config.json")["config"] == guard.config(profile),
        "Wrong M1c workload",
    )
    return folder


def worker(qual: bool) -> None:
    guard_entry(QUAL if qual else PROD)
    require(audit() == read_json(ROOT / "audit.json"), "Inputs changed")
    if qual:
        folder = guard.home()
        specs = units(folder / "test", 5)[:8]
        run_training(specs)
        write_json(folder / "verified.json", evaluations(specs, True)[0])
        guard.boundary()
        raise RuntimeError("Observation too short")
    specs = units(ROOT / "runs", 50)
    if not all((Path(u.output_dir) / "train_summary.json").exists() for u in specs):
        run_training(specs)
    evaluations(specs, False)
    report()


def submit(qual: bool) -> str:
    tests = (ROOT / "pytest.log").read_text()
    require(
        " passed" in tests and not any(x in tests for x in (" failed", " skipped", " error in ")),
        "CPU gate",
    )
    require(audit() == read_json(ROOT / "audit.json"), "Input drift")
    profile = QUAL if qual else PROD
    with (ROOT / "submit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ledger = ROOT / "jobs.json"
        jobs = read_json(ledger) if ledger.exists() else {}
        require(sum(j["profile"] == profile for j in jobs.values()) < 1, "Budget reserved")
        job = submit_job(
            "m1c_" + profile,
            [*CMD, "qualify" if qual else "execute"],
            profile=profile,
            walltime="01:00:00" if qual else "06:00:00",
            output=ROOT / "job_%j.log",
            snapshot=snapshot(),
        )
        jobs[job] = dict(profile=profile, source=source_digest())
        write_json(ledger, jobs)
        print(job)
        return job


def main(action: str) -> None:
    if action == "audit":
        data = audit()
        path = ROOT / "audit.json"
        if path.exists():
            require(read_json(path) == data, "Audit drift")
        else:
            write_json(path, data)
        print("Verified M1c baselines:", len(data["reused_baselines"]))
    elif action in ("submit-qual", "submit"):
        submit(action == "submit-qual")
    elif action == "report":
        report()
    elif action in ("qualify", "execute"):
        q = action == "qualify"
        guard_entry(QUAL if q else PROD)
        schedule(
            [
                Task(
                    "M1c/qwen2/hs2/all-seeds/C-E",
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
