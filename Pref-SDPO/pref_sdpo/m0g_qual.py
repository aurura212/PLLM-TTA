"""M0g single-GPU resident batched engine qualification for HelpSteer2 and PRELUDE."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from pref_sdpo.gpu_guard import PAUSE, ROOT, config, home, qualifies, read, sha, write
from pref_sdpo.m1_gate import STREAMS
from pref_sdpo.replay import source_digest
from pref_sdpo.resident_engine import EngineConfig, UnitSpec, run_resident_queue
from pref_sdpo.v4_audit import MANIFEST

BASE = [sys.executable, "-B", "-m"]
M0G_DIR = Path("Pref-SDPO/experiment_steps/Stage_M0g_resident_batched_engine")
WORKLOADS = ("qwen2_hs2", "qwen2_prelude")


def inputs(workload: str) -> dict[str, str]:
    paths = [
        M0G_DIR / "01_instruction.md",
        Path("data/UltraFeedback_ultrachat.json"),
    ]
    if workload == "qwen2_hs2":
        paths.extend([MANIFEST, Path("data/helpsteer2/helpsteer2_train_queries.json")])
    elif workload == "qwen2_prelude":
        paths.extend(
            [
                Path("data/prelude/summarization_pool.jsonl"),
                Path("data/prelude/email_writing_pool.jsonl"),
            ]
        )
    else:
        raise ValueError(f"Unknown workload={workload!r}")
    return {str(p): sha(p) for p in paths}


def snapshot() -> Path:
    root = ROOT / "snapshots" / source_digest()
    folder = root / "pref_sdpo"
    folder.mkdir(parents=True, exist_ok=True)
    for src in Path(__file__).parent.glob("*.py"):
        dst = folder / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        if sha(dst) != sha(src):
            raise RuntimeError(f"Snapshot integrity failure for {src.name}")
    return root.resolve()


def _profile_for(workload: str) -> str:
    if workload == "qwen2_hs2":
        return "m0g_hs2_pilot"
    if workload == "qwen2_prelude":
        return "m0g_prelude_pilot"
    raise ValueError(f"Unknown workload={workload!r}")


def submit(workload: str) -> str:
    from pref_sdpo.gpu_submit import submit_job

    profile = _profile_for(workload)
    tests_log = ROOT / "pytest_m0g.log"
    if not tests_log.is_file():
        raise FileNotFoundError(f"Missing CPU regression log: {tests_log}")
    tests = tests_log.read_text(encoding="utf-8")
    if " passed" not in tests or " failed" in tests or " skipped" in tests or " error" in tests.lower():
        raise ValueError("M0g requires a clean full CPU regression in pytest_m0g.log")

    with (ROOT / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = ROOT / "m0g_jobs.json"
        records = read(ledger) if ledger.exists() else {}
        wl_jobs = list(records.get(workload, []))
        # Allow post-M0g requalification runs (e.g. M2a on updated source_digest) while preserving ledger history.
        if len(wl_jobs) >= 12:
            raise ValueError(f"M0g allocation limit (12) reached for {workload}")
        root = snapshot()
        data = inputs(workload)
        cmd = BASE + ["pref_sdpo.m0g_qual", "execute", "--workload", workload]
        job = submit_job(
            f"m0g_{workload}",
            cmd,
            profile=profile,
            walltime="01:00:00",
            output=ROOT / f"m0g_{workload}_%j.log",
            snapshot=root,
        )
        wl_jobs.append(job)
        records[workload] = wl_jobs
        write(ledger, records)
        write(
            ROOT / f"{job}.json",
            {
                "source": source_digest(),
                "work": job,
                "workload": workload,
                "inputs": data,
                "snapshot": str(root),
                "max_gpu_hours": 1,
                "api_limit": 0,
            },
        )
        print(job)
        return job


def _run_drill(workload: str, drill_dir: Path) -> None:
    ds = "hs2_creative" if workload == "qwen2_hs2" else "prelude_summ"
    user_id = None if workload == "qwen2_hs2" else "wikipedia"
    spec = UnitSpec(
        backbone="qwen2_7b",
        dataset=ds,
        user_id=user_id,
        method="pref_sdpo",
        seed=42,
        max_rounds=5,
        max_new_tokens=256,
        save_every=10,
        offline_mock_sim=True,
        sim_model="offline_mock",
        cache_dir=None,
        protocol="v4" if workload == "qwen2_hs2" else "legacy",
        dev_manifest=str(MANIFEST.resolve()) if workload == "qwen2_hs2" else None,
        output_dir=str(drill_dir.resolve()),
        pilot_drill_round=3,
        simulated_api_delay_sec=1.0,
    )
    cfg = EngineConfig(
        backbone="qwen2_7b",
        num_slots=1,
        anchor_cache_dir=str(ROOT / "m0g_anchor_cache"),
        anchor_warm_count=16,
        eval_mode="none",
        resume=True,
    )
    run_resident_queue([spec], cfg)


def _hs2_pools(work_root: Path, phase_log: Path) -> tuple[list[UnitSpec], list[UnitSpec]]:
    manifest = str(MANIFEST.resolve())
    anchor_delay = 3.2
    cohort_hs2 = [(ds, seed) for seed in (42, 123) for ds in STREAMS]
    eval_streams = {("hs2_creative", 42), ("hs2_concise", 42)}
    pool1_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="pref_sdpo",
            seed=seed,
            max_rounds=15,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            output_dir=str((work_root / ds / "pref_sdpo" / f"seed_{seed}").resolve()),
            simulated_api_delay_sec=anchor_delay,
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="pool1_pref_sdpo",
        )
        for ds, seed in cohort_hs2
    ]
    p1_ids = tuple(u.unit_id for u in pool1_units)

    base_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="base",
            seed=seed,
            max_rounds=0,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            output_dir=str((work_root / ds / "base" / f"seed_{seed}").resolve()),
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="eval_base",
        )
        for ds, seed in cohort_hs2
    ]
    icl_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="online_icl",
            seed=seed,
            max_rounds=15,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            reuse_profile_from=str((work_root / ds / "pref_sdpo" / f"seed_{seed}").resolve()),
            output_dir=str((work_root / ds / "online_icl" / f"seed_{seed}").resolve()),
            needs=p1_ids,
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="eval_online_icl",
        )
        for ds, seed in cohort_hs2
    ]

    pool2_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="teacher_sft",
            seed=seed,
            max_rounds=15,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            reuse_profile_from=str((work_root / ds / "pref_sdpo" / f"seed_{seed}").resolve()),
            output_dir=str((work_root / ds / "teacher_sft" / f"seed_{seed}").resolve()),
            needs=p1_ids,
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="pool2_teacher_sft",
        )
        for ds, seed in cohort_hs2
    ]
    p2_ids = tuple(u.unit_id for u in pool2_units)

    pool3_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="online_dpo",
            seed=seed,
            max_rounds=15,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            output_dir=str((work_root / ds / "online_dpo" / f"seed_{seed}").resolve()),
            simulated_api_delay_sec=anchor_delay,
            needs=p2_ids,
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="pool3_online_dpo",
        )
        for ds, seed in cohort_hs2
    ]
    p3_ids = tuple(u.unit_id for u in pool3_units)

    pool4_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method="grasp_rtv",
            seed=seed,
            max_rounds=15,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            output_dir=str((work_root / ds / "grasp_rtv" / f"seed_{seed}").resolve()),
            simulated_api_delay_sec=anchor_delay,
            needs=p3_ids,
            eval_limit=128 if (ds, seed) in eval_streams else -1,
            tag="pool4_grasp_rtv",
        )
        for ds, seed in cohort_hs2
    ]
    p4_ids = tuple(u.unit_id for u in pool4_units)

    main_units = base_units + pool1_units + icl_units + pool2_units + pool3_units + pool4_units

    # Sustained buffer pools on remaining seeds until end_observation at 2940s
    buffer_units = [
        UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            method=method,
            seed=seed,
            max_rounds=50,
            max_new_tokens=256,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="v4",
            dev_manifest=manifest,
            output_dir=str((work_root / ds / method / f"seed_{seed}").resolve()),
            simulated_api_delay_sec=anchor_delay,
            needs=p4_ids,
            eval_limit=64,
            tag=f"buffer_{method}",
        )
        for method in ("pref_sdpo", "online_dpo", "grasp_rtv")
        for seed in (456, 789)
        for ds in STREAMS
    ]
    return main_units, buffer_units


def _prelude_pools(work_root: Path, phase_log: Path) -> tuple[list[UnitSpec], list[UnitSpec]]:
    email_users = ["ccby", "slf5k", "ampere", "paper_tweet"]
    summ_users = ["cnn_dailymail", "imdb", "slf5k", "wikipedia", "CShorten/ML-ArXiv-Papers"]
    cohort_6 = [("prelude_email", u, 10, 384) for u in ["ccby", "slf5k", "ampere"]] + [
        ("prelude_summ", u, 10, 256) for u in ["cnn_dailymail", "imdb", "wikipedia"]
    ]
    api_delay = 6.0

    def _make(ds: str, user: str, rounds: int, max_tok: int, method: str, seed: int, needs=(), reuse=None, tag=""):
        slug = user.replace("/", "__")
        return UnitSpec(
            backbone="qwen2_7b",
            dataset=ds,
            user_id=user,
            method=method,
            seed=seed,
            max_rounds=rounds,
            max_new_tokens=max_tok,
            offline_mock_sim=True,
            sim_model="offline_mock",
            protocol="legacy",
            reuse_profile_from=reuse,
            output_dir=str((work_root / ds / method / f"seed_{seed}" / "users" / slug).resolve()),
            simulated_api_delay_sec=0.0 if method in ("base", "online_icl", "teacher_sft") else api_delay,
            needs=needs,
            eval_limit=0,
            tag=tag,
        )

    pool1_sdpo = [
        _make(ds, u, r, mt, "pref_sdpo", 42, tag="pool1_pref_sdpo")
        for ds, u, r, mt in cohort_6
    ]
    p1_ids = tuple(x.unit_id for x in pool1_sdpo)

    pool2_sft = [
        _make(
            ds, u, r, mt, "teacher_sft", 42,
            needs=p1_ids,
            reuse=str((work_root / ds / "pref_sdpo" / "seed_42" / "users" / u.replace("/", "__")).resolve()),
            tag="pool2_teacher_sft",
        )
        for ds, u, r, mt in cohort_6
    ]
    p2_ids = tuple(x.unit_id for x in pool2_sft)

    pool3_dpo = [
        _make(ds, u, r, mt, "online_dpo", 42, needs=p2_ids, tag="pool3_online_dpo")
        for ds, u, r, mt in cohort_6
    ]
    p3_ids = tuple(x.unit_id for x in pool3_dpo)

    pool4_grasp = [
        _make(ds, u, r, mt, "grasp_rtv", 42, needs=p3_ids, tag="pool4_grasp_rtv")
        for ds, u, r, mt in cohort_6
    ]
    p4_ids = tuple(x.unit_id for x in pool4_grasp)

    base_units = [_make(ds, u, 0, mt, "base", 42, tag="eval_base") for ds, u, _, mt in cohort_6]
    icl_units = [
        _make(
            ds, u, r, mt, "online_icl", 42,
            needs=p1_ids,
            reuse=str((work_root / ds / "pref_sdpo" / "seed_42" / "users" / u.replace("/", "__")).resolve()),
            tag="eval_online_icl",
        )
        for ds, u, r, mt in cohort_6
    ]
    main_units = base_units + pool1_sdpo + icl_units + pool2_sft + pool3_dpo + pool4_grasp

    buffer_cohort = [("prelude_email", u, 50, 384) for u in email_users] + [
        ("prelude_summ", u, 40, 256) for u in summ_users
    ]
    buffer_units = [
        _make(ds, u, r, mt, method, seed, needs=p4_ids, tag=f"buffer_{method}")
        for method in ("pref_sdpo", "grasp_rtv", "online_dpo")
        for seed in (123, 456)
        for ds, u, r, mt in buffer_cohort
    ]
    return main_units, buffer_units


def execute(workload: str) -> None:
    folder = home()
    if folder is None:
        raise RuntimeError("Launch m0g_qual via pref_sdpo.gpu_submit")
    job = folder.name
    meta = read(ROOT / f"{job}.json")
    info = read(folder / "config.json")
    if (
        meta["source"] != source_digest()
        or meta["workload"] != workload
        or meta["inputs"] != inputs(workload)
        or info["config"] != config(_profile_for(workload))
    ):
        raise ValueError("M0g qualification input mismatch")

    work_root = folder / f"m0g_{workload}"
    drill_dir = work_root / "_drill"
    drill_marker = drill_dir / "drill.json"
    if not drill_marker.exists():
        code = subprocess.call(
            BASE + ["pref_sdpo.m0g_qual", "drill", "--workload", workload, "--folder", str(drill_dir)]
        )
        if code != PAUSE:
            raise RuntimeError(f"Expected checkpoint drill PAUSE (75), got {code}")
        state = read(drill_dir / "checkpoints/resume_state.json")
        if int(state.get("last_completed_round", -1)) != 3:
            raise RuntimeError("Checkpoint drill did not save round 3")
        write(drill_marker, {"round": 3, "code": code})

    phase_log = work_root / "method_phases.jsonl"
    if workload == "qwen2_hs2":
        main_units, buffer_units = _hs2_pools(work_root, phase_log)
        cfg = EngineConfig(
            backbone="qwen2_7b",
            num_slots=8,
            max_tokens_per_microbatch=3072,
            max_seqs_per_microbatch=8,
            anchor_cache_dir=str(ROOT / "m0g_anchor_cache"),
            anchor_warm_count=384,
            anchor_warm_batch_size=96,
            eval_mode="full",
            eval_batch_size=128,
            rm_batch_size=64,
            preload_embedder=True,
            flush_eval_on_tag_end=False,
            flush_eval_tags=("pool4_grasp_rtv",),
            resume=True,
        )
    else:
        main_units, buffer_units = _prelude_pools(work_root, phase_log)
        cfg = EngineConfig(
            backbone="qwen2_7b",
            num_slots=6,
            max_tokens_per_microbatch=3072,
            max_seqs_per_microbatch=8,
            anchor_cache_dir=str(ROOT / "m0g_anchor_cache"),
            anchor_warm_count=384,
            anchor_warm_batch_size=96,
            eval_mode="gen_only",
            eval_batch_size=48,
            preload_embedder=True,
            flush_eval_on_tag_end=True,
            resume=True,
        )

    run_resident_queue(main_units + buffer_units, cfg, phase_log_path=phase_log)


def accept(workload: str, job_id: int) -> None:
    job = str(job_id)
    meta = read(ROOT / f"{job}.json")
    info = read(ROOT / job / "config.json")
    report = read(ROOT / job / "summary.json")
    if (
        info["job_id"] != job
        or info["config"] != config(_profile_for(workload))
        or info.get("qualification_for") != workload
        or info["source"] != meta["source"]
        or meta["source"] != source_digest()
        or meta["inputs"] != inputs(workload)
    ):
        raise ValueError("M0g qualification identity or workload mismatch")
    if not qualifies(report):
        raise ValueError(f"M0g resource qualification failed: {report}")
    work_root = ROOT / job / f"m0g_{workload}"
    if read(work_root / "_drill/drill.json") != {"round": 3, "code": 75}:
        raise ValueError("Missing checkpoint drill evidence")

    # Verify completed units in main pools have expected artifacts & zero health faults
    methods = ("base", "pref_sdpo", "online_icl", "teacher_sft", "online_dpo", "grasp_rtv")
    if workload == "qwen2_hs2":
        for method in methods:
            sample_eval = work_root / "hs2_creative" / method / "seed_42" / "eval_summary.json"
            if not sample_eval.is_file():
                raise ValueError(f"Missing evaluation summary: {sample_eval}")
    else:
        for method in methods:
            sample_gen = work_root / "prelude_email" / method / "seed_42" / "users/ccby/eval_generations.jsonl"
            if not sample_gen.is_file():
                raise ValueError(f"Missing PRELUDE generations: {sample_gen}")

    write(
        ROOT / "qualified" / f"{workload}.json",
        {"config": config(workload), "source": source_digest(), "job_id": job},
    )
    print(f"Accepted {workload} qualification from job {job}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="M0g resident batched engine qualification")
    p.add_argument("action", choices=("submit", "execute", "drill", "accept"))
    p.add_argument("--workload", required=True, choices=WORKLOADS)
    p.add_argument("--job-id", type=int)
    p.add_argument("--folder", type=Path)
    args = p.parse_args(argv)
    if args.action == "submit":
        submit(args.workload)
    elif args.action == "execute":
        execute(args.workload)
    elif args.action == "drill":
        if not args.folder:
            p.error("--folder is required for drill")
        _run_drill(args.workload, args.folder)
    else:
        if args.job_id is None:
            p.error("--job-id is required for accept")
        accept(args.workload, args.job_id)


if __name__ == "__main__":
    main()
