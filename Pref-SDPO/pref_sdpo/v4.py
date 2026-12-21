"""Gated M1a development and M1.2 evaluation. Run from the PLLM-TTA root."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from statistics import mean

from pref_sdpo.gpu_guard import home, boundary, progress, require_gpu_guard
from pref_sdpo.m1_gate import (BACKBONE, CACHE, METHODS, OUTPUTS, OUT_ROOT, SIM_MODEL, STREAMS,
                               audit_helpsteer, read_json, read_jsonl, seed42_stop_reasons)
from pref_sdpo.replay import rubric_hash, source_digest
from pref_sdpo.resident_engine import EngineConfig, UnitSpec, run_resident_queue
from pref_sdpo.v4_audit import (DEV, MANIFEST, SEEDS, audit, digest, file_hash, load_dev,
                                optimizer_steps, write_json)

AUDIT = DEV / "baseline_audit/baseline_reuse_audit.json"
ARCHIVE = OUTPUTS / "_archive_m12_v3_pre_internalization" / BACKBONE
M1A = Path("Pref-SDPO/experiment_steps/Stage_M1a_qwen2_7b_internalization")
STAGES = ("smoke", "B", "C", "D", "pilot", "expand")
STREAM_METHODS = ("base", "pref_sdpo", "online_icl", "teacher_sft")
DIRS = dict(D0="D0_aligned", D1="D1_refresh", D2="D2_memory", D3="D3_weighted_jsd",
            D3R="D3R_random_weight", D4="D4_gate", D5="D5_combined")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def passed(child, parent):
    return (mean(child[2:]) >= mean(parent[2:]) + .5 - 1e-9 and
            mean(child) >= mean(parent) - 1e-9 and min(x-y for x, y in zip(child, parent)) >= -1)


def combined_gate(rows):
    require(set(rows) == set(SEEDS), "Incomplete seed pairing")
    delta, gap, teacher, cc = [], [], [], []
    for seed in SEEDS:
        ref, new = rows[seed]
        x, y = ref["pref_sdpo"], new["pref_sdpo"]
        cc.append(y[2] - x[2])
        delta.append(mean(y[2:]) - mean(x[2:]))
        gap.append(mean(new["online_icl"][2:]) - mean(y[2:]))
        teacher.append(mean(new["online_icl"][2:]) - mean(ref["online_icl"][2:]))
    return dict(cc_gain=mean(cc), two_d_gain=mean(delta), improved=sum(d > 0 for d in delta),
                teacher_change=mean(teacher), gap=mean(gap),
                passed=mean(cc) >= 2 and mean(delta) >= 1 and sum(d > 0 for d in delta) >= 2
                and mean(gap) <= 2 and mean(teacher) >= -.5)


def flags(group, choice):
    refresh = group == "D1" or (group != "D0" and choice.get("refresh"))
    weighting = {"D3": "disagreement", "D3R": "shuffled"}.get(group, "uniform")
    if group == "D5" and choice.get("weighted"):
        weighting = "disagreement"
    result = ["--replay_mode", "refresh_current" if refresh else "historical_aligned",
              "--weighting", weighting]
    if group == "D2" or (group not in ("D0", "D1") and choice.get("evidence_guard")):
        result.append("--evidence_guard")
    if group == "D4" or (group == "D5" and choice.get("smooth")):
        result.append("--smooth_gates")
    return result


def root_for(group):
    if group == "official":
        return OUT_ROOT
    if group == "smoke":
        return OUTPUTS / "_smoke_m0/v4" / source_digest()[:12]
    return DEV / DIRS[group]


def unit_path(group, ds, method, seed):
    root = DEV / "base_reference" if method == "base" and group in DIRS else root_for(group)
    return root / ds / method / f"seed_{seed}"


def check_training(folder, method, rounds):
    summary = read_json(folder / "train_summary.json")
    require(summary["rounds_completed"] == (0 if method == "base" else rounds), "Wrong round count")
    for k in ("nan_count", "empty_response_count", "think_leak_count"):
        require(summary[k] == 0, k)
    require(summary.get("sim_parse_failures", 0) <= rounds * .05, "High simulator failure rate")
    if method in ("online_icl", "teacher_sft", "base"):
        require(summary["external_api_calls"] == 0, "Extra API call")
    if method in ("online_icl", "base"):
        return
    steps = optimizer_steps(folder / "checkpoints")
    require(0 < steps == summary["total_optimizer_steps"] == summary["scheduler_steps"]
            and steps + summary["skipped_optimizer_steps"] == rounds * 3, "Optimizer mismatch")
    require(Path(summary["checkpoint_path"]).is_file(), "Missing weights")
    rows = read_jsonl(folder / "interactions.jsonl")
    require([r["round"] for r in rows] == list(range(1, rounds+1)), "Incomplete trajectory")
    if method in ("pref_sdpo", "teacher_sft", "grasp_rtv"):
        for r in rows:
            require(r["teacher_rubric_hash"] == r["active_rubric_hash"] == rubric_hash(r["active_rubric"]),
                    "Teacher mismatch")
    if method in ("pref_sdpo", "teacher_sft"):
        require(summary["final_rubric"].strip(), "Missing final rubric")
        records = read_jsonl(folder / "replay_audit.jsonl")
        require(len(records) == 3 * sum(min(4, i) for i in range(1, rounds+1)), "Missing replay")
        require(all(x["teacher_rubric_hash"] == x["supervision_rubric_hash"] for x in records),
                "Stale replay")
        if method == "teacher_sft":
            src = Path(summary["reused_from"])
            fields = ("query", "active_rubric", "teacher_rollouts")
            require([[x[k] for k in fields] for x in rows] ==
                    [[x[k] for k in fields] for x in read_jsonl(src / "interactions.jsonl")], "SFT mismatch")
            require([(x["key"], x["teacher_rollout_hash"]) for x in records] ==
                    [(x["key"], x["teacher_rollout_hash"]) for x in read_jsonl(src / "replay_audit.jsonl")],
                    "SFT replay mismatch")


def _options_to_kwargs(options):
    replay_mode = "historical_aligned"
    weighting = "uniform"
    evidence_guard = False
    smooth_gates = False
    it = iter(options)
    for tok in it:
        if tok == "--replay_mode":
            replay_mode = next(it)
        elif tok == "--weighting":
            weighting = next(it)
        elif tok == "--evidence_guard":
            evidence_guard = True
        elif tok == "--smooth_gates":
            smooth_gates = True
        else:
            raise ValueError(f"Unsupported V4 option: {tok}")
    return dict(
        replay_mode=replay_mode,
        weighting=weighting,
        evidence_guard=evidence_guard,
        smooth_gates=smooth_gates,
    )


def _count_sim_cache(cache_dir, model):
    count = 0
    for path in Path(cache_dir).glob("*/*.json"):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("model") == model:
                count += 1
        except (OSError, ValueError):
            continue
    return count


def run_training(specs, *, num_slots=8, anchor_warm_count=384):
    if not specs:
        return {}
    require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=specs[0].dataset)
    cfg = EngineConfig(
        backbone=BACKBONE,
        device="cuda:0",
        num_slots=min(8, max(2, int(num_slots))),
        max_tokens_per_microbatch=3072,
        max_seqs_per_microbatch=8,
        anchor_cache_dir=str(OUTPUTS / "_cache/anchor_cache"),
        anchor_warm_count=anchor_warm_count,
        anchor_warm_batch_size=96,
        eval_mode="none",
        preload_embedder=True,
        resume=True,
    )
    return run_resident_queue(specs, cfg)


def _make_unit_spec(group, ds, seed, method, options):
    folder = unit_path(group, ds, method, seed)
    source = unit_path(group, ds, "pref_sdpo", seed)
    smoke, official = group == "smoke", group == "official"
    rounds = 0 if method == "base" else (5 if smoke else 50)
    extra = _options_to_kwargs(options) if method in ("pref_sdpo", "teacher_sft") else {}
    return UnitSpec(
        backbone=BACKBONE,
        dataset=ds,
        method=method,
        seed=seed,
        output_dir=str(folder.resolve()),
        max_rounds=rounds,
        max_new_tokens=256,
        steps_per_round=3,
        save_every=10,
        lr=5e-5,
        offline_mock_sim=smoke,
        sim_model="offline_mock" if smoke else SIM_MODEL,
        cache_dir=None if smoke else str(CACHE.resolve()),
        reuse_profile_from=str(source.resolve()) if method in ("online_icl", "teacher_sft") else None,
        align_reused_profile=True,
        require_valid_feedback=True,
        protocol="v4",
        dev_manifest=None if official else str(MANIFEST.resolve()),
        needs=(f"{group}:{BACKBONE}/{ds}/-/pref_sdpo/seed_{seed}",) if method in ("online_icl", "teacher_sft") else (),
        tag=f"base_s{seed}_{ds}" if method == "base" and group in DIRS else f"{group}_s{seed}_{ds}",
        unit_id_prefix="base" if method == "base" and group in DIRS else group,
        **extra,
    )


def _unit_marker(group, ds, method, seed, spec):
    official = group == "official"
    info = dict(
        code=source_digest(),
        unit=asdict(spec),
        data=file_hash(Path("data/helpsteer2/helpsteer2_val_queries.json") if official else MANIFEST),
        train=file_hash(Path("data/helpsteer2/helpsteer2_train_queries.json")),
    )
    if method in ("online_icl", "teacher_sft"):
        source = unit_path(group, ds, "pref_sdpo", seed)
        info["source"] = {
            p: file_hash(source / p)
            for p in (
                "train_summary.json",
                "interactions.jsonl",
                "compile_history.jsonl",
                "replay_audit.jsonl",
                "teacher_support.jsonl",
            )
        }
    return json.loads(json.dumps(info))


def run_groups_resident(group_specs, *, official=False):
    """Run all training units across (group, seed, options) in one 8-slot resident session."""
    if not group_specs:
        return {}
    smoke = any(g == "smoke" for g, _, _ in group_specs)
    audit_info = read_json(AUDIT)
    specs = []
    unit_records = []
    seen_base = set()
    for group, seed, options in group_specs:
        methods = ("pref_sdpo", "online_icl", "teacher_sft") if group == "smoke" else (
            METHODS if official else STREAM_METHODS
        )
        streams = STREAMS[:1] if group == "smoke" else STREAMS
        for ds in streams:
            for method in methods:
                folder = unit_path(group, ds, method, seed)
                if method == "base" and group in DIRS:
                    key = (ds, seed)
                    if key in seen_base:
                        continue
                    seen_base.add(key)
                spec = _make_unit_spec(group, ds, seed, method, options)
                folder.mkdir(parents=True, exist_ok=True)
                marker = folder / "v4.json"
                if method not in ("online_icl", "teacher_sft"):
                    spec_marker = _unit_marker(group, ds, method, seed, spec)
                    if marker.exists():
                        require(read_json(marker) == spec_marker, f"Version conflict at {folder}")
                    else:
                        require(not any(folder.iterdir()), f"Unversioned data at {folder}")
                        write_json(marker, spec_marker)
                elif not marker.exists():
                    require(not any(folder.iterdir()), f"Unversioned data at {folder}")

                if not (folder / "train_summary.json").exists():
                    if official and method in ("grasp_rtv", "online_dpo") and audit_info["reuse"][method]:
                        old = ARCHIVE / ds / method / f"seed_{seed}"
                        info = audit_info["units"][str(folder.relative_to(OUT_ROOT))]
                        require(file_hash(old / "checkpoints/round_050.pt") == info["weight_sha256"], "Weights changed")
                        for p in ("checkpoints", "interactions.jsonl", "compile_history.jsonl"):
                            (folder / p).symlink_to((old / p).resolve())
                        summary = read_json(old / "train_summary.json")
                        summary.update(
                            reused_training=str(old),
                            total_optimizer_steps=info["steps"],
                            skipped_optimizer_steps=150 - info["steps"],
                            scheduler_steps=info["steps"],
                            planned_optimizer_steps=150,
                        )
                        write_json(folder / "train_summary.json", summary)
                    else:
                        specs.append(spec)
                unit_records.append((group, ds, seed, method, folder, spec))

    # Avoid unit_id collisions across simultaneous D-groups by ensuring unique reuse IDs via output_dir
    if specs:
        run_training(specs, num_slots=2 if smoke else 8, anchor_warm_count=16 if smoke else 384)

    for group, ds, seed, method, folder, spec in unit_records:
        rounds = 5 if group == "smoke" else 50
        if method in ("online_icl", "teacher_sft"):
            marker = folder / "v4.json"
            spec_marker = _unit_marker(group, ds, method, seed, spec)
            if marker.exists():
                require(read_json(marker) == spec_marker, f"Version conflict at {folder}")
            else:
                write_json(marker, spec_marker)
        check_training(folder, method, rounds)
        if group != "smoke" and method == "pref_sdpo" and not (folder / "internalization.json").exists():
            from pref_sdpo.v4_audit import adapter_diagnostics

            adapter_diagnostics(folder)

    # Batch all stream evaluations in one co-resident (Qwen2-7B + ArmoRM) session
    # so VRAM stays above the 24,576 MiB guard floor with zero inter-stream teardown.
    from pref_sdpo.v4_gpu import evaluate_streams

    stream_tasks = []
    pending_verify = []
    for group, seed, _ in group_specs:
        methods = ("pref_sdpo", "online_icl", "teacher_sft") if group == "smoke" else (
            METHODS if official else STREAM_METHODS
        )
        streams = STREAMS[:1] if group == "smoke" else STREAMS
        for ds in streams:
            tasks, diag_ctx = _prepare_eval_units(group, ds, seed, methods)
            stream_tasks.append((tasks, ds, seed))
            if group in DIRS:
                pending_verify.append((group, ds, seed, methods, diag_ctx))
    evaluate_streams(stream_tasks, official=official)

    for group, ds, seed, methods, diag_ctx in pending_verify:
        source, target, items = diag_ctx
        for method in methods:
            verify_dev(unit_path(group, ds, method, seed), ds, method)
        for entry in items:
            folder = source / "diagnostics" / str(entry["round"])
            student, teacher = [read_json(folder / m / "eval_summary.json")["metrics"]["armorm_if_100"]
                                for m in ("pref_sdpo", "online_icl")]
            entry.update(dev_student=student, dev_teacher=teacher, dev_gap=student-teacher)
        write_json(target, items)

    out = {}
    for group, seed, _ in group_specs:
        if group in DIRS:
            out[(group, seed)] = {
                m: [verify_dev(unit_path(group, ds, m, seed), ds, m) for ds in STREAMS]
                for m in STREAM_METHODS
            }
    return out


def _prepare_eval_units(group, ds, seed, methods):
    source = unit_path(group, ds, "pref_sdpo", seed)
    tasks = [(unit_path(group, ds, m, seed), 16 if group == "smoke" else 0) for m in methods]
    target, items = None, []
    if group in DIRS:
        icl = unit_path(group, ds, "online_icl", seed)
        rows = read_jsonl(source / "interactions.jsonl")
        target = source / "internalization.json"
        items = read_json(target)
        for entry in items:
            step = entry["round"]
            for method, origin in (("pref_sdpo", source), ("online_icl", icl)):
                folder = source / "diagnostics" / str(step) / method
                summary = read_json(origin / "train_summary.json")
                summary["final_rubric"] = rows[step-1]["active_rubric"]
                if method == "pref_sdpo":
                    summary["checkpoint_path"] = str(source / f"checkpoints/round_{step:03d}.pt")
                write_json(folder / "train_summary.json", summary)
                tasks.append((folder, 16))
    return tasks, (source, target, items)


def evaluate_units(group, ds, seed, methods):
    from pref_sdpo.v4_gpu import evaluate_stream
    tasks, diag_ctx = _prepare_eval_units(group, ds, seed, methods)
    evaluate_stream(tasks, ds, seed, official=group == "official")
    if group in DIRS:
        source, target, items = diag_ctx
        for method in methods:
            verify_dev(unit_path(group, ds, method, seed), ds, method)
        for entry in items:
            folder = source / "diagnostics" / str(entry["round"])
            student, teacher = [read_json(folder / m / "eval_summary.json")["metrics"]["armorm_if_100"]
                                for m in ("pref_sdpo", "online_icl")]
            entry.update(dev_student=student, dev_teacher=teacher, dev_gap=student-teacher)
        write_json(target, items)


def verify_dev(folder, ds, method):
    result = read_json(folder / "eval_summary.json")
    rows = read_jsonl(folder / "eval_generations.jsonl")
    expected = load_dev(MANIFEST, ds)
    require(result["num_eval"] == len(rows) == 200 and result["method"] == method
            and result["dataset"] == ds and result["uses_memory_prompt"] == (method == "online_icl"),
            "Invalid development evaluation")
    require([(r["id"], r["query"]) for r in rows] == [(r["id"], r["query"]) for r in expected],
            "Wrong development split")
    require(all(method == "online_icl" or r["eval_prompt"] == r["query"] for r in rows),
            "Empty reply or leaked prompt")
    empty_ids = [r["id"] for r in rows if not r["response"].strip()]
    if empty_ids:
        if method == "teacher_sft":
            print(f"[verify_dev][warning] {folder} empty replies ({len(empty_ids)}): {empty_ids}",
                  file=sys.stderr, flush=True)
        else:
            raise RuntimeError("Empty reply or leaked prompt")
    metrics = result["metrics"]
    require(not metrics["think_leak_count"] and math.isfinite(metrics["armorm_if_100"]), "Invalid metrics")
    if ds == "hs2_concise" and method == "pref_sdpo":
        require(metrics["eos_stop_rate"] >= .10, "Concise collapse")
    return metrics["armorm_if_100"]


def pair(group, seed, options):
    res = run_groups_resident([(group, seed, options)], official=(group == "official"))
    return res.get((group, seed))


def archive():
    """Move only the approved HS2 units and old table snapshot, once."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in (*STREAMS, "summary_m1"):
        old, dest = OUT_ROOT / name, ARCHIVE / name
        if not dest.exists():
            require(old.is_dir(), f"Missing V3 archive source {name}")
            old.rename(dest)
        elif old.exists() and name in STREAMS:
            require(all((p.parent / "v4.json").exists() for p in old.glob("*/*/train_summary.json")),
                    f"Unexpected archive conflict {old}")


def official(stage, choice):
    conclusion = (M1A / "03_conclusion.md").read_text()
    require(read_json(stage_result("D"))["version"] in conclusion, "M1a conclusion required")
    if stage == "pilot":
        archive()
    result = {}
    seeds = (42,) if stage == "pilot" else (123, 456)
    run_groups_resident([( "official", seed, flags("D5", choice) ) for seed in seeds], official=True)
    for seed in seeds:
        check = audit_helpsteer(seed, 50)
        errors = check.issues + check.missing + check.profile_mismatches
        for ds in STREAMS:
            for method in METHODS:
                folder = unit_path("official", ds, method, seed)
                meta = read_json(folder / "eval_gen_meta.json")
                if meta["think_leak_count"] or meta["max_new_tokens"] != 256:
                    errors.append(f"Eval budget or leak {ds}/{method}")
        if len(check.scores) != 24:
            errors.append("Incomplete pilot")
        if seed == 42:
            errors.extend(seed42_stop_reasons(check.scores))
        write_json(DEV / f"analysis/formal_{seed}.json", dict(errors=errors, report=check.report()))
        require(not errors, str(errors))
        result[str(seed)] = check.report()
    if stage == "expand":
        from pref_sdpo.summarize_table1 import summarize_directory
        from pref_sdpo.v4_report import formal_metrics
        formal_metrics(OUT_ROOT, DEV)
        summarize_directory(OUT_ROOT, OUT_ROOT / "summary_m1")
    return result


def stage_result(stage):
    return DEV / "analysis" / f"{stage}.json"


def prerequisite(stage, version):
    if stage == "smoke":
        return {}
    previous = read_json(stage_result(STAGES[STAGES.index(stage)-1]))
    require(previous["version"] == version and previous["passed"], "Stage blocked by predecessor")
    return previous["choice"]


def run_stage(stage):
    report = read_json(AUDIT)
    require(report["manifest"] == read_json(MANIFEST)["sha256"] and len(report["units"]) == 36
            and report["reuse"]["base"], "Incomplete baseline audit")
    version = digest([source_digest(), file_hash(MANIFEST), file_hash(AUDIT),
                      file_hash(M1A / "01_instruction.md")])
    choice = prerequisite(stage, version)
    if stage_result(stage).exists():
        old = read_json(stage_result(stage))
        require(old["version"] == version and old["passed"], "Stage is locked or failed")
        return
    require(home() and os.getenv("PREF_SDPO_GPU_LOCK"), "Use gpu_guard run")
    if stage != "smoke":
        # Count only simulator model (OpenAI) entries against the 28,000 M1 simulator budget.
        budget = read_json(DEV / "manifests/budget.json")
        cached = _count_sim_cache(CACHE, SIM_MODEL)
        require(cached + budget["reserve"] + budget["v4_max"] <= 28000 + (
            len(read_jsonl(DEV / "api_attempts.jsonl")) if (DEV / "api_attempts.jsonl").exists() else 0),
            "Insufficient M1 simulator budget")
        require(os.getenv("TPOP2_HTTPS_PROXY") and os.getenv("TPOP2_API_KEY"), "API preflight failed")
        extras = sum(not report["reuse"][m] for m in ("grasp_rtv", "online_dpo"))
        limits = dict(B=1200, C=600, D=1000, pilot=200*(1+extras), expand=400*(1+extras))
        os.environ.update(PREF_V4_LIMIT=str(limits[stage]), PREF_V4_STAGE=stage,
                          PREF_V4_LEDGER=str((DEV / "api_attempts.jsonl").resolve()))
    data = dict(version=version, choice=choice, passed=True)
    if stage == "smoke":
        run_groups_resident([("smoke", 42, flags("D5", dict(refresh=True, smooth=True, weighted=True)))])
    elif stage == "B":
        b1 = run_groups_resident([("D0", 42, flags("D0", choice)), ("D1", 42, flags("D1", choice))])
        base, test = b1[("D0", 42)], b1[("D1", 42)]
        choice["refresh"] = passed(test["pref_sdpo"], base["pref_sdpo"])
        memory = run_groups_resident([("D2", 42, flags("D2", choice))])[("D2", 42)]
        parent_name = "D1" if choice["refresh"] else "D0"
        parent = test if choice["refresh"] else base
        choice["memory_gain"] = passed(memory["pref_sdpo"], parent["pref_sdpo"])
        choice["evidence_guard"] = choice["memory_gain"]
        if choice["evidence_guard"]:
            parent_name, parent = "D2", memory
        choice["extra"] = (
            mean(parent["online_icl"][2:]) - mean(parent["pref_sdpo"][2:]) > 1
            or max(t - s for t, s in zip(parent["online_icl"][2:], parent["pref_sdpo"][2:])) > 1
        )
        data.update(D0=base, D1=test, D2=memory, parent=parent_name)
    elif stage == "C":
        if choice["extra"]:
            b_report = read_json(stage_result("B"))
            parent_name = b_report.get("parent", "D2")
            ref = b_report[parent_name]["pref_sdpo"]
            c_res = run_groups_resident([
                ("D3", 42, flags("D3", choice)),
                ("D3R", 42, flags("D3R", choice)),
                ("D4", 42, flags("D4", choice)),
            ])
            for group in ("D3", "D3R", "D4"):
                data[group] = c_res[(group, 42)]
            new = data["D3"]["pref_sdpo"]
            choice["weighted"] = passed(new, ref) and mean(new[2:]) > mean(data["D3R"]["pref_sdpo"][2:])
            choice["smooth"] = passed(data["D4"]["pref_sdpo"], ref)
        else:
            data["skipped"] = True
    elif stage == "D":
        d_batch = [("D0", s, flags("D0", choice)) for s in SEEDS if s != 42]
        same = next((k for k in ("D1", "D2", "D3", "D4") if flags(k, choice) == flags("D5", choice)), None)
        d5_opts = flags("D5", choice)
        for s in SEEDS:
            if s == 42 and same:
                continue
            d_batch.append(("D5", s, d5_opts))
        d_res = run_groups_resident(d_batch) if d_batch else {}
        rows = {}
        for seed in SEEDS:
            base = read_json(stage_result("B"))["D0"] if seed == 42 else d_res[("D0", seed)]
            if seed == 42 and same:
                final = read_json(stage_result("B" if same in ("D1", "D2") else "C"))[same]
                data["seed42_source"] = same
            else:
                final = d_res[("D5", seed)]
            rows[seed] = (base, final)
        data.update(rows=rows, **combined_gate(rows))
    else:
        data.update(reports=official(stage, choice))
    if stage == "D":
        from pref_sdpo.v4_report import conclusion
        conclusion(data, DEV, M1A, DIRS)
    write_json(stage_result(stage), data)
    print(json.dumps(data, ensure_ascii=False), flush=True)
    require(data["passed"], f"No-Go {stage}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("audit", *STAGES))
    p.add_argument("--worker", type=int, choices=range(len(STREAMS)))
    p.add_argument("--group", choices=(*DIRS, "smoke", "official"))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--options")
    p.add_argument("--evaluate", action="store_true")
    args = p.parse_args()
    if args.stage == "audit":
        audit()
        return
    require(os.environ.get("SLURM_JOB_ID"), "GPU work requires a Slurm allocation")
    require(args.stage in STAGES, "Choose a stage")
    with (DEV / "stage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            log = M1A / "02_log.md" if args.stage not in ("pilot", "expand") else (
                M1A.parent / "Stage_M1_qwen2_7b_main/02_log.md")
            def note(message):
                with log.open("a") as f:
                    print(f"\n- {time.strftime('%Y-%m-%dT%H:%M:%S%z')} V4 {args.stage} Slurm "
                          f"{os.environ['SLURM_JOB_ID']} {message}", file=f)
            note(f"开始，版本 {source_digest()}，环境 {sys.executable}，产物 {DEV}")
            start = time.monotonic()
            try:
                run_stage(args.stage)
            except BaseException as error:
                note(f"中止，异常 {type(error).__name__}，详见作业日志")
                raise
            note(f"结束，耗时 {time.monotonic()-start:.1f} 秒，结果 {stage_result(args.stage)}")


if __name__ == "__main__":
    main()
