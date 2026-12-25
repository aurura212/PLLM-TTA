"""Stage M1d: Dynamic student trajectory ablation (OnlineCached F & OnlineFresh G vs reused B & E)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time

from pref_sdpo import gpu_guard as guard
from pref_sdpo import guard_checkpoint as checkpoint
from pref_sdpo import m1b, m1c
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.replay import fingerprint, source_digest
from pref_sdpo.templates import BACKBONE_REGISTRY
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

ROOT = DEV.parent / "_m1d_dynamic_student"
M1B_RUNS = m1b.ROOT / "resume_121996"
M1C_RUNS = m1c.ROOT / "runs"
DOC = Path("Pref-SDPO/experiment_steps/Stage_M1d_dynamic_student")
QUAL = "qwen2_hs2_m1d_qual"
PROD = "qwen2_hs2_m1d"
CMD = (sys.executable, "-B", "-m", "pref_sdpo.m1d")

# New dynamic arms F and G; B (Teacher) and E (Mixed50JSD_TeacherKL) are reused read-only.
NEW_ARMS = {
    "OnlineCached": dict(
        dynamic_student_mode="online_cached",
        teacher_support_weight=0.5,
        task_kl_scope="teacher_only",
    ),
    "OnlineFresh": dict(
        dynamic_student_mode="online_fresh",
        teacher_support_weight=0.5,
        task_kl_scope="teacher_only",
    ),
}
ALL_ARMS = ("Teacher", "Mixed50JSD_TeacherKL", "OnlineCached", "OnlineFresh")
QUAL_BUDGET_HOURS = 1.0
PROD_BUDGET_HOURS = 8.0


@dataclass
class DynamicStudent(UnitSpec):
    fixed_arm: str = ""
    dynamic_student_mode: str = ""
    producer_digest: str = ""


def _text_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _expected_usages(rounds: int) -> int:
    return 3 * sum(min(4, i) for i in range(1, rounds + 1))


def units(root: Path, rounds: int = 50, *, save_every: int = 10, seeds=SEEDS) -> list[DynamicStudent]:
    return [
        DynamicStudent(
            backbone=BACKBONE,
            dataset=ds,
            method="pref_sdpo",
            seed=seed,
            output_dir=str((root / arm / ds / str(seed)).resolve()),
            fixed_arm=arm,
            dynamic_student_mode=cfg["dynamic_student_mode"],
            producer_digest=m1b.producer(seed),
            reuse_profile_from=str(m1b.source(ds, seed).resolve()),
            teacher_support_weight=cfg["teacher_support_weight"],
            task_kl_scope=cfg["task_kl_scope"],
            jsd_scale=2.0,
            beta_kl=0.015,
            beta_anc=0.03,
            weighting="uniform",
            save_every=save_every,
            offline_mock_sim=True,
            protocol="v4",
            max_rounds=rounds,
            max_new_tokens=256,
            dev_manifest=str(MANIFEST.resolve()),
            unit_id_prefix=arm,
        )
        for seed in seeds
        for ds in STREAMS
        for arm, cfg in NEW_ARMS.items()
    ]


def verify_train(u: DynamicStudent) -> dict:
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
    require(
        t.get("dynamic_student_mode") == u.dynamic_student_mode,
        f"Dynamic student mode mismatch in {u.unit_id}",
    )
    if n == 50:
        from pref_sdpo.v4 import check_training

        check_training(p, u.method, n)

    src = Path(u.reuse_profile_from)
    rows = read_jsonl(p / "interactions.jsonl")
    src_rows = read_jsonl(src / "interactions.jsonl")
    require(len(rows) == n, f"Missing interaction rows in {u.unit_id}")
    for a, b in zip(rows, src_rows):
        require(
            all(
                a[k] == b[k]
                for k in ("round", "query", "confidence_weight", "active_rubric", "teacher_rollouts")
            ),
            f"Frozen supervision mismatch in {u.unit_id}",
        )
        require(
            len(a["student_rollouts"]) == 1 and bool(a["student_rollouts"][0].strip()),
            f"Invalid interaction student rollout in {u.unit_id}",
        )

    replay = read_jsonl(p / "replay_audit.jsonl")
    expected_replay = [r for r in read_jsonl(src / "replay_audit.jsonl") if r["round"] <= n]
    require(replay == expected_replay, f"Replay drift in {u.unit_id}")

    step_rows = read_jsonl(p / "step_metrics.jsonl")
    require(len(step_rows) == 3 * n, f"Step count mismatch in {u.unit_id}")
    for r in step_rows:
        require("loss_kl_student" in r, f"Missing loss_kl_student field in {u.unit_id}")
        require(float(r["loss_kl_student"]) == 0.0, f"Student KL leak in {u.unit_id}")
        for k in ("loss_distill", "loss_kl", "loss_anchor", "gradient_norm"):
            require(k in r and math.isfinite(float(r[k])), f"Non-finite {k} in {u.unit_id}")

    gens = read_jsonl(p / "student_generations.jsonl")
    usages = read_jsonl(p / "student_usage.jsonl")
    exp_usages = _expected_usages(n)
    require(len(usages) == exp_usages, f"Usage count mismatch in {u.unit_id}: {len(usages)} != {exp_usages}")
    exp_gens = n if u.dynamic_student_mode == "online_cached" else exp_usages
    require(len(gens) == exp_gens, f"Generation count mismatch in {u.unit_id}: {len(gens)} != {exp_gens}")

    gen_by_id: dict[str, dict] = {}
    for g in gens:
        gid = g["gen_id"]
        require(gid not in gen_by_id, f"Duplicate gen_id {gid} in {u.unit_id}")
        require(g["unit_id"] == u.unit_id, f"Cross-slot gen_id {gid} in {u.unit_id}")
        txt = g["text"]
        require(isinstance(txt, str) and bool(txt.strip()), f"Empty generation {gid} in {u.unit_id}")
        require(g["response_hash"] == _text_sha256(txt), f"Hash mismatch for {gid} in {u.unit_id}")
        require(int(g["token_count"]) > 0, f"Invalid token_count for {gid} in {u.unit_id}")
        gen_by_id[gid] = g

    seen_used: set[str] = set()
    f_source_to_gid: dict[int, str] = {}
    for u_rec, r_rec in zip(usages, replay):
        require(
            (
                u_rec["round"],
                u_rec["attempt"],
                u_rec["slot"],
                u_rec["source_round"],
                u_rec["optimizer_step"],
                u_rec["replay_key"],
            )
            == (
                r_rec["round"],
                r_rec["attempt"],
                r_rec["slot"],
                r_rec["source_round"],
                r_rec["optimizer_step"],
                r_rec["key"],
            ),
            f"Usage/replay order mismatch in {u.unit_id}",
        )
        gid = u_rec["gen_id"]
        require(gid in gen_by_id, f"Unknown gen_id {gid} in {u.unit_id}")
        g = gen_by_id[gid]
        require(u_rec["response_hash"] == g["response_hash"], f"Usage hash mismatch for {gid}")
        require(int(u_rec["gen_version"]) == int(g["gen_version"]), f"Usage gen_version mismatch for {gid}")
        pre_v = 3 * (u_rec["round"] - 1) + u_rec["attempt"]
        require(int(u_rec["pre_update_version"]) == pre_v, f"pre_update_version mismatch in {u.unit_id}")
        lag = pre_v - int(u_rec["gen_version"])
        require(int(u_rec["policy_lag_steps"]) == lag, f"Lag mismatch in {u.unit_id}")
        already_used = gid in seen_used
        require(bool(u_rec["reused"]) == already_used, f"reused flag mismatch for {gid}")
        seen_used.add(gid)

        sr = int(u_rec["source_round"])
        if u.dynamic_student_mode == "online_cached":
            require(int(u_rec["gen_version"]) == 3 * (sr - 1), f"F gen_version mismatch in {u.unit_id}")
            if sr in f_source_to_gid:
                require(f_source_to_gid[sr] == gid, f"F changed gen_id for source_round={sr}")
            else:
                f_source_to_gid[sr] = gid
        else:
            require(not already_used, f"G reused gen_id {gid} in {u.unit_id}")
            require(int(u_rec["gen_version"]) == pre_v and lag == 0, f"G lag != 0 in {u.unit_id}")

        # Interactions row must match the first generated current-round answer
        if u_rec["attempt"] == 0 and u_rec["slot"] == 0:
            inter_txt = rows[u_rec["round"] - 1]["student_rollouts"][0]
            require(
                inter_txt == g["text"],
                f"Interaction rollout differs from attempt=0 gen in {u.unit_id} R{u_rec['round']}",
            )

    require(seen_used == set(gen_by_id), f"Untraceable gen_ids in {u.unit_id}")
    return t


def _baseline_summary_means(scores: dict[tuple[str, int, str], float], arm: str) -> tuple[float, float]:
    twod_vals = []
    four_vals = []
    for seed in SEEDS:
        row = [scores[arm, seed, ds] for ds in STREAMS]
        twod_vals.append(mean(row[2:]))
        four_vals.append(mean(row))
    return mean(twod_vals), mean(four_vals)


def audit() -> dict:
    m1c_audit = m1c.audit()
    m1c_audit_path = m1c.ROOT / "audit.json"
    if m1c_audit_path.exists():
        require(read_json(m1c_audit_path) == m1c_audit, "M1c audit drift")

    b_specs = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm == "Teacher"]
    e_specs = [u for u in m1c.units(M1C_RUNS, 50) if u.fixed_arm == "Mixed50JSD_TeacherKL"]
    require(len(b_specs) == 12 and len(e_specs) == 12, "Incomplete B/E baseline specs")

    reused_evals: dict[str, float] = {}
    score_map: dict[tuple[str, int, str], float] = {}
    for u in b_specs:
        p = Path(u.output_dir)
        ev = read_json(p / "eval_summary.json")["metrics"]
        require(u.unit_id in m1c_audit["reused_baselines"], f"Missing B baseline in m1c audit: {u.unit_id}")
        require(ev["armorm_if_100"] == m1c_audit["reused_baselines"][u.unit_id], f"B eval drift {u.unit_id}")
        require(math.isfinite(ev["armorm_if_100"]) and not ev["think_leak_count"], f"Invalid B eval {u.unit_id}")
        for r in (10, 20, 30, 40):
            require((p / "curve" / str(r) / "eval_summary.json").is_file(), f"Missing B curve {r} for {u.unit_id}")
        reused_evals[u.unit_id] = ev["armorm_if_100"]
        score_map[("Teacher", u.seed, u.dataset)] = ev["armorm_if_100"]

    for u in e_specs:
        m1c.verify_train(u)
        p = Path(u.output_dir)
        ev = read_json(p / "eval_summary.json")["metrics"]
        require(math.isfinite(ev["armorm_if_100"]) and not ev["think_leak_count"], f"Invalid E eval {u.unit_id}")
        for r in (10, 20, 30, 40):
            require((p / "curve" / str(r) / "eval_summary.json").is_file(), f"Missing E curve {r} for {u.unit_id}")
        reused_evals[u.unit_id] = ev["armorm_if_100"]
        score_map[("Mixed50JSD_TeacherKL", u.seed, u.dataset)] = ev["armorm_if_100"]

    b_2d, b_4m = _baseline_summary_means(score_map, "Teacher")
    e_2d, e_4m = _baseline_summary_means(score_map, "Mixed50JSD_TeacherKL")
    require(
        round(b_2d, 2) == 65.95 and round(b_4m, 2) == 67.92,
        f"Unexpected B baseline means: 2D={b_2d:.4f}, 4Mean={b_4m:.4f}",
    )
    require(
        round(e_2d, 2) == 66.86 and round(e_4m, 2) == 69.67,
        f"Unexpected E baseline means: 2D={e_2d:.4f}, 4Mean={e_4m:.4f}",
    )

    locked_files = {
        str(MANIFEST): guard.sha(MANIFEST),
        str(m1b.ROOT / m1b.AUDIT_FILE): guard.sha(m1b.ROOT / m1b.AUDIT_FILE),
        str(m1b.ROOT / "report.json"): guard.sha(m1b.ROOT / "report.json"),
        str(m1c.ROOT / "audit.json"): guard.sha(m1c.ROOT / "audit.json"),
        str(m1c.ROOT / "report.json"): guard.sha(m1c.ROOT / "report.json"),
    }
    return dict(
        m1c_audit=m1c_audit,
        locked_files=locked_files,
        new_arms=NEW_ARMS,
        reused_baselines=reused_evals,
        baseline_means={
            "Teacher": {"2D": round(b_2d, 6), "4Mean": round(b_4m, 6)},
            "Mixed50JSD_TeacherKL": {"2D": round(e_2d, 6), "4Mean": round(e_4m, 6)},
        },
        decode_config={
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 256,
            "eval_batch_size": 200,
            "rm_batch_size": 64,
        },
        budget={
            "qual_gpu_hours": QUAL_BUDGET_HOURS,
            "prod_gpu_hours": PROD_BUDGET_HOURS,
            "api_calls": 0,
        },
        unit_manifest=[
            {
                "unit_id": u.unit_id,
                "arm": u.fixed_arm,
                "dataset": u.dataset,
                "seed": u.seed,
                "dynamic_student_mode": u.dynamic_student_mode,
                "teacher_support_weight": u.teacher_support_weight,
                "task_kl_scope": u.task_kl_scope,
                "max_rounds": u.max_rounds,
            }
            for u in units(ROOT / "runs", 50)
        ],
        protocol=guard.sha(DOC / "01_instruction.md"),
    )


def evaluations(specs: list[DynamicStudent], qual: bool, run: bool = True) -> tuple[dict, list[dict]]:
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


def _token_multiset_f1(tokens_a: list[int], tokens_b: list[int]) -> float:
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    ca, cb = Counter(tokens_a), Counter(tokens_b)
    overlap = sum((ca & cb).values())
    return (2.0 * overlap) / (len(tokens_a) + len(tokens_b))


def _load_diag_tokenizer():
    from transformers import PreTrainedTokenizerFast

    root = Path(BACKBONE_REGISTRY[BACKBONE]["model_path"])
    return PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"))


def _trajectory_diagnostics(specs: list[DynamicStudent]) -> dict:
    tokenizer = _load_diag_tokenizer()
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    tok_cache: dict[str, list[int]] = {}

    def _toks(text: str) -> list[int]:
        if text not in tok_cache:
            raw = tokenizer.encode(text, add_special_tokens=False)
            tok_cache[text] = [t for t in raw if t not in special_ids]
        return tok_cache[text]

    by_arm: dict[str, dict] = {}
    for arm in NEW_ARMS:
        agg = {
            kind: {
                "count": 0,
                "lag_sum": 0.0,
                "lag_max": 0,
                "exact_d0_match": 0,
                "f1_sum": 0.0,
                "token_sum": 0.0,
                "char_sum": 0.0,
                "eos_sum": 0,
            }
            for kind in ("current", "history")
        }
        jsd_stu_vals: list[float] = []
        jsd_tea_vals: list[float] = []
        gen_cost = {
            "student_gen_count": 0,
            "student_gen_tokens": 0,
            "student_gen_wall_sec_allocated": 0.0,
            "train_step_wall_sec": 0.0,
            "recomputed_rounds": 0,
            "recomputed_gen_entries": 0,
        }
        for u in [s for s in specs if s.fixed_arm == arm]:
            p = Path(u.output_dir)
            t = read_json(p / "train_summary.json")
            st = t.get("student_gen_stats") or {}
            gen_cost["student_gen_count"] += int(st.get("student_gen_count", 0))
            gen_cost["student_gen_tokens"] += int(st.get("student_gen_tokens", 0))
            gen_cost["student_gen_wall_sec_allocated"] += float(st.get("student_gen_wall_sec", 0.0))
            gen_cost["train_step_wall_sec"] += float(st.get("train_step_wall_sec", 0.0))
            gen_cost["recomputed_rounds"] += int(st.get("recomputed_rounds", 0))
            gen_cost["recomputed_gen_entries"] += int(st.get("recomputed_gen_entries", 0))

            for r in read_jsonl(p / "step_metrics.jsonl"):
                jsd_stu_vals.append(float(r.get("loss_jsd_student", 0.0)))
                jsd_tea_vals.append(float(r.get("loss_jsd_teacher", 0.0)))

            d0_rows = {
                int(r["round"]): r["student_rollouts"][0]
                for r in read_jsonl(Path(u.reuse_profile_from) / "interactions.jsonl")
            }
            gen_by_id = {g["gen_id"]: g for g in read_jsonl(p / "student_generations.jsonl")}
            for rec in read_jsonl(p / "student_usage.jsonl"):
                bucket = agg["current" if int(rec["slot"]) == 0 else "history"]
                g = gen_by_id[rec["gen_id"]]
                txt = g["text"]
                d0_txt = d0_rows[int(rec["source_round"])]
                bucket["count"] += 1
                lag = int(rec["policy_lag_steps"])
                bucket["lag_sum"] += lag
                bucket["lag_max"] = max(bucket["lag_max"], lag)
                if txt == d0_txt:
                    bucket["exact_d0_match"] += 1
                bucket["f1_sum"] += _token_multiset_f1(_toks(txt), _toks(d0_txt))
                bucket["token_sum"] += int(g["token_count"])
                bucket["char_sum"] += len(txt)
                bucket["eos_sum"] += int(bool(g["eos_hit"]))

        def _summarize(b: dict) -> dict:
            n = max(1, b["count"])
            return {
                "count": b["count"],
                "mean_lag_steps": b["lag_sum"] / n,
                "max_lag_steps": b["lag_max"],
                "exact_match_d0_rate": b["exact_d0_match"] / n,
                "token_f1_d0_mean": b["f1_sum"] / n,
                "mean_tokens": b["token_sum"] / n,
                "mean_chars": b["char_sum"] / n,
                "eos_stop_rate": b["eos_sum"] / n,
                "truncation_rate": 1.0 - (b["eos_sum"] / n),
            }

        by_arm[arm] = {
            "current": _summarize(agg["current"]),
            "history": _summarize(agg["history"]),
            "mean_loss_jsd_student": mean(jsd_stu_vals) if jsd_stu_vals else 0.0,
            "mean_loss_jsd_teacher": mean(jsd_tea_vals) if jsd_tea_vals else 0.0,
            "cost": gen_cost,
        }
    return by_arm


def _length_sensitivity(all_specs_by_arm: dict[str, list]) -> dict:
    """Summarize R50 mean_chars and truncation_rate per arm and stream."""
    out = {}
    for arm, specs in all_specs_by_arm.items():
        per_stream = {}
        for ds in STREAMS:
            chars = []
            trunc = []
            for u in [s for s in specs if s.dataset == ds]:
                p = Path(u.output_dir)
                rows = read_jsonl(p / "eval_generations.jsonl")
                metrics = read_json(p / "eval_summary.json")["metrics"]
                chars.append(mean(len(r["response"]) for r in rows))
                trunc.append(1.0 - float(metrics["eos_stop_rate"]))
            per_stream[ds] = {
                "mean_chars": mean(chars),
                "truncation_rate": mean(trunc),
            }
        out[arm] = per_stream
    return out


def _contrast_summary(expr_fn) -> dict:
    rows = []
    for seed in SEEDS:
        row = [expr_fn(seed, s) for s in STREAMS]
        rows.append(row + [mean(row[2:]), mean(row)])
    avg = list(map(mean, zip(*rows)))
    sd = list(map(stdev, zip(*rows)))
    pos_2d = sum(r[4] > 0 for r in rows)
    pos_4m = sum(r[5] > 0 for r in rows)
    return dict(
        seeds={str(seed): row for seed, row in zip(SEEDS, rows)},
        mean=avg,
        std=sd,
        positive_2d_seeds=pos_2d,
        positive_4mean_seeds=pos_4m,
    )


def _supports_incremental(c: dict) -> bool:
    return (
        c["mean"][4] >= 0.50
        and c["positive_2d_seeds"] >= 2
        and c["mean"][5] >= 0.0
        and min(c["mean"][:4]) >= -1.0
    )


def _supports_vs_b(c: dict) -> bool:
    return (
        c["mean"][4] >= 1.00
        and c["positive_2d_seeds"] >= 2
        and c["mean"][5] >= 0.0
        and min(c["mean"][:4]) >= -1.0
    )


def report() -> dict:
    specs = units(ROOT / "runs", 50)
    new_results, curve_exceptions = evaluations(specs, False, False)
    b_specs = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm == "Teacher"]
    e_specs = [u for u in m1c.units(M1C_RUNS, 50) if u.fixed_arm == "Mixed50JSD_TeacherKL"]

    all_metrics: dict[str, dict] = {}
    curves: dict[str, dict] = {}
    scores: dict[tuple[str, int, str], float] = {}

    for u in b_specs:
        p = Path(u.output_dir)
        m1b.verify_train(u)
        m = {
            "50": read_json(p / "eval_summary.json")["metrics"],
            **{str(n): read_json(p / "curve" / str(n) / "eval_summary.json")["metrics"] for n in (10, 20, 30, 40)},
        }
        all_metrics[u.unit_id] = m
        curves[u.unit_id] = m1b.learning_curve(p, u.dataset, m)
        scores[(u.fixed_arm, u.seed, u.dataset)] = m["50"]["armorm_if_100"]

    for u in e_specs:
        p = Path(u.output_dir)
        m1c.verify_train(u)
        m = {
            "50": read_json(p / "eval_summary.json")["metrics"],
            **{str(n): read_json(p / "curve" / str(n) / "eval_summary.json")["metrics"] for n in (10, 20, 30, 40)},
        }
        all_metrics[u.unit_id] = m
        curves[u.unit_id] = m1b.learning_curve(p, u.dataset, m)
        scores[(u.fixed_arm, u.seed, u.dataset)] = m["50"]["armorm_if_100"]

    for u in specs:
        p = Path(u.output_dir)
        m = new_results[u.unit_id]
        all_metrics[u.unit_id] = m
        curves[u.unit_id] = m1b.learning_curve(p, u.dataset, m)
        scores[(u.fixed_arm, u.seed, u.dataset)] = m["50"]["armorm_if_100"]

    table = {arm: _contrast_summary(lambda sd, s, a=arm: scores[a, sd, s]) for arm in ALL_ARMS}
    pairs = [
        ("G-E", "OnlineFresh", "Mixed50JSD_TeacherKL"),
        ("F-E", "OnlineCached", "Mixed50JSD_TeacherKL"),
        ("G-F", "OnlineFresh", "OnlineCached"),
        ("F-B", "OnlineCached", "Teacher"),
        ("G-B", "OnlineFresh", "Teacher"),
        ("E-B", "Mixed50JSD_TeacherKL", "Teacher"),
    ]
    contrasts = {
        name: _contrast_summary(lambda sd, s, l=left, r=right: scores[l, sd, s] - scores[r, sd, s])
        for name, left, right in pairs
    }

    # Exact additivity check: G-E == (G-F) + (F-E) per paired seed & column
    for sd in map(str, SEEDS):
        for i in range(6):
            lhs = contrasts["G-E"]["seeds"][sd][i]
            rhs = contrasts["G-F"]["seeds"][sd][i] + contrasts["F-E"]["seeds"][sd][i]
            require(abs(lhs - rhs) < 1e-9, f"Additivity failure for seed={sd} col={i}")

    decisions = {
        "G-E_incremental": _supports_incremental(contrasts["G-E"]),
        "F-E_incremental": _supports_incremental(contrasts["F-E"]),
        "G-F_incremental": _supports_incremental(contrasts["G-F"]),
        "F-B_overall": _supports_vs_b(contrasts["F-B"]),
        "G-B_overall": _supports_vs_b(contrasts["G-B"]),
        "E-B_overall": _supports_vs_b(contrasts["E-B"]),
    }
    if decisions["G-E_incremental"] and decisions["G-F_incremental"] and decisions["G-B_overall"]:
        recommendation = "recommend_online_fresh"
    elif decisions["F-E_incremental"] and decisions["F-B_overall"] and not decisions["G-F_incremental"]:
        recommendation = "recommend_online_cached"
    elif decisions["G-E_incremental"]:
        recommendation = "total_gain_only_mechanism_pending"
    else:
        recommendation = "retain_fixed_e"
    decisions["m1e_recommendation"] = recommendation

    ledger_path = ROOT / "jobs.json"
    jobs_ledger = read_json(ledger_path) if ledger_path.exists() else {}
    gpu_costs = {}
    for jid, meta in jobs_ledger.items():
        summary_path = guard.ROOT / jid / "summary.json"
        if summary_path.is_file():
            gpu_costs[jid] = dict(meta, summary=guard.read(summary_path))

    arm_curve_means = {}
    for arm, arm_specs in (
        ("Teacher", b_specs),
        ("Mixed50JSD_TeacherKL", e_specs),
        ("OnlineCached", [u for u in specs if u.fixed_arm == "OnlineCached"]),
        ("OnlineFresh", [u for u in specs if u.fixed_arm == "OnlineFresh"]),
    ):
        pts = [curves[u.unit_id]["first50"] for u in arm_specs]
        aucs = [curves[u.unit_id]["auc"] for u in arm_specs]
        arm_curve_means[arm] = {
            "first50_mean": [mean(col) for col in zip(*pts)],
            "auc_mean": mean(aucs),
        }

    out = dict(
        columns=[*STREAMS, "2D", "4Mean"],
        table=table,
        contrasts=contrasts,
        decisions=decisions,
        arm_curve_means=arm_curve_means,
        curves=curves,
        trajectory_diagnostics=_trajectory_diagnostics(specs),
        length_sensitivity=_length_sensitivity(
            {
                "Teacher": b_specs,
                "Mixed50JSD_TeacherKL": e_specs,
                "OnlineCached": [u for u in specs if u.fixed_arm == "OnlineCached"],
                "OnlineFresh": [u for u in specs if u.fixed_arm == "OnlineFresh"],
            }
        ),
        gpu_costs=gpu_costs,
        curve_exceptions=curve_exceptions,
        new_metrics=new_results,
    )
    write_json(ROOT / "report.json", out)
    print(decisions)
    print({k: {"mean": v["mean"], "std": v["std"], "pos_2d": v["positive_2d_seeds"]} for k, v in contrasts.items()})
    return out


def guard_entry(profile: str) -> Path:
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=STREAMS[0])
    folder = guard.home()
    require(
        guard.read(folder / "config.json")["config"] == guard.config(profile),
        "Wrong M1d workload",
    )
    return folder


def fast_audit_check() -> dict:
    """Fast cryptographic verification used inside GPU worker startup (<1s, avoids idle GPU)."""
    locked = read_json(ROOT / "audit.json")
    for path_str, expected_sha in locked["locked_files"].items():
        require(guard.sha(Path(path_str)) == expected_sha, f"Locked file drift: {path_str}")
    require(guard.sha(DOC / "01_instruction.md") == locked["protocol"], "Protocol drift")
    b_specs = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm == "Teacher"]
    e_specs = [u for u in m1c.units(M1C_RUNS, 50) if u.fixed_arm == "Mixed50JSD_TeacherKL"]
    for u in b_specs + e_specs:
        ev = read_json(Path(u.output_dir) / "eval_summary.json")["metrics"]
        require(
            ev["armorm_if_100"] == locked["reused_baselines"][u.unit_id],
            f"Baseline drift in {u.unit_id}",
        )
    return locked


def run_train(specs: list[DynamicStudent], *, stop_after_round: int = 0) -> dict:
    """Run dynamic student training without loading unused Qwen3-Embedding."""
    from pref_sdpo.resident_engine import EngineConfig, run_resident_queue
    from pref_sdpo.v4 import OUTPUTS

    if not specs:
        return {}
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=specs[0].dataset)
    cfg = EngineConfig(
        backbone=BACKBONE,
        device="cuda:0",
        num_slots=min(8, max(2, len(specs))),
        max_tokens_per_microbatch=3072,
        max_seqs_per_microbatch=8,
        anchor_cache_dir=str(OUTPUTS / "_cache/anchor_cache"),
        anchor_warm_count=384,
        anchor_warm_batch_size=96,
        eval_mode="none",
        preload_embedder=False,
        resume=True,
        stop_after_round=stop_after_round,
    )
    return run_resident_queue(specs, cfg)


def worker(qual: bool) -> None:
    folder = guard_entry(QUAL if qual else PROD)
    fast_audit_check()
    if qual:
        # 1) Save+resume drill on 8 slots (seed 42: 4 streams x F/G):
        #    Identical UnitSpecs (max_rounds=5) stop at round 2 via EngineConfig.stop_after_round,
        #    then resume seamlessly from round 2 to round 5.
        drill_specs = units(folder / "test", 5, save_every=5, seeds=(42,))
        run_train(drill_specs, stop_after_round=2)
        for u in drill_specs:
            ckpt_state = read_json(Path(u.output_dir) / "checkpoints/resume_state.json")
            require(ckpt_state["last_completed_round"] == 2, f"Qual save failed for {u.unit_id}")
        run_train(drill_specs)
        eval_res, _ = evaluations(drill_specs, True)
        write_json(folder / "verified.json", {"resume_verified": True, "units": eval_res})
        guard.boundary()
        # 2) Independent load prefixes for >=45 min continuous observation (never reused in prod)
        load = units(folder / "load", 45, save_every=10, seeds=(123, 456, 42))
        run_train(load)
        guard.boundary()
        write_json(folder / "load_eval.json", evaluations(load, True)[0])
        guard.boundary()
        raise RuntimeError("Observation too short")

    specs = units(ROOT / "runs", 50)
    if not all((Path(u.output_dir) / "train_summary.json").exists() for u in specs):
        run_train(specs)
    evaluations(specs, False)
    report()


def accept(job: str) -> dict:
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
    verified = guard.read(path / "verified.json")
    require(
        verified.get("resume_verified") is True
        and len(verified.get("units", {})) == 8
        and (path / "end_observation").exists(),
        "Incomplete qualification drill",
    )
    require(audit() == read_json(ROOT / "audit.json"), "Input drift")
    proof = dict(job_id=job, source=source_digest(), config=guard.config(PROD))
    guard.write(guard.ROOT / "qualified" / f"{PROD}.json", proof)
    print(f"Accepted {PROD} qualification from job {job}")
    return proof


def _total_gpu_hours(jobs: dict) -> float:
    total_sec = 0.0
    for jid in jobs:
        summary_path = guard.ROOT / jid / "summary.json"
        if summary_path.is_file():
            total_sec += float(guard.read(summary_path).get("duration_sec") or 0.0)
    return total_sec / 3600.0


def submit(qual: bool, resume_job: str | None = None) -> str:
    tests = (ROOT / "pytest.log").read_text()
    require(
        " passed" in tests and not any(x in tests for x in (" failed", " skipped", " error in ")),
        "CPU gate",
    )
    require(audit() == read_json(ROOT / "audit.json"), "Input drift")
    profile = QUAL if qual else PROD
    if not qual:
        guard.preflight(guard.config(PROD), strict=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "submit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ledger = ROOT / "jobs.json"
        jobs = read_json(ledger) if ledger.exists() else {}
        if resume_job is not None:
            require(not qual and resume_job.isdecimal(), "Invalid resume job ID")
            folder = guard.ROOT / resume_job
            manifest = guard.read(folder / "resume_manifest.json")
            summary = guard.read(folder / "summary.json")
            require(
                manifest["source"] == source_digest()
                and manifest["config"] == guard.config(PROD)
                and summary["exit_code"] == guard.PAUSE,
                "Incompatible resume manifest",
            )
            for name, digest in manifest["checkpoints"].items():
                ckpt_p = Path(name)
                require(guard.sha(ckpt_p) == digest, f"Checkpoint changed: {name}")
                checkpoint.verify(ckpt_p.parent, guard.read(ckpt_p))
            used_prod = _total_gpu_hours({k: v for k, v in jobs.items() if v["profile"] == PROD})
            remaining = PROD_BUDGET_HOURS - used_prod
            require(remaining > 0.25, f"Insufficient remaining prod budget: {remaining:.2f}h")
            wall_h = min(8, max(1, int(math.floor(remaining))))
            walltime = f"{wall_h:02d}:00:00"
        else:
            count = sum(j["profile"] == profile for j in jobs.values())
            require(count < (2 if qual else 1), "Budget reserved")
            walltime = "01:00:00" if qual else "08:00:00"
        job = submit_job(
            "m1d_" + profile,
            [*CMD, "qualify" if qual else "execute"],
            profile=profile,
            walltime=walltime,
            output=ROOT / "job_%j.log",
            snapshot=snapshot(),
        )
        jobs[job] = dict(
            profile=profile,
            source=source_digest(),
            walltime=walltime,
            resume_of=resume_job,
            submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        write_json(ledger, jobs)
        print(job)
        return job


def main(argv: list[str]) -> None:
    action = argv[0]
    if action == "audit":
        data = audit()
        path = ROOT / "audit.json"
        if path.exists():
            require(read_json(path) == data, "Audit drift")
        else:
            write_json(path, data)
        print("Verified M1d baselines:", len(data["reused_baselines"]), data["baseline_means"])
    elif action == "submit-qual":
        submit(True)
    elif action == "accept":
        require(len(argv) >= 2 and argv[1] == "--job-id", "Usage: accept --job-id <JOB>")
        accept(argv[2])
    elif action == "submit":
        submit(False)
    elif action == "resume":
        require(
            len(argv) >= 3 and argv[1] == "--job-id" and "--submit" in argv[3:],
            "Usage: resume --job-id <JOB> --submit",
        )
        submit(False, resume_job=argv[2])
    elif action == "report":
        report()
    elif action in ("qualify", "execute"):
        q = action == "qualify"
        guard_entry(QUAL if q else PROD)
        schedule(
            [
                Task(
                    f"M1d/{action}/qwen2/hs2/all-seeds/F-G",
                    (*CMD, "qual-worker" if q else "worker"),
                    peak_mib=65000,
                    gpu_ready=True,
                )
            ]
        )
    elif action in ("qual-worker", "worker"):
        worker(action == "qual-worker")
    else:
        raise ValueError(f"Unknown m1d action: {action!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
