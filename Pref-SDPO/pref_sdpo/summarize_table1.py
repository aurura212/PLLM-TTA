"""Aggregate PRELUDE multi-user summaries and 3-seed results, compute clustered / two-stage paired Bootstrap + Holm correction, and export Table 1."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

from pref_sdpo.baselines import PAPER_TABLE1_METHODS, TABLE1_METHODS, uses_memory_prompt

_HS2_EXPECTED_ITEMS = 447
_PRELUDE_EXPECTED_USERS = {
    "prelude_summ": 5,
    "prelude_email": 4,
}
_PRELUDE_EXPECTED_DOCS_PER_USER = {
    "prelude_summ": 40,
    "prelude_email": 50,
}
_EXPECTED_FORMAL_SEEDS = (42, 123, 456)

# Pre-specified Table 1 Holm-Bonferroni comparison family (fixed so appendix/ablation methods never alter Table 1 p_holm).
HOLM_TABLE1_BASELINES = ("teacher_sft", "grasp_rtv", "mirror")


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI and two-sided empirical p-value for mean(vals_a - vals_b)."""
    if len(vals_a) != len(vals_b) or not vals_a:
        return {"mean_diff": None, "ci_95": None, "p_value": None, "n_units": 0, "significant": False}
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    return clustered_paired_bootstrap_ci(diffs, num_boot=num_boot, seed=seed)


def clustered_paired_bootstrap_ci(
    unit_diffs: Sequence[float],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap 95% CI and two-sided empirical p-value over independent paired unit differences."""
    diffs = [float(d) for d in unit_diffs]
    n = len(diffs)
    if n == 0:
        return {"mean_diff": None, "ci_95": None, "p_value": None, "n_units": 0, "significant": False}
    mean_diff = sum(diffs) / n
    if n == 1:
        return {
            "mean_diff": round(mean_diff, 4),
            "ci_95": [round(mean_diff, 4), round(mean_diff, 4)],
            "p_value": 1.0,
            "n_units": 1,
            "significant": False,
        }
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(num_boot))
    lo = boots[int(0.025 * num_boot)]
    hi = boots[int(0.975 * num_boot)]
    pos = sum(1 for b in boots if b >= 0.0)
    neg = sum(1 for b in boots if b <= 0.0)
    p_val = min(1.0, 2.0 * min(pos, neg) / float(num_boot))
    sig = (lo > 0.0) or (hi < 0.0)
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 6),
        "n_units": n,
        "significant": sig,
    }


def prelude_two_stage_bootstrap_ci(
    user_doc_diffs: dict[str, list[float]],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """True two-stage cluster bootstrap (user-level resampling -> within-user document resampling) + per-user doc CIs."""
    users = sorted(u for u, ds in user_doc_diffs.items() if ds)
    n_users = len(users)
    if n_users == 0:
        return {
            "mean_diff": None,
            "ci_95": None,
            "p_value": None,
            "n_users": 0,
            "n_units": 0,
            "significant": None,
            "per_user": {},
        }
    user_means = [sum(user_doc_diffs[u]) / len(user_doc_diffs[u]) for u in users]
    macro_mean = sum(user_means) / n_users
    total_docs = sum(len(user_doc_diffs[u]) for u in users)

    per_user: dict[str, Any] = {}
    for idx, u in enumerate(users):
        per_user[u] = clustered_paired_bootstrap_ci(user_doc_diffs[u], num_boot=num_boot, seed=seed + idx + 1)

    if n_users < 2:
        only_ci = per_user[users[0]]
        return {
            "mean_diff": round(macro_mean, 4),
            "ci_95": only_ci["ci_95"],
            "p_value": only_ci["p_value"],
            "n_users": n_users,
            "n_units": total_docs,
            "significant": only_ci["significant"],
            "per_user": per_user,
        }

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(num_boot):
        sampled_users = [rng.choice(users) for _ in range(n_users)]
        u_vals: list[float] = []
        for u in sampled_users:
            docs = user_doc_diffs[u]
            m = len(docs)
            u_vals.append(sum(rng.choice(docs) for _ in range(m)) / m)
        boots.append(sum(u_vals) / n_users)
    boots.sort()
    lo = boots[int(0.025 * num_boot)]
    hi = boots[int(0.975 * num_boot)]
    pos = sum(1 for b in boots if b >= 0.0)
    neg = sum(1 for b in boots if b <= 0.0)
    p_val = min(1.0, 2.0 * min(pos, neg) / float(num_boot))
    return {
        "mean_diff": round(macro_mean, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 6),
        "n_users": n_users,
        "n_units": total_docs,
        "significant": bool((lo > 0.0) or (hi < 0.0)),
        "per_user": per_user,
    }


def prelude_macro_task_bootstrap_ci(
    ds_user_doc_diffs: dict[str, dict[str, list[float]]],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-stage bootstrap executed separately within each PRELUDE task, then averaged with equal task weights (0.5 / 0.5)."""
    ds_names = sorted(d for d, umap in ds_user_doc_diffs.items() if umap)
    if not ds_names:
        return {
            "mean_diff": None,
            "ci_95": None,
            "p_value": None,
            "n_tasks": 0,
            "n_users": 0,
            "n_units": 0,
            "significant": None,
            "per_task": {},
            "per_user": {},
        }
    if len(ds_names) == 1:
        only_ds = ds_names[0]
        res = prelude_two_stage_bootstrap_ci(ds_user_doc_diffs[only_ds], num_boot=num_boot, seed=seed)
        res["n_tasks"] = 1
        res["per_task"] = {only_ds: {k: v for k, v in res.items() if k != "per_user"}}
        return res

    per_task: dict[str, Any] = {}
    per_user: dict[str, Any] = {}
    task_means: list[float] = []
    total_users = 0
    total_docs = 0
    for t_idx, ds in enumerate(ds_names):
        umap = ds_user_doc_diffs[ds]
        t_res = prelude_two_stage_bootstrap_ci(umap, num_boot=num_boot, seed=seed + (t_idx + 1) * 101)
        per_task[ds] = {k: v for k, v in t_res.items() if k != "per_user"}
        for u, u_ci in t_res["per_user"].items():
            per_user[f"{ds}:{u}"] = u_ci
        task_means.append(
            sum(sum(docs) / len(docs) for docs in umap.values()) / len(umap)
        )
        total_users += len(umap)
        total_docs += sum(len(docs) for docs in umap.values())

    macro_mean = sum(task_means) / len(task_means)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(num_boot):
        rep_tasks: list[float] = []
        for ds in ds_names:
            umap = ds_user_doc_diffs[ds]
            users = sorted(umap)
            sampled_users = [rng.choice(users) for _ in range(len(users))]
            u_vals: list[float] = []
            for u in sampled_users:
                docs = umap[u]
                m = len(docs)
                u_vals.append(sum(rng.choice(docs) for _ in range(m)) / m)
            rep_tasks.append(sum(u_vals) / len(u_vals))
        boots.append(sum(rep_tasks) / len(rep_tasks))
    boots.sort()
    lo = boots[int(0.025 * num_boot)]
    hi = boots[int(0.975 * num_boot)]
    pos = sum(1 for b in boots if b >= 0.0)
    neg = sum(1 for b in boots if b <= 0.0)
    p_val = min(1.0, 2.0 * min(pos, neg) / float(num_boot))
    return {
        "mean_diff": round(macro_mean, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 6),
        "n_tasks": len(ds_names),
        "n_users": total_users,
        "n_units": total_docs,
        "significant": bool((lo > 0.0) or (hi < 0.0)),
        "per_task": per_task,
        "per_user": per_user,
    }


def apply_holm_bonferroni(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    valid = [(k, float(v)) for k, v in p_values.items() if v is not None]
    out: dict[str, float | None] = {k: None for k in p_values}
    if not valid:
        return out
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    running_max = 0.0
    for idx, (key, p_raw) in enumerate(valid):
        adj = min(1.0, (m - idx) * p_raw)
        running_max = max(running_max, adj)
        out[key] = round(running_max, 6)
    return out


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def _fmt_ms(mean: float | None, std: float | None, decimals: int = 1) -> str:
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _load_item_scores_with_audit(eval_dir: Path) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Read per-item scores from eval_item_scores.jsonl and report any duplicate keys."""
    p = eval_dir / "eval_item_scores.jsonl"
    if not p.is_file():
        return {}, []
    out: dict[str, dict[str, float]] = {}
    dups: list[str] = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row.get("user_id") or "")
            qid = str(row.get("id") or "")
            key = f"{uid}::{qid}" if uid else qid
            vals: dict[str, float] = {}
            for k in ("armorm_if_100", "edit_cost", "pref_acc", "jsr_ge4", "jsr_4_3", "quality"):
                if k in row and row[k] is not None:
                    vals[k] = float(row[k])
            if key and vals:
                if key in out:
                    dups.append(key)
                out[key] = vals
    return out, sorted(set(dups))


def _load_item_scores(eval_dir: Path) -> dict[str, dict[str, float]]:
    """Read per-item scores from eval_item_scores.jsonl if present."""
    scores, _ = _load_item_scores_with_audit(eval_dir)
    return scores


def aggregate_prelude_users(root: Path) -> list[Path]:
    """Aggregate per-user PRELUDE eval_summary.json (and eval_item_scores.jsonl) into seed-level files."""
    grouped: dict[Path, list[tuple[Path, dict[str, Any]]]] = {}
    for ev_path in sorted(root.rglob("eval_summary.json")):
        rel_dirs = ev_path.parent.relative_to(root).parts
        if any(part.startswith("eval_") for part in rel_dirs):
            continue
        parts = ev_path.parts
        if len(parts) >= 4 and parts[-3] == "users":
            data = json.loads(ev_path.read_text(encoding="utf-8"))
            if str(data.get("dataset")) in _PRELUDE_EXPECTED_USERS:
                seed_dir = ev_path.parents[2]
                grouped.setdefault(seed_dir, []).append((ev_path.parent, data))

    written: list[Path] = []
    for seed_dir, entries in sorted(grouped.items()):
        items = [it for _, it in entries]
        first = items[0]
        ds = str(first["dataset"])
        expected_n = _PRELUDE_EXPECTED_USERS.get(ds, len(items))

        def _avg_metric(key: str, decimals: int = 4) -> float | None:
            vals = [float(it["metrics"][key]) for it in items if key in it.get("metrics", {}) and it["metrics"][key] is not None]
            if not vals:
                return None
            return round(sum(vals) / len(vals), decimals)

        def _sum_metric(key: str) -> int:
            return sum(int(it.get("metrics", {}).get(key, 0) or 0) for it in items)

        metrics: dict[str, Any] = {
            "eos_stop_rate": _avg_metric("eos_stop_rate", 4),
            "think_leak_count": _sum_metric("think_leak_count"),
            "mean_prompt_tokens": _avg_metric("mean_prompt_tokens", 2),
            "edit_cost": _avg_metric("edit_cost", 2),
            "pref_acc": _avg_metric("pref_acc", 2),
            "sim_api_calls": _sum_metric("sim_api_calls"),
            "judge_api_calls": _sum_metric("judge_api_calls"),
            "external_api_calls": _sum_metric("external_api_calls"),
            "cache_hits": _sum_metric("cache_hits"),
        }
        for key in ("sim_model", "judge_model"):
            vals = [str(it["metrics"][key]) for it in items if it.get("metrics", {}).get(key)]
            if vals:
                metrics[key] = vals[0]

        lat_items = [it["latency"] for it in items if isinstance(it.get("latency"), dict)]
        latency_agg = None
        if lat_items:
            latency_agg = {
                "mean_prompt_tokens": round(
                    sum(float(x.get("mean_prompt_tokens", 0.0)) for x in lat_items) / len(lat_items), 2
                ),
                "ms_per_query": round(
                    sum(float(x.get("ms_per_query", 0.0)) for x in lat_items) / len(lat_items), 2
                ),
            }
            for lk in ("ttft_ms", "decode_tok_per_s", "mean_new_tokens"):
                lvals = [float(x[lk]) for x in lat_items if lk in x and x[lk] is not None]
                if lvals:
                    latency_agg[lk] = round(sum(lvals) / len(lvals), 2)

        merged_items: list[dict[str, Any]] = []
        for u_dir, it in entries:
            u_scores = _load_item_scores(u_dir)
            u_name = str(it.get("user_id") or u_dir.name)
            for key, vals in u_scores.items():
                row = {"id": key.split("::", 1)[-1], "user_id": u_name}
                row.update(vals)
                merged_items.append(row)
        if merged_items:
            (seed_dir / "eval_item_scores.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in merged_items) + "\n",
                encoding="utf-8",
            )

        user_ids = sorted(str(it.get("user_id") or f"u_{i}") for i, it in enumerate(items))
        out_payload = {
            "backbone": first["backbone"],
            "model_family": first.get("model_family"),
            "dataset": ds,
            "method": first["method"],
            "seed": int(first["seed"]),
            "num_eval": sum(int(it.get("num_eval", 0)) for it in items),
            "num_users": len(items),
            "expected_users": expected_n,
            "complete_users": len(items) == expected_n,
            "aggregated_users": user_ids,
            "uses_memory_prompt": bool(first.get("uses_memory_prompt", uses_memory_prompt(str(first["method"])))),
            "metrics": metrics,
            "latency": latency_agg,
        }
        out_path = seed_dir / "eval_summary.json"
        out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(out_path)
    return written


def _hs2_question_clustered_test(
    cell_items: dict[tuple[str, str, str], dict[int, dict[str, dict[str, float]]]],
    bb: str,
    method_a: str,
    method_b: str,
    ds_tuple: tuple[str, ...],
    field: str,
    *,
    num_boot: int = 2000,
    seed: int = 42,
    expected_items: int | None = _HS2_EXPECTED_ITEMS,
    expected_seeds: Sequence[int] | None = _EXPECTED_FORMAL_SEEDS,
    cell_dups: dict[tuple[str, str, str], dict[int, list[str]]] | None = None,
) -> dict[str, Any] | None:
    """Cluster paired differences strictly by unique question ID across all common (seed, stream) pairs.

    Enforces completeness when expected_items / expected_seeds are specified so partial judge runs
    never emit formal significance flags.
    """
    seed_sets = [
        set(cell_items.get((bb, method_a, ds), {})) & set(cell_items.get((bb, method_b, ds), {}))
        for ds in ds_tuple
    ]
    common_seeds = sorted(set.intersection(*seed_sets)) if seed_sets else []
    if not common_seeds:
        return None

    def _incomplete(reason: str, n_units: int = 0) -> dict[str, Any]:
        return {
            "mean_diff": None,
            "ci_95": None,
            "p_value": None,
            "n_units": n_units,
            "significant": None,
            "seeds": [int(s) for s in common_seeds],
            "level": "incomplete_item_scores",
            "reason": reason,
        }

    # Verify duplicate IDs absent across participating cells
    if cell_dups is not None:
        for s in common_seeds:
            for ds in ds_tuple:
                for m in (method_a, method_b):
                    dups = cell_dups.get((bb, m, ds), {}).get(s) or []
                    if dups:
                        return _incomplete(f"duplicate_ids:{m}:{ds}:seed_{s}:{len(dups)}")

    # Verify expected seed coverage
    if expected_seeds is not None:
        exp_seed_set = {int(x) for x in expected_seeds}
        if not exp_seed_set.issubset(set(common_seeds)):
            return _incomplete(
                f"missing_seeds:have={common_seeds},expected={sorted(exp_seed_set)}"
            )
        target_seeds = sorted(exp_seed_set)
    else:
        target_seeds = common_seeds

    per_question_diffs: dict[str, list[float]] = {}
    for s in target_seeds:
        for ds in ds_tuple:
            ma = cell_items[(bb, method_a, ds)][s]
            mb = cell_items[(bb, method_b, ds)][s]
            ids_a = {qid for qid, rec in ma.items() if field in rec}
            ids_b = {qid for qid, rec in mb.items() if field in rec}
            if not ids_a or not ids_b:
                return None
            if ids_a != ids_b:
                return _incomplete(
                    f"id_mismatch:{ds}:seed_{s}:only_a={len(ids_a - ids_b)},only_b={len(ids_b - ids_a)}",
                    n_units=len(ids_a & ids_b),
                )
            if expected_items is not None and len(ids_a) != expected_items:
                return _incomplete(
                    f"item_count:{ds}:seed_{s}:have={len(ids_a)},expected={expected_items}",
                    n_units=len(ids_a),
                )
            for qid in sorted(ids_a):
                per_question_diffs.setdefault(qid, []).append(ma[qid][field] - mb[qid][field])

    if len(per_question_diffs) < 2:
        return _incomplete(f"too_few_items:have={len(per_question_diffs)}", n_units=len(per_question_diffs))
    expected_obs = len(target_seeds) * len(ds_tuple)
    if expected_items is not None and len(per_question_diffs) != expected_items:
        return _incomplete(
            f"unique_question_count:have={len(per_question_diffs)},expected={expected_items}",
            n_units=len(per_question_diffs),
        )
    bad_q = [qid for qid, vs in per_question_diffs.items() if len(vs) != expected_obs]
    if bad_q:
        return _incomplete(
            f"unbalanced_question_streams:bad={len(bad_q)},expected_obs={expected_obs}",
            n_units=len(per_question_diffs),
        )
    avg_diffs = [sum(vs) / len(vs) for _, vs in sorted(per_question_diffs.items())]
    res = clustered_paired_bootstrap_ci(avg_diffs, num_boot=num_boot, seed=seed)
    res["seeds"] = [int(s) for s in target_seeds]
    res["level"] = "question_clustered"
    return res


def _prelude_stratified_test(
    cell_items: dict[tuple[str, str, str], dict[int, dict[str, dict[str, float]]]],
    bb: str,
    method_a: str,
    method_b: str,
    ds_tuple: tuple[str, ...],
    field: str,
    *,
    num_boot: int = 2000,
    seed: int = 42,
    expected_users: dict[str, int] | None = _PRELUDE_EXPECTED_USERS,
    expected_docs_per_user: dict[str, int] | None = _PRELUDE_EXPECTED_DOCS_PER_USER,
    expected_seeds: Sequence[int] | None = _EXPECTED_FORMAL_SEEDS,
    cell_dups: dict[tuple[str, str, str], dict[int, list[str]]] | None = None,
) -> dict[str, Any] | None:
    """Two-stage bootstrap (user -> document) per task, equal-weighted across tasks for combined metrics."""
    seed_sets = [
        set(cell_items.get((bb, method_a, ds), {})) & set(cell_items.get((bb, method_b, ds), {}))
        for ds in ds_tuple
    ]
    common_seeds = sorted(set.intersection(*seed_sets)) if seed_sets else []
    if not common_seeds:
        return None

    def _incomplete(reason: str, n_units: int = 0) -> dict[str, Any]:
        return {
            "mean_diff": None,
            "ci_95": None,
            "p_value": None,
            "n_units": n_units,
            "significant": None,
            "seeds": [int(s) for s in common_seeds],
            "level": "incomplete_item_scores",
            "reason": reason,
        }

    if cell_dups is not None:
        for s in common_seeds:
            for ds in ds_tuple:
                for m in (method_a, method_b):
                    dups = cell_dups.get((bb, m, ds), {}).get(s) or []
                    if dups:
                        return _incomplete(f"duplicate_ids:{m}:{ds}:seed_{s}:{len(dups)}")

    if expected_seeds is not None:
        exp_seed_set = {int(x) for x in expected_seeds}
        if not exp_seed_set.issubset(set(common_seeds)):
            return _incomplete(
                f"missing_seeds:have={common_seeds},expected={sorted(exp_seed_set)}"
            )
        target_seeds = sorted(exp_seed_set)
    else:
        target_seeds = common_seeds

    # Organize strictly as ds -> user_id -> doc_id -> list[diff across seeds]
    by_ds_user_doc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for s in target_seeds:
        for ds in ds_tuple:
            ma = cell_items[(bb, method_a, ds)][s]
            mb = cell_items[(bb, method_b, ds)][s]
            keys_a = {k for k, rec in ma.items() if field in rec}
            keys_b = {k for k, rec in mb.items() if field in rec}
            if not keys_a or not keys_b:
                return None
            if keys_a != keys_b:
                return _incomplete(
                    f"id_mismatch:{ds}:seed_{s}:only_a={len(keys_a - keys_b)},only_b={len(keys_b - keys_a)}",
                    n_units=len(keys_a & keys_b),
                )
            ds_users_seen: dict[str, set[str]] = {}
            for key in sorted(keys_a):
                if "::" in key:
                    u_name, doc_id = key.split("::", 1)
                else:
                    u_name, doc_id = "default", key
                ds_users_seen.setdefault(u_name, set()).add(doc_id)
                by_ds_user_doc.setdefault(ds, {}).setdefault(u_name, {}).setdefault(doc_id, []).append(
                    ma[key][field] - mb[key][field]
                )
            if expected_users is not None and ds in expected_users and len(ds_users_seen) != expected_users[ds]:
                return _incomplete(
                    f"user_count:{ds}:seed_{s}:have={len(ds_users_seen)},expected={expected_users[ds]}",
                    n_units=len(keys_a),
                )
            if expected_docs_per_user is not None and ds in expected_docs_per_user:
                exp_d = expected_docs_per_user[ds]
                for u_name, doc_set in ds_users_seen.items():
                    if len(doc_set) != exp_d:
                        return _incomplete(
                            f"doc_count:{ds}:{u_name}:seed_{s}:have={len(doc_set)},expected={exp_d}",
                            n_units=len(doc_set),
                        )

    ds_user_doc_diffs: dict[str, dict[str, list[float]]] = {}
    total_docs = 0
    for ds in ds_tuple:
        umap = by_ds_user_doc.get(ds, {})
        if not umap:
            return None
        for u_name, docs in sorted(umap.items()):
            bad_d = [d for d, vs in docs.items() if len(vs) != len(target_seeds)]
            if bad_d:
                return _incomplete(
                    f"unbalanced_docs:{ds}:{u_name}:bad={len(bad_d)},expected_seeds={len(target_seeds)}",
                    n_units=len(docs),
                )
            ds_user_doc_diffs.setdefault(ds, {})[u_name] = [sum(vs) / len(vs) for _, vs in sorted(docs.items())]
            total_docs += len(docs)

    if total_docs < 2:
        return _incomplete(f"too_few_docs:have={total_docs}", n_units=total_docs)

    if len(ds_tuple) == 1:
        res = prelude_two_stage_bootstrap_ci(ds_user_doc_diffs[ds_tuple[0]], num_boot=num_boot, seed=seed)
        res["level"] = "user_doc_two_stage"
    else:
        res = prelude_macro_task_bootstrap_ci(ds_user_doc_diffs, num_boot=num_boot, seed=seed)
        res["level"] = "task_macro_user_doc_two_stage"
    res["seeds"] = [int(s) for s in target_seeds]
    return res


def summarize_directory(
    root_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    strict_complete: bool = True,
    expected_hs2_items: int | None = _HS2_EXPECTED_ITEMS,
    expected_prelude_users: dict[str, int] | None = None,
    expected_prelude_docs: dict[str, int] | None = None,
    expected_seeds: Sequence[int] | None = _EXPECTED_FORMAL_SEEDS,
) -> dict[str, Any]:
    root = Path(root_dir)
    dest = Path(out_dir) if out_dir else root
    dest.mkdir(parents=True, exist_ok=True)
    eff_prelude_users = _PRELUDE_EXPECTED_USERS if expected_prelude_users is None else expected_prelude_users
    eff_prelude_docs = _PRELUDE_EXPECTED_DOCS_PER_USER if expected_prelude_docs is None else expected_prelude_docs

    aggregate_prelude_users(root)

    # Collect seed-level eval_summary.json (excluding per-user files under users/ and tagged subdirs eval_*)
    cells: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    cell_items: dict[tuple[str, str, str], dict[int, dict[str, dict[str, float]]]] = {}
    cell_dups: dict[tuple[str, str, str], dict[int, list[str]]] = {}
    skipped_incomplete: list[dict[str, Any]] = []
    for ev_path in sorted(root.rglob("eval_summary.json")):
        rel_dirs = ev_path.parent.relative_to(root).parts
        if "users" in rel_dirs or any(part.startswith("eval_") for part in rel_dirs):
            continue
        data = json.loads(ev_path.read_text(encoding="utf-8"))
        if data.get("privileged_oracle"):
            continue
        if strict_complete and data.get("complete_users") is False:
            skipped_incomplete.append(
                {
                    "backbone": str(data.get("backbone")),
                    "method": str(data.get("method")),
                    "dataset": str(data.get("dataset")),
                    "seed": int(data["seed"]),
                    "num_users": data.get("num_users"),
                    "expected_users": data.get("expected_users"),
                }
            )
            continue
        key = (str(data["backbone"]), str(data["method"]), str(data["dataset"]))
        s_int = int(data["seed"])
        cells.setdefault(key, {})[s_int] = data
        items_map, dup_keys = _load_item_scores_with_audit(ev_path.parent)
        if items_map:
            cell_items.setdefault(key, {})[s_int] = items_map
        if dup_keys:
            cell_dups.setdefault(key, {})[s_int] = dup_keys

    backbones = sorted({k[0] for k in cells}) or ["qwen2_7b"]
    rows_out: list[dict[str, Any]] = []

    for bb in backbones:
        for method in TABLE1_METHODS:
            def _collect_map(ds: str, metric: str) -> dict[int, float]:
                seed_map = cells.get((bb, method, ds), {})
                out: dict[int, float] = {}
                for s in sorted(seed_map):
                    m = seed_map[s].get("metrics", {})
                    if metric in m and m[metric] is not None:
                        out[int(s)] = float(m[metric])
                return out

            def _ordered_vals(val_map: dict[int, float]) -> list[float]:
                return [val_map[s] for s in sorted(val_map)]

            summ_cost_map = _collect_map("prelude_summ", "edit_cost")
            email_cost_map = _collect_map("prelude_email", "edit_cost")
            summ_acc_map = _collect_map("prelude_summ", "pref_acc")
            email_acc_map = _collect_map("prelude_email", "pref_acc")
            common_acc_seeds = sorted(set(summ_acc_map) & set(email_acc_map))
            if common_acc_seeds:
                acc_map = {s: 0.5 * (summ_acc_map[s] + email_acc_map[s]) for s in common_acc_seeds}
            elif not strict_complete:
                acc_map = dict(summ_acc_map or email_acc_map)
            else:
                acc_map = {}

            crea_map = _collect_map("hs2_creative", "armorm_if_100")
            conc_map = _collect_map("hs2_concise", "armorm_if_100")
            fc_map = _collect_map("hs2_formal_concise", "armorm_if_100")
            cc_map = _collect_map("hs2_creative_concise", "armorm_if_100")
            common_conf_seeds = sorted(set(fc_map) & set(cc_map))
            if common_conf_seeds:
                conf_map = {s: 0.5 * (fc_map[s] + cc_map[s]) for s in common_conf_seeds}
            elif not strict_complete:
                conf_map = dict(fc_map or cc_map)
            else:
                conf_map = {}

            fc_jsr = _collect_map("hs2_formal_concise", "jsr_ge4")
            cc_jsr = _collect_map("hs2_creative_concise", "jsr_ge4")
            common_jsr_seeds = sorted(set(fc_jsr) & set(cc_jsr))
            if common_jsr_seeds:
                jsr_map = {s: 0.5 * (fc_jsr[s] + cc_jsr[s]) for s in common_jsr_seeds}
            elif not strict_complete:
                jsr_map = dict(fc_jsr or cc_jsr)
            else:
                jsr_map = {}

            summ_cost = _ordered_vals(summ_cost_map)
            email_cost = _ordered_vals(email_cost_map)
            acc_vals = _ordered_vals(acc_map)
            crea_vals = _ordered_vals(crea_map)
            conc_vals = _ordered_vals(conc_map)
            conf_vals = _ordered_vals(conf_map)
            jsr_vals = _ordered_vals(jsr_map)

            tok_vals: list[float] = []
            ms_vals: list[float] = []
            ttft_vals: list[float] = []
            for ds in ("hs2_concise", "hs2_creative", "prelude_summ"):
                for _, d in cells.get((bb, method, ds), {}).items():
                    lat = d.get("latency") or {}
                    if "mean_prompt_tokens" in lat:
                        tok_vals.append(float(lat["mean_prompt_tokens"]))
                    if "ms_per_query" in lat:
                        ms_vals.append(float(lat["ms_per_query"]))
                    if "ttft_ms" in lat:
                        ttft_vals.append(float(lat["ttft_ms"]))

            if not any((summ_cost, email_cost, acc_vals, crea_vals, conc_vals, conf_vals, jsr_vals)):
                continue

            row = {
                "backbone": bb,
                "method": method,
                "mem": uses_memory_prompt(method),
                "in_paper_table1": method in PAPER_TABLE1_METHODS,
                "prelude_summ": _mean_std(summ_cost),
                "prelude_email": _mean_std(email_cost),
                "prelude_acc": _mean_std(acc_vals),
                "hs2_crea": _mean_std(crea_vals),
                "hs2_conc": _mean_std(conc_vals),
                "hs2_2d_conf": _mean_std(conf_vals),
                "hs2_2d_jsr": _mean_std(jsr_vals),
                "cost_tok": _mean_std(tok_vals)[0],
                "cost_ms": _mean_std(ms_vals)[0],
                "cost_ttft_ms": _mean_std(ttft_vals)[0],
                "raw_lists": {
                    "hs2_crea": crea_vals,
                    "hs2_conc": conc_vals,
                    "hs2_2d_conf": conf_vals,
                    "hs2_2d_jsr": jsr_vals,
                    "prelude_summ": summ_cost,
                    "prelude_email": email_cost,
                    "prelude_acc": acc_vals,
                },
                "raw_seed_maps": {
                    "hs2_crea": crea_map,
                    "hs2_conc": conc_map,
                    "hs2_2d_conf": conf_map,
                    "hs2_2d_jsr": jsr_map,
                    "prelude_summ": summ_cost_map,
                    "prelude_email": email_cost_map,
                    "prelude_acc": acc_map,
                },
            }
            rows_out.append(row)

    # Strict item-level clustered / two-stage paired Bootstrap (NO 3-seed fallback significance).
    # Holm-Bonferroni correction is restricted strictly to the fixed Table 1 comparison family.
    sig_tests: dict[str, Any] = {}
    compare_baselines = (
        "teacher_sft",
        "grasp_rtv",
        "mirror",
        "online_icl",
        "teacher_only_jsd",
        "gkd_style",
        "online_dpo",
    )
    metric_item_specs: dict[str, tuple[tuple[str, ...], str, str]] = {
        "hs2_crea": (("hs2_creative",), "armorm_if_100", "hs2"),
        "hs2_conc": (("hs2_concise",), "armorm_if_100", "hs2"),
        "hs2_2d_conf": (("hs2_formal_concise", "hs2_creative_concise"), "armorm_if_100", "hs2"),
        "hs2_2d_jsr": (("hs2_formal_concise", "hs2_creative_concise"), "jsr_ge4", "hs2"),
        "prelude_summ": (("prelude_summ",), "edit_cost", "prelude"),
        "prelude_email": (("prelude_email",), "edit_cost", "prelude"),
        "prelude_acc": (("prelude_summ", "prelude_email"), "pref_acc", "prelude"),
    }

    for bb in backbones:
        ours_row = next((r for r in rows_out if r["backbone"] == bb and r["method"] == "pref_sdpo"), None)
        if ours_row is None:
            continue
        for metric_k, (ds_tuple, item_field, kind) in metric_item_specs.items():
            table1_family_pvals: dict[str, float | None] = {}
            table1_family_keys: list[str] = []
            for base_m in compare_baselines:
                base_row = next((r for r in rows_out if r["backbone"] == bb and r["method"] == base_m), None)
                if base_row is None:
                    continue
                if kind == "hs2":
                    res = _hs2_question_clustered_test(
                        cell_items,
                        bb,
                        "pref_sdpo",
                        base_m,
                        ds_tuple,
                        item_field,
                        expected_items=expected_hs2_items,
                        expected_seeds=expected_seeds,
                        cell_dups=cell_dups,
                    )
                else:
                    res = _prelude_stratified_test(
                        cell_items,
                        bb,
                        "pref_sdpo",
                        base_m,
                        ds_tuple,
                        item_field,
                        expected_users=eff_prelude_users,
                        expected_docs_per_user=eff_prelude_docs,
                        expected_seeds=expected_seeds,
                        cell_dups=cell_dups,
                    )

                if res is None:
                    map_a = ours_row["raw_seed_maps"].get(metric_k, {})
                    map_b = base_row["raw_seed_maps"].get(metric_k, {})
                    common_seeds = sorted(set(map_a) & set(map_b))
                    if not common_seeds:
                        continue
                    diffs = [map_a[s] - map_b[s] for s in common_seeds]
                    res = {
                        "mean_diff": round(sum(diffs) / len(diffs), 4),
                        "ci_95": None,
                        "p_value": None,
                        "n_units": 0,
                        "significant": None,
                        "seeds": [int(s) for s in common_seeds],
                        "level": "insufficient_item_scores",
                    }
                elif res.get("level") == "incomplete_item_scores":
                    map_a = ours_row["raw_seed_maps"].get(metric_k, {})
                    map_b = base_row["raw_seed_maps"].get(metric_k, {})
                    common_seeds = sorted(set(map_a) & set(map_b))
                    if common_seeds:
                        res["mean_diff"] = round(sum(map_a[s] - map_b[s] for s in common_seeds) / len(common_seeds), 4)

                sig_key = f"{bb}::pref_sdpo_vs_{base_m}::{metric_k}"
                in_t1_family = base_m in HOLM_TABLE1_BASELINES
                res["holm_family"] = "table1_primary" if in_t1_family else "non_table1_exploratory"
                res["p_holm"] = None
                res["significant_holm"] = None
                sig_tests[sig_key] = res
                if in_t1_family:
                    table1_family_keys.append(sig_key)
                    table1_family_pvals[sig_key] = res.get("p_value")

            holm_map = apply_holm_bonferroni(table1_family_pvals)
            for k in table1_family_keys:
                sig_tests[k]["p_holm"] = holm_map[k]
                if holm_map[k] is not None:
                    sig_tests[k]["significant_holm"] = bool(holm_map[k] < 0.05)

    payload = {
        "rows": rows_out,
        "significance_tests": sig_tests,
        "skipped_incomplete": skipped_incomplete,
    }
    (dest / "table1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    paper_rows = [r for r in rows_out if r["in_paper_table1"]]
    extra_zp_rows = [r for r in rows_out if (not r["mem"]) and (not r["in_paper_table1"])]
    privileged_rows = [r for r in rows_out if r["mem"]]

    def _md_block(title: str, subset: list[dict[str, Any]]) -> list[str]:
        lines = [
            title,
            "",
            "| Backbone | Method | PRELUDE Summ. (↓) | PRELUDE Email (↓) | PRELUDE Acc (↑) | HS2 Crea. (↑) | HS2 Conc. (↑) | HS2 2D (↑) | HS2 JSR (↑) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in subset:
            m_disp = f"`{r['method']}`†" if r["method"] == "teacher_sft" else f"`{r['method']}`"
            lines.append(
                f"| `{r['backbone']}` | {m_disp} | "
                f"{_fmt_ms(*r['prelude_summ'])} | {_fmt_ms(*r['prelude_email'])} | {_fmt_ms(*r['prelude_acc'])} | "
                f"{_fmt_ms(*r['hs2_crea'])} | {_fmt_ms(*r['hs2_conc'])} | {_fmt_ms(*r['hs2_2d_conf'])} | "
                f"{_fmt_ms(*r['hs2_2d_jsr'])} |"
            )
        return lines

    md = _md_block("# Table 1 Summary (Zero-Prompt Main Table: 5 Methods)", paper_rows)
    if extra_zp_rows:
        md.append("")
        md.extend(_md_block("## Appendix / Ablation Zero-Prompt Methods", extra_zp_rows))
    if privileged_rows:
        md.append("")
        md.extend(_md_block("## Privileged Self-Teacher Reference (Table 3 / §5, Mem = ✓)", privileged_rows))
    (dest / "table1.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Backbone & Method & Summ. $\downarrow$ & Email $\downarrow$ & Acc $\uparrow$ & Crea. $\uparrow$ & Conc. $\uparrow$ & 2D $\uparrow$ & JSR $\uparrow$ \\",
        r"\midrule",
    ]
    for r in paper_rows:
        def _lfmt(pair):
            m, s = pair
            if m is None:
                return "--"
            return f"{m:.1f}$_{{\\pm {s:.1f}}}$" if s is not None else f"{m:.1f}"

        bb_tex = r["backbone"].replace("_", "\\_")
        m_tex = r["method"].replace("_", "\\_") + (r"$^\dagger$" if r["method"] == "teacher_sft" else "")
        tex.append(
            f"{bb_tex} & {m_tex} & "
            f"{_lfmt(r['prelude_summ'])} & {_lfmt(r['prelude_email'])} & {_lfmt(r['prelude_acc'])} & "
            f"{_lfmt(r['hs2_crea'])} & {_lfmt(r['hs2_conc'])} & {_lfmt(r['hs2_2d_conf'])} & {_lfmt(r['hs2_2d_jsr'])} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (dest / "table1.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return payload


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Summarize Pref-SDPO runs into Table 1")
    p.add_argument("--root_dir", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--allow_incomplete", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    summarize_directory(args.root_dir, args.out_dir, strict_complete=not args.allow_incomplete)
    print(f"[summarize_table1] Exported table1.json / table1.md / table1.tex to {args.out_dir or args.root_dir}")


if __name__ == "__main__":
    main()
