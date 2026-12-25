"""Aggregate PRELUDE multi-user summaries and 3-seed results, compute Paired Bootstrap 95% CI, and export Table 1."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any

from pref_sdpo.baselines import TABLE1_METHODS, uses_memory_prompt

_PRELUDE_EXPECTED_USERS = {
    "prelude_summ": 5,
    "prelude_email": 4,
}


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b)."""
    if len(vals_a) != len(vals_b) or not vals_a:
        return {"mean_diff": None, "ci_95": None, "significant": False}
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    if n == 1:
        return {"mean_diff": round(mean_diff, 4), "ci_95": [round(mean_diff, 4), round(mean_diff, 4)], "significant": False}
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(num_boot))
    lo = boots[int(0.025 * num_boot)]
    hi = boots[int(0.975 * num_boot)]
    sig = (lo > 0) or (hi < 0)
    return {"mean_diff": round(mean_diff, 4), "ci_95": [round(lo, 4), round(hi, 4)], "significant": sig}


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


def aggregate_prelude_users(root: Path) -> list[Path]:
    """Aggregate per-user PRELUDE eval_summary.json files under */users/*/ into seed-level eval_summary.json."""
    grouped: dict[Path, list[dict[str, Any]]] = {}
    for ev_path in sorted(root.rglob("eval_summary.json")):
        parts = ev_path.parts
        if len(parts) >= 4 and parts[-3] == "users":
            data = json.loads(ev_path.read_text(encoding="utf-8"))
            if str(data.get("dataset")) in _PRELUDE_EXPECTED_USERS:
                seed_dir = ev_path.parents[2]
                grouped.setdefault(seed_dir, []).append(data)

    written: list[Path] = []
    for seed_dir, items in sorted(grouped.items()):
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


def summarize_directory(
    root_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    strict_complete: bool = True,
) -> dict[str, Any]:
    root = Path(root_dir)
    dest = Path(out_dir) if out_dir else root
    dest.mkdir(parents=True, exist_ok=True)

    aggregate_prelude_users(root)

    # Collect seed-level eval_summary.json (excluding per-user files under users/)
    cells: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    skipped_incomplete: list[dict[str, Any]] = []
    for ev_path in sorted(root.rglob("eval_summary.json")):
        if "users" in ev_path.parts:
            continue
        data = json.loads(ev_path.read_text(encoding="utf-8"))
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
        cells.setdefault(key, {})[int(data["seed"])] = data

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

            summ_cost = _ordered_vals(summ_cost_map)
            email_cost = _ordered_vals(email_cost_map)
            acc_vals = _ordered_vals(acc_map)
            crea_vals = _ordered_vals(crea_map)
            conc_vals = _ordered_vals(conc_map)
            conf_vals = _ordered_vals(conf_map)

            # Latency / tokens if present
            tok_vals: list[float] = []
            ms_vals: list[float] = []
            for ds in ("hs2_concise", "hs2_creative", "prelude_summ"):
                for _, d in cells.get((bb, method, ds), {}).items():
                    lat = d.get("latency") or {}
                    if "mean_prompt_tokens" in lat:
                        tok_vals.append(float(lat["mean_prompt_tokens"]))
                    if "ms_per_query" in lat:
                        ms_vals.append(float(lat["ms_per_query"]))

            if not any((summ_cost, email_cost, acc_vals, crea_vals, conc_vals, conf_vals)):
                continue

            row = {
                "backbone": bb,
                "method": method,
                "mem": uses_memory_prompt(method),
                "prelude_summ": _mean_std(summ_cost),
                "prelude_email": _mean_std(email_cost),
                "prelude_acc": _mean_std(acc_vals),
                "hs2_crea": _mean_std(crea_vals),
                "hs2_conc": _mean_std(conc_vals),
                "hs2_2d_conf": _mean_std(conf_vals),
                "cost_tok": _mean_std(tok_vals)[0],
                "cost_ms": _mean_std(ms_vals)[0],
                "raw_lists": {
                    "hs2_crea": crea_vals,
                    "hs2_conc": conc_vals,
                    "hs2_2d_conf": conf_vals,
                    "prelude_summ": summ_cost,
                    "prelude_email": email_cost,
                    "prelude_acc": acc_vals,
                },
                "raw_seed_maps": {
                    "hs2_crea": crea_map,
                    "hs2_conc": conc_map,
                    "hs2_2d_conf": conf_map,
                    "prelude_summ": summ_cost_map,
                    "prelude_email": email_cost_map,
                    "prelude_acc": acc_map,
                },
            }
            rows_out.append(row)

    # Paired bootstrap checks for Pref-SDPO vs baselines aligned strictly by common seed IDs
    sig_tests: dict[str, Any] = {}
    compare_baselines = (
        "online_icl",
        "grasp_rtv",
        "mirror",
        "teacher_only_jsd",
        "gkd_style",
        "teacher_sft",
        "online_dpo",
    )
    compare_metrics = ("hs2_crea", "hs2_conc", "hs2_2d_conf", "prelude_summ", "prelude_email", "prelude_acc")
    for bb in backbones:
        ours_row = next((r for r in rows_out if r["backbone"] == bb and r["method"] == "pref_sdpo"), None)
        if ours_row is None:
            continue
        for base_m in compare_baselines:
            base_row = next((r for r in rows_out if r["backbone"] == bb and r["method"] == base_m), None)
            if base_row is None:
                continue
            for metric_k in compare_metrics:
                map_a = ours_row["raw_seed_maps"].get(metric_k, {})
                map_b = base_row["raw_seed_maps"].get(metric_k, {})
                common_seeds = sorted(set(map_a) & set(map_b))
                if common_seeds:
                    res = paired_bootstrap_ci(
                        [map_a[s] for s in common_seeds],
                        [map_b[s] for s in common_seeds],
                    )
                    res["seeds"] = [int(s) for s in common_seeds]
                    sig_tests[f"{bb}::pref_sdpo_vs_{base_m}::{metric_k}"] = res

    payload = {
        "rows": rows_out,
        "significance_tests": sig_tests,
        "skipped_incomplete": skipped_incomplete,
    }
    (dest / "table1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    zero_prompt_rows = [r for r in rows_out if not r["mem"]]
    privileged_rows = [r for r in rows_out if r["mem"]]

    # Markdown Table 1 (Zero-Prompt Methods only; Online-ICL separated for §5 A5/A6)
    md = [
        "# Table 1 Summary (Zero-Prompt Methods)",
        "",
        "| Backbone | Method | PRELUDE Summ. (↓) | PRELUDE Email (↓) | PRELUDE Acc (↑) | HS2 Crea. (↑) | HS2 Conc. (↑) | HS2 2D-Conf. (↑) | Cost (Tok / ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in zero_prompt_rows:
        tok_s = f"{r['cost_tok']:.0f}" if r["cost_tok"] is not None else "-"
        ms_s = f"{r['cost_ms']:.1f}" if r["cost_ms"] is not None else "-"
        md.append(
            f"| `{r['backbone']}` | `{r['method']}` | "
            f"{_fmt_ms(*r['prelude_summ'])} | {_fmt_ms(*r['prelude_email'])} | {_fmt_ms(*r['prelude_acc'])} | "
            f"{_fmt_ms(*r['hs2_crea'])} | {_fmt_ms(*r['hs2_conc'])} | {_fmt_ms(*r['hs2_2d_conf'])} | "
            f"{tok_s} / {ms_s} |"
        )
    if privileged_rows:
        md.extend(
            [
                "",
                "## Privileged Self-Teacher Reference (§5 Analysis: A5/A6, Mem = ✓)",
                "",
                "| Backbone | Method | PRELUDE Summ. (↓) | PRELUDE Email (↓) | PRELUDE Acc (↑) | HS2 Crea. (↑) | HS2 Conc. (↑) | HS2 2D-Conf. (↑) | Cost (Tok / ms) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in privileged_rows:
            tok_s = f"{r['cost_tok']:.0f}" if r["cost_tok"] is not None else "-"
            ms_s = f"{r['cost_ms']:.1f}" if r["cost_ms"] is not None else "-"
            md.append(
                f"| `{r['backbone']}` | `{r['method']}` | "
                f"{_fmt_ms(*r['prelude_summ'])} | {_fmt_ms(*r['prelude_email'])} | {_fmt_ms(*r['prelude_acc'])} | "
                f"{_fmt_ms(*r['hs2_crea'])} | {_fmt_ms(*r['hs2_conc'])} | {_fmt_ms(*r['hs2_2d_conf'])} | "
                f"{tok_s} / {ms_s} |"
            )
    (dest / "table1.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX Table 1 (Strictly Zero-Prompt Methods, no Mem column)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Backbone & Method & Summ. $\downarrow$ & Email $\downarrow$ & Acc $\uparrow$ & Crea. $\uparrow$ & Conc. $\uparrow$ & 2D-Conf. $\uparrow$ \\",
        r"\midrule",
    ]
    for r in zero_prompt_rows:
        def _lfmt(pair):
            m, s = pair
            if m is None:
                return "--"
            return f"{m:.1f}$_{{\\pm {s:.1f}}}$" if s is not None else f"{m:.1f}"

        bb_tex = r["backbone"].replace("_", "\\_")
        m_tex = r["method"].replace("_", "\\_")
        tex.append(
            f"{bb_tex} & {m_tex} & "
            f"{_lfmt(r['prelude_summ'])} & {_lfmt(r['prelude_email'])} & {_lfmt(r['prelude_acc'])} & "
            f"{_lfmt(r['hs2_crea'])} & {_lfmt(r['hs2_conc'])} & {_lfmt(r['hs2_2d_conf'])} \\\\"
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
