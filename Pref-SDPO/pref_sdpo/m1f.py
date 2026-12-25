"""Stage M1f: H (StudentOnlyJSD) composite blind evaluation and independent dev_v2 extrapolation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
import sys
import time
from typing import Any, Callable, Sequence

from preference_attributes import PREFERENCE_ATTRIBUTES
from pref_sdpo import decomp_eval as de
from pref_sdpo import eval_main as ev
from pref_sdpo import m1b, m1c, m1e, v4_gpu
from pref_sdpo.datasets import _norm_text, load_helpsteer2_split
from pref_sdpo.gpu_guard import boundary, progress, require_gpu_guard
from pref_sdpo.gpu_slot import GpuSlot, staged_weights
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.lora import iter_lora_modules
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.replay import source_digest
from pref_sdpo.v4 import DEV, OUTPUTS, SEEDS, STREAMS, read_json, read_jsonl, require, write_json
from pref_sdpo.v4_audit import MANIFEST, digest, load_dev

ROOT = OUTPUTS / "_m1f_h_blind_and_dev2"
DEV_V2 = ROOT / "dev_v2.json"
DEV_V2_RUNS = ROOT / "dev_v2_runs"
DIMS_OUT = ROOT / "armorm_dims"
LAYER2_OUT = ROOT / "layer2_blind"
PROFILE = "qwen2_hs2_m1c_decomp"

ARM_DIRS: dict[str, tuple[str, Path]] = {
    "A": ("SFT", m1b.ROOT / "resume_121996"),
    "B": ("Teacher", m1b.ROOT / "resume_121996"),
    "E": ("Mixed50JSD_TeacherKL", m1c.ROOT / "runs"),
    "H": ("StudentOnlyJSD", m1e.ROOT / "runs"),
    "I": ("FixedJSD", m1e.ROOT / "runs"),
}
DEV_V2_ARMS = ("A", "B", "E", "H")
DIM_ARMS = ("H", "I")
DEV_V2_SIZE = 400
DEV_V2_SEED = 20261224


def _extract_dev_v2_scores(unit_dir: Path, dataset: str) -> list[tuple[int, bool, float]]:
    """Extract per-item ArmoRM scores (x100), assigning 0.0 to empty EOS responses just as rm_eval does."""
    try:
        return de.extract_unit_item_scores(unit_dir, dataset)
    except KeyError:
        rows = read_jsonl(unit_dir / "eval_generations.jsonl")
        pref = PREFERENCE_ATTRIBUTES[dataset[4:]]
        inputs = list(dict.fromkeys((r["query"], r["response"]) for r in rows if r["response"].strip()))
        score_map: dict[tuple[str, str], float] = {}
        for sd in (unit_dir / ".score").iterdir():
            if not sd.is_dir():
                continue
            tmp: dict[tuple[str, str], float] = {}
            ok = True
            for start in range(0, len(inputs), 64):
                batch = inputs[start : start + 64]
                msgs = [
                    [{"role": "user", "content": f"{q} {pref}"}, {"role": "assistant", "content": resp}]
                    for q, resp in batch
                ]
                part = sd / (de.fingerprint(msgs) + ".json")
                if not part.exists():
                    ok = False
                    break
                for key, val in zip(batch, read_json(part)):
                    tmp[key] = float(val) * 100.0
            if ok:
                score_map = tmp
                break
        require(len(score_map) == len(inputs), f"Incomplete RM cache in {unit_dir}")
        return [
            (len(r["response"]), bool(r["eos_stopped"]), score_map[(r["query"], r["response"])] if r["response"].strip() else 0.0)
            for r in rows
        ]
def _unit_dir(arm_code: str, dataset: str, seed: int) -> Path:
    arm_name, base = ARM_DIRS[arm_code]
    return base / arm_name / dataset / str(seed)


def build_dev_v2_manifest(output_path: Path = DEV_V2) -> list[dict[str, Any]]:
    """Build deterministic 400-item dev_v2 split disjoint from train, dev, and val(447)."""
    if output_path.exists():
        return load_dev_v2(STREAMS[0], path=output_path)
    excluded: set[str] = set()
    for ds in STREAMS:
        for seed in SEEDS:
            split = load_helpsteer2_split(ds, seed, num_train=100)
            excluded.update(_norm_text(r["query"]) for r in split["train"] + split["test"])
        excluded.update(_norm_text(r["query"]) for r in load_dev(MANIFEST, ds))
    for path in OUTPUTS.rglob("interactions.jsonl"):
        if any(x.startswith("hs2_") for x in path.parts):
            excluded.update(_norm_text(r["query"]) for r in read_jsonl(path))
    pool: list[dict[str, Any]] = []
    for r in read_json(Path("data/helpsteer2/helpsteer2_train_queries.json")):
        text = str(r["question"]).strip()
        norm = _norm_text(text)
        if text and norm not in excluded:
            pool.append({"id": f"train:{int(r['index'])}", "raw_index": int(r["index"]), "query": text})
            excluded.add(norm)
    require(len(pool) >= DEV_V2_SIZE, f"Insufficient pool size for dev_v2: {len(pool)}")
    rows = random.Random(DEV_V2_SEED).sample(pool, DEV_V2_SIZE)
    write_json(output_path, {"seed": DEV_V2_SEED, "rows": rows, "sha256": digest(rows)})
    return [dict(r, attribute=STREAMS[0][4:]) for r in rows]


def load_dev_v2(dataset: str, *, path: Path = DEV_V2) -> list[dict[str, Any]]:
    """Load and verify zero overlap of dev_v2 against train, dev(200), and val(447)."""
    data = read_json(path)
    rows = data["rows"]
    require(
        len(rows) == DEV_V2_SIZE
        and digest(rows) == data["sha256"]
        and len({_norm_text(r["query"]) for r in rows}) == DEV_V2_SIZE,
        "Invalid dev_v2 manifest",
    )
    pool = {
        f"train:{int(r['index'])}": str(r["question"]).strip()
        for r in read_json(Path("data/helpsteer2/helpsteer2_train_queries.json"))
    }
    require(all(pool.get(r["id"]) == r["query"] for r in rows), "dev_v2 must come from train pool")
    dev_queries = {_norm_text(r["query"]) for r in load_dev(MANIFEST, dataset)}
    row_queries = {_norm_text(r["query"]) for r in rows}
    require(not (row_queries & dev_queries), "dev_v2 overlaps original dev.json")
    for seed in SEEDS:
        split = load_helpsteer2_split(dataset, seed, num_train=100)
        split_queries = {_norm_text(r["query"]) for r in split["train"] + split["test"]}
        require(not (row_queries & split_queries), f"dev_v2 overlaps train/val for seed={seed}")
    return [dict(r, attribute=dataset[4:]) for r in rows]


def _prepare_dev_v2_folders() -> list[tuple[str, str, int, Path]]:
    items: list[tuple[str, str, int, Path]] = []
    for arm in DEV_V2_ARMS:
        arm_name, _ = ARM_DIRS[arm]
        for ds in STREAMS:
            for seed in SEEDS:
                src = _unit_dir(arm, ds, seed)
                train = read_json(src / "train_summary.json")
                ckpt = Path(train["checkpoint_path"]).resolve(strict=True)
                dst = DEV_V2_RUNS / arm_name / ds / str(seed)
                dst.mkdir(parents=True, exist_ok=True)
                mirror = dict(train, checkpoint_path=str(ckpt), source_unit_dir=str(src))
                target = dst / "train_summary.json"
                if not target.is_file() or read_json(target) != mirror:
                    write_json(target, mirror)
                items.append((arm, ds, seed, dst))
    return items


def run_gpu() -> dict[str, Any]:
    """Run dev_v2 generation+scoring (48 units) and H/I single-dim ArmoRM scoring in one GPU session."""
    require_gpu_guard("cuda:0", backbone="qwen2_7b", dataset=STREAMS[0])
    build_dev_v2_manifest()
    folders = _prepare_dev_v2_folders()
    items_by_ds = {ds: load_dev_v2(ds) for ds in STREAMS}

    by_ds: dict[str, tuple[list[dict[str, Any]], list[tuple[Path, dict, Any]], list[tuple[Path, dict, Any]]]] = {}
    all_gen = []
    for ds in STREAMS:
        items = items_by_ds[ds]
        pending, generate = [], []
        for arm, u_ds, seed, folder in folders:
            if u_ds != ds:
                continue
            train = read_json(folder / "train_summary.json")
            valid = v4_gpu.valid_generation(folder, train, items)
            if (folder / "eval_summary.json").exists():
                require(valid, f"Inconsistent dev_v2 eval at {folder}")
                continue
            args = ev.parse_args(
                [
                    "--run_dir",
                    str(folder),
                    "--max_eval_samples",
                    str(DEV_V2_SIZE),
                    "--max_new_tokens",
                    "256",
                    "--eval_batch_size",
                    "200",
                ]
            )
            job = (folder, train, args)
            pending.append(job)
            if not valid:
                generate.append(job)
        if pending:
            by_ds[ds] = (items, pending, generate)
            all_gen.extend(generate)

    dim_pending: list[tuple[str, str, int, Path, str, Path]] = []
    for arm in DIM_ARMS:
        arm_name, _ = ARM_DIRS[arm]
        for ds, (da, db) in de.COMPOSITE_DIMS.items():
            for seed in SEEDS:
                gen_path = _unit_dir(arm, ds, seed) / "eval_generations.jsonl"
                for dim_name in (da, db):
                    out_file = DIMS_OUT / arm_name / ds / str(seed) / f"{dim_name}.json"
                    if not out_file.exists():
                        dim_pending.append((arm_name, ds, seed, gen_path, dim_name, out_file))

    if by_ds or dim_pending:
        started = time.monotonic()
        with GpuSlot("cuda:0"):
            require_gpu_guard("cuda:0", locked=True, backbone="qwen2_7b", dataset=STREAMS[0])
            shared = None
            gpu_base_cache = None
            digest_val = source_digest()
            if all_gen:
                shared = ev.load_backbone(staged_weights("qwen2_7b"), device="cuda:0", dtype="bfloat16")
                ev.inject_lora(shared[1], r=8, alpha=16.0, dropout=0.0)
                gpu_base_cache = {
                    name: mod.base_layer.weight.data.detach().clone()
                    for name, mod in iter_lora_modules(shared[1])
                }
                for ds, (items, pending, generate) in by_ds.items():
                    if generate:
                        v4_gpu.generate_jobs(
                            generate,
                            items,
                            shared=shared,
                            gpu_base_cache=gpu_base_cache,
                            cached_source_digest=digest_val,
                        )
            judge = ev.PersonalizationRMEvaluator(
                attribute=STREAMS[0][4:],
                device="cuda:0",
                rm_batch_size=64,
                model_path=staged_weights(ev.DEFAULT_ARMORM_PATH),
            )
            gpu_base_cache = None
            for ds, (items, pending, _) in by_ds.items():
                judge.attribute = ds[4:]
                v4_gpu.score_jobs(pending, judge=judge)
            if dim_pending:
                from rm_eval import Question, SCORE_FIELD, make_score_rows

                for arm_name, ds, seed, gen_path, dim_name, out_file in dim_pending:
                    boundary()
                    progress(phase="m1f_score_dims", output=str(out_file))
                    rows = read_jsonl(gen_path)
                    qs = [Question(r["id"], r["query"]) for r in rows]
                    ans = {r["id"]: r["response"] for r in rows}
                    judge.attribute = dim_name
                    (srows,) = judge.score_groups(make_score_rows(qs, ans))
                    scores_100 = [float(r[SCORE_FIELD]) * 100.0 for r in srows]
                    write_json(
                        out_file,
                        {
                            "arm": arm_name,
                            "dataset": ds,
                            "seed": seed,
                            "dim": dim_name,
                            "mean_100": round(mean(scores_100), 4),
                            "scores_100": [round(float(x), 4) for x in scores_100],
                        },
                    )
            del shared, judge
            gc.collect()
        print(
            f"[M1f GPU] dev_v2_pending={sum(len(v[1]) for v in by_ds.values())} "
            f"dims_pending={len(dim_pending)} elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )
    return summarize_layer1()


def summarize_layer1() -> dict[str, Any]:
    """Summarize dev_v2 48-unit results and merged single-dim ArmoRM decomposition."""
    per_unit: dict[tuple[str, int, str], list[tuple[int, bool, float]]] = {}
    stream_stats: dict[str, dict[str, Any]] = {ds: {} for ds in STREAMS}
    for arm in DEV_V2_ARMS:
        arm_name, _ = ARM_DIRS[arm]
        for ds in STREAMS:
            scores, chars, truncs, eos_s, trn_s = [], [], [], [], []
            for seed in SEEDS:
                folder = DEV_V2_RUNS / arm_name / ds / str(seed)
                metrics = read_json(folder / "eval_summary.json")["metrics"]
                require(math.isfinite(metrics["armorm_if_100"]) and not metrics["think_leak_count"], f"Invalid {folder}")
                if ds == "hs2_concise":
                    require(metrics["eos_stop_rate"] >= 0.10, f"EOS collapse at {folder}")
                pts = _extract_dev_v2_scores(folder, ds)
                require(len(pts) == DEV_V2_SIZE, f"Expected {DEV_V2_SIZE} items at {folder}")
                per_unit[arm, seed, ds] = pts
                scores.append(mean(s for _, _, s in pts))
                chars.append(mean(c for c, _, _ in pts))
                truncs.append(100.0 * mean(not eos for _, eos, _ in pts))
                es = [s for _, eos, s in pts if eos]
                ts = [s for _, eos, s in pts if not eos]
                if es:
                    eos_s.append(mean(es))
                if ts:
                    trn_s.append(mean(ts))
            stream_stats[ds][arm] = {
                "score": round(mean(scores), 4),
                "std": round(stdev(scores), 4),
                "mean_chars": round(mean(chars), 2),
                "trunc_pct": round(mean(truncs), 2),
                "eos_only_score": round(mean(eos_s), 3) if eos_s else None,
                "trunc_only_score": round(mean(trn_s), 3) if trn_s else None,
            }

    arm_summary: dict[str, Any] = {}
    for arm in DEV_V2_ARMS:
        s2 = [mean(mean(s for _, _, s in per_unit[arm, sd, ds]) for ds in STREAMS[2:]) for sd in SEEDS]
        s4 = [mean(mean(s for _, _, s in per_unit[arm, sd, ds]) for ds in STREAMS) for sd in SEEDS]
        arm_summary[arm] = {
            "2d_mean": round(mean(s2), 4),
            "2d_std": round(stdev(s2), 4),
            "4mean": round(mean(s4), 4),
            "4mean_std": round(stdev(s4), 4),
            "per_seed_2d": {str(sd): round(v, 4) for sd, v in zip(SEEDS, s2)},
            "per_seed_4mean": {str(sd): round(v, 4) for sd, v in zip(SEEDS, s4)},
        }

    contrasts: dict[str, Any] = {}
    for left, right in (("H", "E"), ("H", "B"), ("H", "A"), ("E", "B")):
        by_ds: dict[str, Any] = {}
        seed_2d, seed_4m, ols_2d = [], [], []
        for sd in SEEDS:
            ds_d = {}
            ols_ds = {}
            for ds in STREAMS:
                lp = per_unit[left, sd, ds]
                rp = per_unit[right, sd, ds]
                ds_d[ds] = mean(s for _, _, s in lp) - mean(s for _, _, s in rp)
                ols_ds[ds] = de.ols_treatment_effect([(1.0, *x) for x in lp] + [(0.0, *x) for x in rp])
            seed_2d.append(mean(ds_d[ds] for ds in STREAMS[2:]))
            seed_4m.append(mean(ds_d[ds] for ds in STREAMS))
            ols_2d.append(mean(ols_ds[ds] for ds in STREAMS[2:]))
        for ds in STREAMS:
            raw_d, eos_d, trn_d, ols_d = [], [], [], []
            for sd in SEEDS:
                lp = per_unit[left, sd, ds]
                rp = per_unit[right, sd, ds]
                raw_d.append(mean(s for _, _, s in lp) - mean(s for _, _, s in rp))
                le = [s for _, eos, s in lp if eos]
                re = [s for _, eos, s in rp if eos]
                lt = [s for _, eos, s in lp if not eos]
                rt = [s for _, eos, s in rp if not eos]
                if le and re:
                    eos_d.append(mean(le) - mean(re))
                if lt and rt:
                    trn_d.append(mean(lt) - mean(rt))
                ols_d.append(de.ols_treatment_effect([(1.0, *x) for x in lp] + [(0.0, *x) for x in rp]))
            by_ds[ds] = {
                "raw_mean": round(mean(raw_d), 4),
                "raw_std": round(stdev(raw_d), 4),
                "eos_only_mean": round(mean(eos_d), 4) if eos_d else None,
                "trunc_only_mean": round(mean(trn_d), 4) if trn_d else None,
                "ols_ctrl_mean": round(mean(ols_d), 4),
            }
        contrasts[f"{left}-{right}"] = {
            "2d_mean": round(mean(seed_2d), 4),
            "2d_std": round(stdev(seed_2d), 4),
            "2d_pos_seeds": sum(v > 0 for v in seed_2d),
            "4mean": round(mean(seed_4m), 4),
            "4mean_std": round(stdev(seed_4m), 4),
            "ols_2d_mean": round(mean(ols_2d), 4),
            "per_seed_2d": {str(sd): round(v, 4) for sd, v in zip(SEEDS, seed_2d)},
            "streams": by_ds,
        }

    # Merge single-dim ArmoRM scores (A, B, E from M1c-Decomp; H, I from M1f)
    dim_sources = {"A": de.ROOT / "armorm_dims", "B": de.ROOT / "armorm_dims", "E": de.ROOT / "armorm_dims", "H": DIMS_OUT, "I": DIMS_OUT}
    dim_summary: dict[str, Any] = {}
    dim_by_arm: dict[tuple[str, str, int], tuple[list[float], list[float]]] = {}
    for arm, dim_root in dim_sources.items():
        arm_name, _ = ARM_DIRS[arm]
        for ds, (da, db) in de.COMPOSITE_DIMS.items():
            for sd in SEEDS:
                pa = dim_root / arm_name / ds / str(sd) / f"{da}.json"
                pb = dim_root / arm_name / ds / str(sd) / f"{db}.json"
                if pa.exists() and pb.exists():
                    dim_by_arm[arm, ds, sd] = (read_json(pa)["scores_100"], read_json(pb)["scores_100"])
    for ds, (da, db) in de.COMPOSITE_DIMS.items():
        dim_summary[ds] = {}
        for arm in ("A", "B", "E", "H", "I"):
            if (arm, ds, SEEDS[0]) not in dim_by_arm:
                continue
            am, bm, corrs = [], [], []
            jsrs = {str(int(t)): [] for t in de.JSR_THRESHOLDS}
            for sd in SEEDS:
                sa, sb = dim_by_arm[arm, ds, sd]
                am.append(mean(sa))
                bm.append(mean(sb))
                c = de.pearson_corr(sa, sb)
                if c is not None:
                    corrs.append(c)
                for t in de.JSR_THRESHOLDS:
                    jsrs[str(int(t))].append(de.compute_jsr(sa, sb, t, t))
            dim_summary[ds][arm] = {
                da: round(mean(am), 2),
                db: round(mean(bm), 2),
                "within_corr": round(mean(corrs), 4) if corrs else None,
                "jsr": {k: round(mean(v), 2) for k, v in jsrs.items()},
            }

    out = {
        "dev_v2_size": DEV_V2_SIZE,
        "dev_v2_arm_summary": arm_summary,
        "dev_v2_stream_stats": stream_stats,
        "dev_v2_contrasts": contrasts,
        "orig_dev_armorm_dims": dim_summary,
    }
    write_json(ROOT / "layer1_report.json", out)
    return out


def run_layer2_blind(*, caller: Callable | None = None, max_workers: int = 12) -> dict[str, Any]:
    """Run CPU Layer 2 Pointwise (H, A) + bidirectional Pairwise (H vs E/A/B) with order-reversal gate."""
    LAYER2_OUT.mkdir(parents=True, exist_ok=True)
    call = caller or de._make_judge_caller(LAYER2_OUT / "cache", max_attempts=12000)

    # 1) Calibration check on 50 items (25 creative_concise + 25 formal_concise) for H vs E
    rng = random.Random(20261224)
    cal_items: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for ds in de.COMPOSITE_DIMS:
        h_rows = read_jsonl(_unit_dir("H", ds, 42) / "eval_generations.jsonl")
        e_rows = read_jsonl(_unit_dir("E", ds, 42) / "eval_generations.jsonl")
        for idx in sorted(rng.sample(range(len(h_rows)), 25)):
            require(h_rows[idx]["id"] == e_rows[idx]["id"], "ID mismatch in calibration")
            cal_items.append((ds, h_rows[idx], e_rows[idx]))

    def _run_pair(item):
        ds, left_row, right_row, pair_tag, seed_tag = item
        pref = PREFERENCE_ATTRIBUTES[ds[4:]]
        fwd = call(
            de.PAIRWISE_TIE_PROMPT,
            f"pair_{pair_tag}_fwd",
            {"question": left_row["query"], "preference": pref, "A": left_row["response"], "B": right_row["response"]},
            de._validate_pairwise,
            seed_tag,
        )
        rev = call(
            de.PAIRWISE_TIE_PROMPT,
            f"pair_{pair_tag}_rev",
            {"question": left_row["query"], "preference": pref, "A": right_row["response"], "B": left_row["response"]},
            de._validate_pairwise,
            seed_tag,
        )
        return fwd, rev

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        cal_res = list(pool.map(_run_pair, [(ds, hr, er, "H_vs_E_cal", 0) for ds, hr, er in cal_items]))
    reversals = sum(
        1
        for fwd, rev in cal_res
        if (fwd["winner"] == "A" and rev["winner"] == "A") or (fwd["winner"] == "B" and rev["winner"] == "B")
    )
    cal_rev_rate = reversals / len(cal_res)
    pairwise_approved = cal_rev_rate < 0.10

    # 2) Pointwise evaluation for H and A (B, E reused read-only from M1c-Decomp; 0% position bias, calibrated kappa=0.965)
    pw_jobs = []
    for arm in ("H", "A", "B", "E"):
        for ds in de.COMPOSITE_DIMS:
            for sd in SEEDS:
                rows = read_jsonl(_unit_dir(arm, ds, sd) / "eval_generations.jsonl")
                for idx, r in enumerate(rows):
                    pw_jobs.append((arm, ds, sd, idx, r))

    m1c_pw_cache = de.ROOT / "layer2_full" / "cache"

    def _eval_pw(job):
        arm, ds, sd, idx, r = job
        body = {"question": r["query"], "preference": PREFERENCE_ATTRIBUTES[ds[4:]], "response": r["response"]}
        if arm in ("B", "E") and m1c_pw_cache.is_dir():
            # Reuse identical prompt+body key from M1c-Decomp cache if present
            from pref_sdpo.replay import fingerprint

            key = fingerprint([de.JUDGE_MODEL, de.POINTWISE_PROMPT, "pw_full", 0, body])
            cached = m1c_pw_cache / f"{key}.json"
            if cached.exists():
                res = de._validate_pointwise(read_json(cached))
                return (arm, ds, sd, idx, len(r["response"]), bool(r["eos_stopped"]), res)
        res = call(de.POINTWISE_PROMPT, "pw_full", body, de._validate_pointwise, 0)
        return (arm, ds, sd, idx, len(r["response"]), bool(r["eos_stopped"]), res)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pw_raw = list(pool.map(_eval_pw, pw_jobs))

    pw_by_unit: dict[tuple[str, str, int], list[tuple[int, bool, dict[str, Any]]]] = {}
    for arm, ds, sd, idx, clen, eos, res in pw_raw:
        pw_by_unit.setdefault((arm, ds, sd), []).append((clen, eos, res))

    pw_summary: dict[str, Any] = {}
    for ds in de.COMPOSITE_DIMS:
        pw_summary[ds] = {}
        for arm in ("A", "B", "E", "H"):
            dims = {d: [] for d in ("quality", "style", "brevity", "overall")}
            jsr4, jsr43 = [], []
            for sd in SEEDS:
                pts = pw_by_unit[arm, ds, sd]
                for d in dims:
                    dims[d].append(mean(x[d] for _, _, x in pts))
                jsr4.append(100.0 * mean(int(x["style"] >= 4 and x["brevity"] >= 4 and x["quality"] >= 4) for _, _, x in pts))
                jsr43.append(100.0 * mean(int(x["style"] >= 4 and x["brevity"] >= 3) for _, _, x in pts))
            pw_summary[ds][arm] = {
                **{d: round(mean(v), 3) for d, v in dims.items()},
                "jsr4_pct": round(mean(jsr4), 2),
                "jsr4_std": round(stdev(jsr4), 2),
                "jsr_4_3_pct": round(mean(jsr43), 2),
            }

    # 3) Full bidirectional Pairwise only if Pairwise calibration passed (<10%); otherwise report Pointwise paired win rate
    pair_summary: dict[str, Any] = {}
    if pairwise_approved:
        for right in ("E", "A", "B"):
            pair_name = f"H_vs_{right}"
            pair_summary[pair_name] = {}
            all_tasks = []
            for ds in de.COMPOSITE_DIMS:
                for sd in SEEDS:
                    h_rows = read_jsonl(_unit_dir("H", ds, sd) / "eval_generations.jsonl")
                    r_rows = read_jsonl(_unit_dir(right, ds, sd) / "eval_generations.jsonl")
                    for idx, (hr, rr) in enumerate(zip(h_rows, r_rows, strict=True)):
                        require(hr["id"] == rr["id"], f"Pairwise ID mismatch {pair_name} {ds} {sd} {idx}")
                        all_tasks.append((ds, sd, idx, hr, rr))

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                pair_res = list(
                    pool.map(_run_pair, [(ds, hr, rr, pair_name, 0) for ds, sd, idx, hr, rr in all_tasks])
                )

            by_ds: dict[str, list[tuple[int, str, str]]] = {ds: [] for ds in de.COMPOSITE_DIMS}
            for (ds, sd, _, _, _), (fwd, rev) in zip(all_tasks, pair_res):
                by_ds[ds].append((sd, fwd["winner"], rev["winner"]))

            for ds, entries in by_ds.items():
                w_rates, l_rates, t_rates, rev_rates = [], [], [], []
                for sd in SEEDS:
                    sub = [(fw, rv) for s, fw, rv in entries if s == sd]
                    wins = sum(1 for fw, rv in sub if (fw == "A" and rv in ("B", "tie")) or (fw == "tie" and rv == "B"))
                    losses = sum(1 for fw, rv in sub if (fw == "B" and rv in ("A", "tie")) or (fw == "tie" and rv == "A"))
                    revs = sum(1 for fw, rv in sub if (fw == "A" and rv == "A") or (fw == "B" and rv == "B"))
                    ties = len(sub) - wins - losses - revs
                    w_rates.append(100.0 * wins / len(sub))
                    l_rates.append(100.0 * losses / len(sub))
                    t_rates.append(100.0 * ties / len(sub))
                    rev_rates.append(100.0 * revs / len(sub))
                pair_summary[pair_name][ds] = {
                    "win_pct": round(mean(w_rates), 2),
                    "loss_pct": round(mean(l_rates), 2),
                    "tie_pct": round(mean(t_rates), 2),
                    "reversal_pct": round(mean(rev_rates), 2),
                    "net_win_pp": round(mean(w_rates) - mean(l_rates), 2),
                }
    else:
        for right in ("E", "A", "B"):
            pair_name = f"H_vs_{right}"
            pair_summary[pair_name] = {}
            for ds in de.COMPOSITE_DIMS:
                w_rates, l_rates, t_rates = [], [], []
                for sd in SEEDS:
                    hl = pw_by_unit["H", ds, sd]
                    rl = pw_by_unit[right, ds, sd]
                    wins = sum(1 for (_, _, h), (_, _, r) in zip(hl, rl, strict=True) if h["overall"] > r["overall"])
                    losses = sum(1 for (_, _, h), (_, _, r) in zip(hl, rl, strict=True) if h["overall"] < r["overall"])
                    ties = len(hl) - wins - losses
                    w_rates.append(100.0 * wins / len(hl))
                    l_rates.append(100.0 * losses / len(hl))
                    t_rates.append(100.0 * ties / len(hl))
                pair_summary[pair_name][ds] = {
                    "mode": "pointwise_paired",
                    "win_pct": round(mean(w_rates), 2),
                    "loss_pct": round(mean(l_rates), 2),
                    "tie_pct": round(mean(t_rates), 2),
                    "reversal_pct": 0.0,
                    "net_win_pp": round(mean(w_rates) - mean(l_rates), 2),
                }

    out = {
        "judge_model": de.JUDGE_MODEL,
        "calibration_reversal_rate": round(cal_rev_rate, 4),
        "pairwise_approved": pairwise_approved,
        "pointwise_summary": pw_summary,
        "pairwise_summary": pair_summary,
    }
    write_json(LAYER2_OUT / "layer2_report.json", out)
    return out


def evaluate_gates() -> dict[str, Any]:
    """Evaluate Go/No-Go criteria P1, P2, P3 from layer1_report.json and layer2_report.json."""
    l1 = read_json(ROOT / "layer1_report.json")
    l2 = read_json(LAYER2_OUT / "layer2_report.json")

    he = l1["dev_v2_contrasts"]["H-E"]
    p1 = (
        he["2d_mean"] >= 0.30
        and he["2d_pos_seeds"] >= 2
        and he["4mean"] >= 0.0
        and he["ols_2d_mean"] > 0.0
    )

    pw = l2["pointwise_summary"]
    pair = l2["pairwise_summary"]["H_vs_E"]
    d_jsr4 = mean(pw[ds]["H"]["jsr4_pct"] - pw[ds]["E"]["jsr4_pct"] for ds in de.COMPOSITE_DIMS)
    d_jsr43 = mean(pw[ds]["H"]["jsr_4_3_pct"] - pw[ds]["E"]["jsr_4_3_pct"] for ds in de.COMPOSITE_DIMS)
    d_brev = mean(pw[ds]["H"]["brevity"] - pw[ds]["E"]["brevity"] for ds in de.COMPOSITE_DIMS)
    net_win = mean(pair[ds]["net_win_pp"] for ds in de.COMPOSITE_DIMS)
    max_rev = max(
        l2["pairwise_summary"][p][ds]["reversal_pct"]
        for p in l2["pairwise_summary"]
        for ds in de.COMPOSITE_DIMS
    )
    p2 = d_jsr4 >= -0.5 and d_jsr43 >= -0.5 and d_brev >= -0.10 and net_win > 0.0 and max_rev < 10.0

    p3 = (
        l1["dev_v2_contrasts"]["H-A"]["2d_mean"] > 0.0
        and l1["dev_v2_contrasts"]["H-B"]["2d_mean"] > 0.0
        and all(
            mean(pw[ds]["H"]["overall"] - pw[ds][ref]["overall"] for ds in de.COMPOSITE_DIMS) > 0.0
            for ref in ("A", "B")
        )
    )

    decision = "APPROVE_M1G" if (p1 and p2 and p3) else ("CAUTION_M1G_075" if p1 else "STOP_KEEP_E")
    out = {
        "P1_dev_v2_extrapolation": p1,
        "P2_blind_joint_satisfaction": p2,
        "P3_beats_A_and_B": p3,
        "metrics": {
            "dev_v2_H_minus_E_2d": he["2d_mean"],
            "dev_v2_H_minus_E_4mean": he["4mean"],
            "dev_v2_H_minus_E_ols_2d": he["ols_2d_mean"],
            "blind_H_minus_E_jsr4_pp": round(d_jsr4, 2),
            "blind_H_minus_E_jsr43_pp": round(d_jsr43, 2),
            "blind_H_minus_E_brevity": round(d_brev, 3),
            "blind_H_vs_E_net_win_pp": round(net_win, 2),
            "max_pairwise_reversal_pct": round(max_rev, 2),
        },
        "decision": decision,
    }
    write_json(ROOT / "m1f_decision.json", out)
    return out


def submit_gpu() -> str:
    return submit_job(
        "qwen2_hs2_m1f",
        [sys.executable, "-B", "-m", "pref_sdpo.m1f", "run-gpu"],
        profile=PROFILE,
        walltime="01:30:00",
        output=ROOT / "job_%j.log",
        snapshot=snapshot(),
    )


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage M1f: H blind evaluation and dev_v2 extrapolation")
    p.add_argument("action", choices=("build-dev-v2", "run-gpu", "submit-gpu", "summarize-l1", "blind-eval", "decide"))
    args = p.parse_args(argv)
    if args.action == "build-dev-v2":
        rows = build_dev_v2_manifest()
        print(f"dev_v2 ready: {len(rows)} items at {DEV_V2}")
    elif args.action == "run-gpu":
        out = run_gpu()
        print("Layer 1 complete:", out["dev_v2_contrasts"]["H-E"])
    elif args.action == "submit-gpu":
        print(submit_gpu())
    elif args.action == "summarize-l1":
        out = summarize_layer1()
        print("Layer 1 summary:", out["dev_v2_contrasts"]["H-E"])
    elif args.action == "blind-eval":
        out = run_layer2_blind()
        print("Layer 2 complete:", out["pairwise_summary"]["H_vs_E"])
    elif args.action == "decide":
        out = evaluate_gates()
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
