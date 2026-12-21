"""Read-only audit of M1 artifacts and deterministic development split."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import random
from pathlib import Path

import torch

from pref_sdpo.datasets import _norm_text, load_helpsteer2_split, load_anchor_pool
from pref_sdpo.m1_gate import (BACKBONE, CACHE, OUTPUTS, OUT_ROOT, SIM_MODEL, STREAMS,
                               CachedSimulator, read_json, read_jsonl, replay_feedback)

DEV = OUTPUTS / "_m1a_v4_dev"
MANIFEST = DEV / "manifests/dev.json"
SEEDS = (42, 123, 456)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def make_manifest():
    if MANIFEST.exists():
        return load_dev(MANIFEST, STREAMS[0])
    excluded = set()
    for seed in SEEDS:
        split = load_helpsteer2_split(STREAMS[0], seed, num_train=100)
        excluded.update(_norm_text(r["query"]) for r in split["train"] + split["test"])
    for path in OUTPUTS.rglob("interactions.jsonl"):
        if DEV not in path.parents and any(x.startswith("hs2_") for x in path.parts):
            excluded.update(_norm_text(r["query"]) for r in read_jsonl(path))
    rows = []
    for r in read_json(Path("data/helpsteer2/helpsteer2_train_queries.json")):
        text = r["question"].strip()
        if _norm_text(text) not in excluded:
            rows.append(dict(id=f"train:{r['index']}", raw_index=int(r["index"]), query=text))
            excluded.add(_norm_text(text))
    rows = random.Random(20261215).sample(rows, 200)
    write_json(MANIFEST, dict(seed=20261215, rows=rows, sha256=digest(rows)))
    return rows


def load_dev(path, dataset):
    data = read_json(Path(path))
    rows = data["rows"]
    if len(rows) != 200 or digest(rows) != data["sha256"] or len({_norm_text(r["query"]) for r in rows}) != 200:
        raise ValueError("Invalid development manifest")
    pool = {f"train:{r['index']}": r["question"].strip()
            for r in read_json(Path("data/helpsteer2/helpsteer2_train_queries.json"))}
    if any(pool.get(r["id"]) != r["query"] for r in rows):
        raise ValueError("Development data must be drawn from train")
    for seed in SEEDS:
        split = load_helpsteer2_split(dataset, seed, num_train=100)
        if {_norm_text(r["query"]) for r in rows} & {_norm_text(r["query"]) for r in split["train"] + split["test"]}:
            raise ValueError("Development overlap")
    return [dict(r, attribute=dataset[4:]) for r in rows]


def optimizer_steps(folder):
    state = torch.load(folder / "optimizer_state.pt", map_location="cpu", weights_only=True, mmap=True)
    steps = int(state["scheduler"]["last_epoch"])
    counts = {int(x["step"]) for x in state["optimizer"]["state"].values()}
    if counts != ({steps} if steps else set()):
        raise ValueError("Scheduler and optimizer disagree")
    return steps


def reconstruct(rows, seed, anchors, grasp=False):
    rng = random.Random(seed)
    draws = mismatches = late = updates = 0
    for i, current in enumerate(rows):
        for _ in range(3):
            hist = rng.sample(rows[:i], min(3, i))
            active = [r for r in hist if not grasp or r["rtv_passed"]]
            diff = sum(r["active_rubric"] != current["active_rubric"] for r in active)
            mismatches += diff
            draws += len(active)
            if i >= 40:
                late += diff
            if current["active_rubric"] and (not grasp or current["rtv_passed"] or active):
                rng.choice(range(anchors))
                updates += 1
    return dict(history=draws, changed=mismatches, changed_last10=late, steps=updates,
                rng=json.loads(json.dumps(rng.getstate())))


def audit_one(ds, seed, method, split, anchors, sim):
    path = OUT_ROOT / ds / method / f"seed_{seed}"
    train = read_json(path / "train_summary.json")
    c = train["config"]
    issues = []
    result = dict(path=str(path), issues=issues, config_hash=digest(c))
    if (train["backbone"], train["dataset"], train["seed"], train["method"]) != (BACKBONE, ds, seed, method):
        issues.append("identity")
    if any(train[k] for k in ("nan_count", "empty_response_count", "think_leak_count")) or c["max_new_tokens"] != 256:
        issues.append("health/budget")
    ev = read_json(path / "eval_summary.json")
    if ev["num_eval"] != 447 or ev["uses_memory_prompt"]:
        issues.append("eval")
    if method == "base":
        return result
    if any(c.get(k) != v for k, v in dict(max_rounds=50, lora_r=8, lora_alpha=16,
           lora_dropout=.05, lr=5e-5, steps_per_round=3, replay_k=3, sim_model=SIM_MODEL,
           offline_mock_sim=False, beta_kl=.015, beta_anc=.03).items()):
        issues.append("protocol")
    ck = path / "checkpoints"
    rows = read_jsonl(path / "interactions.jsonl")
    if ([r["query"] for r in rows] != [r["query"] for r in split["train"][:50]]
            or [r["round"] for r in rows] != list(range(1, 51)) or train["rounds_completed"] != 50):
        issues.append("split")
    start = sim.parse_failures
    for row in rows:
        actual, used = replay_feedback(sim, method, row, split["attribute"])
        if actual != used or not all(s.strip() for s in row["student_rollouts"]):
            issues.append("feedback")
            break
        if row.get("teacher_rollouts"):
            expected = hashlib.sha256(row["active_rubric"].strip().encode()).hexdigest()[:12]
            if not (row["teacher_rubric_hash"] == row["active_rubric_hash"] == expected):
                issues.append("teacher")
    if sim.parse_failures != start:
        issues.append("parse")
    result["steps"] = optimizer_steps(ck)
    result["weight_sha256"] = file_hash(ck / "round_050.pt")
    state = read_json(ck / "resume_state.json")
    if not state.get("python_rng_state") or not (ck / "rng_state.pt").is_file():
        issues.append("missing RNG")
    else:
        rng = torch.load(ck / "rng_state.pt", map_location="cpu", weights_only=True)
        if any(rng.get(k) is None for k in ("torch", "cuda")):
            issues.append("incomplete RNG")
        rec = reconstruct(rows, seed, anchors, method == "grasp_rtv")
        if rec.pop("rng") != state["python_rng_state"] or rec["steps"] != result["steps"]:
            issues.append("replay reconstruction")
        result.update(replay=rec)
        if method == "grasp_rtv" and rec["changed"]:
            issues.append("RTV history and supervision differ")
    return result


def audit():
    make_manifest()
    sim = CachedSimulator(api_mode="openai_compat", model=SIM_MODEL, cache_dir=CACHE)
    units, diagnostic = {}, {}
    for seed in SEEDS:
        split = load_helpsteer2_split(STREAMS[0], seed, num_train=100)
        anchors = len(load_anchor_pool(exclude_queries=[r["query"] for r in split["train"] + split["test"]]))
        for ds in STREAMS:
            split = load_helpsteer2_split(ds, seed, num_train=100)
            for method in ("base", "online_dpo", "grasp_rtv", "pref_sdpo"):
                try:
                    u = audit_one(ds, seed, method, split, anchors, sim)
                except (KeyError, ValueError, OSError, LookupError) as exc:
                    u = dict(issues=[str(exc)])
                store = diagnostic if method == "pref_sdpo" else units
                store[f"{ds}/{method}/seed_{seed}"] = u
    reuse = {m: not any(u["issues"] for k, u in units.items() if k.split("/")[1] == m)
             for m in ("base", "online_dpo", "grasp_rtv")}
    data = dict(units=units, reuse=reuse, diagnostics=diagnostic, manifest=read_json(MANIFEST)["sha256"],
                feedback_cache_hits=sim.cache_hits, failed=sim.parse_failures)
    write_json(DEV / "baseline_audit/baseline_reuse_audit.json", data)
    print(reuse, Counter(i for u in units.values() for i in u["issues"]), "feedback", sim.cache_hits)
    print("V3 diagnostics", Counter(i for u in diagnostic.values() for i in u["issues"]),
          sum(u.get("replay", {}).get("changed_last10", 0) for u in diagnostic.values()))


if __name__ == "__main__":
    audit()


def reserve_attempt(path, stage, limit, global_limit=4000, *, enforce=False):
    """Record network attempts, including retries, across both workers.

    By default this records without blocking; set enforce=True or
    PREF_V4_ENFORCE_BUDGET=1 to restore hard-stop behavior.
    """
    import fcntl
    import os
    import sys

    with Path(path).open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        attempts = Counter(json.loads(line)["stage"] for line in f if line.strip())
        total = sum(attempts.values())
        over_stage = attempts[stage] >= limit
        over_global = total >= global_limit
        if over_stage or over_global:
            strict = enforce or os.getenv("PREF_V4_ENFORCE_BUDGET") == "1"
            if strict:
                raise RuntimeError("V4 simulation budget exhausted")
            if attempts[stage] == limit or total == global_limit:
                print(
                    f"[v4_audit][advisory] stage={stage} attempt={attempts[stage]+1}/{limit} "
                    f"global={total+1}/{global_limit} (record-only, not blocking)",
                    file=sys.stderr,
                    flush=True,
                )
        record = {"stage": stage, "attempt": attempts[stage] + 1}
        if over_stage or over_global:
            record["over_limit"] = True
        f.write(json.dumps(record) + "\n")
        f.flush()


def adapter_diagnostics(folder):
    """Frobenius norms of 2BA and consecutive differences without dense BA matrices."""
    prev = None
    result = []
    metrics = read_jsonl(folder / "step_metrics.jsonl")
    for step in range(10, 51, 10):
        cur = torch.load(folder / f"checkpoints/round_{step:03d}.pt", map_location="cpu",
                         weights_only=True, mmap=True)["lora_state_dict"]
        norm = old = cross = 0.
        for name in cur:
            if not name.endswith("lora_A"):
                continue
            bname = name[:-1] + "B"
            a, b = cur[name].double(), cur[bname].double()
            norm += float(((a @ a.T) * (b.T @ b)).sum())
            if prev:
                x, y = prev[name].double(), prev[bname].double()
                old += float(((x @ x.T) * (y.T @ y)).sum())
                cross += float(((x @ a.T) * (y.T @ b)).sum())
        prev = cur
        rows = [r for r in metrics if step - 10 < r["round"] <= step and r["updated"]]
        result.append(dict(round=step, norm=2*norm**.5, change=2*max(0, norm+old-2*cross)**.5,
                           cumulative_lr=sum(r["effective_lr"] for r in rows),
                           diagnostics=[d for r in rows for d in r["diagnostics"]]))
    write_json(folder / "internalization.json", result)
