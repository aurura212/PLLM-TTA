"""Locked M1e progressive distillation."""

from __future__ import annotations

import fcntl
import hashlib
import io
import math
import sys
import time
from dataclasses import dataclass
from math import cos, fsum, pi
from pathlib import Path
from statistics import mean

from pref_sdpo import gpu_guard as guard
from pref_sdpo import guard_checkpoint as checkpoint
from pref_sdpo import m1b, m1c
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.m0g_qual import snapshot
from pref_sdpo.replay import fingerprint, source_digest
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
    write_json,
)
from pref_sdpo.v4_gpu import evaluate_streams, valid_generation

ROOT = DEV.parent / "_m1e_progressive_distillation"
M1B_RUNS = m1b.ROOT / "resume_121996"
M1C_RUNS = m1c.ROOT / "runs"
DOC = Path("Pref-SDPO/experiment_steps/Stage_M1e_progressive_distillation")
QUAL = "qwen2_hs2_m1e_qual"
PROD = "qwen2_hs2_m1e"
PROD_BUDGET_HOURS = 8.0
CMD = (sys.executable, "-B", "-m", "pref_sdpo.m1e")


eta = [
    5e-5 * ((s + 1) / 10 if s < 10 else 0.2 + 0.8 * (1 + cos(pi * (s - 10) / 140)) / 2) for s in range(150)
]
W = [fsum(eta[3 * i : 3 * i + 3]) for i in range(50)]
T = fsum(W)
b = [fsum(W[:i]) / T for i in range(51)]
J = [min(1.0, max(0.0, (r - 11) / 19)) for r in range(1, 51)]


def rho(v):
    return fsum(w * x for w, x in zip(W, v)) / T


I = [rho(J)] * 50
K = []
for a, z in zip(b, b[1:]):
    q = fsum(x * max(0.0, min(1 - a, v) - max(1 - z, u)) for u, v, x in zip(b, b[1:], J)) / (z - a)
    K.append(0.0 if q < 1e-12 else 1.0 if q > 1 - 1e-12 else q)
H = [1.0] * 50
assert max(abs(rho(v) - rho(J)) for v in (I, K)) < 1e-12
assert all(1 >= x >= y >= 0 for x, y in zip(K, K[1:]))

SCHEDULES = dict(
    zip(("StudentOnlyJSD", "FixedJSD", "ProgressiveJSD", "ReverseJSD"), map(tuple, (H, I, J, K)))
)
IDS = dict(zip(SCHEDULES, "HIJK"))


@dataclass
class ProgressiveJSD(UnitSpec):
    fixed_arm: str = ""
    producer_digest: str = ""
    schedule_id: str = ""
    schedule_hash: str = ""
    diagnostic_arm: str = ""


def validate(spec):
    arm = spec.fixed_arm
    require(
        tuple(SCHEDULES[arm]) == tuple(dict(H=H, I=I, J=J, K=K)[IDS[arm]])
        and all(0 <= v <= 1 for v in SCHEDULES[arm]),
        "Schedule bounds",
    )
    require(
        spec.schedule_id == IDS[arm]
        and spec.schedule_hash == fingerprint(SCHEDULES[arm])
        and spec.task_kl_scope == "teacher_only"
        and spec.steps_per_round == 3
        and 1 <= spec.max_rounds <= 50
        and spec.lr == 5e-5
        and spec.weight_decay == 0.01
        and spec.grad_clip == 1.0
        and spec.jsd_scale == 2.0
        and spec.beta_kl == 0.015
        and spec.beta_anc == (0.0 if spec.diagnostic_arm else 0.03)
        and spec.weighting == "uniform"
        and spec.replay_k == 3
        and spec.backbone == BACKBONE
        and spec.max_new_tokens == 256
        and (spec.lora_r, spec.lora_alpha, spec.lora_dropout) == (8, 16, 0.05)
        and spec.teacher_support_weight == 1 - SCHEDULES[arm][0]
        and not getattr(spec, "dynamic_student_mode", ""),
        "Invalid M1e schedule",
    )


def student_weight(spec, r):
    if not 1 <= r <= spec.max_rounds:
        raise ValueError("Round outside schedule")
    return SCHEDULES[spec.fixed_arm][r - 1]


def units(root: Path, rounds: int = 50, *, save_every: int = 10, seeds=SEEDS) -> list[ProgressiveJSD]:
    return [
        ProgressiveJSD(
            backbone=BACKBONE,
            dataset=ds,
            method="pref_sdpo",
            seed=seed,
            output_dir=str((root / arm / ds / str(seed)).resolve()),
            fixed_arm=arm,
            schedule_id=IDS[arm],
            schedule_hash=fingerprint(cfg),
            producer_digest=m1b.producer(seed),
            reuse_profile_from=str(m1b.source(ds, seed).resolve()),
            teacher_support_weight=1 - cfg[0],
            task_kl_scope="teacher_only",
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
        for arm, cfg in SCHEDULES.items()
    ]


PROBES = (1, 10, 20, 30, 40, 50)


def measure(params, backward, branches="TS"):
    """Replay the identical dropout stream, retaining the caller's gradient buffers."""
    import torch

    from pref_sdpo import repro
    from pref_sdpo.gpu_guard import require_gpu_guard

    device = params[0].device
    require_gpu_guard(device, locked=True)
    state = repro.state()
    saved = [p.grad for p in params]
    grads = {}
    try:
        for key in branches:
            repro.restore(state)
            for p in params:
                p.grad = None
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                backward(key)
            grads[key] = torch.cat([p.grad.detach().flatten().float() for p in params])
    finally:
        for p, grad in zip(params, saved):
            p.grad = grad
        repro.restore(state)
    norms = {k: float(v.norm()) for k, v in grads.items()}
    require(all(math.isfinite(x) and x > 0 for x in norms.values()), "Invalid probe norms")
    metrics = {f"norm_{k}": v for k, v in norms.items()}
    for pair in ("TS", "CS", "CT"):
        a, b = pair
        if a in grads:
            metrics["cos_" + pair] = float(torch.dot(grads[a], grads[b])) / (norms[a] * norms[b])
    return metrics, grads


def probe(c, model, tokenizer, device, batch, params, r, branches="TS"):
    from pref_sdpo.batched_ops import execute_batched_optimizer_step

    def backward(key):
        ok, _, _, _ = execute_batched_optimizer_step(
            model,
            tokenizer,
            c.model_family,
            sample_record=batch[0],
            batch=batch,
            method="teacher_sft" if key == "C" else "pref_sdpo",
            current_rubric=batch[0]["active_rubric"],
            confidence_weight=batch[0]["confidence_weight"],
            device=device,
            seed=c.spec.seed,
            round_idx=r,
            attempt=0,
            actual_steps=3 * (r - 1),
            effective_lr=c.optimizer.param_groups[0]["lr"],
            beta_kl=0.0,
            beta_anc=0.0,
            teacher_support_weight=float(key == "T"),
            weighting="uniform",
            attention_policy=c.spec.attention_policy,
            v4=True,
            historical_probe=True,
            max_tokens_per_microbatch=3072,
            max_seqs_per_microbatch=8,
            task_kl_scope="teacher_only",
        )
        require(ok, "Missing probe backward")

    return measure(params, backward, branches)


def virtual_step(optimizer, gradient):
    """AdamW on detached copies including moments and step counters."""
    import copy

    import torch

    opt = copy.deepcopy(optimizer)
    (group,) = opt.param_groups
    params = group["params"]
    before = torch.cat([p.detach().flatten().float() for p in params])
    for p, g in zip(params, gradient.split([p.numel() for p in params])):
        p.grad = g.reshape_as(p).to(p)
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    delta = torch.cat([p.detach().flatten().float() for p in params]) - before
    b1, b2 = group["betas"]
    t = int(opt.state[params[0]]["step"])

    def direction(p):
        state = opt.state[p]
        m = state["exp_avg"].float() / (1 - b1**t)
        v = state["exp_avg_sq"].float() / (1 - b2**t)
        return (m / (v.sqrt() + group["eps"])).flatten()

    rms = float(torch.cat([direction(p) for p in params]).norm()) / math.sqrt(delta.numel())
    return delta, rms


DIAG = PROD + "_diag"
HISTORY = {"A": M1B_RUNS / "SFT", "E": M1C_RUNS / "Mixed50JSD_TeacherKL"}
ROUNDS = (0, 10, 20, 30, 40, 50)


def historical_files(arm, ds, r, seed=42):
    folder = HISTORY[arm] / ds / str(seed) / "checkpoints"
    pointer = folder / f"round_{r:03d}.pt"
    path = pointer.resolve(strict=True)
    opt = path.with_name("optimizer_state.pt")
    require(
        pointer.is_symlink()
        and path.parent.parent == folder.resolve()
        and path.parent.name.startswith("state-")
        and path.name == pointer.name
        and opt.is_file()
        and not opt.is_symlink(),
        "Checkpoint generation mismatch",
    )
    return path, opt


def schedule_data():
    return dict(
        lr=eta,
        total=T,
        arms={
            arm: dict(id=IDS[arm], values=list(v), sha256=fingerprint(v), rho=rho(v))
            for arm, v in SCHEDULES.items()
        },
    )


def audit():
    from pref_sdpo import m1d

    locked = {
        str(m1d.ROOT / "audit.json"): "ca463245d6ff17068744d41a02600882d053acd073620cf9a652ca2e5673b122",
        str(m1d.ROOT / "report.json"): "d66cac25eab53cf50cf05207de7745ca68cdd100cfcaaa307efe6f4ec784dea7",
    }
    for name, digest in locked.items():
        require(guard.sha(Path(name)) == digest, name)
    previous = read_json(m1d.ROOT / "audit.json")
    require(len(previous["locked_files"]) == 5, "M1d lock count")
    locked.update(previous["locked_files"])
    for name, digest in locked.items():
        require(guard.sha(Path(name)) == digest, name)
    require(previous == m1d.audit(), "Recursive audit drift")
    a_scores = {
        ("A", seed, ds): read_json(HISTORY["A"] / ds / str(seed) / "eval_summary.json")["metrics"][
            "armorm_if_100"
        ]
        for ds in STREAMS
        for seed in SEEDS
    }
    require(
        tuple(round(x, 6) for x in m1d._baseline_summary_means(a_scores, "A")) == (66.233333, 68.1675),
        "A baseline drift",
    )
    inputs = [
        Path("data/helpsteer2/helpsteer2_train_queries.json"),
        Path("data/UltraFeedback_ultrachat.json"),
    ]
    for name in ("Qwen2-7B-Instruct", "ArmoRM-Llama3-8B-v0.1"):
        folder = Path("/data/zhujiajun/LLM") / name
        shards = set(read_json(folder / "model.safetensors.index.json")["weight_map"].values())
        require(len(shards) == 4 and shards == {f.name for f in folder.glob("*.safetensors")}, name)
        inputs.extend(folder / f for f in shards)
        for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            require((folder / filename).is_file(), filename)
        inputs.extend(f for f in folder.iterdir() if f.suffix in (".json", ".py", ".txt"))
    for ds in STREAMS:
        for seed in SEEDS:
            for base in (*HISTORY.values(), M1B_RUNS / "Teacher"):
                inputs.append(base / ds / str(seed) / "eval_summary.json")
            inputs.extend(
                m1b.source(ds, seed) / (name + ".jsonl")
                for name in ("interactions", "compile_history", "teacher_support", "replay_audit")
            )
        for arm in HISTORY:
            for r in ROUNDS[1:]:
                inputs.extend(historical_files(arm, ds, r))
    hashes = {str(f): guard.sha(f) for f in sorted(inputs)}
    for ds in STREAMS:
        for arm in HISTORY:
            for r in ROUNDS[1:]:
                for path in historical_files(arm, ds, r):
                    state = read_json(path.parent / "resume_state.json")
                    require(
                        state["last_completed_round"] == r and state["files"][path.name] == hashes[str(path)],
                        f"Damaged historical snapshot {path}",
                    )
    specs = units(ROOT / "runs")
    for u in specs:
        validate(u)
    require(len({u.unit_id for u in specs}) == 48, "Unit identity collision")
    return dict(
        locked_files=locked,
        protocol=guard.sha(DOC / "01_instruction.md"),
        source=source_digest(),
        schedule=fingerprint(schedule_data()),
        inputs=hashes,
        baselines=previous["reused_baselines"],
        means=previous["baseline_means"],
        units={u.unit_id: u.schedule_hash for u in specs},
    )


def fast_audit_check():
    data = read_json(ROOT / "audit.json")
    require(
        data["source"] == source_digest() and data["protocol"] == guard.sha(DOC / "01_instruction.md"),
        "Source or protocol drift",
    )
    require(
        fingerprint(read_json(ROOT / "schedule.json")) == data["schedule"] == fingerprint(schedule_data()),
        "Schedule drift",
    )
    for name, digest in data["locked_files"].items():
        require(guard.sha(Path(name)) == digest, name)
    return data


def diagnostic_metrics(opt, grads, lam):
    import torch

    vectors = dict(grads, mix=(1 - lam) * grads["T"] + lam * grads["S"])
    deltas = {}
    result = {}
    for key, vector in vectors.items():
        delta, rms = virtual_step(opt, vector)
        deltas[key] = delta
        result[key] = dict(
            norm=float(vector.norm()),
            clipped=float(vector.norm().clamp(max=1)),
            update=float(delta.norm()),
            rms=rms,
        )
    mix = deltas["mix"]
    denom = mix.square().sum()
    for key in grads:
        result[key].update(
            grad_projection=float(torch.dot(vectors[key], mix) / denom),
            update_projection=float(torch.dot(deltas[key], mix) / denom),
        )
    for key in ("C", "T"):
        for field in ("norm", "clipped"):
            result[key][field + "_over_S"] = result[key][field] / result["S"][field]
    require(all(math.isfinite(x) for row in result.values() for x in row.values()), "Invalid simulation")
    return result


def diagnose_slots(slots, model, tokenizer, device):
    import torch

    from pref_sdpo import repro
    from pref_sdpo.gpu_guard import require_gpu_guard
    from pref_sdpo.lora import bind_lora_parameters, load_state_dict_into_param_dict

    require_gpu_guard(device, locked=True)
    guard_entry(DIAG)
    require(
        len(slots) == 8
        and {(c.spec.diagnostic_arm, c.spec.dataset) for c in slots}
        == {(a, d) for a in HISTORY for d in STREAMS},
        "Diagnostic coverage",
    )
    locked = read_json(ROOT / "audit.json")["inputs"]

    def load_copy(path):
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == locked[str(path)], "Historical input drift")
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    results = []
    for r in ROUNDS:
        for c in slots:
            guard.boundary()
            arm, ds = c.spec.diagnostic_arm, c.spec.dataset
            if r:
                path, opt = historical_files(arm, ds, r)
                state = load_copy(path)
                load_state_dict_into_param_dict(c.param_dict, state.get("lora_state_dict", state))
                payload = load_copy(opt)
                require(
                    payload["scheduler"]["last_epoch"] == 3 * r == payload["round"] * 3
                    and {int(x["step"]) for x in payload["optimizer"]["state"].values()} == {3 * r},
                    "AdamW step mismatch",
                )
                c.optimizer.load_state_dict(payload["optimizer"])
                del state, payload
            params = bind_lora_parameters(model, c.param_dict)
            model.train()
            repro.seed(c.spec.seed)
            torch.manual_seed(c.spec.seed)
            n = max(1, r)
            records = [
                x
                for x in read_jsonl(c.reused_dir / "replay_audit.jsonl")
                if x["round"] == n and x["attempt"] == 0
            ]
            batch = [c.source_rows[x["source_round"] - 1] for x in records]
            require(len(batch) == min(n, 4) and batch[0]["round"] == n, "Diagnostic replay")
            metrics, grads = probe(c, model, tokenizer, device, batch, params, n, "CTS")
            lam = J[n - 1]
            simulation = diagnostic_metrics(c.optimizer, grads, lam)
            del grads
            results.append(
                dict(
                    arm=arm,
                    dataset=ds,
                    seed=c.spec.seed,
                    round=r,
                    replay_keys=[x["key"] for x in records],
                    lambda_r=lam,
                    lr=c.optimizer.param_groups[0]["lr"],
                    simulation=simulation,
                    **metrics,
                )
            )
            print("M1e-0", arm, ds, r, metrics, flush=True)
    data = dict(
        source=source_digest(), audit=guard.sha(ROOT / "audit.json"), job=guard.home().name, rows=results
    )
    write_json(ROOT / "m1e0_grad_diag.json", data)
    return {}


def diag_worker():
    from dataclasses import replace

    folder = guard_entry(DIAG)
    fast_audit_check()
    specs = [
        replace(u, diagnostic_arm="A" if u.schedule_id == "H" else "E", beta_anc=0.0)
        for u in units(folder / "diagnostic", seeds=(42,))
        if u.schedule_id in "HI"
    ]
    run_train(specs)


def guard_entry(profile: str) -> Path:
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=STREAMS[0])
    folder = guard.home()
    require(
        guard.read(folder / "config.json")["config"] == guard.config(profile),
        "Wrong M1e workload",
    )
    return folder


def run_train(specs: list[ProgressiveJSD], *, stop_after_round: int = 0) -> dict:
    """Run progressive training without loading unused Qwen3-Embedding."""
    from pref_sdpo.resident_engine import EngineConfig, run_resident_queue
    from pref_sdpo.v4 import OUTPUTS

    if not specs:
        return {}
    guard.require_gpu_guard("cuda:0", backbone=BACKBONE, dataset=specs[0].dataset)
    cfg = EngineConfig(
        backbone=BACKBONE,
        device="cuda:0",
        num_slots=8,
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


def log_supervision(c, batch, step):
    from pref_sdpo.replay import append_record

    records = c.support.pending[-len(batch) :]
    for item, rec, tokens in zip(batch, records, step["response_tokens"], strict=True):
        require(item["round"] == rec["source_round"] and len(tokens) == 2, "Invalid replay slot")
        append_record(
            c.out_dir / "supervision_audit.jsonl",
            dict(
                rec,
                student_sha=fingerprint(item["student_rollouts"]),
                teacher_sha=fingerprint(item["teacher_rollouts"]),
                profile_sha=fingerprint(item["active_rubric"]),
                confidence=item["confidence_weight"],
                lambda_r=step["lambda_r"],
                anchor_id=step["anchor_id"],
                student_tokens=tokens[0],
                teacher_tokens=tokens[1],
            ),
        )


def verify_train(u):
    validate(u)
    summary = m1c.verify_train(u)
    p = Path(u.output_dir)
    n = u.max_rounds
    rows = read_jsonl(p / "interactions.jsonl")
    steps = read_jsonl(p / "step_metrics.jsonl")
    probes = read_jsonl(p / "grad_probes.jsonl")
    require(
        [x["round"] for x in probes] == [r for r in PROBES if r <= n]
        and all(x["norm_T"] > 0 and x["norm_S"] > 0 and abs(x["cos_TS"]) <= 1.00001 for x in probes),
        "Invalid probe records",
    )
    for i, step in enumerate(steps):
        r = i // 3 + 1
        lam = student_weight(u, r)
        require(
            step["round"] == r
            and step["attempt"] == i % 3
            and step["optimizer_step"] == i + 1
            and step["updated"]
            and abs(step["effective_lr"] - eta[i]) < 1e-12
            and step["lambda_r"] == lam
            and step["loss_kl_student"] == 0
            and (lam != 0 or step["weighted_jsd_student"] == 0)
            and (lam != 1 or step["weighted_jsd_teacher"] == 0)
            and all(math.isfinite(x) for x in step.values() if isinstance(x, float)),
            "Step mismatch",
        )
    records = read_jsonl(p / "supervision_audit.jsonl")
    require(len(records) == 3 * sum(min(4, r) for r in range(1, n + 1)), "Replay count")
    for x, rec in zip(records, read_jsonl(p / "replay_audit.jsonl"), strict=True):
        item = rows[rec["source_round"] - 1]
        step = steps[rec["optimizer_step"] - 1]
        require(
            all(x[k] == v for k, v in rec.items())
            and x["lambda_r"] == step["lambda_r"]
            and x["anchor_id"] == step["anchor_id"]
            and x["confidence"] == item["confidence_weight"]
            and x["teacher_sha"] == fingerprint(item["teacher_rollouts"]) == rec["teacher_rollout_hash"]
            and x["profile_sha"] == fingerprint(item["active_rubric"])
            and x["student_sha"] == fingerprint(item["student_rollouts"])
            and min(x["student_tokens"], x["teacher_tokens"]) > 0,
            "Supervision mismatch",
        )
    return summary


def eval_binding(folder, items, digest):
    from pref_sdpo.eval_main import DEFAULT_ARMORM_PATH

    train = read_json(folder / "train_summary.json")
    path = Path(train["checkpoint_path"]).resolve(strict=True)
    state = read_json(path.parent / "resume_state.json")
    sha = guard.sha(path)
    require(state["files"][path.name] == sha, "LoRA hash mismatch")
    return dict(
        source=digest,
        model=train["backbone"],
        lora=sha,
        train=fingerprint(train),
        items=fingerprint(items),
        generation_batch=200,
        max_new_tokens=256,
        rm=str(DEFAULT_ARMORM_PATH),
        rm_batch=64,
    )


def check_eval(folder, ds, items, digest, limit):
    from pref_sdpo.eval_main import DEFAULT_ARMORM_PATH

    rows = read_jsonl(folder / "eval_generations.jsonl")
    meta = read_json(folder / "eval_gen_meta.json")
    train = read_json(folder / "train_summary.json")
    require(
        all(meta[k] == train[k] for k in ("dataset", "backbone", "method", "seed"))
        and len(rows) == meta["num_eval"] == len(items)
        and meta["max_new_tokens"] == 256
        and not meta["uses_memory_prompt"]
        and not meta["think_leak_count"],
        "Evaluation metadata drift",
    )
    empty = []
    for x, item in zip(rows, items):
        require(
            x["id"] == item["id"]
            and x["eval_prompt"] == x["query"] == item["query"]
            and not x["uses_memory_prompt"]
            and x["attribute"] == item["attribute"],
            "Evaluation item drift",
        )
        if not x["response"].strip():
            require(limit == 50 and x["eos_stopped"], "Invalid empty response")
            empty.append(x["id"])
    require(len(empty) <= 2, "Too many curve exceptions")
    key = fingerprint(
        [guard.sha(folder / "eval_generations.jsonl"), ds[4:], str(DEFAULT_ARMORM_PATH), 64, digest]
    )
    require((folder / ".score" / key).is_dir(), "Score provenance drift")
    return empty


def contrasts(scores):
    from pref_sdpo import m1d

    pairs = "JI JK JH HB HE JB JE IB IE KI KB EB".split()
    out = {}
    for a, b in pairs:
        stats = m1d._contrast_summary(lambda seed, ds: scores[a, seed, ds] - scores[b, seed, ds])
        stats["pass"] = (m1d._supports_vs_b if b == "B" else m1d._supports_incremental)(stats)
        stats["same_sign_2d"] = stats["mean"][2] * stats["mean"][3] > 0
        out[a + "-" + b] = stats

    def passed(k):
        return out[k]["pass"]

    practical = passed("J-B") and passed("J-E")
    return out, dict(
        primary=passed("J-I"),
        direction=passed("J-I") and passed("J-K"),
        early_teacher=passed("J-H"),
        practical=practical,
        simple_candidate=passed("H-B") and passed("H-E"),
        recommendation="J" if practical and passed("J-I") else "E",
    )


def report():
    import csv

    from pref_sdpo import decomp_eval, m1d

    fast_audit_check()
    diag = check_diag()
    specs = units(ROOT / "runs")
    metrics, exceptions = evaluations(specs, False, False)
    old = [u for u in m1b.units(M1B_RUNS, 50) if u.fixed_arm == "Teacher"]
    old += [u for u in m1c.units(M1C_RUNS, 50) if u.fixed_arm == "Mixed50JSD_TeacherKL"]
    letters = dict(IDS, Teacher="B", Mixed50JSD_TeacherKL="E")
    scores, samples, curves, probes, supervision = {}, {}, {}, {}, {}
    table = []
    for u in old + specs:
        p = Path(u.output_dir)
        arm = letters[u.fixed_arm]
        key = (arm, u.seed, u.dataset)
        if arm in "BE":
            metrics[u.unit_id] = {
                str(n): read_json((p if n == 50 else p / "curve" / str(n)) / "eval_summary.json")["metrics"]
                for n in ROUNDS[1:]
            }
        else:
            probes[u.unit_id] = read_jsonl(p / "grad_probes.jsonl")
            records = read_jsonl(p / "supervision_audit.jsonl")
            supervision[u.unit_id] = {}
            for name, field, weight in (
                ("teacher", "teacher_tokens", lambda x: 1 - x),
                ("student", "student_tokens", lambda x: x),
            ):
                supervision[u.unit_id][name] = dict(
                    tokens=sum(x[field] for x in records),
                    mass=fsum(
                        eta[x["optimizer_step"] - 1]
                        * 2
                        * x["confidence"]
                        * weight(x["lambda_r"])
                        / min(4, x["round"])
                        for x in records
                    )
                    / T,
                )
        m = metrics[u.unit_id]
        curves[u.unit_id] = curve = m1b.learning_curve(p, u.dataset, m)
        require(
            valid_generation(p, read_json(p / "train_summary.json"), load_dev(MANIFEST, u.dataset)),
            "Pairing error",
        )
        samples[key] = decomp_eval.extract_unit_item_scores(p, u.dataset)
        scores[key] = mean(x[2] for x in samples[key])
        require(
            len(samples[key]) == 200 and abs(scores[key] - m["50"]["armorm_if_100"]) <= 0.0050001,
            "RM score mismatch",
        )
        table.append(
            dict(
                arm=arm,
                seed=u.seed,
                stream=u.dataset,
                score=scores[key],
                auc=curve["auc"],
                eos=m["50"]["eos_stop_rate"],
                chars=curve["mean_chars"],
                truncation=curve["truncation_rate"],
            )
        )
    require(len(scores) == len(table) == 72, "Incomplete table")
    comparisons, decisions = contrasts(scores)
    adjusted = {}
    for ref in "IE":
        adjusted["J-" + ref] = {
            ds: decomp_eval.ols_treatment_effect(
                [(int(a == "J"), *item) for a in (ref, "J") for sd in SEEDS for item in samples[a, sd, ds]]
            )
            for ds in STREAMS
        }
    jobs = read_json(ROOT / "jobs.json")
    result = dict(
        units=table,
        comparisons=comparisons,
        decisions=decisions,
        adjusted=adjusted,
        curves=curves,
        metrics=metrics,
        curve_exceptions=exceptions,
        probes=probes,
        supervision=supervision,
        diagnostic=diag,
        gpu_hours=_total_gpu_hours(jobs),
        length=m1d._length_sensitivity(
            {a: [u for u in old + specs if letters[u.fixed_arm] == a] for a in letters.values()}
        ),
    )
    with (ROOT / "units.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_json(ROOT / "report.json", result)
    print(decisions)
    return result


def evaluations(specs: list[ProgressiveJSD], qual: bool, run: bool = True) -> tuple[dict, list[dict]]:
    from concurrent.futures import ThreadPoolExecutor

    digest = source_digest()
    items_by_ds = {ds: load_dev(MANIFEST, ds) for ds in {u.dataset for u in specs}}

    def _prepare_unit(u: ProgressiveJSD):
        p = Path(u.output_dir)
        t = verify_train(u)
        fs = [(p, 16 if qual else 0)]
        if not qual:
            for n in (10, 20, 30, 40):
                d = p / "curve" / str(n)
                if run:
                    summary = dict(
                        t,
                        checkpoint_path=str(p / f"checkpoints/round_{n:03d}.pt"),
                        rounds_completed=n,
                    )
                    target = d / "train_summary.json"
                    if not target.is_file() or read_json(target) != summary:
                        write_json(target, summary)
                fs.append((d, 50))
        items = items_by_ds[u.dataset]
        for folder, limit in fs:
            binding = eval_binding(folder, items[: limit or None], digest)
            receipt = folder / "eval_binding.json"
            if run and not receipt.exists():
                require(not (folder / "eval_generations.jsonl").exists(), "Unbound generation")
                write_json(receipt, binding)
            require(read_json(receipt) == binding, "Evaluation cache drift")
        return (fs, u.dataset, u.seed)

    t0 = time.monotonic()
    if len(specs) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(specs))) as pool:
            jobs = list(pool.map(_prepare_unit, specs))
    else:
        jobs = [_prepare_unit(u) for u in specs]
    if run:
        print(f"[m1e] pre-eval verify ({len(specs)} units) elapsed={time.monotonic() - t0:.1f}s", flush=True)
        evaluate_streams(jobs)
    results = {}
    curve_exceptions = []
    for u, (fs, ds, seed) in zip(specs, jobs):
        items = items_by_ds[ds]
        curve = {}
        for d, limit in fs:
            metrics = read_json(d / "eval_summary.json")["metrics"]
            empty_ids = check_eval(d, ds, items[: limit or None], digest, limit)
            require(
                math.isfinite(metrics["armorm_if_100"]) and not metrics["think_leak_count"],
                f"Invalid metrics at {d}",
            )
            if not limit:
                if ds == "hs2_concise":
                    require(metrics["eos_stop_rate"] >= 0.10, f"EOS collapse at {d}")
            elif empty_ids:
                curve_exceptions.append({"checkpoint": str(d), "empty_ids": empty_ids})
            curve[str(u.max_rounds) if qual or not limit else d.name] = metrics
        results[u.unit_id] = curve
    return results, curve_exceptions


def check_diag():
    data = read_json(ROOT / "m1e0_grad_diag.json")
    job = data["job"]
    summary = guard.read(guard.ROOT / job / "summary.json")
    require(
        read_json(ROOT / "jobs.json")[job]["profile"] == DIAG
        and summary["exit_code"] == 0
        and data["audit"] == guard.sha(ROOT / "audit.json")
        and data["source"] == source_digest(),
        "Diagnostic provenance",
    )
    require(
        len(data["rows"]) == 48
        and {(x["arm"], x["dataset"], x["round"], x["seed"]) for x in data["rows"]}
        == {(a, d, r, 42) for a in HISTORY for d in STREAMS for r in ROUNDS},
        "Diagnostic coverage",
    )
    for row in data["rows"]:
        require(
            all(abs(row[k]) <= 1.0001 for k in ("cos_TS", "cos_CT", "cos_CS"))
            and all(math.isfinite(v) for k in ("C", "T", "S", "mix") for v in row["simulation"][k].values()),
            "Numerical failure",
        )
    return data


def worker(qual: bool) -> None:
    folder = guard_entry(QUAL if qual else PROD)
    fast_audit_check()
    if qual:
        # 1) Save+resume drill on 8 slots (seed 42: 2 streams x H/I/J/K):
        #    Identical UnitSpecs (max_rounds=5) stop at round 2 via EngineConfig.stop_after_round,
        #    then resume seamlessly from round 2 to round 5.
        drill_specs = units(folder / "test", 5, save_every=5, seeds=(42,))[:8]
        run_train(drill_specs, stop_after_round=2)
        for u in drill_specs:
            ckpt_state = guard.read(Path(u.output_dir) / "checkpoints/resume_state.json")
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


def accept(job: str) -> dict:
    require(job.isdecimal(), "Job ID")
    require(read_json(ROOT / "jobs.json")[job]["profile"] == QUAL, "Unknown qualification job")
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
        and set(verified.get("units", {}))
        == {u.unit_id for u in units(path / "test", 5, save_every=5, seeds=(42,))[:8]}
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


def submit(qual: bool, resume_job: str | None = None, *, diag=False) -> str:
    tests = (ROOT / "pytest.log").read_text()
    require(
        " passed" in tests and not any(x in tests for x in (" failed", " skipped", " error in ")),
        "CPU gate",
    )
    require(audit() == read_json(ROOT / "audit.json"), "Input drift")
    fast_audit_check()
    require((ROOT / "estimate.json").is_file(), "Missing estimate")
    profile = DIAG if diag else QUAL if qual else PROD
    if not diag:
        check_diag()
    if profile == PROD:
        guard.preflight(guard.config(PROD), strict=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "submit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ledger = ROOT / "jobs.json"
        jobs = read_json(ledger) if ledger.exists() else {}
        for jid in jobs:
            require((guard.ROOT / jid / "summary.json").is_file(), "Pending job")
        if resume_job is not None:
            require(
                profile == PROD
                and jobs[resume_job]["profile"] == PROD
                and not any(x["resume_of"] == resume_job for x in jobs.values()),
                "Invalid recovery",
            )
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
            minutes = math.floor(remaining * 60)
            walltime = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
        else:
            caps = {DIAG: 1.0, QUAL: 2.0, PROD: PROD_BUDGET_HOURS}
            used = _total_gpu_hours({k: v for k, v in jobs.items() if v["profile"] == profile})
            remaining = caps[profile] - used
            require(remaining > (0.08 if diag else 0.25), "Budget reserved")
            if diag:
                walltime = "00:30:00"
            elif qual:
                walltime = "01:00:00"
            else:
                minutes = math.floor(remaining * 60)
                walltime = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
        job = submit_job(
            "m1e_" + profile,
            [*CMD, "diag-run" if diag else "qualify" if qual else "execute"],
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
        schedule_path = ROOT / "schedule.json"
        if schedule_path.exists():
            require(read_json(schedule_path) == schedule_data(), "Schedule drift")
        else:
            write_json(schedule_path, schedule_data())
        path = ROOT / "audit.json"
        if path.exists():
            require(read_json(path) == data, "Audit drift")
        else:
            write_json(path, data)
        print("Verified M1e baselines:", len(data["baselines"]), data["means"])
    elif action == "submit-diag":
        submit(False, diag=True)
    elif action == "diag-run":
        guard_entry(DIAG)
        schedule(
            [Task("M1e/diagnostic/qwen2/hs2/42/A-E", (*CMD, "diag-worker"), peak_mib=65000, gpu_ready=True)]
        )
    elif action == "diag-worker":
        diag_worker()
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
                    f"M1e/{action}/qwen2/hs2/all-seeds/H-I-J-K",
                    (*CMD, "qual-worker" if q else "worker"),
                    peak_mib=65000,
                    gpu_ready=True,
                )
            ]
        )
    elif action in ("qual-worker", "worker"):
        worker(action == "qual-worker")
    else:
        raise ValueError(f"Unknown m1e action: {action!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
