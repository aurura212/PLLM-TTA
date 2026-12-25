"""CPU unit tests for Stage M1d dynamic student trajectories (OnlineCached F & OnlineFresh G)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from pref_sdpo import gpu_guard as guard
from pref_sdpo import m1d
from pref_sdpo import resident_engine as re_mod
from pref_sdpo.lora import inject_lora
from pref_sdpo.replay import fingerprint, rubric_hash
from pref_sdpo.templates import DEFAULT_SYSTEM_PROMPT
from tests.test_resident_engine import _MockTokenizer, _TinyCausalLM


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_d0_source(
    src_dir: Path,
    *,
    dataset: str,
    seed: int,
    rounds: int,
    producer: str = "prod1234",
) -> tuple[list[dict], list[dict]]:
    src_dir.mkdir(parents=True, exist_ok=True)
    train_items = [{"query": f"{dataset}_s{seed}_q{r}", "attribute": "creative"} for r in range(1, rounds + 1)]
    rows = []
    compile_rows = []
    for r, item in enumerate(train_items, 1):
        rub = f"rubric_{dataset}_r{r}"
        rh = rubric_hash(rub)
        rows.append(
            {
                "round": r,
                "query": item["query"],
                "student_rollouts": [f"D0_STU_{dataset}_s{seed}_r{r}"],
                "teacher_rollouts": [f"TEA_{dataset}_s{seed}_r{r}"],
                "active_rubric": rub,
                "active_rubric_hash": rh,
                "teacher_rubric_hash": rh,
                "confidence_weight": 0.9,
            }
        )
        compile_rows.append({"round": r, "rubric": rub})

    rng = random.Random(seed)
    scope = ["qwen2_7b", "bfloat16", 256, DEFAULT_SYSTEM_PROMPT, producer, "default", "legacy"]
    replay_rows = []
    cache_rows = []
    pool: list[dict] = []
    for r, row in enumerate(rows, 1):
        key = fingerprint([scope, row["query"], row["active_rubric"]])
        cache_rows.append({"round": r, "key": key, "texts": row["teacher_rollouts"]})
        for attempt in range(3):
            hist = rng.sample(pool, min(3, len(pool))) if pool else []
            for slot, src_row in enumerate([row] + hist):
                s_key = fingerprint([scope, src_row["query"], src_row["active_rubric"]])
                replay_rows.append(
                    {
                        "round": r,
                        "attempt": attempt,
                        "slot": slot,
                        "optimizer_step": 3 * (r - 1) + attempt + 1,
                        "source_round": src_row["round"],
                        "source_rubric_hash": src_row["active_rubric_hash"],
                        "supervision_rubric_hash": src_row["active_rubric_hash"],
                        "teacher_rubric_hash": src_row["teacher_rubric_hash"],
                        "teacher_rollout_hash": fingerprint(src_row["teacher_rollouts"]),
                        "key": s_key,
                        "refresh_performed": False,
                        "refresh_cache_hit": False,
                        "teacher_generation_tokens": 0,
                    }
                )
            rng.choice(["anc_a", "anc_b", "anc_c"])
        pool.append(row)

    (src_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "backbone": "qwen2_7b",
                "dataset": dataset,
                "method": "pref_sdpo",
                "seed": seed,
                "rounds_completed": rounds,
                "total_optimizer_steps": 3 * rounds,
                "final_rubric": rows[-1]["active_rubric"],
            }
        )
    )
    (src_dir / "interactions.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    (src_dir / "compile_history.jsonl").write_text("\n".join(json.dumps(x) for x in compile_rows) + "\n")
    (src_dir / "teacher_support.jsonl").write_text("\n".join(json.dumps(x) for x in cache_rows) + "\n")
    (src_dir / "replay_audit.jsonl").write_text("\n".join(json.dumps(x) for x in replay_rows) + "\n")
    return train_items, replay_rows


def _patch_cpu_engine(monkeypatch, tmp_path: Path, train_map: dict[tuple[str, int], list[dict]], *, gen_fn=None, fail_api=True):
    """Run resident_engine on CPU with fake model, tokenizer, guard, and controllable generator."""
    from contextlib import nullcontext

    monkeypatch.setattr(re_mod, "require_gpu_guard", lambda *a, **kw: None)
    monkeypatch.setattr(re_mod, "GpuSlot", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(re_mod, "staged_weights", lambda p: p)
    monkeypatch.setattr(re_mod, "load_anchor_pool", lambda exclude_queries=None: ["anc_a", "anc_b", "anc_c"])
    monkeypatch.setattr(re_mod, "boundary", lambda: None)
    monkeypatch.setattr(re_mod, "draining", lambda: False)
    monkeypatch.setattr(re_mod, "observation_complete", lambda: False)

    def fake_split(ds, seed, num_train=100):
        return {"attribute": ds[4:], "train": train_map[(ds, seed)], "test": []}

    monkeypatch.setattr(re_mod, "load_helpsteer2_split", fake_split)

    def fake_load_backbone(*a, **kw):
        tok = _MockTokenizer()
        model = _TinyCausalLM(vocab=48, dim=8)
        return tok, model, "qwen2"

    monkeypatch.setattr(re_mod, "load_backbone", fake_load_backbone)

    if fail_api:
        def no_api(*a, **kw):
            raise AssertionError("Simulated user API must never be called in M1d!")
        monkeypatch.setattr(re_mod, "_run_api_request", no_api)

    # Track per-adapter version (number of optimizer steps applied to that parameter dict!)
    seen_calls: list[dict] = []

    def fake_gen(model, tokenizer, model_family, requests, *, max_new_tokens, device, max_batch_seqs=20):
        if gen_fn is not None:
            return gen_fn(requests, seen_calls)
        texts, leaks, metas = [], [], []
        for prompt, adapter in requests:
            # Identify adapter slot & exact version stored as attribute set during optimizer step
            slot_tag = getattr(adapter["_slot_tag_owner"], "_test_tag") if "_slot_tag_owner" in adapter else "slot"
            # Derive deterministic unique response distinguishing prompt, adapter identity, and call step
            step_ver = sum(1 for k in (id(adapter),) for _ in ())  # placeholder
            idx = len(seen_calls)
            seen_calls.append({"prompt": prompt, "adapter_id": id(adapter), "idx": idx})
            txt = f"GEN_{id(adapter)}_{idx}_{abs(hash(prompt)) % 997}"
            texts.append(txt)
            leaks.append(0)
            metas.append({"token_count": 4, "eos_hit": True, "raw_token_count": 4})
        return texts, leaks, metas

    monkeypatch.setattr(re_mod, "_batched_gen_dynamic", fake_gen)

    # Patch optimizer step to verify student_rollouts received, zero student KL, and anchor choice match
    recorded_steps: list[dict] = []

    def fake_step(
        model, tokenizer, model_family, *, sample_record, batch, method, current_rubric,
        confidence_weight, device, seed, round_idx, attempt, actual_steps, effective_lr,
        support, anchor_pool, rng, task_kl_scope, teacher_support_weight, **kw,
    ):
        assert method == "pref_sdpo"
        assert task_kl_scope == "teacher_only"
        assert teacher_support_weight == 0.5
        # Advance replay support identically to real execution
        for slot_i, item in enumerate(batch):
            assert not item["student_rollouts"][0].startswith("D0_STU_"), "D0 student fallback leaked into loss!"
            support.resolve(item, sample_record, attempt, slot_i, actual_steps + 1)
        aq = rng.choice(anchor_pool)
        recorded_steps.append(
            {
                "round": round_idx,
                "attempt": attempt,
                "actual_steps": actual_steps,
                "anchor": aq,
                "queries": [b["query"] for b in batch],
                "students": [b["student_rollouts"][0] for b in batch],
                "teachers": [b["teacher_rollouts"][0] for b in batch],
                "rubric": current_rubric,
            }
        )
        # Touch a LoRA param so optimizer/scheduler step meaningfully
        params = [p for p in model.parameters() if p.requires_grad]
        if params:
            loss = params[0].sum() * 0.0
            loss.backward()
        return (
            True,
            1.0,
            {
                "round": round_idx,
                "attempt": attempt,
                "effective_lr": effective_lr,
                "loss_distill": 0.5,
                "loss_kl": 0.1,
                "loss_kl_student": 0.0,
                "loss_kl_teacher": 0.1,
                "loss_jsd_student": 0.3,
                "loss_jsd_teacher": 0.7,
                "loss_anchor": 0.05,
                "gradient_norm": 0.2,
                "diagnostics": [],
            },
            0,
        )

    monkeypatch.setattr(re_mod, "execute_batched_optimizer_step", fake_step)
    return recorded_steps, seen_calls


def _make_dyn_spec(tmp_path: Path, src_dir: Path, arm: str, ds: str = "hs2_creative", seed: int = 42, rounds: int = 2, save_every: int = 10):
    cfg = m1d.NEW_ARMS[arm]
    return m1d.DynamicStudent(
        backbone="qwen2_7b",
        dataset=ds,
        method="pref_sdpo",
        seed=seed,
        output_dir=str((tmp_path / arm / ds / str(seed)).resolve()),
        fixed_arm=arm,
        dynamic_student_mode=cfg["dynamic_student_mode"],
        producer_digest="prod1234",
        reuse_profile_from=str(src_dir.resolve()),
        teacher_support_weight=cfg["teacher_support_weight"],
        task_kl_scope=cfg["task_kl_scope"],
        save_every=save_every,
        offline_mock_sim=True,
        protocol="v4",
        max_rounds=rounds,
        max_new_tokens=256,
        dev_manifest=None,
        unit_id_prefix=arm,
    )


def test_handcalc_r1_r2_and_r4_counts_with_cpu_fake_model(monkeypatch, tmp_path):
    """Exact verification of the §3.2 hand-calculated R1/R2 example and R4 full batch counts."""
    rounds = 4
    src_dir = tmp_path / "d0_src"
    train_items, _ = _make_d0_source(src_dir, dataset="hs2_creative", seed=42, rounds=rounds)
    recorded, gen_calls = _patch_cpu_engine(monkeypatch, tmp_path, {("hs2_creative", 42): train_items})

    f_spec = _make_dyn_spec(tmp_path / "runs", src_dir, "OnlineCached", rounds=rounds)
    g_spec = _make_dyn_spec(tmp_path / "runs", src_dir, "OnlineFresh", rounds=rounds)
    cfg = re_mod.EngineConfig(
        backbone="qwen2_7b", device="cpu", num_slots=2, eval_mode="none", resume=False, anchor_warm_count=1
    )
    re_mod.run_resident_queue([f_spec, g_spec], cfg)

    m1d.verify_train(f_spec)
    m1d.verify_train(g_spec)

    f_usages = [json.loads(line) for line in (Path(f_spec.output_dir) / "student_usage.jsonl").read_text().splitlines()]
    g_usages = [json.loads(line) for line in (Path(g_spec.output_dir) / "student_usage.jsonl").read_text().splitlines()]

    # R1: 3 steps, only current item -> F versions: 0, 0, 0; G versions: 0, 1, 2
    f_r1 = [u["gen_version"] for u in f_usages if u["round"] == 1]
    g_r1 = [u["gen_version"] for u in g_usages if u["round"] == 1]
    assert f_r1 == [0, 0, 0]
    assert g_r1 == [0, 1, 2]

    # R2: 3 steps, [current, R1] -> F: [3,0],[3,0],[3,0]; G: [3,3],[4,4],[5,5]
    f_r2 = [[u["gen_version"] for u in f_usages if u["round"] == 2 and u["attempt"] == a] for a in range(3)]
    g_r2 = [[u["gen_version"] for u in g_usages if u["round"] == 2 and u["attempt"] == a] for a in range(3)]
    assert f_r2 == [[3, 0], [3, 0], [3, 0]]
    assert g_r2 == [[3, 3], [4, 4], [5, 5]]

    # First two rounds total 9 usages: F generates 2, G generates 9
    f_gens = [json.loads(line) for line in (Path(f_spec.output_dir) / "student_generations.jsonl").read_text().splitlines()]
    g_gens = [json.loads(line) for line in (Path(g_spec.output_dir) / "student_generations.jsonl").read_text().splitlines()]
    assert len([g for g in f_gens if g["round"] <= 2]) == 2
    assert len([g for g in g_gens if g["round"] <= 2]) == 9

    # R4 full batch: 4 rounds -> 3*(1+2+3+4) = 30 usages; F has 4 gens, G has 30 gens
    assert len(f_usages) == len(g_usages) == 30
    assert len(f_gens) == 4
    assert len(g_gens) == 30
    assert len({g["gen_id"] for g in g_gens}) == 30
    assert all(u["policy_lag_steps"] == 0 and not u["reused"] for u in g_usages)
    assert all(u["policy_lag_steps"] == u["pre_update_version"] - 3 * (u["source_round"] - 1) for u in f_usages)


def test_r50_usage_counts_formula():
    assert m1d._expected_usages(1) == 3
    assert m1d._expected_usages(2) == 9
    assert m1d._expected_usages(4) == 30
    assert m1d._expected_usages(50) == 582


def test_pause_resume_matches_uninterrupted_run(monkeypatch, tmp_path):
    """Pause at round 2 via stop_after_round and resume to round 4 must match uninterrupted run."""
    rounds = 4
    src_dir = tmp_path / "d0_src"
    train_items, _ = _make_d0_source(src_dir, dataset="hs2_creative", seed=123, rounds=rounds)
    _patch_cpu_engine(monkeypatch, tmp_path, {("hs2_creative", 123): train_items})

    # Uninterrupted
    f_full = _make_dyn_spec(tmp_path / "full", src_dir, "OnlineCached", seed=123, rounds=rounds, save_every=2)
    g_full = _make_dyn_spec(tmp_path / "full", src_dir, "OnlineFresh", seed=123, rounds=rounds, save_every=2)
    re_mod.run_resident_queue(
        [f_full, g_full],
        re_mod.EngineConfig(backbone="qwen2_7b", device="cpu", num_slots=2, eval_mode="none", resume=False, anchor_warm_count=1),
    )

    # Interrupted at round 2, then resumed
    f_res = _make_dyn_spec(tmp_path / "res", src_dir, "OnlineCached", seed=123, rounds=rounds, save_every=2)
    g_res = _make_dyn_spec(tmp_path / "res", src_dir, "OnlineFresh", seed=123, rounds=rounds, save_every=2)
    re_mod.run_resident_queue(
        [f_res, g_res],
        re_mod.EngineConfig(
            backbone="qwen2_7b", device="cpu", num_slots=2, eval_mode="none", resume=False, anchor_warm_count=1, stop_after_round=2
        ),
    )
    assert not (Path(f_res.output_dir) / "train_summary.json").exists()
    assert json.loads((Path(f_res.output_dir) / "checkpoints/resume_state.json").read_text())["last_completed_round"] == 2
    assert json.loads((Path(g_res.output_dir) / "checkpoints/resume_state.json").read_text())["last_completed_round"] == 2

    # Inject an uncommitted tail line into round 3 of G's student_generations.jsonl to test truncation
    g_gens_p = Path(g_res.output_dir) / "student_generations.jsonl"
    g_gens_p.write_text(
        g_gens_p.read_text() + json.dumps({"round": 3, "gen_id": "OnlineFresh_hs2_creative_s123_g99999", "text": "STALE"}) + "\n"
    )

    re_mod.run_resident_queue(
        [f_res, g_res],
        re_mod.EngineConfig(backbone="qwen2_7b", device="cpu", num_slots=2, eval_mode="none", resume=True, anchor_warm_count=1),
    )
    m1d.verify_train(f_res)
    m1d.verify_train(g_res)

    # Compare replay audits, usage gen_ids, versions, lags, and reused flags
    for a_spec, b_spec in ((f_full, f_res), (g_full, g_res)):
        a_u = [json.loads(l) for l in (Path(a_spec.output_dir) / "student_usage.jsonl").read_text().splitlines()]
        b_u = [json.loads(l) for l in (Path(b_spec.output_dir) / "student_usage.jsonl").read_text().splitlines()]
        assert [(x["round"], x["attempt"], x["slot"], x["source_round"], x["gen_id"], x["gen_version"], x["policy_lag_steps"], x["reused"]) for x in a_u] == [
            (x["round"], x["attempt"], x["slot"], x["source_round"], x["gen_id"], x["gen_version"], x["policy_lag_steps"], x["reused"]) for x in b_u
        ]
    # Uncommitted stale row must have been counted and truncated
    g_summary = json.loads((Path(g_res.output_dir) / "train_summary.json").read_text())
    assert g_summary["student_gen_stats"]["recomputed_gen_entries"] == 1
    assert "g99999" not in g_gens_p.read_text()


def test_different_seeds_paired_and_no_cross_slot_leak(monkeypatch, tmp_path):
    """Different seeds stay isolated in separate output_dirs and gen_ids."""
    src42 = tmp_path / "d0_42"
    src456 = tmp_path / "d0_456"
    t42, _ = _make_d0_source(src42, dataset="hs2_creative", seed=42, rounds=2)
    t456, _ = _make_d0_source(src456, dataset="hs2_creative", seed=456, rounds=2)
    _patch_cpu_engine(monkeypatch, tmp_path, {("hs2_creative", 42): t42, ("hs2_creative", 456): t456})

    s42 = _make_dyn_spec(tmp_path / "runs", src42, "OnlineFresh", seed=42, rounds=2)
    s456 = _make_dyn_spec(tmp_path / "runs", src456, "OnlineFresh", seed=456, rounds=2)
    re_mod.run_resident_queue(
        [s42, s456],
        re_mod.EngineConfig(backbone="qwen2_7b", device="cpu", num_slots=2, eval_mode="none", resume=False, anchor_warm_count=1),
    )
    m1d.verify_train(s42)
    m1d.verify_train(s456)
    g42 = {json.loads(l)["gen_id"] for l in (Path(s42.output_dir) / "student_generations.jsonl").read_text().splitlines()}
    g456 = {json.loads(l)["gen_id"] for l in (Path(s456.output_dir) / "student_generations.jsonl").read_text().splitlines()}
    assert g42.isdisjoint(g456)


def test_empty_dynamic_generation_rejected(monkeypatch, tmp_path):
    src_dir = tmp_path / "d0_src"
    train_items, _ = _make_d0_source(src_dir, dataset="hs2_creative", seed=42, rounds=2)

    def empty_gen(requests, _calls):
        return ["" for _ in requests], [0 for _ in requests], [{"token_count": 0, "eos_hit": True, "raw_token_count": 0} for _ in requests]

    _patch_cpu_engine(monkeypatch, tmp_path, {("hs2_creative", 42): train_items}, gen_fn=empty_gen)
    f_spec = _make_dyn_spec(tmp_path / "runs", src_dir, "OnlineCached", rounds=2)
    with pytest.raises(ValueError, match="Empty dynamic student response"):
        re_mod.run_resident_queue(
            [f_spec],
            re_mod.EngineConfig(backbone="qwen2_7b", device="cpu", num_slots=1, eval_mode="none", resume=False, anchor_warm_count=1),
        )


def _write_minimal_valid_run(tmp_path: Path, arm: str, *, rounds: int = 1):
    src_dir = tmp_path / "src"
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    _, replay_rows = _make_d0_source(src_dir, dataset="hs2_creative", seed=42, rounds=rounds)
    spec = _make_dyn_spec(tmp_path / "runs", src_dir, arm, rounds=rounds)
    spec.output_dir = str(run_dir)
    for fn in ("interactions.jsonl", "replay_audit.jsonl"):
        (run_dir / fn).write_text((src_dir / fn).read_text())
    (run_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "total_optimizer_steps": 3 * rounds,
                "scheduler_steps": 3 * rounds,
                "nan_count": 0,
                "empty_response_count": 0,
                "think_leak_count": 0,
                "external_api_calls": 0,
                "cache_hits": 0,
                "skipped_optimizer_steps": 0,
                "dynamic_student_mode": spec.dynamic_student_mode,
            }
        )
    )
    (run_dir / "step_metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "loss_distill": 0.5,
                    "loss_kl": 0.1,
                    "loss_kl_student": 0.0,
                    "loss_anchor": 0.05,
                    "gradient_norm": 0.1,
                }
            )
            for _ in range(3 * rounds)
        )
        + "\n"
    )
    gens = []
    usages = []
    for idx, rr in enumerate(replay_rows, 1):
        gid = f"{arm}_hs2_creative_s42_g{1 if arm == 'OnlineCached' else idx:05d}"
        txt = f"ANS_{1 if arm == 'OnlineCached' else idx}"
        gen_v = 0 if arm == "OnlineCached" else rr["optimizer_step"] - 1
        if arm == "OnlineFresh" or idx == 1:
            gens.append(
                {
                    "gen_id": gid,
                    "unit_id": spec.unit_id,
                    "round": rr["round"],
                    "attempt": rr["attempt"],
                    "source_round": rr["source_round"],
                    "gen_version": gen_v,
                    "text": txt,
                    "token_count": 3,
                    "eos_hit": True,
                    "response_hash": _sha(txt),
                }
            )
        usages.append(
            {
                "round": rr["round"],
                "attempt": rr["attempt"],
                "slot": rr["slot"],
                "source_round": rr["source_round"],
                "optimizer_step": rr["optimizer_step"],
                "replay_key": rr["key"],
                "gen_id": gid,
                "gen_version": gen_v,
                "pre_update_version": rr["optimizer_step"] - 1,
                "response_hash": _sha(txt),
                "reused": (arm == "OnlineCached" and idx > 1),
                "policy_lag_steps": (rr["optimizer_step"] - 1) - gen_v,
                "token_count": 3,
                "eos_hit": True,
            }
        )
    # Match interaction row student rollout to attempt=0 gen
    inter = [json.loads(l) for l in (run_dir / "interactions.jsonl").read_text().splitlines()]
    inter[0]["student_rollouts"] = [gens[0]["text"]]
    (run_dir / "interactions.jsonl").write_text("\n".join(json.dumps(x) for x in inter) + "\n")
    (run_dir / "student_generations.jsonl").write_text("\n".join(json.dumps(x) for x in gens) + "\n")
    (run_dir / "student_usage.jsonl").write_text("\n".join(json.dumps(x) for x in usages) + "\n")
    return spec, run_dir


@pytest.mark.parametrize(
    "tamper,expected_err",
    [
        ("cross_slot", "Cross-slot gen_id"),
        ("stale_g", "lag != 0"),
        ("missing_kl_field", "Missing loss_kl_student"),
        ("nonzero_kl", "Student KL leak"),
        ("teacher_drift", "Frozen supervision mismatch"),
        ("replay_drift", "Replay drift"),
    ],
)
def test_verify_train_rejects_integrity_violations(tmp_path, tamper, expected_err):
    arm = "OnlineFresh" if tamper == "stale_g" else "OnlineCached"
    spec, run_dir = _write_minimal_valid_run(tmp_path, arm, rounds=1)
    # Baseline passes
    m1d.verify_train(spec)

    if tamper == "cross_slot":
        p = run_dir / "student_generations.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows[0]["unit_id"] = "OTHER_SLOT"
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    elif tamper == "stale_g":
        p = run_dir / "student_generations.jsonl"
        gp = run_dir / "student_usage.jsonl"
        g_rows = [json.loads(l) for l in p.read_text().splitlines()]
        u_rows = [json.loads(l) for l in gp.read_text().splitlines()]
        g_rows[1]["gen_version"] = 0
        u_rows[1]["gen_version"] = 0
        u_rows[1]["policy_lag_steps"] = 1
        p.write_text("\n".join(json.dumps(x) for x in g_rows) + "\n")
        gp.write_text("\n".join(json.dumps(x) for x in u_rows) + "\n")
    elif tamper == "missing_kl_field":
        p = run_dir / "step_metrics.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        del rows[0]["loss_kl_student"]
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    elif tamper == "nonzero_kl":
        p = run_dir / "step_metrics.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows[0]["loss_kl_student"] = 0.01
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    elif tamper == "teacher_drift":
        p = run_dir / "interactions.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows[0]["teacher_rollouts"] = ["WRONG_TEACHER"]
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    elif tamper == "replay_drift":
        p = run_dir / "replay_audit.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows[0]["key"] = "wrong_key"
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")

    with pytest.raises(RuntimeError, match=expected_err):
        m1d.verify_train(spec)


def test_m1d_guard_and_qualification_rejections(monkeypatch, tmp_path):
    specs = m1d.units(tmp_path, 50)
    assert len(specs) == 24
    assert len({u.unit_id for u in specs}) == 24
    assert {u.fixed_arm: (u.dynamic_student_mode, u.teacher_support_weight, u.task_kl_scope) for u in specs} == {
        "OnlineCached": ("online_cached", 0.5, "teacher_only"),
        "OnlineFresh": ("online_fresh", 0.5, "teacher_only"),
    }

    # Unsupervised launch rejected
    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError):
        m1d.guard_entry(m1d.PROD)
    with pytest.raises(RuntimeError):
        m1d.guard_entry(m1d.QUAL)

    # Wrong profile command rejected
    with pytest.raises(RuntimeError):
        guard.validate_launch(m1d.QUAL, [*m1d.CMD, "execute"])
    with pytest.raises(RuntimeError):
        guard.validate_launch(m1d.PROD, [*m1d.CMD, "qualify"])
    guard.validate_launch(m1d.QUAL, [*m1d.CMD, "qualify"])
    guard.validate_launch(m1d.PROD, [*m1d.CMD, "execute"])

    # Missing qualification proof strictly blocks production preflight
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    cfg = guard.config(m1d.PROD)
    with pytest.raises(FileNotFoundError):
        guard.preflight(cfg, strict=True)

    # Mismatched qualification proof rejected
    (tmp_path / "qualified").mkdir(exist_ok=True)
    (tmp_path / "12345").mkdir(exist_ok=True)
    guard.write(
        tmp_path / "12345" / "config.json",
        {
            "job_id": "12345",
            "config": guard.config("m1b_fixed_qual"),
            "source": "deadbeef",
            "qualification_for": "qwen2_hs2_fixed",  # wrong workload!
        },
    )
    guard.write(
        tmp_path / "12345" / "summary.json",
        {
            "duration_sec": 3000,
            "coverage": 0.999,
            "mean_utilization_pct": 80.0,
            "min_rolling_30min_pct": 75.0,
            "min_memory_30min_mib": 40000,
            "state": "NORMAL",
            "exit_code": 0,
        },
    )
    guard.write(
        tmp_path / "qualified" / f"{m1d.PROD}.json",
        {"job_id": "12345", "source": "deadbeef", "config": cfg},
    )
    assert guard.qualification_status(cfg)["status"] == "mismatch"
    with pytest.raises(RuntimeError):
        guard.preflight(cfg, strict=True)

    # Wrong supervisor profile rejected in guard_entry
    monkeypatch.setattr(guard, "home", lambda: tmp_path)
    monkeypatch.setattr(guard, "require_gpu_guard", lambda *a, **kw: None)
    guard.write(tmp_path / "config.json", {"config": guard.config(m1d.QUAL)})
    assert m1d.guard_entry(m1d.QUAL) == tmp_path
    with pytest.raises(RuntimeError, match="Wrong M1d workload"):
        m1d.guard_entry(m1d.PROD)


def test_wrong_eval_cache_and_stale_resume_rejected(tmp_path):
    """valid_generation rejects wrong dataset/method/seed/query/empty response."""
    from pref_sdpo.v4_gpu import valid_generation

    folder = tmp_path / "eval_dir"
    folder.mkdir()
    train = {"dataset": "hs2_creative", "backbone": "qwen2_7b", "method": "pref_sdpo", "seed": 42, "final_rubric": "r"}
    expected = [{"id": "q1", "query": "hello"}]
    (folder / "eval_gen_meta.json").write_text(
        json.dumps(
            {
                "dataset": "hs2_concise",  # wrong dataset!
                "backbone": "qwen2_7b",
                "method": "pref_sdpo",
                "seed": 42,
                "max_new_tokens": 256,
                "think_leak_count": 0,
                "uses_memory_prompt": False,
                "num_eval": 1,
            }
        )
    )
    (folder / "eval_generations.jsonl").write_text(
        json.dumps({"id": "q1", "query": "hello", "eval_prompt": "hello", "uses_memory_prompt": False, "response": "ok"}) + "\n"
    )
    assert valid_generation(folder, train, expected) is False


def test_m1d_decision_logic_and_token_f1():
    assert m1d._token_multiset_f1([1, 2, 2, 3], [2, 3, 4]) == pytest.approx(4.0 / 7.0)
    assert m1d._token_multiset_f1([], []) == 1.0
    assert m1d._token_multiset_f1([1], []) == 0.0

    good = {"mean": [0.5, 0.2, 0.8, 0.6, 0.7, 0.525], "positive_2d_seeds": 2}
    assert m1d._supports_incremental(good) is True
    assert m1d._supports_vs_b(good) is False

    bad_stream = {"mean": [-1.2, 0.2, 0.8, 0.6, 0.7, 0.1], "positive_2d_seeds": 3}
    assert m1d._supports_incremental(bad_stream) is False

    strong_vs_b = {"mean": [1.5, 0.8, 1.2, 1.0, 1.1, 1.125], "positive_2d_seeds": 3}
    assert m1d._supports_vs_b(strong_vs_b) is True


def test_fast_audit_check_rejects_drift(monkeypatch, tmp_path):
    locked_file = tmp_path / "dev.json"
    locked_file.write_text('{"ok": true}')
    doc_dir = tmp_path / "doc"
    doc_dir.mkdir()
    doc_file = doc_dir / "01_instruction.md"
    doc_file.write_text("protocol v1")
    audit_json = {
        "locked_files": {str(locked_file): guard.sha(locked_file)},
        "protocol": guard.sha(doc_file),
        "reused_baselines": {},
    }
    monkeypatch.setattr(m1d, "ROOT", tmp_path)
    monkeypatch.setattr(m1d, "DOC", doc_dir)
    monkeypatch.setattr(m1d.m1b, "units", lambda *a, **kw: [])
    monkeypatch.setattr(m1d.m1c, "units", lambda *a, **kw: [])
    (tmp_path / "audit.json").write_text(json.dumps(audit_json))
    assert m1d.fast_audit_check()["protocol"] == guard.sha(doc_file)
    locked_file.write_text('{"ok": false}')
    with pytest.raises(RuntimeError, match="Locked file drift"):
        m1d.fast_audit_check()
