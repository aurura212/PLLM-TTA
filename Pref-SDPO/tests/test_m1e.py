import pytest
import torch
from pref_sdpo import m1e
from pref_sdpo.batched_ops import _compute_slot_loss_from_logits
from pref_sdpo.train_online import _lr_multiplier
from tests.test_gpu_compliance import supervised as supervised


def test_lr_budget():
    lr = [5e-5 * _lr_multiplier(i, 150) for i in range(150)]
    assert lr == pytest.approx(m1e.eta, abs=1e-12)
    assert sum(lr) == pytest.approx(0.004495)
    for table in (m1e.I, m1e.J, m1e.K):
        assert len(table) == 50
        assert sum(x * table[i // 3] for i, x in enumerate(lr)) / sum(lr) == pytest.approx(
            0.4370558653687163, abs=1e-12
        )
    assert m1e.K[:8] == [1] * 8 and m1e.K[25:] == [0] * 25
    assert 1 > m1e.K[8] > m1e.K[24] > 0
    assert m1e.J[10:12] == [0, 1 / 19] and m1e.J[19] == 9 / 19
    assert m1e.J[28:30] == [18 / 19, 1]


@pytest.mark.parametrize("lam", [0, 1, 0.5, 9 / 19])
@pytest.mark.parametrize("confidence", [0.4, 1.0])
def test_mixture(lam, confidence):
    torch.manual_seed(17)
    pol = [torch.randn(3, 120, requires_grad=True) for _ in range(2)]
    ref, tea = torch.randn(2, 2, 3, 120)
    spec = dict(
        kind="pref_sdpo",
        stu_count=1,
        tea_count=1,
        confidence=confidence,
        weight_seed=42,
        pol_als=[dict(response_ids=x) for x in ([1, 2, 3], [4, 5, 6])],
    )

    def compute(x):
        loss, d = _compute_slot_loss_from_logits(
            spec,
            pol,
            ref,
            tea,
            topk=100,
            beta_kl=0.015,
            beta_dpo=2.0,
            teacher_support_weight=1 - x,
            jsd_scale=2.0,
            weighting="uniform",
            diagnostics=None,
            task_kl_scope="teacher_only",
        )
        assert d["loss_kl_student"] == 0
        assert sum(v for k, v in d.items() if k.startswith("weighted_")) == pytest.approx(loss.item())
        grad = torch.autograd.grad(loss, pol, allow_unused=True)
        return [loss, *(g if g is not None else torch.zeros_like(p) for g, p in zip(grad, pol))]

    result = compute(lam)
    for actual, a, b in zip(result, compute(0), compute(1)):
        torch.testing.assert_close(actual, (1 - lam) * a + lam * b)
    if lam in (0, 1):
        tea[lam].normal_()
        for a, b in zip(result, compute(lam)):
            assert torch.equal(a, b)


@pytest.mark.parametrize("suffix,action", [("_diag", "diag-run"), ("_qual", "qualify"), ("", "execute")])
def test_launch(suffix, action):
    profile = m1e.PROD + suffix
    m1e.guard.validate_launch(profile, [*m1e.CMD, action])
    with pytest.raises(RuntimeError):
        m1e.guard.validate_launch(profile, [*m1e.CMD, action, "--api"])


def test_probe_and_virtual_step_preserve_state():
    p = torch.nn.Parameter(torch.tensor([0.2, -0.4]))
    opt = torch.optim.AdamW([p], lr=5e-5)
    p.square().sum().backward()
    opt.step()
    saved = [v.clone() for v in (p, p.grad, *opt.state[p].values())]
    rng = torch.get_rng_state()
    metrics, grads = m1e.measure([p], lambda key: (p * torch.rand_like(p)).sum().backward())
    assert metrics["cos_TS"] == pytest.approx(1)
    delta, rms = m1e.virtual_step(opt, grads["T"])
    assert delta.norm() > 0 and rms > 0
    assert torch.equal(rng, torch.get_rng_state())
    for a, b in zip(saved, (p, p.grad, *opt.state[p].values())):
        assert torch.equal(a, b)


def test_real_batched_resume(monkeypatch, tmp_path):
    from pathlib import Path

    from pref_sdpo import batched_ops
    from pref_sdpo import resident_engine as engine
    from tests.test_m1d import _make_d0_source, _patch_cpu_engine
    from tests.test_resident_engine import _MockTokenizer

    def compact_chat(self, messages, **kwargs):
        prompt = "P" + m1e.fingerprint(messages[1]["content"])[:5]
        if len(messages) == 2:
            return prompt
        return prompt + m1e.fingerprint(messages[2]["content"])[:3] + "\x01"

    monkeypatch.setattr(_MockTokenizer, "apply_chat_template", compact_chat)
    ds = "hs2_creative"
    src = tmp_path / "src"
    items, _ = _make_d0_source(src, dataset=ds, seed=42, rounds=50)
    _patch_cpu_engine(monkeypatch, tmp_path, {(ds, 42): items})
    monkeypatch.setattr(engine, "execute_batched_optimizer_step", batched_ops.execute_batched_optimizer_step)
    monkeypatch.setattr(m1e.m1b, "producer", lambda seed: "prod1234")
    monkeypatch.setattr(m1e.m1b, "source", lambda ds, seed: src)

    def run(name, stop=0, resume=False):
        u = m1e.units(tmp_path / name)[2]
        u.dev_manifest = None
        torch.manual_seed(100)
        cfg = engine.EngineConfig(
            backbone="qwen2_7b",
            device="cpu",
            num_slots=8,
            eval_mode="none",
            resume=resume,
            stop_after_round=stop,
            anchor_warm_count=3,
            anchor_cache_dir=str(tmp_path / "anchors"),
            preload_embedder=False,
            max_tokens_per_microbatch=1024,
        )
        engine.run_resident_queue([u], cfg)
        if stop:
            assert (
                m1e.read_json(Path(u.output_dir) / "checkpoints/resume_state.json")["last_completed_round"]
                == stop
            )
        else:
            m1e.verify_train(u)
        return Path(u.output_dir)

    full = run("full")
    run("split", 10)
    run("split", 29, True)
    split = run("split", resume=True)
    for name in ("step_metrics", "supervision_audit", "replay_audit", "grad_probes"):
        assert (full / (name + ".jsonl")).read_bytes() == (split / (name + ".jsonl")).read_bytes()
    for file in ("round_050.pt", "optimizer_state.pt", "rng_state.pt"):
        a, b = [
            torch.load(d / "checkpoints" / file, map_location="cpu", weights_only=False)
            for d in (full, split)
        ]

        def same(x, y):
            if isinstance(x, dict):
                assert x.keys() == y.keys()
                for key in x:
                    same(x[key], y[key])
            elif isinstance(x, (tuple, list)):
                for v, w in zip(x, y, strict=True):
                    same(v, w)
            elif torch.is_tensor(x):
                assert torch.equal(x, y)
            else:
                assert x == y

        same(a, b)
    assert (
        m1e.read_json(full / "checkpoints/resume_state.json")["python_rng_state"]
        == m1e.read_json(split / "checkpoints/resume_state.json")["python_rng_state"]
    )


@pytest.mark.parametrize("action", ["diag-run", "diag-worker", "qualify", "qual-worker", "execute", "worker"])
def test_no_guard(monkeypatch, action):
    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    with pytest.raises(RuntimeError):
        m1e.main([action])


def test_contrast_thresholds():
    scores = {(arm, sd, ds): 0.0 for arm in "BEHIJK" for sd in m1e.SEEDS for ds in m1e.STREAMS}
    for sd in m1e.SEEDS:
        for ds in m1e.STREAMS:
            scores["J", sd, ds] = 0.5
    _, result = m1e.contrasts(scores)
    assert result["primary"] and result["direction"] and not result["practical"]
    del scores["J", 42, m1e.STREAMS[0]]
    with pytest.raises(KeyError):
        m1e.contrasts(scores)


@pytest.mark.parametrize(
    "profile,action,too_long",
    [
        (m1e.DIAG, "diag-run", "00:30:01"),
        (m1e.QUAL, "qualify", "01:00:01"),
        (m1e.PROD, "execute", "08:00:01"),
    ],
)
def test_offline_limits(profile, action, too_long, monkeypatch, tmp_path):
    from pref_sdpo import gpu_submit

    monkeypatch.setattr(gpu_submit, "assert_compliant", lambda: pytest.fail("must reject before submission"))
    for api, limit in ((False, too_long), (True, "00:10:00")):
        with pytest.raises(ValueError, match="offline"):
            gpu_submit.submit_job(
                "m1e", [*m1e.CMD, action], profile=profile, walltime=limit, output=tmp_path / "log", api=api
            )


def test_strict_qual(monkeypatch, tmp_path):
    g = m1e.guard
    monkeypatch.setattr(g, "ROOT", tmp_path)
    cfg = g.config(m1e.PROD)
    with pytest.raises(FileNotFoundError):
        g.preflight(cfg, strict=False)
    src = m1e.source_digest()
    g.write(tmp_path / "qualified" / (m1e.PROD + ".json"), dict(job_id="1", source=src, config=cfg))
    g.write(
        tmp_path / "1" / "config.json",
        dict(job_id="1", source=src, qualification_for=m1e.PROD, config=g.config("qwen2_hs2_m1d_qual")),
    )
    g.write(
        tmp_path / "1" / "summary.json",
        dict(
            duration_sec=3000,
            coverage=1.0,
            mean_utilization_pct=80.0,
            min_rolling_30min_pct=76,
            min_memory_30min_mib=40000,
            state=g.LEVELS[0],
            exit_code=0,
        ),
    )
    with pytest.raises(RuntimeError):
        g.preflight(cfg, strict=False)


@pytest.mark.parametrize("profile,action", [(m1e.DIAG, "diag-run"), (m1e.QUAL, "qualify")])
def test_guard_entry(profile, action, monkeypatch, supervised):
    g = m1e.guard
    info = g.read(supervised / "config.json")
    info.update(config=g.config(profile), argv=[*m1e.CMD, action])
    g.write(supervised / "config.json", info)
    monkeypatch.setattr(
        g,
        "_supervisor_argv",
        lambda pid: [*m1e.CMD[:3], "pref_sdpo.gpu_guard", "run", "--profile", profile, "--", *info["argv"]],
    )
    assert m1e.guard_entry(profile) == supervised
    with pytest.raises(RuntimeError, match="Wrong M1e"):
        m1e.guard_entry(m1e.PROD)
    with pytest.raises(RuntimeError, match="held"):
        g.require_gpu_guard("cuda:0", locked=True)
    with pytest.raises(RuntimeError):
        g.require_gpu_guard("cuda:1")
    g.write(supervised / "config.json", dict(info, source="bad"))
    with pytest.raises(RuntimeError, match="source"):
        m1e.guard_entry(profile)
    g.write(supervised / "status.json", dict(valid=True, timestamp=0))
    with pytest.raises(RuntimeError, match="stale"):
        m1e.guard_entry(profile)


def test_m1e0_virtual_steps():
    p = torch.nn.Parameter(torch.tensor([0.4, -0.2, 0.1]))
    opt = torch.optim.AdamW([p], lr=5e-5)
    grads = dict(zip("CTS", torch.eye(3)))
    for i in range(2):
        result = m1e.diagnostic_metrics(opt, grads, 0.5)
        assert all(v["update"] > 0 and v["rms"] > 0 for v in result.values())
        assert len(opt.state) == i
        p.grad = grads["T"]
        opt.step()


def test_invalid_schedules(monkeypatch, tmp_path):
    from dataclasses import replace

    monkeypatch.setattr(m1e.m1b, "producer", lambda seed: "x")
    monkeypatch.setattr(m1e.m1b, "source", lambda ds, seed: tmp_path)
    specs = m1e.units(tmp_path, rounds=5)
    assert len(specs) == 48
    assert [u.schedule_id for u in specs[:8]] == list("HIJK" * 2)
    u = specs[3]
    for v in (m1e.J[::-1], m1e.K[:5], [1.1] * 50):
        with pytest.raises(RuntimeError):
            m1e.validate(replace(u, schedule_hash=m1e.fingerprint(v)))
    with pytest.raises(ValueError):
        m1e.student_weight(u, 6)


def test_submit_exclude(monkeypatch, tmp_path):
    from pref_sdpo import gpu_submit

    captured = []
    monkeypatch.setattr(gpu_submit, "assert_compliant", lambda: None)
    monkeypatch.setattr(gpu_submit, "preflight", lambda cfg: None)
    monkeypatch.setattr(gpu_submit.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(gpu_submit, "_submit", lambda opts, wrapped: (captured.append(opts), "999999")[1])
    monkeypatch.setenv("PREF_SUBMIT_EXCLUDE", "gpu04")
    jid = gpu_submit.submit_job(
        "m1e_diag", [*m1e.CMD, "diag-run"], profile=m1e.DIAG, walltime="00:30:00", output=tmp_path / "log"
    )
    assert jid == "999999" and "--exclude=gpu04" in captured[0]
    monkeypatch.setenv("PREF_SUBMIT_EXCLUDE", "gpu04;rm")
    with pytest.raises(ValueError, match="PREF_SUBMIT_EXCLUDE"):
        gpu_submit.submit_job(
            "m1e_diag", [*m1e.CMD, "diag-run"], profile=m1e.DIAG, walltime="00:30:00", output=tmp_path / "log"
        )


def test_diag_retry_limit(monkeypatch, tmp_path):
    root = tmp_path / "m1e"
    guard_root = tmp_path / "guard"
    root.mkdir()
    (root / "pytest.log").write_text("10 passed in 1.0s\n")
    m1e.write_json(root / "audit.json", {"ok": True})
    m1e.write_json(root / "estimate.json", {"ok": True})
    monkeypatch.setattr(m1e, "ROOT", root)
    monkeypatch.setattr(m1e.guard, "ROOT", guard_root)
    monkeypatch.setattr(m1e, "audit", lambda: {"ok": True})
    monkeypatch.setattr(m1e, "fast_audit_check", lambda: {"ok": True})
    monkeypatch.setattr(m1e, "snapshot", lambda: None)
    sent = iter(["101", "102", "103"])
    monkeypatch.setattr(m1e, "submit_job", lambda *a, **k: next(sent))
    for expected in ("101", "102"):
        got = m1e.submit(False, diag=True)
        assert got == expected
        m1e.guard.write(guard_root / got / "summary.json", {"exit_code": 75, "duration_sec": 1800.0})
    with pytest.raises(RuntimeError, match="Budget reserved"):
        m1e.submit(False, diag=True)


def test_evaluations_parallel_precheck_preserves_order(monkeypatch, tmp_path):
    from pathlib import Path

    specs = m1e.units(tmp_path, rounds=5)[:4]
    seen_order = []
    for u in specs:
        p = Path(u.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        m1e.write_json(p / "eval_summary.json", {"metrics": {"armorm_if_100": 70.0, "think_leak_count": 0, "eos_stop_rate": 0.5}})
    monkeypatch.setattr(m1e, "source_digest", lambda: "digest123")
    monkeypatch.setattr(m1e, "load_dev", lambda manifest, ds: [{"id": f"{ds}:0", "query": "q", "attribute": ds[4:]}])
    monkeypatch.setattr(m1e, "verify_train", lambda u: {"round": u.max_rounds})
    monkeypatch.setattr(m1e, "eval_binding", lambda folder, items, digest: {"folder": str(folder), "digest": digest})
    monkeypatch.setattr(m1e, "evaluate_streams", lambda jobs: seen_order.extend(str(fs[0][0]) for fs, _, _ in jobs))
    monkeypatch.setattr(m1e, "check_eval", lambda d, ds, items, digest, limit: [])
    res, exc = m1e.evaluations(specs, qual=True, run=True)
    assert exc == [] and list(res.keys()) == [u.unit_id for u in specs]
    assert seen_order == [u.output_dir for u in specs]

