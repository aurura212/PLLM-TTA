import sys
import pytest
import torch

from pref_sdpo import gpu_guard as g, gpu_scheduler as q, guard_checkpoint as ck


def feed(util, mem, seconds=1900):
    p = g.Policy()
    for t in range(0, seconds + 1, 5):
        p.push(t, util, mem, 81559)
    return p


def test_healthy_windows():
    p = feed(75, 35000, 2800)
    assert g.qualifies(dict(p.report(), exit_code=0))
    assert p.status["windows"][30] == (75, 35000)
    assert p.status["forecast"] == [75, 35000]
    assert p.report()["events"] == []


@pytest.mark.parametrize("util,mem", [(35, 40000), (85, 17000)])
def test_drain_persistent_risk(util, mem):
    p = feed(util, mem)
    assert [e["state"] for e in p.events] == list(g.LEVELS[1:])
    assert 1200 < p.events[-1]["timestamp"] < 1700
    assert not g.qualifies(dict(p.report(), exit_code=0))


def test_recovery_and_gap():
    p = feed(46, 35000, 1200)
    for t in range(1205, 2400, 5):
        p.push(t, 82, 35000, 81559)
    assert p.level != 4
    p.push(2450, 80, 38000, 81559)
    assert p.status["windows"][30] is None
    p.missing(2570)
    assert p.level == 4 and not p.status["valid"]


def test_sampler_retry_and_transient_miss_tolerance(monkeypatch):
    import subprocess

    calls = []

    def flaky_smi(cmd, text=True, timeout=8):
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return "72, 42000, 81559\n"

    monkeypatch.setattr(g.subprocess, "check_output", flaky_smi)
    monkeypatch.setattr(g.time, "sleep", lambda _: None)
    assert g._query_nvidia_smi("GPU-TEST", retries=2, timeout=8) == (72, 42000, 81559)
    assert calls == [8, 8]

    p = g.Policy()
    p.push(1000, 70, 40000, 81559)
    p.missing(1017)
    assert p.status["valid"] is True
    p.missing(1035)
    assert p.status["valid"] is False


def test_admission_and_priorities():
    a, b, c = q.Task("a", ()), q.Task("b", (), gpu_ready=True), q.Task("c", (), ("a",))
    assert q.choose([c, a, b], set(), [], {}) == a
    assert q.choose([c, a, b], set(), [], {"state": "WARNING"}) == b
    assert q.choose([c], {"a"}, [b], {}) == c
    assert not q.choose([a], set(), [b], {"total_memory_mib": 65000})


def test_dependencies_failures_and_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path))
    a = q.Task("a", (sys.executable, "-c", "raise SystemExit(1)"))
    b = q.Task("b", ("must-not-run",), ("a",))
    with pytest.raises(ValueError):
        q.schedule([a, a])
    with pytest.raises(SystemExit) as exc:
        q.schedule([b, a])
    assert exc.value.code == 1 and g.draining()
    with pytest.raises(SystemExit) as exc:
        q.schedule([a])
    assert exc.value.code == 75


def test_checkpoint_atomicity(tmp_path, monkeypatch):
    files = {"rng_state.pt": {"round": 3}, "optimizer_state.pt": {"round": 3}}
    ck.commit(tmp_path, dict(last_completed_round=3), files)
    state = g.read(tmp_path / "resume_state.json")
    saved = ck.verify(tmp_path, state)
    with monkeypatch.context() as m:
        m.setattr(torch, "save", lambda *a: (_ for _ in ()).throw(OSError("storage")))
        with pytest.raises(OSError):
            ck.commit(tmp_path, dict(last_completed_round=4), files)
    assert state == g.read(tmp_path / "resume_state.json")
    (saved / "rng_state.pt").write_bytes(b"x")
    with pytest.raises(ValueError):
        ck.verify(tmp_path, state)


def test_replay_rejects_device_switch(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(",".join(g.SAMPLE_COLUMNS) + "\n0,a,0,1,100\n5,b,2,1,100\n")
    with pytest.raises(ValueError):
        g.replay(path)


def test_guarded_cpu_path_has_no_lock(tmp_path, monkeypatch):
    from pref_sdpo.gpu_slot import GpuSlot

    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", str(tmp_path / "file"))
    with GpuSlot("cpu") as slot:
        with slot.cpu_phase("cpu"):
            assert not slot.enabled
    assert not (tmp_path / "file").exists()


def test_preflight_rejects_unqualified(monkeypatch, tmp_path):
    monkeypatch.setattr(g, "ROOT", tmp_path)
    cfg = g.config("qwen3_hs2")
    with pytest.raises(FileNotFoundError):
        g.preflight(cfg, strict=True)
    assert g.qualification_status(cfg)["status"] == "missing"
    assert g.preflight(cfg) == cfg
    assert g.preflight(g.config("pilot"))["util"] == 50


def test_generation_batch_journal_restores_only_complete_batches(tmp_path, monkeypatch):
    from pref_sdpo import eval_main as ev

    monkeypatch.setattr(ev, "apply_chat_template_safe", lambda *a, **k: "prompt")
    monkeypatch.setattr(ev, "get_pad_token_id", lambda t: 0)

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 2
        padding_side = "right"

        def __call__(self, prompts, **kw):
            t = torch.ones((len(prompts), 2), dtype=torch.long)
            return Batch(input_ids=t, attention_mask=t)

        def decode(self, seq, **kwargs):
            return "answer"

    calls = []
    fail = True

    def generate(input_ids, **kwargs):
        calls.append(len(input_ids))
        if fail and len(calls) == 2:
            raise InterruptedError
        return torch.tensor([[1, 1, 3, 2]] * len(input_ids))

    model = torch.nn.Linear(1, 1)
    model.generate = generate
    tok = Tokenizer()

    def evaluate():
        return ev._generate_batch(
            model, tok, "qwen2", ["a", "b", "c"], batch_size=2, journal=tmp_path
        )

    with pytest.raises(InterruptedError):
        evaluate()
    fail = False
    result = evaluate()
    assert calls == [2, 1, 1]
    assert result == (["answer"] * 3, 1.0, 0, 2.0, [True] * 3, [2] * 3)
    assert tok.padding_side == "right"


def test_guarded_scoring_preserves_dedup_order_and_resumes(tmp_path, monkeypatch):
    import json
    from pref_sdpo import eval_main as ev

    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path / "guard"))
    train = dict(dataset="hs2_creative", method="base", seed=42, backbone="qwen2_7b")
    g.write(tmp_path / "train_summary.json", train)
    g.write(
        tmp_path / "eval_gen_meta.json",
        dict(
            train,
            model_family="qwen2",
            num_eval=4,
            uses_memory_prompt=False,
            mean_prompt_tokens=3,
            eos_stop_rate=1,
            think_leak_count=0,
        ),
    )
    rows = [
        dict(id=i, query=q, response="text") for i, q in enumerate(["a", "b", "a", "c"])
    ]
    (tmp_path / "eval_generations.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in rows)
    )
    judge = object.__new__(ev.PersonalizationRMEvaluator)
    judge.attribute = "creative"
    judge.rm_batch_size = 2
    calls = []

    def score(batch):
        calls.append(len(batch))
        if len(calls) == 2:
            raise InterruptedError
        return [0.5] * len(batch)

    judge.batch_score = score
    args = ev.parse_args(
        ["--run_dir", str(tmp_path), "--score_only", "--device", "cpu", "--rm_batch_size", "2"]
    )
    with pytest.raises(InterruptedError):
        ev.evaluate_run(args, shared_judge=judge)
    result = ev.evaluate_run(args, shared_judge=judge)
    assert result["metrics"]["armorm_if_100"] == 50 and calls == [2, 1, 1]


def test_supervisor_pause_exit_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "333")
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "_allocated_gpu_uuid", lambda: "GPU-allocated")
    monkeypatch.setattr(
        g.subprocess, "check_output", lambda *a, **k: "70, 30000, 81559"
    )
    monkeypatch.setattr(g, "validate_launch", lambda *args: None)
    from pref_sdpo.replay import source_digest
    cmd = [sys.executable, "-c", "raise SystemExit(75)"]
    monkeypatch.setenv("PREF_GUARD_SOURCE",source_digest())
    monkeypatch.setenv("PREF_GUARD_LAUNCH",g.launch_digest(g.config("smoke"),cmd,source_digest()))
    code = g.supervise(g.config("smoke"),cmd)
    assert code == 75
    data = g.read(tmp_path / "333/resume_manifest.json")
    assert data["job_id"] == "333" and data["gpu_uuid"] == "GPU-allocated"
    assert g.read(tmp_path / "333/summary.json")["exit_code"] == 75


def test_paused_task_cannot_unlock_dependent(tmp_path, monkeypatch):
    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        q.schedule(
            [
                q.Task("train", (sys.executable, "-c", "raise SystemExit(75)")),
                q.Task("eval", ("must-not-start",), ("train",)),
            ]
        )
    assert exc.value.code == 75
    assert g.read(tmp_path / "queue.json")["pending"] == ["eval"]


def test_staged_weights_job_local_and_immutable(tmp_path, monkeypatch):
    from pref_sdpo.gpu_slot import staged_weights

    source = tmp_path / "models" / "qwen"
    source.mkdir(parents=True)
    data = source / "model.safetensors"
    data.write_bytes(b"weights")
    (source / "config.json").write_text("{}")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("PREF_GUARD_SCRATCH", str(scratch))
    import shutil
    from types import SimpleNamespace

    monkeypatch.setattr(shutil, "disk_usage", lambda x: SimpleNamespace(free=20 << 30))
    local = staged_weights(str(source))
    assert local == str(scratch / "qwen")
    assert (scratch / "qwen" / data.name).read_bytes() == data.read_bytes()
    assert staged_weights(str(source)) == local
    data.write_bytes(b"modified")
    with pytest.raises(ValueError):
        staged_weights(str(source))


def test_staged_weights_insufficient_scratch_fallback(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    from pref_sdpo.gpu_slot import staged_weights

    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path / "guard"))
    (tmp_path / "scratch").mkdir()
    monkeypatch.setenv("PREF_GUARD_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setattr(shutil, "disk_usage", lambda x: SimpleNamespace(free=1024))
    model = tmp_path / "original"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"test")
    assert staged_weights(str(model)) == str(model)
