"""CPU-only checks for the launch boundary, liveness and prohibited launch patterns."""

import os
from pathlib import Path
import sys
import time

import pytest

from pref_sdpo import gpu_compliance as audit, gpu_submit as submit, gpu_guard as guard
from pref_sdpo.gpu_slot import GpuSlot
from pref_sdpo.replay import source_digest


def test_workspace_complies():
    root = Path(__file__).resolve().parents[1]
    assert not audit.scan(root)
    for file in audit.REQUIRED:
        assert (root / file).is_file()


@pytest.mark.parametrize(
    "body,rule",
    [
        ('import os; os.system("/usr/bin/sbatch --gres=gpu:1 run")', "01"),
        ('import subprocess; subprocess.run(["s"+"run", "python"])', "01"),
        ("supervise(config,cmd)", "02"),
        ("from transformers import AutoModel as M; M.from_pretrained(path)", "03"),
        ('from x import load_backbone as f; f("qwen2_7b")', "03"),
        ('with GpuSlot("cuda:0"):\n sim.simulate_ab_choice()', "04"),
        ('with GpuSlot("cuda:0"):\n sim.judge_prelude_resolution()', "07"),
        ("resubmit(info)", "09"),
        ('dummy = torch.empty(20, device="cuda")', "10"),
    ],
)
def test_unsafe_python(body, rule):
    assert any("GPU-" + rule in x for x in audit.audit_python("new.py", body))


@pytest.mark.parametrize(
    "body",
    [
        "sbatch train.sh",
        "srun python train.py",
        "#SBATCH --partition=gpu",
        "python -m pref_sdpo.train_online --resume",
        "python -m pref_sdpo.gpu_guard resume --job-id 8 --submit",
    ],
)
def test_unsafe_shell(body):
    assert audit.audit_shell("new.sh", body)


def test_untracked_nested_script_and_cpu_exemption(tmp_path):
    path = tmp_path / "experimental" / "pilot.sh"
    path.parent.mkdir()
    path.write_text("python -m pref_sdpo.eval_main --score_only --device cpu")
    assert not audit.scan(tmp_path)
    path.write_text("sbatch x")
    assert audit.scan(tmp_path)


def test_submit_denied_before_slurm(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])

    def unexpected(*a, **k):
        pytest.fail("Slurm contacted")

    monkeypatch.setattr(submit.subprocess, "check_output", unexpected)
    opts = dict(walltime="01:00:00", output="log")
    for profile in ("pilot", "smoke"):
        with pytest.raises(RuntimeError, match="offline"):
            submit.submit_job("bad", ["bash", "train.sh"], profile=profile, **opts)
    monkeypatch.setattr(guard, "ROOT", Path("/missing-test-proof"))
    monkeypatch.setenv("PREF_GUARD_STRICT_QUAL", "1")
    with pytest.raises(FileNotFoundError):
        submit.submit_job("bad", ["python", "train.py"], profile="unqualified", **opts)
    monkeypatch.delenv("PREF_GUARD_STRICT_QUAL")

    def reject():
        raise RuntimeError("noncompliant")

    monkeypatch.setattr(submit, "assert_compliant", reject)
    with pytest.raises(RuntimeError, match="noncompliant"):
        submit.submit_job("bad", ["python", "train.py"], profile="example", **opts)


def test_submission_wraps_one_supervisor(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    calls = []

    def record(cmd, **kwargs):
        calls.append(cmd)
        return "333;cluster" if cmd[0] == "sbatch" else ""

    monkeypatch.setattr(submit.subprocess, "check_output", record)
    cmd = [sys.executable, "-B", "-m", "pref_sdpo.guard_pilot", "execute"]
    assert (
        submit.submit_job(
            "test", cmd, profile="pilot", walltime="01:00:00", output="log"
        )
        == "333"
    )
    assert calls[-1][-1].count("pref_sdpo.gpu_guard run") == 1
    assert "--profile pilot --" in calls[-1][-1]
    assert "--gres=gpu:nvidia_h100_80gb_hbm3:1" in calls[-1]
    assert "PREF_GUARD_SOURCE" in calls[-1][-1]


def test_direct_cuda_calls_fail_before_loading(tmp_path, monkeypatch):
    from pref_sdpo import train_online, templates, eval_main, memory

    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    guard.require_gpu_guard("cpu", locked=True)
    for call in [
        lambda: train_online.run(
            train_online.TrainConfig(output_dir=str(tmp_path / "bad"))
        ),
        lambda: templates.load_backbone("unavailable"),
        lambda: memory.LocalTextEmbedder(device="cuda:0")._ensure_loaded(),
    ]:
        with pytest.raises(RuntimeError, match="supervised"):
            call()
    assert not (tmp_path / "bad").exists()
    guard.write(
        tmp_path / "train_summary.json",
        dict(backbone="qwen2_7b", method="base", dataset="hs2_creative", seed=42),
    )
    with pytest.raises(RuntimeError, match="supervised"):
        eval_main.evaluate_run(eval_main.parse_args(["--run_dir", str(tmp_path)]))


@pytest.fixture
def supervised(tmp_path, monkeypatch):
    job = str(8000000000 + os.getpid())
    folder = tmp_path / job
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("PREF_GUARD_DIR", str(folder))
    monkeypatch.setenv("PREF_SDPO_GPU_LOCK", f"/tmp/pref_sdpo_{job}.lock")
    monkeypatch.setattr(guard, "_allocated_gpu_uuid", lambda: "GPU-test")
    guard._binding.cache_clear()
    pid = os.getppid()
    info = dict(
        config=guard.config("smoke"),
        job_id=job,
        source=source_digest(),
        pid=pid,
        start_ticks=guard._ancestor(pid),
        gpu_uuid="GPU-test",
        argv=[sys.executable, "-B", "-m", "pref_sdpo.v4", "--stage", "smoke"],
    )
    launched = [
        sys.executable,
        "-B",
        "-m",
        "pref_sdpo.gpu_guard",
        "run",
        "--profile",
        "smoke",
        "--",
        *info["argv"],
    ]
    monkeypatch.setattr(guard, "_supervisor_argv", lambda pid: launched)
    guard.write(folder / "config.json", info)
    guard.write(folder / "status.json", dict(valid=True, timestamp=time.time()))
    yield folder
    guard._binding.cache_clear()


def test_live_guard_requires_held_lock(supervised):
    guard.require_gpu_guard("cuda")
    with pytest.raises(RuntimeError, match="held"):
        guard.require_gpu_guard("cuda", locked=True)
    lock = Path(os.environ["PREF_SDPO_GPU_LOCK"])
    try:
        with GpuSlot("cuda:0") as slot:
            guard.require_gpu_guard("cuda:0", locked=True)
            with slot.cpu_phase("io"):
                with pytest.raises(RuntimeError, match="held"):
                    guard.require_gpu_guard("cuda:0", locked=True)
    finally:
        lock.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pid", 1),
        ("start_ticks", -1),
        ("gpu_uuid", "GPU-other"),
        ("job_id", "1"),
        ("source", "changed"),
    ],
)
def test_wrong_binding_rejected(supervised, field, value):
    path = supervised / "config.json"
    guard.write(path, {**guard.read(path), field: value})
    with pytest.raises(RuntimeError):
        guard.require_gpu_guard("cuda")


def test_stale_or_wrong_device(supervised):
    with pytest.raises(RuntimeError):
        guard.require_gpu_guard("cuda:1")
    with pytest.raises(RuntimeError):
        guard.require_gpu_guard("cuda", backbone="qwen3_8b")
    guard.write(
        supervised / "status.json", dict(valid=True, timestamp=time.time() - 60)
    )
    with pytest.raises(RuntimeError, match="stale"):
        guard.require_gpu_guard("cuda")


@pytest.mark.parametrize(
    "prefix",
    [
        "    if debug:\n        require_gpu_guard(device, locked=True)",
        "    def never_called():\n        require_gpu_guard(device, locked=True)",
        '    require_gpu_guard("cpu", locked=True)',
        "    require_gpu_guard(device, locked=False)",
    ],
)
def test_unrelated_guard_does_not_protect_cuda(prefix):
    body = "def train(device):\n" + prefix + "\n    model.generate(ids)"
    assert any("GPU-03" in x for x in audit.audit_python("new.py", body))


def test_guarded_new_operator_and_external_feedback():
    body = """def step(device):
    with GpuSlot(device) as slot:
        require_gpu_guard(device, locked=True)
        model.generate(ids)
        with slot.simulator_wait():
            simulator.simulate_ab_choice()
"""
    assert not audit.audit_python("new.py", body)
    assert audit.audit_shell(
        "pilot.sh", "# PREF_GUARD_DIR:?\npython -m pref_sdpo.eval_main --score_only"
    )
    assert audit.audit_shell(
        "pilot.sh", 'python -m pref_sdpo.eval_main\n: "${PREF_GUARD_DIR:?}"'
    )


@pytest.mark.parametrize(
    "cmd",
    [
        'subprocess.run(["python", "-m", "pref_sdpo.gpu_guard", "run", "--", "train"])',
        'subprocess.check_call(["python", "-m", "pref_sdpo.gpu_guard", "resume", "--submit"])',
    ],
)
def test_forbidden_launcher_in_python(cmd):
    assert audit.audit_python("new.py", cmd)


def test_missing_submission_and_launcher_drift(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("PREF_GUARD_SOURCE", raising=False)
    monkeypatch.delenv("PREF_GUARD_LAUNCH", raising=False)
    monkeypatch.setattr(
        guard, "_allocated_gpu_uuid", lambda: pytest.fail("device queried")
    )
    cfg = guard.config("qwen2_hs2")
    script = tmp_path / "runner.sh"
    script.write_text("echo first")
    argv = ["bash", str(script)]
    with pytest.raises(RuntimeError, match="submission"):
        guard.supervise(cfg, argv)
    source = source_digest()
    monkeypatch.setenv("PREF_GUARD_SOURCE", source)
    monkeypatch.setenv("PREF_GUARD_LAUNCH", guard.launch_digest(cfg, argv, source))
    script.write_text("echo changed")
    with pytest.raises(RuntimeError, match="submission"):
        guard.supervise(cfg, argv)


def test_proof_bound_to_actual_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    source = source_digest()
    cfg = guard.config("qwen2_hs2")
    record = dict(
        config=guard.config("pilot"),
        job_id="17",
        source=source,
        qualification_for="qwen2_hs2",
    )
    guard.write(tmp_path / "17/config.json", record)
    guard.write(
        tmp_path / "17/summary.json",
        dict(
            duration_sec=2800,
            coverage=1,
            mean_utilization_pct=70,
            min_rolling_30min_pct=63,
            min_memory_30min_mib=35000,
            exit_code=0,
            state="NORMAL",
        ),
    )
    for profile in ("qwen2_hs2", "qwen2_prelude", "qwen3_hs2"):
        guard.write(
            tmp_path / "qualified" / (profile + ".json"),
            dict(source=source, job_id="17", config=guard.config(profile)),
        )
    assert guard.preflight(cfg, strict=True) == cfg
    for profile in ("qwen2_prelude", "qwen3_hs2"):
        with pytest.raises(RuntimeError):
            guard.preflight(guard.config(profile), strict=True)
    guard.write(tmp_path / "17/config.json", dict(record, source="old"))
    with pytest.raises(RuntimeError):
        guard.preflight(cfg, strict=True)
    assert guard.qualification_status(cfg)["status"] != "matched"
    assert guard.preflight(cfg) == cfg
    with pytest.raises(ValueError, match="lower"):
        guard.preflight(dict(profile="qwen2_hs2", util=49, memory=24576))


@pytest.mark.parametrize("time_limit", ["00:00:00", "02:00:00"])
def test_qualification_no_unbounded_budget(monkeypatch, time_limit):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setattr(
        submit.subprocess,
        "check_output",
        lambda *a, **k: pytest.fail("Slurm contacted"),
    )
    with pytest.raises(ValueError):
        submit.submit_job(
            "pilot",
            [sys.executable, "-B", "-m", "pref_sdpo.guard_pilot", "execute"],
            profile="pilot",
            walltime=time_limit,
            output="log",
        )


def test_unrelated_live_parent_is_not_a_supervisor(supervised, monkeypatch):
    monkeypatch.setattr(guard, "_supervisor_argv", lambda pid: ["bash", "run.sh"])
    with pytest.raises(RuntimeError, match="Supervisor command"):
        guard.require_gpu_guard("cuda")


def test_changed_workload_and_completed_supervisor(supervised):
    guard.write(supervised / "summary.json", dict(exit_code=0))
    with pytest.raises(RuntimeError, match="unavailable"):
        guard.require_gpu_guard("cuda")
    with pytest.raises(ValueError, match="lower"):
        guard.preflight(dict(profile="smoke", util=49, memory=24576))
