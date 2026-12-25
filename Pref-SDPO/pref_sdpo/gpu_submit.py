"""Single Slurm submission boundary for Pref-SDPO. Run from PLLM-TTA."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from pref_sdpo.gpu_guard import config, launch_digest, preflight, validate_launch
from pref_sdpo.gpu_compliance import assert_compliant
from pref_sdpo.replay import source_digest

PYTHON = [sys.executable, "-B", "-m"]


def submit_job(
    name,
    command,
    *,
    profile,
    walltime,
    output,
    cpus=8,
    dependency=None,
    snapshot=None,
    api=False,
    stage=None,
    followup=False,
):
    """Submit one H100 job. All GPU callers pass an argv, never a decorated Slurm command."""
    if isinstance(command, (str, bytes)):
        raise TypeError("GPU command must be an argv sequence")
    command = list(map(str, command))
    if (
        not command
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", name)
        or not re.fullmatch(r"\d+:[0-5]\d:[0-5]\d", walltime)
        or not any(map(int, walltime.split(":")))
    ):
        raise ValueError("Invalid job specification")
    if not isinstance(cpus, int) or cpus < 1:
        raise ValueError("Invalid CPU allocation")
    if not (Path.cwd() / "Pref-SDPO/pref_sdpo").is_dir():
        raise RuntimeError("Run from PLLM-TTA")
    limits = {"qwen2_hs2_m1e_diag": 1800, "qwen2_hs2_m1e_qual": 3600, "qwen2_hs2_m1e": 28800}
    if profile in limits:
        seconds = sum(int(n) * k for n, k in zip(walltime.split(":"), (3600, 60, 1)))
        if api or seconds > limits[profile]:
            raise ValueError("M1e requires offline execution within budget")
    assert_compliant()
    validate_launch(profile, command)
    cfg = config(profile)
    preflight(cfg)
    if profile in (
        "pilot",
        "smoke",
        "m0d",
        "m0e",
        "m0fb",
        "m0fc",
        "m0g_hs2_pilot",
        "m1b_fixed_qual",
        "m0g_prelude_pilot",
        "qwen2_hs2_m1d_qual",
    ) and (
        api
        or sum(int(n) * k for n, k in zip(walltime.split(":"), (3600, 60, 1))) > (2700 if profile == "m0e" else 3600)
    ):
        raise ValueError("Qualification jobs are offline and limited to one hour")
    if subprocess.check_output(
        ["squeue", "--me", "-h", "-n", name, "-o", "%i"], text=True, timeout=20
    ).strip():
        raise RuntimeError(f"Duplicate Slurm job {name}")
    src = Path(snapshot or "Pref-SDPO").resolve()
    source = source_digest()
    if snapshot:
        from pref_sdpo.replay import fingerprint
        from pref_sdpo.gpu_guard import sha

        observed = fingerprint(
            {p.name: sha(p) for p in (src / "pref_sdpo").glob("*.py")}
        )
        if src.name != source or observed != source:
            raise ValueError("Snapshot digest mismatch")
    setup = [
        "set -eu",
        "unset PREF_GUARD_DIR PREF_GUARD_STAGE PREF_GUARD_TASK PREF_SDPO_GPU_LOCK PREF_GUARD_SCRATCH PREF_PILOT_DRILL PREF_PILOT_DELAY",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export PYTHONPATH=" + shlex.quote(f"{src}:{Path.cwd()}"),
        "export PREF_GUARD_SOURCE=" + source,
        "export PREF_GUARD_LAUNCH=" + launch_digest(cfg, command, source),
    ]
    if stage:
        setup.append("export PREF_GUARD_STAGE=" + shlex.quote(stage))
    if api:
        setup.extend(
            [
                "source scripts/env_api.sh >/dev/null",
                'tok=$(tr -d "[:space:]" < scripts/.api_proxy_token)',
                'test -n "$tok"',
                'export TPOP2_HTTPS_PROXY="http://tpop:$tok@172.16.177.9:18765"',
                "unset tok",
            ]
        )
        if followup:
            from pref_sdpo.m1_gate import SIM_MODEL, JUDGE_MODEL

            setup.extend(
                [
                    f"export TPOP2_USER_MODEL={shlex.quote(SIM_MODEL)} TPOP2_JUDGE_MODEL={shlex.quote(JUDGE_MODEL)}",
                    "export PREF_SDPO_REQUIRE_VALID_FEEDBACK=1 PREF_SDPO_ALIGN_REUSED_PROFILE=1",
                ]
            )
    else:
        setup.append(
            "unset TPOP2_API_KEY TPOP2_HTTPS_PROXY OPENAI_API_KEY PREF_V4_LEDGER"
        )
    setup.append(
        "exec "
        + shlex.join(
            [
                *PYTHON,
                "pref_sdpo.gpu_guard",
                "run",
                "--profile",
                profile,
                "--",
                *command,
            ]
        )
    )
    options = [
        f"--job-name={name}",
        f"--chdir={Path.cwd()}",
        f"--output={Path(output).resolve()}",
        "--partition=gpu",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cpus}",
        "--gres=gpu:nvidia_h100_80gb_hbm3:1",
        f"--time={walltime}",
        "--open-mode=append",
    ]
    if dependency:
        if not str(dependency).isdecimal():
            raise ValueError("Invalid job dependency")
        options.extend(
            [f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"]
        )
    exclude = os.getenv("PREF_SUBMIT_EXCLUDE", "").strip()
    if exclude:
        if not re.fullmatch(r"[A-Za-z0-9_.\[\],-]+", exclude):
            raise ValueError("Invalid PREF_SUBMIT_EXCLUDE nodelist")
        options.append(f"--exclude={exclude}")
    return _submit(options, "bash -c " + shlex.quote("\n".join(setup)))


def submit_cpu(name, command, *, output, cpus, walltime, dependency=None):
    options = [
        f"--job-name={name}",
        f"--chdir={Path.cwd()}",
        f"--output={Path(output).resolve()}",
        "--open-mode=append",
        "--partition=cpu",
        "--mem=4G",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cpus}",
        f"--time={walltime}",
    ]
    if dependency:
        if not str(dependency).isdecimal():
            raise ValueError("Invalid CPU dependency")
        options.append(f"--dependency=afterany:{dependency}")
    return _submit(options, command)


def _submit(options, wrapped):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
    }
    request = ["sbatch", "--parsable", *options, "--wrap=" + wrapped]
    job = (
        subprocess.check_output(request, text=True, timeout=30, env=env)
        .strip()
        .split(";")[0]
    )
    if not job.isdecimal():
        raise RuntimeError("Invalid Slurm response")
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    print(
        submit_job(
            a.name, cmd, profile=a.profile, walltime=a.time, output=a.output, api=a.api
        )
    )


if __name__ == "__main__":
    main()
