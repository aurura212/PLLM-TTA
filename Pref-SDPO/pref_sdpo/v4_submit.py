"""Snapshot tested V4 sources and submit isolated, budget-limited Slurm jobs."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from pref_sdpo.replay import source_digest
from pref_sdpo.gpu_submit import submit_job
from pref_sdpo.v4 import STAGES, DEV, AUDIT, M1A, require
from pref_sdpo.v4_audit import file_hash, write_json, read_json


def snapshot():
    root = DEV / "snapshots" / source_digest()
    folder = root / "pref_sdpo"
    folder.mkdir(parents=True, exist_ok=True)
    for p in Path(__file__).parent.glob("*.py"):
        target = folder / p.name
        if not target.exists():
            shutil.copy2(p, target)
        require(file_hash(target) == file_hash(p), "Snapshot integrity failure")
    return root.resolve()


def submit(stage, dependency=None):
    require(Path("Pref-SDPO/pref_sdpo").is_dir(), "Run from PLLM-TTA")
    require((DEV / "pytest.log").is_file(), "Missing CPU test record")
    log = (DEV / "pytest.log").read_text()
    require(
        " passed" in log and " failed" not in log and " skipped" not in log,
        "Failed CPU test record",
    )
    audit = read_json(AUDIT)
    extra = sum(not audit["reuse"][m] for m in ("online_dpo", "grasp_rtv"))
    hours = {
        "smoke": 1,
        "B": 10,
        "C": 12,
        "D": 16,
        "pilot": 5 + extra,
        "expand": 10 + 4 * extra,
    }
    phases = {"development": ("B", "C", "D"), "validation": ("pilot", "expand")}.get(
        stage, (stage,)
    )
    hours[stage] = sum(hours[k] for k in phases)
    profile = "smoke" if stage == "smoke" else "qwen2_hs2"
    root = snapshot()
    name = "m1a_v4_" + stage
    if stage != "smoke":
        subprocess.run(
            ["pgrep", "-f", r"^([^ ]*/)?python([0-9.]*)? (.*[/])?api_proxy.py( |$)"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    base = [sys.executable, "-B", "-m", "pref_sdpo.v4", "--stage"]
    commands = [
        shlex.join(["timeout", "--kill-after=60", f"{hours[phase]}h", *base, phase])
        for phase in phases
    ]
    command = (
        [*base, "smoke"] if stage == "smoke" else ["bash", "-ec", "\n".join(commands)]
    )
    job = submit_job(
        name,
        command,
        profile=profile,
        walltime=f"{hours[stage]:02d}:00:00",
        cpus=4,
        output=DEV / (name + "_%j.log"),
        dependency=dependency,
        snapshot=root,
        api=stage != "smoke",
        stage=stage,
    )
    write_json(
        DEV / f"manifests/{job}.json",
        dict(
            stage=stage,
            dependency=dependency,
            snapshot=str(root),
            hours=hours[stage],
            instructions=file_hash(M1A / "01_instruction.md"),
        ),
    )
    print(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*STAGES, "development", "validation"))
    parser.add_argument("--after")
    args = parser.parse_args()
    submit(args.stage, args.after)
