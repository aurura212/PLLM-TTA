"""Explicit, one-time migration for the supervised 121996 pause."""

from dataclasses import asdict
from pathlib import Path
import shutil
from pref_sdpo.m1b import (
    ROOT,
    units,
    guard,
    require,
    read_json,
    read_jsonl,
    write_json,
    source_digest,
    fingerprint,
    load_dev,
    MANIFEST,
    load_helpsteer2_split,
    DEFAULT_SYSTEM_PROMPT,
)
from pref_sdpo.guard_checkpoint import verify

OLD = "1661b729bce4f908d6f5d58d56878fc0aa3717fb4427ddd64c6288bdb85c8f8c"
DEST = ROOT / "resume_121996"


def identity(u, version):
    split = load_helpsteer2_split(u.dataset, u.seed, num_train=100)
    exclude = [
        x["query"]
        for x in split["train"] + split["test"] + load_dev(MANIFEST, u.dataset)
    ]
    scope = [
        u.backbone,
        "bfloat16",
        256,
        DEFAULT_SYSTEM_PROMPT,
        version,
        u.attention_policy,
        u.semantic_guard,
    ]
    base = fingerprint(
        [
            scope,
            {k: v for k, v in asdict(u).items() if k != "needs"},
            split["train"][:50],
            exclude,
        ]
    )
    src = Path(u.reuse_profile_from)
    return fingerprint(
        [
            base,
            read_jsonl(src / "interactions.jsonl"),
            (src / "replay_audit.jsonl").read_bytes().hex(),
        ]
    )


def verify_copy():
    info = read_json(ROOT / "migration.json")
    require(
        info["source"] == source_digest() and len(info["states"]) == 8,
        "Recovery snapshot mismatch",
    )
    for p, digest in info["states"].items():
        require(guard.sha(Path(p)) == digest, "Recovery pointer changed")


def prepare():
    job = guard.ROOT / "121996"
    manifest = guard.read(job / "resume_manifest.json")
    require(
        manifest["source"] == OLD
        and guard.read(job / "summary.json")["exit_code"] == 75,
        "Wrong pause",
    )
    old = guard.ROOT / "snapshots" / OLD / "pref_sdpo"
    hashes = {p.name: guard.sha(p) for p in old.glob("*.py")}
    require(fingerprint(hashes) == OLD, "Old snapshot changed")
    changes = {
        p.name
        for p in Path(__file__).parent.glob("*.py")
        if hashes.get(p.name) != guard.sha(p)
    }
    require(
        changes
        == {
            "m1b_resume.py",
            "gpu_guard.py",
            "m1b.py",
            "resident_engine.py",
            "replay.py",
        },
        str(changes),
    )
    new = source_digest()
    tmp = ROOT / "staging_121996"
    require(not DEST.exists() and not tmp.exists(), "Recovery already staged")
    states = {}
    for a, b in zip(units(ROOT / "runs", 50)[:8], units(DEST, 50)[:8]):
        p = Path(a.output_dir)
        s = read_json(p / "checkpoints/resume_state.json")
        require(
            s["last_completed_round"] == 10
            and s["actual_steps"] == 30
            and s["run_fingerprint"] == identity(a, OLD),
            "Invalid original identity",
        )
        require(
            set(s["files"]) == {"rng_state.pt", "round_010.pt", "optimizer_state.pt"},
            "Incomplete state",
        )
        d = tmp / p.relative_to((ROOT / "runs").resolve())
        shutil.copytree(p, d, symlinks=True)
        verify(d / "checkpoints", s)
        s.update(
            run_fingerprint=identity(b, new),
            ckpt_path=str(Path(b.output_dir) / "checkpoints/round_010.pt"),
        )
        pointer = d / "checkpoints/resume_state.json"
        write_json(pointer, s)
        states[str(Path(b.output_dir) / "checkpoints/resume_state.json")] = guard.sha(
            pointer
        )
        print(a.unit_id, "verified", flush=True)
    tmp.rename(DEST)
    write_json(ROOT / "migration.json", dict(source=new, previous=OLD, states=states))
    verify_copy()


if __name__ == "__main__":
    prepare()
