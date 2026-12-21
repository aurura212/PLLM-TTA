"""Commit immutable checkpoint generations. The JSON pointer is the commit record."""

from pathlib import Path
import tempfile
import torch

from pref_sdpo.gpu_guard import progress, sha, write


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(v) for v in value)
    return value


def commit(folder, payload, files):
    tmp = Path(tempfile.mkdtemp(prefix=".pending-", dir=folder))
    for name, data in files.items():
        torch.save(data, tmp / name)
    payload["files"] = {k: sha(tmp / k) for k in files}
    generation = folder / ("state-" + tmp.name.split("-", 1)[1])
    payload["generation"] = generation.name
    write(tmp / "resume_state.json", payload)
    tmp.rename(generation)
    for name in files:
        alias = folder / ("." + name + ".link")
        alias.unlink(missing_ok=True)
        alias.symlink_to(Path(generation.name) / name)
        alias.replace(folder / name)
    write(folder / "resume_state.json", payload)
    progress(
        checkpoint=str((folder / "resume_state.json").resolve()),
        saved_round=payload["last_completed_round"],
    )


def verify(folder, state):
    if "generation" not in state:
        return folder
    current = folder / state["generation"]
    if not state.get("files") or any(
        sha(current / k) != v for k, v in state["files"].items()
    ):
        raise ValueError("Damaged checkpoint")
    return current
