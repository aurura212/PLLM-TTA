"""Single-allocation, offline reproducibility probe. No production qualifications."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import sys

from pref_sdpo import gpu_guard as guard
from pref_sdpo.gpu_scheduler import Task, schedule
from pref_sdpo.guard_pilot import DELAYS, PLAN, STREAMS, MANIFEST
from pref_sdpo.replay import append_record, source_digest

ARMS = ("T0", "T1", "T2", "T3", "T3R", "T4", "T4R")
DATA = STREAMS[:2]
BASE = (sys.executable, "-B", "-m", "pref_sdpo.diagnosis")
STAGE = Path("Pref-SDPO/experiment_steps/Stage_M0e_gradient_diagnosis")


def inputs():
    paths = [MANIFEST, STAGE / "01_instruction.md",
             Path("data/helpsteer2/helpsteer2_train_queries.json"),
             Path("data/UltraFeedback_ultrachat.json")]
    return {str(path): guard.sha(path) for path in paths}


def submit():
    from pref_sdpo.gpu_submit import submit_job
    from pref_sdpo.v4_submit import snapshot

    root = guard.ROOT
    tests = (root / "pytest_m0e.log").read_text()
    if " passed" not in tests or any(x in tests for x in (" failed", " skipped", " error ")):
        raise ValueError("Incomplete regression")
    with (root / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = root / "m0e.json"
        if ledger.exists():
            raise ValueError("Single diagnosis allocation already recorded")
        data = inputs()
        for path, value in guard.read(root / "116848.json")["inputs"].items():
            if not path.endswith(".md") and data[path] != value:
                raise ValueError("Changed reference data")
        src = snapshot()
        job = submit_job("pref_m0e", BASE + ("execute",), profile="m0e",
                         walltime="00:45:00", output=root / "m0e_%j.log", snapshot=src)
        guard.write(ledger, dict(job=job, inputs=data, source=src.name, api=0))
        print(job)


def tasks():
    queue = []
    previous = ()
    for arm in ARMS:
        names = tuple(f"m0e/qwen2_7b/{ds}/pref_sdpo/42/{arm}" for ds in DATA)
        for name, ds in zip(names, DATA):
            queue.append(Task(name, BASE + ("worker", arm, ds), needs=previous))
        previous = names
    return queue


def tensor_hash(tensor):
    import torch
    if tensor is None:
        return None
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


class Trace:
    def __init__(self, folder, model, device):
        self.path = folder / "trace.jsonl"
        self.device = device
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.logits = []
        self.active = False
        model.register_forward_hook(self.forward, with_kwargs=True)

    def forward(self, model, args, kwargs, output):
        if self.active:
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.logits.append(dict(tokens=tensor_hash(ids), last=tensor_hash(output.logits[:, -1, :])))

    def capture(self, idx, attempt, phase, rng):
        import torch
        from pref_sdpo.repro import state
        from pref_sdpo.replay import fingerprint
        self.active = phase != "after"
        gradients = phase.startswith("backward")
        values = {n: tensor_hash(p.grad if gradients else p) for n, p in self.params}
        append_record(self.path, dict(
            round=idx, attempt=attempt, phase=phase, tensors=values, logits=self.logits,
            global_rng=fingerprint(state()), cpu=tensor_hash(torch.get_rng_state()), cuda=tensor_hash(torch.cuda.get_rng_state(self.device)),
            python=hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()))
        self.logits = []


def worker(arm, ds):
    if arm.startswith("T3"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from pref_sdpo import train_online, guard_checkpoint
    from contextlib import nullcontext

    guard.require_gpu_guard("cuda:0", backbone="qwen2_7b", dataset=ds)
    folder = guard.home() / "diagnosis" / arm / ds
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(PREF_PILOT_DRILL="3", PREF_DIAG_ARM=arm,
                      PREF_PILOT_DELAY=",".join(map(str, DELAYS[DATA.index(ds)])))
    context = nullcontext()
    if arm.startswith("T3"):
        torch.use_deterministic_algorithms(True)
    if arm.startswith("T4"):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        context = sdpa_kernel(SDPBackend.MATH)
    guard.write(folder / "mode.json", dict(pid=os.getpid(), arm=arm, torch=str(torch.__version__),
                strict=torch.are_deterministic_algorithms_enabled()))
    try:
        with context:
            train_online.main(["--dataset", ds, "--backbone", "qwen2_7b", "--seed", "42",
                "--protocol", "v4", "--method", "pref_sdpo", "--max_rounds", str(PLAN[ds]),
                "--save_every", "10", "--gradient_checkpointing", "--resume",
                "--require_valid_feedback", "--offline_mock_sim", "--max_new_tokens", "256",
                "--dev_manifest", str(MANIFEST.resolve()), "--output_dir", str(folder.resolve())])
    except SystemExit as exc:
        guard.boundary()
        if exc.code != guard.PAUSE:
            raise RuntimeError("Unexpected stop") from exc
        checkpoint = folder / "checkpoints"
        state = guard.read(checkpoint / "resume_state.json")
        guard_checkpoint.verify(checkpoint, state)
        if state["last_completed_round"] != 3 or state["nan_count"] or state["empty_count"] or state["think_leaks"]:
            raise ValueError("Invalid R3 checkpoint")
        guard.write(folder / "done.json", dict(rounds=3, steps=state["actual_steps"]))
    except RuntimeError as exc:
        if not arm.startswith("T3") or "deterministic implementation" not in str(exc):
            raise
        guard.write(folder / "unsupported.json", dict(error=str(exc)))
    else:
        raise RuntimeError("Missing diagnostic boundary")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["submit", "execute", "worker"])
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("dataset", nargs="?", choices=DATA)
    args = parser.parse_args()
    if args.action == "submit":
        return submit()
    folder = guard.home()
    if folder is None:
        raise RuntimeError("Missing supervision")
    record = guard.read(guard.ROOT / "m0e.json")
    if (record["job"] != folder.name or record["source"] != source_digest()
            or record["inputs"] != inputs()
            or guard.read(folder / "config.json")["config"] != guard.config("m0e")):
        raise ValueError("Unexpected diagnostic identity")
    if args.action == "execute":
        schedule(tasks())
    else:
        worker(args.arm, args.dataset)


if __name__ == "__main__":
    main()
