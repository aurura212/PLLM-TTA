"""Stream-local V4 evaluation with one generation model and one sequential judge load."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import io
from pathlib import Path
import time

import torch

from pref_sdpo import eval_main as ev
from pref_sdpo.gpu_slot import GpuSlot, staged_weights
from pref_sdpo.gpu_guard import boundary, progress, require_gpu_guard
from pref_sdpo.lora import disable_lora, iter_lora_modules, load_lora_state_dict, unmerge_lora
from pref_sdpo.m1_gate import read_json, read_jsonl
from pref_sdpo.replay import source_digest
from pref_sdpo.v4_audit import MANIFEST, load_dev, write_json as write_json


def valid_generation(folder, train, expected):
    """An interrupted, unscored generation may only be reused for its original inputs."""
    try:
        meta = read_json(folder / "eval_gen_meta.json")
        rows = read_jsonl(folder / "eval_generations.jsonl")
        if any(meta[k] != train[k] for k in ("dataset", "backbone", "method", "seed")):
            return False
        mem = ev.uses_memory_prompt(train["method"])
        rubric = train["final_rubric"]
        if (meta["max_new_tokens"] != 256 or meta["think_leak_count"] or
                meta["uses_memory_prompt"] != mem or not len(rows) == meta["num_eval"] == len(expected)):
            return False
        for row, item in zip(rows, expected):
            query = item["query"]
            prompt = ev.teacher_user(query, guideline=rubric) if mem and rubric.strip() else query
            if (row["query"] != query or row["id"] != item["id"] or row["eval_prompt"] != prompt
                    or row["uses_memory_prompt"] != mem or not row["response"].strip()):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _load_ckpt_with_sha(ckpt_path: str | Path) -> tuple[dict, str]:
    raw = Path(ckpt_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    state = payload["lora_state_dict"] if isinstance(payload, dict) and "lora_state_dict" in payload else payload
    return state, digest


def generate_jobs(jobs, items, *, shared=None, gpu_base_cache=None, cached_source_digest=None):
    if not jobs:
        return
    first = jobs[0][1]
    require_gpu_guard("cuda:0",locked=True,backbone=first["backbone"],dataset=first["dataset"])
    if shared is None:
        shared = ev.load_backbone(staged_weights(first["backbone"]), device="cuda:0", dtype="bfloat16")
        ev.inject_lora(shared[1], r=8, alpha=16., dropout=0.)
    model = shared[1]
    lora_modules = list(iter_lora_modules(model))
    digest = cached_source_digest if cached_source_digest is not None else source_digest()
    use_cache = gpu_base_cache is not None and bool(lora_modules)
    ckpt_paths = [
        (getattr(args, "ckpt", None) or train.get("checkpoint_path")) if ev.is_parametric_method(train["method"]) else None
        for _, train, args in jobs
    ]
    def _enqueue_ckpt(idx):
        cp = ckpt_paths[idx]
        return prefetch.submit(_load_ckpt_with_sha, cp) if cp and Path(cp).is_file() else None

    with ThreadPoolExecutor(max_workers=2) as prefetch:
        inflight = {}
        for i in range(min(2, len(jobs))):
            inflight[i] = _enqueue_ckpt(i)
        for i, (folder, train, args) in enumerate(jobs):
            fut = inflight.pop(i, None)
            if i + 2 < len(jobs):
                inflight[i + 2] = _enqueue_ckpt(i + 2)
            identity = {k: train[k] for k in ("backbone", "dataset", "method", "seed")}
            boundary()
            progress(output=str(folder))
            print(f"[V4 generate] {folder}", flush=True)
            if ev.is_parametric_method(train["method"]):
                if use_cache and fut is not None:
                    state, c_sha = fut.result()
                    load_lora_state_dict(model, state)
                    with torch.no_grad():
                        for name, mod in lora_modules:
                            orig = gpu_base_cache[name]
                            delta = (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
                            merged_fp32 = orig.float() + delta.to(device=orig.device, dtype=torch.float32)
                            mod.base_layer.weight.data.copy_(merged_fp32.to(dtype=orig.dtype))
                            mod.merged = True
                    try:
                        ev._generate_and_save(
                            args, folder, train, shared_model=shared, shared_items=items,
                            premerged=True, cached_source_digest=digest, ckpt_sha=c_sha, **identity,
                        )
                    finally:
                        with torch.no_grad():
                            for name, mod in lora_modules:
                                mod.base_layer.weight.data.copy_(gpu_base_cache[name])
                                mod.merged = False
                else:
                    try:
                        ev._generate_and_save(
                            args, folder, train, shared_model=shared, shared_items=items,
                            cached_source_digest=digest, **identity,
                        )
                    finally:
                        unmerge_lora(model)
            else:
                with disable_lora(model):
                    ev._generate_and_save(
                        args, folder, train, shared_model=shared, shared_items=items,
                        cached_source_digest=digest, **identity,
                    )


def score_jobs(jobs, *, judge=None):
    if not jobs:
        return
    _, train, args = jobs[0]
    require_gpu_guard(args.device,locked=True,backbone=train["backbone"],dataset=train["dataset"])
    if judge is None:
        judge = ev.PersonalizationRMEvaluator(attribute=train["dataset"][4:], device=args.device,
                                              rm_batch_size=args.rm_batch_size, model_path=staged_weights(args.armorm_path))
    for folder, _, args in jobs:
        boundary()
        progress(output=str(folder))
        print(f"[V4 score] {folder}", flush=True)
        args.score_only = True
        ev.evaluate_run(args, shared_judge=judge)


def _prepare_stream_jobs(folders, ds, seed, official=False):
    items = ev.load_helpsteer2_split(ds, seed)["test"] if official else load_dev(MANIFEST, ds)
    pending, generate = [], []
    for folder, limit in folders:
        train = read_json(folder / "train_summary.json")
        if (train["dataset"], train["seed"], train["backbone"]) != (ds, seed, "qwen2_7b"):
            raise ValueError(f"Mixed stream in {folder}")
        valid = valid_generation(folder, train, items[:limit or None])
        if (folder / "eval_summary.json").exists():
            if not valid:
                raise ValueError(f"Inconsistent completed evaluation {folder}")
            continue
        args = ev.parse_args(["--run_dir", str(folder), "--max_eval_samples", str(limit),
                              "--max_new_tokens", "256", "--eval_batch_size", "200"] +
                             ([] if official else ["--dev_manifest", str(MANIFEST)]))
        job = (folder, train, args)
        pending.append(job)
        if not valid:
            generate.append(job)
    return items, pending, generate


def evaluate_streams(stream_tasks, official=False):
    """Evaluate multiple streams with Qwen2-7B and ArmoRM co-resident to prevent VRAM drops."""
    prepared = []
    all_pending, all_generate = [], []
    for folders, ds, seed in stream_tasks:
        items, pending, generate = _prepare_stream_jobs(folders, ds, seed, official=official)
        if pending:
            prepared.append((ds, items, pending, generate))
            all_pending.extend(pending)
            all_generate.extend(generate)
    if not prepared:
        return
    started = time.monotonic()
    first_ds = prepared[0][0]
    require_gpu_guard("cuda:0", backbone="qwen2_7b", dataset=first_ds)
    with GpuSlot("cuda:0"):
        shared = None
        gpu_base_cache = None
        digest = source_digest()
        if all_generate:
            first_gen = all_generate[0][1]
            require_gpu_guard("cuda:0", locked=True, backbone=first_gen["backbone"], dataset=first_gen["dataset"])
            shared = ev.load_backbone(staged_weights(first_gen["backbone"]), device="cuda:0", dtype="bfloat16")
            ev.inject_lora(shared[1], r=8, alpha=16., dropout=0.)
            gpu_base_cache = {
                name: mod.base_layer.weight.data.detach().clone()
                for name, mod in iter_lora_modules(shared[1])
            }
            for ds, items, pending, generate in prepared:
                if generate:
                    generate_jobs(
                        generate, items, shared=shared,
                        gpu_base_cache=gpu_base_cache, cached_source_digest=digest,
                    )
        _, first_train, first_args = all_pending[0]
        require_gpu_guard(first_args.device, locked=True, backbone=first_train["backbone"], dataset=first_train["dataset"])
        judge = ev.PersonalizationRMEvaluator(
            attribute=first_train["dataset"][4:],
            device=first_args.device,
            rm_batch_size=first_args.rm_batch_size,
            model_path=staged_weights(first_args.armorm_path),
        )
        # Release base weight backup after ArmoRM is resident so VRAM never dips below guard floor.
        gpu_base_cache = None
        for ds, items, pending, generate in prepared:
            judge.attribute = ds[4:]
            score_jobs(pending, judge=judge)
        del shared, judge
        gc.collect()
    print(f"[V4 evaluation] streams={len(prepared)} generated={len(all_generate)} "
          f"scored={len(all_pending)} elapsed={time.monotonic()-started:.1f}s", flush=True)


def evaluate_stream(folders, ds, seed, official=False):
    """Folders are paired with the selection size. Zero selects the complete split."""
    items, pending, generate = _prepare_stream_jobs(folders, ds, seed, official=official)
    if not pending:
        return
    started = time.monotonic()
    require_gpu_guard("cuda:0",backbone="qwen2_7b",dataset=ds)
    with GpuSlot("cuda:0"):
        generate_jobs(generate, items)
        gc.collect()
        score_jobs(pending)
        gc.collect()
    print(f"[V4 evaluation] {ds} generated={len(generate)} scored={len(pending)} "
          f"elapsed={time.monotonic()-started:.1f}s", flush=True)
