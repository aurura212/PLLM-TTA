"""Pre-experiment stage estimator and GPU batch/parallelism probe.

Usage:
  # 1. Zero-GPU analytical estimate (safe on CPU/login node):
  python -B -m pref_sdpo.bench_stage estimate --model qwen2_7b --stage all --num-samples 200

  # 2. Guarded real-GPU sweep (run inside a GPU job managed by pref_sdpo.gpu_guard):
  python -B -m pref_sdpo.bench_stage probe --backbone qwen2_7b --dataset hs2_concise --stage generate --output bench.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from pref_sdpo.gpu_guard import boundary, progress, require_gpu_guard
from pref_sdpo.gpu_slot import GpuSlot, staged_weights

# Architecture specs used for analytical KV-cache and static-weight estimates.
MODEL_SPECS: dict[str, dict[str, int]] = {
    "qwen2_7b": {
        "layers": 28,
        "hidden": 3584,
        "intermediate": 18944,
        "kv_heads": 4,
        "head_dim": 128,
        "static_mib": 15240,
        "lora_base_mib": 12445,
    },
    "qwen3_8b": {
        "layers": 36,
        "hidden": 4096,
        "intermediate": 12288,
        "kv_heads": 8,
        "head_dim": 128,
        "static_mib": 16400,
        "lora_base_mib": 13500,
    },
    "armorm_8b": {
        "layers": 32,
        "hidden": 4096,
        "intermediate": 14336,
        "kv_heads": 8,
        "head_dim": 128,
        "static_mib": 15050,
        "lora_base_mib": 0,
    },
}


@dataclass(frozen=True)
class CandidateResult:
    stage: str
    params: dict[str, Any]
    samples: int
    elapsed_sec: float
    throughput_samples_per_sec: float
    mean_util_pct: float
    p10_util_pct: float
    idle_pct: float
    min_mem_mib: float
    peak_mem_mib: float


def kv_bytes_per_token(spec: dict[str, int], *, dtype_bytes: int = 2) -> int:
    """KV-cache bytes per token per sequence across all transformer layers."""
    return 2 * spec["layers"] * spec["kv_heads"] * spec["head_dim"] * dtype_bytes


def tail_efficiency(num_samples: int, batch_size: int) -> float:
    """Fraction of padded batch slots carrying real items (1.0 means exact division)."""
    if num_samples <= 0 or batch_size <= 0:
        raise ValueError("num_samples and batch_size must be positive")
    effective_bs = min(batch_size, num_samples)
    batches = math.ceil(num_samples / effective_bs)
    return num_samples / (batches * effective_bs)


def estimate_stage(
    *,
    model: str = "qwen2_7b",
    stage: str = "all",
    num_samples: int = 200,
    prompt_tokens: int = 192,
    max_new_tokens: int = 256,
    candidates: Sequence[int] = (32, 64, 128, 200, 256),
    coresident_mib: int = 0,
    gpu_total_mib: int = 81559,
    max_peak_mib: int = 68000,
    mem_floor_mib: int = 24576,
) -> dict[str, Any]:
    """Analytical zero-GPU estimate for memory headroom and tail-batch efficiency."""
    if model not in MODEL_SPECS:
        raise ValueError(f"Unknown model={model!r}; expected one of {sorted(MODEL_SPECS)}")
    if stage not in ("generate", "score", "train", "all"):
        raise ValueError(f"Unknown stage={stage!r}")
    spec = MODEL_SPECS[model]
    seq_len = prompt_tokens + max_new_tokens
    per_token = kv_bytes_per_token(spec, dtype_bytes=2)
    per_seq_mib = (per_token * seq_len) / (1024.0 * 1024.0)
    static_mib = spec["static_mib"] + coresident_mib
    dynamic_budget_mib = max(0, max_peak_mib - static_mib)

    result: dict[str, Any] = {
        "model": model,
        "gpu_total_mib": gpu_total_mib,
        "static_mib": static_mib,
        "max_peak_mib": max_peak_mib,
        "mem_floor_mib": mem_floor_mib,
        "dynamic_budget_mib": dynamic_budget_mib,
        "kv_bytes_per_token": per_token,
        "seq_len_assumed": seq_len,
        "kv_mib_per_sample": round(per_seq_mib, 2),
        "notes": [],
    }
    if static_mib < mem_floor_mib:
        result["notes"].append(
            f"Static VRAM ({static_mib} MiB) is below guard floor ({mem_floor_mib} MiB); "
            f"consider keeping GPU base-weight cache (+{spec['lora_base_mib']} MiB) or co-resident judge."
        )
    if num_samples <= 64 and stage in ("generate", "all"):
        result["notes"].append(
            f"num_samples={num_samples} is small; raising eval_batch_size past {num_samples} "
            "cannot add parallelism. Use cross-adapter batching (batch_lora_adapters) or "
            "cache base weights on GPU to cut merge_fp32/unmerge idle gaps."
        )

    if stage in ("generate", "all"):
        gen_rows = []
        for bs in candidates:
            eff_bs = min(bs, num_samples)
            # Empirical overhead factor ~1.35 accounts for attention/activation/allocator buffers.
            est_kv_mib = per_seq_mib * eff_bs * 1.35
            est_peak_mib = static_mib + est_kv_mib
            eff = tail_efficiency(num_samples, bs)
            gen_rows.append(
                {
                    "eval_batch_size": int(bs),
                    "effective_batch_size": int(eff_bs),
                    "batches": math.ceil(num_samples / eff_bs),
                    "tail_efficiency": round(eff, 3),
                    "est_peak_mib": round(est_peak_mib, 1),
                    "fits_budget": est_peak_mib <= max_peak_mib,
                }
            )
        feasible = [r for r in gen_rows if r["fits_budget"]]
        best_gen = max(
            feasible,
            key=lambda r: (r["tail_efficiency"], r["effective_batch_size"]),
        ) if feasible else None
        result["generate"] = {"candidates": gen_rows, "recommended": best_gen}

    if stage in ("score", "all"):
        rm_spec = MODEL_SPECS["armorm_8b"]
        rm_static = rm_spec["static_mib"] + (spec["static_mib"] if coresident_mib else 0)
        score_rows = []
        for bs in (32, 64, 128):
            eff_bs = min(bs, num_samples)
            # Classification/RM forward needs activations for seq_len; rough 45 MiB/sample budget.
            est_peak = rm_static + eff_bs * 45.0
            score_rows.append(
                {
                    "rm_batch_size": int(bs),
                    "batches": math.ceil(num_samples / eff_bs),
                    "tail_efficiency": round(tail_efficiency(num_samples, bs), 3),
                    "est_peak_mib": round(est_peak, 1),
                    "fits_budget": est_peak <= max_peak_mib,
                }
            )
        result["score"] = {
            "candidates": score_rows,
            "note": "Keep rm_batch_size=64 for M1b compatibility (learning_curve expects 64-item RM cache).",
        }

    if stage in ("train", "all"):
        result["train"] = {
            "recommended_defaults": {
                "num_slots": 8 if seq_len <= 512 else 6,
                "max_tokens_per_microbatch": 3072,
                "max_seqs_per_microbatch": 8,
            },
            "note": "Reuse M0g resident_engine defaults (validated 82-89% util, 55-57 GiB VRAM on H100).",
        }
    return result


def summarize_samples(samples: Sequence[tuple[float, float]]) -> dict[str, float]:
    """Summarize (util_pct, mem_mib) telemetry samples."""
    if not samples:
        return {
            "mean_util_pct": 0.0,
            "p10_util_pct": 0.0,
            "idle_pct": 100.0,
            "min_mem_mib": 0.0,
            "peak_mem_mib": 0.0,
        }
    utils = sorted(float(u) for u, _ in samples)
    mems = [float(m) for _, m in samples]
    n = len(utils)
    p10_idx = max(0, min(n - 1, int(math.floor(0.10 * (n - 1)))))
    idle = sum(1 for u in utils if u < 10.0)
    return {
        "mean_util_pct": round(sum(utils) / n, 2),
        "p10_util_pct": round(utils[p10_idx], 2),
        "idle_pct": round(100.0 * idle / n, 2),
        "min_mem_mib": round(min(mems), 1),
        "peak_mem_mib": round(max(mems), 1),
    }


def _make_nvml_reader(device_index: int = 0) -> Callable[[], tuple[float, float]]:
    import pynvml  # type: ignore[import]

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def _read() -> tuple[float, float]:
        util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024.0 * 1024.0)
        return float(util), float(mem)

    return _read


class TelemetrySampler:
    """Background NVML/injected sampler capturing GPU utilization and VRAM."""

    def __init__(
        self,
        reader: Callable[[], tuple[float, float]],
        *,
        interval_sec: float = 0.5,
    ) -> None:
        self._reader = reader
        self._interval = max(0.05, float(interval_sec))
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append(self._reader())
            except Exception:
                pass
            self._stop.wait(self._interval)

    def __enter__(self) -> TelemetrySampler:
        self._stop.clear()
        self._samples = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, float]:
        return summarize_samples(self._samples)


def select_best(
    results: Sequence[CandidateResult],
    *,
    max_peak_mib: float = 68000.0,
    mem_floor_mib: float = 24576.0,
    target_util_pct: float = 70.0,
) -> dict[str, Any]:
    """Select the fastest candidate meeting VRAM and utilization safety targets."""
    if not results:
        return {"recommended": None, "status": "empty", "diagnosis": ["No candidates benchmarked."]}

    mem_safe = [r for r in results if r.peak_mem_mib <= max_peak_mib]
    if not mem_safe:
        best_mem = min(results, key=lambda r: r.peak_mem_mib)
        return {
            "recommended": None,
            "status": "oom_risk",
            "diagnosis": [
                f"All candidates exceeded max_peak_mib={max_peak_mib:.0f} "
                f"(lowest peak was {best_mem.peak_mem_mib:.0f} MiB for {best_mem.params}). "
                "Reduce batch size or avoid co-resident models."
            ],
        }

    passing = [
        r for r in mem_safe
        if r.mean_util_pct >= target_util_pct and r.min_mem_mib >= mem_floor_mib
    ]
    if passing:
        best = max(passing, key=lambda r: (r.throughput_samples_per_sec, r.mean_util_pct))
        return {
            "recommended": asdict(best),
            "status": "ok",
            "diagnosis": [
                f"Selected {best.params}: {best.throughput_samples_per_sec:.2f} samples/s, "
                f"mean_util={best.mean_util_pct:.1f}%, peak={best.peak_mem_mib:.0f} MiB."
            ],
        }

    best = max(mem_safe, key=lambda r: (r.mean_util_pct, r.throughput_samples_per_sec))
    diagnosis = [
        f"No candidate met target_util>={target_util_pct:.0f}% and min_mem>={mem_floor_mib:.0f} MiB; "
        f"highest util within memory budget was {best.mean_util_pct:.1f}% ({best.params})."
    ]
    if best.idle_pct > 15.0:
        diagnosis.append(
            f"High GPU idle gap ({best.idle_pct:.1f}% samples < 10% util): bottleneck is likely "
            "CPU decode/JSON writes, checkpoint I/O, or pageable merge_lora_fp32/unmerge PCIe copies "
            "rather than batch size."
        )
    if best.min_mem_mib < mem_floor_mib:
        diagnosis.append(
            f"Minimum VRAM dipped to {best.min_mem_mib:.0f} MiB (< {mem_floor_mib:.0f} MiB floor): "
            "avoid empty_cache() or keep a co-resident model/base-weight backup on GPU."
        )
    if best.mean_util_pct < target_util_pct and best.idle_pct <= 15.0:
        diagnosis.append(
            "Low active SM utilization without idle bubbles: increase effective batch size "
            "or batch multiple LoRA adapters together via batch_lora_adapters."
        )
    return {"recommended": asdict(best), "status": "suboptimal", "diagnosis": diagnosis}


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Expected positive comma-separated ints, got {raw!r}")
    return vals


def probe_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run guarded real-GPU sweep across requested stage(s)."""
    import torch

    from pref_sdpo import eval_main as ev
    from pref_sdpo.datasets import load_helpsteer2_split
    from pref_sdpo.lora import inject_lora
    from pref_sdpo.templates import load_backbone
    from pref_sdpo.v4_audit import MANIFEST, load_dev

    device = str(args.device)
    require_gpu_guard(device, backbone=args.backbone, dataset=args.dataset)
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    reader = _make_nvml_reader(dev_idx)

    if args.dev_manifest or Path(MANIFEST).is_file():
        items = load_dev(args.dev_manifest or MANIFEST, args.dataset)
    else:
        items = load_helpsteer2_split(args.dataset, args.seed)["test"]
    prompts = [x["query"] for x in items[: args.num_samples]]

    report: dict[str, Any] = {
        "backbone": args.backbone,
        "dataset": args.dataset,
        "num_samples": len(prompts),
        "max_new_tokens": args.max_new_tokens,
        "stages": {},
    }

    with GpuSlot(device):
        require_gpu_guard(device, locked=True, backbone=args.backbone, dataset=args.dataset)
        if args.stage in ("generate", "all"):
            tokenizer, model, family = load_backbone(
                staged_weights(args.backbone), device=device, dtype="bfloat16"
            )
            inject_lora(model, r=8, alpha=16.0, dropout=0.0)
            gen_results: list[CandidateResult] = []
            for bs in _parse_int_list(args.gen_batch_sizes):
                boundary()
                progress(phase="bench_generate", batch_size=bs)
                sample_slice = prompts[: min(len(prompts), bs)] if args.single_batch_only else prompts
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                with TelemetrySampler(reader, interval_sec=args.sample_interval) as sampler:
                    t0 = time.perf_counter()
                    ev._generate_batch(
                        model,
                        tokenizer,
                        family,
                        sample_slice,
                        batch_size=bs,
                        max_new_tokens=args.max_new_tokens,
                        release_slot=False,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t0
                stats = sampler.summary()
                gen_results.append(
                    CandidateResult(
                        stage="generate",
                        params={"eval_batch_size": bs},
                        samples=len(sample_slice),
                        elapsed_sec=round(elapsed, 3),
                        throughput_samples_per_sec=round(len(sample_slice) / max(elapsed, 1e-6), 3),
                        **stats,
                    )
                )
                gc.collect()
            report["stages"]["generate"] = {
                "results": [asdict(r) for r in gen_results],
                "selection": select_best(
                    gen_results,
                    max_peak_mib=args.max_peak_mib,
                    mem_floor_mib=args.mem_floor_mib,
                    target_util_pct=args.target_util_pct,
                ),
            }
            del model, tokenizer
            gc.collect()

        if args.stage in ("score", "all"):
            from rm_eval import PersonalizationRMEvaluator, Question, make_score_rows

            rm_results: list[CandidateResult] = []
            qs = [Question(str(i), q) for i, q in enumerate(prompts)]
            ans = {str(i): "Concise sample response for throughput benchmarking." * 4 for i in range(len(qs))}
            rows = make_score_rows(qs, ans)
            judge = PersonalizationRMEvaluator(
                attribute=args.dataset[4:] if args.dataset.startswith("hs2_") else "concise",
                device=device,
                rm_batch_size=64,
                model_path=staged_weights(args.armorm_path),
            )
            for bs in _parse_int_list(args.rm_batch_sizes):
                boundary()
                progress(phase="bench_score", rm_batch_size=bs)
                judge.rm_batch_size = bs
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                with TelemetrySampler(reader, interval_sec=args.sample_interval) as sampler:
                    t0 = time.perf_counter()
                    judge.score_groups(rows)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t0
                stats = sampler.summary()
                rm_results.append(
                    CandidateResult(
                        stage="score",
                        params={"rm_batch_size": bs},
                        samples=len(rows),
                        elapsed_sec=round(elapsed, 3),
                        throughput_samples_per_sec=round(len(rows) / max(elapsed, 1e-6), 3),
                        **stats,
                    )
                )
            report["stages"]["score"] = {
                "results": [asdict(r) for r in rm_results],
                "selection": select_best(
                    rm_results,
                    max_peak_mib=args.max_peak_mib,
                    mem_floor_mib=args.mem_floor_mib,
                    target_util_pct=args.target_util_pct,
                ),
            }
            del judge
            gc.collect()

    return report


def _print_estimate(est: dict[str, Any]) -> None:
    print(f"Model={est['model']} static={est['static_mib']} MiB "
          f"dynamic_budget={est['dynamic_budget_mib']} MiB "
          f"kv/tok={est['kv_bytes_per_token']} B kv/sample={est['kv_mib_per_sample']} MiB")
    if "generate" in est:
        print("\n[generate]")
        for r in est["generate"]["candidates"]:
            flag = "OK" if r["fits_budget"] else "OOM-RISK"
            print(f"  bs={r['eval_batch_size']:3d} (eff={r['effective_batch_size']:3d}, "
                  f"batches={r['batches']:2d}, tail_eff={r['tail_efficiency']:.3f}) "
                  f"est_peak={r['est_peak_mib']:7.1f} MiB [{flag}]")
        rec = est["generate"]["recommended"]
        if rec:
            print(f"  -> Recommended eval_batch_size={rec['eval_batch_size']}")
    if "score" in est:
        print("\n[score]")
        for r in est["score"]["candidates"]:
            flag = "OK" if r["fits_budget"] else "OOM-RISK"
            print(f"  rm_bs={r['rm_batch_size']:3d} (batches={r['batches']:2d}, "
                  f"tail_eff={r['tail_efficiency']:.3f}) est_peak={r['est_peak_mib']:7.1f} MiB [{flag}]")
        print("  Note:", est["score"]["note"])
    if "train" in est:
        print("\n[train]", est["train"]["recommended_defaults"], "-", est["train"]["note"])
    for note in est["notes"]:
        print("\n[!]", note)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-experiment stage batch/parallelism estimator & GPU probe")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("estimate", help="Zero-GPU analytical estimate")
    pe.add_argument("--model", default="qwen2_7b", choices=sorted(MODEL_SPECS))
    pe.add_argument("--stage", default="all", choices=("generate", "score", "train", "all"))
    pe.add_argument("--num-samples", type=int, default=200)
    pe.add_argument("--prompt-tokens", type=int, default=192)
    pe.add_argument("--max-new-tokens", type=int, default=256)
    pe.add_argument("--candidates", default="32,64,128,200,256")
    pe.add_argument("--coresident-mib", type=int, default=0)
    pe.add_argument("--gpu-total-mib", type=int, default=81559)
    pe.add_argument("--max-peak-mib", type=int, default=68000)
    pe.add_argument("--mem-floor-mib", type=int, default=24576)
    pe.add_argument("--output", default=None)

    pp = sub.add_parser("probe", help="Guarded real-GPU stage sweep")
    pp.add_argument("--backbone", default="qwen2_7b")
    pp.add_argument("--dataset", default="hs2_concise")
    pp.add_argument("--seed", type=int, default=42)
    pp.add_argument("--dev-manifest", default=None)
    pp.add_argument("--armorm-path", default="/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1")
    pp.add_argument("--device", default="cuda:0")
    pp.add_argument("--stage", default="generate", choices=("generate", "score", "all"))
    pp.add_argument("--num-samples", type=int, default=200)
    pp.add_argument("--max-new-tokens", type=int, default=256)
    pp.add_argument("--gen-batch-sizes", default="64,128,200,256")
    pp.add_argument("--rm-batch-sizes", default="32,64,128")
    pp.add_argument("--single-batch-only", action="store_true")
    pp.add_argument("--sample-interval", type=float, default=0.5)
    pp.add_argument("--max-peak-mib", type=float, default=68000.0)
    pp.add_argument("--mem-floor-mib", type=float, default=24576.0)
    pp.add_argument("--target-util-pct", type=float, default=70.0)
    pp.add_argument("--output", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cmd == "estimate":
        out = estimate_stage(
            model=args.model,
            stage=args.stage,
            num_samples=args.num_samples,
            prompt_tokens=args.prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            candidates=_parse_int_list(args.candidates),
            coresident_mib=args.coresident_mib,
            gpu_total_mib=args.gpu_total_mib,
            max_peak_mib=args.max_peak_mib,
            mem_floor_mib=args.mem_floor_mib,
        )
        _print_estimate(out)
    else:
        out = probe_gpu(args)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
