"""Unified online training entrypoint for Pref-SDPO and all 6 representative baselines."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import os
import random
import time
from typing import Any, Sequence

import torch
from pref_sdpo import repro, semantics

from pref_sdpo.baselines import (
    ALL_METHODS,
    compute_method_sample_loss,
    grasp_rtv_filter,
    is_parametric_method,
    open_loop_summarize,
    update_hyp_reflect_memory,
    uses_memory_prompt,
)
from pref_sdpo.compiler import DistillabilityCompiler
from pref_sdpo.datasets import (
    HELPSTEER2_DATASETS,
    PRELUDE_DATASETS,
    load_anchor_pool,
    load_helpsteer2_split,
    load_prelude_split,
    normalized_edit_cost,
)
from pref_sdpo.gpu_slot import GpuSlot, staged_weights
from pref_sdpo import guard_checkpoint as checkpoint
from pref_sdpo.gpu_guard import progress, boundary, draining, home, observation_complete, require_gpu_guard
from pref_sdpo.lora import (
    inject_lora,
    load_lora_checkpoint,
    lora_parameters,
    lora_state_dict,
)
from pref_sdpo.replay import ReplaySupport, append_record, fingerprint, source_digest, truncate_records
from pref_sdpo.losses import topk_kl_anchor
from pref_sdpo.memory import DEFAULT_EMBEDDER_PATH, LocalTextEmbedder, MEMORY_BACKENDS, PreferenceMemory, create_memory
from pref_sdpo.templates import (
    BACKBONE_REGISTRY,
    DEFAULT_SYSTEM_PROMPT,
    apply_chat_template_safe,
    align_response,
    as_id_list,
    assert_no_thinking_leak,
    get_pad_token_id,
    infer_model_family,
    load_backbone,
    resolve_include_eos,
    teacher_user,
)
from pref_sdpo.user_sim import UserSimulatorClient

DEFAULT_MEMORY_BACKEND = "evidence_dual_store"
DEFAULT_MAX_NEW_TOKENS = 256


@dataclass
class TrainConfig:
    backbone: str = "qwen2_7b"
    dataset: str = "hs2_concise"
    method: str = "pref_sdpo"
    memory_backend: str = DEFAULT_MEMORY_BACKEND
    seed: int = 42
    max_rounds: int = 100
    save_every: int = 10
    resume: bool = False
    offline_mock_sim: bool = False
    user_id: str | None = None
    output_dir: str = "outputs/pref_sdpo_main/_smoke_m0/default"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    embedder_path: str = DEFAULT_EMBEDDER_PATH
    sim_model: str = "offline_mock"
    cache_dir: str | None = None
    reuse_profile_from: str | None = None
    require_valid_feedback: bool = False
    align_reused_profile: bool = False
    lr: float = 5e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    steps_per_round: int = 3
    replay_k: int = 3
    beta_kl: float = 0.015
    beta_anc: float = 0.03
    teacher_support_weight: float = 0.7
    jsd_scale: float = 2.0
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = False
    protocol: str = "legacy"
    replay_mode: str = "historical_aligned"
    attention_policy: str = "default"
    semantic_guard: str = "legacy"
    repro_audit: bool = False
    evidence_guard: bool = False
    weighting: str = "uniform"
    smooth_gates: bool = False
    dev_manifest: str | None = None


def _enable_gradient_checkpointing(model) -> bool:
    """Enable gradient checkpointing safely for LoRA-wrapped frozen-base models."""
    fn = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(fn):
        return False
    try:
        fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        fn()
    req_grads = getattr(model, "enable_input_require_grads", None)
    if callable(req_grads):
        req_grads()
    return True


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int = 10, min_ratio: float = 0.2) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@torch.inference_mode()
def _generate_one(
    model,
    tokenizer,
    model_family: str,
    user_text: str,
    *,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    num_return_sequences: int = 1,
    return_meta: bool = False,
) -> tuple[list[str], int] | tuple[list[str], int, list[bool]]:
    """Generate response(s) and return (texts, think_leaks[, eos_hits])."""
    prompt_str = apply_chat_template_safe(
        tokenizer,
        model_family,
        [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    device = next(model.parameters()).device
    prompt_ids = as_id_list(tokenizer.encode(prompt_str, add_special_tokens=False))
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    pad_id = get_pad_token_id(tokenizer)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    was_training = model.training
    model.eval()
    texts: list[str] = []
    eos_hits: list[bool] = []
    leaks = 0
    try:
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_return_sequences": num_return_sequences,
                }
            )
        else:
            gen_kwargs.update({"do_sample": False, "num_beams": 1})
        out = model.generate(**gen_kwargs)
        for row in out:
            new_toks = row[len(prompt_ids) :].tolist()
            eos_pos = next((i for i, t in enumerate(new_toks) if eos_id is not None and int(t) == int(eos_id)), None)
            eos_hit = eos_pos is not None
            eff_toks = new_toks[: eos_pos + 1] if eos_hit else new_toks
            txt = tokenizer.decode(eff_toks, skip_special_tokens=True).strip()
            if model_family == "qwen3":
                try:
                    assert_no_thinking_leak(txt, eff_toks, tokenizer)
                except AssertionError:
                    leaks += 1
            texts.append(txt)
            eos_hits.append(bool(eos_hit))
    finally:
        if was_training:
            model.train()
    if return_meta:
        return texts, leaks, eos_hits
    return texts, leaks


def _generate_with_meta(
    model,
    tokenizer,
    model_family: str,
    user_text: str,
    **kwargs,
) -> tuple[list[str], int, list[bool]]:
    """Call _generate_one with return_meta=True while remaining compatible with 2-tuple stubs."""
    res = _generate_one(model, tokenizer, model_family, user_text, return_meta=True, **kwargs)
    if len(res) == 3:
        return res[0], res[1], list(res[2])
    return res[0], res[1], []


def _compute_anchor_kl(
    model,
    tokenizer,
    model_family: str,
    anchor_query: str,
    device: torch.device,
    *,
    max_new_tokens: int = 96,
    attention_policy: str = "default",
) -> torch.Tensor:
    from pref_sdpo.lora import disable_lora

    with disable_lora(model):
        texts, _, eos_hits = _generate_with_meta(
            model,
            tokenizer,
            model_family,
            anchor_query,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    ans = texts[0] if texts else ""
    if not ans:
        return torch.zeros((), device=device, dtype=torch.float32)
    inc_eos = resolve_include_eos(
        tokenizer,
        ans,
        eos_hit=eos_hits[0] if eos_hits else None,
        max_new_tokens=max_new_tokens,
    )
    al = align_response(tokenizer, model_family, anchor_query, ans, include_eos=inc_eos)
    ids = torch.tensor([al["full_ids"]], dtype=torch.long, device=device)
    with disable_lora(model), torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits[0, al["logit_start"] : al["logit_end"]]
    with repro.attention(attention_policy):
        pol_logits = model(input_ids=ids, use_cache=False).logits[0, al["logit_start"] : al["logit_end"]]
    return topk_kl_anchor(pol_logits, ref_logits, topk=100)


def _rubric_hash(text: str) -> str:
    clean = str(text or "").strip()
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12] if clean else ""


def _encode_py_rng_state(state: tuple[Any, ...]) -> list[Any]:
    return [int(state[0]), [int(x) for x in state[1]], state[2]]


def _decode_py_rng_state(raw: Sequence[Any]) -> tuple[int, tuple[int, ...], Any]:
    return (int(raw[0]), tuple(int(x) for x in raw[1]), raw[2])


def _consolidation_freeze_round(max_rounds: int) -> int:
    if max_rounds <= 10:
        return max_rounds
    return max_rounds - max(8, max_rounds // 5)


def _should_compile_round(round_idx: int, max_rounds: int, mem: PreferenceMemory, obs: dict[str, Any] | None) -> bool:
    if obs and obs.get("shift_detected"):
        return True
    if max_rounds <= 10:
        if mem.ltm_dirty:
            return True
        # Short smoke runs trigger at round min(3, max_rounds) and final round
        return round_idx in {min(3, max_rounds), max_rounds} and (mem.pending_count > 0 or bool(mem.all_comments))
    # Cold-start: compile as soon as evidence arrives if no rubric exists yet
    if not (mem.current_rubric or "").strip() and (mem.ltm_dirty or mem.pending_count > 0):
        return True
    # Freeze periodic/LTM-dirty recompiles during the final consolidation window so parametric LoRA gets enough distillation steps
    freeze_round = _consolidation_freeze_round(max_rounds)
    if round_idx > freeze_round:
        return False
    if mem.ltm_dirty:
        return True
    milestones = {4, 8, 14, 22, 32, 40, 50, 65, 80, freeze_round}
    return round_idx in milestones and mem.pending_count > 0


def _dedup_jsonl_up_to(path: Path, max_round: int) -> None:
    if not path.is_file():
        return
    kept = []
    seen_rounds: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            r = int(row.get("round", 0))
            if r <= max_round and r not in seen_rounds:
                kept.append(json.dumps(row, ensure_ascii=False))
                seen_rounds.add(r)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    temporary.replace(path)


def _load_reused_profile(
    src_path_str: str,
    *,
    expected_backbone: str,
    expected_dataset: str,
    expected_seed: int,
    expected_user: str | None,
) -> tuple[Path, str, int]:
    raw_path = Path(src_path_str)
    src_dir = raw_path.parent if raw_path.name == "train_summary.json" else raw_path
    summary_path = src_dir / "train_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"--reuse_profile_from summary not found: {summary_path}")
    src = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(src.get("backbone")) != str(expected_backbone):
        raise ValueError(
            f"Profile reuse backbone mismatch: {src.get('backbone')!r} != {expected_backbone!r}"
        )
    if str(src.get("dataset")) != str(expected_dataset):
        raise ValueError(
            f"Profile reuse dataset mismatch: {src.get('dataset')!r} != {expected_dataset!r}"
        )
    if int(src.get("seed", -1)) != int(expected_seed):
        raise ValueError(
            f"Profile reuse seed mismatch: {src.get('seed')!r} != {expected_seed!r}"
        )
    if expected_dataset in PRELUDE_DATASETS and expected_user is not None:
        if str(src.get("user_id")) != str(expected_user):
            raise ValueError(
                f"Profile reuse user_id mismatch: {src.get('user_id')!r} != {expected_user!r}"
            )
    rubric = str(src.get("final_rubric") or "")
    rounds = int(src.get("rounds_completed", 0))
    return src_dir, rubric, rounds


def _load_roundwise_rubrics(directory: Path, rounds: int, final_rubric: str) -> list[str]:
    with (directory / "compile_history.jsonl").open(encoding="utf-8") as handle:
        history = [json.loads(line) for line in handle if line.strip()]
    recompilations = {entry["round"]: entry["rubric"] for entry in history}
    if len(recompilations) != len(history) or any(not 1 <= step <= rounds for step in recompilations):
        raise ValueError("Reused profile has invalid compilation rounds")
    rubric = ""
    schedule = []
    for step in range(1, rounds + 1):
        rubric = recompilations.get(step, rubric)
        schedule.append(rubric)
    if rubric != final_rubric:
        raise ValueError("Reused compilation history does not match the final rubric")
    return schedule


def run(cfg: TrainConfig) -> dict[str, Any]:
    if cfg.method!="base" and not (cfg.method=="online_icl" and cfg.reuse_profile_from):
        require_gpu_guard(cfg.device,backbone=cfg.backbone,dataset=cfg.dataset)
    boundary()
    progress(task=os.getenv("PREF_GUARD_TASK"), output=str(Path(cfg.output_dir).resolve()),
             dataset=cfg.dataset, method=cfg.method, seed=cfg.seed, phase="input")
    return _run(cfg, GpuSlot(cfg.device))


def _run(cfg: TrainConfig, gpu_slot: GpuSlot) -> dict[str, Any]:
    t0 = time.time()
    if cfg.semantic_guard == "strict":
        if (cfg.protocol != "v4" or cfg.method != "pref_sdpo"
                or cfg.memory_backend != "evidence_dual_store" or cfg.dataset not in HELPSTEER2_DATASETS):
            raise ValueError("Strict M0f is restricted to V4 HS2 Pref-SDPO")
        cfg.evidence_guard = True
    if cfg.method not in ALL_METHODS:
        raise ValueError(f"Unknown method={cfg.method!r}; expected {ALL_METHODS}")
    if cfg.memory_backend not in MEMORY_BACKENDS:
        raise ValueError(f"Unknown memory_backend={cfg.memory_backend!r}; expected {MEMORY_BACKENDS}")
    if cfg.reuse_profile_from and cfg.method not in ("online_icl", "teacher_sft"):
        raise ValueError("--reuse_profile_from is only supported for online_icl and teacher_sft")

    reusing_profile = bool(cfg.reuse_profile_from) and cfg.method in ("online_icl", "teacher_sft")
    if (
        not cfg.offline_mock_sim
        and cfg.method != "base"
        and not reusing_profile
        and (not cfg.sim_model or cfg.sim_model == "offline_mock")
    ):
        raise ValueError("Live mode requires --sim_model (e.g. openai/gpt-6.1-sol) or --offline_mock_sim")

    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset split
    if cfg.dataset in PRELUDE_DATASETS:
        split = load_prelude_split(cfg.dataset, cfg.seed, user_id=cfg.user_id)
        chosen_user = cfg.user_id or split["user_ids"][0]
        user_data = split["users"][chosen_user]
        train_items = user_data["train"][: cfg.max_rounds]
        is_prelude = True
        exclude_qs = [x["prompt"] for x in split["train"] + split["test"]]
    elif cfg.dataset in HELPSTEER2_DATASETS:
        split = load_helpsteer2_split(cfg.dataset, cfg.seed, num_train=100)
        chosen_user = split["attribute"]
        train_items = split["train"][: cfg.max_rounds]
        is_prelude = False
        exclude_qs = [x["query"] for x in split["train"] + split["test"]]
    else:
        raise ValueError(f"Unknown dataset={cfg.dataset!r}")

    v4 = cfg.protocol == "v4"
    if cfg.dev_manifest:
        from pref_sdpo.v4_audit import load_dev
        exclude_qs.extend(x["query"] for x in load_dev(cfg.dev_manifest, cfg.dataset))
    source_rows = []
    scope = [cfg.backbone, cfg.dtype, cfg.max_new_tokens, DEFAULT_SYSTEM_PROMPT, source_digest()] if v4 else []
    if v4:
        scope.extend([cfg.attention_policy, cfg.semantic_guard])
    identity = fingerprint([scope, {k:v for k,v in asdict(cfg).items() if k != "resume"},
                            train_items, exclude_qs])
    if v4 and cfg.method in ("teacher_sft", "online_icl") and not reusing_profile:
        raise ValueError("V4 requires aligned profile")
    if v4 and cfg.method == "teacher_sft" and not cfg.align_reused_profile:
        raise ValueError("V4 SFT requires a round-wise profile")

    # Fast zero-GPU paths for 'base' and reused 'online_icl'
    if cfg.method == "base":
        model_family = infer_model_family(cfg.backbone)
        summary = {
            "backbone": cfg.backbone,
            "model_family": model_family,
            "dataset": cfg.dataset,
            "user_id": chosen_user,
            "method": cfg.method,
            "memory_backend": cfg.memory_backend,
            "seed": cfg.seed,
            "rounds_completed": 0,
            "total_optimizer_steps": 0, "planned_optimizer_steps": 0, "scheduler_steps": 0,
            "skipped_optimizer_steps": 0, "run_fingerprint": identity,
            "uses_memory_prompt": uses_memory_prompt(cfg.method),
            "final_rubric": "",
            "nan_count": 0,
            "empty_response_count": 0,
            "think_leak_count": 0,
            "external_api_calls": 0,
            "cache_hits": 0,
            "checkpoint_path": None,
            "elapsed_sec": round(time.time() - t0, 2),
            "config": asdict(cfg),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[train_online] Fast-path base {cfg.backbone}/{cfg.dataset}/seed_{cfg.seed}: rounds=0, api=0",
            flush=True,
        )
        return summary

    reused_dir: Path | None = None
    reused_rubric = ""
    reused_rounds = 0
    reused_schedule = None
    if reusing_profile:
        reused_dir, reused_rubric, reused_rounds = _load_reused_profile(
            str(cfg.reuse_profile_from),
            expected_backbone=cfg.backbone,
            expected_dataset=cfg.dataset,
            expected_seed=cfg.seed,
            expected_user=chosen_user if is_prelude else None,
        )
        if cfg.method == "teacher_sft" and cfg.align_reused_profile:
            if reused_rounds != len(train_items):
                raise ValueError("Reused profile must cover exactly the Teacher-SFT training rounds")
            reused_schedule = _load_roundwise_rubrics(reused_dir, reused_rounds, reused_rubric)
            if v4:
                with (reused_dir / "interactions.jsonl").open() as f:
                    source_rows = [json.loads(line) for line in f]
                if [r["active_rubric"] for r in source_rows] != reused_schedule:
                    raise ValueError("Source interactions differ from compilation history")
                identity = fingerprint([identity, source_rows, (reused_dir / "replay_audit.jsonl").read_bytes().hex()])

    if cfg.method == "online_icl" and reusing_profile:
        model_family = infer_model_family(cfg.backbone)
        summary = {
            "backbone": cfg.backbone,
            "model_family": model_family,
            "dataset": cfg.dataset,
            "user_id": chosen_user,
            "method": cfg.method,
            "memory_backend": cfg.memory_backend,
            "seed": cfg.seed,
            "rounds_completed": min(len(train_items), reused_rounds) if reused_rounds else len(train_items),
            "total_optimizer_steps": 0, "planned_optimizer_steps": 0, "scheduler_steps": 0,
            "skipped_optimizer_steps": 0, "run_fingerprint": identity,
            "uses_memory_prompt": uses_memory_prompt(cfg.method),
            "final_rubric": reused_rubric,
            "reused_from": str(reused_dir),
            "nan_count": 0,
            "empty_response_count": 0,
            "think_leak_count": 0,
            "external_api_calls": 0,
            "cache_hits": 0,
            "checkpoint_path": None,
            "elapsed_sec": round(time.time() - t0, 2),
            "config": asdict(cfg),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[train_online] Reused profile for online_icl {cfg.backbone}/{cfg.dataset}/seed_{cfg.seed}: api=0",
            flush=True,
        )
        return summary

    anchor_pool = load_anchor_pool(exclude_queries=exclude_qs)

    weight_path = staged_weights(cfg.backbone)
    with gpu_slot:
        return _train(cfg, gpu_slot, t0, out_dir, ckpt_dir, train_items, chosen_user,
                      is_prelude, v4, source_rows, scope, identity, reusing_profile,
                      reused_rubric, reused_schedule, reused_dir, anchor_pool, weight_path)


def _train(cfg, gpu_slot, t0, out_dir, ckpt_dir, train_items, chosen_user, is_prelude,
           v4, source_rows, scope, identity, reusing_profile, reused_rubric,
           reused_schedule, reused_dir, anchor_pool, weight_path):
    require_gpu_guard(cfg.device, locked=True)
    # Seed RNGs deterministically BEFORE LoRA injection / model setup
    if v4:
        repro.seed(cfg.seed)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.device(cfg.device).type=="cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # Load model, LoRA (if parametric), embedder, compiler, and user simulator
    tokenizer, model, model_family = load_backbone(weight_path, device=cfg.device, dtype=cfg.dtype)
    device = next(model.parameters()).device
    parametric = is_parametric_method(cfg.method)
    if parametric:
        inject_lora(model, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
        if cfg.gradient_checkpointing or is_prelude:
            _enable_gradient_checkpointing(model)
        params = lora_parameters(model)
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        total_steps = max(1, len(train_items) * cfg.steps_per_round)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: _lr_multiplier(s, total_steps)
        )
    else:
        params = []
        optimizer = None
        scheduler = None

    need_embedder = (cfg.method in ("pref_sdpo", "online_icl", "teacher_sft")) and not reusing_profile
    embedder = LocalTextEmbedder(cfg.embedder_path, device=cfg.device) if need_embedder else None
    compiler = DistillabilityCompiler(probe_tokens=cfg.max_new_tokens if v4 else 160,
                                     smooth_gates=cfg.smooth_gates) if need_embedder else None

    sim_mode = "offline_mock" if cfg.offline_mock_sim else "openai_compat"
    sim_model = "offline_mock" if cfg.offline_mock_sim else cfg.sim_model
    sim_client = UserSimulatorClient(
        api_mode=sim_mode,
        model=sim_model,
        cache_dir=cfg.cache_dir,
        cache_path=None if cfg.cache_dir else (out_dir / "sim_cache.json"),
        require_valid_feedback=cfg.require_valid_feedback,
    )

    # Initial state
    memory = create_memory(
        cfg.memory_backend, evidence_guard=cfg.evidence_guard, strict_semantics=cfg.semantic_guard == "strict",
        ltm_promote_count=2 if (is_prelude or len(train_items) <= 10) else 3,
    )
    pool: list[dict[str, Any]] = []
    hypotheses: list[dict[str, Any]] = []
    open_loop_comments: list[str] = []
    current_rubric = reused_rubric if reusing_profile else ""
    confidence_weight = 1.0
    last_completed_round = 0
    nan_count = 0
    empty_count = 0
    think_leaks = 0
    compile_history: list[dict[str, Any]] = []

    resume_state_path = ckpt_dir / "resume_state.json"
    interactions_path = out_dir / "interactions.jsonl"
    compile_history_path = out_dir / "compile_history.jsonl"

    actual_steps = 0
    resume = cfg.resume and resume_state_path.is_file()
    if resume:
        state = json.loads(resume_state_path.read_text(encoding="utf-8"))
        saved = checkpoint.verify(ckpt_dir, state)
        last_completed_round = int(state.get("last_completed_round", 0))
        if v4 and (state.get("run_fingerprint") != identity or not state.get("python_rng_state")):
            raise ValueError("V4 resume protocol, data or code mismatch")
        if v4 and not {"memory", "pool", "previous_probe", "current_rubric", "compile_history"} <= state.keys():
            raise ValueError("Incomplete V4 training state")
        if compiler:
            compiler.previous_probe = state.get("previous_probe", {})
        if v4:
            for key in ("external_api_calls", "cache_hits", "parse_failures"):
                setattr(sim_client, key, state[key])
        current_rubric = str(state.get("current_rubric", ""))
        confidence_weight = float(state.get("confidence_weight", 1.0))
        pool = list(state.get("pool", []))
        hypotheses = list(state.get("hypotheses", []))
        open_loop_comments = list(state.get("open_loop_comments", []))
        compile_history = list(state.get("compile_history", []))
        nan_count = int(state.get("nan_count", 0))
        empty_count = int(state.get("empty_count", 0))
        think_leaks = int(state.get("think_leaks", 0))
        if state.get("memory"):
            memory = PreferenceMemory.from_dict(state["memory"])
        if parametric and optimizer is not None and scheduler is not None:
            ckpt_pt = saved / Path(state["ckpt_path"]).name
            if v4 and not ckpt_pt.is_file():
                raise ValueError("Missing LoRA checkpoint")
            if ckpt_pt.is_file():
                load_lora_checkpoint(model, ckpt_pt)
            opt_pt = saved / "optimizer_state.pt"
            if v4 and not opt_pt.is_file():
                raise ValueError("Missing optimizer checkpoint")
            if opt_pt.is_file():
                opt_payload = torch.load(opt_pt, map_location="cpu", weights_only=False)
                optimizer.load_state_dict(opt_payload["optimizer"])
                scheduler.load_state_dict(opt_payload["scheduler"])
                actual_steps = scheduler.last_epoch
                if v4 and (actual_steps != state["actual_steps"] or opt_payload["round"] != last_completed_round):
                    raise ValueError("Incomplete optimizer checkpoint")
        if state.get("python_rng_state"):
            rng.setstate(_decode_py_rng_state(state["python_rng_state"]))
        rng_pt = saved / "rng_state.pt"
        if v4 and not rng_pt.is_file():
            raise ValueError("Missing RNG checkpoint")
        if rng_pt.is_file():
            rng_payload = torch.load(rng_pt, map_location="cpu", weights_only=False)
            if v4 and (rng_payload["round"] != last_completed_round or rng_payload.get("torch") is None
                       or (device.type == "cuda" and rng_payload.get("cuda") is None)):
                raise ValueError("Incomplete RNG checkpoint")
            if v4:
                repro.restore(rng_payload["global_rng"])
            if rng_payload.get("torch") is not None:
                torch.set_rng_state(rng_payload["torch"])
            if torch.cuda.is_available() and device.type == "cuda" and rng_payload.get("cuda") is not None:
                torch.cuda.set_rng_state(rng_payload["cuda"], device=device)
        _dedup_jsonl_up_to(interactions_path, last_completed_round)
        _dedup_jsonl_up_to(compile_history_path, last_completed_round)
        print(f"[train_online] Resumed from round {last_completed_round}", flush=True)
    else:
        interactions_path.write_text("", encoding="utf-8")
        compile_history_path.write_text("", encoding="utf-8")

    support = None
    if v4:
        for name in ("replay_audit", "teacher_support", "evidence_audit", "step_metrics", "semantic_audit", "trace"):
            truncate_records(out_dir / (name + ".jsonl"), last_completed_round)
        if cfg.method in ("pref_sdpo", "teacher_sft"):
            def refresh(query, rubric):
                from pref_sdpo.lora import disable_lora
                with disable_lora(model):
                    texts, leaks = _generate_one(model, tokenizer, model_family,
                        teacher_user(query, guideline=rubric), max_new_tokens=cfg.max_new_tokens)
                if leaks:
                    raise ValueError("Teacher thinking leak")
                return texts, sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
            support = ReplaySupport(out_dir, scope, cfg.replay_mode, refresh, reused_dir)

    trace = None
    # Only isolated M0d/M0e jobs use shared generation. The first
    # student after model load/resume remains exclusive.
    if (gpu_slot.enabled and home() and cfg.offline_mock_sim
            and cfg.method == "pref_sdpo" and not is_prelude
            and cfg.backbone == "qwen2_7b" and cfg.max_new_tokens == 256):
        from pref_sdpo.gpu_guard import read
        profile = read(home() / "config.json")["config"]["profile"]
        gpu_slot.concurrent = profile == "m0d"
        if profile == "m0e":
            from pref_sdpo.diagnosis import Trace
            gpu_slot.concurrent = os.environ["PREF_DIAG_ARM"] == "T2"
            trace = Trace(out_dir, model, device)

        if profile in ("m0fb", "m0fc"):
            gpu_slot.concurrent = os.environ["PREF_DIAG_ARM"] in ("N2", "N2R", "N3", "N3R", "C")
    if cfg.repro_audit:
        from pref_sdpo.diagnosis import Trace
        trace = Trace(out_dir, model, device)
    # Online training loop
    for idx, item in enumerate(train_items, start=1):
        if idx <= last_completed_round:
            continue
        require_gpu_guard(cfg.device, locked=True, backbone=cfg.backbone, dataset=cfg.dataset)
        if reused_schedule is not None:
            current_rubric = reused_schedule[idx - 1]

        query = item["prompt"] if is_prelude else item["query"]
        if uses_memory_prompt(cfg.method) and current_rubric.strip():
            stu_input = teacher_user(query, guideline=current_rubric)
        else:
            stu_input = query

        progress(round=idx, phase="student", timing=gpu_slot.timing())
        # 1) Student rollout(s)
        student_rollouts: list[str] = []
        student_eos_hits: list[bool] = []
        win_text, lose_text, label = "", "", None
        win_eos_hit: bool | None = None
        lose_eos_hit: bool | None = None
        generation_started = gpu_slot.phase_start()

        if cfg.method == "teacher_sft" and reusing_profile:
            # Reused-profile Teacher-SFT: skip simulated-user API calls and compile; sample frozen self-teacher directly
            student_rollouts = []
            student_eos_hits = []
            primary_resp = ""
        elif cfg.method == "online_dpo":
            pair, leaks, pair_hits = _generate_with_meta(
                model,
                tokenizer,
                model_family,
                stu_input,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                num_return_sequences=2,
            )
            think_leaks += leaks
            r0 = pair[0] if len(pair) > 0 else ""
            r1 = pair[1] if len(pair) > 1 else r0
            h0 = pair_hits[0] if len(pair_hits) > 0 else None
            h1 = pair_hits[1] if len(pair_hits) > 1 else h0
            student_rollouts = [r0, r1]
            student_eos_hits = [bool(h0), bool(h1)] if (h0 is not None and h1 is not None) else []
            attr = item["user_pref"] if is_prelude else item["attribute"]
            with gpu_slot.simulator_wait():
                label = sim_client.simulate_ab_choice(query, r0, r1, attr)
            win_text, lose_text = (r0, r1) if label == 0 else (r1, r0)
            win_eos_hit, lose_eos_hit = (h0, h1) if label == 0 else (h1, h0)
            primary_resp = student_rollouts[0] if student_rollouts else ""
            if not primary_resp.strip():
                empty_count += 1
        else:
            outs, leaks, out_hits = _generate_with_meta(
                model,
                tokenizer,
                model_family,
                stu_input,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
            )
            think_leaks += leaks
            student_rollouts = outs
            student_eos_hits = [bool(h) for h in out_hits]
            primary_resp = student_rollouts[0] if student_rollouts else ""
            if not primary_resp.strip():
                empty_count += 1

        gpu_slot.finish_phase("student_generation_wall_sec", generation_started)

        # 2) Simulated user feedback & memory update
        feedback_text = ""
        obs_event: dict[str, Any] | None = None
        edit_cost = 0.0
        pos_text = ""
        neg_text = ""

        if cfg.method not in ("base", "online_dpo") and not (cfg.method == "teacher_sft" and reusing_profile):
            if is_prelude:
                with gpu_slot.simulator_wait():
                    ed = sim_client.simulate_prelude_edit(
                        item["task_kind"], item["article"], primary_resp, item["user_pref"]
                    )
                if not ed["accepted"]:
                    edit_cost = normalized_edit_cost(primary_resp, ed["edited"])
                    pos_text = ed["edited"]
                    neg_text = primary_resp
                feedback_text = (
                    f"User revised the draft to match preferred style: {ed['edited'][:240]}"
                    if not ed["accepted"]
                    else "Accepted."
                )
                if cfg.method in ("pref_sdpo", "online_icl", "teacher_sft"):
                    obs_event = memory.ingest_feedback(
                        idx,
                        query,
                        {"original": primary_resp, "edited": ed["edited"], "accepted": ed["accepted"]},
                        feedback_type="edit_pair",
                        model=model,
                        tokenizer=tokenizer,
                        model_family=model_family,
                        embedder=embedder,
                    )
            else:
                with gpu_slot.simulator_wait():
                    critique = sim_client.simulate_helpsteer_critique(query, primary_resp, item["attribute"])
                feedback_text = critique
                if cfg.method in ("pref_sdpo", "online_icl", "teacher_sft"):
                    obs_event = memory.ingest_feedback(
                        idx,
                        query,
                        critique,
                        feedback_type="critique", student_answer=primary_resp,
                        model=model,
                        tokenizer=tokenizer,
                        model_family=model_family,
                        embedder=embedder,
                    )

            if cfg.method == "hyp_reflect":
                hypotheses, current_rubric = update_hyp_reflect_memory(
                    hypotheses, feedback_text, idx, model=model, tokenizer=tokenizer, model_family=model_family
                )
            elif cfg.method == "grasp_rtv":
                if feedback_text:
                    open_loop_comments.append(feedback_text)
                freeze_r = _consolidation_freeze_round(len(train_items))
                grasp_milestones = (
                    {min(3, len(train_items)), len(train_items)}
                    if len(train_items) <= 10
                    else {3, 8, 16, 28, freeze_r}
                )
                if idx in grasp_milestones or (not current_rubric.strip() and 3 <= idx <= freeze_r):
                    current_rubric = open_loop_summarize(
                        open_loop_comments, model=model, tokenizer=tokenizer, model_family=model_family
                    )

        sample_record = {
            "round": idx,
            "query": query,
            "student_rollouts": student_rollouts,
            "student_eos_hits": student_eos_hits,
            "teacher_rollouts": [],
            "teacher_eos_hits": [],
            "max_new_tokens": int(cfg.max_new_tokens),
            "win_text": win_text,
            "lose_text": lose_text,
            "win_eos_hit": win_eos_hit,
            "lose_eos_hit": lose_eos_hit,
            "pos_text": pos_text,
            "neg_text": neg_text,
            "label": label,
            "critique_comment": feedback_text,
            "edit_cost": edit_cost,
            "active_rubric": current_rubric,
        }
        if is_prelude and obs_event is not None and not obs_event.get("skipped_accept"):
            sample_record["edit_diff_extracted_pairs"] = obs_event.get("extracted_pairs", [])

        if v4 and obs_event is not None:
            append_record(out_dir / "evidence_audit.jsonl", dict(round=idx,
                          candidates=obs_event.get("evidence_audit", []), promoted=obs_event.get("promoted", [])))
            if compiler and obs_event.get("shift_detected"):
                compiler.previous_probe = {}
        # 3) Closed-loop distillability compilation BEFORE teacher rollout so teacher uses the active rubric
        compiled_now = False
        if compiler is not None and _should_compile_round(idx, len(train_items), memory, obs_event):
            compiled_now = True
            progress(phase="compiler")
            comp_res = compiler.compile(
                model,
                tokenizer,
                embedder,
                memory,
                pool + [sample_record],
                model_family=model_family,
            )
            current_rubric = comp_res.rubric_text
            confidence_weight = comp_res.confidence_weight
            memory.current_rubric = current_rubric
            memory.ltm_dirty = False
            memory.pending_count = 0
            sample_record["active_rubric"] = current_rubric
            c_rec = {
                "round": idx,
                "rubric": current_rubric,
                "distillability_score": comp_res.distillability_score,
                "m_adv": comp_res.m_adv,
                "m_ent": comp_res.m_ent,
                "m_ctrl": comp_res.m_ctrl,
                "c_sem_min": comp_res.c_sem_min,
                "did_rewrite": comp_res.did_rewrite,
                "used_fallback": comp_res.used_fallback,
                "passed_gates": comp_res.passed_gates,
                "failed_gates": list(comp_res.failed_gates),
                "confidence_weight": comp_res.confidence_weight,
                "gate_audit": compiler.last_gate,
            }
            compile_history.append(c_rec)
            with compile_history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(c_rec, ensure_ascii=False) + "\n")

        if cfg.repro_audit:
            sample_record["input_digest"] = fingerprint([query, stu_input, current_rubric])
        if cfg.semantic_guard == "strict":
            sources = semantics.active(memory.semantic_sources)
            audit = list((obs_event or {}).get("semantic_audit", []))
            if compiled_now:
                audit.extend(compiler.semantic_audit)
            ok, deferred = semantics.finalize(
                sample_record, sources, compiled_now, compile_history, memory.current_rubric, audit
            )
            append_record(out_dir / "semantic_audit.jsonl", dict(round=idx, audit=audit,
                          evidence=sources, rubric=current_rubric, accepted=ok, deferred=deferred))
            if not (ok or deferred):
                raise ValueError(f"No valid evidence-bound rubric at round {idx}")
        progress(phase="teacher")
        # 4) Teacher support rollout (generated strictly from this round's final active_rubric)
        teacher_rollouts: list[str] = []
        teacher_eos_hits: list[bool] = []
        if source_rows:
            source_row = source_rows[idx - 1]
            if source_row["query"] != query or source_row["teacher_rubric_hash"] != _rubric_hash(current_rubric):
                raise ValueError("SFT source mismatch")
            teacher_rollouts = source_row["teacher_rollouts"]
            teacher_eos_hits = list(source_row.get("teacher_eos_hits") or [])
            confidence_weight = source_row["confidence_weight"]
        elif (current_rubric.strip() or reused_schedule is not None) and cfg.method in (
            "pref_sdpo",
            "teacher_sft",
            "teacher_only_jsd",
            "gkd_style",
            "hyp_reflect",
            "grasp_rtv",
            "mirror",
        ):
            from pref_sdpo.lora import disable_lora

            generation_started = gpu_slot.phase_start()
            teacher_prompt = teacher_user(query, guideline=current_rubric) if current_rubric.strip() else query
            with gpu_slot.teacher_generation(), (disable_lora(model) if parametric else torch.no_grad()):
                t_outs, t_leaks, t_hits = _generate_with_meta(
                    model,
                    tokenizer,
                    model_family,
                    teacher_prompt,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=False,
                )
            think_leaks += t_leaks
            teacher_rollouts = t_outs
            teacher_eos_hits = [bool(h) for h in t_hits]
            if cfg.method == "teacher_sft" and reusing_profile and not (teacher_rollouts and teacher_rollouts[0].strip()):
                empty_count += 1
            gpu_slot.finish_phase("teacher_generation_wall_sec", generation_started)

        sample_record["confidence_weight"] = confidence_weight
        sample_record["teacher_rollouts"] = teacher_rollouts
        sample_record["teacher_eos_hits"] = teacher_eos_hits
        sample_record["active_rubric_hash"] = _rubric_hash(current_rubric)
        sample_record["teacher_rubric_hash"] = _rubric_hash(current_rubric) if teacher_rollouts else ""
        if cfg.method == "grasp_rtv":
            if teacher_rollouts and current_rubric.strip():
                sample_record["rtv_passed"] = bool(
                    grasp_rtv_filter(
                        teacher_rollouts[0],
                        current_rubric,
                        model=model,
                        tokenizer=tokenizer,
                        model_family=model_family,
                        tau=0.75,
                    )
                )
            else:
                sample_record["rtv_passed"] = False

        # 5) Parametric LoRA update
        step_losses: list[float] = []
        if parametric and optimizer is not None and scheduler is not None:
            progress(phase="optimizer")
            update_started = gpu_slot.phase_start()
            model.train()
            for attempt in range(cfg.steps_per_round):
                hist = rng.sample(pool, min(cfg.replay_k, len(pool))) if pool else []
                batch = [sample_record] + hist
                optimizer.zero_grad(set_to_none=True)
                if (cfg.repro_audit and idx == 2 and attempt == 0 and home()
                        and os.getenv("PREF_DIAG_ARM") == "N0"):
                    repro.fixed_probe(model, sample_record, dict(tokenizer=tokenizer,
                        model_family=model_family, method=cfg.method, guideline=current_rubric,
                        device=device, beta_kl=cfg.beta_kl, confidence_weight=confidence_weight,
                        teacher_support_weight=cfg.teacher_support_weight, jsd_scale=cfg.jsd_scale,
                        weighting=cfg.weighting, weight_seed=cfg.seed*100000+idx*100),
                        out_dir / "fixed_probe.json")
                if trace:
                    trace.capture(idx, attempt, "before", rng)
                scale = 1.0 / len(batch)
                did_backward = False
                batch_loss_val = 0.0
                stats = dict(round=idx, attempt=attempt, effective_lr=optimizer.param_groups[0]["lr"],
                             loss_distill=0., loss_kl=0., loss_anchor=0., gradient_norm=0., diagnostics=[])
                for slot, b_item in enumerate(batch):
                    guideline, confidence = current_rubric, confidence_weight
                    if support:
                        b_item, guideline, confidence = support.resolve(
                            b_item, sample_record, attempt, slot, actual_steps + 1)
                    elif v4 and cfg.method == "grasp_rtv":
                        guideline = b_item["active_rubric"]
                        if b_item.get("rtv_passed") and b_item["teacher_rubric_hash"] != _rubric_hash(guideline):
                            raise ValueError("Invalid RTV source version")
                    loss, details = compute_method_sample_loss(
                        model,
                        tokenizer,
                        model_family,
                        b_item,
                        method=cfg.method,
                        guideline=guideline,
                        attention_policy=cfg.attention_policy,
                        weighting=cfg.weighting, weight_seed=cfg.seed * 100000 + idx * 100 + attempt * 10 + slot * 2,
                        diagnostics=stats["diagnostics"] if v4 and idx % 10 == 0 and slot == attempt == 0 else None,
                        device=device,
                        beta_kl=cfg.beta_kl,
                        confidence_weight=confidence if cfg.method in ("pref_sdpo", "teacher_only_jsd") else 1.0,
                        teacher_support_weight=cfg.teacher_support_weight,
                        jsd_scale=cfg.jsd_scale,
                        max_new_tokens=cfg.max_new_tokens,
                    )
                    for key in ("loss_distill", "loss_kl", "loss_sft", "loss_dpo"):
                        if key in details:
                            stats[key] = stats.get(key, 0.) + details[key] * scale
                    if not torch.isfinite(loss):
                        if v4:
                            raise FloatingPointError("Non-finite loss")
                        nan_count += 1
                        continue
                    if loss.requires_grad:
                        with repro.attention(cfg.attention_policy):
                            (loss * scale).backward()
                        if trace:
                            trace.capture(idx, attempt, f"backward_{slot}", rng)
                        did_backward = True
                        batch_loss_val += float(loss.item()) * scale
                if cfg.beta_anc > 0 and anchor_pool and did_backward:
                    aq = rng.choice(anchor_pool)
                    ak_loss = _compute_anchor_kl(model, tokenizer, model_family, aq, device, attention_policy=cfg.attention_policy)
                    if v4 and not torch.isfinite(ak_loss):
                        raise FloatingPointError("Non-finite anchor")
                    stats["loss_anchor"] = float(ak_loss.detach())
                    if torch.isfinite(ak_loss) and ak_loss.requires_grad:
                        with repro.attention(cfg.attention_policy):
                            (cfg.beta_anc * ak_loss).backward()
                if did_backward:
                    if trace:
                        trace.capture(idx, attempt, "backward_total", rng)
                    stats["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(
                        params, cfg.grad_clip, error_if_nonfinite=v4))
                    optimizer.step()
                    scheduler.step()
                    actual_steps += 1
                    step_losses.append(batch_loss_val)
                if trace:
                    trace.capture(idx, attempt, "after", rng)
                if v4:
                    stats.update(updated=did_backward, optimizer_step=actual_steps)
                    append_record(out_dir / "step_metrics.jsonl", stats)
            gpu_slot.finish_phase("lora_update_wall_sec", update_started)

        sample_record["mean_step_loss"] = sum(step_losses) / len(step_losses) if step_losses else 0.0
        pool.append(sample_record)
        last_completed_round = idx
        pause = draining()
        drill = (cfg.offline_mock_sim and home() and
                 os.getenv("PREF_PILOT_DRILL") == str(idx))
        finish = observation_complete()
        saving = finish or pause or drill or idx % cfg.save_every == 0 or idx == len(train_items)
        if saving:
            ckpt_path = ckpt_dir / f"round_{idx:03d}.pt"
            files = {"rng_state.pt": dict(round=idx, global_rng=repro.state(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(device=device) if device.type=="cuda" else None)}
            if parametric:
                files[ckpt_path.name] = dict(lora_state_dict=lora_state_dict(model),
                    metadata=dict(round=idx,backbone=cfg.backbone,method=cfg.method,seed=cfg.seed))
                files["optimizer_state.pt"] = checkpoint.cpu(dict(
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), round=idx))
        with gpu_slot.cpu_phase("checkpoint" if saving else "write_round",
                                next_student=gpu_slot.concurrent and idx < len(train_items)):
            with interactions_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
            if not saving:
                continue
            resume_payload = {
                "last_completed_round": last_completed_round,
                "run_fingerprint": identity, "actual_steps": actual_steps,
                "previous_probe": compiler.previous_probe if compiler else {},
                "external_api_calls": sim_client.external_api_calls, "cache_hits": sim_client.cache_hits,
                "parse_failures": sim_client.parse_failures,
                "current_rubric": current_rubric,
                "confidence_weight": confidence_weight,
                "pool": pool,
                "hypotheses": hypotheses,
                "open_loop_comments": open_loop_comments,
                "compile_history": compile_history,
                "nan_count": nan_count,
                "empty_count": empty_count,
                "think_leaks": think_leaks,
                "python_rng_state": _encode_py_rng_state(rng.getstate()),
                "memory": memory.to_dict(),
                "ckpt_path": str(ckpt_path),
            }
            checkpoint.commit(ckpt_dir, resume_payload, files)
            if pause or drill:
                raise SystemExit(75)
            if finish:
                raise SystemExit(0)
            if gpu_slot.enabled:
                print(
                    f"[gpu_slot] {cfg.dataset}/{cfg.method} round={idx} {json.dumps(gpu_slot.timing())}",
                    flush=True,
                )

    final_ckpt = ckpt_dir / f"round_{last_completed_round:03d}.pt"
    summary = {
        "attention_policy": cfg.attention_policy,
        "semantic_guard": cfg.semantic_guard,
        "repro_audit": cfg.repro_audit,
        "backbone": cfg.backbone,
        "model_family": model_family,
        "dataset": cfg.dataset,
        "user_id": chosen_user,
        "method": cfg.method,
        "memory_backend": cfg.memory_backend,
        "seed": cfg.seed,
        "rounds_completed": last_completed_round,
        "planned_optimizer_steps": last_completed_round * cfg.steps_per_round if parametric else 0,
        "total_optimizer_steps": actual_steps,
        "scheduler_steps": scheduler.last_epoch if scheduler else 0,
        "skipped_optimizer_steps": last_completed_round * cfg.steps_per_round - actual_steps if parametric else 0,
        "run_fingerprint": identity,
        "uses_memory_prompt": uses_memory_prompt(cfg.method),
        "final_rubric": current_rubric,
        "reused_from": str(reused_dir) if reused_dir is not None else None,
        "nan_count": nan_count,
        "empty_response_count": empty_count,
        "think_leak_count": think_leaks,
        "external_api_calls": sim_client.external_api_calls,
        "cache_hits": sim_client.cache_hits,
        "checkpoint_path": str(final_ckpt) if parametric else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "config": asdict(cfg),
    }
    if v4 and parametric:
        with (out_dir / "step_metrics.jsonl").open() as f:
            updates = [r for r in map(json.loads, f) if r["updated"]]
        if len(updates) != actual_steps or summary["scheduler_steps"] != actual_steps:
            raise ValueError("Optimization counters disagree")
        for key, name in (("loss_distill", "distill_loss"), ("loss_kl", "kl_loss"),
                          ("loss_anchor", "anchor_loss"), ("gradient_norm", "gradient_norm")):
            summary["mean_" + name] = sum(r[key] for r in updates) / max(1, actual_steps)
        if support:
            with (out_dir / "replay_audit.jsonl").open() as f:
                records = [json.loads(line) for line in f]
            for key in ("refresh_performed", "refresh_cache_hit", "teacher_generation_tokens"):
                summary[key] = sum(r[key] for r in records)
    if is_prelude or v4:
        summary["sim_parse_failures"] = sim_client.parse_failures
    if gpu_slot.enabled:
        summary["gpu_slot_timing"] = gpu_slot.timing()
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[train_online] Done {cfg.backbone}/{cfg.dataset}/{cfg.method}/seed_{cfg.seed}: "
        f"rounds={last_completed_round}, nan={nan_count}, think_leaks={think_leaks}, api={sim_client.external_api_calls}",
        flush=True,
    )
    return summary


def parse_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Pref-SDPO unified online training")
    p.add_argument("--backbone", default="qwen2_7b", help=f"Key in {list(BACKBONE_REGISTRY)} or local path")
    p.add_argument("--dataset", default="hs2_concise", choices=PRELUDE_DATASETS + HELPSTEER2_DATASETS)
    p.add_argument("--method", default="pref_sdpo", choices=ALL_METHODS)
    p.add_argument("--memory_backend", default=DEFAULT_MEMORY_BACKEND, choices=MEMORY_BACKENDS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_rounds", type=int, default=100)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--require_valid_feedback", action="store_true",
                   default=os.environ.get("PREF_SDPO_REQUIRE_VALID_FEEDBACK") == "1")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--offline_mock_sim", action="store_true")
    p.add_argument("--user_id", default=None)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--embedder_path", default=DEFAULT_EMBEDDER_PATH)
    p.add_argument("--sim_model", default="offline_mock")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--reuse_profile_from", default=None)
    p.add_argument("--align_reused_profile", action="store_true",
                   default=os.environ.get("PREF_SDPO_ALIGN_REUSED_PROFILE") == "1")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--steps_per_round", type=int, default=3)
    p.add_argument("--teacher_support_weight", type=float, default=0.7)
    p.add_argument("--jsd_scale", type=float, default=2.0)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--protocol", choices=("legacy", "v4"), default="legacy")
    p.add_argument("--replay_mode", choices=("historical_aligned", "refresh_current"), default="historical_aligned")
    p.add_argument("--weighting", choices=("uniform", "disagreement", "shuffled"), default="uniform")
    p.add_argument("--attention_policy", choices=("default","policy_math"), default="default")
    p.add_argument("--semantic_guard", choices=("legacy","strict"), default="legacy")
    p.add_argument("--repro_audit", action="store_true")
    p.add_argument("--evidence_guard", action="store_true")
    p.add_argument("--smooth_gates", action="store_true")
    p.add_argument("--dev_manifest")
    ns = p.parse_args(argv)
    return TrainConfig(**vars(ns))


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
