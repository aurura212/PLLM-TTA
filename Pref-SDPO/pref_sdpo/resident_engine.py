"""Single-GPU resident multi-slot batched engine for Pref-SDPO and all Table-1 baselines."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

import torch

from pref_sdpo import eval_main as ev
from pref_sdpo import guard_checkpoint as checkpoint
from pref_sdpo import repro, semantics
from pref_sdpo.baselines import (
    ALL_METHODS,
    MIRROR_REVISION_SYSTEM_PROMPT,
    MIRROR_REVISION_USER_TEMPLATE,
    PAPER_TABLE1_METHODS,
    TABLE1_METHODS,
    grasp_rtv_filter,
    is_parametric_method,
    open_loop_summarize,
    update_hyp_reflect_memory,
    uses_memory_prompt,
)
from pref_sdpo.batched_ops import AnchorResponseCache, execute_batched_optimizer_step
from pref_sdpo.compiler import DistillabilityCompiler
from pref_sdpo.datasets import (
    HELPSTEER2_DATASETS,
    PRELUDE_DATASETS,
    load_anchor_pool,
    load_helpsteer2_split,
    load_prelude_split,
    normalized_edit_cost,
)
from pref_sdpo.gpu_guard import (
    PAUSE,
    boundary,
    draining,
    home,
    observation_complete,
    progress,
    require_gpu_guard,
)
from pref_sdpo.gpu_slot import GpuSlot, staged_weights
from pref_sdpo.lora import (
    batch_lora_adapters,
    bind_lora_parameters,
    create_lora_parameter_dict,
    disable_lora,
    inject_lora,
    load_state_dict_into_param_dict,
    param_dict_to_state_dict,
    unmerge_lora,
)
from pref_sdpo.memory import (
    CRITIQUE_EXTRACT_SYSTEM,
    CRITIQUE_EXTRACT_USER,
    DEFAULT_EMBEDDER_PATH,
    EDIT_EXTRACT_SYSTEM,
    EDIT_EXTRACT_USER,
    LEGACY_ATOMIC_SYSTEM,
    LEGACY_ATOMIC_USER,
    LocalTextEmbedder,
    MEMORY_BACKENDS,
    PreferenceMemory,
    _extract_source_proper_names,
    _parse_legacy_bullets,
    _parse_rule_evidence_lines,
    create_memory,
    strip_source_proper_names,
)
from pref_sdpo.replay import (
    ReplaySupport,
    append_record,
    fingerprint,
    source_digest,
    truncate_records,
)
from pref_sdpo.templates import (
    DEFAULT_SYSTEM_PROMPT,
    apply_chat_template_safe,
    assert_no_thinking_leak,
    get_pad_token_id,
    infer_model_family,
    load_backbone,
    teacher_user,
)
from pref_sdpo.train_online import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MEMORY_BACKEND,
    _consolidation_freeze_round,
    _decode_py_rng_state,
    _dedup_jsonl_up_to,
    _enable_gradient_checkpointing,
    _encode_py_rng_state,
    _load_reused_profile,
    _load_roundwise_rubrics,
    _lr_multiplier,
    _rubric_hash,
    _should_compile_round,
)
from pref_sdpo.user_sim import UserSimulatorClient

_DEFAULT_ANCHOR_CACHE_DIR = Path("outputs/pref_sdpo_main/_cache/anchor_cache")


@dataclass
class UnitSpec:
    backbone: str
    dataset: str
    method: str
    seed: int
    output_dir: str
    user_id: str | None = None
    max_rounds: int = 50
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    save_every: int = 10
    extra_save_rounds: tuple[int, ...] = (5, 25)
    memory_backend: str = DEFAULT_MEMORY_BACKEND
    offline_mock_sim: bool = False
    sim_model: str = "offline_mock"
    cache_dir: str | None = None
    reuse_profile_from: str | None = None
    align_reused_profile: bool = True
    require_valid_feedback: bool = True
    lr: float = 5e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    steps_per_round: int = 3
    replay_k: int = 3
    beta_kl: float = 0.015
    beta_anc: float = 0.03
    teacher_support_weight: float = 0.7
    task_kl_scope: str = "all"
    jsd_scale: float = 2.0
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    protocol: str = "legacy"
    replay_mode: str = "historical_aligned"
    attention_policy: str = "default"
    semantic_guard: str = "legacy"
    evidence_guard: bool = False
    weighting: str = "uniform"
    smooth_gates: bool = False
    dev_manifest: str | None = None
    needs: tuple[str, ...] = ()
    simulated_api_delay_sec: float = 0.0
    pilot_drill_round: int = 0
    eval_limit: int = 0
    tag: str = ""
    unit_id_prefix: str = ""

    @property
    def unit_id(self) -> str:
        uid = self.user_id or "-"
        base = f"{self.backbone}/{self.dataset}/{uid}/{self.method}/seed_{self.seed}"
        return f"{self.unit_id_prefix}:{base}" if self.unit_id_prefix else base


@dataclass
class EngineConfig:
    backbone: str = "qwen2_7b"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    num_slots: int = 6
    max_tokens_per_microbatch: int = 3072
    max_seqs_per_microbatch: int = 8
    gradient_checkpointing: bool = False
    embedder_path: str = DEFAULT_EMBEDDER_PATH
    anchor_cache_dir: str = str(_DEFAULT_ANCHOR_CACHE_DIR)
    anchor_warm_count: int = 256
    anchor_warm_batch_size: int = 64
    eval_mode: str = "none"  # "none" | "gen_only" | "full"
    eval_batch_size: int = 48
    rm_batch_size: int = 64
    armorm_path: str = ev.DEFAULT_ARMORM_PATH
    preload_embedder: bool = False
    flush_eval_on_tag_end: bool = False
    flush_eval_tags: tuple[str, ...] = ()
    flush_eval_every_n: int = 0
    resume: bool = True
    seed: int = 42
    stop_after_round: int = 0


@dataclass
class _SlotContext:
    spec: UnitSpec
    out_dir: Path
    ckpt_dir: Path
    train_items: list[dict[str, Any]]
    is_prelude: bool
    chosen_user: str
    model_family: str
    parametric: bool
    v4: bool
    identity: str
    anchor_pool: list[str]
    sim_client: UserSimulatorClient
    memory: PreferenceMemory
    compiler: DistillabilityCompiler | None
    embedder_needed: bool
    param_dict: dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]] | None
    optimizer: torch.optim.Optimizer | None
    scheduler: torch.optim.lr_scheduler.LambdaLR | None
    rng: random.Random
    anchor_rng: random.Random
    torch_rng: torch.Tensor
    cuda_rng: torch.Tensor | None
    repro_rng: Any
    reused_dir: Path | None = None
    reused_schedule: list[str] | None = None
    source_rows: list[dict[str, Any]] = field(default_factory=list)
    support: ReplaySupport | None = None
    pool: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    open_loop_comments: list[str] = field(default_factory=list)
    compile_history: list[dict[str, Any]] = field(default_factory=list)
    current_rubric: str = ""
    confidence_weight: float = 1.0
    last_completed_round: int = 0
    last_saved_round: int = 0
    actual_steps: int = 0
    nan_count: int = 0
    empty_count: int = 0
    think_leaks: int = 0
    started_at: float = field(default_factory=time.time)
    phase: str = "need_student"
    # Per-round transient state
    round_idx: int = 1
    round_query: str = ""
    round_item: dict[str, Any] = field(default_factory=dict)
    round_stu_input: str = ""
    round_student_rollouts: list[str] = field(default_factory=list)
    round_student_eos_hits: list[bool] = field(default_factory=list)
    round_primary_resp: str = ""
    round_win_text: str = ""
    round_lose_text: str = ""
    round_win_eos_hit: bool | None = None
    round_lose_eos_hit: bool | None = None
    round_label: int | None = None
    round_feedback: str = ""
    round_edit_cost: float = 0.0
    round_pos_text: str = ""
    round_neg_text: str = ""
    round_edit_dict: dict[str, Any] | None = None
    round_extracted_pairs: list[tuple[str, str]] | None = None
    round_obs_event: dict[str, Any] | None = None
    round_teacher_rollouts: list[str] = field(default_factory=list)
    round_teacher_eos_hits: list[bool] = field(default_factory=list)
    round_rtv_passed: bool | None = None
    # Dynamic student trajectory state (M1d: online_cached / online_fresh)
    dynamic_mode: str = ""
    student_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    student_gen_seq: int = 0
    committed_gen_seq: int = 0
    used_gen_ids: set[str] = field(default_factory=set)
    dynamic_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "student_gen_count": 0,
            "student_gen_tokens": 0,
            "student_gen_wall_sec": 0.0,
            "train_step_wall_sec": 0.0,
            "shared_gen_batches": 0,
            "recomputed_rounds": 0,
            "recomputed_gen_entries": 0,
        }
    )
    committed_dynamic_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "student_gen_count": 0,
            "student_gen_tokens": 0,
            "student_gen_wall_sec": 0.0,
            "train_step_wall_sec": 0.0,
            "shared_gen_batches": 0,
            "recomputed_rounds": 0,
            "recomputed_gen_entries": 0,
        }
    )
    dynamic_attempt: int = 0
    dynamic_sample_record: dict[str, Any] | None = None
    dynamic_step_losses: list[float] = field(default_factory=list)
    dynamic_batch: list[dict[str, Any]] | None = None
    dynamic_pending_gens: list[dict[str, Any]] = field(default_factory=list)
    dynamic_pending_usages: list[dict[str, Any]] = field(default_factory=list)
    dynamic_pending_used_ids: set[str] = field(default_factory=set)
    dynamic_round_started_at: float = 0.0


def _is_unit_train_done(spec: UnitSpec) -> bool:
    summary_path = Path(spec.output_dir) / "train_summary.json"
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = 0 if spec.method == "base" else int(spec.max_rounds)
    return int(data.get("rounds_completed", -1)) == expected


def _build_chat_prompt(tokenizer, model_family: str, system_prompt: str, user_prompt: str) -> str:
    return apply_chat_template_safe(
        tokenizer,
        model_family,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def _eos_id_set(eos_id: Any) -> set[int]:
    if eos_id is None:
        return set()
    if isinstance(eos_id, (list, tuple, set)):
        return {int(x) for x in eos_id}
    return {int(eos_id)}


def _batch_generate_prompts(
    model,
    tokenizer,
    model_family: str,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    device: torch.device,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    return_meta: bool = False,
) -> tuple[list[str], list[int]] | tuple[list[str], list[int], list[dict[str, Any]]]:
    """Left-padded batched generation using currently active LoRA state."""
    require_gpu_guard(device, locked=True)
    if not prompts:
        return ([], [], []) if return_meta else ([], [])
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = get_pad_token_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_set = _eos_id_set(eos_id)
    was_training = model.training
    model.eval()
    texts: list[str] = []
    leaks: list[int] = []
    metas: list[dict[str, Any]] = []
    try:
        encoded = tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        p_width = encoded["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if do_sample:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "num_return_sequences": 1,
                }
            )
        else:
            gen_kwargs.update({"do_sample": False, "num_beams": 1})
        with torch.inference_mode():
            out = model.generate(**gen_kwargs)
        for seq in out[:, p_width:]:
            toks = seq.tolist()
            eos_pos = next((i for i, t in enumerate(toks) if int(t) in eos_set), None)
            eos_hit = eos_pos is not None
            eff_toks = toks[: eos_pos + 1] if eos_hit else toks
            txt = tokenizer.decode(eff_toks, skip_special_tokens=True).strip()
            leak = 0
            if model_family == "qwen3":
                try:
                    assert_no_thinking_leak(txt, eff_toks, tokenizer)
                except AssertionError:
                    leak = 1
            texts.append(txt)
            leaks.append(leak)
            if return_meta:
                metas.append(
                    {
                        "token_count": len(eff_toks),
                        "eos_hit": bool(eos_hit),
                        "raw_token_count": len(toks),
                    }
                )
    finally:
        tokenizer.padding_side = prev_side
        if was_training:
            model.train()
    if return_meta:
        return texts, leaks, metas
    return texts, leaks


def _batched_gen_dynamic(
    model,
    tokenizer,
    model_family: str,
    requests: Sequence[tuple[str, dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]]]],
    *,
    max_new_tokens: int,
    device: torch.device,
    max_batch_seqs: int = 20,
) -> tuple[list[str], list[int], list[dict[str, Any]]]:
    """Length-sorted batched greedy generation across heterogeneous/repeated LoRA adapters."""
    require_gpu_guard(device, locked=True)
    if not requests:
        return [], [], []
    n = len(requests)
    order = sorted(range(n), key=lambda i: len(requests[i][0]))
    texts: list[str] = [""] * n
    leaks: list[int] = [0] * n
    metas: list[dict[str, Any]] = [{}] * n
    step = max(1, int(max_batch_seqs))
    for start in range(0, n, step):
        chunk = order[start : start + step]
        c_prompts = [requests[i][0] for i in chunk]
        c_adapters = [requests[i][1] for i in chunk]
        with batch_lora_adapters(model, c_adapters):
            c_texts, c_leaks, c_metas = _batch_generate_prompts(
                model,
                tokenizer,
                model_family,
                c_prompts,
                max_new_tokens=max_new_tokens,
                device=device,
                do_sample=False,
                return_meta=True,
            )
        for idx_orig, txt, lk, mt in zip(chunk, c_texts, c_leaks, c_metas):
            texts[idx_orig] = txt
            leaks[idx_orig] = lk
            metas[idx_orig] = mt
    return texts, leaks, metas


def _text_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _count_uncommitted_rounds(path: Path, last_completed_round: int) -> tuple[int, int]:
    """Return (unique_uncommitted_rounds, uncommitted_rows) beyond last_completed_round."""
    if not path.is_file():
        return 0, 0
    rounds: set[int] = set()
    rows = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            r = int(rec.get("round", 0))
            if r > last_completed_round:
                rounds.add(r)
                rows += 1
    return len(rounds), rows


def _init_fast_unit(spec: UnitSpec) -> dict[str, Any]:
    """Handle 0-GPU train_summary creation for 'base' and reused 'online_icl'."""
    t0 = time.time()
    out_dir = Path(spec.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    is_prelude = spec.dataset in PRELUDE_DATASETS
    if is_prelude:
        split = load_prelude_split(spec.dataset, spec.seed, user_id=spec.user_id)
        chosen_user = spec.user_id or split["user_ids"][0]
        train_items = split["users"][chosen_user]["train"][: spec.max_rounds]
        exclude_qs = [x["prompt"] for x in split["train"] + split["test"]]
    else:
        split = load_helpsteer2_split(spec.dataset, spec.seed, num_train=100)
        chosen_user = split["attribute"]
        train_items = split["train"][: spec.max_rounds]
        exclude_qs = [x["query"] for x in split["train"] + split["test"]]

    if spec.dev_manifest:
        from pref_sdpo.v4_audit import load_dev

        exclude_qs.extend(x["query"] for x in load_dev(spec.dev_manifest, spec.dataset))

    v4 = spec.protocol == "v4"
    scope = (
        [spec.backbone, "bfloat16", spec.max_new_tokens, DEFAULT_SYSTEM_PROMPT, source_digest(),
         spec.attention_policy, spec.semantic_guard]
        if v4
        else []
    )
    identity = fingerprint([scope, asdict(spec), train_items, exclude_qs])
    model_family = infer_model_family(spec.backbone)

    if spec.method == "base":
        summary = {
            "backbone": spec.backbone,
            "model_family": model_family,
            "dataset": spec.dataset,
            "user_id": chosen_user,
            "method": spec.method,
            "memory_backend": spec.memory_backend,
            "seed": spec.seed,
            "rounds_completed": 0,
            "total_optimizer_steps": 0,
            "planned_optimizer_steps": 0,
            "scheduler_steps": 0,
            "skipped_optimizer_steps": 0,
            "run_fingerprint": identity,
            "uses_memory_prompt": uses_memory_prompt(spec.method),
            "final_rubric": "",
            "nan_count": 0,
            "empty_response_count": 0,
            "think_leak_count": 0,
            "external_api_calls": 0,
            "cache_hits": 0,
            "checkpoint_path": None,
            "elapsed_sec": round(time.time() - t0, 2),
            "config": asdict(spec),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    if spec.method == "online_icl" and spec.reuse_profile_from:
        reused_dir, reused_rubric, reused_rounds = _load_reused_profile(
            str(spec.reuse_profile_from),
            expected_backbone=spec.backbone,
            expected_dataset=spec.dataset,
            expected_seed=spec.seed,
            expected_user=chosen_user if is_prelude else None,
        )
        summary = {
            "backbone": spec.backbone,
            "model_family": model_family,
            "dataset": spec.dataset,
            "user_id": chosen_user,
            "method": spec.method,
            "memory_backend": spec.memory_backend,
            "seed": spec.seed,
            "rounds_completed": min(len(train_items), reused_rounds) if reused_rounds else len(train_items),
            "total_optimizer_steps": 0,
            "planned_optimizer_steps": 0,
            "scheduler_steps": 0,
            "skipped_optimizer_steps": 0,
            "run_fingerprint": identity,
            "uses_memory_prompt": uses_memory_prompt(spec.method),
            "final_rubric": reused_rubric,
            "reused_from": str(reused_dir),
            "nan_count": 0,
            "empty_response_count": 0,
            "think_leak_count": 0,
            "external_api_calls": 0,
            "cache_hits": 0,
            "checkpoint_path": None,
            "elapsed_sec": round(time.time() - t0, 2),
            "config": asdict(spec),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    raise ValueError(f"Method {spec.method!r} is not a fast-path unit")


def _open_slot_context(
    spec: UnitSpec,
    *,
    model,
    tokenizer,
    model_family: str,
    device: torch.device,
    resume_flag: bool,
) -> _SlotContext:
    out_dir = Path(spec.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    is_prelude = spec.dataset in PRELUDE_DATASETS
    if is_prelude:
        split = load_prelude_split(spec.dataset, spec.seed, user_id=spec.user_id)
        chosen_user = spec.user_id or split["user_ids"][0]
        train_items = split["users"][chosen_user]["train"][: spec.max_rounds]
        exclude_qs = [x["prompt"] for x in split["train"] + split["test"]]
    elif spec.dataset in HELPSTEER2_DATASETS:
        split = load_helpsteer2_split(spec.dataset, spec.seed, num_train=100)
        chosen_user = split["attribute"]
        train_items = split["train"][: spec.max_rounds]
        exclude_qs = [x["query"] for x in split["train"] + split["test"]]
    else:
        raise ValueError(f"Unknown dataset={spec.dataset!r}")

    if spec.dev_manifest:
        from pref_sdpo.v4_audit import load_dev

        exclude_qs.extend(x["query"] for x in load_dev(spec.dev_manifest, spec.dataset))

    v4 = spec.protocol == "v4"
    scope = (
        [spec.backbone, "bfloat16", spec.max_new_tokens, DEFAULT_SYSTEM_PROMPT, source_digest(),
         spec.attention_policy, spec.semantic_guard]
        if v4
        else []
    )
    identity = fingerprint([scope, {k: v for k, v in asdict(spec).items() if k != "needs"}, train_items, exclude_qs])

    fixed = getattr(spec, "fixed_arm", "")
    dynamic_mode = getattr(spec, "dynamic_student_mode", "")
    progressive = fixed in ("StudentOnlyJSD", "FixedJSD", "ProgressiveJSD", "ReverseJSD")
    if progressive:
        from pref_sdpo.m1e import validate
        validate(spec)
    if dynamic_mode:
        expected_arm = {"online_cached": "OnlineCached", "online_fresh": "OnlineFresh"}.get(dynamic_mode)
        if (
            expected_arm is None
            or fixed != expected_arm
            or not (
                v4
                and spec.reuse_profile_from
                and spec.align_reused_profile
                and spec.offline_mock_sim
                and spec.replay_mode == "historical_aligned"
                and spec.method == "pref_sdpo"
                and float(spec.teacher_support_weight) == 0.5
                and spec.task_kl_scope == "teacher_only"
            )
        ):
            raise ValueError(f"Invalid dynamic student protocol: arm={fixed!r}, mode={dynamic_mode!r}")
    if fixed and not (
        v4
        and spec.reuse_profile_from
        and spec.align_reused_profile
        and spec.offline_mock_sim
        and spec.replay_mode == "historical_aligned"
        and fixed
        in (
            "SFT",
            "Teacher",
            "Mixed",
            "Mixed50",
            "TeacherJSD_MixedKL",
            "Mixed50JSD_TeacherKL",
            "OnlineCached",
            "OnlineFresh",
            "StudentOnlyJSD", "FixedJSD", "ProgressiveJSD", "ReverseJSD",
        )
        and spec.method == ("teacher_sft" if fixed == "SFT" else "pref_sdpo")
    ):
        raise ValueError("Invalid frozen supervision protocol")
    reusing_profile = bool(fixed) or (
        bool(spec.reuse_profile_from)
        and spec.method in ("online_icl", "teacher_sft", "teacher_only_jsd", "gkd_style", "mirror")
    )
    reused_dir: Path | None = None
    reused_rubric = ""
    reused_schedule: list[str] | None = None
    source_rows: list[dict[str, Any]] = []
    if reusing_profile:
        reused_dir, reused_rubric, reused_rounds = _load_reused_profile(
            str(spec.reuse_profile_from),
            expected_backbone=spec.backbone,
            expected_dataset=spec.dataset,
            expected_seed=spec.seed,
            expected_user=chosen_user if is_prelude else None,
        )
        if (fixed or spec.method in ("teacher_sft", "teacher_only_jsd", "gkd_style", "mirror")) and spec.align_reused_profile:
            if reused_rounds != len(train_items) and not (fixed and reused_rounds >= len(train_items)):
                raise ValueError("Reused profile must cover Teacher-SFT rounds")
            reused_schedule = _load_roundwise_rubrics(reused_dir, reused_rounds, reused_rubric)
            if v4:
                with (reused_dir / "interactions.jsonl").open(encoding="utf-8") as fh:
                    source_rows = [json.loads(line) for line in fh if line.strip()]
                if [r["active_rubric"] for r in source_rows] != reused_schedule:
                    raise ValueError("Source interactions differ from compilation history")
                identity = fingerprint([identity, source_rows, (reused_dir / "replay_audit.jsonl").read_bytes().hex()])

    anchor_pool = load_anchor_pool(exclude_queries=exclude_qs)

    # Seed isolated per-slot RNG before allocating LoRA parameter dict
    if v4:
        repro.seed(spec.seed)
    rng = random.Random(spec.seed)
    torch.manual_seed(spec.seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(spec.seed)

    parametric = is_parametric_method(spec.method)
    param_dict: dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]] | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
    if parametric:
        param_dict = create_lora_parameter_dict(model)
        params = [p for pair in param_dict.values() for p in pair]
        optimizer = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)
        total_steps = 150 if progressive else max(1, len(train_items) * spec.steps_per_round)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s, ts=total_steps: _lr_multiplier(s, ts)
        )

    need_embedder = (spec.method in ("pref_sdpo", "online_icl", "teacher_sft")) and not reusing_profile
    compiler = (
        DistillabilityCompiler(
            probe_tokens=spec.max_new_tokens if v4 else 160,
            smooth_gates=spec.smooth_gates,
        )
        if need_embedder
        else None
    )
    memory = create_memory(
        spec.memory_backend,
        evidence_guard=spec.evidence_guard,
        strict_semantics=spec.semantic_guard == "strict",
        ltm_promote_count=2 if (is_prelude or len(train_items) <= 10) else 3,
    )
    sim_mode = "offline_mock" if spec.offline_mock_sim else "openai_compat"
    sim_model = "offline_mock" if spec.offline_mock_sim else spec.sim_model
    sim_client = UserSimulatorClient(
        api_mode=sim_mode,
        model=sim_model,
        cache_dir=spec.cache_dir,
        cache_path=None if spec.cache_dir else (out_dir / "sim_cache.json"),
        require_valid_feedback=spec.require_valid_feedback,
    )

    ctx = _SlotContext(
        spec=spec,
        out_dir=out_dir,
        ckpt_dir=ckpt_dir,
        train_items=train_items,
        is_prelude=is_prelude,
        chosen_user=chosen_user,
        model_family=model_family,
        parametric=parametric,
        v4=v4,
        identity=identity,
        anchor_pool=anchor_pool,
        sim_client=sim_client,
        memory=memory,
        compiler=compiler,
        embedder_needed=need_embedder,
        param_dict=param_dict,
        optimizer=optimizer,
        scheduler=scheduler,
        rng=rng,
        anchor_rng=rng if fixed else random.Random(int(spec.seed) + 10007),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device=device) if (device.type == "cuda" and torch.cuda.is_available()) else None,
        repro_rng=repro.state(),
        reused_dir=reused_dir,
        reused_schedule=reused_schedule,
        source_rows=source_rows,
        current_rubric=reused_rubric if reusing_profile else "",
        dynamic_mode=dynamic_mode,
    )

    interactions_path = out_dir / "interactions.jsonl"
    compile_history_path = out_dir / "compile_history.jsonl"
    resume_state_path = ckpt_dir / "resume_state.json"

    if resume_flag and resume_state_path.is_file():
        state = json.loads(resume_state_path.read_text(encoding="utf-8"))
        saved = checkpoint.verify(ckpt_dir, state)
        ctx.last_completed_round = int(state.get("last_completed_round", 0))
        ctx.last_saved_round = ctx.last_completed_round
        if v4 and (state.get("run_fingerprint") != identity or not state.get("python_rng_state")):
            raise ValueError("V4 resume protocol, data or code mismatch")
        if ctx.compiler:
            ctx.compiler.previous_probe = state.get("previous_probe", {})
        if v4:
            for key in ("external_api_calls", "cache_hits", "parse_failures"):
                setattr(ctx.sim_client, key, state[key])
        ctx.current_rubric = str(state.get("current_rubric", ""))
        ctx.confidence_weight = float(state.get("confidence_weight", 1.0))
        ctx.pool = list(state.get("pool", []))
        ctx.hypotheses = list(state.get("hypotheses", []))
        ctx.open_loop_comments = list(state.get("open_loop_comments", []))
        ctx.compile_history = list(state.get("compile_history", []))
        ctx.nan_count = int(state.get("nan_count", 0))
        ctx.empty_count = int(state.get("empty_count", 0))
        ctx.think_leaks = int(state.get("think_leaks", 0))
        if state.get("memory"):
            ctx.memory = PreferenceMemory.from_dict(state["memory"])
        if parametric and param_dict is not None and optimizer is not None and scheduler is not None:
            ckpt_pt = saved / Path(state["ckpt_path"]).name
            if ckpt_pt.is_file():
                payload = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
                lora_sd = payload["lora_state_dict"] if isinstance(payload, dict) and "lora_state_dict" in payload else payload
                load_state_dict_into_param_dict(param_dict, lora_sd)
            opt_pt = saved / "optimizer_state.pt"
            if opt_pt.is_file():
                opt_payload = torch.load(opt_pt, map_location="cpu", weights_only=False)
                optimizer.load_state_dict(opt_payload["optimizer"])
                scheduler.load_state_dict(opt_payload["scheduler"])
                ctx.actual_steps = scheduler.last_epoch
        if state.get("python_rng_state"):
            ctx.rng.setstate(_decode_py_rng_state(state["python_rng_state"]))
        if state.get("anchor_rng_state") and ctx.anchor_rng is not ctx.rng:
            ctx.anchor_rng.setstate(_decode_py_rng_state(state["anchor_rng_state"]))
        rng_pt = saved / "rng_state.pt"
        if rng_pt.is_file():
            rng_payload = torch.load(rng_pt, map_location="cpu", weights_only=False)
            if rng_payload.get("global_rng") is not None:
                ctx.repro_rng = rng_payload["global_rng"]
            if rng_payload.get("torch") is not None:
                ctx.torch_rng = rng_payload["torch"]
            if rng_payload.get("cuda") is not None:
                ctx.cuda_rng = rng_payload["cuda"]
        if ctx.dynamic_mode:
            saved_cache = state.get("student_cache") or {}
            ctx.student_cache = {
                str(k): v for k, v in saved_cache.items() if int(k) <= ctx.last_completed_round
            }
            if ctx.dynamic_mode == "online_cached":
                missing_rounds = [
                    r for r in range(1, ctx.last_completed_round + 1) if str(r) not in ctx.student_cache
                ]
                if missing_rounds:
                    raise ValueError(f"Missing cached student rounds on resume: {missing_rounds}")
            ctx.student_gen_seq = int(state.get("student_gen_seq", 0))
            ctx.committed_gen_seq = ctx.student_gen_seq
            ctx.used_gen_ids = set(state.get("used_gen_ids") or [])
            saved_stats = dict(state.get("dynamic_stats") or {})
            for k in ctx.dynamic_stats:
                if k in saved_stats:
                    ctx.dynamic_stats[k] = saved_stats[k]
            ctx.committed_dynamic_stats = dict(ctx.dynamic_stats)
        _dedup_jsonl_up_to(interactions_path, ctx.last_completed_round)
        _dedup_jsonl_up_to(compile_history_path, ctx.last_completed_round)
    else:
        interactions_path.write_text("", encoding="utf-8")
        compile_history_path.write_text("", encoding="utf-8")
        if ctx.dynamic_mode:
            (out_dir / "student_generations.jsonl").write_text("", encoding="utf-8")
            (out_dir / "student_usage.jsonl").write_text("", encoding="utf-8")

    if v4:
        for name in ("replay_audit", "teacher_support", "evidence_audit", "step_metrics", "semantic_audit", "trace"):
            truncate_records(out_dir / (name + ".jsonl"), ctx.last_completed_round)
        if progressive:
            for name in ("grad_probes", "supervision_audit"):
                truncate_records(out_dir / (name + ".jsonl"), ctx.last_completed_round)
        if ctx.dynamic_mode:
            uncommitted_r, _ = _count_uncommitted_rounds(
                out_dir / "step_metrics.jsonl", ctx.last_completed_round
            )
            _, uncommitted_g = _count_uncommitted_rounds(
                out_dir / "student_generations.jsonl", ctx.last_completed_round
            )
            if uncommitted_r or uncommitted_g:
                ctx.dynamic_stats["recomputed_rounds"] += uncommitted_r
                ctx.dynamic_stats["recomputed_gen_entries"] += uncommitted_g
                ctx.committed_dynamic_stats["recomputed_rounds"] += uncommitted_r
                ctx.committed_dynamic_stats["recomputed_gen_entries"] += uncommitted_g
            truncate_records(out_dir / "student_generations.jsonl", ctx.last_completed_round)
            truncate_records(out_dir / "student_usage.jsonl", ctx.last_completed_round)
            if resume_flag and resume_state_path.is_file():
                # Rebuild committed used_gen_ids & seq strictly from truncated disk logs
                used_disk: set[str] = set()
                max_seq = ctx.student_gen_seq
                usage_path = out_dir / "student_usage.jsonl"
                if usage_path.is_file():
                    with usage_path.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            if line.strip():
                                used_disk.add(json.loads(line)["gen_id"])
                gens_path = out_dir / "student_generations.jsonl"
                if gens_path.is_file():
                    with gens_path.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            if line.strip():
                                gid = json.loads(line)["gen_id"]
                                if "_g" in gid:
                                    max_seq = max(max_seq, int(gid.rsplit("_g", 1)[1]))
                ctx.used_gen_ids = used_disk
                ctx.student_gen_seq = max_seq
                ctx.committed_gen_seq = max_seq
        if spec.method in ("pref_sdpo", "teacher_sft"):
            def _refresh(query: str, rubric: str):
                bind_lora_parameters(model, ctx.param_dict)
                prompt = _build_chat_prompt(
                    tokenizer, model_family, DEFAULT_SYSTEM_PROMPT, teacher_user(query, guideline=rubric)
                )
                with disable_lora(model):
                    texts, leaks = _batch_generate_prompts(
                        model, tokenizer, model_family, [prompt], max_new_tokens=spec.max_new_tokens, device=device
                    )
                if leaks and leaks[0]:
                    raise ValueError("Teacher thinking leak")
                return texts, sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)

            if fixed:
                # Historical cache keys include the producer digest. The new run
                # identity above still includes the current source and input data.
                scope[4] = spec.producer_digest
            ctx.support = ReplaySupport(out_dir, scope, spec.replay_mode, _refresh, ctx.reused_dir)
            if progressive:
                ctx.support.record_anchor = True

    _prepare_next_round(ctx)
    return ctx


def _prepare_next_round(ctx: _SlotContext) -> None:
    if ctx.last_completed_round >= len(ctx.train_items):
        ctx.phase = "done"
        return
    idx = ctx.last_completed_round + 1
    ctx.round_idx = idx
    item = ctx.train_items[idx - 1]
    ctx.round_item = item
    if ctx.reused_schedule is not None:
        ctx.current_rubric = ctx.reused_schedule[idx - 1]
    query = item["prompt"] if ctx.is_prelude else item["query"]
    ctx.round_query = query
    if uses_memory_prompt(ctx.spec.method) and ctx.current_rubric.strip():
        ctx.round_stu_input = teacher_user(query, guideline=ctx.current_rubric)
    else:
        ctx.round_stu_input = query

    ctx.round_student_rollouts = []
    ctx.round_student_eos_hits = []
    ctx.round_primary_resp = ""
    ctx.round_win_text = ""
    ctx.round_lose_text = ""
    ctx.round_win_eos_hit = None
    ctx.round_lose_eos_hit = None
    ctx.round_label = None
    ctx.round_feedback = ""
    ctx.round_edit_cost = 0.0
    ctx.round_pos_text = ""
    ctx.round_neg_text = ""
    ctx.round_edit_dict = None
    ctx.round_extracted_pairs = None
    ctx.round_obs_event = None
    ctx.round_teacher_rollouts = []
    ctx.round_teacher_eos_hits = []
    ctx.round_rtv_passed = None

    fixed = getattr(ctx.spec, "fixed_arm", "")
    dynamic_mode = getattr(ctx.spec, "dynamic_student_mode", "")
    if fixed and not ctx.source_rows:
        raise ValueError("Missing fixed supervision")
    if (fixed or ctx.spec.method in ("teacher_sft", "teacher_only_jsd", "gkd_style", "mirror")) and ctx.reused_dir is not None:
        if ctx.source_rows:
            src_row = ctx.source_rows[idx - 1]
            if src_row["query"] != query or src_row["teacher_rubric_hash"] != _rubric_hash(ctx.current_rubric):
                raise ValueError("SFT source mismatch")
            ctx.round_teacher_rollouts = list(src_row["teacher_rollouts"])
            ctx.round_teacher_eos_hits = list(src_row.get("teacher_eos_hits") or [])
            ctx.round_pos_text = str(src_row.get("pos_text") or "")
            ctx.confidence_weight = float(src_row["confidence_weight"])
            if dynamic_mode:
                if not ctx.round_teacher_rollouts or not ctx.round_teacher_rollouts[0].strip():
                    raise ValueError("Missing fixed teacher trajectory")
                ctx.dynamic_attempt = 0
                ctx.dynamic_step_losses = []
                ctx.dynamic_batch = None
                ctx.dynamic_pending_gens = []
                ctx.dynamic_pending_usages = []
                ctx.dynamic_pending_used_ids = set()
                ctx.dynamic_round_started_at = time.monotonic()
                if ctx.support is not None:
                    ctx.support.pending = []
                ctx.dynamic_sample_record = {
                    "round": ctx.round_idx,
                    "query": ctx.round_query,
                    "student_rollouts": [],
                    "student_eos_hits": [],
                    "teacher_rollouts": ctx.round_teacher_rollouts,
                    "teacher_eos_hits": ctx.round_teacher_eos_hits,
                    "max_new_tokens": int(ctx.spec.max_new_tokens),
                    "win_text": "",
                    "lose_text": "",
                    "pos_text": "",
                    "neg_text": "",
                    "label": None,
                    "critique_comment": "",
                    "edit_cost": 0.0,
                    "active_rubric": ctx.current_rubric,
                    "confidence_weight": ctx.confidence_weight,
                    "active_rubric_hash": _rubric_hash(ctx.current_rubric),
                    "teacher_rubric_hash": _rubric_hash(ctx.current_rubric),
                }
                ctx.phase = "need_dynamic_step"
            else:
                if (
                    getattr(ctx.spec, "schedule_id", "")
                    or fixed in ("Mixed", "Mixed50", "TeacherJSD_MixedKL", "Mixed50JSD_TeacherKL")
                    or ctx.spec.method in ("gkd_style", "mirror")
                ):
                    ctx.round_student_rollouts = list(src_row["student_rollouts"])
                    ctx.round_student_eos_hits = list(src_row.get("student_eos_hits") or [])
                    if len(ctx.round_student_rollouts) < 1 or not ctx.round_student_rollouts[0].strip():
                        raise ValueError("Missing fixed student trajectory")
                ctx.phase = "need_update"
        else:
            ctx.phase = "need_teacher"
    else:
        ctx.phase = "need_student"


def _commit_slot_checkpoint(ctx: _SlotContext, device: torch.device) -> None:
    idx = ctx.last_completed_round
    ckpt_path = ctx.ckpt_dir / f"round_{idx:03d}.pt"
    files: dict[str, Any] = {
        "rng_state.pt": {
            "round": idx,
            "global_rng": ctx.repro_rng,
            "torch": ctx.torch_rng,
            "cuda": ctx.cuda_rng,
        }
    }
    if ctx.parametric and ctx.param_dict is not None and ctx.optimizer is not None and ctx.scheduler is not None:
        files[ckpt_path.name] = {
            "lora_state_dict": param_dict_to_state_dict(ctx.param_dict),
            "metadata": {
                "round": idx,
                "backbone": ctx.spec.backbone,
                "method": ctx.spec.method,
                "seed": ctx.spec.seed,
            },
        }
        files["optimizer_state.pt"] = checkpoint.cpu(
            {
                "optimizer": ctx.optimizer.state_dict(),
                "scheduler": ctx.scheduler.state_dict(),
                "round": idx,
            }
        )
    resume_payload = {
        "last_completed_round": idx,
        "run_fingerprint": ctx.identity,
        "actual_steps": ctx.actual_steps,
        "previous_probe": ctx.compiler.previous_probe if ctx.compiler else {},
        "external_api_calls": ctx.sim_client.external_api_calls,
        "cache_hits": ctx.sim_client.cache_hits,
        "parse_failures": ctx.sim_client.parse_failures,
        "current_rubric": ctx.current_rubric,
        "confidence_weight": ctx.confidence_weight,
        "pool": ctx.pool,
        "hypotheses": ctx.hypotheses,
        "open_loop_comments": ctx.open_loop_comments,
        "compile_history": ctx.compile_history,
        "nan_count": ctx.nan_count,
        "empty_count": ctx.empty_count,
        "think_leaks": ctx.think_leaks,
        "python_rng_state": _encode_py_rng_state(ctx.rng.getstate()),
        "anchor_rng_state": _encode_py_rng_state(ctx.anchor_rng.getstate()),
        "memory": ctx.memory.to_dict(),
        "ckpt_path": str(ckpt_path),
    }
    if ctx.dynamic_mode:
        resume_payload["student_cache"] = {
            str(k): v for k, v in ctx.student_cache.items() if int(k) <= idx
        }
        resume_payload["student_gen_seq"] = ctx.committed_gen_seq
        resume_payload["used_gen_ids"] = sorted(ctx.used_gen_ids)
        resume_payload["dynamic_stats"] = dict(ctx.committed_dynamic_stats)
    checkpoint.commit(ctx.ckpt_dir, resume_payload, files)
    ctx.last_saved_round = idx


def _finalize_slot_summary(ctx: _SlotContext) -> dict[str, Any]:
    final_ckpt = ctx.ckpt_dir / f"round_{ctx.last_completed_round:03d}.pt"
    summary: dict[str, Any] = {
        "attention_policy": ctx.spec.attention_policy,
        "semantic_guard": ctx.spec.semantic_guard,
        "backbone": ctx.spec.backbone,
        "model_family": ctx.model_family,
        "dataset": ctx.spec.dataset,
        "user_id": ctx.chosen_user,
        "method": ctx.spec.method,
        "memory_backend": ctx.spec.memory_backend,
        "seed": ctx.spec.seed,
        "rounds_completed": ctx.last_completed_round,
        "planned_optimizer_steps": ctx.last_completed_round * ctx.spec.steps_per_round if ctx.parametric else 0,
        "total_optimizer_steps": ctx.actual_steps,
        "scheduler_steps": ctx.scheduler.last_epoch if ctx.scheduler else 0,
        "skipped_optimizer_steps": (ctx.last_completed_round * ctx.spec.steps_per_round - ctx.actual_steps) if ctx.parametric else 0,
        "run_fingerprint": ctx.identity,
        "uses_memory_prompt": uses_memory_prompt(ctx.spec.method),
        "final_rubric": ctx.current_rubric,
        "reused_from": str(ctx.reused_dir) if ctx.reused_dir is not None else None,
        "nan_count": ctx.nan_count,
        "empty_response_count": ctx.empty_count,
        "think_leak_count": ctx.think_leaks,
        "external_api_calls": ctx.sim_client.external_api_calls,
        "cache_hits": ctx.sim_client.cache_hits,
        "checkpoint_path": str(final_ckpt) if ctx.parametric else None,
        "elapsed_sec": round(time.time() - ctx.started_at, 2),
        "sim_parse_failures": ctx.sim_client.parse_failures,
        "config": asdict(ctx.spec),
    }
    if ctx.v4 and ctx.parametric:
        with (ctx.out_dir / "step_metrics.jsonl").open(encoding="utf-8") as fh:
            updates = [r for r in map(json.loads, fh) if r["updated"]]
        if len(updates) != ctx.actual_steps or summary["scheduler_steps"] != ctx.actual_steps:
            raise ValueError("Optimization counters disagree")
        for key, name in (
            ("loss_distill", "distill_loss"),
            ("loss_kl", "kl_loss"),
            ("loss_anchor", "anchor_loss"),
            ("gradient_norm", "gradient_norm"),
        ):
            summary["mean_" + name] = sum(r[key] for r in updates) / max(1, ctx.actual_steps)
    if ctx.dynamic_mode:
        summary["dynamic_student_mode"] = ctx.dynamic_mode
        summary["student_gen_stats"] = dict(ctx.committed_dynamic_stats)
    (ctx.out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[resident_engine] Done {ctx.spec.unit_id}: rounds={ctx.last_completed_round}, "
        f"nan={ctx.nan_count}, leaks={ctx.think_leaks}, elapsed={summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


def _run_api_request(ctx: _SlotContext) -> dict[str, Any]:
    """Execute simulated-user API call (with optional realistic offline latency) in worker thread."""
    if ctx.spec.simulated_api_delay_sec > 0:
        time.sleep(float(ctx.spec.simulated_api_delay_sec))
    item = ctx.round_item
    if ctx.spec.method == "online_dpo":
        attr = item["user_pref"] if ctx.is_prelude else item["attribute"]
        r0 = ctx.round_student_rollouts[0] if len(ctx.round_student_rollouts) > 0 else ""
        r1 = ctx.round_student_rollouts[1] if len(ctx.round_student_rollouts) > 1 else r0
        h0 = ctx.round_student_eos_hits[0] if len(ctx.round_student_eos_hits) > 0 else None
        h1 = ctx.round_student_eos_hits[1] if len(ctx.round_student_eos_hits) > 1 else h0
        label = ctx.sim_client.simulate_ab_choice(ctx.round_query, r0, r1, attr)
        return {"kind": "ab", "label": label, "r0": r0, "r1": r1, "h0": h0, "h1": h1}
    if ctx.is_prelude:
        ed = ctx.sim_client.simulate_prelude_edit(
            item["task_kind"], item["article"], ctx.round_primary_resp, item["user_pref"]
        )
        return {"kind": "prelude_edit", "ed": ed}
    critique = ctx.sim_client.simulate_helpsteer_critique(
        ctx.round_query, ctx.round_primary_resp, item["attribute"]
    )
    return {"kind": "critique", "critique": critique}


def _apply_api_result(ctx: _SlotContext, res: dict[str, Any]) -> None:
    kind = res["kind"]
    if kind == "ab":
        ctx.round_label = int(res["label"])
        r0, r1 = res["r0"], res["r1"]
        h0, h1 = res.get("h0"), res.get("h1")
        ctx.round_win_text, ctx.round_lose_text = (r0, r1) if ctx.round_label == 0 else (r1, r0)
        ctx.round_win_eos_hit, ctx.round_lose_eos_hit = (h0, h1) if ctx.round_label == 0 else (h1, h0)
        ctx.phase = "need_update"
        return
    if kind == "prelude_edit":
        ed = res["ed"]
        ctx.round_edit_dict = ed
        if not ed["accepted"]:
            ctx.round_edit_cost = normalized_edit_cost(ctx.round_primary_resp, ed["edited"])
            ctx.round_pos_text = ed["edited"]
            ctx.round_neg_text = ctx.round_primary_resp
        elif ctx.spec.method == "mirror":
            ctx.round_pos_text = ctx.round_primary_resp
        ctx.round_feedback = (
            f"User revised the draft to match preferred style: {ed['edited'][:240]}"
            if not ed["accepted"]
            else "Accepted."
        )
    else:
        ctx.round_feedback = str(res["critique"])

    if ctx.spec.method == "mirror" and ctx.reused_dir is None:
        # Independent online MIRROR has no preference memory:
        # - PRELUDE uses the simulated user's edit directly as reference solution (pos_text).
        # - HelpSteer2 uses the local frozen base model to produce a critique-revised reference solution.
        ctx.phase = "need_update" if ctx.is_prelude else "need_teacher"
    elif ctx.spec.method in (
        "pref_sdpo",
        "online_icl",
        "teacher_sft",
        "teacher_only_jsd",
        "gkd_style",
        "hyp_reflect",
        "grasp_rtv",
        "mirror",
    ):
        ctx.phase = "need_ingest"
    else:
        ctx.phase = "need_update"


def _evaluate_resident_batch(
    eval_specs: Sequence[UnitSpec],
    *,
    model,
    tokenizer,
    model_family: str,
    device: torch.device,
    eval_mode: str,
    eval_batch_size: int,
    rm_batch_size: int,
    armorm_path: str,
    shared_judge=None,
) -> dict[str, dict[str, Any]]:
    """Run batched generation and optional ArmoRM scoring inside the resident GPU session."""
    require_gpu_guard(device, locked=True)
    results: dict[str, dict[str, Any]] = {}
    if eval_mode == "none" or not eval_specs:
        return results

    pending_gen: list[tuple[UnitSpec, dict[str, Any]]] = []
    pending_score: list[tuple[UnitSpec, dict[str, Any]]] = []

    for spec in eval_specs:
        if spec.eval_limit < 0:
            continue
        run_dir = Path(spec.output_dir)
        summary_path = run_dir / "train_summary.json"
        if not summary_path.is_file():
            continue
        train_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        eval_summary_path = run_dir / "eval_summary.json"
        eval_gen_path = run_dir / "eval_generations.jsonl"
        eval_meta_path = run_dir / "eval_gen_meta.json"
        if eval_mode == "gen_only":
            if eval_gen_path.is_file() and eval_meta_path.is_file():
                continue
        elif eval_summary_path.is_file():
            continue

        if not (eval_gen_path.is_file() and eval_meta_path.is_file()):
            pending_gen.append((spec, train_summary))
        pending_score.append((spec, train_summary))

    # 1) Batched generation sharing the resident backbone (use isolated scratch LoRA params)
    scratch_lora = create_lora_parameter_dict(model)
    bind_lora_parameters(model, scratch_lora)
    hs2_items_cache: dict[tuple[str, int, str | None], list[dict[str, Any]]] = {}
    for spec, train_summary in pending_gen:
        boundary()
        run_dir = Path(spec.output_dir)
        progress(phase="eval_generate", output=str(run_dir))
        shared_items = None
        if spec.dataset in HELPSTEER2_DATASETS:
            key = (spec.dataset, spec.seed, spec.dev_manifest)
            if key not in hs2_items_cache:
                if spec.dev_manifest:
                    from pref_sdpo.v4_audit import load_dev

                    hs2_items_cache[key] = load_dev(spec.dev_manifest, spec.dataset)
                else:
                    hs2_items_cache[key] = load_helpsteer2_split(spec.dataset, spec.seed)["test"]
            shared_items = hs2_items_cache[key]

        args = ev.parse_args(
            [
                "--run_dir",
                str(run_dir),
                "--max_eval_samples",
                str(spec.eval_limit),
                "--max_new_tokens",
                str(spec.max_new_tokens),
                "--eval_batch_size",
                str(eval_batch_size),
                "--rm_batch_size",
                str(rm_batch_size),
            ]
            + (["--dev_manifest", str(spec.dev_manifest)] if spec.dev_manifest else [])
        )
        identity = {
            "backbone": spec.backbone,
            "dataset": spec.dataset,
            "method": spec.method,
            "seed": spec.seed,
        }
        if is_parametric_method(spec.method):
            try:
                _, gen_meta = ev._generate_and_save(
                    args,
                    run_dir,
                    train_summary,
                    shared_model=(tokenizer, model, model_family),
                    shared_items=shared_items,
                    **identity,
                )
            finally:
                unmerge_lora(model)
        else:
            with disable_lora(model):
                _, gen_meta = ev._generate_and_save(
                    args,
                    run_dir,
                    train_summary,
                    shared_model=(tokenizer, model, model_family),
                    shared_items=shared_items,
                    **identity,
                )
        results[spec.unit_id] = gen_meta

    if eval_mode == "gen_only":
        return results

    # 2) Resident ArmoRM scoring for HS2 units
    hs2_to_score = [(s, t) for s, t in pending_score if s.dataset in HELPSTEER2_DATASETS]
    if hs2_to_score:
        owns_judge = shared_judge is None
        judge = shared_judge
        if owns_judge:
            first_spec = hs2_to_score[0][0]
            judge = ev.PersonalizationRMEvaluator(
                attribute=first_spec.dataset[4:],
                device=str(device),
                rm_batch_size=rm_batch_size,
                model_path=staged_weights(armorm_path),
            )
        try:
            for spec, _ in hs2_to_score:
                boundary()
                run_dir = Path(spec.output_dir)
                progress(phase="eval_score", output=str(run_dir))
                judge.attribute = spec.dataset[4:]
                args = ev.parse_args(
                    [
                        "--run_dir",
                        str(run_dir),
                        "--score_only",
                        "--device",
                        str(device),
                        "--rm_batch_size",
                        str(rm_batch_size),
                    ]
                )
                results[spec.unit_id] = ev.evaluate_run(args, shared_judge=judge)
        finally:
            if owns_judge:
                del judge
                gc.collect()

    return results


def run_resident_queue(
    units: Sequence[UnitSpec],
    cfg: EngineConfig,
    *,
    shared_model: tuple[Any, Any, str] | None = None,
    shared_embedder: LocalTextEmbedder | None = None,
    anchor_pool_override: Sequence[str] | None = None,
    max_wall_sec: float | None = None,
    phase_log_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all training & evaluation UnitSpecs inside a single resident GPU session."""
    device = torch.device(cfg.device)
    require_gpu_guard(cfg.device, backbone=cfg.backbone, dataset=units[0].dataset if units else None)

    trainable_units: list[UnitSpec] = []
    fast_eval_units: list[UnitSpec] = []
    done_units: set[str] = set()
    summaries: dict[str, dict[str, Any]] = {}

    for spec in units:
        if _is_unit_train_done(spec):
            done_units.add(spec.unit_id)
            summaries[spec.unit_id] = json.loads(
                (Path(spec.output_dir) / "train_summary.json").read_text(encoding="utf-8")
            )
            fast_eval_units.append(spec)
        elif spec.method == "base":
            summaries[spec.unit_id] = _init_fast_unit(spec)
            done_units.add(spec.unit_id)
            fast_eval_units.append(spec)
        else:
            trainable_units.append(spec)

    # Pure fast-path queue (only base/already-trained units) still needs GPU if eval_mode != "none"
    need_gpu_work = bool(trainable_units) or (cfg.eval_mode != "none" and bool(fast_eval_units))
    if not need_gpu_work:
        return summaries

    started_wall = time.monotonic()
    with GpuSlot(cfg.device) as gpu_slot:
        require_gpu_guard(cfg.device, locked=True, backbone=cfg.backbone)
        if shared_model is not None:
            tokenizer, model, model_family = shared_model
        else:
            weight_path = staged_weights(cfg.backbone)
            tokenizer, model, model_family = load_backbone(
                weight_path, device=cfg.device, dtype=cfg.dtype
            )
            first_lora = trainable_units[0] if trainable_units else units[0]
            if getattr(first_lora, "schedule_id", ""):
                repro.seed(first_lora.seed)
                torch.manual_seed(first_lora.seed)
                torch.cuda.manual_seed_all(first_lora.seed)
            inject_lora(
                model,
                r=first_lora.lora_r,
                alpha=first_lora.lora_alpha,
                dropout=first_lora.lora_dropout,
            )
            if cfg.gradient_checkpointing:
                _enable_gradient_checkpointing(model)

        embedder = shared_embedder
        if embedder is None and (
            cfg.preload_embedder
            or any(
                u.method in ("pref_sdpo", "online_icl", "teacher_sft") and not u.reuse_profile_from
                for u in trainable_units
            )
        ):
            embedder = LocalTextEmbedder(staged_weights(cfg.embedder_path), device=cfg.device)

        # Load ArmoRM only during evaluation flushes so it never co-resides with autograd graphs
        shared_judge = None

        # Warm anchor cache once at startup with batch_size=64
        anchor_cache_file = (
            Path(cfg.anchor_cache_dir) / f"{cfg.backbone}_max96.jsonl"
            if cfg.anchor_cache_dir
            else None
        )
        anchor_cache = AnchorResponseCache(
            anchor_cache_file,
            backbone=cfg.backbone,
            model_family=model_family,
            max_new_tokens=96,
        )
        if any(is_parametric_method(u.method) and u.beta_anc > 0 for u in trainable_units):
            warm_pool = list(anchor_pool_override) if anchor_pool_override is not None else load_anchor_pool()
            if warm_pool:
                anchor_cache.warm_queries(
                    model,
                    tokenizer,
                    warm_pool[: max(1, int(cfg.anchor_warm_count))],
                    device=device,
                    batch_size=cfg.anchor_warm_batch_size,
                )

        pending: list[UnitSpec] = list(trainable_units)
        active_slots: list[_SlotContext] = []
        api_futures: dict[Future, _SlotContext] = {}
        eval_queue: list[UnitSpec] = list(fast_eval_units)
        completed_since_eval = 0
        seen_tags: set[str] = set()
        phase_log = Path(phase_log_path) if phase_log_path else None

        def _log_phase(event: str, tag: str, unit_id: str) -> None:
            if phase_log is None or not tag:
                return
            phase_log.parent.mkdir(parents=True, exist_ok=True)
            with phase_log.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {"timestamp": time.time(), "event": event, "tag": tag, "unit_id": unit_id},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        def _admit_slots() -> None:
            while len(active_slots) < max(1, int(cfg.num_slots)) and pending:
                boundary()
                admitted = False
                for i, spec in enumerate(pending):
                    if set(spec.needs) - done_units:
                        continue
                    pending.pop(i)
                    if spec.tag and spec.tag not in seen_tags:
                        seen_tags.add(spec.tag)
                        _log_phase("start", spec.tag, spec.unit_id)
                    if spec.method == "online_icl" and spec.reuse_profile_from:
                        summaries[spec.unit_id] = _init_fast_unit(spec)
                        done_units.add(spec.unit_id)
                        eval_queue.append(spec)
                        admitted = True
                        break
                    ctx = _open_slot_context(
                        spec,
                        model=model,
                        tokenizer=tokenizer,
                        model_family=model_family,
                        device=device,
                        resume_flag=cfg.resume,
                    )
                    if ctx.phase == "done":
                        summaries[spec.unit_id] = _finalize_slot_summary(ctx)
                        done_units.add(spec.unit_id)
                        eval_queue.append(spec)
                    else:
                        active_slots.append(ctx)
                    admitted = True
                    break
                if not admitted:
                    break

        with ThreadPoolExecutor(max_workers=max(1, int(cfg.num_slots))) as api_pool:
            _admit_slots()
            if any(getattr(u, "diagnostic_arm", "") for u in units):
                from pref_sdpo.m1e import diagnose_slots
                return diagnose_slots(active_slots, model, tokenizer, device)
            while active_slots or api_futures or pending:
                boundary()
                if max_wall_sec is not None and time.monotonic() - started_wall >= max_wall_sec:
                    break

                # 1) Harvest finished async API calls without blocking
                done_futs = [f for f in list(api_futures) if f.done()]
                for fut in done_futs:
                    ctx = api_futures.pop(fut)
                    res = fut.result()
                    _apply_api_result(ctx, res)

                # 2) Batched student rollout generation (multi-LoRA bmm, 2-wave overlap on delayed APIs)
                stu_slots = [c for c in active_slots if c.phase == "need_student"]
                wave_cap = max(1, (int(cfg.num_slots) + 1) // 2)
                if len(stu_slots) > wave_cap and any(
                    not c.spec.offline_mock_sim or c.spec.simulated_api_delay_sec > 0
                    for c in stu_slots
                ):
                    stu_slots = stu_slots[:wave_cap]
                if stu_slots:
                    greedy_slots = [c for c in stu_slots if c.spec.method != "online_dpo"]
                    dpo_slots = [c for c in stu_slots if c.spec.method == "online_dpo"]

                    if greedy_slots:
                        prompts = [
                            _build_chat_prompt(tokenizer, c.model_family, DEFAULT_SYSTEM_PROMPT, c.round_stu_input)
                            for c in greedy_slots
                        ]
                        adapters = [c.param_dict for c in greedy_slots]
                        max_tok = max(c.spec.max_new_tokens for c in greedy_slots)
                        with batch_lora_adapters(model, adapters):
                            texts, leaks, metas = _batch_generate_prompts(
                                model, tokenizer, model_family, prompts,
                                max_new_tokens=max_tok, device=device, do_sample=False,
                                return_meta=True,
                            )
                        for c, txt, lk, mt in zip(greedy_slots, texts, leaks, metas):
                            c.think_leaks += lk
                            c.round_student_rollouts = [txt]
                            c.round_student_eos_hits = [bool(mt["eos_hit"])]
                            c.round_primary_resp = txt
                            if not txt.strip():
                                c.empty_count += 1
                            c.phase = "waiting_api"
                            api_futures[api_pool.submit(_run_api_request, c)] = c

                    if dpo_slots:
                        prompts_dpo: list[str] = []
                        adapters_dpo: list[dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]]] = []
                        for c in dpo_slots:
                            p = _build_chat_prompt(tokenizer, c.model_family, DEFAULT_SYSTEM_PROMPT, c.round_stu_input)
                            prompts_dpo.extend((p, p))
                            adapters_dpo.extend((c.param_dict, c.param_dict))
                        max_tok = max(c.spec.max_new_tokens for c in dpo_slots)
                        with batch_lora_adapters(model, adapters_dpo):
                            texts, leaks, metas = _batch_generate_prompts(
                                model, tokenizer, model_family, prompts_dpo,
                                max_new_tokens=max_tok, device=device, do_sample=True,
                                temperature=0.7, top_p=0.9, return_meta=True,
                            )
                        for idx_c, c in enumerate(dpo_slots):
                            r0 = texts[2 * idx_c]
                            r1 = texts[2 * idx_c + 1]
                            h0 = bool(metas[2 * idx_c]["eos_hit"])
                            h1 = bool(metas[2 * idx_c + 1]["eos_hit"])
                            c.think_leaks += leaks[2 * idx_c] + leaks[2 * idx_c + 1]
                            c.round_student_rollouts = [r0, r1]
                            c.round_student_eos_hits = [h0, h1]
                            c.round_primary_resp = r0
                            if not r0.strip():
                                c.empty_count += 1
                            c.phase = "waiting_api"
                            api_futures[api_pool.submit(_run_api_request, c)] = c

                # 3) Batched frozen extraction + memory ingest + compile
                ingest_slots = [c for c in active_slots if c.phase == "need_ingest"]
                if ingest_slots:
                    extract_jobs: list[tuple[_SlotContext, str, str, str, str, str]] = []
                    for c in ingest_slots:
                        if c.spec.method in ("pref_sdpo", "online_icl", "teacher_sft"):
                            if c.is_prelude:
                                ed = c.round_edit_dict or {}
                                orig = c.round_primary_resp
                                edited = str(ed.get("edited", ""))
                                if not ed.get("accepted", False) and normalized_edit_cost(orig, edited) > 5.0:
                                    u_p = EDIT_EXTRACT_USER.format(original=orig[:700], edited=edited[:700])
                                    p = _build_chat_prompt(tokenizer, c.model_family, EDIT_EXTRACT_SYSTEM, u_p)
                                    extract_jobs.append((c, p, "edit_pair", orig, edited, ""))
                            else:
                                fb = c.round_feedback.strip()
                                if fb:
                                    u_p = CRITIQUE_EXTRACT_USER.format(comment=fb)
                                    p = _build_chat_prompt(tokenizer, c.model_family, CRITIQUE_EXTRACT_SYSTEM, u_p)
                                    orig_txt = c.round_primary_resp if c.spec.evidence_guard else ""
                                    extract_jobs.append((c, p, "critique", orig_txt, "", fb))

                    if extract_jobs:
                        prompts = [j[1] for j in extract_jobs]
                        with disable_lora(model):
                            raws, _ = _batch_generate_prompts(
                                model, tokenizer, model_family, prompts, max_new_tokens=72, device=device
                            )
                        for (c, _, fb_type, orig, edited, comment), raw in zip(extract_jobs, raws):
                            fallback = "" if fb_type == "edit_pair" else comment
                            raw_pairs = _parse_rule_evidence_lines(raw, fallback)
                            if raw_pairs:
                                src_blob = "\n".join(x for x in (c.round_query, orig, edited) if x)
                                src_names = _extract_source_proper_names(src_blob)
                                clean_pairs: list[tuple[str, str]] = []
                                for r_txt, ev_txt in raw_pairs:
                                    r_c = strip_source_proper_names(r_txt, src_blob)
                                    ev_c = strip_source_proper_names(ev_txt, src_blob)
                                    if len(r_c) < 10:
                                        continue
                                    if any(
                                        re.search(
                                            rf"\b{re.escape(n)}\b",
                                            f"{r_c} {ev_c}",
                                            0 if n.isupper() else re.IGNORECASE,
                                        )
                                        for n in src_names
                                    ):
                                        continue
                                    clean_pairs.append((r_c, ev_c))
                                raw_pairs = clean_pairs
                            c.round_extracted_pairs = raw_pairs

                    for c in ingest_slots:
                        if c.spec.method in ("pref_sdpo", "online_icl", "teacher_sft"):
                            ext_fn = (
                                (lambda *_, pairs=c.round_extracted_pairs: pairs)
                                if c.round_extracted_pairs is not None
                                else None
                            )
                            if c.is_prelude:
                                c.round_obs_event = c.memory.ingest_feedback(
                                    c.round_idx,
                                    c.round_query,
                                    {
                                        "original": c.round_primary_resp,
                                        "edited": (c.round_edit_dict or {}).get("edited", ""),
                                        "accepted": bool((c.round_edit_dict or {}).get("accepted", True)),
                                    },
                                    feedback_type="edit_pair",
                                    model=model,
                                    tokenizer=tokenizer,
                                    model_family=c.model_family,
                                    embedder=embedder,
                                    extractor_fn=ext_fn,
                                )
                            else:
                                c.round_obs_event = c.memory.ingest_feedback(
                                    c.round_idx,
                                    c.round_query,
                                    c.round_feedback,
                                    feedback_type="critique",
                                    student_answer=c.round_primary_resp,
                                    model=model,
                                    tokenizer=tokenizer,
                                    model_family=c.model_family,
                                    embedder=embedder,
                                    extractor_fn=ext_fn,
                                )
                            if c.v4 and c.round_obs_event is not None:
                                append_record(
                                    c.out_dir / "evidence_audit.jsonl",
                                    {
                                        "round": c.round_idx,
                                        "candidates": c.round_obs_event.get("evidence_audit", []),
                                        "promoted": c.round_obs_event.get("promoted", []),
                                    },
                                )
                                if c.compiler and c.round_obs_event.get("shift_detected"):
                                    c.compiler.previous_probe = {}

                            if c.compiler is not None and _should_compile_round(
                                c.round_idx, len(c.train_items), c.memory, c.round_obs_event
                            ):
                                tmp_rec = {
                                    "round": c.round_idx,
                                    "query": c.round_query,
                                    "student_rollouts": c.round_student_rollouts,
                                    "pos_text": c.round_pos_text,
                                    "neg_text": c.round_neg_text,
                                    "critique_comment": c.round_feedback,
                                }
                                bind_lora_parameters(model, c.param_dict)
                                comp_res = c.compiler.compile(
                                    model,
                                    tokenizer,
                                    embedder,
                                    c.memory,
                                    c.pool + [tmp_rec],
                                    model_family=c.model_family,
                                )
                                c.current_rubric = comp_res.rubric_text
                                c.confidence_weight = comp_res.confidence_weight
                                c.memory.current_rubric = c.current_rubric
                                c.memory.ltm_dirty = False
                                c.memory.pending_count = 0
                                c_rec = {
                                    "round": c.round_idx,
                                    "rubric": c.current_rubric,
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
                                    "gate_audit": c.compiler.last_gate,
                                }
                                c.compile_history.append(c_rec)
                                with (c.out_dir / "compile_history.jsonl").open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps(c_rec, ensure_ascii=False) + "\n")

                        elif c.spec.method == "hyp_reflect":
                            with disable_lora(model):
                                c.hypotheses, c.current_rubric = update_hyp_reflect_memory(
                                    c.hypotheses,
                                    c.round_feedback,
                                    c.round_idx,
                                    model=model,
                                    tokenizer=tokenizer,
                                    model_family=c.model_family,
                                )
                        elif c.spec.method == "grasp_rtv":
                            if c.round_feedback:
                                c.open_loop_comments.append(c.round_feedback)
                            freeze_r = _consolidation_freeze_round(len(c.train_items))
                            grasp_milestones = (
                                {min(3, len(c.train_items)), len(c.train_items)}
                                if len(c.train_items) <= 10
                                else {3, 8, 16, 28, freeze_r}
                            )
                            if c.round_idx in grasp_milestones or (
                                not c.current_rubric.strip() and 3 <= c.round_idx <= freeze_r
                            ):
                                with disable_lora(model):
                                    c.current_rubric = open_loop_summarize(
                                        c.open_loop_comments,
                                        model=model,
                                        tokenizer=tokenizer,
                                        model_family=c.model_family,
                                    )

                        if c.spec.method in (
                            "pref_sdpo",
                            "teacher_sft",
                            "teacher_only_jsd",
                            "gkd_style",
                            "hyp_reflect",
                            "grasp_rtv",
                            "mirror",
                        ) and (
                            c.current_rubric.strip() or c.reused_schedule is not None
                        ):
                            c.phase = "need_teacher"
                        else:
                            c.phase = "need_update"

                # 4) Batched frozen teacher rollout generation + batched GRASP-RTV filter
                tea_slots = [c for c in active_slots if c.phase == "need_teacher"]
                if tea_slots:
                    t_prompts: list[str] = []
                    for c in tea_slots:
                        if c.spec.method == "mirror" and c.reused_dir is None:
                            rev_user = MIRROR_REVISION_USER_TEMPLATE.format(
                                query=c.round_query[:400],
                                response=c.round_primary_resp[:800],
                                feedback=c.round_feedback[:300],
                            )
                            t_prompts.append(
                                _build_chat_prompt(
                                    tokenizer, c.model_family, MIRROR_REVISION_SYSTEM_PROMPT, rev_user
                                )
                            )
                        else:
                            t_prompts.append(
                                _build_chat_prompt(
                                    tokenizer,
                                    c.model_family,
                                    DEFAULT_SYSTEM_PROMPT,
                                    teacher_user(c.round_query, guideline=c.current_rubric)
                                    if c.current_rubric.strip()
                                    else c.round_query,
                                )
                            )
                    max_tok = max(c.spec.max_new_tokens for c in tea_slots)
                    with disable_lora(model):
                        t_texts, t_leaks, t_metas = _batch_generate_prompts(
                            model, tokenizer, model_family, t_prompts,
                            max_new_tokens=max_tok, device=device, do_sample=False,
                            return_meta=True,
                        )
                    rtv_jobs: list[tuple[_SlotContext, str, int]] = []
                    for c, txt, lk, t_mt in zip(tea_slots, t_texts, t_leaks, t_metas):
                        c.think_leaks += lk
                        c.round_teacher_rollouts = [txt]
                        c.round_teacher_eos_hits = [bool(t_mt["eos_hit"])]
                        if c.spec.method == "mirror" and c.reused_dir is None:
                            c.round_pos_text = txt
                        if c.spec.method == "teacher_sft" and c.reused_dir is not None and not txt.strip():
                            c.empty_count += 1
                        if c.spec.method == "grasp_rtv":
                            if txt.strip() and c.current_rubric.strip():
                                aspects = [
                                    re.sub(r"^\s*[-*•\d.)]+\s*", "", ln).strip()
                                    for ln in c.current_rubric.splitlines()
                                    if ln.strip()
                                ][:4]
                                rubric_block = (
                                    "\n".join(f"{i}. {a}" for i, a in enumerate(aspects, start=1))
                                    if aspects
                                    else c.current_rubric
                                )
                                n_asp = max(len(aspects), 1)
                                rtv_user = (
                                    f"Guidelines ({n_asp} items):\n{rubric_block}\n\n"
                                    f"Candidate response:\n{txt[:1200]}\n\n"
                                    f"Score how many of the guidelines are clearly satisfied in the exact format: "
                                    f"SCORE: <satisfied>/{n_asp}"
                                )
                                rtv_p = _build_chat_prompt(
                                    tokenizer,
                                    c.model_family,
                                    "You are a strict rubric validator. Check whether the candidate response satisfies the user preference guidelines.",
                                    rtv_user,
                                )
                                rtv_jobs.append((c, rtv_p, n_asp))
                            else:
                                c.round_rtv_passed = False
                        c.phase = "need_update"

                    if rtv_jobs:
                        with disable_lora(model):
                            verdicts, _ = _batch_generate_prompts(
                                model,
                                tokenizer,
                                model_family,
                                [j[1] for j in rtv_jobs],
                                max_new_tokens=32,
                                device=device,
                                do_sample=False,
                            )
                        for (c, _, _), verdict in zip(rtv_jobs, verdicts):
                            m = re.search(r"SCORE\s*:\s*(\d+)\s*/\s*(\d+)", verdict, re.IGNORECASE)
                            if m:
                                num, den = int(m.group(1)), max(int(m.group(2)), 1)
                                c.round_rtv_passed = (num / den) >= 0.75
                            else:
                                low_v = verdict.strip().lower()
                                if re.search(r"\b(pass|yes)\b", low_v) and not re.search(r"\b(fail|no)\b", low_v):
                                    c.round_rtv_passed = True
                                elif re.search(r"\b(fail|no)\b", low_v) and not re.search(r"\b(pass|yes)\b", low_v):
                                    c.round_rtv_passed = False
                                else:
                                    c.round_rtv_passed = grasp_rtv_filter(
                                        c.round_teacher_rollouts[0], c.current_rubric
                                    )

                # 4b) Batched dynamic student generation + step-by-step update (M1d: OnlineCached / OnlineFresh)
                dyn_slots = [c for c in active_slots if c.phase == "need_dynamic_step"]
                if dyn_slots:
                    # 1) Sample deterministic replay batches using each slot's training RNG BEFORE generation
                    for c in dyn_slots:
                        if c.dynamic_batch is None:
                            hist = c.rng.sample(c.pool, min(c.spec.replay_k, len(c.pool))) if c.pool else []
                            c.dynamic_batch = [c.dynamic_sample_record] + hist

                    # 2) Collect all generation requests across all ready slots for this optimizer step
                    gen_reqs: list[tuple[_SlotContext, str, int, int, int, str]] = []
                    for c in dyn_slots:
                        v = (c.round_idx - 1) * c.spec.steps_per_round + c.dynamic_attempt
                        if v != c.actual_steps:
                            raise RuntimeError(
                                f"Model version mismatch in {c.spec.unit_id}: expected {v}, got {c.actual_steps}"
                            )
                        if c.dynamic_mode == "online_cached":
                            if c.dynamic_attempt == 0:
                                if str(c.round_idx) in c.student_cache:
                                    raise RuntimeError(
                                        f"Duplicate F cache entry for {c.spec.unit_id} round={c.round_idx}"
                                    )
                                prompt_s = _build_chat_prompt(
                                    tokenizer, c.model_family, DEFAULT_SYSTEM_PROMPT, c.round_query
                                )
                                gen_reqs.append((c, "cache_current", c.round_idx, 0, v, prompt_s))
                            for b_item in c.dynamic_batch:
                                sr = int(b_item["round"])
                                if sr != c.round_idx and str(sr) not in c.student_cache:
                                    raise RuntimeError(
                                        f"Missing F student cache for {c.spec.unit_id} source_round={sr}"
                                    )
                        else:
                            for slot_i, b_item in enumerate(c.dynamic_batch):
                                prompt_s = _build_chat_prompt(
                                    tokenizer, c.model_family, DEFAULT_SYSTEM_PROMPT, b_item["query"]
                                )
                                gen_reqs.append((c, "fresh_item", int(b_item["round"]), slot_i, v, prompt_s))

                    fresh_map: dict[tuple[str, int], dict[str, Any]] = {}
                    if gen_reqs:
                        gen_t0 = time.monotonic()
                        g_texts, g_leaks, g_metas = _batched_gen_dynamic(
                            model,
                            tokenizer,
                            model_family,
                            [(r[5], r[0].param_dict) for r in gen_reqs],
                            max_new_tokens=max(r[0].spec.max_new_tokens for r in gen_reqs),
                            device=device,
                            max_batch_seqs=20,
                        )
                        gen_dt = time.monotonic() - gen_t0
                        per_req_dt = gen_dt / max(1, len(gen_reqs))
                        seen_gen_slots: set[str] = set()
                        for (c, kind, src_round, slot_i, v, _), txt, lk, mt in zip(
                            gen_reqs, g_texts, g_leaks, g_metas
                        ):
                            if lk:
                                c.think_leaks += lk
                                raise ValueError(
                                    f"Student thinking leak in {c.spec.unit_id} R{c.round_idx} a{c.dynamic_attempt}"
                                )
                            if not txt.strip():
                                c.empty_count += 1
                                raise ValueError(
                                    f"Empty dynamic student response in {c.spec.unit_id} "
                                    f"R{c.round_idx} a{c.dynamic_attempt} slot={slot_i}"
                                )
                            c.student_gen_seq += 1
                            gid = f"{c.spec.fixed_arm}_{c.spec.dataset}_s{c.spec.seed}_g{c.student_gen_seq:05d}"
                            rec = {
                                "gen_id": gid,
                                "unit_id": c.spec.unit_id,
                                "round": c.round_idx,
                                "attempt": c.dynamic_attempt,
                                "source_round": src_round,
                                "gen_version": v,
                                "text": txt,
                                "token_count": int(mt["token_count"]),
                                "eos_hit": bool(mt["eos_hit"]),
                                "response_hash": _text_sha256(txt),
                            }
                            c.dynamic_stats["student_gen_count"] += 1
                            c.dynamic_stats["student_gen_tokens"] += int(mt["token_count"])
                            c.dynamic_stats["student_gen_wall_sec"] += per_req_dt
                            if c.spec.unit_id not in seen_gen_slots:
                                seen_gen_slots.add(c.spec.unit_id)
                                c.dynamic_stats["shared_gen_batches"] += 1
                            c.dynamic_pending_gens.append(rec)
                            if kind == "cache_current":
                                c.student_cache[str(src_round)] = rec
                            else:
                                fresh_map[(c.spec.unit_id, slot_i)] = rec

                    # 3) Run exactly one optimizer step per ready slot on temporary batch copies
                    for c in list(dyn_slots):
                        v = (c.round_idx - 1) * c.spec.steps_per_round + c.dynamic_attempt
                        opt_step = v + 1
                        step_batch: list[dict[str, Any]] = []
                        for slot_i, raw_item in enumerate(c.dynamic_batch):
                            src_round = int(raw_item["round"])
                            if c.dynamic_mode == "online_cached":
                                key_sr = str(src_round)
                                if key_sr not in c.student_cache:
                                    raise RuntimeError(
                                        f"Missing F student cache for {c.spec.unit_id} source_round={src_round}"
                                    )
                                entry = c.student_cache[key_sr]
                                expected_gen_v = c.spec.steps_per_round * (src_round - 1)
                                if int(entry["gen_version"]) != expected_gen_v:
                                    raise RuntimeError(
                                        f"Invalid F gen_version for {c.spec.unit_id} "
                                        f"source_round={src_round}: {entry['gen_version']} != {expected_gen_v}"
                                    )
                            else:
                                entry = fresh_map[(c.spec.unit_id, slot_i)]
                                if int(entry["gen_version"]) != v:
                                    raise RuntimeError(
                                        f"Stale G gen_version in {c.spec.unit_id}: "
                                        f"{entry['gen_version']} != {v}"
                                    )
                            if c.dynamic_attempt == 0 and slot_i == 0:
                                c.round_student_rollouts = [entry["text"]]
                                c.round_student_eos_hits = [bool(entry["eos_hit"])]
                                c.round_primary_resp = entry["text"]
                                c.dynamic_sample_record["student_rollouts"] = [entry["text"]]
                                c.dynamic_sample_record["student_eos_hits"] = [bool(entry["eos_hit"])]
                            # Never mutate pool or sample_record; pass shallow copy with dynamic rollout
                            step_batch.append(
                                dict(
                                    raw_item,
                                    student_rollouts=[entry["text"]],
                                    student_eos_hits=[bool(entry["eos_hit"])],
                                    max_new_tokens=int(c.spec.max_new_tokens),
                                )
                            )
                            gid = entry["gen_id"]
                            reused = (gid in c.used_gen_ids) or (gid in c.dynamic_pending_used_ids)
                            if c.dynamic_mode == "online_fresh" and reused:
                                raise RuntimeError(f"G reused gen_id {gid} in {c.spec.unit_id}")
                            c.dynamic_pending_used_ids.add(gid)
                            lag = v - int(entry["gen_version"])
                            if c.dynamic_mode == "online_fresh" and lag != 0:
                                raise RuntimeError(f"G policy lag {lag} != 0 in {c.spec.unit_id}")
                            if c.dynamic_mode == "online_cached" and lag != (
                                v - c.spec.steps_per_round * (src_round - 1)
                            ):
                                raise RuntimeError(f"F policy lag mismatch in {c.spec.unit_id}: {lag}")
                            replay_key = (
                                c.support.schedule[(c.round_idx, c.dynamic_attempt, slot_i)]["key"]
                                if c.support and c.support.schedule
                                else ""
                            )
                            c.dynamic_pending_usages.append(
                                {
                                    "round": c.round_idx,
                                    "attempt": c.dynamic_attempt,
                                    "slot": slot_i,
                                    "source_round": src_round,
                                    "optimizer_step": opt_step,
                                    "replay_key": replay_key,
                                    "gen_id": gid,
                                    "gen_version": int(entry["gen_version"]),
                                    "pre_update_version": v,
                                    "response_hash": entry["response_hash"],
                                    "reused": reused,
                                    "policy_lag_steps": lag,
                                    "token_count": int(entry["token_count"]),
                                    "eos_hit": bool(entry["eos_hit"]),
                                }
                            )

                        step_t0 = time.monotonic()
                        params = bind_lora_parameters(model, c.param_dict)
                        torch.set_rng_state(c.torch_rng)
                        if c.cuda_rng is not None and device.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.set_rng_state(c.cuda_rng, device=device)
                        if c.v4:
                            repro.restore(c.repro_rng)
                        model.train()
                        c.optimizer.zero_grad(set_to_none=True)
                        did_backward, batch_loss_val, step_stats, nan_delta = execute_batched_optimizer_step(
                            model,
                            tokenizer,
                            c.model_family,
                            sample_record=c.dynamic_sample_record,
                            batch=step_batch,
                            method=c.spec.method,
                            current_rubric=c.current_rubric,
                            confidence_weight=c.confidence_weight,
                            device=device,
                            seed=c.spec.seed,
                            round_idx=c.round_idx,
                            attempt=c.dynamic_attempt,
                            actual_steps=c.actual_steps,
                            effective_lr=c.optimizer.param_groups[0]["lr"],
                            beta_kl=c.spec.beta_kl,
                            beta_anc=c.spec.beta_anc,
                            teacher_support_weight=c.spec.teacher_support_weight,
                            jsd_scale=c.spec.jsd_scale,
                            weighting=c.spec.weighting,
                            attention_policy=c.spec.attention_policy,
                            v4=c.v4,
                            support=c.support,
                            anchor_pool=c.anchor_pool,
                            anchor_cache=anchor_cache,
                            rng=c.rng,
                            anchor_rng=c.anchor_rng,
                            max_tokens_per_microbatch=int(cfg.max_tokens_per_microbatch),
                            max_seqs_per_microbatch=cfg.max_seqs_per_microbatch,
                            task_kl_scope=getattr(c.spec, "task_kl_scope", "all"),
                            max_new_tokens=int(c.spec.max_new_tokens),
                        )
                        c.nan_count += nan_delta
                        if did_backward:
                            step_stats["gradient_norm"] = float(
                                torch.nn.utils.clip_grad_norm_(
                                    params, c.spec.grad_clip, error_if_nonfinite=c.v4
                                )
                            )
                            c.optimizer.step()
                            c.scheduler.step()
                            c.actual_steps += 1
                            c.dynamic_step_losses.append(batch_loss_val)
                        if c.v4:
                            step_stats.update(updated=did_backward, optimizer_step=c.actual_steps)
                            append_record(c.out_dir / "step_metrics.jsonl", step_stats)
                        c.torch_rng = torch.get_rng_state()
                        if device.type == "cuda" and torch.cuda.is_available():
                            c.cuda_rng = torch.cuda.get_rng_state(device=device)
                        if c.v4:
                            c.repro_rng = repro.state()
                        c.dynamic_stats["train_step_wall_sec"] += time.monotonic() - step_t0

                        c.dynamic_batch = None
                        c.dynamic_attempt += 1
                        if c.dynamic_attempt < c.spec.steps_per_round:
                            continue

                        # Finalize completed dynamic round atomically
                        sample_record = c.dynamic_sample_record
                        sample_record["mean_step_loss"] = (
                            sum(c.dynamic_step_losses) / len(c.dynamic_step_losses)
                            if c.dynamic_step_losses
                            else 0.0
                        )
                        c.pool.append(sample_record)
                        c.last_completed_round = c.round_idx
                        with (c.out_dir / "interactions.jsonl").open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                        with (c.out_dir / "replay_audit.jsonl").open("a", encoding="utf-8") as log:
                            for row in (c.support.pending or []):
                                print(json.dumps(row, allow_nan=False), file=log)
                        c.support.pending = None
                        with (c.out_dir / "student_generations.jsonl").open("a", encoding="utf-8") as fh:
                            for row in c.dynamic_pending_gens:
                                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        with (c.out_dir / "student_usage.jsonl").open("a", encoding="utf-8") as fh:
                            for row in c.dynamic_pending_usages:
                                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        c.used_gen_ids.update(c.dynamic_pending_used_ids)
                        c.committed_gen_seq = c.student_gen_seq
                        c.committed_dynamic_stats = dict(c.dynamic_stats)
                        c.dynamic_pending_gens = []
                        c.dynamic_pending_usages = []
                        c.dynamic_pending_used_ids = set()
                        print(
                            f"[dynamic] {c.spec.unit_id} R{c.round_idx} steps={c.actual_steps} "
                            f"gen={c.committed_dynamic_stats['student_gen_count']} "
                            f"wall={time.monotonic() - c.dynamic_round_started_at:.3f}",
                            flush=True,
                        )
                        pause = draining()
                        finish = observation_complete()
                        drill = (
                            c.spec.pilot_drill_round > 0
                            and c.round_idx == c.spec.pilot_drill_round
                            and c.spec.offline_mock_sim
                            and home()
                        )
                        saving = (
                            finish
                            or pause
                            or drill
                            or (cfg.stop_after_round > 0 and c.round_idx >= cfg.stop_after_round)
                            or c.round_idx % c.spec.save_every == 0
                            or c.round_idx == len(c.train_items)
                        )
                        if saving:
                            _commit_slot_checkpoint(c, device)
                            if drill:
                                raise SystemExit(PAUSE)
                            if pause or finish:
                                for other in active_slots:
                                    if other is not c and other.last_completed_round > other.last_saved_round:
                                        _commit_slot_checkpoint(other, device)
                                raise SystemExit(PAUSE if pause else 0)
                            if cfg.stop_after_round > 0 and c.round_idx >= cfg.stop_after_round:
                                active_slots.remove(c)
                                continue

                        _prepare_next_round(c)
                        if c.phase == "done":
                            summaries[c.spec.unit_id] = _finalize_slot_summary(c)
                            done_units.add(c.spec.unit_id)
                            eval_queue.append(c.spec)
                            active_slots.remove(c)
                            completed_since_eval += 1
                            tag_ended = bool(
                                c.spec.tag
                                and not any(x.spec.tag == c.spec.tag for x in active_slots)
                                and not any(x.tag == c.spec.tag for x in pending)
                            )
                            if tag_ended:
                                _log_phase("end", c.spec.tag, c.spec.unit_id)
                            if (
                                cfg.eval_mode != "none"
                                and eval_queue
                                and (
                                    (tag_ended and (cfg.flush_eval_on_tag_end or c.spec.tag in cfg.flush_eval_tags))
                                    or (cfg.flush_eval_every_n > 0 and len(eval_queue) >= cfg.flush_eval_every_n)
                                )
                            ):
                                _log_phase("eval_start", c.spec.tag or "eval_flush", c.spec.unit_id)
                                _evaluate_resident_batch(
                                    eval_queue,
                                    model=model,
                                    tokenizer=tokenizer,
                                    model_family=model_family,
                                    device=device,
                                    eval_mode=cfg.eval_mode,
                                    eval_batch_size=cfg.eval_batch_size,
                                    rm_batch_size=cfg.rm_batch_size,
                                    armorm_path=cfg.armorm_path,
                                    shared_judge=shared_judge,
                                )
                                _log_phase("eval_end", c.spec.tag or "eval_flush", c.spec.unit_id)
                                eval_queue.clear()
                                completed_since_eval = 0
                            _admit_slots()

                # 5) Batched optimizer update for ready slots
                upd_slots = [c for c in active_slots if c.phase == "need_update"]
                for c in upd_slots:
                    lam = None
                    if getattr(c.spec, "schedule_id", ""):
                        from pref_sdpo.m1e import student_weight
                        lam = student_weight(c.spec, c.round_idx)
                    fixed_start = time.monotonic()
                    if getattr(c.spec, "fixed_arm", ""):
                        c.support.pending = []
                    sample_record: dict[str, Any] = {
                        "round": c.round_idx,
                        "query": c.round_query,
                        "student_rollouts": c.round_student_rollouts,
                        "student_eos_hits": c.round_student_eos_hits,
                        "teacher_rollouts": c.round_teacher_rollouts,
                        "teacher_eos_hits": c.round_teacher_eos_hits,
                        "max_new_tokens": int(c.spec.max_new_tokens),
                        "win_text": c.round_win_text,
                        "lose_text": c.round_lose_text,
                        "win_eos_hit": c.round_win_eos_hit,
                        "lose_eos_hit": c.round_lose_eos_hit,
                        "pos_text": c.round_pos_text,
                        "neg_text": c.round_neg_text,
                        "label": c.round_label,
                        "critique_comment": c.round_feedback,
                        "edit_cost": c.round_edit_cost,
                        "active_rubric": c.current_rubric,
                        "confidence_weight": c.confidence_weight,
                        "active_rubric_hash": _rubric_hash(c.current_rubric),
                        "teacher_rubric_hash": _rubric_hash(c.current_rubric) if c.round_teacher_rollouts else "",
                    }
                    if c.round_rtv_passed is not None:
                        sample_record["rtv_passed"] = c.round_rtv_passed
                    if c.is_prelude and c.round_obs_event is not None and not c.round_obs_event.get("skipped_accept"):
                        sample_record["edit_diff_extracted_pairs"] = c.round_obs_event.get("extracted_pairs", [])

                    step_losses: list[float] = []
                    if c.parametric and c.param_dict is not None and c.optimizer is not None and c.scheduler is not None:
                        params = bind_lora_parameters(model, c.param_dict)
                        # Restore isolated per-slot RNG states
                        torch.set_rng_state(c.torch_rng)
                        if c.cuda_rng is not None and device.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.set_rng_state(c.cuda_rng, device=device)
                        if c.v4:
                            repro.restore(c.repro_rng)

                        model.train()
                        mb_tok_limit = int(cfg.max_tokens_per_microbatch)
                        for attempt in range(c.spec.steps_per_round):
                            hist = c.rng.sample(c.pool, min(c.spec.replay_k, len(c.pool))) if c.pool else []
                            batch = [sample_record] + hist
                            if lam is not None and attempt == 0:
                                from pref_sdpo.m1e import PROBES, probe
                                if c.round_idx in PROBES:
                                    metrics, gradients = probe(c, model, tokenizer, device, batch, params, c.round_idx)
                                    del gradients
                                    append_record(c.out_dir / "grad_probes.jsonl", dict(metrics, round=c.round_idx))
                            c.optimizer.zero_grad(set_to_none=True)
                            did_backward, batch_loss_val, step_stats, nan_delta = execute_batched_optimizer_step(
                                model,
                                tokenizer,
                                c.model_family,
                                sample_record=sample_record,
                                batch=batch,
                                method=c.spec.method,
                                current_rubric=c.current_rubric,
                                confidence_weight=c.confidence_weight,
                                device=device,
                                seed=c.spec.seed,
                                round_idx=c.round_idx,
                                attempt=attempt,
                                actual_steps=c.actual_steps,
                                effective_lr=c.optimizer.param_groups[0]["lr"],
                                beta_kl=c.spec.beta_kl,
                                beta_anc=c.spec.beta_anc,
                                teacher_support_weight=c.spec.teacher_support_weight if lam is None else 1 - lam,
                                jsd_scale=c.spec.jsd_scale,
                                weighting=c.spec.weighting,
                                attention_policy=c.spec.attention_policy,
                                v4=c.v4,
                                support=c.support,
                                anchor_pool=c.anchor_pool,
                                anchor_cache=anchor_cache,
                                rng=c.rng,
                                anchor_rng=c.anchor_rng,
                                max_tokens_per_microbatch=mb_tok_limit,
                                max_seqs_per_microbatch=cfg.max_seqs_per_microbatch,
                                task_kl_scope=getattr(c.spec, "task_kl_scope", "all"),
                                max_new_tokens=int(c.spec.max_new_tokens),
                            )
                            if lam is not None:
                                step_stats["lambda_r"] = lam
                                from pref_sdpo.m1e import log_supervision
                                log_supervision(c, batch, step_stats)
                            c.nan_count += nan_delta
                            if did_backward:
                                step_stats["gradient_norm"] = float(
                                    torch.nn.utils.clip_grad_norm_(
                                        params, c.spec.grad_clip, error_if_nonfinite=c.v4
                                    )
                                )
                                c.optimizer.step()
                                c.scheduler.step()
                                c.actual_steps += 1
                                step_losses.append(batch_loss_val)
                            if c.v4:
                                step_stats.update(updated=did_backward, optimizer_step=c.actual_steps)
                                append_record(c.out_dir / "step_metrics.jsonl", step_stats)

                        # Save isolated per-slot RNG states
                        c.torch_rng = torch.get_rng_state()
                        if device.type == "cuda" and torch.cuda.is_available():
                            c.cuda_rng = torch.cuda.get_rng_state(device=device)
                        if c.v4:
                            c.repro_rng = repro.state()

                    sample_record["mean_step_loss"] = sum(step_losses) / len(step_losses) if step_losses else 0.0
                    c.pool.append(sample_record)
                    c.last_completed_round = c.round_idx
                    with (c.out_dir / "interactions.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(sample_record, ensure_ascii=False) + "\n")

                    if getattr(c.spec, "fixed_arm", ""):
                        with (c.out_dir / "replay_audit.jsonl").open("a") as log:
                            for row in c.support.pending:
                                print(json.dumps(row, allow_nan=False), file=log)
                        c.support.pending = None
                        print(f"[fixed] {c.spec.unit_id} R{c.round_idx} steps={c.actual_steps} wall={time.monotonic()-fixed_start:.3f}", flush=True)
                    pause = draining()
                    finish = observation_complete()
                    drill = (
                        c.spec.pilot_drill_round > 0
                        and c.round_idx == c.spec.pilot_drill_round
                        and c.spec.offline_mock_sim
                        and home()
                    )
                    stop_prefix = lam is not None and 0 < cfg.stop_after_round <= c.round_idx
                    saving = (
                        finish
                        or pause
                        or drill
                        or stop_prefix
                        or c.round_idx % c.spec.save_every == 0
                        or c.round_idx in c.spec.extra_save_rounds
                        or c.round_idx == len(c.train_items)
                    )
                    if saving:
                        _commit_slot_checkpoint(c, device)
                        if drill:
                            raise SystemExit(PAUSE)
                        if pause or finish:
                            for other in active_slots:
                                if other is not c and other.last_completed_round > other.last_saved_round:
                                    _commit_slot_checkpoint(other, device)
                            raise SystemExit(PAUSE if pause else 0)

                    if stop_prefix:
                        active_slots.remove(c)
                        continue
                    _prepare_next_round(c)
                    if c.phase == "done":
                        summaries[c.spec.unit_id] = _finalize_slot_summary(c)
                        done_units.add(c.spec.unit_id)
                        eval_queue.append(c.spec)
                        active_slots.remove(c)
                        completed_since_eval += 1
                        tag_ended = bool(
                            c.spec.tag
                            and not any(x.spec.tag == c.spec.tag for x in active_slots)
                            and not any(x.tag == c.spec.tag for x in pending)
                        )
                        if tag_ended:
                            _log_phase("end", c.spec.tag, c.spec.unit_id)
                        if (
                            cfg.eval_mode != "none"
                            and eval_queue
                            and (
                                (tag_ended and (cfg.flush_eval_on_tag_end or c.spec.tag in cfg.flush_eval_tags))
                                or (cfg.flush_eval_every_n > 0 and len(eval_queue) >= cfg.flush_eval_every_n)
                            )
                        ):
                            # Admit any fast-path eval units unlocked by this tag (e.g. online_icl) before flushing
                            for pi in range(len(pending) - 1, -1, -1):
                                ps = pending[pi]
                                if not (set(ps.needs) - done_units) and (
                                    ps.method == "base" or (ps.method == "online_icl" and ps.reuse_profile_from)
                                ):
                                    pending.pop(pi)
                                    summaries[ps.unit_id] = _init_fast_unit(ps)
                                    done_units.add(ps.unit_id)
                                    eval_queue.append(ps)
                            if eval_queue:
                                eval_tag = c.spec.tag or "eval_flush"
                                _log_phase("eval_start", eval_tag, c.spec.unit_id)
                                _evaluate_resident_batch(
                                    eval_queue,
                                    model=model,
                                    tokenizer=tokenizer,
                                    model_family=model_family,
                                    device=device,
                                    eval_mode=cfg.eval_mode,
                                    eval_batch_size=cfg.eval_batch_size,
                                    rm_batch_size=cfg.rm_batch_size,
                                    armorm_path=cfg.armorm_path,
                                    shared_judge=shared_judge,
                                )
                                _log_phase("eval_end", eval_tag, c.spec.unit_id)
                                eval_queue.clear()
                                completed_since_eval = 0
                        _admit_slots()

                # Flush accumulated eval_queue when active training pool empties
                if cfg.eval_mode != "none" and eval_queue and not active_slots:
                    eval_tag = eval_queue[-1].tag or "eval_flush"
                    eval_uid = eval_queue[-1].unit_id
                    _log_phase("eval_start", eval_tag, eval_uid)
                    _evaluate_resident_batch(
                        eval_queue,
                        model=model,
                        tokenizer=tokenizer,
                        model_family=model_family,
                        device=device,
                        eval_mode=cfg.eval_mode,
                        eval_batch_size=cfg.eval_batch_size,
                        rm_batch_size=cfg.rm_batch_size,
                        armorm_path=cfg.armorm_path,
                        shared_judge=shared_judge,
                    )
                    _log_phase("eval_end", eval_tag, eval_uid)
                    eval_queue.clear()
                    completed_since_eval = 0

                # Wait only when zero slots have ready GPU work
                has_gpu_ready = any(
                    c.phase in ("need_student", "need_ingest", "need_teacher", "need_dynamic_step", "need_update")
                    for c in active_slots
                )
                if not has_gpu_ready and api_futures:
                    with gpu_slot.simulator_wait():
                        wait(list(api_futures.keys()), timeout=1.0, return_when=FIRST_COMPLETED)
                    if draining() or observation_complete():
                        for other in active_slots:
                            if other.last_completed_round > other.last_saved_round:
                                _commit_slot_checkpoint(other, device)
                        raise SystemExit(PAUSE if draining() else 0)
                elif not active_slots and not api_futures and pending:
                    _admit_slots()
                    if not active_slots and pending:
                        raise RuntimeError("Circular or unsatisfied dependencies in resident_engine queue")

        # Final evaluation flush
        if cfg.eval_mode != "none" and eval_queue:
            _evaluate_resident_batch(
                eval_queue,
                model=model,
                tokenizer=tokenizer,
                model_family=model_family,
                device=device,
                eval_mode=cfg.eval_mode,
                eval_batch_size=cfg.eval_batch_size,
                rm_batch_size=cfg.rm_batch_size,
                armorm_path=cfg.armorm_path,
                shared_judge=shared_judge,
            )

    return summaries


def build_unit_specs(
    *,
    backbone: str,
    datasets: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
    output_root: str | Path,
    sim_model: str = "openai/gpt-6.1-sol",
    cache_dir: str | None = "outputs/pref_sdpo_main/_cache/api_cache",
    offline_mock_sim: bool = False,
    protocol: str = "v4",
    replay_mode: str = "historical_aligned",
    teacher_support_weight: float = 0.5,
    task_kl_scope: str = "teacher_only",
    max_rounds_override: int | None = None,
) -> list[UnitSpec]:
    """Expand (datasets x users x methods x seeds) into dependency-ordered UnitSpecs."""
    root = Path(output_root)
    specs: list[UnitSpec] = []
    for ds in datasets:
        is_prelude = ds in PRELUDE_DATASETS
        default_rounds = (40 if ds == "prelude_summ" else 50) if is_prelude else 50
        rounds = int(max_rounds_override) if max_rounds_override is not None else default_rounds
        max_new_tokens = 384 if ds == "prelude_email" else 256
        for seed in seeds:
            if is_prelude:
                user_ids = load_prelude_split(ds, seed)["user_ids"]
            else:
                user_ids = [None]
            for user_id in user_ids:
                user_slug = user_id.replace("/", "__") if user_id else None
                pref_dir = (
                    root / ds / "pref_sdpo" / f"seed_{seed}" / "users" / user_slug
                    if user_slug
                    else root / ds / "pref_sdpo" / f"seed_{seed}"
                )
                pref_uid = f"{backbone}/{ds}/{user_id or '-'}/pref_sdpo/seed_{seed}"
                for method in methods:
                    out_dir = (
                        root / ds / method / f"seed_{seed}" / "users" / user_slug
                        if user_slug
                        else root / ds / method / f"seed_{seed}"
                    )
                    needs: tuple[str, ...] = ()
                    reuse_from: str | None = None
                    if method in ("online_icl", "teacher_sft", "teacher_only_jsd", "gkd_style"):
                        reuse_from = str(pref_dir)
                        if "pref_sdpo" in methods:
                            needs = (pref_uid,)
                    specs.append(
                        UnitSpec(
                            backbone=backbone,
                            dataset=ds,
                            user_id=user_id,
                            method=method,
                            seed=seed,
                            max_rounds=rounds,
                            max_new_tokens=max_new_tokens,
                            output_dir=str(out_dir),
                            offline_mock_sim=offline_mock_sim,
                            sim_model=sim_model,
                            cache_dir=cache_dir,
                            reuse_profile_from=reuse_from,
                            align_reused_profile=True,
                            require_valid_feedback=True,
                            teacher_support_weight=float(teacher_support_weight),
                            task_kl_scope=str(task_kl_scope),
                            protocol=protocol,
                            replay_mode=replay_mode,
                            needs=needs,
                        )
                    )
    return specs


def _expand_datasets(raw: str) -> list[str]:
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    out: list[str] = []
    for t in tokens:
        if t == "hs2_all":
            out.extend(["hs2_creative", "hs2_concise", "hs2_creative_concise", "hs2_formal_concise"])
        elif t == "prelude_all":
            out.extend(["prelude_summ", "prelude_email"])
        else:
            out.append(t)
    return out


def _expand_methods(raw: str) -> list[str]:
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    out: list[str] = []
    for t in tokens:
        if t == "paper_table1":
            out.extend(PAPER_TABLE1_METHODS)
        elif t == "all_table1":
            out.extend(TABLE1_METHODS)
        elif t == "zero_prompt_table1":
            out.extend(m for m in TABLE1_METHODS if not uses_memory_prompt(m))
        elif t == "all":
            out.extend(ALL_METHODS)
        else:
            out.append(t)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Resident multi-slot batched training/evaluation engine")
    p.add_argument("--backbone", default="qwen2_7b")
    p.add_argument("--datasets", required=True, help="Comma-separated datasets, hs2_all, or prelude_all")
    p.add_argument("--methods", required=True, help="Single method, comma-separated, or all_table1")
    p.add_argument("--seeds", default="42,123,456")
    p.add_argument("--output_root", required=True)
    p.add_argument("--num_slots", type=int, default=6)
    p.add_argument("--max_tokens_per_microbatch", type=int, default=3072)
    p.add_argument("--max_seqs_per_microbatch", type=int, default=8)
    p.add_argument("--eval_mode", default="none", choices=("none", "gen_only", "full"))
    p.add_argument("--eval_batch_size", type=int, default=48)
    p.add_argument("--rm_batch_size", type=int, default=64)
    p.add_argument("--flush_eval_every_n", type=int, default=0)
    p.add_argument("--sim_model", default="openai/gpt-6.1-sol")
    p.add_argument("--cache_dir", default="outputs/pref_sdpo_main/_cache/api_cache")
    p.add_argument("--anchor_cache_dir", default=str(_DEFAULT_ANCHOR_CACHE_DIR))
    p.add_argument("--offline_mock_sim", action="store_true")
    p.add_argument("--protocol", default="v4", choices=("legacy", "v4"))
    p.add_argument("--replay_mode", default="historical_aligned", choices=("historical_aligned", "refresh_current"))
    p.add_argument("--teacher_support_weight", type=float, default=0.5)
    p.add_argument("--task_kl_scope", default="teacher_only", choices=("teacher_only", "all"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--max_rounds", type=int, default=None)
    args = p.parse_args(argv)

    datasets = _expand_datasets(args.datasets)
    methods = _expand_methods(args.methods)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    units = build_unit_specs(
        backbone=args.backbone,
        datasets=datasets,
        methods=methods,
        seeds=seeds,
        output_root=args.output_root,
        sim_model=args.sim_model,
        cache_dir=args.cache_dir,
        offline_mock_sim=args.offline_mock_sim,
        protocol=args.protocol,
        replay_mode=args.replay_mode,
        teacher_support_weight=args.teacher_support_weight,
        task_kl_scope=args.task_kl_scope,
        max_rounds_override=args.max_rounds,
    )
    cfg = EngineConfig(
        backbone=args.backbone,
        num_slots=args.num_slots,
        max_tokens_per_microbatch=args.max_tokens_per_microbatch,
        max_seqs_per_microbatch=args.max_seqs_per_microbatch,
        gradient_checkpointing=args.gradient_checkpointing,
        anchor_cache_dir=args.anchor_cache_dir,
        eval_mode=args.eval_mode,
        eval_batch_size=args.eval_batch_size,
        rm_batch_size=args.rm_batch_size,
        flush_eval_every_n=args.flush_eval_every_n,
        resume=args.resume,
    )
    run_resident_queue(units, cfg)


if __name__ == "__main__":
    main()
