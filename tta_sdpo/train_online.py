"""Phase 1B true on-policy online closed-loop LoRA self-distillation trainer.

Supports all 4 Stage 1B-1/1B-2 online arms with zero-waste Slurm resume:
  - online_dpo      : 100% A/B choice (no critique), length-normalized DPO + KL anchor
  - nlf_only        : 100% single-response critique (zero A/B), Auto-M3 + Mixed Support JSD + KL
  - sdpo_hybrid     : 100% A/B + 100% critique, Auto-M3 + Mixed Support JSD + M5-gated norm-DPO + KL
  - sdpo_sparse_nlf : 100% A/B + sparse critique (every K rounds), Auto-M3 + Mixed Support + M5-gated norm-DPO
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import torch

from rm_eval import load_questions
from tta_sdpo.diag_teacher import ALLOWED_MODEL, align_response, teacher_user
from tta_sdpo.eval_offline import DEFAULT_DATA_FILE, DEFAULT_TRAINING_QUERIES
from tta_sdpo.lora import (
    count_parameters,
    disable_lora,
    inject_lora,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    save_lora_checkpoint,
)
from tta_sdpo.losses import (
    dpo_loss,
    m5_consistency_gate,
    normalized_dpo_loss,
    sequence_mean_logprob,
    sequence_sum_logprob,
    student_teacher_topk_jsd,
    teacher_advantage_margin,
    topk_kl_anchor,
)
from tta_sdpo.online_user import DEFAULT_USER_MODEL, OnlineUserClient
from tta_sdpo.preference_memory import (
    DEFAULT_EMBEDDER_PATH,
    LocalTextEmbedder,
    MEMORY_MODE_CHOICES,
    UnifiedPreferenceMemory,
)
from tta_sdpo.rubric_memory import DEFAULT_M3_UPDATE_ROUNDS, RubricMemory
from tta_sdpo.stage1b0 import lr_multiplier, sample_rollouts
from tta_sdpo.train_offline import load_base_model, parse_save_rounds

ONLINE_METHOD_CHOICES = ("online_dpo", "nlf_only", "sdpo_hybrid", "sdpo_sparse_nlf")
ROLLOUT_MODE_CHOICES = ("mixed_support", "student_onpolicy")
SPARSE_M3_UPDATE_ROUNDS = (8, 16, 24, 40, 60, 80, 100)


def load_training_queries(
    data_file: str | Path,
    training_queries_file: str | Path | None,
    *,
    num_rounds: int = 100,
    seed: int = 42,
) -> list[str]:
    """Load exact ordered training queries or deterministically sample num_rounds unique queries."""
    if training_queries_file and str(training_queries_file).lower() != "sample":
        path = Path(training_queries_file)
        if not path.is_file():
            raise FileNotFoundError(f"Training queries file not found: {path}")
        queries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(queries, list) or not all(isinstance(q, str) and q.strip() for q in queries):
            raise ValueError(f"Invalid training queries list in {path}")
        return [q.strip() for q in queries[:num_rounds]]

    all_questions = load_questions(data_file)
    if num_rounds > len(all_questions):
        raise ValueError(f"Requested {num_rounds} training queries, only {len(all_questions)} available")
    rng = random.Random(seed)
    indices = rng.sample(range(len(all_questions)), num_rounds)
    return [all_questions[i].query.strip() for i in indices]


def _sample_distinct_pair(
    model,
    tokenizer,
    query: str,
    *,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 128,
    max_dup_retries: int = 2,
) -> tuple[str, str, int]:
    """Sample 2 distinct on-policy rollouts from current policy; retry arm 2 if identical."""
    pair = sample_rollouts(
        model,
        tokenizer,
        query,
        num_return_sequences=2,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        use_base=False,
    )
    r1 = pair[0].strip()
    r2 = pair[1].strip() if len(pair) > 1 else ""
    retries = 0
    while (not r2 or r2 == r1) and retries < max_dup_retries:
        retries += 1
        alt = sample_rollouts(
            model,
            tokenizer,
            query,
            num_return_sequences=1,
            temperature=min(1.1, temperature + 0.2 * retries),
            top_p=min(0.98, top_p + 0.05),
            max_new_tokens=max_new_tokens,
            use_base=False,
        )[0].strip()
        if alt:
            r2 = alt
    if not r1 and r2:
        r1 = r2
    if not r2 and r1:
        r2 = r1
    return r1, r2, retries


def _response_logits(model, aligned: dict, device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def compute_online_sample_losses(
    model,
    tokenizer,
    sample: dict,
    *,
    guideline: str,
    method: str,
    device: torch.device,
    topk: int = 100,
    dpo_mode: str = "normalized",
    beta_dpo: float = 0.1,
    beta_dpo_norm: float = 2.0,
    lambda_dpo: float = 0.05,
    beta_kl: float = 0.015,
    m5_gate_mode: str = "hard",
    m5_threshold: float = 0.02,
    m5_temperature: float = 0.05,
    include_eos: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-sample Phase 1B loss supporting balanced 50/50 Student + Self-Teacher JSD + gated norm-DPO."""
    has_guideline = bool(guideline and guideline.strip())
    use_sdpo = method in ("nlf_only", "sdpo_hybrid", "sdpo_sparse_nlf") and has_guideline
    use_dpo = (
        method in ("online_dpo", "sdpo_hybrid", "sdpo_sparse_nlf")
        and sample.get("label") in (0, 1)
        and bool(sample.get("win_text"))
        and bool(sample.get("lose_text"))
    )

    zero = torch.zeros((), device=device, dtype=torch.float32)
    student_jsd_terms: list[torch.Tensor] = []
    teacher_jsd_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []

    policy_lps: dict[str, torch.Tensor] = {}
    ref_lps: dict[str, torch.Tensor] = {}
    cached_ref_logits: dict[str, torch.Tensor] = {}
    cached_tea_logits: dict[str, torch.Tensor] = {}
    cached_resp_ids: dict[str, list[int]] = {}

    def _eval_trajectory(text: str, role: str | None, is_teacher_rollout: bool) -> None:
        if not text or not text.strip():
            return
        stu_aligned = align_response(tokenizer, sample["query"], text, include_eos=include_eos)
        tea_aligned = None
        if use_sdpo:
            t_user = teacher_user(sample["query"], guideline=guideline, mode="guideline_induced")
            tea_aligned = align_response(tokenizer, t_user, text, include_eos=include_eos)
            if tea_aligned["response_ids"] != stu_aligned["response_ids"]:
                raise AssertionError(f"Student/teacher tokenization mismatch on round={sample.get('round')}")

        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, stu_aligned, device)
            tea_logits = _response_logits(model, tea_aligned, device) if tea_aligned is not None else None
            if role is not None and use_dpo:
                ref_lps[role] = (
                    sequence_mean_logprob(ref_logits, stu_aligned["response_ids"])
                    if dpo_mode == "normalized"
                    else sequence_sum_logprob(ref_logits, stu_aligned["response_ids"])
                )
                if use_sdpo and tea_logits is not None:
                    cached_ref_logits[role] = ref_logits
                    cached_tea_logits[role] = tea_logits
                    cached_resp_ids[role] = stu_aligned["response_ids"]

        pol_logits = _response_logits(model, stu_aligned, device)
        if role is not None and use_dpo:
            policy_lps[role] = (
                sequence_mean_logprob(pol_logits, stu_aligned["response_ids"])
                if dpo_mode == "normalized"
                else sequence_sum_logprob(pol_logits, stu_aligned["response_ids"])
            )
        if use_sdpo and tea_logits is not None:
            jsd = student_teacher_topk_jsd(pol_logits, tea_logits, topk=topk)
            if is_teacher_rollout:
                teacher_jsd_terms.append(jsd)
            else:
                student_jsd_terms.append(jsd)
        if beta_kl > 0:
            kl_terms.append(topk_kl_anchor(pol_logits, ref_logits, topk=topk))

    if method == "nlf_only":
        for txt in sample.get("student_rollouts", []):
            _eval_trajectory(txt, role=None, is_teacher_rollout=False)
        for txt in sample.get("teacher_rollouts", []):
            _eval_trajectory(txt, role=None, is_teacher_rollout=True)
    else:
        if use_dpo:
            _eval_trajectory(sample["win_text"], role="win", is_teacher_rollout=False)
            _eval_trajectory(sample["lose_text"], role="lose", is_teacher_rollout=False)
        else:
            for txt in sample.get("student_rollouts", []):
                _eval_trajectory(txt, role=None, is_teacher_rollout=False)
        if use_sdpo:
            for txt in sample.get("teacher_rollouts", []):
                _eval_trajectory(txt, role=None, is_teacher_rollout=True)

    # Balanced 50/50 mix between student on-policy support and self-teacher support when both exist.
    if student_jsd_terms and teacher_jsd_terms:
        loss_sdpo = 0.5 * torch.stack(student_jsd_terms).mean() + 0.5 * torch.stack(teacher_jsd_terms).mean()
    elif student_jsd_terms:
        loss_sdpo = torch.stack(student_jsd_terms).mean()
    elif teacher_jsd_terms:
        loss_sdpo = torch.stack(teacher_jsd_terms).mean()
    else:
        loss_sdpo = zero

    loss_kl = torch.stack(kl_terms).mean() if kl_terms else zero

    adv_margin = 0.0
    m5_weight = 1.0
    if use_dpo and "win" in policy_lps and "lose" in policy_lps:
        raw_dpo = (
            normalized_dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo_norm
            )
            if dpo_mode == "normalized"
            else dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo
            )
        )
        if use_sdpo and "win" in cached_tea_logits and "lose" in cached_tea_logits:
            adv_margin = teacher_advantage_margin(
                cached_tea_logits["win"],
                cached_ref_logits["win"],
                cached_resp_ids["win"],
                cached_tea_logits["lose"],
                cached_ref_logits["lose"],
                cached_resp_ids["lose"],
            )
            m5_weight = m5_consistency_gate(
                adv_margin, threshold=m5_threshold, mode=m5_gate_mode, temperature=m5_temperature
            )
        loss_dpo = raw_dpo * float(m5_weight)
    else:
        loss_dpo = zero

    total = zero
    if use_sdpo:
        total = total + loss_sdpo
    if use_dpo:
        dpo_weight = 1.0 if method == "online_dpo" else float(lambda_dpo)
        total = total + dpo_weight * loss_dpo
    if beta_kl > 0:
        total = total + float(beta_kl) * loss_kl

    return total, {
        "loss": float(total.detach()),
        "loss_sdpo": float(loss_sdpo.detach()),
        "loss_dpo": float(loss_dpo.detach()),
        "loss_kl": float(loss_kl.detach()),
        "adv_margin": float(adv_margin),
        "m5_weight": float(m5_weight),
    }


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _rewrite_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def compute_anchor_kl_loss(
    model,
    tokenizer,
    query: str,
    device: torch.device,
    *,
    topk: int = 100,
    max_new_tokens: int = 96,
    include_eos: bool = True,
) -> torch.Tensor:
    """Compute pure KL(pi_theta || pi_0) on a generic anchor query (0 API, no style distillation)."""
    ans = sample_rollouts(
        model,
        tokenizer,
        query,
        num_return_sequences=1,
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=max_new_tokens,
        use_base=True,
    )[0].strip()
    if not ans:
        return torch.zeros((), device=device, dtype=torch.float32)
    aligned = align_response(tokenizer, query, ans, include_eos=include_eos)
    with disable_lora(model), torch.no_grad():
        ref_logits = _response_logits(model, aligned, device)
    pol_logits = _response_logits(model, aligned, device)
    return topk_kl_anchor(pol_logits, ref_logits, topk=topk)


def run_online_training(
    model,
    tokenizer,
    queries: list[str],
    user_client: OnlineUserClient,
    output_dir: str | Path,
    *,
    attribute: str = "creative",
    method: str = "sdpo_hybrid",
    rollout_mode: str = "mixed_support",
    critique_every: int = 4,
    m3_update_rounds: tuple[int, ...] | None = None,
    m3_update_comment_counts: tuple[int, ...] | None = None,
    m3_anchor_comments: int = 8,
    m3_factuality_guardrail: bool = False,
    m3_max_rules: int = 4,
    m3_max_tokens: int = 100,
    memory_mode: str = "fixed_anchor",
    verified_m3: bool = False,
    verified_k: int = 4,
    embedder_path: str = DEFAULT_EMBEDDER_PATH,
    stm_capacity: int = 10,
    ltm_capacity: int = 5,
    ltm_promote_count: int = 3,
    stm_merge_threshold: float = 0.78,
    shift_window: int = 6,
    shift_threshold: int = 4,
    shift_round: int = 0,
    shift_attribute: str = "",
    anchor_kl_file: str = "",
    anchor_kl_weight: float | None = None,
    lr: float = 3e-5,
    lr_schedule: str = "cosine",
    min_lr_ratio: float = 0.2,
    weight_decay: float = 0.01,
    steps_per_round: int = 2,
    replay_k: int = 3,
    warmup_steps: int = 10,
    grad_clip: float = 1.0,
    topk: int = 100,
    dpo_mode: str = "normalized",
    beta_dpo: float = 0.1,
    beta_dpo_norm: float = 2.0,
    lambda_dpo: float = 0.05,
    beta_kl: float = 0.015,
    m5_gate_mode: str = "hard",
    m5_threshold: float = 0.02,
    include_eos: bool = True,
    rollout_temperature: float = 0.7,
    rollout_top_p: float = 0.9,
    max_new_tokens: int = 128,
    save_rounds: tuple[int, ...] = (0, 10, 20, 40, 60, 100),
    resume_every: int = 1,
    resume: bool = True,
    seed: int = 42,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Execute true on-policy closed-loop training with atomic round-level resume."""
    if method not in ONLINE_METHOD_CHOICES:
        raise ValueError(f"Unknown method={method!r}; expected one of {ONLINE_METHOD_CHOICES}")
    if rollout_mode not in ROLLOUT_MODE_CHOICES:
        raise ValueError(f"Unknown rollout_mode={rollout_mode!r}; expected one of {ROLLOUT_MODE_CHOICES}")

    started = time.perf_counter()
    out_path = Path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_file = out_path / "resume_state.pt"
    interactions_file = out_path / "interactions.jsonl"
    metrics_file = out_path / "train_metrics.jsonl"

    active_queries = list(queries[:max_rounds] if max_rounds is not None else queries)
    (out_path / "training_queries.json").write_text(
        json.dumps(active_queries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    device = next(model.parameters()).device
    params = lora_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = len(active_queries) * steps_per_round
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step, total_steps, warmup_steps, schedule=lr_schedule, min_lr_ratio=min_lr_ratio
        ),
    )

    if m3_update_rounds is None:
        m3_rounds = SPARSE_M3_UPDATE_ROUNDS if method == "sdpo_sparse_nlf" else DEFAULT_M3_UPDATE_ROUNDS
    else:
        m3_rounds = tuple(int(x) for x in m3_update_rounds)

    uses_m3 = method in ("nlf_only", "sdpo_hybrid", "sdpo_sparse_nlf")
    use_unified_mem = (memory_mode != "fixed_anchor") or bool(verified_m3)
    embedder = LocalTextEmbedder(embedder_path, device=str(device)) if (uses_m3 and memory_mode == "dual_store") else None
    if use_unified_mem:
        memory: Any = UnifiedPreferenceMemory(
            mode=memory_mode,
            update_rounds=m3_rounds,
            update_comment_counts=m3_update_comment_counts,
            max_rules=m3_max_rules,
            max_tokens=m3_max_tokens,
            anchor_comments=m3_anchor_comments,
            factuality_guardrail=m3_factuality_guardrail,
            verified_m3=verified_m3,
            verified_k=verified_k,
            shift_window=shift_window,
            shift_threshold=shift_threshold,
            stm_capacity=stm_capacity,
            ltm_capacity=ltm_capacity,
            ltm_promote_count=ltm_promote_count,
            stm_merge_threshold=stm_merge_threshold,
        )
    else:
        memory = RubricMemory(
            update_rounds=m3_rounds,
            update_comment_counts=m3_update_comment_counts,
            max_rules=m3_max_rules,
            max_tokens=m3_max_tokens,
            anchor_comments=m3_anchor_comments,
            factuality_guardrail=m3_factuality_guardrail,
        )

    anchor_queries: list[str] = []
    if anchor_kl_file and Path(anchor_kl_file).is_file():
        active_set = set(active_queries)
        anchor_queries = [
            q.query.strip()
            for q in load_questions(anchor_kl_file)
            if q.query.strip() and q.query.strip() not in active_set
        ]

    rng = random.Random(seed)
    torch.manual_seed(seed)
    save_set = set(save_rounds)
    saved_checkpoints: dict[int, str] = {}
    replay_pool: list[dict] = []
    round_logs: list[dict] = []
    interaction_logs: list[dict] = []
    start_round = 1

    if resume and resume_file.is_file():
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if state.get("method") != method or state.get("attribute") != attribute:
            raise ValueError(
                f"Resume mismatch: checkpoint has ({state.get('method')}, {state.get('attribute')}), "
                f"requested ({method}, {attribute})"
            )
        load_lora_state_dict(model, state["lora_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_unified_mem:
            memory = UnifiedPreferenceMemory.from_dict(state["rubric_memory"])
        else:
            memory = RubricMemory.from_dict(state["rubric_memory"])
        replay_pool = list(state["replay_pool"])
        round_logs = list(state["round_logs"])
        interaction_logs = list(state["interaction_logs"])
        saved_checkpoints = {int(k): v for k, v in state.get("saved_checkpoints", {}).items()}
        rng.setstate(state["py_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        start_round = int(state["completed_rounds"]) + 1
        print(
            f"[{method}] Resumed from round {start_round - 1}/{len(active_queries)} "
            f"(rubric_active={bool(memory.current_rubric)})",
            flush=True,
        )
    else:
        if 0 in save_set:
            p0 = save_lora_checkpoint(
                model, ckpt_dir / "round_000.pt", metadata={"round": 0, "method": method, "attribute": attribute}
            )
            saved_checkpoints[0] = str(p0)

    model.train()
    for round_idx in range(start_round, len(active_queries) + 1):
        query = active_queries[round_idx - 1]
        active_attribute = (
            shift_attribute
            if (shift_round > 0 and shift_attribute and round_idx > shift_round)
            else attribute
        )
        label: int | None = None
        critique_comment = ""
        critique_status = "skipped"
        dup_retries = 0
        student_rollouts: list[str] = []
        win_text = ""
        lose_text = ""

        # 1) On-policy rollout generation & real-time simulated user feedback
        if method == "nlf_only":
            r1 = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=1,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )[0].strip()
            if r1:
                student_rollouts.append(r1)
                crit_res = user_client.collect_single_critique(active_attribute, query, r1)
                critique_comment = crit_res["comment"]
                critique_status = crit_res["status"]
            else:
                critique_status = "empty_rollout"
            if rollout_mode == "student_onpolicy":
                r2 = sample_rollouts(
                    model,
                    tokenizer,
                    query,
                    num_return_sequences=1,
                    temperature=rollout_temperature,
                    top_p=rollout_top_p,
                    max_new_tokens=max_new_tokens,
                    use_base=False,
                )[0].strip()
                if r2:
                    student_rollouts.append(r2)
        else:
            r1, r2, dup_retries = _sample_distinct_pair(
                model,
                tokenizer,
                query,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
            )
            student_rollouts = [t for t in (r1, r2) if t]
            if r1 and r2:
                choice_res = user_client.collect_ab_choice(active_attribute, query, r1, r2)
                label = choice_res["label"]
                if label in (0, 1):
                    win_text = r1 if label == 0 else r2
                    lose_text = r2 if label == 0 else r1
                    ask_critique = (method == "sdpo_hybrid") or (
                        method == "sdpo_sparse_nlf" and (round_idx % max(1, int(critique_every)) == 0)
                    )
                    if ask_critique:
                        crit_res = user_client.collect_ab_critique(active_attribute, query, r1, r2, label)
                        critique_comment = crit_res["comment"]
                        critique_status = crit_res["status"]

        # 2) M3 automatic local-7B preference rubric update (0 extra API calls)
        m3_event = None
        mem_obs = None
        if uses_m3 and use_unified_mem:
            if critique_comment:
                mem_obs = memory.observe_round(
                    round_idx, query, critique_comment, model, tokenizer, embedder=embedder
                )
                if mem_obs.get("shift_detected"):
                    replay_pool = [x for x in replay_pool if x["round"] >= max(1, round_idx - shift_window)]
                    print(f"[{method}:{memory_mode}] SHIFT detected at round {round_idx:03d}; reset replay pool", flush=True)
                elif mem_obs.get("evicted_ltm"):
                    replay_pool = [x for x in replay_pool if x["round"] >= max(1, round_idx - 5)]
                    print(
                        f"[{method}:{memory_mode}] LTM eviction at round {round_idx:03d}: {mem_obs['evicted_ltm']}",
                        flush=True,
                    )
            m3_event = memory.maybe_update(
                round_idx,
                model,
                tokenizer,
                force=bool(mem_obs and mem_obs.get("shift_detected")),
                history_items=replay_pool,
                embedder=embedder,
            )
            if m3_event is not None:
                print(
                    f"[{method}:{memory_mode}] round={round_idx:03d} accepted={m3_event['accepted']} "
                    f"rules={m3_event['n_rules']} tok={m3_event['approx_tokens']} "
                    f"ltm={m3_event.get('ltm_count', 0)} stm={m3_event.get('stm_count', 0)}",
                    flush=True,
                )
        elif uses_m3:
            if critique_comment:
                memory.add_comment(critique_comment)
            m3_event = memory.maybe_update(round_idx, model, tokenizer)
            if m3_event is not None:
                print(
                    f"[{method}:M3] round={round_idx:03d} accepted={m3_event['accepted']} "
                    f"rules={m3_event['n_rules']} tok={m3_event['approx_tokens']}",
                    flush=True,
                )

        current_rubric = memory.current_rubric

        # 3) Optional local self-teacher rollout for Mixed Support (0 extra API calls)
        teacher_rollouts: list[str] = []
        if uses_m3 and rollout_mode == "mixed_support" and current_rubric:
            t_user = teacher_user(query, guideline=current_rubric, mode="guideline_induced")
            y_tea = sample_rollouts(
                model,
                tokenizer,
                t_user,
                num_return_sequences=1,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
                use_base=True,
            )[0].strip()
            if y_tea:
                teacher_rollouts.append(y_tea)

        sample_entry = {
            "round": round_idx,
            "query": query,
            "student_rollouts": student_rollouts,
            "teacher_rollouts": teacher_rollouts,
            "label": label,
            "win_text": win_text,
            "lose_text": lose_text,
            "comment": critique_comment,
        }
        interaction_logs.append(
            {
                "round": round_idx,
                "query": query,
                "attribute": active_attribute,
                "method": method,
                "student_rollouts": student_rollouts,
                "teacher_rollouts": teacher_rollouts,
                "dup_retries": dup_retries,
                "label": label,
                "critique_comment": critique_comment,
                "critique_status": critique_status,
                "active_rubric": current_rubric,
                "m3_updated": bool(m3_event is not None and m3_event["accepted"]),
            }
        )

        # 4) Online replay gradient update
        round_metrics = {
            "round": round_idx,
            "loss": 0.0,
            "loss_sdpo": 0.0,
            "loss_dpo": 0.0,
            "loss_kl": 0.0,
            "grad_norm": 0.0,
            "adv_margin": 0.0,
            "m5_weight": 0.0,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "rubric_active": bool(current_rubric),
            "updated": False,
        }

        has_sdpo_signal = uses_m3 and bool(current_rubric) and bool(student_rollouts or teacher_rollouts)
        has_dpo_signal = (method != "nlf_only") and (label in (0, 1)) and bool(win_text) and bool(lose_text)
        can_train = has_sdpo_signal or has_dpo_signal

        if can_train:
            round_metrics["updated"] = True
            for _ in range(steps_per_round):
                history = (
                    rng.sample(replay_pool, min(replay_k, len(replay_pool)))
                    if replay_pool and replay_k > 0
                    else []
                )
                batch = [sample_entry] + history
                optimizer.zero_grad(set_to_none=True)
                scale = 1.0 / len(batch)
                step_stats = {
                    "loss": 0.0,
                    "loss_sdpo": 0.0,
                    "loss_dpo": 0.0,
                    "loss_kl": 0.0,
                    "adv_margin": 0.0,
                    "m5_weight": 0.0,
                }
                for item in batch:
                    s_loss, stats = compute_online_sample_losses(
                        model,
                        tokenizer,
                        item,
                        guideline=current_rubric,
                        method=method,
                        device=device,
                        topk=topk,
                        dpo_mode=dpo_mode,
                        beta_dpo=beta_dpo,
                        beta_dpo_norm=beta_dpo_norm,
                        lambda_dpo=lambda_dpo,
                        beta_kl=beta_kl,
                        m5_gate_mode=m5_gate_mode,
                        m5_threshold=m5_threshold,
                        include_eos=include_eos,
                    )
                    if s_loss.requires_grad:
                        (s_loss * scale).backward()
                    for k in step_stats:
                        step_stats[k] += stats[k] * scale

                if anchor_queries:
                    ak_w = float(beta_kl if anchor_kl_weight is None else anchor_kl_weight)
                    if ak_w > 0:
                        aq = rng.choice(anchor_queries)
                        ak_loss = compute_anchor_kl_loss(
                            model,
                            tokenizer,
                            aq,
                            device,
                            topk=topk,
                            max_new_tokens=min(96, max_new_tokens),
                            include_eos=include_eos,
                        )
                        if ak_loss.requires_grad:
                            (ak_w * ak_loss).backward()
                        step_stats["loss_kl"] += float(ak_loss.detach())

                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
                optimizer.step()
                scheduler.step()
                for k in step_stats:
                    round_metrics[k] += step_stats[k] / steps_per_round
                round_metrics["grad_norm"] += grad_norm / steps_per_round

        replay_pool.append(sample_entry)
        round_logs.append(round_metrics)

        if round_idx in save_set:
            ckpt_path = save_lora_checkpoint(
                model,
                ckpt_dir / f"round_{round_idx:03d}.pt",
                metadata={
                    "round": round_idx,
                    "method": method,
                    "attribute": attribute,
                    "rollout_mode": rollout_mode,
                    "rubric": current_rubric,
                },
            )
            saved_checkpoints[round_idx] = str(ckpt_path)

        if (resume_every > 0 and round_idx % resume_every == 0) or round_idx in save_set or round_idx == len(active_queries):
            _rewrite_jsonl(interactions_file, interaction_logs)
            _rewrite_jsonl(metrics_file, round_logs)
            if uses_m3:
                memory.save_history(out_path / "rubric_history.jsonl")
            _atomic_torch_save(
                {
                    "completed_rounds": round_idx,
                    "method": method,
                    "attribute": attribute,
                    "lora_state_dict": lora_state_dict(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "rubric_memory": memory.to_dict(),
                    "replay_pool": replay_pool,
                    "round_logs": round_logs,
                    "interaction_logs": interaction_logs,
                    "saved_checkpoints": {str(k): v for k, v in saved_checkpoints.items()},
                    "py_rng_state": rng.getstate(),
                    "torch_rng_state": torch.get_rng_state(),
                },
                resume_file,
            )

        if round_idx % 10 == 0 or round_idx == len(active_queries):
            print(
                f"[{method}] r{round_idx:03d}/{len(active_queries)} "
                f"loss={round_metrics['loss']:.4f} sdpo={round_metrics['loss_sdpo']:.4f} "
                f"dpo={round_metrics['loss_dpo']:.4f} kl={round_metrics['loss_kl']:.4f} "
                f"gnorm={round_metrics['grad_norm']:.3f} m5={round_metrics['m5_weight']:.2f} "
                f"api={user_client.api_calls_made} hits={user_client.cache.hits}",
                flush=True,
            )

    if uses_m3:
        (out_path / "final_rubric.txt").write_text(memory.current_rubric + "\n", encoding="utf-8")

    m5_vals = [r["m5_weight"] for r in round_logs if r["rubric_active"] and r["updated"]]
    summary = {
        "method": method,
        "attribute": attribute,
        "rollout_mode": rollout_mode,
        "n_rounds": len(active_queries),
        "critique_every": critique_every if method == "sdpo_sparse_nlf" else (1 if uses_m3 else 0),
        "m3_update_rounds": list(m3_rounds) if uses_m3 else [],
        "m3_update_comment_counts": list(m3_update_comment_counts) if (uses_m3 and m3_update_comment_counts is not None) else None,
        "m3_anchor_comments": int(m3_anchor_comments) if uses_m3 else 0,
        "m3_factuality_guardrail": bool(m3_factuality_guardrail) if uses_m3 else False,
        "memory_mode": memory_mode if uses_m3 else "none",
        "verified_m3": bool(verified_m3) if uses_m3 else False,
        "shift_round": int(shift_round),
        "shift_attribute": shift_attribute,
        "shift_events": list(getattr(memory, "shift_events", [])),
        "eviction_events": list(getattr(memory, "eviction_events", [])),
        "anchor_kl_file": anchor_kl_file,
        "m3_updates_attempted": len(memory.history),
        "m3_updates_accepted": sum(1 for h in memory.history if h["accepted"]),
        "final_rubric": memory.current_rubric,
        "lr": lr,
        "lr_schedule": lr_schedule,
        "min_lr_ratio": min_lr_ratio,
        "beta_kl": beta_kl,
        "dpo_mode": dpo_mode,
        "beta_dpo_norm": beta_dpo_norm,
        "lambda_dpo": lambda_dpo,
        "m5_gate_mode": m5_gate_mode,
        "m5_threshold": m5_threshold,
        "include_eos": include_eos,
        "seed": seed,
        "user_model": user_client.model,
        "api_calls_made_this_process": user_client.api_calls_made,
        "api_cache_hits_this_process": user_client.cache.hits,
        "nonempty_critiques": sum(1 for row in interaction_logs if row["critique_comment"]),
        "valid_ab_labels": sum(1 for row in interaction_logs if row["label"] in (0, 1)),
        "mean_m5_weight": (sum(m5_vals) / len(m5_vals)) if m5_vals else None,
        "mean_grad_norm_last20": (
            sum(r["grad_norm"] for r in round_logs[-20:]) / min(20, len(round_logs)) if round_logs else None
        ),
        "param_counts": count_parameters(model),
        "saved_checkpoints": {str(k): v for k, v in sorted(saved_checkpoints.items())},
        "elapsed_sec": time.perf_counter() - started,
    }
    (out_path / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1B true on-policy online closed-loop LoRA trainer")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--method", choices=ONLINE_METHOD_CHOICES, required=True)
    parser.add_argument("--rollout_mode", choices=ROLLOUT_MODE_CHOICES, default="mixed_support")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--api_cache_dir", default=None)
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--api_sleep_time", type=float, default=0.25)
    parser.add_argument("--critique_every", type=int, default=4)
    parser.add_argument("--m3_update_rounds", default="")
    parser.add_argument("--m3_update_comment_counts", default="")
    parser.add_argument("--m3_anchor_comments", type=int, default=8)
    parser.add_argument("--m3_factuality_guardrail", action="store_true")
    parser.add_argument("--m3_max_rules", type=int, default=4)
    parser.add_argument("--m3_max_tokens", type=int, default=100)
    parser.add_argument("--memory_mode", choices=MEMORY_MODE_CHOICES, default="fixed_anchor")
    parser.add_argument("--verified_m3", action="store_true")
    parser.add_argument("--verified_k", type=int, default=4)
    parser.add_argument("--embedder_path", default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--stm_capacity", type=int, default=10)
    parser.add_argument("--ltm_capacity", type=int, default=5)
    parser.add_argument("--ltm_promote_count", type=int, default=3)
    parser.add_argument("--stm_merge_threshold", type=float, default=0.78)
    parser.add_argument("--shift_window", type=int, default=6)
    parser.add_argument("--shift_threshold", type=int, default=5)
    parser.add_argument("--shift_round", type=int, default=0)
    parser.add_argument("--shift_attribute", default="")
    parser.add_argument("--anchor_kl_file", default="")
    parser.add_argument("--anchor_kl_weight", type=float, default=None)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lr_schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--min_lr_ratio", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--steps_per_round", type=int, default=2)
    parser.add_argument("--replay_k", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--dpo_mode", choices=("normalized", "sum"), default="normalized")
    parser.add_argument("--beta_dpo", type=float, default=0.1)
    parser.add_argument("--beta_dpo_norm", type=float, default=2.0)
    parser.add_argument("--lambda_dpo", type=float, default=0.05)
    parser.add_argument("--beta_kl", type=float, default=0.015)
    parser.add_argument("--m5_gate_mode", choices=("hard", "soft", "none"), default="hard")
    parser.add_argument("--m5_threshold", type=float, default=0.02)
    parser.add_argument("--no_include_eos", action="store_true")
    parser.add_argument("--rollout_temperature", type=float, default=0.7)
    parser.add_argument("--rollout_top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--save_rounds", default="0,10,20,40,60,100")
    parser.add_argument("--resume_every", type=int, default=1)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--max_rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    queries = load_training_queries(
        args.data_file,
        args.training_queries,
        num_rounds=args.max_rounds,
        seed=args.seed,
    )
    cache_dir = args.api_cache_dir or str(Path(args.output_dir) / "api_cache")
    user_client = OnlineUserClient(
        model=args.user_model,
        base_url=args.api_base_url,
        cache_dir=cache_dir,
        sleep_time=args.api_sleep_time,
    )
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    m3_rounds = parse_save_rounds(args.m3_update_rounds) if args.m3_update_rounds.strip() else None
    m3_comment_counts = (
        parse_save_rounds(args.m3_update_comment_counts)
        if args.m3_update_comment_counts.strip()
        else None
    )
    summary = run_online_training(
        model,
        tokenizer,
        queries,
        user_client,
        args.output_dir,
        attribute=args.attribute,
        method=args.method,
        rollout_mode=args.rollout_mode,
        critique_every=args.critique_every,
        m3_update_rounds=m3_rounds,
        m3_update_comment_counts=m3_comment_counts,
        m3_anchor_comments=args.m3_anchor_comments,
        m3_factuality_guardrail=args.m3_factuality_guardrail,
        m3_max_rules=args.m3_max_rules,
        m3_max_tokens=args.m3_max_tokens,
        memory_mode=args.memory_mode,
        verified_m3=args.verified_m3,
        verified_k=args.verified_k,
        embedder_path=args.embedder_path,
        stm_capacity=args.stm_capacity,
        ltm_capacity=args.ltm_capacity,
        ltm_promote_count=args.ltm_promote_count,
        stm_merge_threshold=args.stm_merge_threshold,
        shift_window=args.shift_window,
        shift_threshold=args.shift_threshold,
        shift_round=args.shift_round,
        shift_attribute=args.shift_attribute,
        anchor_kl_file=args.anchor_kl_file,
        anchor_kl_weight=args.anchor_kl_weight,
        lr=args.lr,
        lr_schedule=args.lr_schedule,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        steps_per_round=args.steps_per_round,
        replay_k=args.replay_k,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        topk=args.topk,
        dpo_mode=args.dpo_mode,
        beta_dpo=args.beta_dpo,
        beta_dpo_norm=args.beta_dpo_norm,
        lambda_dpo=args.lambda_dpo,
        beta_kl=args.beta_kl,
        m5_gate_mode=args.m5_gate_mode,
        m5_threshold=args.m5_threshold,
        include_eos=not args.no_include_eos,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        max_new_tokens=args.max_new_tokens,
        save_rounds=parse_save_rounds(args.save_rounds),
        resume_every=args.resume_every,
        resume=not args.no_resume,
        seed=args.seed,
        max_rounds=args.max_rounds,
    )
    print(json.dumps({"output_dir": args.output_dir, **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
