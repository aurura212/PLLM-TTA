"""Phase 1B Stage 1B-0 (Zero-API): M3 induction check, KL/Cosine/Mixed-Support ablation,
normalized DPO + M5 gating verification, merged-LoRA speed audit, and concise anti-prior probe.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
from tqdm import tqdm

from judger import PREFERENCE_ATTRIBUTES
from rm_eval import (
    DEFAULT_MODEL_PATH as DEFAULT_ARMORM_PATH,
    PersonalizationRMEvaluator,
    SCORE_FIELD,
    compare_scores,
    make_score_rows,
    summarize_scores,
)
from tta_sdpo.diag_teacher import (
    ALLOWED_MODEL,
    DEFAULT_PREFERENCES,
    GUIDELINE_INDUCED,
    SYSTEM_PROMPT,
    align_response,
    load_preferences,
    score_samples,
    summarize_rows as summarize_diag,
    teacher_user,
    to_builtin,
)
from tta_sdpo.eval_offline import (
    DEFAULT_DATA_FILE,
    DEFAULT_TPOP_CHOICE,
    DEFAULT_TPOP_CRITIQUE,
    DEFAULT_TRAINING_QUERIES,
    compute_text_health,
    extract_tpop_scores,
    split_questions,
)
from tta_sdpo.lora import (
    count_parameters,
    disable_lora,
    inject_lora,
    iter_lora_modules,
    load_lora_checkpoint,
    lora_parameters,
    merge_lora,
    save_lora_checkpoint,
    unmerge_lora,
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
from tta_sdpo.rubric_memory import DEFAULT_M3_UPDATE_ROUNDS, RubricMemory
from tta_sdpo.train_offline import load_base_model

OVERALL_SCORE_FIELD = "armorm_overall_score"
CONCISE_PROBE_GUIDELINE = (
    "- Answer directly in 1 to 3 concise sentences.\n"
    "- Eliminate preambles, filler phrases, and repetitive background.\n"
    "- Keep only the core answer or essential actionable points."
)
PHASE1A_NLF_R060_SCORES = "outputs/phase1a_offline/eval_unseen/scores/nlf_only_r060.jsonl"
PHASE1A_NLF_R100_SCORES = "outputs/phase1a_offline/eval_unseen/scores/nlf_only_r100.jsonl"


def reset_lora_weights(model, seed: int = 42) -> None:
    """Deterministically reset all LoRA weights to fresh initialization (B=0)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for _, module in iter_lora_modules(model):
            if module.merged:
                module.unmerge()
            torch.nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            module.lora_B.zero_()


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.2,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine
    raise ValueError(f"Unknown lr_schedule: {schedule!r}")


def load_stream_with_comments(data_file: str | Path, attribute: str = "creative") -> list[dict]:
    """Load the 100-round offline interaction stream preserving arrival order and critique comments."""
    instruction = PREFERENCE_ATTRIBUTES[attribute]
    records: list[dict] = []
    with Path(data_file).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            y1 = raw.get("y1") or ""
            y2 = raw.get("y2") or ""
            pos1 = y1.find(instruction)
            pos2 = y2.find(instruction)
            label = raw.get("label")
            if pos1 < 0 or pos2 < 0 or label not in (0, 1):
                continue
            query = y1[:pos1].strip()
            r1 = y1[pos1 + len(instruction) :].strip()
            r2 = y2[pos2 + len(instruction) :].strip()
            if not query or not r1 or not r2:
                continue
            critique = raw.get("critique") or {}
            comment = (critique.get("comment") or "").strip()
            records.append(
                {
                    "id": int(raw.get("query_index", line_number - 1)),
                    "query": query,
                    "r1": r1,
                    "r2": r2,
                    "label": int(label),
                    "comment": comment,
                }
            )
    records.sort(key=lambda item: item["id"])
    return records


@torch.inference_mode()
def sample_rollouts(
    model,
    tokenizer,
    user_text: str,
    *,
    num_return_sequences: int = 1,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 128,
    use_base: bool = False,
) -> list[str]:
    """Sample one or more responses from current policy (or frozen base when use_base=True)."""
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = encoded["input_ids"].shape[1]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    was_training = model.training
    model.eval()
    try:
        if use_base:
            with disable_lora(model):
                generated = model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_return_sequences,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
        else:
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
    finally:
        if was_training:
            model.train()

    texts: list[str] = []
    for row in generated[:, prompt_len:]:
        seq = row.tolist()
        if eos_id is not None and eos_id in seq:
            seq = seq[: seq.index(eos_id)]
        text = tokenizer.decode(seq, skip_special_tokens=True).strip()
        texts.append(text)
    return texts


def _response_logits(model, aligned: dict, device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def _align_pair_dynamic(
    tokenizer,
    query: str,
    response: str,
    guideline: str,
    *,
    teacher_mode: str = "guideline_induced",
    comment: str = "",
    include_eos: bool = True,
) -> tuple[dict, dict | None]:
    stu = align_response(tokenizer, query, response, include_eos=include_eos)
    if teacher_mode == "turn_critique":
        if not comment:
            return stu, None
        t_user = teacher_user(query, comment=comment, mode="turn_critique")
    else:
        if not guideline:
            return stu, None
        t_user = teacher_user(query, guideline=guideline, mode="guideline_induced")
    tea = align_response(tokenizer, t_user, response, include_eos=include_eos)
    if tea["response_ids"] != stu["response_ids"]:
        raise AssertionError("Student/teacher response tokenization mismatch")
    return stu, tea


def compute_stage1b_sample_losses(
    model,
    tokenizer,
    sample: dict,
    *,
    guideline: str,
    method: str,
    device: torch.device,
    teacher_mode: str = "guideline_induced",
    topk: int = 100,
    dpo_mode: str = "normalized",
    beta_dpo: float = 0.1,
    beta_dpo_norm: float = 2.0,
    lambda_dpo: float = 0.5,
    beta_kl: float = 0.02,
    m5_gate_mode: str = "hard",
    m5_threshold: float = 0.02,
    m5_temperature: float = 0.05,
    include_eos: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Phase 1B per-sample loss with dynamic rubric P_u^(t), norm-DPO, and M5 gating."""
    comment = str(sample.get("comment") or "").strip()
    has_teacher = bool(comment) if teacher_mode == "turn_critique" else bool(guideline)
    use_sdpo = method in ("nlf_only", "sdpo_hybrid") and has_teacher
    use_dpo = method in ("online_dpo", "sdpo_hybrid")

    if method == "nlf_only":
        texts = [t for t in sample["distill_responses"] if t and t.strip()]
        roles = [(f"r{i}", txt) for i, txt in enumerate(texts)]
    else:
        roles = [("win", sample["win_text"]), ("lose", sample["lose_text"])]

    jsd_terms = []
    kl_terms = []
    policy_lps = {}
    ref_lps = {}
    cached_ref_logits = {}
    cached_tea_logits = {}
    cached_resp_ids = {}

    for role, text in roles:
        stu_aligned, tea_aligned = _align_pair_dynamic(
            tokenizer,
            sample["query"],
            text,
            guideline if use_sdpo else "",
            teacher_mode=teacher_mode,
            comment=comment if use_sdpo else "",
            include_eos=include_eos,
        )
        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, stu_aligned, device)
            teacher_logits = (
                _response_logits(model, tea_aligned, device) if (use_sdpo and tea_aligned is not None) else None
            )
            if use_dpo:
                if dpo_mode == "normalized":
                    ref_lps[role] = sequence_mean_logprob(ref_logits, stu_aligned["response_ids"])
                else:
                    ref_lps[role] = sequence_sum_logprob(ref_logits, stu_aligned["response_ids"])
            if use_dpo and use_sdpo and teacher_logits is not None:
                cached_ref_logits[role] = ref_logits
                cached_tea_logits[role] = teacher_logits
                cached_resp_ids[role] = stu_aligned["response_ids"]

        policy_logits = _response_logits(model, stu_aligned, device)
        if use_dpo:
            if dpo_mode == "normalized":
                policy_lps[role] = sequence_mean_logprob(policy_logits, stu_aligned["response_ids"])
            else:
                policy_lps[role] = sequence_sum_logprob(policy_logits, stu_aligned["response_ids"])
        if use_sdpo and teacher_logits is not None:
            jsd_terms.append(student_teacher_topk_jsd(policy_logits, teacher_logits, topk=topk))
        if beta_kl > 0:
            kl_terms.append(topk_kl_anchor(policy_logits, ref_logits, topk=topk))

    zero = torch.zeros((), device=device, dtype=torch.float32)
    loss_sdpo = torch.stack(jsd_terms).mean() if jsd_terms else zero
    loss_kl = torch.stack(kl_terms).mean() if kl_terms else zero

    adv_margin = 0.0
    m5_weight = 1.0
    if use_dpo:
        if dpo_mode == "normalized":
            raw_dpo = normalized_dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo_norm
            )
        else:
            raw_dpo = dpo_loss(
                policy_lps["win"], policy_lps["lose"], ref_lps["win"], ref_lps["lose"], beta=beta_dpo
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
        weight = lambda_dpo if method == "sdpo_hybrid" else 1.0
        total = total + weight * loss_dpo
    if beta_kl > 0:
        total = total + beta_kl * loss_kl

    return total, {
        "loss": float(total.detach()),
        "loss_sdpo": float(loss_sdpo.detach()),
        "loss_dpo": float(loss_dpo.detach()),
        "loss_kl": float(loss_kl.detach()),
        "adv_margin": float(adv_margin),
        "m5_weight": float(m5_weight),
    }


def run_0a_m3_diag(model, tokenizer, data_file: str | Path, output_dir: Path) -> dict:
    """Task 0A: Causal local-7B M3 induction on 100 real critiques + Phase-0 held-out scoring."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_stream_with_comments(data_file, attribute="creative")
    memory = RubricMemory(update_rounds=DEFAULT_M3_UPDATE_ROUNDS)

    snapshots: dict[int, str] = {}
    for round_idx, rec in enumerate(records, start=1):
        memory.add_comment(rec["comment"])
        upd = memory.maybe_update(round_idx, model, tokenizer)
        if upd is not None:
            snapshots[round_idx] = upd["rubric"]
            print(
                f"[0A:M3] round={round_idx:03d} accepted={upd['accepted']} "
                f"reason={upd['reason']} raw_rules={upd.get('n_raw_rules')} "
                f"rules={upd['n_rules']} tok={upd['approx_tokens']}",
                flush=True,
            )
            print(upd["rubric"], flush=True)

    memory.save_history(output_dir / "rubric_history.jsonl")

    # Strictly held-out evaluation on records[20:] (80 pairs) using only rubrics induced at t <= 20
    heldout_samples, _ = load_preferences(
        data_file, attribute="creative", split_offset=20, teacher_mode="guideline_induced"
    )

    eval_targets: list[tuple[str, str]] = [("manual_guideline_induced", GUIDELINE_INDUCED)]
    for t in (3, 6, 10, 15, 20):
        if t in snapshots and snapshots[t]:
            eval_targets.append((f"auto_m3_r{t:03d}", snapshots[t]))

    diag_results = {}
    for name, rubric_text in eval_targets:
        overridden = [{**s, "guideline": rubric_text} for s in heldout_samples]
        with disable_lora(model):
            rows, table, revisions = score_samples(
                model, tokenizer, overridden, teacher_mode="guideline_induced", topk=100
            )
        summary = to_builtin(summarize_diag(rows, table, revisions))
        summary["rubric"] = rubric_text
        diag_results[name] = summary
        print(
            f"[0A:eval:{name}] acc_sdpo_adv={summary['acc_sdpo_adv']:.4f} "
            f"auc_sdpo_adv={summary['auc_sdpo_adv']:.4f} "
            f"margin={summary['mean_margin_adv']:.4f} topk_mass={summary['topk_mass_mean']:.4f}",
            flush=True,
        )

    out = {
        "n_records": len(records),
        "n_updates_attempted": len(memory.history),
        "n_updates_accepted": sum(1 for h in memory.history if h["accepted"]),
        "update_audit": [
            {
                "round": h["round"],
                "accepted": h["accepted"],
                "reason": h["reason"],
                "n_raw_rules": h.get("n_raw_rules"),
                "n_rules": h["n_rules"],
                "approx_tokens": h["approx_tokens"],
            }
            for h in memory.history
        ],
        "snapshots": {str(k): v for k, v in sorted(snapshots.items())},
        "final_rubric_r100": memory.current_rubric,
        "heldout_80_diag": diag_results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out


def train_stage1b0_run(
    model,
    tokenizer,
    records: list[dict],
    output_dir: Path,
    *,
    run_name: str,
    method: str,
    rollout_mode: str = "offline",
    rubric_source: str = "induced",
    replay_rubric_mode: str = "latest",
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
    lambda_dpo: float = 0.5,
    beta_kl: float = 0.02,
    m5_gate_mode: str = "hard",
    m5_threshold: float = 0.02,
    include_eos: bool = True,
    rollout_temperature: float = 0.7,
    rollout_top_p: float = 0.9,
    max_new_tokens: int = 128,
    save_rounds: tuple[int, ...] = (40, 60, 100),
    seed: int = 42,
    precomputed_m3_snapshots: dict[int, str] | None = None,
) -> dict:
    """Run one 100-round Stage 1B-0 experiment with deterministic LoRA reset."""
    started = time.perf_counter()
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    reset_lora_weights(model, seed=seed)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device

    params = lora_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = len(records) * steps_per_round
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step, total_steps, warmup_steps, schedule=lr_schedule, min_lr_ratio=min_lr_ratio
        ),
    )

    if replay_rubric_mode not in ("latest", "stale"):
        raise ValueError(f"Unknown replay_rubric_mode: {replay_rubric_mode!r}")

    if rubric_source == "auto_m3":
        memory = RubricMemory(update_rounds=DEFAULT_M3_UPDATE_ROUNDS)
        current_guideline = ""
        teacher_mode = "guideline_induced"
    elif rubric_source == "turn_critique":
        memory = None
        current_guideline = ""
        teacher_mode = "turn_critique"
    elif rubric_source == "induced":
        memory = None
        current_guideline = GUIDELINE_INDUCED
        teacher_mode = "guideline_induced"
    else:
        raise ValueError(f"Unknown rubric_source: {rubric_source!r}")

    save_set = set(save_rounds)
    saved_checkpoints: dict[int, str] = {}
    replay_pool: list[dict] = []
    round_logs: list[dict] = []
    rollout_records: list[dict] = []

    model.train()
    for round_idx, rec in enumerate(records, start=1):
        # Strictly causal M3 update using ONLY comments up to current round.
        if memory is not None:
            memory.add_comment(rec["comment"])
            if precomputed_m3_snapshots is not None and round_idx in precomputed_m3_snapshots:
                if precomputed_m3_snapshots[round_idx]:
                    current_guideline = precomputed_m3_snapshots[round_idx]
                    memory.current_rubric = current_guideline
                    memory.pending_comments.clear()
            else:
                upd = memory.maybe_update(round_idx, model, tokenizer)
                if upd is not None and upd["accepted"]:
                    current_guideline = upd["rubric"]

        has_teacher_signal = bool(rec["comment"]) if teacher_mode == "turn_critique" else bool(current_guideline)

        # Build trajectories according to rollout_mode.
        if rollout_mode == "offline":
            distill_responses = [rec["r1"], rec["r2"]]
        elif rollout_mode == "student_onpolicy":
            distill_responses = sample_rollouts(
                model,
                tokenizer,
                rec["query"],
                num_return_sequences=2,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            distill_responses = [t if t else rec["r1"] for t in distill_responses]
        elif rollout_mode == "teacher_only":
            if has_teacher_signal:
                t_prompt = teacher_user(
                    rec["query"],
                    guideline=current_guideline,
                    comment=rec["comment"],
                    mode=teacher_mode,
                )
                sampled = sample_rollouts(
                    model,
                    tokenizer,
                    t_prompt,
                    num_return_sequences=2,
                    temperature=rollout_temperature,
                    top_p=rollout_top_p,
                    max_new_tokens=max_new_tokens,
                    use_base=True,
                )
                distill_responses = [t if t else fallback for t, fallback in zip(sampled, (rec["r1"], rec["r2"]))]
            else:
                distill_responses = [rec["r1"], rec["r2"]]
        elif rollout_mode == "mixed_support":
            stu_resp = sample_rollouts(
                model,
                tokenizer,
                rec["query"],
                num_return_sequences=1,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )[0]
            if not stu_resp:
                stu_resp = rec["r1"]
            if has_teacher_signal:
                t_prompt = teacher_user(
                    rec["query"],
                    guideline=current_guideline,
                    comment=rec["comment"],
                    mode=teacher_mode,
                )
                tea_resp = sample_rollouts(
                    model,
                    tokenizer,
                    t_prompt,
                    num_return_sequences=1,
                    temperature=rollout_temperature,
                    top_p=rollout_top_p,
                    max_new_tokens=max_new_tokens,
                    use_base=True,
                )[0]
                distill_responses = [stu_resp, tea_resp] if tea_resp else [stu_resp]
            else:
                distill_responses = [stu_resp]
        else:
            raise ValueError(f"Unknown rollout_mode: {rollout_mode!r}")

        win_text = rec["r1"] if rec["label"] == 0 else rec["r2"]
        lose_text = rec["r2"] if rec["label"] == 0 else rec["r1"]
        sample_entry = {
            "id": rec["id"],
            "query": rec["query"],
            "distill_responses": distill_responses,
            "win_text": win_text,
            "lose_text": lose_text,
            "comment": rec["comment"],
            "rubric_at_creation": current_guideline,
        }
        if rollout_mode != "offline":
            rollout_records.append(
                {
                    "round": round_idx,
                    "id": rec["id"],
                    "guideline_active": has_teacher_signal,
                    "responses": distill_responses,
                }
            )

        round_metrics = {
            "round": round_idx,
            "id": rec["id"],
            "loss": 0.0,
            "loss_sdpo": 0.0,
            "loss_dpo": 0.0,
            "loss_kl": 0.0,
            "grad_norm": 0.0,
            "adv_margin": 0.0,
            "m5_weight": 0.0,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "guideline_active": has_teacher_signal,
        }

        can_train = (method != "nlf_only") or has_teacher_signal
        if can_train:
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
                    item_guideline = (
                        item.get("rubric_at_creation", "")
                        if replay_rubric_mode == "stale"
                        else current_guideline
                    )
                    sample_loss, stats = compute_stage1b_sample_losses(
                        model,
                        tokenizer,
                        item,
                        guideline=item_guideline,
                        method=method,
                        device=device,
                        teacher_mode=teacher_mode,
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
                    (sample_loss * scale).backward()
                    for k in step_stats:
                        step_stats[k] += stats[k] * scale

                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
                optimizer.step()
                scheduler.step()
                for k in step_stats:
                    round_metrics[k] += step_stats[k] / steps_per_round
                round_metrics["grad_norm"] += grad_norm / steps_per_round
        else:
            # Cold-start rounds before M3 produces first rubric: advance scheduler smoothly or keep step.
            pass

        replay_pool.append(sample_entry)
        round_logs.append(round_metrics)

        if round_idx in save_set:
            ckpt_path = save_lora_checkpoint(
                model,
                ckpt_dir / f"round_{round_idx:03d}.pt",
                metadata={
                    "round": round_idx,
                    "run_name": run_name,
                    "method": method,
                    "rollout_mode": rollout_mode,
                    "rubric_source": rubric_source,
                    "rubric": current_guideline,
                },
            )
            saved_checkpoints[round_idx] = str(ckpt_path)

        if round_idx % 10 == 0 or round_idx == len(records):
            print(
                f"[{run_name}] r{round_idx:03d}/{len(records)} "
                f"loss={round_metrics['loss']:.4f} sdpo={round_metrics['loss_sdpo']:.4f} "
                f"dpo={round_metrics['loss_dpo']:.4f} kl={round_metrics['loss_kl']:.4f} "
                f"gnorm={round_metrics['grad_norm']:.3f} m5={round_metrics['m5_weight']:.2f}",
                flush=True,
            )

    with (output_dir / "train_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in round_logs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if rollout_records:
        with (output_dir / "rollouts.jsonl").open("w", encoding="utf-8") as handle:
            for row in rollout_records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if memory is not None and memory.history:
        memory.save_history(output_dir / "rubric_history.jsonl")

    m5_weights = [r["m5_weight"] for r in round_logs if r["guideline_active"]]
    summary = {
        "run_name": run_name,
        "method": method,
        "rollout_mode": rollout_mode,
        "rubric_source": rubric_source,
        "replay_rubric_mode": replay_rubric_mode,
        "lr": lr,
        "lr_schedule": lr_schedule,
        "min_lr_ratio": min_lr_ratio,
        "beta_kl": beta_kl,
        "dpo_mode": dpo_mode,
        "beta_dpo": beta_dpo,
        "beta_dpo_norm": beta_dpo_norm,
        "lambda_dpo": lambda_dpo,
        "m5_gate_mode": m5_gate_mode,
        "m5_threshold": m5_threshold,
        "include_eos": include_eos,
        "seed": seed,
        "param_counts": count_parameters(model),
        "final_rubric": current_guideline,
        "saved_checkpoints": {str(k): v for k, v in sorted(saved_checkpoints.items())},
        "final_loss": round_logs[-1]["loss"],
        "final_loss_sdpo": round_logs[-1]["loss_sdpo"],
        "final_loss_dpo": round_logs[-1]["loss_dpo"],
        "final_loss_kl": round_logs[-1]["loss_kl"],
        "mean_grad_norm_last20": sum(r["grad_norm"] for r in round_logs[-20:]) / min(20, len(round_logs)),
        "mean_m5_weight": (sum(m5_weights) / len(m5_weights)) if m5_weights else None,
        "elapsed_sec": time.perf_counter() - started,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


@torch.inference_mode()
def generate_batched_custom(
    model,
    tokenizer,
    questions,
    *,
    prompt_fn,
    batch_size: int = 32,
    max_new_tokens: int = 128,
    desc: str = "Generate",
) -> tuple[list[dict], dict]:
    """Batched greedy generation supporting arbitrary custom prompt formatter."""
    started = time.perf_counter()
    device = next(model.parameters()).device
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    model.eval()
    rows: list[dict] = []
    token_lengths: list[int] = []
    eos_stopped: list[bool] = []
    try:
        for start in tqdm(range(0, len(questions), batch_size), desc=desc, leave=False):
            chunk = questions[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_fn(q.query)},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in chunk
            ]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            prompt_width = encoded["input_ids"].shape[1]
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
            gen_ids = generated[:, prompt_width:]
            for question, seq in zip(chunk, gen_ids):
                seq_list = seq.tolist()
                if eos_id is not None and eos_id in seq_list:
                    stop_idx = seq_list.index(eos_id)
                    stopped = True
                    trimmed = seq_list[:stop_idx]
                else:
                    stopped = False
                    trimmed = seq_list
                text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                token_lengths.append(len(trimmed))
                eos_stopped.append(stopped)
                rows.append({"question_id": question.question_id, "query": question.query, "response": text})
    finally:
        tokenizer.padding_side = prev_padding_side

    elapsed = time.perf_counter() - started
    health = compute_text_health([r["response"] for r in rows], token_lengths, eos_stopped)
    health["gen_elapsed_sec"] = elapsed
    health["ms_per_query"] = (elapsed * 1000.0 / len(rows)) if rows else None
    return rows, health


def score_groups_with_overall(
    evaluator: PersonalizationRMEvaluator,
    *groups: list[dict],
    bare_prompt: bool = False,
) -> list[list[dict]]:
    """Score groups with ArmoRM, recording both attribute instruction_following and gated overall score."""
    preference = PREFERENCE_ATTRIBUTES.get(
        evaluator.attribute, f"Your answer should be {evaluator.attribute} as much as possible."
    )
    inputs = list(
        dict.fromkeys(
            (row["query"], row["response"])
            for group in groups
            for row in group
            if row["response"] is not None
        )
    )
    scores_if: dict[tuple[str, str], float | None] = {}
    scores_overall: dict[tuple[str, str], float | None] = {}
    desc_tag = "bare" if bare_prompt else evaluator.attribute
    for batch in tqdm(evaluator.divide_data_batch(inputs), desc=f"ArmoRM ({desc_tag})"):
        messages = [
            [
                {"role": "user", "content": query if bare_prompt else f"{query} {preference}"},
                {"role": "assistant", "content": response},
            ]
            for query, response in batch
        ]
        batch_input = [
            evaluator.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in messages
        ]
        encoded = evaluator.tokenizer(
            batch_input,
            padding=True,
            truncation=True,
            add_special_tokens=True,
            max_length=1024,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = evaluator.rmodel(
                input_ids=encoded.input_ids.to(evaluator.device),
                attention_mask=encoded.attention_mask.to(evaluator.device),
            )
            if_list = output.rewards[:, 6].cpu().float().tolist()
            ov_list = output.score.cpu().float().tolist()
        for key, s_if, s_ov in zip(batch, if_list, ov_list):
            scores_if[key] = float(s_if) if math.isfinite(s_if) else None
            scores_overall[key] = float(s_ov) if math.isfinite(s_ov) else None

    scored_groups: list[list[dict]] = []
    for group in groups:
        scored_rows = []
        for row in group:
            key = (row["query"], row["response"])
            s_if = scores_if.get(key)
            s_ov = scores_overall.get(key)
            scored_rows.append(
                {
                    **row,
                    "status": "scored" if s_if is not None else row["status"],
                    SCORE_FIELD: s_if,
                    OVERALL_SCORE_FIELD: s_ov,
                }
            )
        scored_groups.append(scored_rows)
    return scored_groups


def _mean_overall(rows: list[dict]) -> float | None:
    vals = [r[OVERALL_SCORE_FIELD] for r in rows if isinstance(r.get(OVERALL_SCORE_FIELD), (int, float))]
    return (sum(vals) / len(vals)) if vals else None


def run_all_stage1b0(args) -> None:
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records = load_stream_with_comments(args.data_file, attribute="creative")
    unseen_questions = split_questions(args.eval_data_file, args.training_queries, split="unseen")
    print(f"[stage1b0] train_records={len(records)} unseen_questions={len(unseen_questions)}", flush=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    # ------------------------------------------------------------------
    # 0A: M3 local-7B auto-induction & Phase-0 held-out 80-pair diagnostic
    # ------------------------------------------------------------------
    dir_0a = out_root / "0a_m3_diag"
    if (dir_0a / "summary.json").is_file() and args.resume:
        m3_summary = json.loads((dir_0a / "summary.json").read_text(encoding="utf-8"))
        print("[stage1b0] Reusing cached 0A M3 summary", flush=True)
    else:
        print("\n=== Stage 1B-0A: M3 Local-7B Auto-Induction Diagnostic ===", flush=True)
        m3_summary = run_0a_m3_diag(model, tokenizer, args.data_file, dir_0a)

    m3_snapshots = {int(k): v for k, v in m3_summary["snapshots"].items()}
    final_auto_m3_rubric = m3_summary["final_rubric_r100"]

    # ------------------------------------------------------------------
    # 0B & 0C: 7 targeted zero-API training runs on creative (100 rounds)
    # ------------------------------------------------------------------
    run_configs = [
        # 0B: KL + Cosine LR + Trajectory Support + Causal Auto-M3
        dict(
            run_name="off_kl002_cos",
            method="nlf_only",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="off_kl001_cos",
            method="nlf_only",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.01,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="stu_onpolicy_kl002",
            method="nlf_only",
            rollout_mode="student_onpolicy",
            rubric_source="induced",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="mixed_support_kl002",
            method="nlf_only",
            rollout_mode="mixed_support",
            rubric_source="induced",
            beta_kl=0.02,
            save_rounds=(40, 60, 100),
        ),
        dict(
            run_name="mixed_auto_m3_kl002",
            method="nlf_only",
            rollout_mode="mixed_support",
            rubric_source="auto_m3",
            beta_kl=0.02,
            save_rounds=(10, 20, 40, 60, 100),
            precomputed_m3_snapshots=m3_snapshots,
        ),
        # 0C: Length-normalized DPO + M5 consistency gating
        dict(
            run_name="hybrid_norm_nogate",
            method="sdpo_hybrid",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            lambda_dpo=0.5,
            m5_gate_mode="none",
            save_rounds=(60, 100),
        ),
        dict(
            run_name="hybrid_norm_m5",
            method="sdpo_hybrid",
            rollout_mode="offline",
            rubric_source="induced",
            beta_kl=0.02,
            dpo_mode="normalized",
            beta_dpo_norm=2.0,
            lambda_dpo=0.5,
            m5_gate_mode="hard",
            m5_threshold=0.02,
            save_rounds=(60, 100),
        ),
    ]

    train_summaries = {}
    for cfg in run_configs:
        rname = cfg["run_name"]
        rdir = out_root / "runs" / rname
        if (rdir / "train_summary.json").is_file() and args.resume:
            print(f"[stage1b0] Reusing cached training run {rname}", flush=True)
            train_summaries[rname] = json.loads((rdir / "train_summary.json").read_text(encoding="utf-8"))
        else:
            print(f"\n=== Stage 1B-0B/0C Training: {rname} ===", flush=True)
            train_summaries[rname] = train_stage1b0_run(
                model,
                tokenizer,
                records,
                rdir,
                lr=args.lr,
                lr_schedule="cosine",
                min_lr_ratio=0.2,
                include_eos=True,
                seed=args.seed,
                **cfg,
            )

    # ------------------------------------------------------------------
    # Generate creative unseen responses (448 queries) + merged LoRA audit
    # ------------------------------------------------------------------
    print("\n=== Stage 1B-0B/0C Generation on 448 Unseen Creative Queries ===", flush=True)
    eval_creative_dir = out_root / "0bc_eval_creative"
    (eval_creative_dir / "responses").mkdir(parents=True, exist_ok=True)
    (eval_creative_dir / "scores").mkdir(parents=True, exist_ok=True)

    bare_fn = lambda q: q
    auto_m3_fn = lambda q: teacher_user(q, guideline=final_auto_m3_rubric, mode="guideline_induced")
    oracle_icl_fn = lambda q: teacher_user(q, guideline=GUIDELINE_INDUCED, mode="guideline_induced")

    eval_specs: list[dict] = [
        {"name": "base_zeroshot", "ckpt": "base", "prompt_fn": bare_fn, "merge": False},
        {"name": "online_icl_auto_m3", "ckpt": "base", "prompt_fn": auto_m3_fn, "merge": False},
        {"name": "oracle_icl_manual", "ckpt": "base", "prompt_fn": oracle_icl_fn, "merge": False},
    ]
    for cfg in run_configs:
        rname = cfg["run_name"]
        for rnd in cfg["save_rounds"]:
            ckpt = str(out_root / "runs" / rname / "checkpoints" / f"round_{rnd:03d}.pt")
            eval_specs.append({"name": f"{rname}_r{rnd:03d}", "ckpt": ckpt, "prompt_fn": bare_fn, "merge": False})
    # Synergy + merged-LoRA deployment latency check on mixed_auto_m3_kl002@R100
    m3_r100_ckpt = str(out_root / "runs" / "mixed_auto_m3_kl002" / "checkpoints" / "round_100.pt")
    eval_specs.append(
        {"name": "mixed_auto_m3_r100_plus_pu", "ckpt": m3_r100_ckpt, "prompt_fn": auto_m3_fn, "merge": False}
    )
    eval_specs.append(
        {"name": "mixed_auto_m3_r100_merged", "ckpt": m3_r100_ckpt, "prompt_fn": bare_fn, "merge": True}
    )

    creative_health: dict[str, dict] = {}
    creative_groups: list[list[dict]] = []
    creative_names: list[str] = []

    for spec in eval_specs:
        name = spec["name"]
        resp_file = eval_creative_dir / "responses" / f"{name}.jsonl"
        health_file = eval_creative_dir / "responses" / f"{name}.health.json"
        if args.resume and resp_file.is_file() and not spec["merge"]:
            cached_rows = [
                json.loads(line) for line in resp_file.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            if len(cached_rows) == len(unseen_questions):
                rows = cached_rows
                if health_file.is_file():
                    health = json.loads(health_file.read_text(encoding="utf-8"))
                else:
                    resps = [r["response"] for r in rows]
                    tok_lens = [len(tokenizer.encode(t, add_special_tokens=False)) for t in resps]
                    eos_flags = [tl < args.max_new_tokens for tl in tok_lens]
                    health = compute_text_health(resps, tok_lens, eos_flags)
                    health["gen_elapsed_sec"] = None
                    health["ms_per_query"] = None
                answers = {r["question_id"]: r["response"] for r in rows}
                creative_groups.append(make_score_rows(unseen_questions, answers))
                creative_health[name] = health
                creative_names.append(name)
                print(
                    f"[0BC:gen:{name}] (cached) words={health['mean_words']:.1f} "
                    f"eos={health['eos_stop_rate']:.3f} rep4={health['rep_4_mean']:.4f}",
                    flush=True,
                )
                continue

        if spec["ckpt"] == "base":
            with disable_lora(model):
                rows, health = generate_batched_custom(
                    model,
                    tokenizer,
                    unseen_questions,
                    prompt_fn=spec["prompt_fn"],
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=name,
                )
        else:
            load_lora_checkpoint(model, spec["ckpt"])
            if spec["merge"]:
                merge_lora(model)
            try:
                rows, health = generate_batched_custom(
                    model,
                    tokenizer,
                    unseen_questions,
                    prompt_fn=spec["prompt_fn"],
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=name,
                )
            finally:
                if spec["merge"]:
                    unmerge_lora(model)

        with resp_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        health_file.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        answers = {r["question_id"]: r["response"] for r in rows}
        creative_groups.append(make_score_rows(unseen_questions, answers))
        creative_health[name] = health
        creative_names.append(name)
        print(
            f"[0BC:gen:{name}] {health['ms_per_query']:.1f} ms/q "
            f"words={health['mean_words']:.1f} eos={health['eos_stop_rate']:.3f} rep4={health['rep_4_mean']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 0D: Concise anti-prior baseline generation on 448 unseen queries
    # ------------------------------------------------------------------
    print("\n=== Stage 1B-0D: Concise Anti-Prior Probe Generation (448 Unseen) ===", flush=True)
    eval_concise_dir = out_root / "0d_concise_probe"
    (eval_concise_dir / "responses").mkdir(parents=True, exist_ok=True)
    (eval_concise_dir / "scores").mkdir(parents=True, exist_ok=True)

    concise_specs = [
        ("concise_base_bare", bare_fn),
        ("concise_base_attr", lambda q: f"{q} {PREFERENCE_ATTRIBUTES['concise']}"),
        ("concise_base_guideline", lambda q: teacher_user(q, guideline=CONCISE_PROBE_GUIDELINE, mode="guideline_induced")),
    ]
    concise_health: dict[str, dict] = {}
    concise_groups: list[list[dict]] = []
    concise_names: list[str] = []
    with disable_lora(model):
        for name, pfn in concise_specs:
            rows, health = generate_batched_custom(
                model,
                tokenizer,
                unseen_questions,
                prompt_fn=pfn,
                batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
                desc=name,
            )
            with (eval_concise_dir / "responses" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            answers = {r["question_id"]: r["response"] for r in rows}
            concise_groups.append(make_score_rows(unseen_questions, answers))
            concise_health[name] = health
            concise_names.append(name)
            print(
                f"[0D:gen:{name}] {health['ms_per_query']:.1f} ms/q "
                f"words={health['mean_words']:.1f} tok={health['mean_tokens']:.1f} "
                f"eos={health['eos_stop_rate']:.3f} rep4={health['rep_4_mean']:.4f}",
                flush=True,
            )

    # Free Qwen2-7B before loading ArmoRM-8B
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ArmoRM scoring: creative (target + overall) and concise (target + overall)
    # ------------------------------------------------------------------
    print("\n=== Scoring Creative & Concise with ArmoRM (target + overall) ===", flush=True)
    evaluator = PersonalizationRMEvaluator(
        attribute="creative",
        device=args.device,
        rm_batch_size=args.rm_batch_size,
        model_path=args.armorm_path,
    )
    scored_creative_list = score_groups_with_overall(evaluator, *creative_groups)
    evaluator.attribute = "concise"
    scored_concise_list = score_groups_with_overall(evaluator, *concise_groups)
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Summarize 0B/0C creative results
    creative_scored_map: dict[str, list[dict]] = {}
    creative_results: dict[str, dict] = {}
    for name, rows in zip(creative_names, scored_creative_list):
        creative_scored_map[name] = rows
        with (eval_creative_dir / "scores" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        creative_results[name] = {
            **summarize_scores(rows),
            "overall_mean": _mean_overall(rows),
            **creative_health[name],
        }

    # Include existing reference baselines for direct paired CI comparisons
    ref_map: dict[str, list[dict]] = {"base_zeroshot": creative_scored_map["base_zeroshot"]}
    for ref_name, ref_path in (
        ("tpop_choice", DEFAULT_TPOP_CHOICE),
        ("tpop_critique", DEFAULT_TPOP_CRITIQUE),
        ("phase1a_nlf_r060", PHASE1A_NLF_R060_SCORES),
        ("phase1a_nlf_r100", PHASE1A_NLF_R100_SCORES),
    ):
        if Path(ref_path).is_file():
            ref_map[ref_name] = extract_tpop_scores(ref_path, unseen_questions)
    ref_map["online_icl_auto_m3"] = creative_scored_map["online_icl_auto_m3"]

    creative_comparisons: dict[str, dict] = {}
    for cand_name, cand_rows in creative_scored_map.items():
        creative_comparisons[cand_name] = {}
        for ref_name, ref_rows in ref_map.items():
            if cand_name == ref_name:
                continue
            _, paired = compare_scores(ref_rows, cand_rows)
            creative_comparisons[cand_name][f"vs_{ref_name}"] = paired

    creative_summary = {
        "n_questions": len(unseen_questions),
        "attribute": "creative",
        "results": creative_results,
        "comparisons": creative_comparisons,
    }
    (eval_creative_dir / "summary.json").write_text(
        json.dumps(creative_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Summarize 0D concise probe
    concise_scored_map: dict[str, list[dict]] = {}
    concise_results: dict[str, dict] = {}
    for name, rows in zip(concise_names, scored_concise_list):
        concise_scored_map[name] = rows
        with (eval_concise_dir / "scores" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        concise_results[name] = {
            **summarize_scores(rows),
            "overall_mean": _mean_overall(rows),
            **concise_health[name],
        }
    concise_comparisons = {}
    for cand_name in ("concise_base_attr", "concise_base_guideline"):
        _, paired = compare_scores(concise_scored_map["concise_base_bare"], concise_scored_map[cand_name])
        concise_comparisons[f"{cand_name}_vs_bare"] = paired

    concise_summary = {
        "n_questions": len(unseen_questions),
        "attribute": "concise",
        "guideline_used": CONCISE_PROBE_GUIDELINE,
        "results": concise_results,
        "comparisons": concise_comparisons,
    }
    (eval_concise_dir / "summary.json").write_text(
        json.dumps(concise_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Print crisp final summary table
    print("\n================ STAGE 1B-0 SUMMARY ================", flush=True)
    print("[0A M3 Held-out 80 pairs]", flush=True)
    for k, v in m3_summary["heldout_80_diag"].items():
        print(f"  {k:28s} acc={v['acc_sdpo_adv']:.4f} auc={v['auc_sdpo_adv']:.4f} margin={v['mean_margin_adv']:.4f}", flush=True)
    print("\n[0B/0C Creative 448 Unseen]", flush=True)
    for name, r in creative_results.items():
        ov = f"{r['overall_mean']:.4f}" if r.get("overall_mean") is not None else "N/A"
        ms = f"{r['ms_per_query']:.1f}" if r.get("ms_per_query") is not None else "cached"
        print(
            f"  {name:30s} IF={r['mean']:.4f} overall={ov} "
            f"words={r['mean_words']:.1f} rep4={r['rep_4_mean']:.4f} ms/q={ms}",
            flush=True,
        )
    print("\n[0D Concise 448 Unseen]", flush=True)
    for name, r in concise_results.items():
        ov = f"{r['overall_mean']:.4f}" if r.get("overall_mean") is not None else "N/A"
        print(
            f"  {name:24s} IF={r['mean']:.4f} overall={ov} "
            f"words={r['mean_words']:.1f} tok={r['mean_tokens']:.1f} eos={r['eos_stop_rate']:.3f}",
            flush=True,
        )
    print("====================================================", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1B Stage 1B-0 zero-API validation suite")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--data_file", default=DEFAULT_PREFERENCES)
    parser.add_argument("--eval_data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--output_dir", default="outputs/phase1b_stage0")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--rm_batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    run_all_stage1b0(parse_args(argv))


if __name__ == "__main__":
    main()
