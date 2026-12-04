"""Standalone Choice-SDPO online closed-loop LoRA trainer (zero user critiques).

Supports v1 & v2 architectures:
  - choice_sdpo        : 100% 1-bit A/B choice -> periodic local rubric induction
                         + 50/50 Mixed-Support Top-K JSD + KL anchor (0 DPO gradient)
  - choice_sdpo_hybrid : zero-critique loop + M5-gated or Residual-Boundary normalized DPO
Both methods support:
  - induction_mode     : 'contrastive', 'chosen_only', 'armorm_19d', 'llm_self_19d'
  - verification_mode  : 'none' (v1) or 'ab_verified' (v2 Phase-0 historical A/B gating)
  - window_mode        : 'anchored' (v1) or 'hard_recent' (v2 misclassified + recent)
  - exploration_mode   : 'rc_explore' (v1), 'unconstrained', or 'disagree_explore' (v2 BALD)
  - dpo_residual_mode  : 'm5_agree' (v1), 'residual_only' (v2), or 'none'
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
from tta_sdpo.stage1b0 import lr_multiplier, sample_rollouts
from tta_sdpo.train_offline import load_base_model, parse_save_rounds
from tta_sdpo.train_online import _sample_distinct_pair, load_training_queries

from choice_sdpo.dim_scorer import (
    DEFAULT_ARMORM_MODEL_PATH,
    ArmoRM19DimScorer,
    LLMSelf19DimScorer,
)
from choice_sdpo.explorer import (
    EXPLORATION_MODES,
    DisagreementExplorer,
    RubricConstrainedExplorer,
)
from choice_sdpo.rubric import (
    CHOICE_INDUCTION_MODES,
    VERIFICATION_MODES,
    WINDOW_MODES,
    ChoiceRubricMemory,
    build_interval_update_rounds,
)

CHOICE_METHOD_CHOICES = ("choice_sdpo", "choice_sdpo_hybrid")
ROLLOUT_MODE_CHOICES = ("mixed_support", "student_onpolicy")
DPO_RESIDUAL_MODES = ("m5_agree", "residual_only", "none")


def _response_logits(model, aligned: dict, device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return logits[0, aligned["logit_start"] : aligned["logit_end"]]


def compute_sdpo_confidence_weight(rubric_acc: float | None, *, enabled: bool) -> float:
    """Linearly ramp SDPO weight from 0 at chance (0.50) to 1 at acc >= 0.80."""
    if not enabled or rubric_acc is None:
        return 1.0
    scaled = (float(rubric_acc) - 0.50) / 0.30
    return max(0.0, min(1.0, scaled))


def compute_choice_sample_losses(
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
    sdpo_weight: float = 1.0,
    dpo_residual_mode: str = "m5_agree",
    residual_active: bool = False,
    residual_margin_tau: float = 0.06,
    cold_dpo_weight: float = 1.0,
    cold_beta_kl: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-sample Choice-SDPO loss (50/50 Mixed-Support JSD + KL + gated/residual DPO)."""
    if method not in CHOICE_METHOD_CHOICES:
        raise ValueError(f"Unknown method={method!r}; expected {CHOICE_METHOD_CHOICES}")
    if dpo_residual_mode not in DPO_RESIDUAL_MODES:
        raise ValueError(f"Unknown dpo_residual_mode={dpo_residual_mode!r}; expected {DPO_RESIDUAL_MODES}")

    has_guideline = bool(guideline and guideline.strip())
    use_sdpo = has_guideline and float(sdpo_weight) > 0.0
    use_dpo = (
        method == "choice_sdpo_hybrid"
        and sample.get("label") in (0, 1)
        and bool(sample.get("win_text"))
        and bool(sample.get("lose_text"))
    )

    active_beta_kl = float(cold_beta_kl) if (not has_guideline and cold_beta_kl is not None) else float(beta_kl)

    zero = torch.zeros((), device=device, dtype=torch.float32)
    student_jsd_terms: list[torch.Tensor] = []
    teacher_jsd_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []

    policy_lps: dict[str, torch.Tensor] = {}
    ref_lps: dict[str, torch.Tensor] = {}
    cached_ref_logits: dict[str, torch.Tensor] = {}
    cached_tea_logits: dict[str, torch.Tensor] = {}
    cached_resp_ids: dict[str, list[int]] = {}
    eval_cache: dict[str, dict[str, Any]] = {}

    def _get_traj(text: str) -> dict[str, Any] | None:
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        if cleaned in eval_cache:
            return eval_cache[cleaned]

        stu_aligned = align_response(tokenizer, sample["query"], cleaned, include_eos=include_eos)
        tea_aligned = None
        if has_guideline:
            t_user = teacher_user(sample["query"], guideline=guideline, mode="guideline_induced")
            tea_aligned = align_response(tokenizer, t_user, cleaned, include_eos=include_eos)
            if tea_aligned["response_ids"] != stu_aligned["response_ids"]:
                raise AssertionError(
                    f"Student/teacher tokenization mismatch on round={sample.get('round')}"
                )

        with disable_lora(model), torch.no_grad():
            ref_logits = _response_logits(model, stu_aligned, device)
            tea_logits = _response_logits(model, tea_aligned, device) if tea_aligned is not None else None

        pol_logits = _response_logits(model, stu_aligned, device)
        entry = {
            "stu_aligned": stu_aligned,
            "ref_logits": ref_logits,
            "tea_logits": tea_logits,
            "pol_logits": pol_logits,
        }
        eval_cache[cleaned] = entry
        return entry

    def _lp(logits: torch.Tensor, resp_ids: list[int]) -> torch.Tensor:
        return (
            sequence_mean_logprob(logits, resp_ids)
            if dpo_mode == "normalized"
            else sequence_sum_logprob(logits, resp_ids)
        )

    for txt in sample.get("student_rollouts", []):
        traj = _get_traj(txt)
        if traj is None:
            continue
        if use_sdpo and traj["tea_logits"] is not None:
            student_jsd_terms.append(
                student_teacher_topk_jsd(traj["pol_logits"], traj["tea_logits"], topk=topk)
            )
        if active_beta_kl > 0:
            kl_terms.append(topk_kl_anchor(traj["pol_logits"], traj["ref_logits"], topk=topk))

    for txt in sample.get("teacher_rollouts", []):
        traj = _get_traj(txt)
        if traj is None:
            continue
        if use_sdpo and traj["tea_logits"] is not None:
            teacher_jsd_terms.append(
                student_teacher_topk_jsd(traj["pol_logits"], traj["tea_logits"], topk=topk)
            )
        if active_beta_kl > 0:
            kl_terms.append(topk_kl_anchor(traj["pol_logits"], traj["ref_logits"], topk=topk))

    if use_dpo:
        for role, txt in (("win", sample["win_text"]), ("lose", sample["lose_text"])):
            traj = _get_traj(txt)
            if traj is None:
                continue
            resp_ids = traj["stu_aligned"]["response_ids"]
            ref_lps[role] = _lp(traj["ref_logits"], resp_ids)
            policy_lps[role] = _lp(traj["pol_logits"], resp_ids)
            if has_guideline and traj["tea_logits"] is not None:
                cached_ref_logits[role] = traj["ref_logits"]
                cached_tea_logits[role] = traj["tea_logits"]
                cached_resp_ids[role] = resp_ids
            if active_beta_kl > 0 and not has_guideline and not kl_terms:
                kl_terms.append(topk_kl_anchor(traj["pol_logits"], traj["ref_logits"], topk=topk))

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
    dpo_weight = 0.0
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
        if has_guideline and "win" in cached_tea_logits and "lose" in cached_tea_logits:
            adv_margin = teacher_advantage_margin(
                cached_tea_logits["win"],
                cached_ref_logits["win"],
                cached_resp_ids["win"],
                cached_tea_logits["lose"],
                cached_ref_logits["lose"],
                cached_resp_ids["lose"],
            )
            if dpo_residual_mode == "residual_only":
                m5_weight = (
                    1.0
                    if (residual_active and abs(float(adv_margin)) < float(residual_margin_tau))
                    else 0.0
                )
            elif dpo_residual_mode == "none":
                m5_weight = 1.0
            else:
                m5_weight = m5_consistency_gate(
                    adv_margin, threshold=m5_threshold, mode=m5_gate_mode, temperature=m5_temperature
                )
            dpo_weight = float(lambda_dpo)
        else:
            m5_weight = 1.0
            dpo_weight = float(cold_dpo_weight)
        loss_dpo = raw_dpo * float(m5_weight)
    else:
        loss_dpo = zero

    total = zero
    if use_sdpo:
        total = total + float(sdpo_weight) * loss_sdpo
    if use_dpo and dpo_weight > 0.0 and m5_weight > 0.0:
        total = total + dpo_weight * loss_dpo
    dpo_active_flag = 1.0 if (use_dpo and dpo_weight > 0.0 and m5_weight > 0.0) else 0.0
    if active_beta_kl > 0 and (use_sdpo or dpo_active_flag > 0.0):
        total = total + active_beta_kl * loss_kl

    return total, {
        "loss": float(total.detach()),
        "loss_sdpo": float(loss_sdpo.detach()),
        "loss_dpo": float(loss_dpo.detach()),
        "loss_kl": float(loss_kl.detach()),
        "adv_margin": float(adv_margin),
        "m5_weight": float(m5_weight),
        "sdpo_weight": float(sdpo_weight if use_sdpo else 0.0),
        "dpo_active": float(dpo_active_flag),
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


def run_choice_training(
    model,
    tokenizer,
    queries: list[str],
    user_client: OnlineUserClient,
    output_dir: str | Path,
    *,
    attribute: str = "creative",
    method: str = "choice_sdpo",
    induction_mode: str = "contrastive",
    verification_mode: str = "none",
    window_mode: str = "anchored",
    exploration_mode: str = "rc_explore",
    rollout_mode: str = "mixed_support",
    summary_interval: int = 10,
    m3_update_rounds: tuple[int, ...] | None = None,
    m3_anchor_pairs: int = 8,
    m3_max_pairs_per_update: int = 20,
    m3_max_response_chars: int = 600,
    m3_factuality_guardrail: bool = False,
    m3_max_rules: int = 4,
    m3_max_tokens: int = 100,
    enable_format_retry: bool = True,
    m3_n_candidates: int = 6,
    m3_max_verify_pairs: int = 40,
    m3_min_verify_pairs: int = 5,
    m3_min_accept_acc: float = 0.60,
    m3_min_bt_improve: float = 0.005,
    m3_verify_gamma: float = 5.0,
    m3_committee_size: int = 3,
    proj_dim: int = 256,
    lambda_reg: float = 1.0,
    gamma_ok: float = 1.0,
    gamma_bad: float = 5.0,
    gate_kappa: float = 10.0,
    feasible_margin: float = 0.05,
    rubric_floor: float = 0.0,
    n_explore_candidates: int = 4,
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
    confidence_gate_sdpo: bool = False,
    dpo_residual_mode: str = "m5_agree",
    residual_start_round: int = 30,
    residual_min_acc: float = 0.70,
    residual_margin_tau: float = 0.06,
    cold_dpo_weight: float = 1.0,
    cold_beta_kl: float | None = None,
    armorm_model_path: str = DEFAULT_ARMORM_MODEL_PATH,
    armorm_offload_cpu: bool = True,
    dim_scorer=None,
    include_eos: bool = True,
    rollout_temperature: float = 0.7,
    rollout_top_p: float = 0.9,
    max_new_tokens: int = 128,
    save_rounds: tuple[int, ...] = (0, 20, 40, 60, 100),
    resume_every: int = 1,
    resume: bool = True,
    seed: int = 42,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Execute Choice-SDPO closed-loop training with atomic round-level resume."""
    if method not in CHOICE_METHOD_CHOICES:
        raise ValueError(f"Unknown method={method!r}; expected {CHOICE_METHOD_CHOICES}")
    if induction_mode not in CHOICE_INDUCTION_MODES:
        raise ValueError(f"Unknown induction_mode={induction_mode!r}; expected {CHOICE_INDUCTION_MODES}")
    if verification_mode not in VERIFICATION_MODES:
        raise ValueError(f"Unknown verification_mode={verification_mode!r}; expected {VERIFICATION_MODES}")
    if window_mode not in WINDOW_MODES:
        raise ValueError(f"Unknown window_mode={window_mode!r}; expected {WINDOW_MODES}")
    if exploration_mode not in EXPLORATION_MODES:
        raise ValueError(f"Unknown exploration_mode={exploration_mode!r}; expected {EXPLORATION_MODES}")
    if rollout_mode not in ROLLOUT_MODE_CHOICES:
        raise ValueError(f"Unknown rollout_mode={rollout_mode!r}; expected {ROLLOUT_MODE_CHOICES}")
    if dpo_residual_mode not in DPO_RESIDUAL_MODES:
        raise ValueError(f"Unknown dpo_residual_mode={dpo_residual_mode!r}; expected {DPO_RESIDUAL_MODES}")

    out_path = Path(output_dir)
    summary_file = out_path / "train_summary.json"
    if resume and summary_file.is_file():
        print(f"[{method}] Found completed train_summary.json at {summary_file}; skipping.", flush=True)
        return json.loads(summary_file.read_text(encoding="utf-8"))

    started = time.perf_counter()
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

    update_rounds = (
        tuple(int(x) for x in m3_update_rounds)
        if m3_update_rounds is not None
        else build_interval_update_rounds(summary_interval, len(active_queries))
    )
    first_update_round = min(update_rounds) if update_rounds else len(active_queries)
    active_train_rounds = (
        len(active_queries)
        if (method == "choice_sdpo_hybrid" and float(cold_dpo_weight) > 0.0)
        else max(1, len(active_queries) - first_update_round + 1)
    )
    total_steps = active_train_rounds * steps_per_round
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step, total_steps, warmup_steps, schedule=lr_schedule, min_lr_ratio=min_lr_ratio
        ),
    )

    memory = ChoiceRubricMemory(
        induction_mode=induction_mode,
        verification_mode=verification_mode,
        window_mode=window_mode,
        update_rounds=update_rounds,
        max_rules=m3_max_rules,
        max_tokens=m3_max_tokens,
        max_pairs_per_update=m3_max_pairs_per_update,
        anchor_pairs=m3_anchor_pairs,
        max_response_chars=m3_max_response_chars,
        factuality_guardrail=m3_factuality_guardrail,
        enable_format_retry=enable_format_retry,
        n_candidates=m3_n_candidates,
        max_verify_pairs=m3_max_verify_pairs,
        min_verify_pairs=m3_min_verify_pairs,
        min_accept_acc=m3_min_accept_acc,
        min_bt_improve=m3_min_bt_improve,
        verify_gamma=m3_verify_gamma,
        committee_size=m3_committee_size,
        include_eos=include_eos,
    )

    if exploration_mode == "disagree_explore":
        explorer: RubricConstrainedExplorer | DisagreementExplorer = DisagreementExplorer(
            proj_dim=proj_dim,
            lambda_reg=lambda_reg,
            gamma_ok=gamma_ok,
            verify_gamma=m3_verify_gamma,
            n_candidates=n_explore_candidates,
            arm1_temp=rollout_temperature,
            arm1_top_p=rollout_top_p,
            include_eos=include_eos,
            seed=seed,
        )
    else:
        explorer = RubricConstrainedExplorer(
            proj_dim=proj_dim,
            lambda_reg=lambda_reg,
            gamma_ok=gamma_ok,
            gamma_bad=gamma_bad,
            gate_kappa=gate_kappa,
            feasible_margin=feasible_margin,
            rubric_floor=rubric_floor,
            n_candidates=n_explore_candidates,
            arm1_temp=rollout_temperature,
            arm1_top_p=rollout_top_p,
            include_eos=include_eos,
            seed=seed,
        )

    active_dim_scorer = dim_scorer
    if active_dim_scorer is None:
        if induction_mode == "armorm_19d":
            active_dim_scorer = ArmoRM19DimScorer(
                model_path=armorm_model_path,
                device=str(device),
                offload_cpu=armorm_offload_cpu,
            )
        elif induction_mode == "llm_self_19d":
            active_dim_scorer = LLMSelf19DimScorer(model, tokenizer)

    rng = random.Random(seed)
    torch.manual_seed(seed)
    save_set = set(save_rounds)
    saved_checkpoints: dict[int, str] = {}
    replay_pool: list[dict] = []
    round_logs: list[dict] = []
    interaction_logs: list[dict] = []
    start_round = 1
    consecutive_api_failures = 0

    if resume and resume_file.is_file():
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if (
            state.get("method") != method
            or state.get("attribute") != attribute
            or state.get("induction_mode") != induction_mode
            or state.get("exploration_mode") != exploration_mode
            or state.get("verification_mode", "none") != verification_mode
            or state.get("dpo_residual_mode", "m5_agree") != dpo_residual_mode
        ):
            raise ValueError(
                "Resume mismatch: checkpoint metadata does not match requested "
                f"({method}, {attribute}, {induction_mode}, {exploration_mode}, {verification_mode}, {dpo_residual_mode})"
            )
        load_lora_state_dict(model, state["lora_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        memory = ChoiceRubricMemory.from_dict(state["choice_rubric_memory"])
        memory.update_rounds = update_rounds
        if exploration_mode == "disagree_explore":
            explorer = DisagreementExplorer.from_dict(state["explorer_state"])
        else:
            explorer = RubricConstrainedExplorer.from_dict(state["explorer_state"])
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
                model,
                ckpt_dir / "round_000.pt",
                metadata={
                    "round": 0,
                    "method": method,
                    "attribute": attribute,
                    "induction_mode": induction_mode,
                    "verification_mode": verification_mode,
                    "window_mode": window_mode,
                    "exploration_mode": exploration_mode,
                    "dpo_residual_mode": dpo_residual_mode,
                    "summary_interval": summary_interval,
                },
            )
            saved_checkpoints[0] = str(p0)

    model.train()
    for round_idx in range(start_round, len(active_queries) + 1):
        query = active_queries[round_idx - 1]
        active_rubric_before = memory.current_rubric

        # 1) Dual-arm generation
        if exploration_mode in ("rc_explore", "disagree_explore"):
            r1, r2, exp_stats = explorer.generate_dual_arms(
                model,
                tokenizer,
                query,
                active_rubric_before,
                max_new_tokens=max_new_tokens,
                committee=memory.committee,
            )
            dup_retries = 0
        else:
            r1, r2, dup_retries = _sample_distinct_pair(
                model,
                tokenizer,
                query,
                temperature=rollout_temperature,
                top_p=rollout_top_p,
                max_new_tokens=max_new_tokens,
            )
            exp_stats = {
                "explore_regime": "unconstrained",
                "committee_size": len(memory.committee),
                "n_candidates": 1,
                "n_feasible": 1,
                "n_filtered_conflict": 0,
                "n_violating_damped": 0,
                "fallback_used": False,
                "s_rubric_arm1": None,
                "s_rubric_arm2": None,
                "s_rubric_filtered_mean": None,
                "w_pref_arm2": 1.0,
                "bald_arm2": 0.0,
                "p_committee_arm2": 0.5,
                "novelty_arm2": None,
                "r2_source": "onpolicy",
                "v_updates_ok": 0,
                "v_updates_bad": 0,
            }

        # 2) Position-debiased 1-bit user A/B choice (ZERO critiques)
        display_swapped = rng.random() < 0.5
        label: int | None = None
        win_text = ""
        lose_text = ""
        if r1 and r2:
            disp_a, disp_b = (r2, r1) if display_swapped else (r1, r2)
            choice_res = user_client.collect_ab_choice(attribute, query, disp_a, disp_b)
            raw_label = choice_res["label"]
            if raw_label in (0, 1):
                consecutive_api_failures = 0
                label = (1 - raw_label) if display_swapped else raw_label
                win_text = r1 if label == 0 else r2
                lose_text = r2 if label == 0 else r1
                memory.add_choice(round_idx, query, win_text, lose_text)
            else:
                consecutive_api_failures += 1
                if consecutive_api_failures >= 3:
                    raise RuntimeError(
                        f"Aborting at round {round_idx}: {consecutive_api_failures} consecutive A/B API failures"
                    )

        # 3) Periodic local induction (+ Phase-0 A/B verification in v2)
        m3_event = memory.maybe_update(
            round_idx, model, tokenizer, dim_scorer=active_dim_scorer
        )
        if m3_event is not None:
            acc_str = (
                f" acc={m3_event['chosen_stats'].get('acc_adv', 0.0):.3f}"
                if m3_event.get("chosen_stats")
                else ""
            )
            print(
                f"[{method}:ChoiceM3:{induction_mode}:{verification_mode}] round={round_idx:03d} "
                f"accepted={m3_event['accepted']} reason={m3_event['reason']}{acc_str} "
                f"rules={m3_event['n_rules']} tok={m3_event['approx_tokens']}",
                flush=True,
            )

        current_rubric = memory.current_rubric
        rubric_acc = (
            float(memory.current_rubric_stats["acc_adv"])
            if memory.current_rubric_stats and "acc_adv" in memory.current_rubric_stats
            else None
        )
        sdpo_weight = compute_sdpo_confidence_weight(rubric_acc, enabled=confidence_gate_sdpo)
        residual_active = (
            bool(current_rubric)
            and round_idx >= int(residual_start_round)
            and (rubric_acc is None or rubric_acc >= float(residual_min_acc))
        )

        # 4) Clean Mixed-Support rollout construction
        r2_source = str(exp_stats.get("r2_source", "onpolicy"))
        student_rollouts: list[str] = []
        if r1:
            student_rollouts.append(r1)
        if r2 and r2 != r1 and not r2_source.startswith("rubric_guided"):
            student_rollouts.append(r2)

        teacher_rollouts: list[str] = []
        if rollout_mode == "mixed_support" and current_rubric and sdpo_weight > 0.0:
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
            "r2_source": r2_source,
        }
        interaction_logs.append(
            {
                "round": round_idx,
                "query": query,
                "attribute": attribute,
                "method": method,
                "induction_mode": induction_mode,
                "verification_mode": verification_mode,
                "window_mode": window_mode,
                "exploration_mode": exploration_mode,
                "student_rollouts": student_rollouts,
                "teacher_rollouts": teacher_rollouts,
                "arm1_text": r1,
                "arm2_text": r2,
                "display_swapped": display_swapped,
                "dup_retries": dup_retries,
                "label": label,
                "arm1_won": (label == 0) if label in (0, 1) else None,
                "active_rubric": current_rubric,
                "rubric_acc": rubric_acc,
                "committee_size": len(memory.committee),
                "m3_updated": bool(m3_event is not None and m3_event["accepted"]),
                "explore": exp_stats,
            }
        )

        # 5) Online replay gradient update
        round_metrics = {
            "round": round_idx,
            "loss": 0.0,
            "loss_sdpo": 0.0,
            "loss_dpo": 0.0,
            "loss_kl": 0.0,
            "grad_norm": 0.0,
            "adv_margin": 0.0,
            "m5_weight": 0.0,
            "sdpo_weight": float(sdpo_weight if current_rubric else 0.0),
            "dpo_active": 0.0,
            "rubric_acc": rubric_acc,
            "residual_active": bool(residual_active),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "rubric_active": bool(current_rubric),
            "updated": False,
        }

        has_sdpo_signal = bool(current_rubric) and sdpo_weight > 0.0 and bool(student_rollouts or teacher_rollouts)
        has_dpo_signal = (
            (method == "choice_sdpo_hybrid")
            and (label in (0, 1))
            and bool(win_text)
            and bool(lose_text)
            and (bool(current_rubric) or float(cold_dpo_weight) > 0.0)
        )
        can_train = has_sdpo_signal or has_dpo_signal

        if can_train:
            any_grad = False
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
                    "dpo_active": 0.0,
                }
                step_has_grad = False
                for item in batch:
                    s_loss, stats = compute_choice_sample_losses(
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
                        sdpo_weight=sdpo_weight,
                        dpo_residual_mode=dpo_residual_mode,
                        residual_active=residual_active,
                        residual_margin_tau=residual_margin_tau,
                        cold_dpo_weight=cold_dpo_weight,
                        cold_beta_kl=cold_beta_kl,
                    )
                    if s_loss.requires_grad:
                        (s_loss * scale).backward()
                        step_has_grad = True
                        any_grad = True
                    for k in step_stats:
                        step_stats[k] += stats[k] * scale

                if step_has_grad:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
                    optimizer.step()
                    scheduler.step()
                else:
                    grad_norm = 0.0
                for k in step_stats:
                    round_metrics[k] += step_stats[k] / steps_per_round
                round_metrics["grad_norm"] += grad_norm / steps_per_round
            round_metrics["updated"] = any_grad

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
                    "induction_mode": induction_mode,
                    "verification_mode": verification_mode,
                    "window_mode": window_mode,
                    "exploration_mode": exploration_mode,
                    "dpo_residual_mode": dpo_residual_mode,
                    "summary_interval": summary_interval,
                    "rollout_mode": rollout_mode,
                    "rubric": current_rubric,
                },
            )
            saved_checkpoints[round_idx] = str(ckpt_path)

        if (resume_every > 0 and round_idx % resume_every == 0) or round_idx in save_set or round_idx == len(active_queries):
            _rewrite_jsonl(interactions_file, interaction_logs)
            _rewrite_jsonl(metrics_file, round_logs)
            memory.save_history(out_path / "rubric_history.jsonl")
            _atomic_torch_save(
                {
                    "completed_rounds": round_idx,
                    "method": method,
                    "attribute": attribute,
                    "induction_mode": induction_mode,
                    "verification_mode": verification_mode,
                    "window_mode": window_mode,
                    "exploration_mode": exploration_mode,
                    "dpo_residual_mode": dpo_residual_mode,
                    "summary_interval": summary_interval,
                    "lora_state_dict": lora_state_dict(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "choice_rubric_memory": memory.to_dict(),
                    "explorer_state": explorer.to_dict(),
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
                f"gnorm={round_metrics['grad_norm']:.3f} bald={exp_stats.get('bald_arm2', 0.0):.3f} "
                f"api={user_client.api_calls_made} hits={user_client.cache.hits}",
                flush=True,
            )

    (out_path / "final_rubric.txt").write_text(memory.current_rubric + "\n", encoding="utf-8")

    m5_vals = [r["m5_weight"] for r in round_logs if r["rubric_active"] and r["updated"]]
    dpo_act_vals = [r["dpo_active"] for r in round_logs if r["rubric_active"] and r["updated"]]
    filt_counts = [int(row["explore"].get("n_filtered_conflict", 0)) for row in interaction_logs]
    damped_counts = [int(row["explore"].get("n_violating_damped", 0)) for row in interaction_logs]
    novelties = [
        float(row["explore"]["novelty_arm2"])
        for row in interaction_logs
        if row["explore"].get("novelty_arm2") is not None
    ]
    balds = [
        float(row["explore"]["bald_arm2"])
        for row in interaction_logs
        if row["explore"].get("bald_arm2") is not None
    ]
    arm1_wins = [1 for row in interaction_logs if row.get("arm1_won") is True]
    valid_ab = [1 for row in interaction_logs if row.get("label") in (0, 1)]

    summary = {
        "method": method,
        "attribute": attribute,
        "induction_mode": induction_mode,
        "verification_mode": verification_mode,
        "window_mode": window_mode,
        "exploration_mode": exploration_mode,
        "dpo_residual_mode": dpo_residual_mode,
        "confidence_gate_sdpo": bool(confidence_gate_sdpo),
        "rollout_mode": rollout_mode,
        "summary_interval": int(summary_interval),
        "n_rounds": len(active_queries),
        "m3_update_rounds": list(update_rounds),
        "m3_anchor_pairs": int(m3_anchor_pairs),
        "m3_max_pairs_per_update": int(m3_max_pairs_per_update),
        "m3_max_response_chars": int(m3_max_response_chars),
        "m3_factuality_guardrail": bool(m3_factuality_guardrail),
        "m3_updates_attempted": len(memory.history),
        "m3_updates_accepted": sum(1 for h in memory.history if h["accepted"]),
        "m3_switches": sum(1 for h in memory.history if h.get("switched")),
        "m3_retries_used": sum(1 for h in memory.history if h.get("retry_used")),
        "final_rubric": memory.current_rubric,
        "final_rubric_stats": dict(memory.current_rubric_stats),
        "final_committee": [dict(c) for c in memory.committee],
        "explorer_config": {
            "proj_dim": int(proj_dim),
            "lambda_reg": float(lambda_reg),
            "gamma_ok": float(gamma_ok),
            "gamma_bad": float(gamma_bad),
            "gate_kappa": float(gate_kappa),
            "feasible_margin": float(feasible_margin),
            "rubric_floor": float(rubric_floor),
            "n_explore_candidates": int(n_explore_candidates),
        },
        "explore_stats": {
            "total_filtered_conflicts": sum(filt_counts),
            "total_violating_damped": sum(damped_counts),
            "v_updates_ok": int(explorer.updates_ok),
            "v_updates_bad": int(getattr(explorer, "updates_bad", 0)),
            "mean_novelty_arm2": (sum(novelties) / len(novelties)) if novelties else None,
            "mean_bald_arm2": (sum(balds) / len(balds)) if balds else None,
            "arm1_win_rate": (len(arm1_wins) / len(valid_ab)) if valid_ab else None,
        },
        "lr": lr,
        "lr_schedule": lr_schedule,
        "min_lr_ratio": min_lr_ratio,
        "beta_kl": beta_kl,
        "cold_beta_kl": cold_beta_kl,
        "cold_dpo_weight": cold_dpo_weight,
        "dpo_mode": dpo_mode,
        "beta_dpo_norm": beta_dpo_norm,
        "lambda_dpo": lambda_dpo,
        "m5_gate_mode": m5_gate_mode,
        "m5_threshold": m5_threshold,
        "residual_start_round": int(residual_start_round),
        "residual_min_acc": float(residual_min_acc),
        "residual_margin_tau": float(residual_margin_tau),
        "include_eos": include_eos,
        "seed": seed,
        "user_model": user_client.model,
        "api_calls_made_this_process": user_client.api_calls_made,
        "api_cache_hits_this_process": user_client.cache.hits,
        "nonempty_critiques": 0,
        "valid_ab_labels": len(valid_ab),
        "mean_m5_weight": (sum(m5_vals) / len(m5_vals)) if m5_vals else None,
        "dpo_active_rate": (sum(dpo_act_vals) / len(dpo_act_vals)) if dpo_act_vals else None,
        "mean_grad_norm_last20": (
            sum(r["grad_norm"] for r in round_logs[-20:]) / min(20, len(round_logs)) if round_logs else None
        ),
        "param_counts": count_parameters(model),
        "saved_checkpoints": {str(k): v for k, v in sorted(saved_checkpoints.items())},
        "elapsed_sec": time.perf_counter() - started,
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Choice-SDPO online closed-loop LoRA trainer")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--method", choices=CHOICE_METHOD_CHOICES, default="choice_sdpo")
    parser.add_argument("--induction_mode", choices=CHOICE_INDUCTION_MODES, default="contrastive")
    parser.add_argument("--verification_mode", choices=VERIFICATION_MODES, default="none")
    parser.add_argument("--window_mode", choices=WINDOW_MODES, default="anchored")
    parser.add_argument("--exploration_mode", choices=EXPLORATION_MODES, default="rc_explore")
    parser.add_argument("--rollout_mode", choices=ROLLOUT_MODE_CHOICES, default="mixed_support")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--api_cache_dir", default=None)
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--api_sleep_time", type=float, default=0.25)
    parser.add_argument("--summary_interval", type=int, default=10)
    parser.add_argument("--m3_update_rounds", default="")
    parser.add_argument("--m3_anchor_pairs", type=int, default=8)
    parser.add_argument("--m3_max_pairs_per_update", type=int, default=20)
    parser.add_argument("--m3_max_response_chars", type=int, default=600)
    parser.add_argument("--m3_factuality_guardrail", action="store_true")
    parser.add_argument("--m3_max_rules", type=int, default=4)
    parser.add_argument("--m3_max_tokens", type=int, default=100)
    parser.add_argument("--no_format_retry", action="store_true")
    parser.add_argument("--m3_n_candidates", type=int, default=6)
    parser.add_argument("--m3_max_verify_pairs", type=int, default=40)
    parser.add_argument("--m3_min_verify_pairs", type=int, default=5)
    parser.add_argument("--m3_min_accept_acc", type=float, default=0.60)
    parser.add_argument("--m3_min_bt_improve", type=float, default=0.005)
    parser.add_argument("--m3_verify_gamma", type=float, default=5.0)
    parser.add_argument("--m3_committee_size", type=int, default=3)
    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--lambda_reg", type=float, default=1.0)
    parser.add_argument("--gamma_ok", type=float, default=1.0)
    parser.add_argument("--gamma_bad", type=float, default=5.0)
    parser.add_argument("--gate_kappa", type=float, default=10.0)
    parser.add_argument("--feasible_margin", type=float, default=0.05)
    parser.add_argument("--rubric_floor", type=float, default=0.0)
    parser.add_argument("--n_explore_candidates", type=int, default=4)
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
    parser.add_argument("--confidence_gate_sdpo", action="store_true")
    parser.add_argument("--dpo_residual_mode", choices=DPO_RESIDUAL_MODES, default="m5_agree")
    parser.add_argument("--residual_start_round", type=int, default=30)
    parser.add_argument("--residual_min_acc", type=float, default=0.70)
    parser.add_argument("--residual_margin_tau", type=float, default=0.06)
    parser.add_argument("--cold_dpo_weight", type=float, default=1.0)
    parser.add_argument("--cold_beta_kl", type=float, default=None)
    parser.add_argument("--armorm_model_path", default=DEFAULT_ARMORM_MODEL_PATH)
    parser.add_argument("--no_armorm_offload_cpu", action="store_true")
    parser.add_argument("--no_include_eos", action="store_true")
    parser.add_argument("--rollout_temperature", type=float, default=0.7)
    parser.add_argument("--rollout_top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--save_rounds", default="0,20,40,60,100")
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
    summary = run_choice_training(
        model,
        tokenizer,
        queries,
        user_client,
        args.output_dir,
        attribute=args.attribute,
        method=args.method,
        induction_mode=args.induction_mode,
        verification_mode=args.verification_mode,
        window_mode=args.window_mode,
        exploration_mode=args.exploration_mode,
        rollout_mode=args.rollout_mode,
        summary_interval=args.summary_interval,
        m3_update_rounds=m3_rounds,
        m3_anchor_pairs=args.m3_anchor_pairs,
        m3_max_pairs_per_update=args.m3_max_pairs_per_update,
        m3_max_response_chars=args.m3_max_response_chars,
        m3_factuality_guardrail=args.m3_factuality_guardrail,
        m3_max_rules=args.m3_max_rules,
        m3_max_tokens=args.m3_max_tokens,
        enable_format_retry=not args.no_format_retry,
        m3_n_candidates=args.m3_n_candidates,
        m3_max_verify_pairs=args.m3_max_verify_pairs,
        m3_min_verify_pairs=args.m3_min_verify_pairs,
        m3_min_accept_acc=args.m3_min_accept_acc,
        m3_min_bt_improve=args.m3_min_bt_improve,
        m3_verify_gamma=args.m3_verify_gamma,
        m3_committee_size=args.m3_committee_size,
        proj_dim=args.proj_dim,
        lambda_reg=args.lambda_reg,
        gamma_ok=args.gamma_ok,
        gamma_bad=args.gamma_bad,
        gate_kappa=args.gate_kappa,
        feasible_margin=args.feasible_margin,
        rubric_floor=args.rubric_floor,
        n_explore_candidates=args.n_explore_candidates,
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
        confidence_gate_sdpo=args.confidence_gate_sdpo,
        dpo_residual_mode=args.dpo_residual_mode,
        residual_start_round=args.residual_start_round,
        residual_min_acc=args.residual_min_acc,
        residual_margin_tau=args.residual_margin_tau,
        cold_dpo_weight=args.cold_dpo_weight,
        cold_beta_kl=args.cold_beta_kl,
        armorm_model_path=args.armorm_model_path,
        armorm_offload_cpu=not args.no_armorm_offload_cpu,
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
