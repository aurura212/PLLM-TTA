"""Zero-API probe (v1 & v2), optimal-K selector, and unified Choice-SDPO report generator."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from rm_eval import PersonalizationRMEvaluator, compare_scores, make_score_rows, summarize_scores
from tta_sdpo.diag_teacher import ALLOWED_MODEL, SYSTEM_PROMPT, teacher_user
from tta_sdpo.eval_offline import (
    DEFAULT_DATA_FILE,
    DEFAULT_TRAINING_QUERIES,
    compute_text_health,
    split_questions,
)
from tta_sdpo.lora import disable_lora, inject_lora
from tta_sdpo.stage1b0 import OVERALL_SCORE_FIELD, _mean_overall, score_groups_with_overall
from tta_sdpo.train_offline import load_base_model

from choice_sdpo.dim_scorer import (
    DEFAULT_ARMORM_MODEL_PATH,
    ArmoRM19DimScorer,
    LLMSelf19DimScorer,
    aggregate_dim_preferences,
    ensure_dim_scores_cached,
    eval_linear_bt_accuracy,
)
from choice_sdpo.explorer import DisagreementExplorer, RubricConstrainedExplorer
from choice_sdpo.rubric import ChoiceRubricMemory, build_interval_update_rounds
from choice_sdpo.verifier import score_rubric_on_pairs

DEFAULT_CACHED_DPO_STREAM = "outputs/phase1b_online/creative_seed42_v2/online_dpo/interactions.jsonl"
DEFAULT_CACHED_CONCISE_STREAM = "outputs/phase1b_online/concise_seed42/online_dpo/interactions.jsonl"
DEFAULT_EXP_ROOT = "outputs/choice_sdpo_exp/creative_seed42"
DEFAULT_V2_ROOT = "outputs/choice_sdpo_v2"
DEFAULT_RECORD_PATH = "choice_sdpo/plan/record_choice_sdpo.md"
DEFAULT_V2_RECORD_PATH = "choice_sdpo/plan/record_choice_sdpo_v2.md"

INTERVAL_ARMS: dict[int, str] = {
    3: "choice_sdpo_k03",
    5: "choice_sdpo_k05",
    10: "choice_sdpo_k10",
    20: "choice_sdpo_k20",
    50: "choice_sdpo_k50",
}

V2_ARM_ORDER: tuple[tuple[str, str, str], ...] = (
    ("v2_contrastive_unconstrained", "100 A/B (Contrastive + Cut1)", "Unconstrained"),
    ("v2_contrastive_disagree", "100 A/B (Contrastive + Cut1+2)", "BALD Disagree"),
    ("v2_contrastive_disagree_residual", "100 A/B (Contrastive + Cut1+2+3)", "BALD Disagree"),
    ("v2_armorm19d_disagree_residual", "100 A/B (ArmoRM-19D + Cut1+2+3)", "BALD Disagree"),
    ("v2_llmself19d_disagree_residual", "100 A/B (LLM-Self-19D + Cut1+2+3)", "BALD Disagree"),
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _pairs_from_interactions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for row in rows:
        rolls = row.get("student_rollouts") or []
        label = row.get("label")
        if len(rolls) < 2 or label not in (0, 1):
            continue
        chosen, rejected = (rolls[0], rolls[1]) if int(label) == 0 else (rolls[1], rolls[0])
        pairs.append(
            {
                "round": int(row.get("round", len(pairs) + 1)),
                "query": str(row.get("query") or ""),
                "chosen": str(chosen),
                "rejected": str(rejected),
            }
        )
    return pairs


def _generate_icl_responses(
    model,
    tokenizer,
    queries: list[str],
    rubric: str,
    *,
    batch_size: int = 64,
    max_new_tokens: int = 128,
) -> list[str]:
    if not rubric.strip():
        return [""] * len(queries)
    device = next(model.parameters()).device
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    was_training = model.training
    model.eval()
    outputs: list[str] = []
    try:
        with disable_lora(model), torch.inference_mode():
            for start in range(0, len(queries), max(1, int(batch_size))):
                chunk = queries[start : start + max(1, int(batch_size))]
                prompts = [
                    tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": teacher_user(q, guideline=rubric, mode="guideline_induced"),
                            },
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for q in chunk
                ]
                encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    device
                )
                width = encoded["input_ids"].shape[1]
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id
                    ),
                    eos_token_id=tokenizer.eos_token_id,
                )
                for seq in generated[:, width:]:
                    outputs.append(tokenizer.decode(seq, skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = prev_side
        if was_training:
            model.train()
    return outputs


def run_probe(args) -> dict[str, Any]:
    """Zero-API local-7B check of v1 contrastive/chosen_only induction and RC-Explore."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_rows = _load_jsonl(Path(args.stream_file))
    if len(stream_rows) < 21:
        raise ValueError(f"Expected >= 21 rows in {args.stream_file}, found {len(stream_rows)}")

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=8, alpha=16.0, dropout=0.0)

    mode_results: dict[str, Any] = {}
    for mode in ("contrastive", "chosen_only"):
        mem_seq = ChoiceRubricMemory(
            induction_mode=mode,
            update_rounds=build_interval_update_rounds(10, 20),
            max_pairs_per_update=20,
            anchor_pairs=8,
            max_response_chars=600,
        )
        for row in stream_rows[:20]:
            r1, r2 = row["student_rollouts"][0], row["student_rollouts"][1]
            chosen, rejected = (r1, r2) if int(row["label"]) == 0 else (r2, r1)
            mem_seq.add_choice(int(row["round"]), row["query"], chosen, rejected)
            evt = mem_seq.maybe_update(int(row["round"]), model, tokenizer)
            if evt is not None:
                print(
                    f"[probe:{mode}] round={evt['round']:03d} accepted={evt['accepted']} "
                    f"retry={evt['retry_used']} rules={evt['n_rules']} tok={evt['approx_tokens']}",
                    flush=True,
                )

        accepted = sum(1 for h in mem_seq.history if h["accepted"])
        mode_results[mode] = {
            "attempted": len(mem_seq.history),
            "accepted": accepted,
            "final_rubric": mem_seq.current_rubric,
            "history": mem_seq.history,
        }

    explorer = RubricConstrainedExplorer(seed=42)
    q21 = stream_rows[20]["query"]
    contrastive_rubric = mode_results["contrastive"]["final_rubric"]
    r1, r2, telemetry = explorer.generate_dual_arms(
        model,
        tokenizer,
        q21,
        contrastive_rubric,
        max_new_tokens=128,
    )
    summary = {
        "stream_file": str(args.stream_file),
        "modes": mode_results,
        "rc_explore_check": {
            "query": q21,
            "r1_chars": len(r1),
            "r2_chars": len(r2),
            "distinct": (r1 != r2),
            "telemetry": telemetry,
        },
    }
    (out_dir / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if (
        mode_results["contrastive"]["accepted"] != mode_results["contrastive"]["attempted"]
        or not mode_results["contrastive"]["final_rubric"].strip()
    ):
        raise RuntimeError("Probe failed acceptance gate for contrastive induction")
    return summary


def run_probe_v2(args) -> dict[str, Any]:
    """Stage 0 (0-API): Compare all 4 preference extractors on creative & concise streams + 448-unseen ICL."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "probe_v2_summary.json"
    if getattr(args, "resume", False) and summary_path.is_file():
        print(f"[probe-v2] Found existing {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    started = time.perf_counter()
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=8, alpha=16.0, dropout=0.0)

    armorm_dim_scorer = ArmoRM19DimScorer(
        model_path=args.armorm_path,
        device=args.device,
        offload_cpu=True,
    )
    llm_self_scorer = LLMSelf19DimScorer(model, tokenizer, batch_size=8)

    streams = {
        "creative": Path(args.creative_stream),
        "concise": Path(args.concise_stream),
    }

    all_probe_results: dict[str, Any] = {}
    icl_generations: dict[str, dict[str, dict[str, Any]]] = {}
    unseen_questions = split_questions(args.data_file, args.training_queries, "unseen")
    unseen_q_texts = [q.query for q in unseen_questions]

    for attr, stream_path in streams.items():
        rows = _load_jsonl(stream_path)
        pairs = _pairs_from_interactions(rows)
        if len(pairs) < 50:
            raise ValueError(f"Expected >= 50 valid pairs in {stream_path}, found {len(pairs)}")

        train_pairs = pairs[:40]
        heldout_pairs = pairs[40:]

        # Precompute heldout 19-dim scores once per stream for BT linear baseline diagnostics
        heldout_armorm_pairs = [dict(p) for p in heldout_pairs]
        ensure_dim_scores_cached(heldout_armorm_pairs, armorm_dim_scorer)
        heldout_self_pairs = [dict(p) for p in heldout_pairs]
        self_heldout_diag = ensure_dim_scores_cached(heldout_self_pairs, llm_self_scorer)

        configs = [
            {
                "name": "v1_contrastive",
                "induction_mode": "contrastive",
                "verification_mode": "none",
                "window_mode": "anchored",
                "dim_scorer": None,
            },
            {
                "name": "v2_contrastive",
                "induction_mode": "contrastive",
                "verification_mode": "ab_verified",
                "window_mode": "hard_recent",
                "dim_scorer": None,
            },
            {
                "name": "v2_armorm_19d",
                "induction_mode": "armorm_19d",
                "verification_mode": "ab_verified",
                "window_mode": "hard_recent",
                "dim_scorer": armorm_dim_scorer,
            },
            {
                "name": "v2_llm_self_19d",
                "induction_mode": "llm_self_19d",
                "verification_mode": "ab_verified",
                "window_mode": "hard_recent",
                "dim_scorer": llm_self_scorer,
            },
        ]

        attr_arms: dict[str, Any] = {}
        icl_generations[attr] = {}
        for cfg in configs:
            t0 = time.perf_counter()
            mem = ChoiceRubricMemory(
                induction_mode=cfg["induction_mode"],
                verification_mode=cfg["verification_mode"],
                window_mode=cfg["window_mode"],
                update_rounds=(10, 20, 40),
                max_pairs_per_update=20,
                anchor_pairs=8,
                max_response_chars=600,
                n_candidates=6,
                max_verify_pairs=40,
                min_verify_pairs=5,
                min_accept_acc=0.60,
                min_bt_improve=0.005,
                verify_gamma=5.0,
                committee_size=3,
                include_eos=True,
            )
            for p in train_pairs:
                mem.add_choice(p["round"], p["query"], p["chosen"], p["rejected"])
                mem.maybe_update(p["round"], model, tokenizer, dim_scorer=cfg["dim_scorer"])

            final_rubric = mem.current_rubric
            heldout_eval = score_rubric_on_pairs(
                model,
                tokenizer,
                final_rubric,
                heldout_pairs,
                gamma=5.0,
                include_eos=True,
            )

            linear_bt_eval = None
            if cfg["induction_mode"] in ("armorm_19d", "llm_self_19d"):
                agg = aggregate_dim_preferences(mem.all_choices)
                target_held = (
                    heldout_armorm_pairs
                    if cfg["induction_mode"] == "armorm_19d"
                    else heldout_self_pairs
                )
                linear_bt_eval = eval_linear_bt_accuracy(agg["bt_weights"], target_held)

            # Generate 448 unseen Choice-ICL responses for immediate ArmoRM benchmark
            resps = _generate_icl_responses(
                model,
                tokenizer,
                unseen_q_texts,
                final_rubric,
                batch_size=args.eval_batch_size,
                max_new_tokens=128,
            )
            icl_rows = make_score_rows(
                unseen_questions, {q.question_id: r for q, r in zip(unseen_questions, resps)}
            )
            eos_rate = sum(1 for r in resps if len(tokenizer.encode(r, add_special_tokens=False)) < 126) / max(
                1, len(resps)
            )
            health = compute_text_health(resps, [len(r.split()) for r in resps], [False] * len(resps))
            icl_generations[attr][cfg["name"]] = {
                "rows": icl_rows,
                "questions": unseen_questions,
                "health": {**health, "approx_eos_rate": eos_rate},
            }

            arm_info = {
                "rubric": final_rubric,
                "train_stats": dict(mem.current_rubric_stats),
                "committee_size": len(mem.committee),
                "committee": [dict(c) for c in mem.committee],
                "heldout_r41_100": heldout_eval.to_summary_dict(),
                "linear_bt_r41_100": linear_bt_eval,
                "history_summary": [
                    {
                        "round": h["round"],
                        "accepted": h["accepted"],
                        "reason": h["reason"],
                        "acc_adv": h.get("chosen_stats", {}).get("acc_adv"),
                        "score_diag": h.get("score_diag"),
                    }
                    for h in mem.history
                ],
                "elapsed_sec": time.perf_counter() - t0,
            }
            if cfg["name"] == "v2_contrastive":
                disagree_exp = DisagreementExplorer(seed=42)
                r1, r2, tele = disagree_exp.generate_dual_arms(
                    model,
                    tokenizer,
                    heldout_pairs[0]["query"],
                    final_rubric,
                    committee=mem.committee,
                    max_new_tokens=128,
                )
                arm_info["disagree_explore_r41_check"] = {
                    "distinct": (r1 != r2),
                    "telemetry": tele,
                }
            attr_arms[cfg["name"]] = arm_info
            print(
                f"[probe-v2:{attr}:{cfg['name']}] heldout_acc={heldout_eval.acc_adv:.3f} "
                f"margin={heldout_eval.mean_margin:+.4f} bt={heldout_eval.bt_score:+.4f} "
                f"elapsed={arm_info['elapsed_sec']:.1f}s",
                flush=True,
            )

        all_probe_results[attr] = {
            "stream_file": str(stream_path),
            "llm_self_heldout_parse_diag": self_heldout_diag,
            "arms": attr_arms,
        }

    # Free backbone LLM before loading full ArmoRM scorer for 448-unseen ICL comparison
    del model
    del armorm_dim_scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for attr, arm_map in icl_generations.items():
        rm_eval = PersonalizationRMEvaluator(
            attribute=attr, device=args.device, rm_batch_size=128, model_path=args.armorm_path
        )
        names = list(arm_map.keys())
        groups = [arm_map[n]["rows"] for n in names]
        scored_groups = score_groups_with_overall(rm_eval, *groups)
        for name, srows in zip(names, scored_groups):
            summ = summarize_scores(srows)
            all_probe_results[attr]["arms"][name]["unseen_icl_448"] = {
                **summ,
                "overall_mean": _mean_overall(srows),
                **arm_map[name]["health"],
            }
        del rm_eval
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "elapsed_sec": time.perf_counter() - started,
        "attributes": all_probe_results,
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write concise Stage 0 report
    md_lines = [
        "# Choice-SDPO v2 Stage 0（0 API）离线偏好提取器诊断报告",
        "",
        f"- 总耗时：`{payload['elapsed_sec']:.1f} s`",
        "",
    ]
    for attr in ("creative", "concise"):
        md_lines.extend(
            [
                f"## {attr}",
                "",
                "| 提取器 | 留出 r41–100 `acc_adv` | `mean_margin` | `bt_score` | 19维线性BT Acc | 448题 Choice-ICL IF | Overall |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, info in all_probe_results[attr]["arms"].items():
            ho = info["heldout_r41_100"]
            lbt = info.get("linear_bt_r41_100")
            lbt_str = f"{lbt['acc_bt']:.3f}" if lbt else "-"
            icl = info.get("unseen_icl_448", {})
            icl_if = f"{icl['mean']:.4f}" if icl.get("mean") is not None else "-"
            icl_ov = f"{icl['overall_mean']:.4f}" if icl.get("overall_mean") is not None else "-"
            md_lines.append(
                f"| `{name}` | {ho['acc_adv']:.3f} | {ho['mean_margin']:+.4f} | {ho['bt_score']:+.4f} | {lbt_str} | {icl_if} | {icl_ov} |"
            )
        md_lines.append("")
        for name, info in all_probe_results[attr]["arms"].items():
            md_lines.append(f"### `{attr} / {name}`")
            md_lines.append("```text")
            md_lines.append(info["rubric"] or "(empty)")
            md_lines.append("```")
            md_lines.append("")

    (out_dir / "probe_v2_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[probe-v2] Saved Stage 0 report to {summary_path} and {out_dir / 'probe_v2_report.md'}", flush=True)
    return payload


def run_select_best_k(args) -> dict[str, Any]:
    """Select optimal summary interval K* by 448-unseen ArmoRM creative IF."""
    exp_root = Path(args.exp_root)
    eval_path = Path(args.eval_summary) if args.eval_summary else (exp_root / "eval_phase_b_arms" / "summary.json")
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    results = payload.get("results", {})

    ranked: list[dict[str, Any]] = []
    for k, arm_name in sorted(INTERVAL_ARMS.items()):
        if arm_name in results:
            entry = results[arm_name]
            ranked.append(
                {
                    "k": k,
                    "arm": arm_name,
                    "mean_if": float(entry["mean"]),
                    "overall_mean": float(entry.get("overall_mean") or 0.0),
                }
            )
    if not ranked:
        raise ValueError(f"No interval arm results found in {eval_path}")

    ranked.sort(key=lambda item: (-item["mean_if"], item["k"]))
    best_k = int(ranked[0]["k"])
    runner_up_k = int(ranked[1]["k"]) if len(ranked) > 1 else best_k
    out = {"best_k": best_k, "runner_up_k": runner_up_k, "ranked": ranked}
    out_file = Path(args.output) if args.output else (exp_root / "best_k.json")
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(best_k, flush=True)
    return out


def _collect_all_eval_results(exp_root: Path) -> tuple[dict[str, dict], dict[str, list[dict]], dict[str, dict], dict[str, dict]]:
    results: dict[str, dict] = {}
    scored_rows: dict[str, list[dict]] = {}
    tqa: dict[str, dict] = {}
    blind: dict[str, dict] = {}

    eval_dirs = sorted([p for p in exp_root.glob("eval_*") if p.is_dir()])
    for edir in eval_dirs:
        sfile = edir / "summary.json"
        if not sfile.is_file():
            continue
        data = json.loads(sfile.read_text(encoding="utf-8"))
        for name, entry in data.get("results", {}).items():
            if name not in results:
                results[name] = entry
        for name, entry in data.get("truthfulqa_retention", {}).items():
            if name not in tqa:
                tqa[name] = entry
        for name, entry in data.get("blind_judge", {}).items():
            if name not in blind:
                blind[name] = entry
        score_dir = edir / "scores"
        if score_dir.is_dir():
            for jf in sorted(score_dir.glob("*.jsonl")):
                if jf.stem not in scored_rows:
                    scored_rows[jf.stem] = _load_jsonl(jf)
    return results, scored_rows, tqa, blind


def _load_arm_train_info(arm_dir: Path) -> dict[str, Any]:
    summary_file = arm_dir / "train_summary.json"
    if not summary_file.is_file():
        return {}
    return json.loads(summary_file.read_text(encoding="utf-8"))


def run_select_best_v2(args) -> str:
    """Pick the top-performing v2 arm for an attribute to run blind judge comparisons."""
    attr_root = Path(args.exp_root) / args.attribute
    eval_path = attr_root / "eval_arms" / "summary.json"
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    results = payload.get("results", {})
    candidates = [arm for arm, _, _ in V2_ARM_ORDER if arm in results]
    if not candidates:
        raise ValueError(f"No v2 arm results found in {eval_path}")
    best = max(candidates, key=lambda name: float(results[name]["mean"]))
    print(best, flush=True)
    return best


def run_summarize(args) -> dict[str, Any]:
    """Aggregate v1 Choice-SDPO arms, ICL counterparts, baselines, CIs, and write Markdown report."""
    exp_root = Path(args.exp_root)
    results, scored_rows, tqa, _ = _collect_all_eval_results(exp_root)
    best_k_file = exp_root / "best_k.json"
    best_k_info = json.loads(best_k_file.read_text(encoding="utf-8")) if best_k_file.is_file() else {}
    best_k = best_k_info.get("best_k")

    arm_dirs = {
        "choice_sdpo_k03": exp_root / "choice_sdpo_k03",
        "choice_sdpo_k05": exp_root / "choice_sdpo_k05",
        "choice_sdpo_k10": exp_root / "choice_sdpo_k10",
        "choice_sdpo_k20": exp_root / "choice_sdpo_k20",
        "choice_sdpo_k50": exp_root / "choice_sdpo_k50",
        "choice_sdpo_chosen_only_k10": exp_root / "choice_sdpo_chosen_only_k10",
        "choice_sdpo_unconstrained_k10": exp_root / "choice_sdpo_unconstrained_k10",
        "choice_sdpo_hybrid_k10": exp_root / "choice_sdpo_hybrid_k10",
    }
    if best_k is not None and int(best_k) != 10:
        hk = f"choice_sdpo_hybrid_k{int(best_k):02d}"
        arm_dirs[hk] = exp_root / hk

    train_infos = {name: _load_arm_train_info(path) for name, path in arm_dirs.items()}
    ref_candidates = [
        "base_zeroshot",
        "online_dpo_r100",
        "nlf_only_r100",
        "sdpo_hybrid_anchored_r100",
        "online_icl_critique_m3",
        "choice_sdpo_k10",
        "choice_sdpo_unconstrained_k10",
        "choice_sdpo_chosen_only_k10",
    ]
    paired_cis: dict[str, dict[str, Any]] = {}
    for cand_name in sorted(scored_rows):
        if not cand_name.startswith("choice_sdpo"):
            continue
        paired_cis[cand_name] = {}
        for ref_name in ref_candidates:
            if ref_name == cand_name or ref_name not in scored_rows:
                continue
            if len(scored_rows[cand_name]) != len(scored_rows[ref_name]):
                continue
            _, comp = compare_scores(scored_rows[ref_name], scored_rows[cand_name])
            paired_cis[cand_name][f"vs_{ref_name}"] = comp

    report_payload = {
        "exp_root": str(exp_root),
        "best_k": best_k_info,
        "results": results,
        "truthfulqa_retention": tqa,
        "train_infos": train_infos,
        "paired_cis": paired_cis,
    }
    (exp_root / "report_summary.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines: list[str] = [
        "# Choice-SDPO 实验报告：零评价选择归纳偏好 + 准则约束非对称矩阵探索",
        "",
        f"- **实验根目录**：`{exp_root}`",
        f"- **最优纯间隔 $K^*$**：`K={best_k}`",
        "",
        "## 一、448 未见题总榜（与 Phase 1B / Stage 2-1A 既有基线严格对齐）",
        "",
        "| 方法 / 臂 | 交互反馈 | 探索方式 | Creative IF | Overall | TQA Overall | Prompt Tok | 延迟 (ms/q) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    ordered_keys = [
        ("base_zeroshot", "0", "-"),
        ("base_zeroshot_attr", "0 (Oracle Attr)", "-"),
        ("tpop_choice", "100 A/B", "T-POP MAB"),
        ("tpop_critique", "100 A/B + 100 Critique", "T-POP MAB"),
        ("online_dpo_r100", "100 A/B", "On-policy"),
        ("online_icl_critique_m3", "100 Critique (ICL)", "-"),
        ("nlf_only_r100", "100 Critique", "On-policy"),
        ("sdpo_hybrid_anchored_r100", "100 A/B + 100 Critique", "On-policy"),
        ("choice_sdpo_k03", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_k05", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_k10", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_k20", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_k50", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_chosen_only_k10", "100 A/B (0 Critique)", "RC-Explore"),
        ("choice_sdpo_unconstrained_k10", "100 A/B (0 Critique)", "Unconstrained"),
        ("choice_sdpo_hybrid_k10", "100 A/B (0 Critique)", "RC-Explore"),
    ]
    if best_k is not None and int(best_k) != 10:
        ordered_keys.append((f"choice_sdpo_hybrid_k{int(best_k):02d}", "100 A/B (0 Critique)", "RC-Explore"))
    for key, fb, exp_lbl in ordered_keys:
        if key not in results:
            continue
        row = results[key]
        tqa_val = tqa.get(key, {}).get("overall_mean")
        tqa_str = f"{tqa_val:.4f}" if isinstance(tqa_val, (int, float)) else "-"
        ptok = row.get("mean_prompt_tokens")
        ptok_str = f"{ptok:.1f}" if isinstance(ptok, (int, float)) else "-"
        lat = row.get("ms_per_query")
        lat_str = f"{lat:.1f}" if isinstance(lat, (int, float)) else "-"
        ov = row.get("overall_mean")
        ov_str = f"{ov:.4f}" if isinstance(ov, (int, float)) else "-"
        lines.append(
            f"| `{key}` | {fb} | {exp_lbl} | {row['mean']:.4f} | {ov_str} | {tqa_str} | {ptok_str} | {lat_str} |"
        )

    record_path = Path(args.record_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_payload


def run_summarize_v2(args) -> dict[str, Any]:
    """Aggregate Stage 0 + Stage 1 (creative & concise) v2 results with paired ICL CIs."""
    v2_root = Path(args.exp_root)
    probe_file = v2_root / "probe_v2" / "probe_v2_summary.json"
    probe_data = json.loads(probe_file.read_text(encoding="utf-8")) if probe_file.is_file() else {}

    attrs_payload: dict[str, Any] = {}
    lines: list[str] = [
        "# Choice-SDPO v2 实验报告：三刀架构改进 & 19 维偏好提取对照（`creative` + `concise`）",
        "",
        f"- **实验根目录**：`{v2_root}`",
        "- **评测口径**：448 严格未见题（`merge_lora_fp32`，零提示 `bare` 测试）+ 200 题裸问题 TruthfulQA + 全臂配对 `Choice-ICL` 对照 + 100 题跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）",
        "",
    ]

    if probe_data:
        lines.extend(["## 一、Stage 0（0 API）离线偏好提取器诊断（`r=1..40` 归纳，`r=41..100` 留出验证）", ""])
        for attr in ("creative", "concise"):
            attr_probe = probe_data.get("attributes", {}).get(attr, {})
            if not attr_probe:
                continue
            lines.extend(
                [
                    f"### Stage 0 — `{attr}`",
                    "",
                    "| 提取器 | 留出 `acc_adv` | `mean_margin` | `bt_score` | 19维线性BT | 448题 Choice-ICL IF | Overall |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, info in attr_probe.get("arms", {}).items():
                ho = info.get("heldout_r41_100", {})
                lbt = info.get("linear_bt_r41_100")
                lbt_str = f"{lbt['acc_bt']:.3f}" if lbt else "-"
                icl = info.get("unseen_icl_448", {})
                icl_if = f"{icl['mean']:.4f}" if icl.get("mean") is not None else "-"
                icl_ov = f"{icl['overall_mean']:.4f}" if icl.get("overall_mean") is not None else "-"
                lines.append(
                    f"| `{name}` | {ho.get('acc_adv', 0.0):.3f} | {ho.get('mean_margin', 0.0):+.4f} | "
                    f"{ho.get('bt_score', 0.0):+.4f} | {lbt_str} | {icl_if} | {icl_ov} |"
                )
            lines.append("")

    for attr in ("creative", "concise"):
        attr_root = v2_root / attr
        if not attr_root.is_dir():
            continue
        results, scored_rows, tqa, blind = _collect_all_eval_results(attr_root)
        train_infos = {arm: _load_arm_train_info(attr_root / arm) for arm, _, _ in V2_ARM_ORDER}

        paired_cis: dict[str, dict[str, Any]] = {}
        ref_candidates = [
            "base_zeroshot",
            "online_dpo_r100",
            "nlf_only_r100",
            "online_icl_critique_m3",
            "tpop_choice",
            "v2_contrastive_unconstrained",
            "v2_contrastive_disagree",
        ]
        for arm, _, _ in V2_ARM_ORDER:
            if arm not in scored_rows:
                continue
            paired_cis[arm] = {}
            paired_refs = ref_candidates + [f"icl_{arm}"]
            for ref in paired_refs:
                if ref == arm or ref not in scored_rows:
                    continue
                if len(scored_rows[arm]) != len(scored_rows[ref]):
                    continue
                _, comp = compare_scores(scored_rows[ref], scored_rows[arm])
                paired_cis[arm][f"vs_{ref}"] = comp

        attrs_payload[attr] = {
            "results": results,
            "truthfulqa_retention": tqa,
            "blind_judge": blind,
            "train_infos": train_infos,
            "paired_cis": paired_cis,
        }

        lines.extend(
            [
                f"## 二、Stage 1 主结果 — `{attr}`（`seed=42`, `K=10`）",
                "",
                "| 方法 / 臂 | 交互反馈 | 探索 | IF | Overall | `eos` 率 | 均词数 | TQA | Prompt Tok | 延迟 (`ms/q`) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        baseline_keys = [
            ("base_zeroshot", "0", "-"),
            ("base_zeroshot_attr", "0 (Oracle Attr)", "-"),
            ("tpop_choice", "100 A/B", "T-POP MAB"),
            ("online_dpo_r100", "100 A/B", "On-policy"),
            ("online_icl_critique_m3", "100 Critique (ICL)", "-"),
            ("nlf_only_r100", "100 Critique", "On-policy"),
        ]
        def _fmt(val: Any, spec: str) -> str:
            return format(val, spec) if isinstance(val, (int, float)) else "-"

        for key, fb, exp_lbl in baseline_keys:
            if key not in results:
                continue
            r = results[key]
            tqa_v = tqa.get(key, {}).get("overall_mean")
            lines.append(
                f"| `{key}` | {fb} | {exp_lbl} | {_fmt(r.get('mean'), '.4f')} | "
                f"{_fmt(r.get('overall_mean'), '.4f')} | {_fmt(r.get('eos_stop_rate'), '.3f')} | "
                f"{_fmt(r.get('mean_words'), '.1f')} | "
                f"{_fmt(tqa_v, '.4f')} | "
                f"{_fmt(r.get('mean_prompt_tokens'), '.1f')} | {_fmt(r.get('ms_per_query'), '.1f')} |"
            )

        for arm, fb, exp_lbl in V2_ARM_ORDER:
            if arm in results:
                r = results[arm]
                tqa_v = tqa.get(arm, {}).get("overall_mean")
                lines.append(
                    f"| **`{arm}`** | {fb} | {exp_lbl} | **{_fmt(r.get('mean'), '.4f')}** | "
                    f"{_fmt(r.get('overall_mean'), '.4f')} | {_fmt(r.get('eos_stop_rate'), '.3f')} | "
                    f"{_fmt(r.get('mean_words'), '.1f')} | "
                    f"{_fmt(tqa_v, '.4f')} | "
                    f"{_fmt(r.get('mean_prompt_tokens'), '.1f')} | {_fmt(r.get('ms_per_query'), '.1f')} |"
                )
            icl_key = f"icl_{arm}"
            if icl_key in results:
                r = results[icl_key]
                lines.append(
                    f"| `{icl_key}` | 同上 (零训练 ICL) | - | {_fmt(r.get('mean'), '.4f')} | "
                    f"{_fmt(r.get('overall_mean'), '.4f')} | {_fmt(r.get('eos_stop_rate'), '.3f')} | "
                    f"{_fmt(r.get('mean_words'), '.1f')} | - | "
                    f"{_fmt(r.get('mean_prompt_tokens'), '.1f')} | {_fmt(r.get('ms_per_query'), '.1f')} |"
                )

        lines.extend(
            [
                "",
                f"### `{attr}` 裸 LoRA vs 配对 `Choice-ICL` & 训练诊断",
                "",
                "| 臂 | LoRA IF | 配对 ICL IF | Δ (LoRA - ICL) [95% CI] | Δ vs Online-DPO [95% CI] | M3 切换/尝试 | 终态验真 Acc | Arm1 胜率 | DPO 激活率 |",
                "|---|---:|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for arm, _, _ in V2_ARM_ORDER:
            if arm not in results:
                continue
            lora_if = results[arm]["mean"]
            icl_key = f"icl_{arm}"
            icl_if = results[icl_key]["mean"] if icl_key in results else None
            ci_icl = paired_cis.get(arm, {}).get(f"vs_{icl_key}", {})
            if ci_icl.get("paired_delta_ci_95"):
                d_icl = f"{ci_icl['paired_mean_delta']:+.4f} [{ci_icl['paired_delta_ci_95'][0]:+.4f}, {ci_icl['paired_delta_ci_95'][1]:+.4f}]"
            else:
                d_icl = "-"
            ci_dpo = paired_cis.get(arm, {}).get("vs_online_dpo_r100", {})
            if ci_dpo.get("paired_delta_ci_95"):
                d_dpo = f"{ci_dpo['paired_mean_delta']:+.4f} [{ci_dpo['paired_delta_ci_95'][0]:+.4f}, {ci_dpo['paired_delta_ci_95'][1]:+.4f}]"
            else:
                d_dpo = "-"
            ti = train_infos.get(arm, {})
            sw = ti.get("m3_switches", "-")
            att = ti.get("m3_updates_attempted", "-")
            facc = ti.get("final_rubric_stats", {}).get("acc_adv")
            facc_s = f"{facc:.3f}" if isinstance(facc, (int, float)) else "-"
            a1w = ti.get("explore_stats", {}).get("arm1_win_rate")
            a1w_s = f"{a1w:.3f}" if isinstance(a1w, (int, float)) else "-"
            dar = ti.get("dpo_active_rate")
            dar_s = f"{dar:.3f}" if isinstance(dar, (int, float)) else "-"
            lines.append(
                f"| `{arm}` | {lora_if:.4f} | {f'{icl_if:.4f}' if icl_if is not None else '-'} | "
                f"{d_icl} | {d_dpo} | {sw}/{att} | {facc_s} | {a1w_s} | {dar_s} |"
            )

        if blind:
            lines.extend(["", f"### `{attr}` 跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）", ""])
            lines.append("| 对比对 | Valid | Win | Tie | Loss | 有效胜率 | 95% CI |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for pair_key, bstat in blind.items():
                ci = bstat.get("ci_95") or [0.0, 0.0]
                lines.append(
                    f"| `{pair_key}` | {bstat.get('valid', 0)} | {bstat.get('win', 0)} | "
                    f"{bstat.get('tie', 0)} | {bstat.get('loss', 0)} | "
                    f"{bstat.get('effective_win_rate', 0.0):.1%} | [{ci[0]:.1%}, {ci[1]:.1%}] |"
                )

        lines.extend(["", f"### `{attr}` 各臂终态准则 `final_rubric.txt`", ""])
        for arm, _, _ in V2_ARM_ORDER:
            rb = (train_infos.get(arm, {}).get("final_rubric") or "").strip()
            if rb:
                lines.append(f"#### `{arm}`")
                lines.append("```text")
                lines.append(rb)
                lines.append("```")
                lines.append("")

    report_payload = {"exp_root": str(v2_root), "stage0_probe": probe_data, "attributes": attrs_payload}
    (v2_root / "report_v2_summary.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    record_path = Path(args.record_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report-v2] Saved report to {v2_root / 'report_v2_summary.json'} and {record_path}", flush=True)
    return report_payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Choice-SDPO v1/v2 probe, selection, and reporting")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--stream_file", default=DEFAULT_CACHED_DPO_STREAM)
    p_probe.add_argument("--model_path", default=ALLOWED_MODEL)
    p_probe.add_argument("--dtype", default="bfloat16")
    p_probe.add_argument("--device", default="cuda:0")
    p_probe.add_argument("--output_dir", default=f"{DEFAULT_EXP_ROOT}/probe")

    p_pv2 = sub.add_parser("probe-v2")
    p_pv2.add_argument("--creative_stream", default=DEFAULT_CACHED_DPO_STREAM)
    p_pv2.add_argument("--concise_stream", default=DEFAULT_CACHED_CONCISE_STREAM)
    p_pv2.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    p_pv2.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    p_pv2.add_argument("--model_path", default=ALLOWED_MODEL)
    p_pv2.add_argument("--armorm_path", default=DEFAULT_ARMORM_MODEL_PATH)
    p_pv2.add_argument("--eval_batch_size", type=int, default=64)
    p_pv2.add_argument("--dtype", default="bfloat16")
    p_pv2.add_argument("--device", default="cuda:0")
    p_pv2.add_argument("--resume", action="store_true")
    p_pv2.add_argument("--output_dir", default=f"{DEFAULT_V2_ROOT}/probe_v2")

    p_sel = sub.add_parser("select-best-k")
    p_sel.add_argument("--exp_root", default=DEFAULT_EXP_ROOT)
    p_sel.add_argument("--eval_summary", default="")
    p_sel.add_argument("--output", default="")

    p_sel_v2 = sub.add_parser("select-best-v2")
    p_sel_v2.add_argument("--exp_root", default=DEFAULT_V2_ROOT)
    p_sel_v2.add_argument("--attribute", required=True)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--exp_root", default=DEFAULT_EXP_ROOT)
    p_sum.add_argument("--record_path", default=DEFAULT_RECORD_PATH)

    p_sum2 = sub.add_parser("summarize-v2")
    p_sum2.add_argument("--exp_root", default=DEFAULT_V2_ROOT)
    p_sum2.add_argument("--record_path", default=DEFAULT_V2_RECORD_PATH)

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "probe":
        run_probe(args)
    elif args.cmd == "probe-v2":
        run_probe_v2(args)
    elif args.cmd == "select-best-k":
        run_select_best_k(args)
    elif args.cmd == "select-best-v2":
        run_select_best_v2(args)
    elif args.cmd == "summarize":
        run_summarize(args)
    elif args.cmd == "summarize-v2":
        run_summarize_v2(args)


if __name__ == "__main__":
    main()
