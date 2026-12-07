"""Stage 2: MathDial 2x2 evaluation (Base, SDPO, Strong ICL, SDPO+ICL), blind sheet export, and paired transition analysis."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import random
from typing import Any

import torch

from rm_eval import Question
from tta_sdpo.diag_teacher import ALLOWED_MODEL
from tta_sdpo.eval_online import (
    active_spec_adapter,
    generate_with_prompt_stats,
    load_raw_history_comments,
    load_rubric_from_path,
)
from tta_sdpo.lora import inject_lora
from tta_sdpo.mathdial_data import (
    DEFAULT_SPLITS_DIR,
    VALID_STUDENTS,
    build_strong_icl_prompt,
    get_student_persona,
    load_jsonl,
)
from tta_sdpo.mathdial_user import MathDialBlindScorer
from tta_sdpo.online_user import DEFAULT_BLIND_JUDGE_MODEL, DEFAULT_USER_MODEL
from tta_sdpo.train_offline import load_base_model

CONDITIONS = ("base", "sdpo", "strong_icl", "sdpo_icl")
PAIRED_COMPARISONS = (
    ("base", "sdpo"),
    ("strong_icl", "sdpo_icl"),
    ("strong_icl", "sdpo"),
    ("base", "strong_icl"),
)


def export_blind_sheets(
    student_id: str,
    records: list[dict[str, Any]],
    responses_by_cond: dict[str, dict[int, str]],
    out_dir: str | Path,
    *,
    seed: int = 42,
) -> dict[str, str]:
    """Export randomized blinded CSV + Markdown grading sheets and a separate blind key JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    persona = get_student_persona(student_id)
    rng = random.Random(f"{seed}:{student_id}")

    blind_key: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    md_lines = [
        f"# Blind Human Grading Sheet — {persona['zh_name']} (`{student_id}`)\n",
        f"**偏好规则 / Preference Spec**:\n```\n{persona['preference_spec']}\n```\n",
        "每条回复请打两项（0 或 1）：\n"
        "1. `preference_followed`: 是否遵守该学生偏好的引导顺序（且保留自行解题空间、不剧透答案）\n"
        "2. `math_correct_targeted`: 是否针对真实第一处错步给出且数学正确的引导\n\n---\n",
    ]

    for idx, rec in enumerate(records, start=1):
        qid = int(rec["qid"])
        cond_order = list(CONDITIONS)
        rng.shuffle(cond_order)
        md_lines.append(f"## Problem {idx} (`qid={qid}`)\n")
        md_lines.append(f"**Question**: {rec['question']}\n")
        md_lines.append(f"**Student Incorrect Solution**:\n```\n{rec['student_incorrect_solution']}\n```\n")
        md_lines.append(f"**Reference Ground Truth**:\n```\n{rec['ground_truth']}\n```\n")
        md_lines.append(f"**Known Confusion**: {rec['teacher_described_confusion']}\n")

        for slot_idx, cond in enumerate(cond_order, start=1):
            blind_id = f"{student_id}_q{qid}_r{slot_idx}"
            resp_text = responses_by_cond[cond][qid]
            blind_key.append(
                {
                    "blind_id": blind_id,
                    "student": student_id,
                    "qid": qid,
                    "slot": slot_idx,
                    "condition": cond,
                }
            )
            csv_rows.append(
                {
                    "blind_id": blind_id,
                    "qid": qid,
                    "slot": slot_idx,
                    "question": rec["question"],
                    "student_incorrect_solution": rec["student_incorrect_solution"],
                    "ground_truth": rec["ground_truth"],
                    "teacher_described_confusion": rec["teacher_described_confusion"],
                    "tutor_reply": resp_text,
                    "preference_followed": "",
                    "math_correct_targeted": "",
                    "notes": "",
                }
            )
            md_lines.append(f"### `{blind_id}`\n> {resp_text}\n")
            md_lines.append("- `preference_followed` (0/1): \n- `math_correct_targeted` (0/1): \n")
        md_lines.append("\n---\n")

    csv_path = out_path / f"blind_eval_sheet_{student_id}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    md_path = out_path / f"blind_eval_sheet_{student_id}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    key_path = out_path / f"blind_key_{student_id}.json"
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"csv": str(csv_path), "md": str(md_path), "key": str(key_path)}


def compute_paired_transitions(
    scores_a: dict[int, dict[str, int]],
    scores_b: dict[int, dict[str, int]],
    field: str,
) -> dict[str, Any]:
    """Compute same-qid paired transition counts from condition A -> condition B."""
    shared_qids = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    v2c = 0  # 0 -> 1
    c2v = 0  # 1 -> 0
    stay1 = 0  # 1 -> 1
    stay0 = 0  # 0 -> 0
    valid = 0
    for qid in shared_qids:
        va = scores_a[qid].get(field)
        vb = scores_b[qid].get(field)
        if va not in (0, 1) or vb not in (0, 1):
            continue
        valid += 1
        if va == 0 and vb == 1:
            v2c += 1
        elif va == 1 and vb == 0:
            c2v += 1
        elif va == 1 and vb == 1:
            stay1 += 1
        else:
            stay0 += 1
    return {
        "n_paired": valid,
        "viol_to_comply_0_to_1": v2c,
        "comply_to_viol_1_to_0": c2v,
        "stay_comply_1_to_1": stay1,
        "stay_viol_0_to_0": stay0,
        "net_gain": v2c - c2v,
    }


def summarize_condition_scores(
    student_id: str,
    scores_by_cond: dict[str, dict[int, dict[str, Any]]],
    *,
    prompt_health: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-condition compliance/correctness rates and same-problem paired transitions."""
    per_cond: dict[str, Any] = {}
    enriched: dict[str, dict[int, dict[str, int]]] = {}

    for cond in CONDITIONS:
        qmap = scores_by_cond.get(cond, {})
        enriched[cond] = {}
        pref_vals: list[int] = []
        math_vals: list[int] = []
        both_vals: list[int] = []
        for qid, row in sorted(qmap.items()):
            pf = row.get("preference_followed")
            mc = row.get("math_correct_targeted")
            if pf in (0, 1) and mc in (0, 1):
                both = 1 if (pf == 1 and mc == 1) else 0
                pref_vals.append(int(pf))
                math_vals.append(int(mc))
                both_vals.append(both)
                enriched[cond][int(qid)] = {
                    "preference_followed": int(pf),
                    "math_correct_targeted": int(mc),
                    "both_ok": both,
                }
        n = len(pref_vals)
        pref_rate = (sum(pref_vals) / n) if n else None
        math_rate = (sum(math_vals) / n) if n else None
        both_rate = (sum(both_vals) / n) if n else None
        entry: dict[str, Any] = {
            "n_scored": n,
            "preference_followed_count": sum(pref_vals),
            "preference_followed_rate": pref_rate,
            "recurrence_violation_rate": (1.0 - pref_rate) if pref_rate is not None else None,
            "math_correct_count": sum(math_vals),
            "math_correct_rate": math_rate,
            "both_ok_count": sum(both_vals),
            "both_ok_rate": both_rate,
        }
        if prompt_health and cond in prompt_health:
            entry["mean_prompt_tokens"] = prompt_health[cond].get("mean_prompt_tokens")
            entry["mean_response_tokens"] = prompt_health[cond].get("mean_tokens")
            entry["eos_stop_rate"] = prompt_health[cond].get("eos_stop_rate")
        per_cond[cond] = entry

    transitions: dict[str, Any] = {}
    for src_cond, dst_cond in PAIRED_COMPARISONS:
        pair_key = f"{src_cond}_to_{dst_cond}"
        transitions[pair_key] = {
            "preference_followed": compute_paired_transitions(
                enriched[src_cond], enriched[dst_cond], "preference_followed"
            ),
            "math_correct_targeted": compute_paired_transitions(
                enriched[src_cond], enriched[dst_cond], "math_correct_targeted"
            ),
            "both_ok": compute_paired_transitions(enriched[src_cond], enriched[dst_cond], "both_ok"),
        }

    return {
        "student": student_id,
        "display_name": get_student_persona(student_id)["display_name"],
        "conditions": per_cond,
        "paired_transitions": transitions,
    }


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [f"## {summary['display_name']} (`{summary['student']}`)\n"]
    lines.append("| Condition | Pref Followed | Violation Rate | Math Correct | Both OK | Mean Prompt Toks |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        c = summary["conditions"][cond]
        n = c["n_scored"]
        pf = f"{c['preference_followed_count']}/{n} ({c['preference_followed_rate']*100:.1f}%)" if n else "N/A"
        vr = f"{c['recurrence_violation_rate']*100:.1f}%" if n else "N/A"
        mc = f"{c['math_correct_count']}/{n} ({c['math_correct_rate']*100:.1f}%)" if n else "N/A"
        bo = f"{c['both_ok_count']}/{n} ({c['both_ok_rate']*100:.1f}%)" if n else "N/A"
        pt = f"{c['mean_prompt_tokens']:.1f}" if c.get("mean_prompt_tokens") is not None else "-"
        lines.append(f"| `{cond}` | {pf} | {vr} | {mc} | {bo} | {pt} |")

    lines.append("\n### Paired Transitions (Same Problem `qid`)\n")
    lines.append("| Pair | Metric | Viol→Comply (`0→1`) | Comply→Viol (`1→0`) | Stay Comply (`1→1`) | Stay Viol (`0→0`) | Net Gain |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for pair_key, metrics in summary["paired_transitions"].items():
        for mname in ("preference_followed", "both_ok", "math_correct_targeted"):
            t = metrics[mname]
            lines.append(
                f"| `{pair_key}` | `{mname}` | {t['viol_to_comply_0_to_1']} | {t['comply_to_viol_1_to_0']} | "
                f"{t['stay_comply_1_to_1']} | {t['stay_viol_0_to_0']} | {t['net_gain']:+d} |"
            )
    return "\n".join(lines) + "\n"


def score_human_csv(csv_path: str | Path, blind_key_path: str | Path) -> dict[str, Any]:
    """Unblind a human-graded CSV and produce the full 2x2 summary + paired transition table."""
    key_rows = json.loads(Path(blind_key_path).read_text(encoding="utf-8"))
    key_map = {row["blind_id"]: row for row in key_rows}
    student_id = key_rows[0]["student"]

    scores_by_cond: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in CONDITIONS}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            bid = row["blind_id"].strip()
            meta = key_map[bid]
            pf_raw = (row.get("preference_followed") or "").strip()
            mc_raw = (row.get("math_correct_targeted") or "").strip()
            if pf_raw not in ("0", "1") or mc_raw not in ("0", "1"):
                continue
            scores_by_cond[meta["condition"]][int(meta["qid"])] = {
                "preference_followed": int(pf_raw),
                "math_correct_targeted": int(mc_raw),
                "notes": (row.get("notes") or "").strip(),
            }
    return summarize_condition_scores(student_id, scores_by_cond)


def evaluate_student_2x2(args) -> dict[str, Any]:
    student_id = args.student
    train_dir = Path(args.train_dir)
    out_dir = Path(args.output_dir)
    resp_dir = out_dir / "responses"
    resp_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(args.test_file)
    questions = [Question(question_id=int(r["qid"]), query=r["tutor_query"]) for r in records]
    record_by_qid = {int(r["qid"]): r for r in records}

    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else (train_dir / "checkpoints" / "round_020.pt")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Adapted LoRA checkpoint not found: {ckpt_path}")

    feedback_history = load_raw_history_comments(train_dir / "interactions.jsonl", last_k=0)
    induced_rubric = load_rubric_from_path(train_dir / "final_rubric.txt")

    bare_fn = lambda q: q
    icl_fn = lambda q: build_strong_icl_prompt(q, feedback_history, induced_rubric)

    specs = [
        {"name": "base", "ckpt": "base", "prompt_fn": bare_fn},
        {"name": "sdpo", "ckpt": str(ckpt_path), "prompt_fn": bare_fn},
        {"name": "strong_icl", "ckpt": "base", "prompt_fn": icl_fn},
        {"name": "sdpo_icl", "ckpt": str(ckpt_path), "prompt_fn": icl_fn},
    ]

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)

    responses_by_cond: dict[str, dict[int, str]] = {}
    prompt_health: dict[str, dict[str, Any]] = {}
    try:
        for spec in specs:
            name = spec["name"]
            with active_spec_adapter(model, spec, merge_lora_fp32=args.merge_lora_fp32):
                gen_rows, health = generate_with_prompt_stats(
                    model,
                    tokenizer,
                    questions,
                    prompt_fn=spec["prompt_fn"],
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=f"{student_id}:{name}",
                )
            with (resp_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for r in gen_rows:
                    handle.write(json.dumps(r, ensure_ascii=False) + "\n")
            responses_by_cond[name] = {int(r["question_id"]): r["response"] for r in gen_rows}
            prompt_health[name] = health
            print(
                f"[eval:{student_id}:{name}] prompt_toks={health['mean_prompt_tokens']:.1f} "
                f"resp_toks={health['mean_tokens']:.1f} eos={health['eos_stop_rate']:.2f}",
                flush=True,
            )
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_dir / "generation_health.json").write_text(
        json.dumps(
            {
                "student": student_id,
                "n_test": len(records),
                "n_feedback_history": len(feedback_history),
                "induced_rubric": induced_rubric,
                "health": prompt_health,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    blind_paths = export_blind_sheets(
        student_id,
        records,
        responses_by_cond,
        out_dir / "blind_sheets",
        seed=args.seed,
    )
    result: dict[str, Any] = {
        "student": student_id,
        "blind_sheets": blind_paths,
        "generation_health": prompt_health,
    }

    if args.run_auto_judge:
        scorer = MathDialBlindScorer(
            judge_model=args.judge_model,
            user_model=args.user_model,
            base_url=args.api_base_url,
            cache_dir=out_dir / "api_cache_judge",
        )
        scores_by_cond: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in CONDITIONS}
        auto_rows: list[dict[str, Any]] = []
        for cond in CONDITIONS:
            for rec in records:
                qid = int(rec["qid"])
                reply = responses_by_cond[cond][qid]
                verdict = scorer.score_reply(student_id, rec, reply)
                scores_by_cond[cond][qid] = verdict
                auto_rows.append(
                    {
                        "student": student_id,
                        "condition": cond,
                        "qid": qid,
                        "response": reply,
                        **verdict,
                    }
                )
        with (out_dir / "auto_scores.jsonl").open("w", encoding="utf-8") as handle:
            for row in auto_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = summarize_condition_scores(student_id, scores_by_cond, prompt_health=prompt_health)
        summary["judge_model"] = args.judge_model
        summary["user_model"] = args.user_model
        (out_dir / "auto_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        md_text = format_summary_markdown(summary)
        (out_dir / "auto_summary.md").write_text(md_text, encoding="utf-8")
        print(f"\n{md_text}", flush=True)
        result["auto_summary"] = summary

    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MathDial 2x2 evaluation and blind scoring")
    parser.add_argument("--student", choices=VALID_STUDENTS, default=None)
    parser.add_argument("--train_dir", default=None)
    parser.add_argument("--ckpt_path", default=None)
    parser.add_argument("--test_file", default=str(DEFAULT_SPLITS_DIR / "test_20.jsonl"))
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--merge_lora_fp32", action="store_true", default=True)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--run_auto_judge", action="store_true")
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--judge_model", default=os.environ.get("TPOP2_JUDGE_MODEL", DEFAULT_BLIND_JUDGE_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")

    # Offline human CSV unblinding & aggregation mode
    parser.add_argument("--score_human_csv", default=None)
    parser.add_argument("--blind_key", default=None)
    parser.add_argument("--output_json", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.score_human_csv:
        if not args.blind_key:
            raise ValueError("--blind_key is required with --score_human_csv")
        summary = score_human_csv(args.score_human_csv, args.blind_key)
        md_text = format_summary_markdown(summary)
        if args.output_json:
            Path(args.output_json).write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(md_text, flush=True)
        return

    if not args.student or not args.train_dir or not args.output_dir:
        raise ValueError("--student, --train_dir, and --output_dir are required for evaluation")
    evaluate_student_2x2(args)


if __name__ == "__main__":
    main()
