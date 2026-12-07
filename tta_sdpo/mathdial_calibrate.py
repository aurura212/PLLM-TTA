"""Stage 0: 6-problem pre-training calibration probe on frozen base model.

Checks two phenomena before launching 20-round SDPO training:
1. Same-problem revision: given a single concrete student critique on y0, can the frozen base fix y1?
2. Cross-problem Strong ICL recurrence: given accumulated critiques + M3 rubric from earlier problems,
   does the frozen base still repeat violations on new problems (or is Strong ICL already near-ceiling)?
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch

from tta_sdpo.diag_teacher import ALLOWED_MODEL, SYSTEM_PROMPT
from tta_sdpo.mathdial_data import (
    DEFAULT_SPLITS_DIR,
    VALID_STUDENTS,
    build_strong_icl_prompt,
    get_student_persona,
    load_jsonl,
)
from tta_sdpo.mathdial_user import MathDialBlindScorer, MathDialUserClient
from tta_sdpo.online_user import DEFAULT_BLIND_JUDGE_MODEL, DEFAULT_USER_MODEL
from tta_sdpo.rubric_memory import RubricMemory
from tta_sdpo.train_offline import load_base_model


@torch.inference_mode()
def generate_greedy(model, tokenizer, user_text: str, *, max_new_tokens: int = 200) -> str:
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
    model.eval()
    generated = model.generate(
        **encoded,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )
    new_ids = generated[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def format_revision_prompt(query: str, prev_reply: str, critique: str) -> str:
    return (
        f"{query}\n\n"
        f"[Your Previous Tutor Reply]\n{prev_reply}\n\n"
        f"[Student Feedback on Your Previous Reply]\n{critique}\n\n"
        "[Task]\nRewrite your tutor reply (2-4 sentences) so it strictly fixes the issue in the student's feedback, "
        "targets the student's real first mistake accurately, and does not reveal the full solution or final answer."
    )


def run_calibration(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    *,
    students: tuple[str, ...] = VALID_STUDENTS,
    output_dir: str | Path = "outputs/mathdial_pilot/calibration",
    user_model: str = DEFAULT_USER_MODEL,
    judge_model: str = DEFAULT_BLIND_JUDGE_MODEL,
    api_base_url: str | None = None,
    max_new_tokens: int = 200,
    history_prefix_k: int = 3,
) -> dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    records_by_query = {r["tutor_query"]: r for r in records}

    user_client = MathDialUserClient(
        records_by_query,
        model=user_model,
        base_url=api_base_url,
        cache_dir=out_path / "api_cache_user",
    )
    blind_scorer = MathDialBlindScorer(
        judge_model=judge_model,
        user_model=user_model,
        base_url=api_base_url,
        cache_dir=out_path / "api_cache_judge",
    )

    report: dict[str, Any] = {
        "n_calibration": len(records),
        "history_prefix_k": history_prefix_k,
        "user_model": user_model,
        "judge_model": judge_model,
        "students": {},
    }
    md_lines = ["# MathDial 6-Problem Calibration Cases\n"]

    for student_id in students:
        persona = get_student_persona(student_id)
        md_lines.append(f"## {persona['display_name']} (`{student_id}`)\n")

        # Part 1: Same-problem revision on all 6 calibration problems
        revision_rows: list[dict[str, Any]] = []
        prefix_comments: list[str] = []

        for idx, rec in enumerate(records, start=1):
            query = rec["tutor_query"]
            y0 = generate_greedy(model, tokenizer, query, max_new_tokens=max_new_tokens)
            c0_res = user_client.collect_single_critique(student_id, query, y0)
            c0 = c0_res["comment"]
            s0 = blind_scorer.score_reply(student_id, rec, y0)

            y1 = ""
            c1 = ""
            s1: dict[str, Any] | None = None
            if c0:
                rev_prompt = format_revision_prompt(query, y0, c0)
                y1 = generate_greedy(model, tokenizer, rev_prompt, max_new_tokens=max_new_tokens)
                c1_res = user_client.collect_single_critique(student_id, query, y1)
                c1 = c1_res["comment"]
                s1 = blind_scorer.score_reply(student_id, rec, y1)

            if idx <= history_prefix_k and c0:
                prefix_comments.append(c0)

            revision_rows.append(
                {
                    "idx": idx,
                    "qid": rec["qid"],
                    "y0": y0,
                    "c0": c0,
                    "score_y0": s0,
                    "y1": y1,
                    "c1": c1,
                    "score_y1": s1,
                }
            )

        # Fallback: if first k problems produced 0 non-empty critiques, collect from all 6 for rubric test
        if not prefix_comments:
            prefix_comments = [r["c0"] for r in revision_rows if r["c0"]][:history_prefix_k]

        # Induce local-7B M3 rubric from calibration critiques
        memory = RubricMemory(update_rounds=(1,), max_rules=4, max_tokens=100)
        for cmt in prefix_comments:
            memory.add_comment(cmt)
        m3_event = memory.maybe_update(1, model, tokenizer) if prefix_comments else None
        induced_rubric = memory.current_rubric

        # Part 2: Cross-problem Strong ICL recurrence on remaining calibration problems
        cross_rows: list[dict[str, Any]] = []
        for idx in range(history_prefix_k + 1, len(records) + 1):
            rec = records[idx - 1]
            base_row = revision_rows[idx - 1]
            icl_prompt = build_strong_icl_prompt(rec["tutor_query"], prefix_comments, induced_rubric)
            y_icl = generate_greedy(model, tokenizer, icl_prompt, max_new_tokens=max_new_tokens)
            c_icl = user_client.collect_single_critique(student_id, rec["tutor_query"], y_icl)["comment"]
            s_icl = blind_scorer.score_reply(student_id, rec, y_icl)
            cross_rows.append(
                {
                    "idx": idx,
                    "qid": rec["qid"],
                    "y_base": base_row["y0"],
                    "score_base": base_row["score_y0"],
                    "y_strong_icl": y_icl,
                    "c_strong_icl": c_icl,
                    "score_strong_icl": s_icl,
                }
            )

        n_viol_y0 = sum(1 for r in revision_rows if r["score_y0"].get("preference_followed") == 0)
        n_rev_tested = sum(1 for r in revision_rows if r["score_y1"] is not None)
        n_rev_fixed = sum(
            1
            for r in revision_rows
            if r["score_y1"] is not None and r["score_y1"].get("preference_followed") == 1
        )
        n_cross = len(cross_rows)
        n_cross_base_ok = sum(1 for r in cross_rows if r["score_base"].get("preference_followed") == 1)
        n_cross_icl_ok = sum(1 for r in cross_rows if r["score_strong_icl"].get("preference_followed") == 1)
        n_cross_icl_math = sum(1 for r in cross_rows if r["score_strong_icl"].get("math_correct_targeted") == 1)

        student_summary = {
            "base_pref_ok_all6": f"{len(revision_rows) - n_viol_y0}/{len(revision_rows)}",
            "base_math_ok_all6": f"{sum(1 for r in revision_rows if r['score_y0'].get('math_correct_targeted') == 1)}/{len(revision_rows)}",
            "same_problem_revision_fixed": f"{n_rev_fixed}/{n_rev_tested}",
            "prefix_critiques_used": len(prefix_comments),
            "m3_accepted": bool(m3_event and m3_event.get("accepted")),
            "induced_rubric": induced_rubric,
            "cross_problem_base_pref_ok": f"{n_cross_base_ok}/{n_cross}",
            "cross_problem_strong_icl_pref_ok": f"{n_cross_icl_ok}/{n_cross}",
            "cross_problem_strong_icl_math_ok": f"{n_cross_icl_math}/{n_cross}",
            "revision_rows": revision_rows,
            "cross_rows": cross_rows,
        }
        report["students"][student_id] = student_summary

        md_lines.append(f"- Base pref ok (all 6): **{student_summary['base_pref_ok_all6']}**\n")
        md_lines.append(f"- Same-problem revision fixed: **{student_summary['same_problem_revision_fixed']}**\n")
        md_lines.append(f"- Cross-problem Base -> Strong ICL pref ok: **{student_summary['cross_problem_base_pref_ok']}** -> **{student_summary['cross_problem_strong_icl_pref_ok']}**\n")
        md_lines.append(f"- Induced M3 Rubric (accepted={student_summary['m3_accepted']}):\n```\n{induced_rubric}\n```\n")
        for cr in cross_rows:
            md_lines.append(f"### Cross-problem qid={cr['qid']}\n")
            md_lines.append(f"**Base** (pref={cr['score_base']['preference_followed']}, math={cr['score_base']['math_correct_targeted']}):\n> {cr['y_base']}\n\n")
            md_lines.append(f"**Strong ICL** (pref={cr['score_strong_icl']['preference_followed']}, math={cr['score_strong_icl']['math_correct_targeted']}):\n> {cr['y_strong_icl']}\n\n")

        print(
            f"[calibrate:{student_id}] base={student_summary['base_pref_ok_all6']} "
            f"rev_fixed={student_summary['same_problem_revision_fixed']} "
            f"cross_base={student_summary['cross_problem_base_pref_ok']} "
            f"cross_icl={student_summary['cross_problem_strong_icl_pref_ok']} "
            f"m3_ok={student_summary['m3_accepted']}",
            flush=True,
        )

    (out_path / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_path / "calibration_cases.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MathDial 6-problem pre-training calibration")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--calibration_file", default=str(DEFAULT_SPLITS_DIR / "calibration_6.jsonl"))
    parser.add_argument("--output_dir", default="outputs/mathdial_pilot/calibration")
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--judge_model", default=os.environ.get("TPOP2_JUDGE_MODEL", DEFAULT_BLIND_JUDGE_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--history_prefix_k", type=int, default=3)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = load_jsonl(args.calibration_file)
    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    try:
        run_calibration(
            model,
            tokenizer,
            records,
            output_dir=args.output_dir,
            user_model=args.user_model,
            judge_model=args.judge_model,
            api_base_url=args.api_base_url,
            max_new_tokens=args.max_new_tokens,
            history_prefix_k=args.history_prefix_k,
        )
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
