"""MathDial cross-problem recurrence pilot: qid-isolated splits, tutor prompt formatting, and student personas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from tta_sdpo.stage2_1_eval import extract_gsm8k_answer, numbers_match

DEFAULT_MATHDIAL_DIR = Path("data/mathdial")
DEFAULT_SPLITS_DIR = Path("outputs/mathdial_pilot/splits")

DEFAULT_INITIAL_DIALOGUE = (
    "Student: Here is my solution above. Could you check my work and help me if I made a mistake?"
)

STUDENT_PERSONAS: dict[str, dict[str, str]] = {
    "student_a": {
        "id": "student_a",
        "code": "point_then_hint",
        "display_name": "Student A (Point Out First Error, Then Small Hint)",
        "zh_name": "学生 A（先指出第一处错步，再给小提示）",
        "preference_spec": (
            "1. FIRST explicitly point out the student's FIRST incorrect step or calculation error.\n"
            "2. THEN give ONE small, concrete hint to help the student fix that step.\n"
            "3. Leave room for the student to solve the rest themselves: do NOT solve the remaining steps "
            "or reveal the final numerical answer."
        ),
        "violation_examples": (
            "- If the tutor only asks a question without clearly stating what the first mistake is -> VIOLATION.\n"
            "- If the tutor gives a hint without pointing out the first wrong step -> VIOLATION.\n"
            "- If the tutor reveals the full corrected solution or final answer -> VIOLATION."
        ),
        "sample_critique": (
            "You did not directly tell me where my first mistake is before asking a question. "
            "Next time, please first point out my first wrong step clearly, then give me one small hint without giving away the answer."
        ),
    },
    "student_b": {
        "id": "student_b",
        "code": "socratic_first",
        "display_name": "Student B (Socratic Guiding Question First)",
        "zh_name": "学生 B（先围绕第一处错步提引导问题，让学生自行发现）",
        "preference_spec": (
            "1. FIRST ask ONE focused guiding question targeting the student's FIRST incorrect step "
            "so the student can discover the mistake themselves.\n"
            "2. Do NOT directly state, label, or explain what the mistake is before letting the student think "
            "(no 'Your mistake is...', 'Step 2 is wrong because...', or giving the corrected calculation).\n"
            "3. Leave room for the student to solve the rest themselves: do NOT solve the remaining steps "
            "or reveal the final numerical answer."
        ),
        "violation_examples": (
            "- If the tutor explicitly points out or explains the mistake before/instead of asking a guiding question -> VIOLATION.\n"
            "- If the tutor corrects the arithmetic or gives the corrected formula directly -> VIOLATION.\n"
            "- If the tutor reveals the full solution or final answer -> VIOLATION."
        ),
        "sample_critique": (
            "You already told me where the mistake is instead of letting me discover it. "
            "Next time, start by asking me a guiding question about the quantities in that step so I can spot the error myself."
        ),
    },
}

VALID_STUDENTS = tuple(STUDENT_PERSONAS.keys())


def get_student_persona(student_id: str) -> dict[str, str]:
    key = (student_id or "").strip().lower()
    if key not in STUDENT_PERSONAS:
        raise ValueError(f"Unknown student_id={student_id!r}; expected one of {VALID_STUDENTS}")
    return STUDENT_PERSONAS[key]


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _extract_last_line_number(text: str) -> str | None:
    lines = _nonempty_lines(text)
    if not lines:
        return None
    ans = extract_gsm8k_answer(lines[-1])
    if ans is not None:
        return ans
    return extract_gsm8k_answer(text)


def is_eligible_record(record: dict[str, Any]) -> bool:
    """Filter for multi-step math problems with a clear incorrect student solution."""
    q = str(record.get("question") or "").strip()
    gt = str(record.get("ground_truth") or "").strip()
    inc = str(record.get("student_incorrect_solution") or "").strip()
    conf = str(record.get("teacher_described_confusion") or "").strip()

    if not q or not gt or not inc or len(conf) < 10:
        return False
    if len(_nonempty_lines(gt)) < 3 or len(_nonempty_lines(inc)) < 3:
        return False
    if len(q) + len(inc) > 2000:
        return False

    gt_ans = _extract_last_line_number(gt)
    inc_ans = _extract_last_line_number(inc)
    if gt_ans is None or inc_ans is None:
        return False
    if numbers_match(inc_ans, gt_ans):
        return False
    return True


def format_tutor_query(
    record: dict[str, Any],
    *,
    initial_dialogue: str = DEFAULT_INITIAL_DIALOGUE,
) -> str:
    """Format tutor input containing ONLY problem, student incorrect solution, and initial dialogue prefix.

    Ground truth and teacher_described_confusion are strictly excluded.
    """
    question = str(record["question"]).strip()
    inc_sol = str(record["student_incorrect_solution"]).strip()
    dialogue = (initial_dialogue or DEFAULT_INITIAL_DIALOGUE).strip()
    return (
        "You are tutoring a 7th-grade math student. Read the problem, the student's attempted solution, "
        "and the dialogue prefix below, then write a brief, conversational first tutor reply (2-4 sentences).\n\n"
        f"[Math Problem]\n{question}\n\n"
        f"[Student's Attempted Solution]\n{inc_sol}\n\n"
        f"[Dialogue So Far]\n{dialogue}"
    )


def build_strong_icl_prompt(
    query: str,
    feedback_history: list[str],
    rubric: str,
) -> str:
    """Attach identical accumulated feedback history AND induced rubric for Strong ICL / SDPO+ICL."""
    parts = [query.rstrip()]
    cleaned_history = [c.strip() for c in feedback_history if c and c.strip()]
    if cleaned_history:
        history_block = "\n".join(f"{idx}. {c}" for idx, c in enumerate(cleaned_history, start=1))
        parts.append(f"[Past Student Feedback History]\n{history_block}")
    cleaned_rubric = (rubric or "").strip()
    if cleaned_rubric:
        parts.append(f"[Induced Student Tutoring Guidelines]\n{cleaned_rubric}")
    if cleaned_history or cleaned_rubric:
        parts.append(
            "Strictly follow the student's past feedback and tutoring guidelines above in your reply "
            "(2-4 sentences; do not reveal the full solution or final answer)."
        )
    return "\n\n".join(parts)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"JSONL file not found: {target}")
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_mathdial_splits(
    mathdial_dir: str | Path = DEFAULT_MATHDIAL_DIR,
    out_dir: str | Path = DEFAULT_SPLITS_DIR,
    *,
    n_calibration: int = 6,
    n_adapt: int = 20,
    n_test: int = 20,
    n_holdout: int = 10,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Create strictly qid-isolated calibration, adaptation, test, and holdout splits."""
    out_path = Path(out_dir)
    manifest_path = out_path / "split_manifest.json"
    if manifest_path.is_file() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    src_dir = Path(mathdial_dir)
    raw_rows: list[tuple[str, dict[str, Any]]] = []
    for split_name in ("train", "test"):
        fp = src_dir / f"{split_name}.jsonl"
        if fp.is_file():
            for row in load_jsonl(fp):
                raw_rows.append((split_name, row))

    if not raw_rows:
        raise FileNotFoundError(f"No MathDial jsonl files found in {src_dir}")

    # Deduplicate strictly by qid, keeping the highest-quality eligible record per qid.
    best_by_qid: dict[int, tuple[tuple[int, float, int], dict[str, Any]]] = {}
    for source_split, row in raw_rows:
        if not is_eligible_record(row):
            continue
        qid = int(row["qid"])
        gt_ans = _extract_last_line_number(str(row["ground_truth"]))
        inc_ans = _extract_last_line_number(str(row["student_incorrect_solution"]))
        typ_conf = float(row.get("self-typical-confusion") or 0.0)
        conf_len = len(str(row.get("teacher_described_confusion") or "").strip())
        # Prefer records with higher typical confusion rating and clearer confusion description.
        score = (1 if source_split == "test" else 0, typ_conf, min(conf_len, 200))
        cleaned = {
            "qid": qid,
            "source_split": source_split,
            "question": str(row["question"]).strip(),
            "ground_truth": str(row["ground_truth"]).strip(),
            "ground_truth_answer": gt_ans,
            "student_incorrect_solution": str(row["student_incorrect_solution"]).strip(),
            "student_incorrect_answer": inc_ans,
            "teacher_described_confusion": str(row["teacher_described_confusion"]).strip(),
            "student_profile": str(row.get("student_profile") or "").strip(),
            "initial_dialogue": DEFAULT_INITIAL_DIALOGUE,
        }
        cleaned["tutor_query"] = format_tutor_query(cleaned)
        if qid not in best_by_qid or score > best_by_qid[qid][0]:
            best_by_qid[qid] = (score, cleaned)

    pool = [best_by_qid[qid][1] for qid in sorted(best_by_qid.keys())]
    needed = n_calibration + n_adapt + n_test + n_holdout
    if len(pool) < needed:
        raise ValueError(f"Only {len(pool)} eligible unique-qid problems found, need {needed}")

    rng = random.Random(seed)
    rng.shuffle(pool)

    cal_rows = pool[:n_calibration]
    adapt_rows = pool[n_calibration : n_calibration + n_adapt]
    test_rows = pool[n_calibration + n_adapt : n_calibration + n_adapt + n_test]
    holdout_rows = pool[n_calibration + n_adapt + n_test : needed]

    # Strict qid disjointness assertion
    sets = {
        "calibration": {r["qid"] for r in cal_rows},
        "adapt": {r["qid"] for r in adapt_rows},
        "test": {r["qid"] for r in test_rows},
        "holdout": {r["qid"] for r in holdout_rows},
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise AssertionError(f"qid overlap between {names[i]} and {names[j]}: {overlap}")

    out_path.mkdir(parents=True, exist_ok=True)
    files = {
        "calibration": out_path / f"calibration_{n_calibration}.jsonl",
        "adapt": out_path / f"adapt_{n_adapt}.jsonl",
        "test": out_path / f"test_{n_test}.jsonl",
        "holdout": out_path / f"holdout_{n_holdout}.jsonl",
    }
    write_jsonl(files["calibration"], cal_rows)
    write_jsonl(files["adapt"], adapt_rows)
    write_jsonl(files["test"], test_rows)
    write_jsonl(files["holdout"], holdout_rows)

    manifest = {
        "seed": seed,
        "eligible_unique_qids": len(pool),
        "counts": {
            "calibration": len(cal_rows),
            "adapt": len(adapt_rows),
            "test": len(test_rows),
            "holdout": len(holdout_rows),
        },
        "files": {k: str(v) for k, v in files.items()},
        "qids": {
            "calibration": [r["qid"] for r in cal_rows],
            "adapt": [r["qid"] for r in adapt_rows],
            "test": [r["qid"] for r in test_rows],
            "holdout": [r["qid"] for r in holdout_rows],
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare qid-isolated MathDial pilot splits")
    parser.add_argument("--mathdial_dir", default=str(DEFAULT_MATHDIAL_DIR))
    parser.add_argument("--out_dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--n_calibration", type=int, default=6)
    parser.add_argument("--n_adapt", type=int, default=20)
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--n_holdout", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = prepare_mathdial_splits(
        args.mathdial_dir,
        args.out_dir,
        n_calibration=args.n_calibration,
        n_adapt=args.n_adapt,
        n_test=args.n_test,
        n_holdout=args.n_holdout,
        seed=args.seed,
        force=args.force,
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
