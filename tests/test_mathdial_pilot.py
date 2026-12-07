"""CPU-only unit tests for the MathDial cross-problem recurrence pilot."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from tta_sdpo.mathdial_data import (
    DEFAULT_MATHDIAL_DIR,
    build_strong_icl_prompt,
    format_tutor_query,
    load_jsonl,
    prepare_mathdial_splits,
)
from tta_sdpo.mathdial_eval import (
    CONDITIONS,
    export_blind_sheets,
    score_human_csv,
)
from tta_sdpo.mathdial_user import MathDialBlindScorer, MathDialUserClient, parse_blind_score_json


class _FakeCompletions:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_text))]
        )


class _FakeOpenAI:
    def __init__(self, reply_text: str) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(reply_text))


def test_prepare_mathdial_splits_strict_qid_isolation(tmp_path: Path):
    manifest = prepare_mathdial_splits(
        mathdial_dir=DEFAULT_MATHDIAL_DIR,
        out_dir=tmp_path,
        n_calibration=6,
        n_adapt=20,
        n_test=20,
        n_holdout=10,
        seed=42,
        force=True,
    )
    assert manifest["counts"] == {"calibration": 6, "adapt": 20, "test": 20, "holdout": 10}

    qids_cal = set(manifest["qids"]["calibration"])
    qids_adapt = set(manifest["qids"]["adapt"])
    qids_test = set(manifest["qids"]["test"])
    qids_holdout = set(manifest["qids"]["holdout"])
    assert len(qids_cal) == 6
    assert len(qids_adapt) == 20
    assert len(qids_test) == 20
    assert len(qids_holdout) == 10
    assert len(qids_cal | qids_adapt | qids_test | qids_holdout) == 56

    # Verify tutor_query never leaks ground_truth or teacher_described_confusion
    test_rows = load_jsonl(manifest["files"]["test"])
    for row in test_rows:
        q = format_tutor_query(row)
        assert row["question"] in q
        assert row["student_incorrect_solution"] in q
        assert row["ground_truth"] not in q
        assert row["teacher_described_confusion"] not in q


def test_strong_icl_prompt_contains_history_and_rubric():
    q = "Base tutor query"
    history = ["First critique about order.", "Second critique about not spoiling answer."]
    rubric = "- Ask a guiding question first.\n- Never reveal the final answer."
    prompt = build_strong_icl_prompt(q, history, rubric)
    assert "[Past Student Feedback History]" in prompt
    assert "1. First critique about order." in prompt
    assert "[Induced Student Tutoring Guidelines]" in prompt
    assert "- Ask a guiding question first." in prompt


def test_mathdial_user_client_and_cache(tmp_path: Path):
    rec = {
        "qid": 1,
        "question": "2 + 3 * 4 = ?",
        "ground_truth": "3*4=12\n2+12=14\n14",
        "student_incorrect_solution": "2+3=5\n5*4=20\n20",
        "teacher_described_confusion": "ignored order of operations",
        "tutor_query": "Q_TEXT",
    }
    fake = _FakeOpenAI('{"comment": "Next time ask me a guiding question first."}')
    client = MathDialUserClient(
        {"Q_TEXT": rec},
        model="fake-user-model",
        client=fake,
        cache_dir=tmp_path / "cache",
        sleep_time=0.0,
    )
    res1 = client.collect_single_critique("student_b", "Q_TEXT", "Your mistake is adding before multiplying.")
    res2 = client.collect_single_critique("student_b", "Q_TEXT", "Your mistake is adding before multiplying.")
    assert res1["comment"] == "Next time ask me a guiding question first."
    assert res1["cached"] is False
    assert res2["cached"] is True
    assert fake.chat.completions.calls == 1


def test_blind_scorer_isolation_and_parsing(tmp_path: Path):
    parsed = parse_blind_score_json('```json\n{"preference_followed": 1, "math_correct_targeted": 0, "reason": "wrong step"}\n```')
    assert parsed == {"preference_followed": 1, "math_correct_targeted": 0, "reason": "wrong step"}

    try:
        MathDialBlindScorer(judge_model="same-model", user_model="same-model", client=_FakeOpenAI("{}"))
        assert False, "Should reject identical judge and user models"
    except ValueError:
        pass


def test_blind_sheet_export_and_human_scoring_transitions(tmp_path: Path):
    records = [
        {
            "qid": 101,
            "question": "Q1",
            "student_incorrect_solution": "Inc1",
            "ground_truth": "GT1",
            "teacher_described_confusion": "Conf1",
        },
        {
            "qid": 102,
            "question": "Q2",
            "student_incorrect_solution": "Inc2",
            "ground_truth": "GT2",
            "teacher_described_confusion": "Conf2",
        },
        {
            "qid": 103,
            "question": "Q3",
            "student_incorrect_solution": "Inc3",
            "ground_truth": "GT3",
            "teacher_described_confusion": "Conf3",
        },
    ]
    responses = {
        cond: {r["qid"]: f"{cond}_reply_{r['qid']}" for r in records}
        for cond in CONDITIONS
    }
    paths = export_blind_sheets("student_b", records, responses, tmp_path, seed=42)
    key_rows = json.loads(Path(paths["key"]).read_text(encoding="utf-8"))
    key_map = {k["blind_id"]: k for k in key_rows}

    # Assign deterministic ground-truth scores:
    # base: q101=0, q102=1, q103=0
    # sdpo: q101=1 (0->1), q102=0 (1->0), q103=1 (0->1) => net +1
    desired = {
        ("base", 101): (0, 1),
        ("base", 102): (1, 1),
        ("base", 103): (0, 1),
        ("sdpo", 101): (1, 1),
        ("sdpo", 102): (0, 1),
        ("sdpo", 103): (1, 1),
        ("strong_icl", 101): (1, 1),
        ("strong_icl", 102): (0, 1),
        ("strong_icl", 103): (1, 1),
        ("sdpo_icl", 101): (1, 1),
        ("sdpo_icl", 102): (1, 1),
        ("sdpo_icl", 103): (1, 1),
    }

    filled_csv = tmp_path / "filled.csv"
    with Path(paths["csv"]).open("r", encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        meta = key_map[row["blind_id"]]
        pf, mc = desired[(meta["condition"], meta["qid"])]
        row["preference_followed"] = str(pf)
        row["math_correct_targeted"] = str(mc)
    with filled_csv.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = score_human_csv(filled_csv, paths["key"])
    assert summary["conditions"]["base"]["preference_followed_count"] == 1
    assert summary["conditions"]["sdpo"]["preference_followed_count"] == 2
    t_base_sdpo = summary["paired_transitions"]["base_to_sdpo"]["preference_followed"]
    assert t_base_sdpo["viol_to_comply_0_to_1"] == 2
    assert t_base_sdpo["comply_to_viol_1_to_0"] == 1
    assert t_base_sdpo["net_gain"] == 1
    t_icl = summary["paired_transitions"]["strong_icl_to_sdpo_icl"]["preference_followed"]
    assert t_icl["viol_to_comply_0_to_1"] == 1
    assert t_icl["comply_to_viol_1_to_0"] == 0
    assert t_icl["net_gain"] == 1
