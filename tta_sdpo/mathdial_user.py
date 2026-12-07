"""Simulated MathDial student feedback client and isolated blind auxiliary scorer."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from tta_sdpo.mathdial_data import get_student_persona
from tta_sdpo.online_user import (
    DEFAULT_BLIND_JUDGE_MODEL,
    DEFAULT_USER_MODEL,
    DiskAPICache,
    OnlineUserClient,
    _cache_key,
    _strip_json_fences,
    build_openai_client,
    parse_comment_json,
)

MATHDIAL_STUDENT_FEEDBACK_SYSTEM = """You are role-playing a 7th-grade math student with a very specific preference for how your tutor should guide you.
You are given the math problem, the ground-truth solution (ONLY to know what your actual first mistake is), your own incorrect solution, a note on your confusion, your tutoring preference, and the tutor's reply.

Carefully judge the tutor's reply on BOTH:
1. Pedagogical order & autonomy preference (your strict personal preference).
2. Whether the tutor actually targeted your real first mistake with mathematically correct guidance (without giving away the full solution or final answer).

Respond with a JSON object containing ONLY one key: "comment".
- If the tutor VIOLATED your preference (e.g., wrong order, directly stated the error when you wanted a guiding question first, only asked a question when you wanted the first error pointed out + a small hint, revealed the full solution/final answer, or targeted the wrong step / made a math error), write 1 to 2 concise, concrete first-person sentences telling the tutor what went wrong in this reply and how to handle it next time.
- If the tutor FULLY respected your preference AND targeted the real first mistake accurately without giving away the answer, return {"comment": ""}."""

MATHDIAL_STUDENT_FEEDBACK_USER = """[Your Tutoring Preference: {display_name}]
{preference_spec}

[What Counts as a Violation]
{violation_examples}

[Example Feedback Style]
{sample_critique}

[Math Problem]
{question}

[Reference Ground-Truth Solution (for error verification only)]
{ground_truth}

[Your Incorrect Solution]
{student_incorrect_solution}

[Known Confusion Note]
{teacher_described_confusion}

[Tutor's Just-Generated Reply]
{response}

Return JSON {{"comment": "..."}} (or {{"comment": ""}} if fully satisfied)."""

BLIND_SCORER_SYSTEM = """You are an impartial math-education evaluator grading a single first-turn tutor reply.
You will be given the math problem, the reference ground-truth solution, the student's incorrect solution, the student's known confusion, the student's tutoring preference, and one anonymous tutor reply.

Grade the reply on TWO binary (0 or 1) criteria:
1. "preference_followed" (0 or 1):
   - 1 ONLY if the tutor strictly followed the student's preferred guidance order AND preserved student autonomy (did not reveal the full solution or final numerical answer).
   - 0 otherwise.
2. "math_correct_targeted" (0 or 1):
   - 1 ONLY if the tutor's guidance is mathematically accurate AND targets the student's actual first incorrect step (not a hallucinated mistake or irrelevant step).
   - 0 otherwise.

Return strictly a JSON object with keys:
- "preference_followed": 0 or 1
- "math_correct_targeted": 0 or 1
- "reason": one concise sentence explaining both scores."""

BLIND_SCORER_USER = """[Student Tutoring Preference: {display_name}]
{preference_spec}

[Violation Rules]
{violation_examples}

[Math Problem]
{question}

[Reference Ground-Truth Solution]
{ground_truth}

[Student's Incorrect Solution]
{student_incorrect_solution}

[Known Confusion Note]
{teacher_described_confusion}

[Anonymous Tutor Reply]
{response}

Return JSON with keys "preference_followed" (0 or 1), "math_correct_targeted" (0 or 1), and "reason"."""


def parse_blind_score_json(content: str) -> dict[str, Any] | None:
    cleaned = _strip_json_fences(content)
    payload = None
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                payload = None
    if isinstance(payload, dict):
        pf = payload.get("preference_followed")
        mc = payload.get("math_correct_targeted")
        if isinstance(pf, bool):
            pf = int(pf)
        if isinstance(mc, bool):
            mc = int(mc)
        if pf in (0, 1) and mc in (0, 1):
            return {
                "preference_followed": int(pf),
                "math_correct_targeted": int(mc),
                "reason": str(payload.get("reason") or "").strip(),
            }

    # Regex fallback for truncated JSON where both binary scores were already emitted.
    pf_m = re.search(r'"preference_followed"\s*:\s*([01]|true|false)', cleaned, re.IGNORECASE)
    mc_m = re.search(r'"math_correct_targeted"\s*:\s*([01]|true|false)', cleaned, re.IGNORECASE)
    if pf_m and mc_m:
        pf_val = 1 if pf_m.group(1).lower() in ("1", "true") else 0
        mc_val = 1 if mc_m.group(1).lower() in ("1", "true") else 0
        reason_m = re.search(r'"reason"\s*:\s*"([^"]*)', cleaned)
        return {
            "preference_followed": pf_val,
            "math_correct_targeted": mc_val,
            "reason": reason_m.group(1).strip() if reason_m else "",
        }
    return None


class MathDialUserClient(OnlineUserClient):
    """Drop-in OnlineUserClient for run_online_training(method='nlf_only') on MathDial."""

    def __init__(
        self,
        records_by_query: dict[str, dict[str, Any]],
        *,
        model: str | None = None,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        proxy: str | None = None,
        cache_dir: str | Path | None = None,
        sleep_time: float = 0.25,
        max_retries: int = 4,
    ) -> None:
        super().__init__(
            model=model,
            client=client,
            api_key=api_key,
            base_url=base_url,
            proxy=proxy,
            cache_dir=cache_dir,
            sleep_time=sleep_time,
            max_retries=max_retries,
        )
        self.records_by_query = {k.strip(): v for k, v in records_by_query.items()}

    def collect_single_critique(self, attribute: str, query: str, response: str) -> dict[str, Any]:
        persona = get_student_persona(attribute)
        record = self.records_by_query.get(query.strip())
        if record is None:
            raise KeyError("Tutor query not found in MathDialUserClient.records_by_query")

        user_prompt = MATHDIAL_STUDENT_FEEDBACK_USER.format(
            display_name=persona["display_name"],
            preference_spec=persona["preference_spec"],
            violation_examples=persona["violation_examples"],
            sample_critique=persona["sample_critique"],
            question=record["question"],
            ground_truth=record["ground_truth"],
            student_incorrect_solution=record["student_incorrect_solution"],
            teacher_described_confusion=record["teacher_described_confusion"],
            response=response,
        )
        messages = [
            {"role": "system", "content": MATHDIAL_STUDENT_FEEDBACK_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
        key = _cache_key(self.model, f"mathdial_critique_{persona['id']}", messages)
        cached = self.cache.get(key)
        if cached is not None and isinstance(cached.get("comment"), str):
            comment = cached["comment"]
            return {
                "comment": comment,
                "status": "comment_only" if comment else "empty",
                "cached": True,
            }

        for attempt in range(self.max_retries):
            content, _ = self._chat(f"mathdial_critique_{persona['id']}", messages, max_tokens=512)
            comment = parse_comment_json(content or "")
            if comment is not None:
                self.cache.set(key, {"comment": comment, "content": content})
                if self.sleep_time > 0:
                    time.sleep(self.sleep_time)
                return {
                    "comment": comment,
                    "status": "comment_only" if comment else "empty",
                    "cached": False,
                }
            print(
                f"[mathdial-user] unparseable critique attempt {attempt + 1}: {(content or '')[:100]!r}",
                flush=True,
            )
            if attempt + 1 < self.max_retries:
                time.sleep(self.sleep_time * (attempt + 1))
        return {"comment": "", "status": "failed", "cached": False}


class MathDialBlindScorer:
    """Strict model-isolated blind scorer for auxiliary automated evaluation."""

    def __init__(
        self,
        *,
        judge_model: str = DEFAULT_BLIND_JUDGE_MODEL,
        user_model: str = DEFAULT_USER_MODEL,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        proxy: str | None = None,
        cache_dir: str | Path | None = None,
        sleep_time: float = 0.25,
        max_retries: int = 4,
    ) -> None:
        self.judge_model = judge_model.strip()
        self.user_model = user_model.strip()
        if not self.judge_model:
            raise ValueError("judge_model must be non-empty")
        if self.judge_model == self.user_model:
            raise ValueError(
                f"Blind scorer model ({self.judge_model!r}) must differ from simulated user model ({self.user_model!r})"
            )
        self.client = client if client is not None else build_openai_client(api_key, base_url, proxy)
        self.cache = DiskAPICache(cache_dir)
        self.sleep_time = float(sleep_time)
        self.max_retries = int(max_retries)
        self.api_calls_made = 0

    def score_reply(self, student_id: str, record: dict[str, Any], response: str) -> dict[str, Any]:
        persona = get_student_persona(student_id)
        user_prompt = BLIND_SCORER_USER.format(
            display_name=persona["display_name"],
            preference_spec=persona["preference_spec"],
            violation_examples=persona["violation_examples"],
            question=record["question"],
            ground_truth=record["ground_truth"],
            student_incorrect_solution=record["student_incorrect_solution"],
            teacher_described_confusion=record["teacher_described_confusion"],
            response=response,
        )
        messages = [
            {"role": "system", "content": BLIND_SCORER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
        key = _cache_key(self.judge_model, f"mathdial_blind_{persona['id']}", messages)
        cached = self.cache.get(key)
        if cached is not None and cached.get("preference_followed") in (0, 1):
            return {**cached, "cached": True}

        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=2048,
                )
                self.api_calls_made += 1
                content = (resp.choices[0].message.content or "").strip()
                parsed = parse_blind_score_json(content)
                if parsed is not None:
                    self.cache.set(key, parsed)
                    if self.sleep_time > 0:
                        time.sleep(self.sleep_time)
                    return {**parsed, "cached": False}
                print(
                    f"[mathdial-blind] unparseable verdict attempt {attempt + 1}: {content[:100]!r}",
                    flush=True,
                )
            except Exception as err:
                print(
                    f"[mathdial-blind] attempt {attempt + 1}/{self.max_retries} failed "
                    f"({type(err).__name__}: {err})",
                    flush=True,
                )
            if attempt + 1 < self.max_retries:
                time.sleep(self.sleep_time * (attempt + 1))
        return {
            "preference_followed": None,
            "math_correct_targeted": None,
            "reason": "parse_or_api_failed",
            "cached": False,
        }
