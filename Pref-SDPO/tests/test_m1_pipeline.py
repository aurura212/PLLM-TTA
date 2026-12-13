"""Pure-CPU unit tests for M1.0 live-API client, profile reuse, --score_only isolation, and PRELUDE aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pref_sdpo import m1_followup
from pref_sdpo.eval_main import evaluate_run, parse_args as parse_eval_args
from pref_sdpo.m1_gate import HelpSteerAudit
from pref_sdpo.memory import create_memory
from pref_sdpo.summarize_table1 import summarize_directory
from pref_sdpo.train_online import TrainConfig, _load_roundwise_rubrics, run as run_train
from pref_sdpo.user_sim import UserSimulatorClient, _build_prelude_prompts, assert_role_isolation


class _MockOpenAIClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        content = self._handler(self.calls, kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_oom_replacement_requires_successful_single_stream_runs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(m1_followup, "LOGS", tmp_path)
    monkeypatch.setattr(m1_followup, "terminal_job", lambda _: ("COMPLETED", "0:0", "00:30:00"))
    root = "100"
    creative = ("hs2_creative_concise", "hyp_reflect")
    formal = ("hs2_formal_concise", "grasp_rtv")
    missing = [creative, formal]
    first_name = "m1_s42_oom_replacement_creative_concise"
    second_name = "m1_s42_oom_replacement_formal_concise"

    initial = HelpSteerAudit(missing=missing)
    assert m1_followup.oom_replacement(root, initial, {}, {root}, []) == (
        False, (first_name, creative[0], [creative[1]]),
    )

    registered = {first_name: "101"}
    incomplete = HelpSteerAudit(missing=missing)
    assert m1_followup.oom_replacement(root, incomplete, registered, {root}, []) == (False, None)
    assert incomplete.issues and "101" in incomplete.issues[0]

    first_done = HelpSteerAudit(scores={creative: (70.0, 0.5)}, missing=[formal])
    assert m1_followup.oom_replacement(root, first_done, registered, {root}, []) == (
        False, (second_name, formal[0], [formal[1]]),
    )

    registered[second_name] = "102"
    finished = HelpSteerAudit(scores={creative: (70.0, 0.5), formal: (72.0, 0.6)})
    assert m1_followup.oom_replacement(root, finished, registered, {root, "102"}, []) == (False, None)
    assert m1_followup.oom_replacement(root, finished, registered, {root}, []) == (True, None)


def test_prelude_judge_rejects_unparseable_replies_and_repairs_cache(tmp_path: Path):
    model = "deepseek/deepseek-v4.1-flash-1017"
    task = ("summarization", "Article", "Draft", "bullet points")
    prompt, _ = _build_prelude_prompts(*task)
    messages = [{"role": "user", "content": prompt}]
    client = _MockOpenAIClient(lambda call, _: "" if call == 1 else "No.")
    judge = UserSimulatorClient(
        api_mode="openai_compat", model=model, cache_dir=tmp_path, client=client, sleep_time=0.0
    )
    key = judge._messages_hash(model, "prelude_judge", messages)
    judge._cache_set(key, "", call_type="prelude_judge")

    assert judge.judge_prelude_resolution(*task) is False
    assert judge.external_api_calls == 2 and judge.parse_failures == 1
    assert judge.judge_prelude_resolution(*task) is False
    assert judge.external_api_calls == 2 and judge.cache_hits == 1

    other_task = ("summarization", "Other article", "Another draft", "bullet points")
    blocked = UserSimulatorClient(
        api_mode="openai_compat", model=model, cache_dir=tmp_path, max_retries=1,
        client=_MockOpenAIClient(lambda *_: "Unable to provide a verdict."),
    )
    with pytest.raises(RuntimeError, match="Invalid prelude_judge response"):
        blocked.judge_prelude_resolution(*other_task)
    assert len(list(tmp_path.glob("*/*.json"))) == 1


def test_prelude_edit_extract_does_not_fall_back_to_edited_topic(monkeypatch):
    monkeypatch.setattr("pref_sdpo.memory.local_frozen_chat", lambda *args, **kwargs: "")
    memory = create_memory("evidence_dual_store")
    event = memory.ingest_feedback(
        1, "Summarize Beatrix Potter's career.",
        {"original": "A writer.", "edited": "- Beatrix Potter illustrated The Tale of Peter Rabbit."},
        feedback_type="edit_pair", model=object(), tokenizer=object(),
    )
    assert not event["skipped_accept"]
    assert event["extracted_pairs"] == []
    assert not memory.all_comments and not memory.stm and not memory.ltm


def test_strict_hs2_choice_replaces_empty_cached_label(tmp_path: Path):
    model = "openai/gpt-6.1-sol"
    example = ("Question", "Long response", "Brief response", "concise")
    legacy = UserSimulatorClient(
        api_mode="openai_compat", model=model, cache_dir=tmp_path, client=_MockOpenAIClient(lambda *_: ""),
    )
    assert legacy.simulate_ab_choice(*example) == 0
    assert legacy.parse_failures == 1
    strict = UserSimulatorClient(
        api_mode="openai_compat", model=model, cache_dir=tmp_path,
        require_valid_feedback=True, client=_MockOpenAIClient(lambda *_: "[[B]]"),
    )
    assert strict.simulate_ab_choice(*example) == 1
    assert strict.external_api_calls == 1 and strict.parse_failures == 0
    assert strict.simulate_ab_choice(*example) == 1
    assert strict.external_api_calls == 1 and strict.cache_hits == 1


def test_teacher_sft_reads_profile_by_compilation_round(tmp_path: Path):
    (tmp_path / "compile_history.jsonl").write_text(
        '{"round": 2, "rubric": "Use short sentences."}\n'
        '{"round": 4, "rubric": "Keep only the main point."}\n', encoding="utf-8",
    )
    assert _load_roundwise_rubrics(tmp_path, 5, "Keep only the main point.") == [
        "", "Use short sentences.", "Use short sentences.", "Keep only the main point.", "Keep only the main point.",
    ]
    with pytest.raises(ValueError, match="does not match the final rubric"):
        _load_roundwise_rubrics(tmp_path, 5, "An unrelated final rubric.")


def test_user_sim_dir_cache_retry_and_real_prompts(tmp_path: Path):
    # Role-isolation guard
    with pytest.raises(ValueError):
        assert_role_isolation("openai/gpt-6.1-sol", "openai/gpt-6.1-sol", offline_mock=False)
    with pytest.raises(ValueError):
        assert_role_isolation("offline_mock", "deepseek/deepseek-v4.1-flash-1017", offline_mock=False)
    assert_role_isolation("openai/gpt-6.1-sol", "deepseek/deepseek-v4.1-flash-1017", offline_mock=False)

    cache_dir = tmp_path / "shared_cache"
    attempts = {"n": 0}

    def _handler(_call_num, kwargs):
        messages = kwargs["messages"]
        user_content = messages[-1]["content"]
        sys_content = messages[0]["content"] if len(messages) > 1 else ""
        if "Critique" in sys_content or "[HS2_CRITIQUE" in user_content or "natural-language critique" in user_content:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient 502")
            return '```json\n{"comment": "Keep answers concise in 3-4 sentences."}\n```'
        if "[[A]]" in sys_content:
            return "[[B]]"
        if "Please answer yes or no" in user_content:
            if "Bullet point one" in user_content:
                return "Yes, this matches the style."
            return "No, too wordy."
        if "Please revise" in user_content:
            return "- Bullet point one\n- Bullet point two"
        raise AssertionError(f"Unexpected prompt: {user_content[:80]}")

    mock_client = _MockOpenAIClient(_handler)
    sim = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=cache_dir,
        sleep_time=0.0,
        client=mock_client,
    )
    judge = UserSimulatorClient(
        api_mode="openai_compat",
        model="deepseek/deepseek-v4.1-flash-1017",
        cache_dir=cache_dir,
        sleep_time=0.0,
        client=mock_client,
    )

    crit = sim.simulate_helpsteer_critique("Why is sky blue?", "Long answer.", "concise")
    assert crit == "Keep answers concise in 3-4 sentences."
    ab = sim.simulate_ab_choice("Why is sky blue?", "Long answer.", "Short answer.", "concise")
    assert ab == 1
    ed = sim.simulate_prelude_edit("summarization", "Article text", "Draft text", "bullet points")
    assert ed["accepted"] is False
    assert "Bullet point one" in ed["edited"]
    ok = judge.judge_prelude_resolution("summarization", "Article text", "- Bullet point one", "bullet points")
    assert ok is True
    assert sim.external_api_calls == 4  # critique + ab + resolution + edit
    assert judge.external_api_calls == 1

    # Fresh clients on same cache_dir must never touch the network client
    def _forbid(*_a, **_kw):
        raise AssertionError("Network should not be called on cache hit")

    sim2 = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=cache_dir,
        client=_MockOpenAIClient(_forbid),
    )
    judge2 = UserSimulatorClient(
        api_mode="openai_compat",
        model="deepseek/deepseek-v4.1-flash-1017",
        cache_dir=cache_dir,
        client=_MockOpenAIClient(_forbid),
    )
    assert sim2.simulate_helpsteer_critique("Why is sky blue?", "Long answer.", "concise") == crit
    assert sim2.simulate_ab_choice("Why is sky blue?", "Long answer.", "Short answer.", "concise") == 1
    assert sim2.simulate_prelude_edit("summarization", "Article text", "Draft text", "bullet points") == ed
    assert judge2.judge_prelude_resolution("summarization", "Article text", "- Bullet point one", "bullet points") is True
    assert sim2.external_api_calls == 0 and sim2.cache_hits == 4
    assert judge2.external_api_calls == 0 and judge2.cache_hits == 1


def test_train_online_base_fastpath_and_online_icl_reuse(tmp_path: Path, monkeypatch):
    monkeypatch.chdir("/data/zhujiajun/PLLM-TTA")
    base_dir = tmp_path / "base"
    base_sum = run_train(
        TrainConfig(
            backbone="qwen2_7b",
            dataset="hs2_concise",
            method="base",
            seed=42,
            max_rounds=100,
            output_dir=str(base_dir),
        )
    )
    assert base_sum["rounds_completed"] == 0
    assert base_sum["external_api_calls"] == 0
    assert base_sum["uses_memory_prompt"] is False
    assert (base_dir / "train_summary.json").is_file()

    # Synthetic pref_sdpo source summary
    pref_dir = tmp_path / "pref_sdpo"
    pref_dir.mkdir(parents=True)
    rubric = "- Keep answers concise in 3-4 sentences.\n- Avoid filler.\n- Stay factually accurate."
    (pref_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "backbone": "qwen2_7b",
                "dataset": "hs2_concise",
                "seed": 42,
                "rounds_completed": 100,
                "final_rubric": rubric,
            }
        ),
        encoding="utf-8",
    )

    icl_dir = tmp_path / "online_icl"
    icl_sum = run_train(
        TrainConfig(
            backbone="qwen2_7b",
            dataset="hs2_concise",
            method="online_icl",
            seed=42,
            max_rounds=100,
            reuse_profile_from=str(pref_dir),
            output_dir=str(icl_dir),
        )
    )
    assert icl_sum["final_rubric"] == rubric
    assert icl_sum["external_api_calls"] == 0
    assert icl_sum["uses_memory_prompt"] is True
    assert icl_sum["reused_from"] == str(pref_dir)

    # Seed mismatch must raise
    with pytest.raises(ValueError):
        run_train(
            TrainConfig(
                backbone="qwen2_7b",
                dataset="hs2_concise",
                method="online_icl",
                seed=123,
                reuse_profile_from=str(pref_dir),
                output_dir=str(tmp_path / "bad_icl"),
            )
        )


def test_eval_main_score_only_prelude_cpu_and_role_isolation(tmp_path: Path):
    run_dir = tmp_path / "wiki"
    run_dir.mkdir(parents=True)
    (run_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "backbone": "qwen2_7b",
                "model_family": "qwen2",
                "dataset": "prelude_summ",
                "user_id": "wikipedia",
                "method": "pref_sdpo",
                "seed": 42,
                "final_rubric": "- Use bullet points.",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "eval_gen_meta.json").write_text(
        json.dumps(
            {
                "backbone": "qwen2_7b",
                "model_family": "qwen2",
                "dataset": "prelude_summ",
                "user_id": "wikipedia",
                "method": "pref_sdpo",
                "seed": 42,
                "num_eval": 2,
                "uses_memory_prompt": False,
                "eos_stop_rate": 1.0,
                "think_leak_count": 0,
                "mean_prompt_tokens": 42.0,
                "merge_fp32_check": None,
                "latency": None,
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "id": "wiki:0",
            "query": "Article:\nSolar power.\nPlease summarize the above article.",
            "eval_prompt": "Article:\nSolar power.\nPlease summarize the above article.",
            "response": "- Solar power converts sunlight.\n- Costs fell.",
            "eos_stopped": True,
            "prompt_tokens": 40,
            "uses_memory_prompt": False,
            "user_id": "wikipedia",
            "task_kind": "summarization",
            "article": "Solar power converts sunlight into electricity.",
            "user_pref": "bullet points, parallel structure, brief",
        },
        {
            "id": "wiki:1",
            "query": "Article:\nWind power.\nPlease summarize the above article.",
            "eval_prompt": "Article:\nWind power.\nPlease summarize the above article.",
            "response": "Wind turbines generate clean energy across coastal plains.",
            "eos_stopped": True,
            "prompt_tokens": 44,
            "uses_memory_prompt": False,
            "user_id": "wikipedia",
            "task_kind": "summarization",
            "article": "Wind turbines generate\u2028clean energy.",
            "user_pref": "bullet points, parallel structure, brief",
        },
    ]
    (run_dir / "eval_generations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    out = evaluate_run(parse_eval_args(["--run_dir", str(run_dir), "--score_only", "--offline_mock_sim"]))
    assert (run_dir / "eval_summary.json").is_file()
    assert out["metrics"]["external_api_calls"] == 0
    assert out["metrics"]["pref_acc"] == 100.0
    assert out["metrics"]["edit_cost"] > 0.0

    # Live --score_only with identical sim_model and judge_model must raise
    with pytest.raises(ValueError, match="Role isolation"):
        evaluate_run(
            parse_eval_args(
                [
                    "--run_dir",
                    str(run_dir),
                    "--score_only",
                    "--sim_model",
                    "openai/gpt-6.1-sol",
                    "--judge_model",
                    "openai/gpt-6.1-sol",
                ]
            )
        )


def test_summarize_table1_aggregates_prelude_multiuser_without_collision(tmp_path: Path):
    root = tmp_path / "qwen2_7b"

    def _write_eval(path: Path, payload: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summ_users = ["cnn_dailymail", "slf5k", "wikipedia", "CShorten__ML-ArXiv-Papers", "imdb"]
    email_users = ["ccby", "slf5k", "ampere", "paper_tweet"]

    for i, u in enumerate(summ_users):
        _write_eval(
            root / "prelude_summ" / "pref_sdpo" / "seed_42" / "users" / u / "eval_summary.json",
            {
                "backbone": "qwen2_7b",
                "model_family": "qwen2",
                "dataset": "prelude_summ",
                "user_id": u.replace("__", "/"),
                "method": "pref_sdpo",
                "seed": 42,
                "num_eval": 40,
                "uses_memory_prompt": False,
                "metrics": {
                    "eos_stop_rate": 0.9,
                    "think_leak_count": 0,
                    "mean_prompt_tokens": 120.0,
                    "edit_cost": 20.0 + i * 2.0,
                    "pref_acc": 80.0 + i,
                    "external_api_calls": 10,
                },
            },
        )
    for i, u in enumerate(email_users):
        _write_eval(
            root / "prelude_email" / "pref_sdpo" / "seed_42" / "users" / u / "eval_summary.json",
            {
                "backbone": "qwen2_7b",
                "model_family": "qwen2",
                "dataset": "prelude_email",
                "user_id": u,
                "method": "pref_sdpo",
                "seed": 42,
                "num_eval": 50,
                "uses_memory_prompt": False,
                "metrics": {
                    "eos_stop_rate": 0.95,
                    "think_leak_count": 0,
                    "mean_prompt_tokens": 90.0,
                    "edit_cost": 16.0 + i * 2.0,
                    "pref_acc": 85.0 + i,
                    "external_api_calls": 10,
                },
            },
        )
    for ds, val in (("hs2_concise", 74.0), ("hs2_formal_concise", 72.0), ("hs2_creative_concise", 68.0)):
        _write_eval(
            root / ds / "pref_sdpo" / "seed_42" / "eval_summary.json",
            {
                "backbone": "qwen2_7b",
                "dataset": ds,
                "method": "pref_sdpo",
                "seed": 42,
                "num_eval": 447,
                "uses_memory_prompt": False,
                "metrics": {"armorm_if_100": val},
            },
        )

    out_dir = root / "summary_m1"
    payload = summarize_directory(root, out_dir)
    agg_summ = json.loads((root / "prelude_summ" / "pref_sdpo" / "seed_42" / "eval_summary.json").read_text())
    assert agg_summ["num_users"] == 5 and agg_summ["complete_users"] is True
    assert agg_summ["metrics"]["edit_cost"] == pytest.approx(24.0, abs=1e-4)
    assert agg_summ["metrics"]["pref_acc"] == pytest.approx(82.0, abs=1e-4)

    row = payload["rows"][0]
    assert row["prelude_summ"][0] == pytest.approx(24.0, abs=1e-4)
    assert row["prelude_email"][0] == pytest.approx(19.0, abs=1e-4)
    assert row["prelude_acc"][0] == pytest.approx(0.5 * (82.0 + 86.5), abs=1e-4)
    assert row["hs2_2d_conf"][0] == pytest.approx(70.0, abs=1e-4)
    assert (out_dir / "table1.json").is_file()
    assert (out_dir / "table1.md").is_file()
    assert (out_dir / "table1.tex").is_file()


def test_strict_hs2_critique_retries_with_temp_and_falls_back_to_plain_text(tmp_path: Path):
    temps: list[float] = []

    def _retry_handler(call_num, kwargs):
        temps.append(float(kwargs["temperature"]))
        if call_num == 1:
            return "Be more concise."
        return '{"comment": "Keep it brief."}'

    sim_retry = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=tmp_path / "c1",
        require_valid_feedback=True,
        sleep_time=0.0,
        max_retries=3,
        client=_MockOpenAIClient(_retry_handler),
    )
    assert sim_retry.simulate_helpsteer_critique("Q1", "A1", "concise") == "Keep it brief."
    assert temps[0] == 0.0 and temps[1] > 0.0

    sim_fallback = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=tmp_path / "c2",
        require_valid_feedback=True,
        sleep_time=0.0,
        max_retries=3,
        client=_MockOpenAIClient(lambda *_: "Shorten the explanation."),
    )
    assert sim_fallback.simulate_helpsteer_critique("Q2", "A2", "concise") == "Shorten the explanation."

    sim_empty = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=tmp_path / "c3",
        require_valid_feedback=True,
        sleep_time=0.0,
        max_retries=2,
        client=_MockOpenAIClient(lambda *_: ""),
    )
    with pytest.raises(RuntimeError, match="Invalid hs2_critique response"):
        sim_empty.simulate_helpsteer_critique("Q3", "A3", "concise")
