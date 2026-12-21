import random

import numpy as np
import pytest
import torch
from pref_sdpo import semantics as sem, repro, m0f, gpu_guard as guard
from pref_sdpo.memory import create_memory, PreferenceMemory
from pref_sdpo.compiler import DistillabilityCompiler


def memory(text):
    mem = create_memory(evidence_guard=True, strict_semantics=True)
    for i in (1, 2):
        sem.observe(mem, {"round": i}, f"topic {i}", "", text)
    return mem


@pytest.mark.parametrize(
    "unit", ["sentences", "words", "paragraphs", "lines", "characters", "examples"]
)
@pytest.mark.parametrize("number", range(2, 12))
@pytest.mark.parametrize("equivalent", [True, False])
def test_equivalence(unit, number, equivalent):
    name = next(k for k, v in sem.NUMBERS.items() if v == number)
    src = sem.active(memory(f"Use at most {number} {unit}.").semantic_sources)
    op = "up to" if equivalent else "at least"
    assert (sem.decision(f"Use {op} {name} {unit}.", src) == "accepted") == equivalent


@pytest.mark.parametrize(
    "text,proposed,ok",
    [
        ("Use 3–4 brief sentences", "Use three to four brief sentences", True),
        ("Use 3-4 sentences", "Use 3-4 words", False),
        ("Use 3-4 sentences", "Use at most 4 sentences", False),
        ("Use 3-4 sentences", "Limit sentences to 4 or fewer words", False),
        ("Use 3-4 sentences", "Use concise language", False),
        ("Use 4 words", "Use 4 words per sentence", False),
        (
            "Use at most 4 words per sentence",
            "Limit each sentence to 4 or fewer words",
            True,
        ),
        ("Use vivid imagery", "Use 4 short sentences", False),
        ("Avoid bullet points", "Use bullet points", False),
        ("Keep it concise", "Use 3 sentences", False),
        ("Use 3 paragraphs", "Use three paragraphs", True),
        ("Use at most 100 words", "Use exactly 100 words", False),
        ("Use at most 100 words", "Use fewer than 101 words", True),
        ("Use at most 100 words", "Use 100 widgets", False),
    ],
)
def test_semantics(text, proposed, ok):
    assert (
        sem.decision(proposed, sem.active(memory(text).semantic_sources)) == "accepted"
    ) == ok


def test_old_and_fallback_are_checked():
    m = memory("Keep answers concise in 3-4 sentences.")
    m.current_rubric = "- Limit sentences to 4 or fewer words."
    compiler = DistillabilityCompiler()
    result = compiler.compile(
        None,
        None,
        None,
        m,
        [],
        cand_generator_fn=lambda *_: ["- Limit sentences to 4 or fewer words."],
        probe_fn=lambda *_: pytest.fail("invalid candidate reached probe"),
    )
    assert result.used_fallback and result.did_rewrite
    assert "3-4 sentences" in result.rubric_text and "words" not in result.rubric_text
    assert any(r["stage"] == "incumbent" for r in compiler.semantic_audit)


def test_shift_and_historical():
    m = memory("Use 4 sentences.")
    r = dict(active_rubric="Use 4 sentences.")
    sem.seal(r, sem.active(m.semantic_sources))
    m = PreferenceMemory.from_dict(m.to_dict())
    sem.observe(m, {"round": 3}, "x", "", "From now on use 5 sentences.")
    assert sem.decision("Use 5 sentences", sem.active(m.semantic_sources)) == "accepted"
    assert sem.decision("Use 4 sentences", sem.active(m.semantic_sources)) != "accepted"
    sem.verify(r)
    with pytest.raises(ValueError):
        sem.verify(dict(r, active_rubric="Use 5 sentences."))


def test_local():
    mem = memory("For this question only use 5 words")
    assert not sem.active(mem.semantic_sources)
    sem.observe(mem, {"round": 3}, "abc", "", "Use 3 sentences")
    assert not sem.active(mem.semantic_sources)


def test_backend_restored_and_rng():
    repro.seed(42)
    snapshot = repro.state()
    expected = (random.random(), np.random.rand())
    repro.restore(snapshot)
    assert expected == (random.random(), np.random.rand())
    old = torch.backends.cuda.flash_sdp_enabled()
    with pytest.raises(RuntimeError):
        with repro.attention("policy_math"):
            assert (
                torch.backends.cuda.math_sdp_enabled()
                and not torch.backends.cuda.flash_sdp_enabled()
            )
            raise RuntimeError()
    assert old == torch.backends.cuda.flash_sdp_enabled()


@pytest.mark.parametrize("stage", ["B", "C"])
def test_guard(stage):
    profile = "m0f" + stage.lower()
    guard.validate_launch(profile, m0f.BASE + ("execute", stage))
    with pytest.raises(RuntimeError):
        guard.validate_launch(profile, m0f.BASE + ("worker", stage, m0f.STREAMS[0]))
    with pytest.raises(RuntimeError):
        m0f.run_cell(None, "N1", m0f.STREAMS[0])


def test_strict_source_round_and_resume():
    text = "Always keep each sentence under 8 words."
    mem = memory(text)
    loaded = PreferenceMemory.from_dict(mem.to_dict())
    source = sem.active(loaded.semantic_sources)
    audit = []
    assert sem.validate("Use at most 7 words per sentence", source, "test", audit)
    assert audit[0]["source_rounds"] == [1, 2]
    assert not sem.validate("Use at most 7 words", source, "test", audit)


def test_historical_reason():
    m = memory(
        "Use vivid, imaginative metaphors while keeping the response strictly brief in 3-4 sentences."
    )
    rule = "- Employ vivid metaphors for concise expression.\n- Limit sentences to 4 or fewer words.\n- Focus on creativity and imagery in messaging."
    assert (
        sem.decision(rule, sem.active(m.semantic_sources)) == "unsupported_constraint"
    )


def test_deferred_cold_start(tmp_path):
    import json
    from pref_sdpo.train_online import _should_compile_round

    m = create_memory(strict_semantics=True, ltm_promote_count=2)
    m.pending_count = 1
    sem.observe(m, {"round": 1}, "A planet", "", "Use vivid metaphors.")
    sources = sem.active(m.semantic_sources)
    assert sources and not _should_compile_round(1, 10, m, {})
    r = dict(round=1, active_rubric="", teacher_rollouts=[])
    audit = []
    assert sem.finalize(r, sources, False, [], "", audit) == (False, True)
    assert audit[-1]["stage"] == "awaiting_first_compile"
    sem.verify(r)
    with pytest.raises(ValueError):
        sem.verify(dict(r, teacher_rollouts=["unexpected"]))
    for compiled, history, incumbent, idx in (
        (True, [], "", 1), (False, [1], "", 2),
        (False, [], "old", 2), (False, [], "", 3)
    ):
        assert sem.finalize(dict(r, round=idx), sources, compiled, history,
                            incumbent, []) == (False, False)
    rule = "Use vivid metaphors."
    second = dict(round=2, active_rubric=rule, teacher_rollouts=[])
    assert sem.finalize(second, sources, True, [], rule, []) == (True, False)
    def write(name, values):
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(v)+"\n" for v in values))
    write("interactions", [r, second])
    write("semantic_audit", [
        dict(round=i, accepted=i==2, deferred=i==1, evidence=sources, rubric=rule if i==2 else "")
        for i in (1, 2)])
    write("compile_history", [dict(round=2, rubric=rule)])
    m0f.check_semantic(tmp_path, 2)
    write("compile_history", [dict(round=1, rubric=rule)])
    with pytest.raises(ValueError):
        m0f.check_semantic(tmp_path, 2)


def test_retry_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(m0f, "ROOT", tmp_path)
    assert m0f.ledger("B").name == "m0f_B_job.json"
    (tmp_path / "m0f_B_retry_job.json").touch()
    assert m0f.ledger("B").name == "m0f_B_retry_job.json"
    assert m0f.ledger("C").name == "m0f_C_job.json"
