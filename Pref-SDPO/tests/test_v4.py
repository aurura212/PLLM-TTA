import json
from pathlib import Path

import pytest
import torch

from pref_sdpo.compiler import DistillabilityCompiler
from pref_sdpo.evidence import filter_pairs, supported
from pref_sdpo.losses import disagreement_weights, distillation_jsd, topk_mixture_jsd
from pref_sdpo.memory import create_memory, infer_all_dimensions
from pref_sdpo.replay import ReplaySupport, rubric_hash, truncate_records
from pref_sdpo.v4 import combined_gate, flags, passed, prerequisite
from pref_sdpo.v4_audit import load_dev, reserve_attempt


def sample(i, text):
    h = rubric_hash(text)
    return dict(round=i, query=f"Q{i}", active_rubric=text, teacher_rollouts=[f"answer {i}"],
                teacher_rubric_hash=h, active_rubric_hash=h, confidence_weight=i / 10)


@pytest.mark.parametrize("mode", ["historical_aligned", "refresh_current"])
def test_replay_source_is_immutable_and_sft_matches(tmp_path, mode):
    calls = []
    def fresh(q, rubric):
        calls.append((q, rubric))
        return ["updated"], 5
    ref = ReplaySupport(tmp_path, ["model"], mode, fresh)
    old, current = sample(1, "before"), sample(2, "after")
    expected = current if mode == "refresh_current" else old
    for i in range(2):
        item, version, conf = ref.resolve(old, current, i, 1, i+1)
        assert version == expected["active_rubric"] and conf == expected["confidence_weight"]
        assert item["teacher_rubric_hash"] == rubric_hash(version)
        assert old == sample(1, "before")
    assert len(calls) == int(mode == "refresh_current")
    sft = tmp_path / "sft"
    sft.mkdir()
    reuse = ReplaySupport(sft, ["model"], mode, None, tmp_path)
    assert reuse.resolve(old, current, 1, 1, 2)[0] == item
    with pytest.raises(ValueError):
        reuse.resolve(dict(old, query="corrupt"), current, 0, 1, 1)
    with pytest.raises(ValueError):
        ref.resolve(dict(old, teacher_rubric_hash="old"), current, 2, 1, 3)


def test_failed_refresh_not_cached(tmp_path):
    ref = ReplaySupport(tmp_path, [], "refresh_current", lambda *_: ([""], 0))
    with pytest.raises(ValueError):
        ref.resolve(sample(1, "x"), sample(2, "y"), 0, 1, 1)
    assert not ref.cache


def test_quantitative_scope_and_neutrality():
    store = {}
    def extract(q, msg):
        return filter_pairs([("Use 7 words", "7 words")], q, "", msg, store, infer_all_dimensions)[0]
    assert not extract("A", "Use 7 words")
    assert not extract("A", "Use 7 words")
    assert extract("B", "Use 7 words")
    assert not extract("C", "Please use concise prose")
    store.clear()
    assert extract("D", "Always use 7 words")
    assert not supported("Use 7 sentences", "Use 7 words", infer_all_dimensions)
    assert not supported("Use tables", "Use concise language", infer_all_dimensions)


def test_local_content_never_reaches_fallback():
    mem = create_memory(evidence_guard=True)
    event = mem.ingest_feedback(1, "Describe volcanic islands",
        'Use "Festival of Light" for this draft. Describe volcanic islands briefly.',
        extractor_fn=lambda *_: [("Use Festival of Light", "Festival of Light"),
                                  ("Summarize volcanic islands", "volcanic islands")])
    assert [e["reason"] for e in event["evidence_audit"]] == ["quoted_example", "source_fragment"]
    assert not mem.build_compiler_context()["compiler_lines"]
    mem.ingest_feedback(2, "Other", "Keep responses brief.",
                        extractor_fn=lambda *_: [("Keep responses brief.", "brief")])
    assert mem.build_compiler_context()["compiler_lines"]
    assert type(mem).from_dict(mem.to_dict()).evidence_guard


def test_evidence_quotes_and_stopword_bigrams_allowed():
    store = {}
    feedback = "Use more imaginative metaphors, vivid storytelling, and unexpected framing."
    raw = [
        (
            "Employ creative language and narrative techniques",
            'imaginative metaphors" and "vivid storytelling" suggest the user prefers unique and engaging expressions.',
        ),
        ('Use "Festival of Light"', "quoted title"),
        ("Summarize volcanic islands", "volcanic islands"),
    ]
    accepted, audit = filter_pairs(
        raw,
        "Describe volcanic islands",
        "Here is what the user asked about volcanic islands.",
        feedback,
        store,
        infer_all_dimensions,
    )
    assert [a["reason"] for a in audit] == ["accepted", "quoted_example", "source_fragment"]
    assert len(accepted) == 1 and accepted[0][0] == "Employ creative language and narrative techniques"


def test_v4_critique_allows_empty_json_comment_and_blocks_plain_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pref_sdpo.user_sim import UserSimulatorClient

    class _MockClient:
        def __init__(self, reply_fn):
            self._reply_fn = reply_fn
            self.calls = 0
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            self.calls += 1
            text = self._reply_fn(self.calls, kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")]
            )

    monkeypatch.setenv("PREF_V4_LEDGER", str(tmp_path / "api.jsonl"))
    monkeypatch.setenv("PREF_V4_STAGE", "B")
    monkeypatch.setenv("PREF_V4_LIMIT", "10")

    sim_ok = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=tmp_path / "c_ok",
        require_valid_feedback=True,
        sleep_time=0.0,
        max_retries=2,
        client=_MockClient(lambda *_: '{"comment": ""}'),
    )
    assert sim_ok.simulate_helpsteer_critique("Is 2>1?", "Yes.", "concise") == ""

    sim_plain = UserSimulatorClient(
        api_mode="openai_compat",
        model="openai/gpt-6.1-sol",
        cache_dir=tmp_path / "c_plain",
        require_valid_feedback=True,
        sleep_time=0.0,
        max_retries=2,
        client=_MockClient(lambda *_: "Plain text without json"),
    )
    with pytest.raises(RuntimeError, match="Invalid hs2_critique response"):
        sim_plain.simulate_helpsteer_critique("Q", "A", "concise")


def test_weighting_gradients_and_rng():
    student, teacher, ref = [torch.randn(17, 27, requires_grad=True) for _ in range(3)]
    state = torch.get_rng_state()
    w, _ = disagreement_weights(teacher, ref)
    z, _ = disagreement_weights(teacher, ref, alpha=0)
    perm, _ = disagreement_weights(teacher, ref, shuffle_seed=89)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.allclose(w.sort().values, perm.sort().values)
    assert torch.allclose(w.mean(), torch.tensor(1.)) and not w.requires_grad
    assert torch.all(z == 1.) and w[-1] > 0
    a = topk_mixture_jsd(student, teacher)
    info = {}
    b = distillation_jsd(student, teacher, ref, topk=100, weighting="uniform", seed=0, diagnostics=info)
    assert torch.equal(a, b)
    assert torch.equal(torch.autograd.grad(a, student)[0], torch.autograd.grad(b, student)[0])
    distillation_jsd(student, teacher, ref, topk=100, weighting="disagreement", seed=0).backward()
    assert teacher.grad is ref.grad is None and torch.isfinite(student.grad).all()
    assert student.grad[-1].norm() > 0 and "top_decile_logit_grad_share" in info


def test_smoothing_reset():
    comp = DistillabilityCompiler(smooth_gates=True)
    comp.previous_probe = dict(rubric="same", n=4, c_dist=1., teacher_eos_rate=1.)
    for name, expected in (("same", .5), ("changed", 0.)):
        c = dict(rubric=name, probe=dict(m_ent=0., m_adv=.5, c_sem_min=.9, c_sem=.9,
                 c_dist=0., teacher_eos_rate=0., has_pairs=True, missing_rules=[]))
        comp._evaluate_gate(c, {"wants_concise": True}, 4)
        assert c["probe"]["teacher_eos_rate"] == expected


def test_gate_and_budget(tmp_path, monkeypatch):
    import pref_sdpo.v4 as v
    assert passed([1, 2, 4, 4], [1, 2, 3, 4])
    assert not passed([1, 2, 5, 1], [1, 2, 3, 4])
    assert "--evidence_guard" not in flags("D5", {})
    assert "--evidence_guard" in flags("D2", {})
    assert "--evidence_guard" in flags("D5", {"evidence_guard": True})
    with pytest.raises(RuntimeError):
        combined_gate({})
    monkeypatch.setattr(v, "DEV", tmp_path)
    v.write_json(v.stage_result("pilot"), dict(passed=False, version="v"))
    with pytest.raises(RuntimeError):
        prerequisite("expand", "v")
    reserve_attempt(tmp_path / "api", "B", 1)
    with pytest.raises(RuntimeError):
        reserve_attempt(tmp_path / "api", "B", 1, enforce=True)
    with pytest.raises(RuntimeError):
        reserve_attempt(tmp_path / "api", "C", 1, global_limit=1, enforce=True)
    reserve_attempt(tmp_path / "api", "B", 1)
    reserve_attempt(tmp_path / "api", "C", 1, global_limit=1)
    recorded = [json.loads(line) for line in (tmp_path / "api").read_text().splitlines()]
    assert recorded == [
        {"stage": "B", "attempt": 1},
        {"stage": "B", "attempt": 2, "over_limit": True},
        {"stage": "C", "attempt": 1, "over_limit": True},
    ]


def test_resume_preserves_multiple_slots_and_unicode(tmp_path):
    path = tmp_path / "log"
    path.write_text("".join(json.dumps(dict(round=i, value="a\u2028b"), ensure_ascii=False)+"\n"
                            for i in (1, 1, 2)) + '{"round":')
    truncate_records(path, 1)
    with path.open() as f:
        assert len(list(f)) == 2
    data = tmp_path / "manifest.json"
    data.write_text('{"rows":[]}')
    with pytest.raises(ValueError):
        load_dev(data, "hs2_creative")


def test_interrupted_run_matches_and_sft_replays(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    from pref_sdpo import train_online as tr
    from pref_sdpo.v4 import check_training

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.rand(1))

    monkeypatch.setattr(tr, "load_backbone", lambda *a, **kw:
                        (SimpleNamespace(encode=lambda *a, **kw: [1]), Model(), "qwen2"))
    monkeypatch.setattr(tr, "inject_lora", lambda *a, **kw: None)
    monkeypatch.setattr(tr, "lora_parameters", lambda m: [m.w])
    monkeypatch.setattr(tr, "lora_state_dict", lambda m: m.state_dict())
    monkeypatch.setattr(tr, "load_lora_checkpoint", lambda m, p:
                        m.load_state_dict(torch.load(p, weights_only=True)["lora_state_dict"]))
    monkeypatch.setattr(tr, "LocalTextEmbedder", lambda *a, **kw: None)
    monkeypatch.setattr(tr, "load_anchor_pool", lambda **kw: ["A", "B", "C"])
    monkeypatch.setattr(tr, "_compute_anchor_kl", lambda m, *a, **kw: m.w.sum() * 0.1)
    monkeypatch.setattr(tr, "load_helpsteer2_split", lambda *a, **kw: dict(
        attribute="creative", train=[dict(query=f"q{i}", attribute="creative") for i in range(5)], test=[]))
    monkeypatch.setattr(tr.PreferenceMemory, "ingest_feedback", lambda self, *a, **kw:
                        (setattr(self, "ltm_dirty", True), {})[1])
    monkeypatch.setattr(tr.DistillabilityCompiler, "compile", lambda self, m, t, e, mem, pool, **kw:
                        SimpleNamespace(rubric_text=f"- Rule {len(pool)}", confidence_weight=.8,
                          distillability_score=.8, m_adv=.8, m_ent=.1, m_ctrl=.9, c_sem_min=.8,
                          did_rewrite=False, used_fallback=False, passed_gates=True, failed_gates=[]))
    monkeypatch.setattr(tr, "compute_method_sample_loss", lambda m, *a, **kw:
                        ((m.w - torch.rand(1)).square().mean(), {}))
    fail = False
    def generate(m, t, family, prompt, **kw):
        if fail and prompt == "q3":
            raise InterruptedError()
        return [prompt + " teacher"], 0
    monkeypatch.setattr(tr, "_generate_one", generate)
    cfg = tr.TrainConfig(method="pref_sdpo", protocol="v4", max_rounds=5, save_every=2,
                         replay_mode="refresh_current", device="cpu", offline_mock_sim=True,
                         output_dir=str(tmp_path / "a"))
    tr.run(cfg)
    retry = replace(cfg, output_dir=str(tmp_path / "b"), resume=True)
    fail = True
    with pytest.raises(InterruptedError):
        tr.run(retry)
    with pytest.raises(ValueError, match="mismatch"):
        tr.run(replace(retry, lr=.001))
    fail = False
    tr.run(retry)
    for name in ("replay_audit.jsonl", "step_metrics.jsonl", "interactions.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    for name in ("a", "b"):
        check_training(tmp_path / name, "pref_sdpo", 5)
    tr.run(replace(cfg, method="teacher_sft", reuse_profile_from=cfg.output_dir,
                   align_reused_profile=True, output_dir=str(tmp_path / "sft")))
    check_training(tmp_path / "sft", "teacher_sft", 5)


def test_stages_fail_closed_and_report_only_after_confirmation(tmp_path, monkeypatch):
    from pref_sdpo import v4
    from pref_sdpo.v4_audit import write_json
    from pref_sdpo.v4_report import conclusion
    from pref_sdpo.m1_gate import seed42_stop_reasons
    import inspect
    names = ["pref_sdpo", "online_icl"]
    rows = {s: ({names[0]: [60]*4, names[1]: [61]*4},
                {names[0]: [60,60,63,61], names[1]: [61]*4}) for s in v4.SEEDS}
    assert combined_gate(rows)["passed"]
    for stage in ("B","C"):
        write_json(tmp_path / "analysis" / f"{stage}.json", {})
    invalid = dict(rows={42:rows[42]}, version="test", choice={})
    with pytest.raises(ValueError):
        conclusion(invalid, tmp_path, tmp_path, v4.DIRS)
    assert not (tmp_path / "03_conclusion.md").exists()
    result = dict(rows=rows, version="test", choice={}, **combined_gate(rows))
    conclusion(result, tmp_path, tmp_path, v4.DIRS)
    assert "允许" in (tmp_path / "03_conclusion.md").read_text()
    scores = {(ds,m):(60 if m == "pref_sdpo" else 63,.5)
              for ds in v4.STREAMS for m in v4.METHODS}
    assert seed42_stop_reasons(scores)


def test_submit_guards_and_snapshot(tmp_path, monkeypatch):
    from pref_sdpo import v4_submit as sub
    from pref_sdpo.v4_audit import write_json
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Pref-SDPO/pref_sdpo").mkdir(parents=True)
    monkeypatch.setattr(sub, "DEV", tmp_path)
    monkeypatch.setattr(sub, "M1A", tmp_path)
    monkeypatch.setattr(sub, "AUDIT", tmp_path / "audit")
    write_json(sub.AUDIT, dict(reuse=dict(online_dpo=False, grasp_rtv=False)))
    (tmp_path / "pytest.log").write_text("60 passed, 1 failed")
    (tmp_path / "01_instruction.md").write_text("test")
    with pytest.raises(RuntimeError):
        sub.submit("smoke")
    (tmp_path / "pytest.log").write_text("60 passed")
    seen = []
    def mock(cmd, **kw):
        seen.append(cmd)
        return "123" if cmd[0] == "sbatch" else ""
    monkeypatch.setattr(sub.subprocess, "check_output", mock)
    monkeypatch.setattr(sub.subprocess, "run", lambda *a, **kw:None)
    from pref_sdpo import gpu_submit
    monkeypatch.setattr(gpu_submit,"preflight",lambda cfg: None)
    monkeypatch.setattr(gpu_submit,"assert_compliant",lambda: None)
    sub.submit("development", "456")
    assert "pref_sdpo.gpu_guard run" in seen[-1][-1]
    assert "--dependency=afterok:456" in seen[-1]
    assert "--kill-on-invalid-dep=yes" in seen[-1]
    assert "--stage D" in seen[-1][-1]


@pytest.mark.parametrize("bad_reply", ["", "{}", '{"comment":null}', '{"comment":42}'])
def test_v4_retry_then_accept_and_reuse_cached_satisfaction(tmp_path, monkeypatch, bad_reply):
    """One malformed reply and one valid acceptance cost two attempts, even after replay."""
    from types import SimpleNamespace
    from pref_sdpo.user_sim import UserSimulatorClient
    from pref_sdpo.memory import create_memory
    from pref_sdpo.compiler import DistillabilityCompiler

    ledger = tmp_path / "attempts.jsonl"
    monkeypatch.setenv("PREF_V4_LEDGER", str(ledger))
    monkeypatch.setenv("PREF_V4_STAGE", "B")
    monkeypatch.setenv("PREF_V4_LIMIT", "2")
    replies = iter([bad_reply, '{"comment":""}'])

    def respond(**kwargs):
        msg = SimpleNamespace(content=next(replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    sim = UserSimulatorClient(api_mode="openai_compat", model="mock", cache_dir=tmp_path / "cache",
                              require_valid_feedback=True, sleep_time=0, max_retries=2,
                              client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=respond))))
    for _ in range(2):
        feedback = sim.simulate_helpsteer_critique("Question", "Answer", "creative")
        assert feedback == ""
    assert (sim.external_api_calls, sim.parse_failures, sim.cache_hits) == (2, 1, 1)
    with ledger.open() as handle:
        assert len(list(handle)) == 2
    mem = create_memory(evidence_guard=True)
    mem.ingest_feedback(1, "Question", feedback, extractor_fn=lambda *_: pytest.fail("unexpected extraction"))
    assert not mem.all_comments and not mem.pending_count
    assert not DistillabilityCompiler()._prepare_probe_pairs(
        object(), None, "qwen2", [dict(query="Question", student_rollouts=["Answer"], critique_comment=feedback)])


def test_v4_resident_helpers(tmp_path):
    from pref_sdpo.v4 import _count_sim_cache, _options_to_kwargs

    opts = flags("D5", dict(refresh=True, smooth=True, weighted=True))
    assert _options_to_kwargs(opts) == dict(
        replay_mode="refresh_current",
        weighting="disagreement",
        evidence_guard=False,
        smooth_gates=True,
    )
    assert "--evidence_guard" not in flags("D3", {"refresh": True, "evidence_guard": False})
    assert "--evidence_guard" in flags("D3", {"refresh": True, "evidence_guard": True})
    (tmp_path / "aa").mkdir()
    (tmp_path / "aa/a.json").write_text('{"model": "openai/gpt-6.1-sol"}')
    (tmp_path / "aa/b.json").write_text('{"model": "deepseek/deepseek-v4.1-flash-1017"}')
    assert _count_sim_cache(tmp_path, "openai/gpt-6.1-sol") == 1


def test_unit_marker_json_roundtrip_matches_disk(tmp_path):
    from pref_sdpo.v4 import _make_unit_spec, _unit_marker
    from pref_sdpo.v4_audit import read_json, write_json

    spec = _make_unit_spec("D0", "hs2_creative", 42, "base", flags("D0", {}))
    marker = _unit_marker("D0", "hs2_creative", "base", 42, spec)
    assert isinstance(marker["unit"]["needs"], list)
    path = tmp_path / "v4.json"
    write_json(path, marker)
    assert read_json(path) == marker
    marker_d2 = _unit_marker("D2", "hs2_creative", "base", 42, _make_unit_spec("D2", "hs2_creative", 42, "base", flags("D2", {})))
    assert marker == marker_d2
    assert marker["unit"]["tag"] == "base_s42_hs2_creative"
    assert marker["unit"]["unit_id_prefix"] == "base"
