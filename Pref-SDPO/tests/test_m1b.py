from types import SimpleNamespace
import pytest
from pref_sdpo import m1b as m
from pref_sdpo.resident_engine import _prepare_next_round


@pytest.mark.parametrize("arm", m.ARMS)
def test_fixed(arm):
    row = dict(
        query="q",
        active_rubric="r",
        teacher_rubric_hash=m.rubric_hash("r"),
        teacher_rollouts=["t"],
        student_rollouts=["s"],
        confidence_weight=0.8,
    )
    spec = SimpleNamespace(
        fixed_arm=arm, method="teacher_sft" if arm == "SFT" else "pref_sdpo"
    )
    c = SimpleNamespace(
        spec=spec,
        last_completed_round=0,
        train_items=[row],
        reused_schedule=["r"],
        is_prelude=False,
        source_rows=[row],
        reused_dir="src",
    )
    _prepare_next_round(c)
    assert c.phase == "need_update" and c.round_teacher_rollouts == ["t"]
    assert c.round_student_rollouts == (["s"] if arm in ("Mixed", "Mixed50") else [])
    row["teacher_rubric_hash"] = "bad"
    with pytest.raises(ValueError):
        _prepare_next_round(c)


def test_guard(monkeypatch, tmp_path):
    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    with pytest.raises(RuntimeError):
        m.guard_entry(m.QUAL)
    with pytest.raises(RuntimeError):
        m.guard.validate_launch(m.QUAL, [*m.CMD, "execute"])
    m.guard.validate_launch(m.QUAL, [*m.CMD, "qualify"])
    monkeypatch.setattr(m.guard, "home", lambda: tmp_path)
    monkeypatch.setattr(m.guard, "require_gpu_guard", lambda *args, **kw: None)
    m.guard.write(tmp_path / "config.json", dict(config=m.guard.config(m.QUAL)))
    assert m.guard_entry(m.QUAL) == tmp_path
    with pytest.raises(RuntimeError):
        m.guard_entry(m.PROD)


def test_qualification_ends_at_guard(monkeypatch, tmp_path):
    seen = []

    def train(specs):
        seen.append((len(specs), {s.max_rounds for s in specs}))

    monkeypatch.setattr(m, "guard_entry", lambda profile: tmp_path)
    monkeypatch.setattr(m, "audit", lambda: {})
    monkeypatch.setattr(m, "read_json", lambda p: {})
    monkeypatch.setattr(m, "producer", lambda s: "example")
    monkeypatch.setattr(m, "run_training", train)
    monkeypatch.setattr(m, "evaluations", lambda specs, qual: {})
    with pytest.raises(RuntimeError, match="Observation too short"):
        m.worker(True)
    assert seen == [(8, {5}), (40, {45})]
    specs = m.units(tmp_path, 50)
    assert (
        len({u.unit_id for u in specs})
        == len({u.output_dir for u in specs})
        == len(specs)
        == 48
    )
    for i in range(0, 48, 4):
        group = specs[i : i + 4]
        assert len({u.reuse_profile_from for u in group}) == 1
        assert {u.fixed_arm: u.teacher_support_weight for u in group} == {
            "SFT": 1.0,
            "Teacher": 1.0,
            "Mixed": 0.7,
            "Mixed50": 0.5,
        }
    monkeypatch.setattr(m.guard, "observation_complete", lambda: True)
    with pytest.raises(SystemExit) as end:
        m.worker(True)
    assert end.value.code == 0


def test_fixed_advisory_preserves_runtime_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(m.guard, "ROOT", tmp_path)
    monkeypatch.delenv("PREF_GUARD_STRICT_QUAL", raising=False)
    cfg = m.guard.config(m.PROD)
    assert m.guard.qualification_status(cfg)["status"] == "missing"
    assert m.guard.preflight(cfg) == cfg
    with pytest.raises(FileNotFoundError):
        m.guard.preflight(cfg, strict=True)
    with pytest.raises(ValueError):
        m.guard.preflight(dict(cfg, memory=1024))
    with pytest.raises(RuntimeError):
        m.guard.validate_launch(m.PROD, [*m.CMD, "qualify"])
    m.guard.validate_launch(m.PROD, [*m.CMD, "execute"])


def test_missing_fixed_proof_no_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(m.guard, "ROOT", tmp_path)
    (tmp_path / "qualified").mkdir()
    monkeypatch.setattr(m.guard.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    assert m.guard.qualification_status(m.guard.config(m.PROD))["status"] == "missing"
