import pytest
from pref_sdpo import blind_eval as b


def test_verdict():
    a = dict(scores=[4] * 5, errors=[], uncertain=False, evidence="example")
    v = dict(A=a, B=a, winner="tie")
    assert b.validate(v) == v
    for bad in [
        dict(scores=[1] * 4),
        dict(scores=[True] * 5),
        dict(errors=["bad"]),
        dict(evidence=""),
    ]:
        with pytest.raises(ValueError):
            b.validate(dict(v, A=dict(a, **bad)))


def test_direction():
    assert b.digest(dict(A="a", B="b")) != b.digest(dict(A="b", B="a"))


def test_budget(tmp_path, monkeypatch):
    import sys, types

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            OpenAI=lambda **k: None, DefaultHttpxClient=lambda **k: None
        ),
    )
    for key in ("TPOP2_API_KEY", "TPOP2_BASE_URL", "TPOP2_HTTPS_PROXY"):
        monkeypatch.setenv(key, "mock")
    monkeypatch.setattr(b, "OUT", tmp_path)
    (tmp_path / "attempts").write_text("old\n" * 3360)
    with pytest.raises(RuntimeError, match="budget"):
        b.judge([(None, "new", {})])


def test_uncertainty_field_preserved():
    a = dict(
        scores=[3] * 5,
        errors=["uncertain", "style_missing"],
        uncertain=True,
        evidence="unknown",
    )
    v = b.validate(dict(A=a, B=a, winner="B"))
    assert v["A"]["errors"] == ["style_missing"] and v["A"]["uncertain"]
    assert v["winner"] == "B"
