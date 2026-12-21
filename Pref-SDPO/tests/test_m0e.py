import pytest
import torch
from pref_sdpo import diagnosis as d, gpu_guard as guard, gpu_submit


def test_diagnostic_command_restricted():
    guard.validate_launch("m0e", d.BASE + ("execute",))
    with pytest.raises(RuntimeError):
        guard.validate_launch("m0e", d.BASE + ("worker", "T2", "hs2_creative"))
    with pytest.raises(RuntimeError):
        d.worker("T0", d.DATA[0])


@pytest.mark.parametrize("api,walltime", [(True,"00:45:00"), (False,"00:45:01")])
def test_diagnostic_limit(monkeypatch, api, walltime):
    monkeypatch.setattr(gpu_submit, "assert_compliant", lambda: None)
    with pytest.raises(ValueError, match="offline"):
        gpu_submit.submit_job("pref_m0e", d.BASE + ("execute",), profile="m0e",
                              output="log", walltime=walltime, api=api)


def test_arms_are_ordered():
    queue = d.tasks()
    assert len(queue) == 14
    for i in range(2, len(queue), 2):
        assert queue[i].needs == queue[i+1].needs == tuple(x.name for x in queue[i-2:i])


def test_tensor_hash():
    a = torch.tensor([1, 2], dtype=torch.bfloat16)
    assert d.tensor_hash(a) == d.tensor_hash(a.clone())
    assert d.tensor_hash(a) != d.tensor_hash(a+1)
    assert d.tensor_hash(None) is None
