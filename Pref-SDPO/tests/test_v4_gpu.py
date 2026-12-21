import json
from types import SimpleNamespace

import pytest
import torch

from pref_sdpo import v4_gpu as gpu


def test_shared_model_restores_base(monkeypatch):
    monkeypatch.setattr(gpu,"require_gpu_guard",lambda *a,**kw:None)
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(8, 8, bias=False)
    original = model.q_proj.weight.detach().clone()
    loads = []
    def load(*args, **kwargs):
        loads.append(1)
        return None, model, None

    def generate(args, folder, train, **kwargs):
        layer = model.q_proj
        assert torch.equal(layer.base_layer.weight, original)
        if train["method"] == "online_icl":
            assert not layer.enabled
            return
        layer.lora_B.data.fill_(1.)
        gpu.ev.merge_lora_fp32(model)
        assert not torch.equal(layer.base_layer.weight, original)
        if folder == 2:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(gpu.ev, "load_backbone", load)
    monkeypatch.setattr(gpu.ev, "_generate_and_save", generate)
    jobs = [(i, dict(dataset="hs2_creative", seed=42, backbone="qwen2_7b", method=m), None)
            for i, m in enumerate(("pref_sdpo", "online_icl", "teacher_sft"))]
    with pytest.raises(RuntimeError, match="interrupted"):
        gpu.generate_jobs(jobs, [])
    assert len(loads) == 1 and torch.equal(model.q_proj.base_layer.weight, original)


def test_resume_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu,"require_gpu_guard",lambda *a,**kw:None)
    ds = "hs2_creative"
    items = [dict(id=1, query="example")]
    monkeypatch.setattr(gpu, "load_dev", lambda *a: items)
    monkeypatch.delenv("PREF_SDPO_GPU_LOCK", raising=False)
    jobs = []
    for i in range(3):
        folder = tmp_path / str(i)
        folder.mkdir()
        jobs.append((folder, 0))
        train = dict(dataset=ds, backbone="qwen2_7b", method="base", seed=42, final_rubric="")
        gpu.write_json(folder / "train_summary.json", train)
        gpu.write_json(folder / "eval_gen_meta.json", dict(train, max_new_tokens=256,
                       think_leak_count=0, num_eval=1, uses_memory_prompt=False))
        row = dict(items[0], response="answer", eval_prompt="wrong" if i == 2 else "example",
                   uses_memory_prompt=False)
        (folder / "eval_generations.jsonl").write_text(json.dumps(row))
    gpu.write_json(jobs[0][0] / "eval_summary.json", {})
    generated, scored, judges = [], [], []
    monkeypatch.setattr(gpu, "generate_jobs", lambda tasks, items: generated.extend(t[0] for t in tasks))
    def judge(**kw):
        judges.append(SimpleNamespace(**kw))
        return judges[-1]
    def score(args, shared_judge):
        assert args.score_only and shared_judge is judges[0]
        scored.append(args.run_dir)
    monkeypatch.setattr(gpu.ev, "PersonalizationRMEvaluator", judge)
    monkeypatch.setattr(gpu.ev, "evaluate_run", score)
    gpu.evaluate_stream(jobs, ds, 42)
    assert generated == [jobs[2][0]]
    assert scored == [str(f) for f, _ in jobs[1:]] and len(judges) == 1


def test_evaluate_streams_coresident_single_load(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "require_gpu_guard", lambda *a, **kw: None)
    monkeypatch.delenv("PREF_SDPO_GPU_LOCK", raising=False)
    monkeypatch.setattr(gpu, "load_dev", lambda *a: [dict(id=1, query="q")])
    monkeypatch.setattr(gpu, "staged_weights", lambda p: p)
    loads, judges, gens, scores = [], [], [], []
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(4, 4, bias=False)

    def load_backbone(*a, **kw):
        loads.append(1)
        return None, model, None

    def make_judge(**kw):
        j = SimpleNamespace(attr=kw["attribute"])
        judges.append(j)
        return j

    monkeypatch.setattr(gpu.ev, "load_backbone", load_backbone)
    monkeypatch.setattr(gpu.ev, "PersonalizationRMEvaluator", make_judge)
    monkeypatch.setattr(gpu.ev, "_generate_and_save", lambda args, folder, train, shared_model=None, **kw: gens.append((folder, shared_model[1])))
    monkeypatch.setattr(gpu.ev, "evaluate_run", lambda args, shared_judge=None: scores.append((args.run_dir, shared_judge, shared_judge.attribute)))

    tasks = []
    for ds in ("hs2_creative", "hs2_concise"):
        folder = tmp_path / ds
        folder.mkdir()
        gpu.write_json(folder / "train_summary.json", dict(dataset=ds, backbone="qwen2_7b", method="base", seed=42, final_rubric=""))
        tasks.append(([(folder, 0)], ds, 42))

    gpu.evaluate_streams(tasks)
    assert len(loads) == 1 and len(judges) == 1
    assert len(gens) == 2 and all(m is model for _, m in gens)
    assert len(scores) == 2 and all(j is judges[0] for _, j, _ in scores)
    assert [attr for _, _, attr in scores] == ["creative", "concise"]
