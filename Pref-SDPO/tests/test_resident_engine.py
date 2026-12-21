"""CPU tests for multi-slot LoRA bmm, microbatched loss equivalence, ResidentEngine, and M0g guard/compliance."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pref_sdpo import gpu_guard as guard, gpu_submit, m0g_qual
from pref_sdpo.baselines import compute_method_sample_loss
from pref_sdpo.batched_ops import AnchorResponseCache, execute_batched_optimizer_step
from pref_sdpo.compiler import DistillabilityCompiler
from pref_sdpo.lora import (
    batch_lora_adapters,
    bind_lora_parameters,
    create_lora_parameter_dict,
    inject_lora,
    lora_parameters,
)
from pref_sdpo.losses import topk_kl_anchor
from pref_sdpo.resident_engine import EngineConfig, UnitSpec, run_resident_queue
from pref_sdpo.templates import align_response


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 40, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.head = nn.Linear(dim, vocab, bias=False, dtype=torch.float32)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        **_kwargs,
    ):
        x = torch.tanh(self.emb(input_ids))
        pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        ctx = torch.cumsum(x, dim=1) / pos
        h = self.q_proj(x + 0.4 * ctx) + torch.tanh(self.v_proj(x))
        h = self.down_proj(torch.relu(h))
        logits = self.head(h)
        out = SimpleNamespace(logits=logits)
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 6,
        do_sample: bool = False,
        **_kwargs,
    ) -> torch.Tensor:
        cur = input_ids
        steps = max(2, min(int(max_new_tokens), 4))
        for step in range(steps):
            logits = self.forward(cur, attention_mask=attention_mask).logits[:, -1, :]
            if do_sample:
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                # Deterministic token with EOS on final step so align_response succeeds
                if step == steps - 1:
                    nxt = torch.full((cur.shape[0], 1), 1, dtype=torch.long, device=cur.device)
                else:
                    nxt = logits[:, 2:26].argmax(dim=-1, keepdim=True) + 2
            cur = torch.cat([cur, nxt], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((cur.shape[0], 1), dtype=attention_mask.dtype, device=cur.device)],
                    dim=1,
                )
        return cur


class _Batch(dict):
    def to(self, device):
        return self


class _MockTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            if m["role"] == "assistant":
                parts.append(f"<assistant>{m['content']}\x01\n")
            else:
                parts.append(f"<{m['role']}>{m['content']}</{m['role']}>\x01\n")
        if add_generation_prompt:
            parts.append("<assistant>")
        txt = "".join(parts)
        return self.encode(txt) if tokenize else txt

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 if c == "\x01" else 2 + (ord(c) % 28) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (0, 1):
                continue
            out.append(chr(ord("a") + ((t - 2) % 26)))
        return "".join(out) or "ok"

    def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=False):
        seqs = [self.encode(p) for p in prompts]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            t = torch.tensor(s, dtype=torch.long)
            if self.padding_side == "left":
                ids[i, max_len - len(s) :] = t
                mask[i, max_len - len(s) :] = 1
            else:
                ids[i, : len(s)] = t
                mask[i, : len(s)] = 1
        return _Batch(input_ids=ids, attention_mask=mask)


def test_multi_lora_bmm_matches_individual_bound_adapters():
    torch.manual_seed(7)
    model = _TinyCausalLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj", "down_proj"))
    model.eval()

    adapters = []
    for s in range(4):
        torch.manual_seed(100 + s)
        d = create_lora_parameter_dict(model)
        # Non-zero lora_B so each adapter produces a distinct shift
        with torch.no_grad():
            for a_p, b_p in d.values():
                b_p.normal_(0.0, 0.2)
        adapters.append(d)

    seqs = [
        [2, 5, 8, 11],
        [3, 7, 12, 15, 19, 22],
        [4, 9, 14],
        [6, 10, 13, 17, 21],
    ]
    expected = []
    for d, seq in zip(adapters, seqs):
        bind_lora_parameters(model, d)
        inp = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            expected.append(model(inp, use_cache=False).logits[0].clone())

    max_len = max(len(s) for s in seqs)
    batch_ids = torch.zeros((4, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        batch_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    with batch_lora_adapters(model, adapters), torch.no_grad():
        batched_logits = model(batch_ids, use_cache=False).logits

    for i, s in enumerate(seqs):
        diff = (batched_logits[i, : len(s)] - expected[i]).abs().max().item()
        assert diff < 1e-5, f"Slot {i} bmm diff={diff}"


@pytest.mark.parametrize(
    "method",
    ["pref_sdpo", "online_dpo", "teacher_sft", "grasp_rtv", "hyp_reflect"],
)
@pytest.mark.parametrize("microbatch_tokens", [4096, 64])
def test_batched_optimizer_step_matches_bs1_losses_and_gradients(method, microbatch_tokens):
    torch.manual_seed(11)
    model_ref = _TinyCausalLM()
    inject_lora(model_ref, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj", "down_proj"))
    model_batched = _TinyCausalLM()
    inject_lora(model_batched, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj", "down_proj"))
    model_batched.load_state_dict(model_ref.state_dict())

    # Warm lora_B slightly so gradients flow through both A and B
    with torch.no_grad():
        for p_ref, p_bat in zip(lora_parameters(model_ref), lora_parameters(model_batched)):
            if p_ref.ndim == 2 and p_ref.shape[0] > p_ref.shape[1]:
                p_ref.normal_(0.0, 0.05)
                p_bat.copy_(p_ref)

    tok = _MockTokenizer()
    device = torch.device("cpu")
    guideline = "- Keep it concise.\n- Use formal tone."
    anchor_q = "What is photosynthesis?"
    anchor_ans = "Plants convert sunlight into chemical energy."

    batch = [
        {
            "round": 1,
            "query": "Explain gravity briefly.",
            "student_rollouts": ["Gravity pulls mass together.", "Gravity attracts objects."],
            "teacher_rollouts": ["Gravity is a fundamental attraction between masses."],
            "win_text": "Gravity attracts masses.",
            "lose_text": "Gravity is a force that pulls things down very slowly and carefully.",
            "critique_comment": "Make it tighter and more formal.",
            "rtv_passed": True,
        },
        {
            "round": 2,
            "query": "Define entropy.",
            "student_rollouts": ["Entropy measures disorder.", "Disorder increases."],
            "teacher_rollouts": ["Entropy quantifies thermodynamic disorder in a system."],
            "win_text": "Entropy quantifies disorder.",
            "lose_text": "Entropy is stuff getting messy.",
            "critique_comment": "Be formal.",
            "rtv_passed": False if method == "grasp_rtv" else True,
        },
        {
            "round": 3,
            "query": "Summarize photosynthesis.",
            "student_rollouts": ["Plants make sugar from light.", "Light becomes sugar."],
            "teacher_rollouts": ["Photosynthesis converts light energy into glucose."],
            "win_text": "Photosynthesis converts light into glucose.",
            "lose_text": "Plants eat sunshine.",
            "critique_comment": "More precise terminology.",
            "rtv_passed": True,
        },
        {
            "round": 4,
            "query": "Explain inertia.",
            "student_rollouts": ["Objects resist velocity changes.", "Motion stays constant."],
            "teacher_rollouts": ["Inertia is resistance to changes in motion."],
            "win_text": "Inertia resists velocity change.",
            "lose_text": "Things keep doing what they do.",
            "critique_comment": "Keep concise.",
            "rtv_passed": False if method == "grasp_rtv" else True,
        },
    ]

    # Reference bs=1 loop
    model_ref.train()
    for p in lora_parameters(model_ref):
        p.grad = None
    scale = 1.0 / len(batch)
    ref_stats = {"loss_distill": 0.0, "loss_kl": 0.0, "loss_anchor": 0.0}
    did_bw_ref = False
    for slot_idx, item in enumerate(batch):
        loss, details = compute_method_sample_loss(
            model_ref,
            tok,
            "qwen2",
            item,
            method=method,
            guideline=guideline,
            device=device,
            beta_kl=0.015,
            confidence_weight=0.85,
            teacher_support_weight=0.7,
            jsd_scale=2.0,
            weighting="uniform",
            weight_seed=42 * 100000 + 5 * 100 + 0 * 10 + slot_idx * 2,
        )
        for k, v in details.items():
            ref_stats[k] = ref_stats.get(k, 0.0) + v * scale
        if loss.requires_grad:
            (loss * scale).backward()
            did_bw_ref = True

    anc_al = align_response(tok, "qwen2", anchor_q, anchor_ans, include_eos=True)
    anc_ids = torch.tensor([anc_al["full_ids"]], dtype=torch.long)
    from pref_sdpo.lora import disable_lora

    with disable_lora(model_ref), torch.no_grad():
        ref_anc = model_ref(anc_ids, use_cache=False).logits[0, anc_al["logit_start"] : anc_al["logit_end"]]
    pol_anc = model_ref(anc_ids, use_cache=False).logits[0, anc_al["logit_start"] : anc_al["logit_end"]]
    ak_ref = topk_kl_anchor(pol_anc, ref_anc, topk=100)
    ref_stats["loss_anchor"] = float(ak_ref.detach())
    (0.03 * ak_ref).backward()

    # Batched step
    cache = AnchorResponseCache(None, backbone="qwen2_7b", model_family="qwen2", max_new_tokens=96)
    cache.responses[anchor_q] = anchor_ans
    model_batched.train()
    for p in lora_parameters(model_batched):
        p.grad = None
    did_bw_bat, _, bat_stats, nan_delta = execute_batched_optimizer_step(
        model_batched,
        tok,
        "qwen2",
        sample_record=batch[0],
        batch=batch,
        method=method,
        current_rubric=guideline,
        confidence_weight=0.85,
        device=device,
        seed=42,
        round_idx=5,
        attempt=0,
        actual_steps=10,
        effective_lr=5e-5,
        beta_kl=0.015,
        beta_anc=0.03,
        teacher_support_weight=0.7,
        jsd_scale=2.0,
        weighting="uniform",
        anchor_pool=[anchor_q],
        anchor_cache=cache,
        rng=random.Random(42),
        max_tokens_per_microbatch=microbatch_tokens,
    )
    assert did_bw_bat == did_bw_ref and nan_delta == 0
    for k in ("loss_kl", "loss_anchor"):
        assert abs(bat_stats[k] - ref_stats[k]) < 1e-5, f"{method} {k}: {bat_stats[k]} vs {ref_stats[k]}"
    for k in ("loss_distill", "loss_sft", "loss_dpo"):
        if k in ref_stats:
            assert abs(bat_stats[k] - ref_stats[k]) < 1e-5, f"{method} {k}: {bat_stats[k]} vs {ref_stats[k]}"
    for p_r, p_b in zip(lora_parameters(model_ref), lora_parameters(model_batched)):
        assert p_r.grad is not None and p_b.grad is not None
        g_diff = (p_r.grad - p_b.grad).abs().max().item()
        assert g_diff < 1e-5, f"{method} grad diff={g_diff}"


def test_anchor_cache_warm_and_persist(tmp_path):
    torch.manual_seed(3)
    model = _TinyCausalLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj",))
    tok = _MockTokenizer()
    cache_file = tmp_path / "anchor.jsonl"
    c1 = AnchorResponseCache(cache_file, backbone="qwen2_7b", model_family="qwen2", max_new_tokens=6)
    added = c1.warm_queries(model, tok, ["Q1", "Q2", "Q1"], device=torch.device("cpu"), batch_size=2)
    assert added == 2 and cache_file.is_file()
    c2 = AnchorResponseCache(cache_file, backbone="qwen2_7b", model_family="qwen2", max_new_tokens=6)
    assert c2.warm_queries(model, tok, ["Q1", "Q2"], device=torch.device("cpu"), batch_size=2) == 0
    assert c2.get_aligned("Q1", tok) is not None


def test_resident_engine_multimethod_async_pause_and_resume(tmp_path, monkeypatch):
    # Prevent DistillabilityCompiler from running heavy probe generations on tiny mock
    monkeypatch.setattr(
        DistillabilityCompiler,
        "compile",
        lambda self, *a, **k: SimpleNamespace(
            rubric_text="- Be concise and clear.",
            confidence_weight=0.9,
            distillability_score=0.8,
            m_adv=0.2,
            m_ent=0.1,
            m_ctrl=0.9,
            c_sem_min=0.9,
            did_rewrite=False,
            used_fallback=False,
            passed_gates=True,
            failed_gates=[],
        ),
    )
    monkeypatch.setattr("pref_sdpo.resident_engine.load_anchor_pool", lambda **k: ["Anchor Q1", "Anchor Q2"])
    monkeypatch.setattr(
        "pref_sdpo.resident_engine.load_helpsteer2_split",
        lambda ds, seed, num_train=100: {
            "attribute": ds[4:],
            "train": [{"id": i, "query": f"Train Q{i} {ds}", "attribute": ds[4:]} for i in range(6)],
            "test": [{"id": i, "query": f"Test Q{i} {ds}", "attribute": ds[4:]} for i in range(4)],
        },
    )

    model = _TinyCausalLM()
    inject_lora(model, r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj", "down_proj"))
    tok = _MockTokenizer()

    # 1) Test PAUSE (75) drill and --resume across 2 streams concurrently
    monkeypatch.setenv("PREF_GUARD_DIR", str(tmp_path / "guard"))
    fake_embedder = SimpleNamespace(encode=lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts])
    drill_dir = tmp_path / "drill_unit"
    drill_spec = UnitSpec(
        backbone="qwen2_7b",
        dataset="hs2_creative",
        method="pref_sdpo",
        seed=42,
        max_rounds=4,
        max_new_tokens=6,
        offline_mock_sim=True,
        output_dir=str(drill_dir),
        pilot_drill_round=2,
        simulated_api_delay_sec=0.05,
    )
    cfg = EngineConfig(
        backbone="qwen2_7b",
        device="cpu",
        num_slots=4,
        anchor_cache_dir=str(tmp_path / "acache"),
        anchor_warm_count=2,
        eval_mode="none",
        resume=True,
    )
    with pytest.raises(SystemExit) as exc:
        run_resident_queue(
            [drill_spec],
            cfg,
            shared_model=(tok, model, "qwen2"),
            shared_embedder=fake_embedder,
            anchor_pool_override=["Anchor Q1"],
        )
    assert exc.value.code == 75
    assert json.loads((drill_dir / "checkpoints/resume_state.json").read_text())["last_completed_round"] == 2

    drill_spec.pilot_drill_round = 0
    res_drill = run_resident_queue(
        [drill_spec],
        cfg,
        shared_model=(tok, model, "qwen2"),
        shared_embedder=fake_embedder,
        anchor_pool_override=["Anchor Q1"],
    )
    assert res_drill[drill_spec.unit_id]["rounds_completed"] == 4
    rows = [json.loads(ln) for ln in (drill_dir / "interactions.jsonl").read_text().splitlines() if ln.strip()]
    assert [r["round"] for r in rows] == [1, 2, 3, 4]

    # 2) Test all 6 Table-1 methods + async API overlap across 4 slots
    out_root = tmp_path / "all_methods"
    specs = []
    for ds in ("hs2_creative", "hs2_concise"):
        pref_dir = out_root / ds / "pref_sdpo" / "seed_42"
        pref_uid = f"qwen2_7b/{ds}/-/pref_sdpo/seed_42"
        specs.append(UnitSpec(
            backbone="qwen2_7b", dataset=ds, method="base", seed=42, max_rounds=0, max_new_tokens=6,
            offline_mock_sim=True, output_dir=str(out_root / ds / "base" / "seed_42"),
        ))
        specs.append(UnitSpec(
            backbone="qwen2_7b", dataset=ds, method="pref_sdpo", seed=42, max_rounds=3, max_new_tokens=6,
            steps_per_round=1, offline_mock_sim=True, output_dir=str(pref_dir), simulated_api_delay_sec=0.2,
        ))
        specs.append(UnitSpec(
            backbone="qwen2_7b", dataset=ds, method="online_icl", seed=42, max_rounds=3, max_new_tokens=6,
            offline_mock_sim=True, reuse_profile_from=str(pref_dir), needs=(pref_uid,),
            output_dir=str(out_root / ds / "online_icl" / "seed_42"),
        ))
        specs.append(UnitSpec(
            backbone="qwen2_7b", dataset=ds, method="teacher_sft", seed=42, max_rounds=3, max_new_tokens=6,
            steps_per_round=1, offline_mock_sim=True, reuse_profile_from=str(pref_dir), needs=(pref_uid,),
            output_dir=str(out_root / ds / "teacher_sft" / "seed_42"),
        ))
        for m in ("online_dpo", "grasp_rtv"):
            specs.append(UnitSpec(
                backbone="qwen2_7b", dataset=ds, method=m, seed=42, max_rounds=3, max_new_tokens=6,
                steps_per_round=1, offline_mock_sim=True, output_dir=str(out_root / ds / m / "seed_42"),
                simulated_api_delay_sec=0.2,
            ))

    from pref_sdpo import resident_engine as re_mod

    orig_api = re_mod._run_api_request
    api_lock = threading.Lock()
    api_stats = {"in_flight": 0, "max_in_flight": 0, "total_api_calls": 0}

    def _tracked_api(ctx):
        with api_lock:
            api_stats["in_flight"] += 1
            api_stats["total_api_calls"] += 1
            api_stats["max_in_flight"] = max(api_stats["max_in_flight"], api_stats["in_flight"])
        try:
            return orig_api(ctx)
        finally:
            with api_lock:
                api_stats["in_flight"] -= 1

    monkeypatch.setattr(re_mod, "_run_api_request", _tracked_api)
    res = run_resident_queue(
        specs,
        cfg,
        shared_model=(tok, model, "qwen2"),
        shared_embedder=fake_embedder,
        anchor_pool_override=["Anchor Q1"],
    )
    assert len(res) == 12
    assert api_stats["total_api_calls"] == 18
    assert api_stats["max_in_flight"] >= 2
    for u in specs:
        assert res[u.unit_id]["rounds_completed"] == (0 if u.method == "base" else 3)
        assert res[u.unit_id].get("nan_count", 0) == 0


def test_m0g_guard_compliance_and_rejections(tmp_path, monkeypatch):
    from pref_sdpo import batched_ops, resident_engine

    # 1) Unsupervised CUDA rejection before loading
    monkeypatch.delenv("PREF_GUARD_DIR", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="supervised"):
        batched_ops.batched_forward_response_logits(
            None, [], pad_id=0, device=torch.device("cuda:0")
        )
    with pytest.raises(RuntimeError, match="supervised"):
        resident_engine.run_resident_queue(
            [], EngineConfig(device="cuda:0")
        )

    # 2) Workload launch restrictions for M0g profiles
    guard.validate_launch("m0g_hs2_pilot", [sys.executable, "-B", "-m", "pref_sdpo.m0g_qual", "execute", "--workload", "qwen2_hs2"])
    guard.validate_launch("m0g_prelude_pilot", [sys.executable, "-B", "-m", "pref_sdpo.m0g_qual", "execute", "--workload", "qwen2_prelude"])
    with pytest.raises(RuntimeError):
        guard.validate_launch("m0g_hs2_pilot", [sys.executable, "-B", "-m", "pref_sdpo.m0g_qual", "execute", "--workload", "qwen2_prelude"])
    with pytest.raises(RuntimeError):
        guard.validate_launch("m0g_prelude_pilot", [sys.executable, "-B", "-m", "pref_sdpo.resident_engine"])

    # 3) M0g qualification profiles reject API usage & >1h walltime
    monkeypatch.setattr(gpu_submit, "assert_compliant", lambda: None)
    for prof, wl in (("m0g_hs2_pilot", "qwen2_hs2"), ("m0g_prelude_pilot", "qwen2_prelude")):
        with pytest.raises(ValueError, match="offline"):
            gpu_submit.submit_job("bad", [sys.executable, "-B", "-m", "pref_sdpo.m0g_qual", "execute", "--workload", wl],
                                  profile=prof, walltime="01:00:00", output="log", api=True)
        with pytest.raises(ValueError, match="offline"):
            gpu_submit.submit_job("bad", [sys.executable, "-B", "-m", "pref_sdpo.m0g_qual", "execute", "--workload", wl],
                                  profile=prof, walltime="01:00:01", output="log", api=False)


def test_gpu_guard_read_retries_transient_rename_race(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    target.write_text('{"valid": true, "utilization_pct": 80}', encoding="utf-8")
    orig_read_text = Path.read_text
    attempts = {"count": 0}

    def flaky_read_text(self, *args, **kwargs):
        if self == target and attempts["count"] < 2:
            attempts["count"] += 1
            raise FileNotFoundError("simulated atomic replace race")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read_text)
    monkeypatch.setattr(guard.time, "sleep", lambda _sec: None)
    data = guard.read(target)
    assert data == {"valid": True, "utilization_pct": 80}
    assert attempts["count"] == 2
    with pytest.raises(FileNotFoundError):
        guard.read(tmp_path / "never_existed.json")
