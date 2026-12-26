"""Unit tests for teacher_only_jsd, gkd_style, and MIRROR baselines."""

from __future__ import annotations

import torch
import torch.nn as nn

from pref_sdpo.baselines import (
    ALL_METHODS,
    MIRROR_REF_HEAD,
    MIRROR_REF_HINT,
    TABLE1_METHODS,
    build_mirror_teacher_user,
    compute_method_sample_loss,
)
from pref_sdpo.batched_ops import _build_slot_spec, _compute_slot_loss_from_logits
from pref_sdpo.lora import LoRALinear, disable_lora


class _ToyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok):
        if tok == "<|im_end|>":
            return self.eos_token_id
        return self.pad_token_id

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        txt = "".join(f"{m['role']}:{m['content']}$" for m in messages)
        if add_generation_prompt:
            txt += "assistant:"
        return txt

    def encode(self, text, add_special_tokens=False):
        return [2 if ch == "$" else (3 + (ord(ch) % 25)) for ch in text]

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = LoRALinear(nn.Linear(dim, vocab, bias=False), r=2, alpha=4.0, dropout=0.0)
        with torch.no_grad():
            self.head.lora_A.normal_(0.0, 0.5)
            self.head.lora_B.normal_(0.0, 0.5)
        self.config = type("Cfg", (), {"eos_token_id": 2})()

    def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
        h = self.emb(input_ids)
        # Simple causal prefix mixing so logits depend on the prompt context
        pos = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        h = h + 0.5 * (h.cumsum(dim=1) / pos)
        return type("Out", (), {"logits": self.head(h)})()


def _sample():
    return {
        "round": 1,
        "query": "hi",
        "student_rollouts": ["ab"],
        "teacher_rollouts": ["cd"],
        "pos_text": "ef",
    }


def test_method_registration():
    for m in ("teacher_only_jsd", "gkd_style", "mirror"):
        assert m in ALL_METHODS
        assert m in TABLE1_METHODS


def test_mirror_prompt_wrapper():
    prompt = build_mirror_teacher_user("Q:", "ref ans")
    assert prompt == f"Q:{MIRROR_REF_HEAD}ref ans{MIRROR_REF_HINT}"
    assert build_mirror_teacher_user("Q:", "") == "Q:"


def test_new_baselines_loss_and_grads():
    torch.manual_seed(0)
    tok = _ToyTokenizer()
    model = _ToyLM()
    dev = torch.device("cpu")
    sample = _sample()

    for m in ("teacher_only_jsd", "gkd_style", "mirror"):
        model.zero_grad()
        loss, info = compute_method_sample_loss(
            model,
            tok,
            "qwen2",
            sample,
            method=m,
            guideline="be concise",
            device=dev,
            topk=8,
            beta_kl=0.015,
            confidence_weight=0.5,
            jsd_scale=2.0,
        )
        assert torch.isfinite(loss)
        assert loss.item() > 0.0
        assert "loss_distill" in info and "loss_kl" in info
        loss.backward()
        assert model.head.lora_B.grad is not None
        assert float(model.head.lora_B.grad.abs().sum()) > 0.0

    # MIRROR has no task KL penalty
    assert info["loss_kl"] == 0.0


def test_mirror_uses_frozen_base_teacher():
    from pref_sdpo.baselines import _response_logits
    from pref_sdpo.losses import distillation_jsd
    from pref_sdpo.templates import align_response

    torch.manual_seed(1)
    tok = _ToyTokenizer()
    model = _ToyLM()
    dev = torch.device("cpu")
    sample = _sample()

    # Official MIRROR main-table setting (Appendix A.4 / Table 12): frozen initial base teacher pi_theta0
    # (LoRA disabled), evaluated against the active LoRA student policy logits.
    t_prompt = build_mirror_teacher_user(sample["query"], sample["pos_text"])
    s_al = align_response(tok, "qwen2", sample["query"], sample["student_rollouts"][0], include_eos=True)
    t_al = align_response(tok, "qwen2", t_prompt, sample["student_rollouts"][0], include_eos=True)
    with torch.no_grad():
        loss_mirror, _ = compute_method_sample_loss(
            model, tok, "qwen2", sample, method="mirror", guideline="g", device=dev, topk=8
        )
        with disable_lora(model):
            frozen_tea_l = _response_logits(model, t_al, dev)
        active_pol_l = _response_logits(model, s_al, dev)
        expected = distillation_jsd(active_pol_l, frozen_tea_l, frozen_tea_l, topk=8, weighting="uniform", seed=0)
        # Contrast with shared-parameter sg[pi_theta] teacher (LoRA active) — must NOT equal it!
        active_tea_l = _response_logits(model, t_al, dev)
        shared_loss = distillation_jsd(active_pol_l, active_tea_l, active_tea_l, topk=8, weighting="uniform", seed=0)
    assert abs(loss_mirror.item() - expected.item()) < 1e-6
    assert abs(loss_mirror.item() - shared_loss.item()) > 1e-6


def test_batched_slot_spec_matches_baselines():
    tok = _ToyTokenizer()
    sample = _sample()

    spec_t = _build_slot_spec(
        sample, method="teacher_only_jsd", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_t["active"] and spec_t["kind"] == "teacher_only_jsd"
    assert spec_t["confidence"] == 0.6
    assert len(spec_t["pol_als"]) == 1 and len(spec_t["tea_als"]) == 1

    spec_g = _build_slot_spec(
        sample, method="gkd_style", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_g["active"] and spec_g["kind"] == "gkd_style"
    assert "confidence" not in spec_g

    spec_m = _build_slot_spec(
        sample, method="mirror", guideline="g", confidence=0.6,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec_m["active"] and spec_m["kind"] == "mirror"
    assert spec_m["self_teacher"] is False
    assert spec_m["ref_als"] == []

    # Verify slot loss math runs cleanly
    p = torch.randn(4, 16, requires_grad=True)
    t = torch.randn(4, 16)
    r = torch.randn(4, 16)
    for spec, refs in ((spec_t, [r]), (spec_g, [r]), (spec_m, [])):
        loss, info = _compute_slot_loss_from_logits(
            spec, [p], refs, [t],
            topk=8, beta_kl=0.015, beta_dpo=2.0,
            teacher_support_weight=0.5, jsd_scale=2.0,
            weighting="uniform", diagnostics=None,
        )
        assert torch.isfinite(loss)
        if spec["kind"] == "mirror":
            assert info["loss_kl"] == 0.0


def test_pseudo_eos_masking_on_truncated_rollouts():
    tok = _ToyTokenizer()
    eos_id = tok.eos_token_id

    # 1) Explicit eos_hits=False masks synthetic EOS across batched_ops & baselines
    trunc_sample = {
        "round": 1,
        "query": "hi",
        "student_rollouts": ["abcd"],
        "student_eos_hits": [False],
        "teacher_rollouts": ["efgh"],
        "teacher_eos_hits": [False],
        "pos_text": "ijkl",
    }
    spec_e = _build_slot_spec(
        trunc_sample, method="pref_sdpo", guideline="g", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=7,
    )
    assert all(eos_id not in al["response_ids"] for al in spec_e["pol_als"])
    assert len(spec_e["pol_als"][0]["response_ids"]) == 4

    spec_sft = _build_slot_spec(
        trunc_sample, method="teacher_sft", guideline="g", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=7,
    )
    assert eos_id not in spec_sft["al"]["response_ids"]

    spec_m = _build_slot_spec(
        trunc_sample, method="mirror", guideline="g", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=7,
    )
    assert eos_id not in spec_m["pol_als"][0]["response_ids"]

    # 2) Natural EOS (eos_hits=True) preserves trailing EOS token
    nat_sample = dict(trunc_sample, student_eos_hits=[True], teacher_eos_hits=[True])
    spec_nat = _build_slot_spec(
        nat_sample, method="pref_sdpo", guideline="g", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=7,
    )
    assert all(al["response_ids"][-1] == eos_id for al in spec_nat["pol_als"])

    # 3) Fallback without eos_hits uses max_new_tokens cap
    no_hits = {
        "round": 2,
        "query": "hi",
        "student_rollouts": ["abcd"],
        "teacher_rollouts": ["ef"],
    }
    spec_fb = _build_slot_spec(
        no_hits, method="pref_sdpo", guideline="g", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=7, max_new_tokens=4,
    )
    # student len 4 >= 4 -> truncated (no EOS); teacher len 2 < 4 -> natural (keep EOS)
    assert eos_id not in spec_fb["pol_als"][0]["response_ids"]
    assert spec_fb["pol_als"][1]["response_ids"][-1] == eos_id

    # 4) compute_method_sample_loss respects max_new_tokens / eos_hits cleanly
    model = _ToyLM()
    loss, _ = compute_method_sample_loss(
        model, tok, "qwen2", trunc_sample, method="pref_sdpo",
        guideline="g", device=torch.device("cpu"), topk=8,
    )
    assert torch.isfinite(loss)


def test_build_unit_specs_m2a_frozen_e_and_reuse_wiring(tmp_path):
    from pref_sdpo.baselines import PAPER_TABLE1_METHODS
    from pref_sdpo.resident_engine import _expand_methods, build_unit_specs

    paper = _expand_methods("paper_table1")
    assert tuple(paper) == PAPER_TABLE1_METHODS
    assert len(paper) == 5
    assert set(paper) == {"base", "teacher_sft", "grasp_rtv", "mirror", "pref_sdpo"}

    zp = _expand_methods("zero_prompt_table1")
    assert len(zp) == 8
    assert "online_icl" not in zp

    specs = build_unit_specs(
        backbone="qwen2_7b",
        datasets=["hs2_concise", "prelude_summ", "prelude_email"],
        methods=list(TABLE1_METHODS),
        seeds=[42],
        output_root=tmp_path / "m2_main" / "qwen2_7b",
    )
    by_key = {(s.dataset, s.user_id, s.method): s for s in specs}

    # Check frozen E defaults, extra R5 save round, and max_new_tokens per dataset
    hs2_e = by_key[("hs2_concise", None, "pref_sdpo")]
    assert hs2_e.protocol == "v4"
    assert hs2_e.replay_mode == "historical_aligned"
    assert hs2_e.teacher_support_weight == 0.5
    assert hs2_e.task_kl_scope == "teacher_only"
    assert hs2_e.max_new_tokens == 256
    assert 5 in hs2_e.extra_save_rounds and 25 in hs2_e.extra_save_rounds
    assert hs2_e.reuse_profile_from is None

    summ_e = next(s for s in specs if s.dataset == "prelude_summ" and s.method == "pref_sdpo")
    email_e = next(s for s in specs if s.dataset == "prelude_email" and s.method == "pref_sdpo")
    assert summ_e.max_new_tokens == 256 and summ_e.max_rounds == 40
    assert email_e.max_new_tokens == 384 and email_e.max_rounds == 50

    # Controlled reuse methods wire reuse_profile_from and depend on pref_sdpo
    for m in ("online_icl", "teacher_sft", "teacher_only_jsd", "gkd_style"):
        s = by_key[("hs2_concise", None, m)]
        assert s.reuse_profile_from == hs2_e.output_dir
        assert s.needs == ("qwen2_7b/hs2_concise/-/pref_sdpo/seed_42",)

    # Independent online methods (including MIRROR) must NOT reuse pref_sdpo profile
    for m in ("base", "online_dpo", "grasp_rtv", "mirror", "pref_sdpo"):
        s = by_key[("hs2_concise", None, m)]
        assert s.reuse_profile_from is None
        assert s.needs == ()


def test_independent_online_mirror_runs_without_guideline():
    from pref_sdpo.baselines import MIRROR_REVISION_USER_TEMPLATE

    low = MIRROR_REVISION_USER_TEMPLATE.lower()
    assert "concise" not in low and "brief" not in low
    tok = _ToyTokenizer()
    model = _ToyLM()
    sample = _sample()
    spec = _build_slot_spec(
        sample, method="mirror", guideline="", confidence=1.0,
        tokenizer=tok, model_family="qwen2", weight_seed=42,
    )
    assert spec["active"] and spec["kind"] == "mirror" and spec["self_teacher"] is False
    loss, info = compute_method_sample_loss(
        model, tok, "qwen2", sample, method="mirror", guideline="", device=torch.device("cpu"), topk=8
    )
    assert torch.isfinite(loss) and loss.item() > 0.0 and info["loss_kl"] == 0.0


def test_prelude_fixed_test_set_across_training_seeds():
    from pref_sdpo.datasets import load_prelude_split

    root = "/data/zhujiajun/PLLM-TTA/data/prelude"
    for ds in ("prelude_summ", "prelude_email"):
        sp42 = load_prelude_split(ds, 42, data_root=root)
        sp123 = load_prelude_split(ds, 123, data_root=root)
        sp456 = load_prelude_split(ds, 456, data_root=root)
        test_ids_42 = [(x["user_id"], x["id"]) for x in sp42["test"]]
        test_ids_123 = [(x["user_id"], x["id"]) for x in sp123["test"]]
        test_ids_456 = [(x["user_id"], x["id"]) for x in sp456["test"]]
        assert test_ids_42 == test_ids_123 == test_ids_456
        # No training item from ANY seed may appear in the fixed test set
        fixed_test = set(test_ids_42)
        for sp in (sp42, sp123, sp456):
            train_ids = {(x["user_id"], x["id"]) for x in sp["train"]}
            assert not (train_ids & fixed_test)
        # Training sequences still vary across seeds
        assert [(x["user_id"], x["id"]) for x in sp42["train"]] != [(x["user_id"], x["id"]) for x in sp123["train"]]


def test_eval_tag_isolation_and_ttft_latency_metrics(tmp_path):
    from pref_sdpo.eval_main import resolve_eval_dir

    d0 = resolve_eval_dir(tmp_path, None)
    d512 = resolve_eval_dir(tmp_path, "budget_512")
    assert d0 == tmp_path
    assert d512 == tmp_path / "eval_budget_512" and d512.is_dir()


def test_summarize_table1_five_methods_clustered_bootstrap_and_holm(tmp_path):
    import json
    from pref_sdpo.eval_main import merge_pointwise_scores
    from pref_sdpo.summarize_table1 import (
        apply_holm_bonferroni,
        prelude_two_stage_bootstrap_ci,
        summarize_directory,
    )

    # Verify Holm-Bonferroni ordering and monotonicity
    adj = apply_holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06

    # Verify true two-stage PRELUDE bootstrap (user -> doc) + per-user doc CIs
    p_res = prelude_two_stage_bootstrap_ci(
        {"u1": [-5.0, -4.0, -6.0, -5.5], "u2": [-3.0, -3.5, -2.5, -4.0], "u3": [-4.5, -5.0, -4.0, -4.2]},
        num_boot=500,
        seed=42,
    )
    assert p_res["n_users"] == 3 and p_res["n_units"] == 12
    assert set(p_res["per_user"]) == {"u1", "u2", "u3"}
    assert p_res["significant"] is True

    # Write 3-seed per-item ArmoRM scores (initially WITHOUT per-item JSR)
    for s in (42, 123, 456):
        for m, base_v, jsr_v in (
            ("pref_sdpo", 74.0, 38.0),
            ("teacher_sft", 68.0, 30.0),
            ("online_dpo", 65.0, 26.0),
            ("online_icl", 75.0, 39.0),
        ):
            for ds in ("hs2_formal_concise", "hs2_creative_concise"):
                d = tmp_path / ds / m / f"seed_{s}"
                d.mkdir(parents=True, exist_ok=True)
                items = [
                    {"id": f"q{i}", "armorm_if_100": base_v + (i % 5) * 0.5 + (0.2 if s == 123 else 0.0)}
                    for i in range(20)
                ]
                (d / "eval_item_scores.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8"
                )
                (d / "eval_summary.json").write_text(
                    json.dumps(
                        {
                            "backbone": "qwen2_7b",
                            "dataset": ds,
                            "method": m,
                            "seed": s,
                            "metrics": {"armorm_if_100": base_v + 1.0, "jsr_ge4": jsr_v},
                        }
                    ),
                    encoding="utf-8",
                )
        d512 = tmp_path / "hs2_formal_concise" / "pref_sdpo" / f"seed_{s}" / "eval_budget_512"
        d512.mkdir(parents=True, exist_ok=True)
        (d512 / "eval_summary.json").write_text(
            json.dumps({"backbone": "qwen2_7b", "dataset": "hs2_formal_concise", "method": "pref_sdpo", "seed": s, "metrics": {"armorm_if_100": 99.0}}),
            encoding="utf-8",
        )
        d_orc = tmp_path / "hs2_formal_concise" / "oracle_icl" / f"seed_{s}"
        d_orc.mkdir(parents=True, exist_ok=True)
        (d_orc / "eval_summary.json").write_text(
            json.dumps({"backbone": "qwen2_7b", "dataset": "hs2_formal_concise", "method": "pref_sdpo", "seed": s, "privileged_oracle": True, "metrics": {"armorm_if_100": 99.9}}),
            encoding="utf-8",
        )

    out = tmp_path / "out"
    payload = summarize_directory(tmp_path, out, expected_hs2_items=20)

    # 1) HS2 2D IF clusters strictly by unique question ID (20, NOT 40!)
    sig = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_teacher_sft::hs2_2d_conf"]
    assert sig["level"] == "question_clustered"
    assert sig["n_units"] == 20
    assert sig["holm_family"] == "table1_primary"
    assert sig["significant"] is True
    assert sig["significant_holm"] is True and sig["p_holm"] < 0.05

    # 2) Appendix/non-Table1 baselines do NOT pollute the Table 1 Holm family
    sig_dpo = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_online_dpo::hs2_2d_conf"]
    assert sig_dpo["holm_family"] == "non_table1_exploratory"
    assert sig_dpo["p_holm"] is None

    # 3) Missing per-item JSR MUST NOT fall back to 3-seed significance
    sig_jsr_missing = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_teacher_sft::hs2_2d_jsr"]
    assert sig_jsr_missing["level"] == "insufficient_item_scores"
    assert sig_jsr_missing["significant"] is None and sig_jsr_missing["p_value"] is None

    # 4) After merging per-item Pointwise rows via merge_pointwise_scores, 2D JSR gets question-level clustering (20)
    for s in (42, 123, 456):
        for ds in ("hs2_formal_concise", "hs2_creative_concise"):
            merge_pointwise_scores(
                tmp_path / ds / "pref_sdpo" / f"seed_{s}",
                [{"id": f"q{i}", "style": 4, "brevity": 4 if i < 16 else 3, "quality": 4, "overall": 4} for i in range(20)],
            )
            merge_pointwise_scores(
                tmp_path / ds / "teacher_sft" / f"seed_{s}",
                [{"id": f"q{i}", "style": 4 if i < 6 else 3, "brevity": 4 if i < 6 else 3, "quality": 3, "overall": 3} for i in range(20)],
            )
    payload2 = summarize_directory(tmp_path, out, expected_hs2_items=20)
    sig_jsr = payload2["significance_tests"]["qwen2_7b::pref_sdpo_vs_teacher_sft::hs2_2d_jsr"]
    assert sig_jsr["level"] == "question_clustered"
    assert sig_jsr["n_units"] == 20
    assert sig_jsr["significant_holm"] is True

    tex = (out / "table1.tex").read_text(encoding="utf-8")
    md = (out / "table1.md").read_text(encoding="utf-8")
    assert "JSR" in tex
    assert "pref\\_sdpo" in tex and "teacher\\_sft$^\\dagger$" in tex
    assert "online\\_icl" not in tex and "online\\_dpo" not in tex
    assert "Appendix / Ablation Zero-Prompt Methods" in md
    assert "Privileged Self-Teacher Reference" in md


def test_anchor_rng_does_not_shift_replay_rng(monkeypatch, tmp_path):
    """Turning off Anchor KL (beta_anc=0) must never shift the replay RNG state."""
    import random
    import pref_sdpo.batched_ops as bops

    monkeypatch.setattr(bops, "require_gpu_guard", lambda *a, **kw: None)
    tok = _ToyTokenizer()
    model = _ToyLM()
    anchor_pool = [f"Anchor query {i}" for i in range(6)]
    cache = bops.AnchorResponseCache(
        tmp_path / "anchor_cache.jsonl", backbone="qwen2_7b", model_family="qwen2"
    )
    for q in anchor_pool:
        cache.responses[q] = "Anchor answer."

    rec = _sample()
    rec["active_rubric"] = "Be formal and concise."
    rec["confidence_weight"] = 1.0

    replay_rng_on = random.Random(42)
    anchor_rng_on = random.Random(42 + 10007)
    ok_on, _, stats_on, _ = bops.execute_batched_optimizer_step(
        model,
        tok,
        "qwen2",
        sample_record=rec,
        batch=[rec],
        method="pref_sdpo",
        current_rubric="Be formal and concise.",
        confidence_weight=1.0,
        device=torch.device("cpu"),
        seed=42,
        round_idx=1,
        attempt=0,
        actual_steps=0,
        effective_lr=1e-4,
        beta_anc=0.03,
        topk=8,
        teacher_support_weight=0.5,
        task_kl_scope="teacher_only",
        anchor_pool=anchor_pool,
        anchor_cache=cache,
        rng=replay_rng_on,
        anchor_rng=anchor_rng_on,
    )
    assert ok_on is True and stats_on["loss_anchor"] >= 0.0

    replay_rng_off = random.Random(42)
    anchor_rng_off = random.Random(42 + 10007)
    ok_off, _, stats_off, _ = bops.execute_batched_optimizer_step(
        model,
        tok,
        "qwen2",
        sample_record=rec,
        batch=[rec],
        method="pref_sdpo",
        current_rubric="Be formal and concise.",
        confidence_weight=1.0,
        device=torch.device("cpu"),
        seed=42,
        round_idx=1,
        attempt=0,
        actual_steps=0,
        effective_lr=1e-4,
        beta_anc=0.0,
        topk=8,
        teacher_support_weight=0.5,
        task_kl_scope="teacher_only",
        anchor_pool=anchor_pool,
        anchor_cache=cache,
        rng=replay_rng_off,
        anchor_rng=anchor_rng_off,
    )
    assert ok_off is True and stats_off["loss_anchor"] == 0.0
    assert replay_rng_on.getstate() == replay_rng_off.getstate()
    assert anchor_rng_on.getstate() != anchor_rng_off.getstate()


def test_merge_pointwise_scores_matches_m1g_and_validates_ids(tmp_path):
    """JSR>=4 must require quality>=4 & style>=4 & brevity>=4; JSR(4,3) requires style>=4 & brevity>=3."""
    import json
    import pytest
    from pref_sdpo.eval_main import merge_pointwise_scores

    eval_dir = tmp_path / "run"
    eval_dir.mkdir()
    (eval_dir / "eval_item_scores.jsonl").write_text(
        "\n".join(json.dumps({"id": f"q{i}", "armorm_if_100": 70.0}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    (eval_dir / "eval_summary.json").write_text(
        json.dumps({"metrics": {"armorm_if_100": 70.0}}),
        encoding="utf-8",
    )

    rows = [
        {"id": "q0", "quality": 4, "style": 4, "brevity": 4, "overall": 4},  # jsr4=100, jsr43=100
        {"id": "q1", "quality": 2, "style": 4, "brevity": 4, "overall": 3},  # jsr4=0 (!), jsr43=100
        {"id": "q2", "quality": 4, "style": 3, "brevity": 4, "overall": 3},  # jsr4=0, jsr43=0 (!)
        {"id": "q3", "quality": 4, "style": 4, "brevity": 3, "overall": 4},  # jsr4=0, jsr43=100
    ]
    summ = merge_pointwise_scores(eval_dir, rows)
    assert summ["metrics"]["jsr_ge4"] == pytest.approx(25.0)
    assert summ["metrics"]["jsr_4_3"] == pytest.approx(75.0)

    # Duplicate ID rejected
    with pytest.raises(ValueError, match="Duplicate Pointwise IDs"):
        merge_pointwise_scores(eval_dir, [rows[0], rows[0], rows[1], rows[2]])

    # Missing/extra ID rejected
    with pytest.raises(ValueError, match="Pointwise ID mismatch"):
        merge_pointwise_scores(eval_dir, rows[:3])
    with pytest.raises(ValueError, match="Pointwise ID mismatch"):
        merge_pointwise_scores(eval_dir, rows + [{"id": "q_extra", "quality": 4, "style": 4, "brevity": 4}])

    # Inconsistent precomputed jsr_ge4 / jsr_4_3 rejected
    bad_jsr4 = [dict(r) for r in rows]
    bad_jsr4[1]["jsr_ge4"] = 100.0
    with pytest.raises(ValueError, match="Inconsistent precomputed jsr_ge4"):
        merge_pointwise_scores(eval_dir, bad_jsr4)
    bad_jsr43 = [dict(r) for r in rows]
    bad_jsr43[2]["jsr_4_3"] = 100.0
    with pytest.raises(ValueError, match="Inconsistent precomputed jsr_4_3"):
        merge_pointwise_scores(eval_dir, bad_jsr43)


def test_summarize_table1_rejects_partial_item_scores_for_significance(tmp_path):
    """If only 2/447 questions have per-item JSR (e.g., interrupted judge), formal significance must be suppressed."""
    import json
    from pref_sdpo.summarize_table1 import summarize_directory

    for s in (42, 123, 456):
        for m, jsr_val in (("pref_sdpo", 100.0), ("teacher_sft", 0.0)):
            for ds in ("hs2_formal_concise", "hs2_creative_concise"):
                d = tmp_path / ds / m / f"seed_{s}"
                d.mkdir(parents=True, exist_ok=True)
                items = []
                for i in range(447):
                    rec = {"id": f"q{i}", "armorm_if_100": 80.0 if m == "pref_sdpo" else 60.0}
                    if i < 2:
                        rec["jsr_ge4"] = jsr_val
                    items.append(rec)
                (d / "eval_item_scores.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8"
                )
                (d / "eval_summary.json").write_text(
                    json.dumps(
                        {
                            "backbone": "qwen2_7b",
                            "dataset": ds,
                            "method": m,
                            "seed": s,
                            "metrics": {"armorm_if_100": 80.0 if m == "pref_sdpo" else 60.0, "jsr_ge4": jsr_val},
                        }
                    ),
                    encoding="utf-8",
                )

    payload = summarize_directory(tmp_path, tmp_path / "out")
    # Complete ArmoRM IF -> valid significance over 447 unique questions
    sig_if = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_teacher_sft::hs2_2d_conf"]
    assert sig_if["level"] == "question_clustered"
    assert sig_if["n_units"] == 447
    assert sig_if["significant_holm"] is True

    # Partial JSR (only 2/447) -> MUST NOT report significance!
    sig_jsr = payload["significance_tests"]["qwen2_7b::pref_sdpo_vs_teacher_sft::hs2_2d_jsr"]
    assert sig_jsr["level"] == "incomplete_item_scores"
    assert sig_jsr["significant"] is None
    assert sig_jsr["p_value"] is None
    assert sig_jsr["ci_95"] is None
    assert sig_jsr["significant_holm"] is None


def test_prelude_macro_task_bootstrap_uses_equal_task_weights():
    """Combined PRELUDE Acc bootstrap must weight Summ (5 users) and Email (4 users) equally (0.5/0.5), NOT 5/9 vs 4/9."""
    import pytest
    from pref_sdpo.summarize_table1 import prelude_macro_task_bootstrap_ci

    ds_diffs = {
        "prelude_summ": {f"s{u}": [100.0] * 40 for u in range(5)},
        "prelude_email": {f"e{u}": [0.0] * 50 for u in range(4)},
    }
    res = prelude_macro_task_bootstrap_ci(ds_diffs, num_boot=500, seed=42)
    assert res["n_tasks"] == 2 and res["n_users"] == 9 and res["n_units"] == 400
    assert res["mean_diff"] == pytest.approx(50.0, abs=1e-6)
    assert res["ci_95"] == [pytest.approx(50.0, abs=1e-6), pytest.approx(50.0, abs=1e-6)]
    assert set(res["per_task"]) == {"prelude_summ", "prelude_email"}
    assert res["per_task"]["prelude_summ"]["mean_diff"] == pytest.approx(100.0, abs=1e-6)
    assert res["per_task"]["prelude_email"]["mean_diff"] == pytest.approx(0.0, abs=1e-6)
