from pref_sdpo import m1g


class _DummyTok:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))


def test_audit_d0_eos(tmp_path):
    d0 = tmp_path / "d0"
    for ds in m1g.STREAMS:
        for sd in m1g.SEEDS:
            folder = d0 / ds / "pref_sdpo" / f"seed_{sd}"
            folder.mkdir(parents=True, exist_ok=True)
            long_resp = " ".join(["w"] * 256)
            short_resp = "ok."
            row = {
                "teacher_rollouts": [long_resp if "creative" in ds else short_resp],
                "student_rollouts": [short_resp],
                "active_rubric": "Be concise and clear." if "concise" in ds else "Be creative.",
            }
            (folder / "interactions.jsonl").write_text(m1g.json.dumps(row) + "\n" if hasattr(m1g, "json") else __import__("json").dumps(row) + "\n")

    out = m1g.audit_d0_eos(d0_root=d0, e_root=tmp_path / "no_e", tokenizer=_DummyTok(), output_path=tmp_path / "out.json")
    assert out["total_interactions"] == 12
    assert out["total_tea_ge256_count"] == 6
    assert out["streams"]["hs2_concise"]["rubric_concise_keyword_pct"] == 100.0
    # Fixed post-M1g: batched_ops.py uses resolve_include_eos() to mask pseudo-EOS on truncated rollouts
    assert out["code_audit"]["batched_ops_unconditional_include_eos_true"] is False
