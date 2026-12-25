import pytest
from pref_sdpo import m1f


def test_dev_v2_disjoint_from_train_dev_val(monkeypatch, tmp_path):
    monkeypatch.setattr(
        m1f,
        "load_helpsteer2_split",
        lambda ds, seed, num_train=100: {
            "train": [{"query": f"train_{i}"} for i in range(10)],
            "test": [{"query": f"val_{i}"} for i in range(10)],
        },
    )
    monkeypatch.setattr(m1f, "load_dev", lambda manifest, ds: [{"id": f"train:{i}", "query": f"dev_{i}"} for i in range(10)])
    monkeypatch.setattr(m1f, "OUTPUTS", tmp_path / "no_outputs")

    pool = (
        [{"index": i, "question": f"train_{i}"} for i in range(10)]
        + [{"index": 100 + i, "question": f"val_{i}"} for i in range(10)]
        + [{"index": 200 + i, "question": f"dev_{i}"} for i in range(10)]
        + [{"index": 1000 + i, "question": f"fresh_{i}"} for i in range(420)]
    )
    monkeypatch.setattr(m1f, "read_json", lambda p: pool if "helpsteer2_train" in str(p) else m1f.json.loads(p.read_text()))
    monkeypatch.setattr(m1f, "DEV_V2", tmp_path / "dev_v2.json")

    rows = m1f.build_dev_v2_manifest(tmp_path / "dev_v2.json")
    assert len(rows) == 400
    assert all(r["query"].startswith("fresh_") for r in rows)
    loaded = m1f.load_dev_v2("hs2_creative", path=tmp_path / "dev_v2.json")
    assert len(loaded) == 400 and loaded[0]["attribute"] == "creative"


def test_m1f_layer2_blind_and_gates(monkeypatch, tmp_path):
    monkeypatch.setattr(m1f, "ROOT", tmp_path)
    monkeypatch.setattr(m1f, "LAYER2_OUT", tmp_path / "layer2")

    runs = tmp_path / "runs"
    for arm, (arm_dir, _) in m1f.ARM_DIRS.items():
        if arm == "I":
            continue
        for ds in ("hs2_creative_concise", "hs2_formal_concise"):
            for sd in m1f.SEEDS:
                d = runs / arm_dir / ds / str(sd)
                d.mkdir(parents=True, exist_ok=True)
                rows = [{"id": f"train:{i}", "query": f"q{i}", "response": f"{arm}_resp_{i}", "eos_stopped": True} for i in range(30)]
                with (d / "eval_generations.jsonl").open("w") as f:
                    for r in rows:
                        f.write(m1f.json.dumps(r) + "\n")

    monkeypatch.setattr(m1f, "_unit_dir", lambda arm, ds, sd: runs / m1f.ARM_DIRS[arm][0] / ds / str(sd))

    def fake_caller(prompt, tag, body, validator, seed):
        if "pw_full" in tag:
            is_h = body["response"].startswith("H_")
            v = 4 if is_h else 3
            return validator({"quality": v, "style": v, "brevity": v, "overall": v, "uncertain": False, "evidence": "ok"})
        a_is_h = body["A"].startswith("H_")
        winner = "A" if a_is_h else "B"
        return validator(
            {
                "winner": winner,
                "A": {"scores": [4, 4, 4, 4], "uncertain": False, "evidence": "ok"},
                "B": {"scores": [3, 3, 3, 3], "uncertain": False, "evidence": "ok"},
            }
        )

    l2 = m1f.run_layer2_blind(caller=fake_caller, max_workers=2)
    assert l2["calibration_reversal_rate"] == 0.0
    assert l2["pairwise_summary"]["H_vs_E"]["hs2_creative_concise"]["net_win_pp"] == 100.0

    m1f.write_json(
        tmp_path / "layer1_report.json",
        {
            "dev_v2_contrasts": {
                "H-E": {"2d_mean": 0.55, "2d_pos_seeds": 3, "4mean": 0.20, "ols_2d_mean": 0.45},
                "H-A": {"2d_mean": 1.10},
                "H-B": {"2d_mean": 1.40},
            }
        },
    )
    dec = m1f.evaluate_gates()
    assert dec["P1_dev_v2_extrapolation"] and dec["P2_blind_joint_satisfaction"] and dec["P3_beats_A_and_B"]
    assert dec["decision"] == "APPROVE_M1G"
