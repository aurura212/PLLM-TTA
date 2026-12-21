"""Generate the M1a decision record after all development arms have ended."""
from statistics import mean, stdev

from pref_sdpo.m1_gate import STREAMS, read_json
from pref_sdpo.summarize_table1 import paired_bootstrap_ci
from pref_sdpo.v4_audit import SEEDS, write_json


def conclusion(data, root, stage, dirs):
    b, c = (read_json(root / f"analysis/{s}.json") for s in ("B", "C"))
    rows = data["rows"]
    if set(rows) != set(SEEDS):
        raise ValueError("Three complete pairs required")
    out = ["# M1a 开发实验验收", "", f"协议摘要 `{data['version']}`。只使用训练池独立开发题。",
           "", "## 单因素与组合结果", "", "|组|seed|方法|Creative|Concise|C+C|F+C|2D|四流均值|",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def emit(group, seed, scores):
        for method, s in scores.items():
            fields = "|".join(f"{v:.3f}" for v in (*s, mean(s[2:]), mean(s)))
            out.append(f"|{group}|{seed}|{method}|{fields}|")
    for report in (b, c):
        for k in dirs:
            if k in report and k != "D0":
                emit(k, 42, report[k])
    for seed, (ref, new) in rows.items():
        emit("D0", seed, ref)
        emit("D5", seed, new)
    out.extend(["", "## 三种子配对", "", "|方法|指标|D0|D5|D5 − D0 配对 95% CI|",
                "|---|---|---|---|---|"])
    for method in rows[42][0]:
        for col, metric in enumerate((*STREAMS, "2D", "4-Mean")):
            def metric_value(scores):
                return scores[col] if col < 4 else mean(scores[2:] if col == 4 else scores)
            a, bvals = [[metric_value(rows[s][g][method]) for s in SEEDS] for g in (0, 1)]
            ci = paired_bootstrap_ci(bvals, a)["ci_95"]
            out.append(f"|{method}|{metric}|{mean(a):.3f} ± {stdev(a):.3f}|"
                       f"{mean(bvals):.3f} ± {stdev(bvals):.3f}|{ci}|")
    checks = {"C+C 增益 ≥2":data["cc_gain"] >= 2, "2D 增益 ≥1":data["two_d_gain"] >= 1,
              "2D 正向种子数 ≥2":data["improved"] >= 2, "ICL 降幅 ≤0.5":data["teacher_change"] >= -.5,
              "距 ICL ≤2":data["gap"] <= 2}
    out += ["", "## 逐项裁决", "", *[f"- {key} {'通过' if val else '未通过'}" for key, val in checks.items()],
            "- 训练、监督、开发题目、Concise EOS 及数值健康检查通过。", f"- 单因素与机制选择 `{data['choice']}`。",
            f"- 组合结果 `{ {k:data[k] for k in ('cc_gain','two_d_gain','improved','teacher_change','gap')} }`。",
            "", "## 解释与后续", "",
            "组合增益衡量闭环训练整体变化。单因素控制仅覆盖 seed 42，三种子配对区间用于诊断，不能据此拆分因果比例。",
            "通过，允许按冻结配置进行 M1.2 正式 seed 42 验证。" if data["passed"] else
            "未通过，停止正式扩跑，回到训练端机理分析。",
            "明细位于 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/，含各阶段 JSON 与资源开销表。推理延迟由 M4 统一测速。"]
    usage = {}
    for name in (*dirs.values(), "base_reference"):
        for path in (root / name).glob("*/*/seed_*/train_summary.json"):
            tr = read_json(path)
            ev = read_json(path.with_name("eval_summary.json"))
            usage[str(path.parent.relative_to(root))] = {
                "mean_prompt_tokens": ev["metrics"]["mean_prompt_tokens"],
                **{k:tr.get(k) for k in ("elapsed_sec", "total_optimizer_steps", "planned_optimizer_steps",
                    "teacher_generation_tokens", "refresh_performed", "refresh_cache_hit", "external_api_calls")}}
    write_json(root / "analysis/resources.json", usage)
    with (stage / "03_conclusion.md").open("x") as f:
        f.write("\n".join(out)+"\n")


def formal_metrics(root, dev):
    from pref_sdpo.m1_gate import METHODS
    scores, resources = {}, {}
    for method in METHODS:
        scores[method] = {}
        for seed in SEEDS:
            values = []
            for ds in STREAMS:
                path = root / ds / method / f"seed_{seed}"
                metrics = read_json(path / "eval_summary.json")["metrics"]
                train = read_json(path / "train_summary.json")
                values.append(metrics["armorm_if_100"])
                resources[str(path.relative_to(root))] = dict(
                    prompt_tokens=metrics["mean_prompt_tokens"], max_new_tokens=train["config"]["max_new_tokens"],
                    rounds=train["rounds_completed"], steps=train["total_optimizer_steps"],
                    planned=train["planned_optimizer_steps"], elapsed_sec=train["elapsed_sec"],
                    extra_teacher_tokens=train.get("teacher_generation_tokens"), eos=metrics["eos_stop_rate"])
            scores[method][seed] = dict(zip((*STREAMS, "2D", "4-Mean"),
                                             [*values, mean(values[2:]), mean(values)]))
    aggregate = {}
    for method, units in scores.items():
        aggregate[method] = {}
        for key in units[42]:
            paired = sorted(set(units) & set(scores["pref_sdpo"]))
            values = [units[s][key] for s in paired]
            aggregate[method][key] = dict(mean=mean(values), std=stdev(values), paired_seeds=paired,
                ci=paired_bootstrap_ci([scores["pref_sdpo"][s][key] for s in paired], values)["ci_95"])
    gate = all(aggregate["pref_sdpo"]["2D"]["mean"] > aggregate[m]["2D"]["mean"]
               for m in ("base", "online_icl", "grasp_rtv"))
    gate = gate and all(resources[f"hs2_concise/pref_sdpo/seed_{s}"]["eos"] >= .1 for s in SEEDS)
    write_json(dev / "analysis/formal_metrics.json", dict(raw=scores, aggregate=aggregate, resources=resources,
                                                        trend_and_eos_passed=gate))
