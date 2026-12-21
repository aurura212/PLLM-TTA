"""Artifact-based checks for the Stage M1 HelpSteer2 checkpoint and PRELUDE pilot."""

from dataclasses import dataclass, field
from math import isclose, isfinite
from pathlib import Path
import json
import re

from pref_sdpo.baselines import is_parametric_method, uses_memory_prompt
from pref_sdpo.datasets import load_helpsteer2_split, load_prelude_split
from pref_sdpo.memory import infer_rule_axes
from pref_sdpo.user_sim import UserSimulatorClient


STREAMS = ("hs2_creative", "hs2_concise", "hs2_creative_concise", "hs2_formal_concise")
METHODS = ("base", "pref_sdpo", "online_icl", "teacher_sft", "online_dpo", "grasp_rtv")
SIM_MODEL = "openai/gpt-6.1-sol"
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1017"
OUTPUTS = Path("outputs/pref_sdpo_main")
BACKBONE = "qwen2_7b"
OUT_ROOT = OUTPUTS / BACKBONE
CACHE = OUTPUTS / "_cache/api_cache"
PILOT = OUT_ROOT / "prelude_summ/pref_sdpo/seed_42/users/wikipedia"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class CachedSimulator(UserSimulatorClient):
    def _get_openai_client(self):
        raise LookupError("模拟用户缓存缺失")


@dataclass
class HelpSteerAudit:
    scores: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    missing: list[tuple[str, str]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    external_calls: int = 0
    cache_hits: int = 0
    replayed: int = 0
    parse_failures: int = 0
    invalid_feedback: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    profile_mismatches: list[str] = field(default_factory=list)

    def report(self):
        total_units = len(STREAMS) * len(METHODS)
        lines = [
            f"已核查 {len(self.scores)}/{total_units} 个单元。训练汇总记录 API 成功响应 {self.external_calls} 次、缓存命中 {self.cache_hits} 次。",
            f"按交互记录离线复验缓存 {self.replayed} 条，解析异常 {self.parse_failures} 条。",
            "",
            "| 属性流 | 方法 | ArmoRM IF × 100 | EOS |",
            "| --- | --- | ---: | ---: |",
        ]
        lines += [f"| {ds} | {m} | {v[0]:.2f} | {v[1]:.4f} |" for (ds, m), v in self.scores.items()]
        lines += [f"| {ds} | {method} | 待补齐 | 待补齐 |" for ds, method in self.missing]
        lines += [""] + [f"- {line}" for line in self.diagnostics + self.issues]
        lines += [f"- {ds}/{method} 异常响应轮次 {rounds}。" for (ds, method), rounds in self.invalid_feedback.items()]
        return "\n".join(lines)


def replay_feedback(sim: UserSimulatorClient, method: str, row: dict, attribute: str):
    answers = row["student_rollouts"]
    if method == "online_dpo":
        if len(answers) != 2:
            raise ValueError(f"第 {row['round']} 轮 A/B 生成数量异常")
        return sim.simulate_ab_choice(row["query"], *answers, attribute), row["label"]
    return sim.simulate_helpsteer_critique(row["query"], answers[0], attribute), row["critique_comment"]


def audit_helpsteer(seed: int, expected_rounds: int | None = None) -> HelpSteerAudit:
    audit = HelpSteerAudit()
    sim = CachedSimulator(api_mode="openai_compat", model=SIM_MODEL, cache_dir=CACHE)
    for dataset in STREAMS:
        split = load_helpsteer2_split(dataset, seed)
        expected_eval = [(row["id"], row["query"]) for row in split["test"]]
        full_train = [row["query"] for row in split["train"]]
        base_tokens = None
        base_mean = None
        pref = None
        pref_interactions = None
        for method in METHODS:
            unit = f"{dataset}/{method}/seed_{seed}"
            directory = OUT_ROOT / unit
            try:
                train = read_json(directory / "train_summary.json")
                evaluation = read_json(directory / "eval_summary.json")
                rows = read_jsonl(directory / "eval_generations.jsonl")
                metrics = evaluation["metrics"]
                if_score, eos = metrics["armorm_if_100"], metrics["eos_stop_rate"]
                if not (isfinite(if_score) and isfinite(eos)):
                    raise ValueError("ArmoRM 或 EOS 非有限值")
                audit.scores[dataset, method] = (if_score, eos)

                identity = (BACKBONE, dataset, method, seed)
                for summary in (train, evaluation):
                    if tuple(summary[k] for k in ("backbone", "dataset", "method", "seed")) != identity:
                        raise ValueError("训练或评测汇总的运行单元身份不一致")
                if len(rows) != 447 or evaluation["num_eval"] != 447:
                    raise ValueError(f"评测行数为 {len(rows)}，预期 447")
                if [(row["id"], row["query"]) for row in rows] != expected_eval:
                    raise ValueError("评测题目与固定验证集不一致")
                if not isclose(sum(row["eos_stopped"] for row in rows) / 447, eos, abs_tol=0.000051):
                    raise ValueError("EOS 汇总与生成行不一致")
                empty_eval = sum(not row["response"].strip() for row in rows)
                if train["nan_count"] or train["empty_response_count"] or empty_eval:
                    raise ValueError(f"NaN {train['nan_count']}，训练空响应 {train['empty_response_count']}，评测空响应 {empty_eval}")
                use_memory = uses_memory_prompt(method)
                if evaluation["uses_memory_prompt"] != use_memory or any(row["uses_memory_prompt"] != use_memory for row in rows):
                    raise ValueError("评测的记忆提示标志异常")
                tokens = [row["prompt_tokens"] for row in rows]
                if method == "base":
                    base_tokens = tokens
                    base_mean = metrics["mean_prompt_tokens"]
                if not use_memory and (tokens != base_tokens or metrics["mean_prompt_tokens"] != base_mean
                                       or any(row["eval_prompt"] != row["query"] for row in rows)):
                    raise ValueError("零偏好提示或 Base 提示 token 契约异常")

                rounds_expected = int(
                    expected_rounds if expected_rounds is not None else (train.get("config") or {}).get("max_rounds", 50)
                )
                expected_train = full_train[:rounds_expected]
                if train["rounds_completed"] != (0 if method == "base" else rounds_expected):
                    raise ValueError("训练轮数不完整")
                if is_parametric_method(method) and not Path(train["checkpoint_path"]).is_file():
                    raise ValueError("LoRA 检查点缺失")
                if train["config"]["offline_mock_sim"] or train["config"]["sim_model"] != SIM_MODEL:
                    raise ValueError("模拟用户配置异常")
                audit.external_calls += train["external_api_calls"]
                audit.cache_hits += train["cache_hits"]

                if method == "pref_sdpo":
                    pref = train
                    compiled = read_jsonl(directory / "compile_history.jsonl")
                    pref_interactions = read_jsonl(directory / "interactions.jsonl")
                    nonempty = sum(bool(row["critique_comment"].strip()) for row in pref_interactions)
                    final = compiled[-1] if compiled else {}
                    memory = read_json(directory / "checkpoints/resume_state.json")["memory"]
                    axes = ", ".join(f"{axis}/{polarity}" for axis, polarity in infer_rule_axes(train["final_rubric"]))
                    audit.diagnostics.append(
                        f"{dataset} 的 Pref-SDPO 有 {nonempty}/{rounds_expected} 条非空批评、{len(compiled)} 条编译记录，"
                        f"记忆保留 {len(memory['all_comments'])} 条抽取规则和 {len(memory['ltm'])} 条长期槽位，"
                        f"终态准则覆盖 {axes or '无可识别轴'}。末次探针 M_adv={final.get('m_adv')}、"
                        f"M_ent={final.get('m_ent')}、M_ctrl={final.get('m_ctrl')}。"
                    )
                    if not compiled or not train["final_rubric"].strip() or final["rubric"] != train["final_rubric"]:
                        raise ValueError("终态编译准则缺失或与编译历史不一致")
                if method in ("online_icl", "teacher_sft"):
                    if pref is None or train["final_rubric"] != pref["final_rubric"] or train["external_api_calls"]:
                        raise ValueError("未复用同 seed 的终态准则，或调用了额外 API")
                    source = OUT_ROOT / dataset / "pref_sdpo" / f"seed_{seed}"
                    if Path(train["reused_from"]).resolve() != source.resolve():
                        raise ValueError("准则复用路径异常")
                    if method == "teacher_sft" and pref_interactions is not None:
                        target_rows = read_jsonl(directory / "interactions.jsonl")
                        aligned = [(row["round"], row["query"], row["active_rubric"]) for row in target_rows]
                        expected = [(row["round"], row["query"], row["active_rubric"]) for row in pref_interactions]
                        if aligned != expected:
                            audit.profile_mismatches.append(dataset)
                            raise ValueError("Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐")
                if method in ("pref_sdpo", "online_dpo", "hyp_reflect", "grasp_rtv"):
                    interactions = read_jsonl(directory / "interactions.jsonl")
                    if [row["query"] for row in interactions] != expected_train:
                        raise ValueError("交互记录与锁定训练集不一致")
                    for row in interactions:
                        if any(not response.strip() for response in row["student_rollouts"]):
                            raise ValueError(f"第 {row['round']} 轮出现空训练生成")
                        if (
                            row.get("teacher_rollouts")
                            and row.get("active_rubric_hash") is not None
                            and row.get("teacher_rubric_hash") is not None
                            and row["teacher_rubric_hash"] != row["active_rubric_hash"]
                        ):
                            raise ValueError(f"第 {row['round']} 轮教师轨迹版本与生效档案不一致")
                        before = sim.parse_failures
                        replayed, used = replay_feedback(sim, method, row, split["attribute"])
                        if sim.parse_failures != before:
                            audit.invalid_feedback.setdefault((dataset, method), []).append(row["round"])
                        if replayed != used:
                            raise ValueError(f"第 {row['round']} 轮反馈与实际训练不一致")
            except FileNotFoundError:
                audit.scores.pop((dataset, method), None)
                audit.missing.append((dataset, method))
            except (ValueError, LookupError, TypeError, OSError) as exc:
                audit.issues.append(f"{unit} 核查失败。{exc}")
    audit.replayed = sim.cache_hits
    audit.parse_failures = sim.parse_failures
    if audit.parse_failures:
        rate = audit.parse_failures / audit.replayed
        audit.issues.append(f"实网响应解析异常 {audit.parse_failures}/{audit.replayed}（{rate:.2%}）。")
    return audit


def seed42_stop_reasons(scores):
    reasons = []
    concise = "hs2_concise"
    if all((concise, method) in scores for method in ("pref_sdpo", "base", "grasp_rtv")):
        ours, base, grasp = (scores[concise, method][1] for method in ("pref_sdpo", "base", "grasp_rtv"))
        if ours < 0.10 or ours < base or ours < grasp:
            reasons.append(f"Concise EOS 门槛未通过。Pref-SDPO {ours:.4f}，Base {base:.4f}，GRASP-RTV {grasp:.4f}。")
    contrast = ("hs2_creative_concise", "hs2_formal_concise")
    if all((flow, method) in scores for flow in contrast for method in ("pref_sdpo", "online_icl")):
        ours, icl = (sum(scores[flow, method][0] for flow in contrast) / 2 for method in ("pref_sdpo", "online_icl"))
        if round(icl - ours, 3) > 2.0:
            reasons.append(f"2D-Conf. ArmoRM IF 门槛未通过。Pref-SDPO {ours:.3f}，Online-ICL {icl:.3f}。")
    return reasons


def audit_pilot_generation():
    train = read_json(PILOT / "train_summary.json")
    rows = read_jsonl(PILOT / "eval_generations.jsonl")
    split = load_prelude_split("prelude_summ", 42, user_id="wikipedia")
    interactions = read_jsonl(PILOT / "interactions.jsonl")
    if (train["backbone"], train["dataset"], train["method"], train["seed"], train["user_id"]) != (
        BACKBONE, "prelude_summ", "pref_sdpo", 42, "wikipedia",
    ) or train["config"]["sim_model"] != SIM_MODEL:
        raise ValueError("PRELUDE 先导的运行单元或模拟用户身份异常")
    if train["rounds_completed"] != 40 or [row["query"] for row in interactions] != [item["prompt"] for item in split["train"]]:
        raise ValueError("PRELUDE 先导训练与锁定的 40 题不一致")
    if len(rows) != 40 or any(
        (row["id"], row["query"], row["article"], row["user_pref"]) != (item["id"], item["prompt"], item["article"], item["user_pref"])
        or row["eval_prompt"] != row["query"] or row["uses_memory_prompt"] or not row["response"].strip()
        for row, item in zip(rows, split["test"])
    ):
        raise ValueError("PRELUDE 先导生成未通过留出集对齐及零偏好提示检查")
    if train["nan_count"] or train["empty_response_count"] or train["sim_parse_failures"]:
        raise ValueError("PRELUDE 先导训练出现 NaN、空响应或模拟用户解析异常")

    edited = [row for row in interactions if "edit_diff_extracted_pairs" in row]
    empty = sum(not row["edit_diff_extracted_pairs"] for row in edited)
    if not edited or 2 * empty >= len(edited):
        raise ValueError(f"Edit-Diff 有效抽取不足，{empty}/{len(edited)} 次抽取为空")
    proper_name = re.compile(r"\b(?:[A-Z][a-z]{2,}(?:[ -][A-Z][a-z]{2,})+|[A-Z]{3,})\b")
    for row in edited:
        names = proper_name.findall(row["query"] + "\n" + row["pos_text"])
        extracted = " ".join(part for pair in row["edit_diff_extracted_pairs"] for part in pair)
        if any(re.search(rf"\b{re.escape(name)}\b", extracted, 0 if name.isupper() else re.IGNORECASE) for name in names):
            raise ValueError(f"第 {row['round']} 轮 Edit-Diff 抽取疑似复用原文专名")
    return len(edited), empty
