"""CPU follow-up for the authorized M0f B retry. Run from PLLM-TTA."""
from pathlib import Path
import sys

ROOT = Path.cwd()
SOURCE = "4368f646b40372865c721b08cd923b6ccb3967309b328483cc7d3d5d846d8775"
SNAPSHOT = ROOT / "outputs/pref_sdpo_main/_m1a_v4_dev/snapshots" / SOURCE
sys.path.insert(0, str(SNAPSHOT))
from pref_sdpo import m0f, m1_followup as cpu

cpu.ROOT = ROOT
cpu.STAGE_LOG = m0f.STAGE / "02_log.md"


def schedule(stage):
    job = m0f.identity(stage).name
    m0f.require(job.isdecimal() and (stage == "C" or job == "117307"), "Invalid job")
    return cpu.submit("m0f_117307", f"m0f_verify_{stage}_{job}",
                      [sys.executable, "-B", str(Path(__file__).resolve()), stage, job],
                      dependency=job, walltime="00:15:00", cpus=2)


def conclusion():
    b, c = map(m0f.identity, ("B", "C"))
    read = m0f.guard.read
    for stage, folder in (("B", b), ("C", c)):
        m0f.require(read(folder / "m0f_audit.json") ==
                    dict(stage=stage, source=SOURCE, production=False), "Missing audit")
    report = read(c / "summary.json")
    lines = [
        "# M0f 验收结果", "",
        "限 Qwen2-7B、seed 42、离线反馈。开发切片无法估计跨种子方差或正式主表收益。",
        "A 通过。282 项测试、26 条历史路径，19 条目标单位错误全部拒绝。",
        "B 首次运行 117272 因首轮空档案误判失败，详见 [执行记录](02_log.md)。",
        f"B 独立复验 {b.name} 通过。所有规定的数值与轨迹对照一致，首次有效更新前监督一致，N2 重叠 {m0f.overlap(b):.3f} 秒。",
        "", "下表列出各流前三轮有效更新次数和固定 R2 探针损失。", "",
        "|流|" + "|".join(m0f.ARMS) + "|默认损失|数学后端损失|",
        "|" + "---|" * (len(m0f.ARMS) + 3),
    ]
    for ds in m0f.STREAMS:
        steps = [str(read(b / arm / ds / "done.json")["steps"]) for arm in m0f.ARMS]
        probe = read(b / "N0" / ds / "fixed_probe.json")
        losses = [str(probe[k]["loss"]) for k in ("default", "policy_math")]
        lines.append("|" + "|".join([ds, *steps, *losses]) + "|")
    lines.extend(["", f"C 作业 {c.name} 通过。每流 50 轮，监督版本与约束检查通过，无空答、NaN 或思维泄漏。", "",
                  "|流|更新步|开发题数|ArmoRM IF ×100|EOS 率|平均提示 tokens|外部调用|",
                  "|---|---|---|---|---|---|---|"])
    for ds in m0f.STREAMS[2:]:
        dest = c / "C" / ds
        train = read(dest / "train_summary.json")
        ev = read(dest / "eval_summary.json")
        metrics = ev["metrics"]
        lines.append("|" + "|".join(map(str, [ds, train["total_optimizer_steps"], ev["num_eval"],
                     metrics.get("armorm_if_100"), metrics.get("eos_stop_rate"),
                     metrics.get("mean_prompt_tokens"), train["external_api_calls"] + metrics["external_api_calls"]])) + "|")
    lines.extend(["", "|资源指标|实测|通过标准|", "|---|---|---|"])
    for key, limit in (("duration_sec", "≥2700"), ("coverage", "≥0.99"),
                       ("mean_utilization_pct", "≥55"), ("min_rolling_30min_pct", "≥53"),
                       ("min_memory_30min_mib", "≥26624"), ("state", "≤WARNING")):
        lines.append(f"|{key}|{report[key]}|{limit}|")
    lines.extend(["", "本次结果支持局部数学后端在指定同卡对照中复现训练，并支持严格证据检查在这两条复合流中的运行。不能据此推断所有自然语言规则均语义正确。",
                  "后续仅可讨论沿用当前快照的独立开发对照。M1.2 正式实验继续暂停。", ""])
    for folder in (b, c):
        lines.append(f"- [作业 {folder.name} 原始数据](../../../{folder}/)")
    with (m0f.STAGE / "03_conclusion.md").open("x", encoding="utf-8") as out:
        out.write(chr(10).join(lines) + chr(10))


def verify(stage, job):
    folder = m0f.identity(stage)
    m0f.require(folder.name == job, "Unexpected upstream job")
    state, code, duration = cpu.terminal_job(job)
    summary = folder / "summary.json"
    report = m0f.guard.read(summary) if summary.exists() else {}
    cells = len(list(folder.glob("*/hs2_*/done.json")))
    cpu.log(f"M0f {stage} 作业 {job}",
            f"Slurm {state}，退出 {code}，耗时 {duration}。"
            + (f"完成 {cells}/28 单元。" if stage == "B" else "")
            + f"监控摘要 `{report}`")
    m0f.require(state == "COMPLETED" and code == "0:0", "Upstream did not complete")
    m0f.audit(stage)
    if stage == "B":
        cpu.log("B 审计通过", f"四流 28 单元通过，N2 重叠 {m0f.overlap(folder):.3f} 秒。")
        m0f.submit("C")
        schedule("C")
    else:
        conclusion()
        cpu.log("C 审计通过", "双流各 50 轮、各 16 道开发评测及资源门槛通过。未放行正式实验。")


if __name__ == "__main__":
    m0f.require(m0f.source_digest() == SOURCE, "Snapshot mismatch")
    if sys.argv[1:] == ["register"]:
        schedule("B")
    elif len(sys.argv) == 3 and sys.argv[1] in ("B", "C"):
        try:
            verify(*sys.argv[1:])
        except Exception as error:
            cpu.log("M0f 后续验证停止", f"上游作业 {sys.argv[2]}，{type(error).__name__} `{str(error)[:400]}`。禁止自动重试或放行。")
            raise
    else:
        raise SystemExit("Invalid CPU action")
