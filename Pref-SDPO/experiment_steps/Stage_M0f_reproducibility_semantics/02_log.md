# M0f 执行记录

- 2026-12-17T21:06:21+08:00 启动 A。HEAD ba91b8428928220f8616253a3587aaf3eb5c4740，保留原共享工作区。tpop/verl，_gpu_guard/m0f，计划 B/C 各一张 H100 最多 60 分钟，0 API。

- 2026-12-17T21:13:36+08:00 A 首次回归 276 通过，2 个等价上界用例被误判。修正已有维度检测对 fewer 的额外简洁标签，仅当上界、单位和范围已匹配时豁免该标签。

- 2026-12-17T21:15:21+08:00 279 项全量通过。历史回放已拒绝错误档案，但将其记录为 unrelated_rule。将数量错误判定提前，增加完整历史样例测试，扩充 token、全局 RNG 审计。

- 2026-12-17T21:17:59+08:00 A 通过。合规扫描、8 个 bash -n、git diff --check 通过，verl pytest 280 passed、0 failed、0 skipped，50.51 秒，1 条 pynvml 弃用警告。m0f_A.json 回放四作业 26 路径（包括 2 个无互动单元），337 条历史旧档案直接审查通过 44 条；R32–50 共 19 条目标错误全拒，legacy 的直接 supported 检查也拒绝它们，原作业没有开启 D2。已提交 B 117272，源码 702a59e559fa，单卡 60 分钟上限，0 API。

- 2026-12-17T21:44:03+08:00 B 117272 在 gpu02 运行 10 分 35 秒，退出 1。Guard 采样 127 次，覆盖 99.99%，均值 47.64%，峰值 35719 MiB，末态 NORMAL，无完整 30 分钟窗口。因严格门禁错误退出，未触发资源暂停。保留 [作业证据](../../../outputs/pref_sdpo_main/_gpu_guard/117272/) 和原版 A 的日志、摘要。
- 完成 10/28 个单元。Creative 和 Concise 的 N0/N1 在首次有效更新前（分别至 R2 和 R1）的 query、学生回答、教师回答和档案相同。固定 R2 同 RNG 探针的默认与数学后端损失分别为 0.05112385 / 0.05372556 和 0.08307155 / 0.08987802，196 和 392 个梯度张量摘要有差异。两流 N1/N1R、N1/N2、N2/N2R 的 trace、step_metrics、interactions、replay_audit、compile_history 逐项相同，N2 共享重叠合计 14.41 秒。仅支持这两流前三轮的局部结论。
- N3 Concise 完成 R1，Creative R1 观察后已有证据，短流调度尚未启动编译，旧检查把未激活误作编译失败。修正后仅 R1–2 在无编译历史、无当前规则、无教师轨迹且未触发编译时允许显式 deferred，accepted 为假。回放绑定状态摘要，验收逐轮比对编译历史和证据，必须最迟 R3 激活。未改变原触发时点或监督。
- 2026-12-17T21:48:29+08:00 修复版 aeef54dbbfef 重做 A，281 passed，0 failed，0 skipped，1 条 pynvml 弃用警告，72.39 秒。脚本语法、合规扫描、差异检查和 26 路径回放通过。B 未通过，未启动 C，未恢复 M1.2。原提交凭据保留，独立重跑须人工确认，拟限 48 分钟，重新跑同卡全矩阵，不能拼接旧单元。

## 人工确认的 B 独立复验

用户确认完成剩余验证。仅针对 117272 的冷启动错误授权一次新作业，限 48 分钟，原用时 10 分 35 秒，累计上限 58 分 35 秒。原账本、快照与日志保留，新账本单列。使用 submit B --retry，全量重新执行，不复用旧单元。C 仍以 B 审计通过为前提。无自动续投。
- 2026-12-17T23:13:45+08:00 源码 4368f646b403 通过合规、脚本语法、282 项测试（35.59 秒，1 项 pynvml 弃用警告）及 26 路径回放。B 独立作业 117307 已提交，Slurm 时限 48 分钟。


### 2026-12-17T23:29:56+08:00 Slurm 作业登记

`m0f_verify_B_117307` 作业 `117320`，依赖 `117307`。输出 `outputs/pref_sdpo_main/_logs/m0f_verify_B_117307_117320.out`。


### 2026-12-18T01:33:16+08:00 M0f B 作业 117307

Slurm FAILED，退出 75:0，耗时 00:23:50。完成 18/28 单元。监控摘要 `{'samples': 286, 'duration_sec': 1420.1135365962982, 'max_gap_sec': 5.245908260345459, 'coverage': 0.9999734751995677, 'mean_utilization_pct': 45.553353560742636, 'min_rolling_30min_pct': None, 'min_memory_30min_mib': None, 'peak_memory_mib': 35780, 'events': [{'timestamp': 1797528021.329279, 'state': 'WATCH', 'reason': 'rolling resource risk'}, {'timestamp': 1797528316.3421676, 'state': 'WARNING', 'reason': 'rolling resource risk'}, {'timestamp': 1797528616.3496392, 'state': 'CRITICAL', 'reason': 'rolling resource risk'}, {'timestamp': 1797528741.3498921, 'state': 'DRAINING', 'reason': 'persistent forecast violation'}], 'state': 'DRAINING', 'exit_code': 75}`


### 2026-12-18T01:33:16+08:00 M0f 后续验证停止

上游作业 117307，ValueError `Upstream did not complete`。禁止自动重试或放行。
