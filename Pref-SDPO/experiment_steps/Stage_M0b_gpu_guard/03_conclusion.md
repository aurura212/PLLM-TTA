# M0b 实卡验收结论

2026-12-17 两次实测结束，**No-Go**。两次 Slurm 用时合计 4329 秒，约 1.203 H100 卡时。外部 API 0 次。仅做资源验证，无正式模型得分、多种子统计或外部 Token 开销。

| 检查 | [116317](../../../outputs/pref_sdpo_main/_gpu_guard/116317/summary.json) | [116396](../../../outputs/pref_sdpo_main/_gpu_guard/116396/summary.json) | 结论 |
|---|---:|---:|---|
| 监控时长 ≥2700 秒 | 1410.16 | 2905.15 | 仅第二次通过 |
| 平均利用率 ≥65% | 38.27% | 52.25% | 均未通过 |
| 最低 30 分钟 ≥60% | 无完整窗口 | 52.54% | 均未通过 |
| 最低 30 分钟显存 ≥26624 MiB | 无完整窗口 | 33468.26 | 仅第二次通过 |
| 采样覆盖 ≥99% | 99.994% | 99.999% | 均通过 |
| 正常完成且无 OOM、强杀 | 主动暂停 75 | 完成 0，末态 CRITICAL | 仅第二次完成 |

[历史回放](../../../outputs/pref_sdpo_main/_gpu_guard/replay.json)、断点演练和调度检查详情见[日志](02_log.md)。第二次四流完成，资源门槛独立失败。两次运行长度与节点不同，不能将提升全部归因于权重缓存。两次提交限额已用尽，保留账本与原始输出。转入 [M0d 规划](../Stage_M0d_gpu_efficiency/01_instruction.md)，不放行 M1.2。

116396 四流按 Creative、Concise、Creative+Concise、Formal+Concise 顺序分别完成 10、20、50、50 轮，计划 390 步，实更新 27、60、150、150 步，共 387 步。Creative R1 的三次尝试均未更新，见[逐步记录](../../../outputs/pref_sdpo_main/_gpu_guard/116396/pilot/hs2_creative/step_metrics.jsonl)。四流各完成 16 条本地评分，R3 暂停演练退出 75 并成功恢复。
