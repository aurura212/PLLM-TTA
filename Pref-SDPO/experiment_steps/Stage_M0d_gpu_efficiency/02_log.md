# M0d 方案 C 执行记录

- 2026-12-17T10:16:26+08:00 开始工程实现。HEAD ba91b842，保留共享工作区改动。tpop 运行、verl 测试，输出 outputs/pref_sdpo_main/_gpu_guard。单次 H100 上限 1 小时，零 API。

- 2026-12-17 10:20 CST，代码快照 7703103b08651e50b0a4850fd226dd41e2e2f97bcef51f3dc636cbf74258fc0c。合规扫描、8 个脚本语法与 git diff --check 通过。verl 全量 133 passed，0 失败 0 跳过，37.36 秒，1 条 pynvml 弃用警告。检查记录见 outputs/pref_sdpo_main/_gpu_guard/pytest_m0d.log 和 m0d_checks.json。七份回放已完成，116217、116317 为 DRAINING，116396 为 CRITICAL，新门槛也拒绝。冻结 115864 摘要与原数据摘要核对通过。
- 经统一入口提交单次 tpop 作业 116848，1 张 H100、60 分钟、外部 API 0，10:20 Slurm PENDING (Priority)，预计 12:24 启动，排队估时可能变化。账本 m0d_jobs.json，清单 116848.json，日志 pilot_116848.log。不得重投。首轮和从断点恢复后的首次学生生成保持独占，其后仅在单序列生成时尝试共享。每路 12 GiB 为准入估计，非显存硬限制。
- 作业结束后核对 sacct、summary.json、shared-*.jsonl，按原环境从 PLLM-TTA 根目录执行 ~/.conda/envs/tpop/bin/python -B -m pref_sdpo.guard_pilot accept --campaign m0d --job-id 116848。成功仅写独立 m0d_audit.json。检查有效交集、末态、四流逐轮记录、最终权重及断点。原冻结 V4 不自动获得资格。

- 2026-12-17T20:23:12+08:00 审核 116848，Slurm COMPLETED 0:0，gpu05，11:52:17–12:39:33。资源通过，audit_shared 在 Creative interactions 第 2 行拦截。对比两次独占基线、三份快照、逐步日志及 R3 断点，见 03_conclusion.md。未新增 GPU 或 API 消耗，按单次限额止损。
