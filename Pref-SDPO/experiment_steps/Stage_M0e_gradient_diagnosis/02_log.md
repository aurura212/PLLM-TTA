# M0e 执行日志

- 2026-12-17T20:30:40+08:00 开始离线诊断。HEAD ba91b8428928220f8616253a3587aaf3eb5c4740，保留原工作区。tpop/verl，单 H100 预算 45 分钟，零 API。输出 outputs/pref_sdpo_main/_gpu_guard。

- 20:33 CST。合规扫描、脚本语法、git diff --check、138 项 CPU 测试通过，0 跳过，1 条 pynvml 弃用警告。统一入口提交 117264，源码 7ca4ddb25531，原数据文件摘要核对通过。账本 m0e.json，日志 m0e_117264.log。离线分析 m0e_impact.py 比较同题同序及同训练长度，输出 m0e_impact.json。
- 20:41 CST。T0/T1 同卡同版本独占重复，R2 attempt 0 的 backward_0 开始梯度不同，T2 共享区间实际交集 14.70 秒。首个不同梯度时末层仅 q_proj 的 LoRA 梯度不同，三类随机状态与抽样 logits 相同。分析脚本 m0e_compare.py 和 m0e_weights.py 使用原始 trace 及 round_003.pt。系统 Python 无 torch，已使用 tpop 核验重叠。
- 20:45 CST。T3 与 T3R 四个进程均记录 cumsum_cuda_kernel 严格确定性不可用。未改用 warn_only，保留 unsupported.json。T4 及重复组由同一作业独立执行。短程诊断含多次初始化和哈希开销，Guard WATCH，不具备资源验收资格。

- 20:47:56 CST。117264，gpu05，COMPLETED 0:0，实际 870 秒。10 个 R3 断点均完成，4 个严格模式单元记录不支持算子。T4/T4R 两流 trace、step_metrics、interactions 文件逐字节相同。离线对照见 117264/paired_comparison.json、lora_comparison.json 与 03_conclusion.md。单次诊断结束，不签发生产资格。
