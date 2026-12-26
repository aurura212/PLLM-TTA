# PLLM-TTA 开发指令

- 涉及 Pref-SDPO 实验、任务提交或 GPU 调度时，先阅读 [子项目指令](Pref-SDPO/AGENTS.md) 和 [实验规范](Pref-SDPO/experiment_steps/EXPERIMENT_RULES.md)。从仓库其他目录调用同一实验同样适用。
- Pref-SDPO 的 Slurm GPU 任务统一通过 `pref_sdpo.gpu_submit` 提交。不要在项目外另建绕过监管的启动器。纯 API 评分走 CPU。
- 不输出代理令牌、API 密钥或完整环境。保留已有实验记录与未提交改动。
- 对 Pref-SDPO 作出改动后，从仓库根目录执行子项目指令中的 GPU 合规扫描与全量 CPU 测试。任何新实验入口均须有拒绝未监管作业的测试。
- 编写或执行任何 Pref-SDPO GPU 实验代码时，必须优先先读 [Stage M0g 结论](Pref-SDPO/experiment_steps/Stage_M0g_resident_batched_engine/03_conclusion.md) 与 [子项目指令](Pref-SDPO/AGENTS.md)，强制基于 `pref_sdpo.resident_engine` 单卡常驻多槽位合批架构运行（PRELUDE `num_slots=6`、HelpSteer2 `num_slots=8`、`max_tokens_per_microbatch=3072`、2-wave API 重叠、禁止常驻内高频 `empty_cache()` 及禁止新建串行 `bs=1` 循环）。
- **实验启动前必须评估磁盘容量与配额上限**：提交前执行 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun`，严格确保 **`/data/zhujiajun` 总存储不超过 `300G`**、**`/data2/zhujiajun` 总存储不超过 `3TB`**，且目标挂载点可用空间 `≥ 30 GB`、`≥ 2×` 预期新增 checkpoint/日志体积；不足或逼近配额时先清理临时压测 `*.pt` / `_smoke_*` 或经确认的旧废弃归档，避免 `ENOSPC` 或超配额导致作业静默中止。
- **选择 GPU 与提交 Slurm 作业必须严格符合分区设置要求**（详见 [子项目指令](Pref-SDPO/AGENTS.md) 与 [实验规范](Pref-SDPO/experiment_steps/EXPERIMENT_RULES.md)）：**实验前的验证**（功能验证、冒烟测试、短程试跑与交互式调试）**强制选用 `debug` 分区显卡**（`gpu05` 4×40G MIG 小卡，允许交互，最高 `10核/GPU`、`120G/GPU`，不替代 80G 正式训练/满载验收）；正式 80G H100 批处理走 `gpu`（`gpu[01-03, 05]`，其中 `gpu05` 为 6 卡，最高 `11核/GPU`、`125G/GPU`，禁交互）；`gpu_heavy`（`gpu04`）**仅允许 8 卡批处理**（最高 `11核/GPU`、`125G/GPU`，禁交互）；纯 CPU 任务走 `cpu`（`4核/40GB`）或 `cpu_heavy`（`48核/48GB`），严禁申请 GPU。
