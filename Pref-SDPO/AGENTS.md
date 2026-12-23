# Pref-SDPO 开发指令

## 开始前
阅读 [实验规范](experiment_steps/EXPERIMENT_RULES.md)、[GPU Guard 运行手册](experiment_steps/Stage_M0b_gpu_guard/operations.md) 及当前阶段锁定的 01_instruction.md。先锁定指令，再写实验代码。新增实现与测试分别放在 pref_sdpo/ 与 tests/。保护基线、历史快照、正式评测数据和费用账本。**提交任何训练/压测作业前必须先检查磁盘容量与配额上限**（执行 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun`，确保 **`/data/zhujiajun` ≤ `300G`**、**`/data2/zhujiajun` ≤ `3TB`**，且目标可用空间 `≥ 30 GB`、`≥ 2×` 预估新增 checkpoint/日志体积；不足或逼近配额时先清理临时压测 `*.pt` 或经确认的旧归档）。

## 实现与提交

> 2026-12-22 / 2026-12-23 用户授权例外仅适用于本次 M1b 固定监督四组正式对照（`qwen2_hs2_fixed`）与沿用同常驻 8 槽引擎的 M1c 2×2 因子拆解（`qwen2_hs2_m1c`）。免除独立实卡事前验收和匹配证明要求，保留告警、正式提交入口、运行时监管、资源阈值、预算和质量门禁。
- GPU 实验仅通过 `pref_sdpo.gpu_submit.submit_job` 提交。调用方传参数数组、已验收的负载标识及预算，不直接调用 sbatch、srun 或自行实现监控。严禁用 smoke 或 pilot 运行生产任务。
- 使用 `gpu_scheduler.Task` 和 `schedule` 编排独立工作，保留方法依赖、用户、种子和在线顺序。CUDA 入口先调用 `require_gpu_guard`，实际加载和计算必须持有 `GpuSlot`。外部 API 使用 simulator_wait 释放锁，外部裁判只在 CPU 运行。禁止空算或占位显存。
- 每 10 轮及安全暂停时原子保存完整断点，评测按批次可恢复。保留退出码 75、恢复清单和预算核验。暂停后必须人工确认，禁止自动续投或吞掉失败码。
- 新基座、负载或代码版本须按 M0b 单独核验。不得放宽原有质量门禁、修改历史摘要或借用其他负载的验收证明。
- 复用已有 GPU 原语。新增底层 GPU 操作必须经人工审查、添加正反例、登记具体函数，并保持运行时检查，禁止添加整目录豁免。

## 交付前
从 PLLM-TTA 根目录按实验规范设置 PYTHONPATH、离线与单线程环境。运行 `python -B -m pref_sdpo.gpu_compliance`、`~/.conda/envs/verl/bin/pytest Pref-SDPO/tests -v --tb=short`，对启动脚本逐个运行 `bash -n`。扫描或测试失败不得提交。离线合规通过不代表实卡达标。

## 新增入口验收
- 先读 [M0c 离线验收要求](experiment_steps/Stage_M0c_gpu_compliance/01_instruction.md)。每个新入口都要测试正常路径与拒绝路径，包括未监管、失效监控、缺锁和负载不匹配。
- 提交器会重新扫描工作区。不得捕获合规异常后改用直接提交，不得将任务伪装成 CPU 评分。生成与打分批次、在线训练轮次在安全边界复查监督器。冻结版本只能通过已有的受控适配入口调用。
- 验收证明绑定负载、作业和代码版本。仅有合规扫描或模拟测试成功仍不能启动未经实测验收的生产负载。

## 高 GPU 利用率硬约束（M0g 固化，所有智能体强制遵守）
任何智能体撰写、修改或提交 GPU 实验时，必须无条件落实以下由 [Stage M0g 结论](experiment_steps/Stage_M0g_resident_batched_engine/03_conclusion.md) 实卡验证固化的规则，确保 GPU 利用率持续稳定在 `65%–85%+`（远离集群 30 分钟 `<= 50%` 利用率与 `< 24,576 MiB` 显存强杀红线）：
1. **强制复用常驻合批架构**：所有 GPU 训练与评测生成必须经 `pref_sdpo.resident_engine` + `pref_sdpo.batched_ops` + `pref_sdpo.lora.batch_lora_adapters` 执行；**严禁**手写串行 `bs=1` 样本/轮次循环，严禁在单作业内为不同 seed/用户反复重载基座模型。
2. **强制凑满并发槽位下限（单方法同样适用）**：`HelpSteer2`（短序列）固定 `--num_slots 8`、`PRELUDE`（长生成）固定 `--num_slots 6`；即便是**只跑单一方法**，也必须通过多子流/多用户/多种子凑足 `6–8` 个并发槽位，禁止只挂 1–2 个槽位跑冷启动或孤立单流。
3. **2-Wave 异步重叠与 H100 显存黄金带（`48–62 GiB`）**：保留 `resident_engine.py` `need_student` 双波次 API 重叠（`wave_cap = (num_slots + 1) // 2`）；微批上限默认锁定 `max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`；冻结前向提取响应切片必须 `.clone()` 后立即 `del logits`；**禁止**在训练期常驻预加载 `ArmoRM` 等重型奖励模型。
4. **严禁常驻循环内高频 `torch.cuda.empty_cache()`**：常驻进程内仅保留 `del` + `gc.collect()`，禁止在训练轮间或评测每批保存间隙频繁调用 `empty_cache()`（否则会退还 PyTorch 显存缓存池导致 `nvidia-smi` 跌近 `24,576 MiB` 触发 Guard 误杀）；所有外部 API 裁判均在 CPU 节点与 `--eval_mode gen_only` 解耦运行。
5. **监督器状态读取竞态防护**：任何读取 `_gpu_guard/` 下 `status.json` / `config.json` / `summary.json` 的路径一律调用 `pref_sdpo.gpu_guard.read()`（内置原子 `os.replace` 瞬时竞态重试），禁止裸写 `json.loads(path.read_text())`。
6. **编码前必读基线**：动工前必须阅读 [Stage M0g 结论](experiment_steps/Stage_M0g_resident_batched_engine/03_conclusion.md) 第 3–4 节参数模板，并在交付前核对单方法与混合池的并发槽位及显存配置。
