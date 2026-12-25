# M1d 动态学生轨迹实验日志

启动时间：2026-12-23 CST（Qwen2-7B-Instruct · HelpSteer2 开发集 · 0 外部 API）

## 执行环境与元信息
- 仓库 HEAD：`4eb4491314de7cb7cf4fdf08065b08636a9ccccb`
- 既有未提交改动（已保留）：`Pref-SDPO/experiment_steps/Stage_M1c_decomp_eval/02_log.md`、`03_conclusion.md`
- 磁盘检查（启动前）：`/data` 可用 `452G`、个人占用 `50G`（≤ `300G`）；`/data2` 可用 `70T`、个人占用 `633G`（≤ `3TB`）
- 锁定文件 SHA-256 核对：`dev.json`、`audit_four_prod.json`、`m1b/report.json`、`m1c/audit.json`、`m1c/report.json` 全数匹配
- 模型分片核对：`Qwen2-7B-Instruct` 与 `ArmoRM-Llama3-8B-v0.1` 各 4 个非空 `.safetensors` 分片完备
- Slurm 队列初始为空
- 输出根目录：`outputs/pref_sdpo_main/_m1d_dynamic_student`

## 过程记录

| 时间（CST） | 步骤、命令与作业号 | 环境、版本、快照及磁盘 | 输出位置与实测进度 | 已耗卡时、token、API | 异常、处理及下一步 |
|---|---|---|---|---|---|
| 2026-12-23 11:45 | 环境核查与代码实现（`gpu_guard.py`、`gpu_submit.py`、`resident_engine.py`、`m1d.py`、`test_m1d.py`） | HEAD `4eb44913...`；`/data` `50G/452G free`，`/data2` `633G/70T free` | 代码已完成，进入离线检查 | 0 卡时 / 0 API | 修复 `_load_diag_tokenizer` 使用 `PreTrainedTokenizerFast`（规避 `from_pretrained` 合规告警） |
| 2026-12-23 12:03 | 离线门禁：`bash -n`、`gpu_compliance`、全量 `pytest`、`m1d audit`、`bench_stage estimate` | `verl` Python 3.12 / `tpop` Python 3.10 | `gpu_compliance` 0 违规；`346 passed, 0 failed, 0 skipped`（58.16s）；基线复算 B=`65.95/67.92`、E=`66.86/69.67` 精确一致；`estimate` 推荐 `eval_batch_size=200`、`rm_batch_size=64`、`num_slots=8` | 0 卡时 / 0 API | 定位 `m1d.audit()` 全量重验耗时约 10m；新增 `fast_audit_check()` 供 GPU `worker` 启动时 `<1s` 校验锁定指纹，并消除 `m1d.audit()` 内重复校验 B 单元 |
| 2026-12-23 12:15 | 重跑门禁并提交独立实卡验收 `python -B -m pref_sdpo.m1d submit-qual` → **`122941`** | `qwen2_hs2_m1d_qual`，限时 `01:00:00`；`347 passed, 0 failed, 0 skipped`（59.11s） | 已提交至 Slurm 队列，进入 `gpu04` 执行 | 预留 ≤1 卡时 / 0 API | 监督器正常启动 |
| 2026-12-23 12:39 | 验收 `122941` 实测诊断与主动止损（`scancel 122941`） | `gpu04`（H100 80GB）；`CANCELLED+`（`00:23:37`） | 完成 R1→R2 存盘及 R2→R5 恢复演练；前 4 个完成单元（F/G × `creative`/`concise`）全部通过 `m1d.verify_train`（`loss_kl_student==0.0`、F `5/42`、G `42/42`）；稳态利用率 **85–90%+**（采样 `62–100%`）、显存 **`52,139–52,259 MiB`** | **实耗 0.394 卡时**（验收上限剩余 `0.606` 卡时）/ 0 API | 根因：`gpu04` 本地暂存 `Qwen2-7B-Instruct` 耗时 **`610.43s`**（M1c 仅 `57.90s`，慢 10.5×），分片加载 `9.4 it/s`，导致前 15m 空转触发 `WATCH→WARNING→CRITICAL`（`required: [116.6%, 52,326 MiB]`），数学上无法达成 65% 全程均值；已优化 `m1d.run_train` 移除无用 `Qwen3-Embedding` 加载并将演练 `save_every` 改为 `5` |

### 实测吞吐与正式阶段预算重估（基于 `122941` R1–R5 实测）
- `OnlineCached`（F，5 轮 / 42 次使用）：`gen=5`, `toks≈968`, `gen_s=2.68s`, `train_s=9.52–11.05s`
- `OnlineFresh`（G，5 轮 / 42 次使用）：`gen=42`, `toks≈8,654`, `gen_s=23.39s`, `train_s=10.03–11.27s`
- 单 seed（8 槽 = 4F + 4G）满批平均约 **`47s/轮`** → 3 seeds × 50 轮训练约 **`1.96 卡时`** + 检查点与 120 项评测约 **`0.65–0.85 卡时`** → 正式阶段合计预计 **`2.6–2.8 卡时`**（远低于 `8.0 卡时` 上限）。
- **待确认事项**：验收规划上限 `1.0 卡时` 已耗 `0.394`（余 `0.606`），第 2 次 49 分钟完整验收需约 `0.83 卡时`（合计验收约 `1.22 卡时`，但验收+正式总量约 `3.9–4.0 卡时` 远低于 `9.0` 规划总上限）。已保留 `122941` 全部证据并暂停提交，等待人工裁决。

| 2026-12-23 15:38 | 用户批准第 2 次完整独立验收；提交 `qwen2_hs2_m1d_qual` → **`123055`** | 源码摘要 `1373eb69...`；`pytest` `347 passed, 0 failed, 0 skipped`（353.59s）；限时 `01:00:00` | `COMPLETED 0:0`（`00:49:11`，`gpu03`） | 实耗 **`0.817 卡时`**（验收累计 `1.211 卡时`）/ 0 API | **验收全项通过**：`duration=2940.17s`（≥2700s）、`coverage=99.998%`（≥99%）、`mean_util=74.99%`（≥65%）、`min_30m_util=69.35%`（≥60%）、`min_30m_mem=45,511 MiB`（≥26,624）、`peak=55,449 MiB`、`state=NORMAL`（启动期短暂 `WATCH` 自动恢复）、`end_observation` 正常退出 `0`；完成 8 槽 R1→R2 存盘/恢复/短评测（`verified.json`）及 `seed_123` 45 轮 + `seed_456` 11 轮负载观测（约 `45s/轮`，正式 24 单元预计 **`2.4–2.6 卡时`**） |
| 2026-12-23 16:59 | 签发 `qwen2_hs2_m1d` 证明（`accept --job-id 123055`）、`PREF_GUARD_STRICT_QUAL=1 preflight` 并提交正式作业 → **`123122`** | 源码摘要 `1373eb69...`；`/data` `450G free`、`/data2` `70T free`；限时 `08:00:00` | 已在 `gpu05` 启动运行 | 预留正式上限 `8.0` 卡时 / 0 API | 进入首个 30 分钟完整窗口复核 |
| 2026-12-23 17:32 | 正式作业 `123122` 首个完整 30m 窗口复核 | `gpu05`（`TIME 32:17`）；`state: NORMAL`（中途短暂 `WATCH` 3m 自动恢复） | `30m`: **`75.96% / 52,894 MiB`**；`5m`: **`83.04% / 53,093 MiB`**；`seed_42` 已至 **R42/50**（`steps=126`, `F gen=42`, `G gen=486`） | 实耗约 `0.54 卡时` / 0 API | 健康推进，预计 ~19:20 CST 完成全部 24 单元训练与 120 项评测 |
| 2026-12-23 18:23 | 正式作业 `123122` 中期进度复核 | `gpu05`（`TIME 1:23:15`）；`state: NORMAL`（零新增事件） | **16/24 单元完成**（`seed_42`、`seed_123` 全毕），`seed_456` 已至 **R11/50**；`30m`: **`82.74% / 57,145 MiB`**，`5m`: **`88.81% / 57,523 MiB`** | 实耗约 `1.39 卡时` / 0 API | 预计 ~31m 后结束训练并转入 120 项开发评测 + `report()` |
| 2026-12-23 19:09 | 正式作业 `123122` 训练完毕，进入批量开发评测 | `gpu05`（`TIME 2:08:57`）；`state: NORMAL` | **24/24 训练单元全部通过 `verify_train`**（120 个待评点）；已完成 `seed_42`（40/120）生成并开始 `seed_123`；`5m`: **`97.93% / 59,541 MiB`**，`30m`: **`83.36% / 56,014 MiB`** | 实耗约 `2.15 卡时` / 0 API | 预计约 20–25m 内完成全部生成、ArmoRM 评分与 `report.json` |
| 2026-12-23 19:41 | 正式作业 `123122` 全部完成并生成 `report.json` | `gpu05`；**`COMPLETED 0:0`**（`02:41:53`）；产物 **`28G`** | 24/24 训练 + 96 曲线评测 + 24 主评测全通（`curve_exceptions: []`）；`coverage=99.999%`, `mean_util=79.45%`, `min_30m=71.79%`, `min_mem=50,141 MiB`, `peak=59,541 MiB`, `state=NORMAL` | 正式 **`2.695 卡时`**（总计含验收 `3.906 卡时`）/ 0 API | 判定结果：`retain_fixed_e`；已编写 [`03_conclusion.md`](03_conclusion.md) 并封档 |
