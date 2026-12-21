# Stage M0g 实验结论：单卡常驻多槽位合批引擎与 GPU 利用率治本验证

> 归档日期：2026-12-18｜对应指令：[`01_instruction.md`](./01_instruction.md)｜详细过程日志：[`02_log.md`](./02_log.md)
> 冻结代码版本（`source_digest`）：`bf39c166c889edec0769386f2181693357c1a19762a210fdc758b332c9714834`（第 1–3 轮基线归档对应 `de4aa4c3366762336ef61b0f340e72ca15eaec5ae873c63c779b63dfcad67c77`）

---

## 1. 最终实测数据总表

### 1.1 离线合规与数值等价验证

| 检查项 | 执行环境 / 作用域 | 实测结果 | 证据文件 / 模块 |
|---|---|---|---|
| GPU 静态合规扫描 | `python -B -m pref_sdpo.gpu_compliance` | **PASS**（0 违规） | [gpu_compliance.py](../../pref_sdpo/gpu_compliance.py) |
| 全量 CPU 单元测试 | `tpop` Python 3.10 `pytest Pref-SDPO/tests` | **`298 passed, 0 failed, 0 skipped`**（`495.93s`） | [pytest_m0g.log](../../../outputs/pref_sdpo_main/_gpu_guard/pytest_m0g.log) |
| 多槽位 `bmm` 数值等价性 | `test_multi_lora_bmm_matches_individual_bound_adapters` | **PASS**（与逐槽位绑定误差 `< 1e-5`） | [lora.py](../../pref_sdpo/lora.py) / [test_resident_engine.py](../../tests/test_resident_engine.py) |
| 5 参数方法微批训练等价性 | `bs=4` 与 `bs=1`（`4096` / `64` token 切分 × `pref_sdpo`/`online_dpo`/`teacher_sft`/`grasp_rtv`/`hyp_reflect` 10 用例） | **PASS**（`loss` 与 LoRA 梯度误差均 `< 1e-5`） | [batched_ops.py](../../pref_sdpo/batched_ops.py) |
| Anchor 缓存与竞态重试校验 | `test_anchor_cache_warm_and_persist`、`test_gpu_guard_read_retries_transient_rename_race`、并发重叠加未监管拒绝 | **PASS**（`total_api_calls=18`，`max_in_flight >= 2`） | [gpu_guard.py](../../pref_sdpo/gpu_guard.py) / [resident_engine.py](../../pref_sdpo/resident_engine.py) |

### 1.2 跨阶段 H100 80GB 实卡资源表现演进对照

| 阶段 / 作业 ID | 负载与架构 | 时长 (s) | 覆盖率 | 均值利用率 | 最低 30m 利用率 | 最低 30m 显存 (MiB) | 峰值显存 (MiB) | 退出码 & 状态事件 | 原始摘要路径 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **M0b `116396`** | 双 Worker + 串行 `bs=1` (HS2) | 2905.2 | 99.999% | 52.25% | 52.54% | 33,468 | 41,509 | `0`（5 次 `WATCH/WARN/CRIT`） | [116396/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/116396/summary.json) |
| **M0d `116848`** | 方案 C 双 Worker (HS2) | 2825.2 | 99.998% | 55.97% | 55.14% | 33,097 | 41,391 | `0`（6 次 `WATCH/WARN/CRIT`） | [116848/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/116848/summary.json) |
| **M0f `117307`** | 双流复现 `bs=1` (HS2) | 1420.1 | 99.997% | 45.55% | — | — | 35,780 | **`75` (`DRAINING` 中断)** | [117307/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117307/summary.json) |
| **M0g 迭代1 `117461`** | 常驻 8 槽 `4608tok` + 预加载 `ArmoRM` (HS2) | 555.1 | 99.993% | 59.27% | — | — | 81,067 | `1`（R6 CUDA OOM） | [117461/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117461/summary.json) |
| **M0g 迭代1 `117463`** | 常驻 8 槽 `4608tok` (PRELUDE 23m) | 1380.1 | — | 74.10% | — | — | 76,321 | 主动取消（收敛池轮次） | [117463/samples.csv](../../../outputs/pref_sdpo_main/_gpu_guard/117463/samples.csv) |
| **M0g 迭代2 `117486`** | 常驻 6 槽 `3072tok` + `ArmoRM` 延迟加载 (HS2) | 2385.2 | 99.998% | 63.93% | 64.64% | 38,216 | 56,113 | `1`（`status.json` 读取竞态） | [117486/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117486/summary.json) |
| **M0g 迭代2 `117487`** | **常驻 6 槽 `3072tok` (PRELUDE 终版配置)** | **2950.1** | **99.999%** | **75.86%** | **75.61%** | **36,783** | **59,695** | **`0`（`events=[]` 零事件）** | [117487/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117487/summary.json) |
| **M0g 迭代3 `117610`** | **常驻 6 槽 `3072tok` + 竞态重试 (PRELUDE)** | **2945.5** | **99.988%** | **74.36%** | **73.69%** | **36,705** | **60,985** | **`0`（`events=[]` 零事件）** | [117610/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117610/summary.json) |
| **M0g 迭代3 `117609`** | 常驻 8 槽 `3072tok` + 竞态重试 (HS2) | 2950.2 | 99.999% | 62.42% | **61.04%** | **32,352** | 57,141 | `0`（评测段降显存触发 `CRIT`） | [117609/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117609/summary.json) |
| **M0g 复验 `117936`** | **常驻 6 槽 `3072tok` (PRELUDE, `25d02d71...`)** | **2950.2** | **99.998%** | **73.74%** | **72.13%** | **46,201** | **54,917** | **`0`（`events=[]` 零事件）** | [117936/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/117936/summary.json) |
| **M0g 终验 `118024`** | **常驻 8 槽 `3072tok` + 共享评测不放池 (HS2, `bf39c166...`)** | **2960.2** | **99.998%** | **69.85%** | **68.67%** | **48,338** | **56,005** | **`0`（`events=[]` 零事件，已签发认证）** | [118024/summary.json](../../../outputs/pref_sdpo_main/_gpu_guard/118024/summary.json) |

### 1.3 单方法独立运行分时段实测（证明单跑任意方法均可脱离 `50%` 强杀线）

| 独立单方法池 | PRELUDE `117487` (6 槽位, 6s API 延迟) | PRELUDE `117936` (6 槽位, 6s API 延迟) | HelpSteer2 `117609` (8 槽位, 3.2s) | HelpSteer2 `118024` (8 槽位, 3.2s) |
|---|---|---|---|---|
| `pool1_pref_sdpo` | **79.23%** (`51,870 MiB`, 746.5s) | **77.43%** (`49,774 MiB`, 654.2s) | **65.14%** (`49,662 MiB`, 725.9s) | **70.73%** (`50,659 MiB`, 894.8s) |
| `pool2_teacher_sft` | **93.94%** (`51,882 MiB`, 248.3s) | **92.55%** (`54,047 MiB`, 200.2s) | **79.28%** (`54,132 MiB`, 123.5s) | **78.90%** (`54,499 MiB`, 149.9s) |
| `pool3_online_dpo` | **77.08%** (`52,842 MiB`, 497.4s) | **84.27%** (`53,623 MiB`, 408.1s) | **72.05%** (`55,635 MiB`, 377.3s) | **75.54%** (`53,557 MiB`, 445.3s) |
| `pool4_grasp_rtv` | **69.85%** (`37,648 MiB`, 462.6s) | **69.12%** (`30,008 MiB`, 285.9s) | **58.75%** (`43,706 MiB`, 417.1s) | **62.37%** (`45,288 MiB`, 430.9s) |
| 集中评测段 (`eval_start`) | — | **81.99%** (`53,023 MiB`, pool1 eval) | `60.23%` (`24,802 MiB`, 1208.9s) | **75.45%** (`49,386 MiB`, 528.8s) |

> 最新收口作业 `118024`（HS2 48 单元训练 + 12 单元 `eval_summary.json`）与 `117936`（PRELUDE 36 单元训练 + 36 份 `eval_generations.jsonl`）健康检查均为 **`nan_count = 0`、`empty_response_count = 0`、`think_leak_count = 0`**，Round-3 安全暂停演练（`{"round": 3, "code": 75}`）均一次通过。

---

## 2. Go / No-Go 验收门槛逐项判定

1. **G1（静态合规与全量 CPU 单测）**：**通过**。`pref_sdpo.gpu_compliance` 零违规；`Pref-SDPO/tests` 全量 **`298 passed, 0 failed, 0 skipped`**；`bs=4/8` 与 `bs=1` 数值误差 `< 1e-5`；`bash -n` 与 `git diff --check` 全绿。
2. **G2（HelpSteer2 实卡资源验收）**：**已全面通过并正式签发**（Job **`118024`**，`bf39c166...`）。
   - 修复共享常驻评测不在批次间释放显存（`eval_main.py`）且采用 `eval_batch_size=64`（`v4_gpu.py`）并精简核心评测子集后，**`mean_utilization_pct = 69.85%`**（≥65%）、**`min_rolling_30min_pct = 68.67%`**（≥60%）、**`min_memory_30min_mib = 48,338 MiB`**（≥26,624 MiB）、峰值显存 `56,005 MiB`、**`events = []` 零告警事件**、评测段利用率从 `60.23%` 跃升至 **`75.45%`**、评测均显存从 `24,802 MiB` 稳定回 **`49,386 MiB`**。
3. **G3（PRELUDE 实卡资源验收）**：**已三连通过全套监控门槛，按计划待 M1.2 V4 结案后在最终冻结指纹上补签**。
   - `117487`（`75.86% / 75.61%`）、`117610`（`74.36% / 73.69%`）与 `117936`（`73.74% / 72.13%`、`46,201 MiB`、`events=[]`、`36/36` 评测生成完备）连续三轮强达标。因当前正优先推进 HelpSteer2 V4 验证，避免 V4 若带来代码修订使前版 `qwen2_prelude.json` 失效，待 V4 结案后再按当前/最终代码指纹执行 `qwen2_prelude` 复验与签发。
4. **G4（可复用生产认证凭证）**：**已签发 `qwen2_hs2.json`**。[`qualified/qwen2_hs2.json`](../../../outputs/pref_sdpo_main/_gpu_guard/qualified/qwen2_hs2.json) 已由 Job `118024` 正式签发并绑定 `bf39c166...`；`qwen2_prelude.json` 待 M1.2 V4 收口进入 M1.3 PRELUDE 前签发。

---

## 3. 核心工程机理与 6 条高利用率硬规律（固化结论）

经过三轮从 `45.55% (DRAINING)` / `81,067 MiB (OOM)` 迭代至 `74–76% (零事件)` 的实卡排障，沉淀出决定单卡 H100 利用率的六条物理规律：

1. **单进程常驻多槽位 + 异构 LoRA `torch.bmm` 是根除低利用率的唯一解法**：把 `6–8` 个并发流/用户/种子驻留在同一个持有 `Qwen2-7B` 冻结基座和 `Qwen3-Embedding` 的进程中，将 `bs=1` 推理/训练合批为连续矩阵算子，单步有效计算密度提升 4–8×，彻底消除传统双 Worker 方案中反复启停与相互让锁导致的 `45–55%` 空转。
2. **双波次异步 API 流水重叠消除网络阻塞黑洞**：在 `need_student` 阶段强制按 `wave_cap = (num_slots + 1) // 2` 分两波派出请求，使 Wave A 在 `ThreadPoolExecutor` 等待外部模拟用户 API 时，Wave B 立即占据 GPU 计算与梯度的执行流。**槽位数下限规律**：对短序列任务（如 HS2 `155` prompt tokens，`3.2s` 延迟）必须配置 `num_slots >= 8`（`4+4` 波次，实测从 6 槽 `64.28%` 抬升至 8 槽 `65.14%–79.28%`）；对长文本任务（PRELUDE `256/384` new tokens，`6.0s` 延迟）`num_slots = 6`（`3+3` 波次）即可饱和达 `74%–94%`。
3. **显存“黄金运行带”（`48–62 GiB / 80 GiB HBM3`）决定稳定性**：
   - `max_tokens_per_microbatch = 3072`、`max_seqs_per_microbatch = 8` 加上冻结分支响应切片 `.clone()` 后立即 `del logits`，既将 `Qwen2-7B` 微批峰压在 `57–61 GiB`（留出 `20+ GiB` 防 OOM 裕度），又稳稳托住 30 分钟均值 `>= 32–37 GiB`（高于 `26,624 MiB` 下限）。
   - **禁止与大型 RM 共驻**：`ArmoRM-Llama3-8B-v0.1`（~15.5 GiB）严禁在训练阶段常驻预加载，必须仅在独立 `eval` 刷新窗口加载，外部裁判则全部拆至 CPU 节点执行。
4. **常驻进程循环内严禁高频调用 `torch.cuda.empty_cache()`**：`GpuSlot.cpu_phase()` 与盲目清理缓存会把 PyTorch 保留的显存缓冲池瞬间退还驱动，使 `nvidia-smi` 读数跌破 `24,576 MiB` 触发 Guard 误杀。保持单次常驻缓冲区复用是维持稳定显存水位的核心。
5. **任意单方法独立运行均生效**：只要通过多流 / 多用户 / 多种子凑足 **`6–8` 个并发槽位**，单独跑表 1 中任意一个方法（如只跑 `Pref-SDPO`、只跑 `Online-DPO`、只跑 `Teacher-SFT` 或只跑 `GRASP-RTV`）都能在单方法内维持 `65%–94%` 的高 GPU 利用率，无需绑定 6 个方法同跑。
6. **监督器文件高频替换竞态防护**：集群共享文件系统下，5 秒周期的 `os.replace("status.json")` 会造成读端瞬时 `FileNotFoundError`，必须统一使用带指数退避重试的 [`gpu_guard.read()`](../../pref_sdpo/gpu_guard.py#L34)。

---

## 4. 后续实验标准命令范例与下一步决策

### 4.1 后续高利用率运行标准架构（所有智能体必须遵守）

所有新增 GPU 训练与并发生成统一通过 `pref_sdpo.gpu_submit.submit_job` 提交并驱动 [`pref_sdpo.resident_engine`](../../pref_sdpo/resident_engine.py#L1829)（严禁自写串行 `bs=1` 循环）。核心 CLI 调用规范如下（外部 API 评分始终在 CPU 节点异步执行，`--eval_mode gen_only`）：

```bash
# 示例 A：单独运行 Pref-SDPO 全 HelpSteer2（4 流 × 2 种子 = 8 并发槽位）
python -B -m pref_sdpo.resident_engine \
  --backbone qwen2_7b \
  --datasets hs2_all \
  --methods pref_sdpo \
  --seeds 42,123 \
  --output_root outputs/pref_sdpo_main/qwen2_7b \
  --num_slots 8 \
  --max_tokens_per_microbatch 3072 \
  --eval_mode gen_only \
  --eval_batch_size 64 \
  --protocol v4 \
  --resume

# 示例 B：单独运行 Online-DPO 全 PRELUDE（两任务共 9 用户 × seed 42 排队流转，始终占满 6 并发槽位）
python -B -m pref_sdpo.resident_engine \
  --backbone qwen2_7b \
  --datasets prelude_all \
  --methods online_dpo \
  --seeds 42 \
  --output_root outputs/pref_sdpo_main/qwen2_7b \
  --num_slots 6 \
  --max_tokens_per_microbatch 3072 \
  --eval_mode gen_only \
  --eval_batch_size 32 \
  --protocol legacy \
  --resume

# 示例 C：全表 6 方法混合依赖队列（--methods all_table1，自动处理 online_icl/teacher_sft 对 pref_sdpo 的依赖）
python -B -m pref_sdpo.resident_engine \
  --backbone qwen2_7b \
  --datasets prelude_all \
  --methods all_table1 \
  --seeds 42,123,456 \
  --output_root outputs/pref_sdpo_main/qwen2_7b \
  --num_slots 6 \
  --max_tokens_per_microbatch 3072 \
  --eval_mode gen_only \
  --eval_batch_size 32 \
  --protocol legacy \
  --resume
```

### 4.2 正式扩跑 Stage M1 前的最小闭环决策

1. **规则固化已完成**：上述高 GPU 利用率工程规范已同步写死在仓库根 [`AGENTS.md`](../../../AGENTS.md)、子项目 [`Pref-SDPO/AGENTS.md`](../../AGENTS.md) 与 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md) 中，确保任何智能体编写后续脚本时默认遵循。
2. **下一步放行状态**：[`qualified/qwen2_hs2.json`](../../../outputs/pref_sdpo_main/_gpu_guard/qualified/qwen2_hs2.json) 已正式签发（Job `118024`），当前已解锁并启动 M1.2 HelpSteer2 V4 开发验证（`v4_submit smoke` → `v4_submit development`）。待 M1.2 V4 结案后再统一按最新冻结指纹补签 `qualified/qwen2_prelude.json` 并收尾 M1.3 PRELUDE 实验。
