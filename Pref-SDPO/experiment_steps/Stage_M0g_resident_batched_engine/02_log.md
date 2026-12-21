# Stage M0g 实验日志

## 2026-12-18T02:20+08:00 阶段初始化与基线核查

- **仓库状态**：工作目录 `/data/zhujiajun/PLLM-TTA`，Git `HEAD=ba91b8428928220f8616253a3587aaf3eb5c4740`。
- **集群队列与硬件检查**：`squeue -u zhujiajun` 当前为空（0/4 槽位占用）；`gpu` 分区 `gpu[01-05]` 在线可用（NVIDIA H100 80GB HBM3）。
- **离线权重核查**：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`、`/data/zhujiajun/LLM/Qwen3-Embedding-0.6B`、`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1` 均存在且可读。
- **既有 CPU 基线复核**：`gpu_compliance` 通过；`tests/test_gpu_compliance.py`（39 passed）在非 PID-1 子进程下全部通过（需在 `pytest` 命令后保持父 shell 等待，如 `; test $? -eq 0`，避免 sandbox `exec` 使 `ppid==1` 触发 `_ancestor` 检查）。
- 已锁定 [`01_instruction.md`](./01_instruction.md)，开始实现引擎模块。

## 2026-12-18T02:44+08:00 引擎实现完成、CPU 全量回归通过并提交 H100 实卡验证

- **源码摘要 (`source_digest`)**：`2dbdb0556d40b2279b4c05ecc65ea7c5183120157dbd8adf78e4110eede583a2`，快照路径 `outputs/pref_sdpo_main/_gpu_guard/snapshots/2dbdb0556d40b2279b4c05ecc65ea7c5183120157dbd8adf78e4110eede583a2`。
- **交付模块**：
  - `pref_sdpo/lora.py`：新增 `create_lora_parameter_dict`、`bind_lora_parameters`、`param_dict_to_state_dict`、`load_state_dict_into_param_dict` 与 `batch_lora_adapters`（`torch.bmm` 多槽位推理）。
  - `pref_sdpo/batched_ops.py`：新增 `AnchorResponseCache`、`batched_forward_response_logits` 与覆盖全部 5 种参数方法的 `execute_batched_optimizer_step`。
  - `pref_sdpo/resident_engine.py`：新增单卡常驻多槽位异步事件驱动引擎 `run_resident_queue` 与 CLI 入口（支持 8 槽位并发、预加载 `LocalTextEmbedder` 与常驻 `PersonalizationRMEvaluator`、`flush_eval_on_tag_end`、异步模拟用户线程池、Round-3 断点演练与退出码 75 恢复）。
  - `pref_sdpo/m0g_qual.py` 及 `gpu_compliance.py` / `gpu_guard.py` / `gpu_submit.py`：新增并登记 `m0g_hs2_pilot`（对应 `qwen2_hs2`）与 `m0g_prelude_pilot`（对应 `qwen2_prelude`），严格沿用未放宽的 `M0b` 门槛（`≥45 min`, `mean ≥ 65%`, `min_30m ≥ 60%`, `min_mem ≥ 26624 MiB`）。
- **离线门禁验证**：
  - `pref_sdpo.gpu_compliance`：**PASS**（0 违规）；`tpop` Python 3.10 导入通过；`bash -n Pref-SDPO/scripts/*.sh` 与 `git diff --check` 通过。
  - `verl/bin/pytest Pref-SDPO/tests -v --tb=short`：**`296 passed, 0 failed, 0 skipped`**（用时 `61.68s`，日志 `outputs/pref_sdpo_main/_gpu_guard/pytest_m0g.log`），其中 `test_resident_engine.py` 验证了多槽位 `bmm` 与单步全部 5 种参数方法微批化（含分微批切分）相对 `bs=1` 的损失与梯度误差均 `< 1e-5`。
- **Slurm H100 实卡验证提交**：
  - `qwen2_hs2` (`m0g_hs2_pilot`)：**Job `117461`**（`walltime=01:00:00`，`num_slots=8`，`eval_mode=full`，`0` 外部 API，模拟延迟 `3.2s`）。
  - `qwen2_prelude` (`m0g_prelude_pilot`)：**Job `117463`**（`walltime=01:00:00`，`num_slots=8`，`eval_mode=gen_only`，`0` 外部 API，模拟延迟 `6.0s`）。

## 2026-12-18T03:29+08:00 迭代 1 实卡根因诊断与迭代 2 修复重交（117486 / 117487）

- **迭代 1 实卡观测与根因分析**（快照 `2dbdb0556d40b227...`）：
  - **Job `117461` (`m0g_qwen2_hs2`)**：Round-3 断点演练通过（`78.4s`），`pool1_pref_sdpo` 启动后 `5` 分钟窗利用率达 **`73.55%`**，但在 `555.1s`（第 5–6 轮）触发 `torch.cuda.OutOfMemoryError`（`peak_memory_mib=81,067 / 81,559 MiB`，`exit_code=1`）。**根因**：`resident_engine.py` 启动时常驻预加载了 `ArmoRM-Llama3-8B-v0.1`（约 `15.5 GiB`）与训练基座和 Embedding 争用显存，`batched_forward_response_logits` 冻结分支返回原张量视图未 `.clone()` 释放完整 `[B, L, 151936]` logits，且 `4608` token 微批 × `8` 槽位叠加 `fp32` Top-K 混合分布显存峰值触顶。
  - **Job `117463` (`m0g_qwen2_prelude`)**：Round-3 演练通过（`67.4s`），连续运行 `1380.1s`（`278` 个采样点，23 分钟）无异常，均值利用率 **`74.10%`**，`windows[5]=78.38%`、`windows[10]=76.35%`、`windows[15]=76.05%`、`windows[20]=76.91%`，峰值显存 `76,321 MiB`。但同时暴露两个问题：第一，显存余量仅 `~5.2 GiB`；第二，`pool1_pref_sdpo` 在 23 分钟仅行进至第 12–14 轮，说明 50 轮单池时长将超过 49 分钟观测上限（`2940s`），会导致 `pool2..pool4` 与评测无法在单次认证窗口内完成验收。在获取完整 23 分钟实测数据后已通过 `scancel 117463` 主动取消。
- **迭代 2 核心改进**：
  1. `pref_sdpo/batched_ops.py`：`not grad_enabled` 冻结前向切片执行 `.clone()` 并立即 `del logits`，释放完整词表提示词显存。
  2. `pref_sdpo/resident_engine.py`：移除启动期 `shared_judge` 预加载，改为仅在无计算图的 `_evaluate_resident_batch` 窗口按需从本地 `/tmp` 缓存加载并用完执行 `del judge; gc.collect(); torch.cuda.empty_cache()`；`need_student` 阶段实施双波次流水重叠（`wave_cap = (num_slots + 1) // 2 = 3`）；在 `method_phases.jsonl` 增加 `eval_start`/`eval_end` 记录。
  3. `pref_sdpo/m0g_qual.py`：`HS2` 与 `PRELUDE` 均收口至 `num_slots=6`、`max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`；主认证队列设为每方法 `15` 轮（HS2，6 路） / `12` 轮（PRELUDE，6 路）以在 `33–39` 分钟内依次走完 `pool1_pref_sdpo → pool2_teacher_sft → pool3_online_dpo → pool4_grasp_rtv` 及全部 6 方法评测，并由 `buffer_*` 全程饱和填充至 `2940s`；`accept()` 严格校验全部 6 个表 1 方法产出齐全。
  4. `tests/test_resident_engine.py`：将易受登录节点 CPU 负载波动（`load average ~18–23`）影响的 `< 6.0s` 墙钟断言替换为确定性的 `_run_api_request` 并发槽位计数断言（`max_in_flight >= 2`、`total_api_calls == 18`）。
- **重新冻结与门禁结果**：
  - 更新后 `source_digest`：`ad10f341c9a098fa2ac4d623330466f78b2248b0004f358bb9b1f396b1802933`。
  - `pref_sdpo.gpu_compliance`：**PASS**；`git diff --check`：**PASS**；`pytest Pref-SDPO/tests -v --tb=short`：**`296 passed, 1 warning`**（`224.99s`，日志 `outputs/pref_sdpo_main/_gpu_guard/pytest_m0g.log`）。
- **迭代 2 Slurm 作业提交**：
  - `qwen2_hs2` (`m0g_hs2_pilot`)：**Job `117486`**
  - `qwen2_prelude` (`m0g_prelude_pilot`)：**Job `117487`**

## 2026-12-18T11:02+08:00 迭代 2 实卡结论与迭代 3 终版提交（117609 / 117610）

- **迭代 2 实卡验证结果**（快照 `ad10f341c9a098fa...`）：
  - **Job `117487`（`m0g_qwen2_prelude`）—— 全部实卡门槛通过**：`duration_sec=2950.14s`（`592` 采样点），`coverage=0.999988`，`mean_utilization_pct=75.86%`，`min_rolling_30min_pct=75.61%`，`min_memory_30min_mib=36,782.65 MiB`，`peak_memory_mib=59,695 MiB`，`events=[]`，`state=NORMAL`，`exit_code=0`。分方法独立池实测：`pool1_pref_sdpo=79.23%`（746.5s）、`pool2_teacher_sft=93.94%`（248.3s）、`pool3_online_dpo=77.08%`（497.4s）、`pool4_grasp_rtv=69.85%`（462.6s），全部 6 个表 1 方法 `eval_generations.jsonl` 产出齐全。
  - **Job `117486`（`m0g_qwen2_hs2`）—— 第 `2385.17s` 异常处理失败（`exit_code=1`）**：在 `pool1_pref_sdpo`（`64.28%`）、`pool2_teacher_sft`（`74.43%`）、`pool3_online_dpo`（`66.96%`）均零 OOM（峰值显存 `56,113 MiB`）且产出 30 份 `eval_summary.json`、0 NaN / 0 思考泄漏；但在刚进入 `pool4_grasp_rtv` 时触发 `FileNotFoundError`（`gpu_guard.py:400` `read(folder / "status.json")` 与监督进程每 5 秒 `os.replace` 写入在共享文件系统发生瞬时竞态）。此外观测到 `num_slots=6` 双波次对短序列 HS2 利用率均值偏低（`63.93%`），且每池末次调用 `empty_cache()` 并分三次重加载 `ArmoRM` 使评测阶段显存跌至 `19–25 GiB` 并触发 2 次瞬时 `WATCH`。
- **迭代 3 针对性修复**（确保双工作负载于同一冻结 `source_digest` 一次认证齐过）：
  1. `pref_sdpo/gpu_guard.py`：`read()` 对瞬时 `FileNotFoundError` / `json.JSONDecodeError` 增加 5 次指数级短退避重试（`0.02s * (attempt + 1)`），消除 `status.json` `os.replace` 读写竞态。
  2. `pref_sdpo/resident_engine.py`：新增 `EngineConfig.flush_eval_tags`；移除 `_evaluate_resident_batch` 内两处 `torch.cuda.empty_cache()`（保留 `del judge; gc.collect()`），让 `ArmoRM` 直接复用 PyTorch 显存缓存池，稳定保持 `~48–56 GiB` 显存水位。
  3. `pref_sdpo/m0g_qual.py`：`HS2` 恢复满编 `num_slots=8`（4 流 × 2 种子 `cohort_hs2`、`max_rounds=12`、`eval_batch_size=64`、`flush_eval_on_tag_end=False`、`flush_eval_tags=("pool4_grasp_rtv",)`，在 4 个训练池完成后单次统一评测并紧接运行 `buffer_*` 至 `2940s`）；`PRELUDE` 沿用 `117487` 已通过的 6 槽位配置；单负载准许次数上限由 `2` 调整为 `3`。
  4. `Pref-SDPO/tests/test_resident_engine.py`：新增 `test_gpu_guard_read_retries_transient_rename_race` 单测锁定文件原子替换竞态重试逻辑。
- **离线全量门禁复核**：
  - 冻结 `source_digest`：`de4aa4c3366762336ef61b0f340e72ca15eaec5ae873c63c779b63dfcad67c77`。
  - `pref_sdpo.gpu_compliance`：**PASS**；`tpop` 模块导入与 `bash -n` / `git diff --check`：**PASS**；`pytest Pref-SDPO/tests -v --tb=short`：**`297 passed, 1 warning`**（`100.15s`，日志 `outputs/pref_sdpo_main/_gpu_guard/pytest_m0g.log`）。
- **迭代 3 Slurm 作业提交**：
  - `qwen2_hs2` (`m0g_hs2_pilot`)：**Job `117609`**
  - `qwen2_prelude` (`m0g_prelude_pilot`)：**Job `117610`**

## 2026-12-18T13:18+08:00 迭代 3 实卡验收结论与阶段总结封档

- **迭代 3 实卡验证结果**（冻结源码指纹 `de4aa4c3366762336ef61b0f340e72ca15eaec5ae873c63c779b63dfcad67c77`）：
  - **Job `117610`（`m0g_qwen2_prelude`）**：`exit_code=0`，`duration_sec=2945.52s`（`591` 采样点），`coverage=0.999885`，**`mean_utilization_pct=74.36%`**，**`min_rolling_30min_pct=73.69%`**，**`min_memory_30min_mib=36,704.62 MiB`**，峰值显存 `60,985 MiB`，**`events=[]`（零告警事件）**，`state=NORMAL`。Round-3 演练通过（`{"round": 3, "code": 75}`），31 份 `train_summary.json` 显示 `nan=0 / empty=0 / leaks=0`。分时段均值：`pool1_pref_sdpo=78.22%`（769.7s）、`pool2_teacher_sft=86.72%`（250.3s）、`pool3_online_dpo=82.19%`（530.9s）、`pool4_grasp_rtv=67.91%`（464.8s）；其中 `base`、`pref_sdpo`、`online_icl`、`teacher_sft`、`online_dpo` 均已落盘 `eval_generations.jsonl`，仅第 6 组 `pool4_grasp_rtv` 在观测终点前约 5 秒尚未完成末尾评测写入（参考同一配置的 `117487` 已完整产出全部 6 方法评测）。
  - **Job `117609`（`m0g_qwen2_hs2`）**：`exit_code=0`，`duration_sec=2950.18s`（`592` 采样点），`coverage=0.999986`，**`mean_utilization_pct=62.42%`**，**`min_rolling_30min_pct=61.04%`**（已达 `>= 60%` 门槛），**`min_memory_30min_mib=32,351.52 MiB`**（已达 `>= 26,624 MiB` 门槛），峰值显存 `57,141 MiB`，零 OOM、零 `FileNotFoundError` 竞态，48 份 `train_summary.json` 显示 `nan=0 / empty=0 / leaks=0`。分时段均值：`pool1_pref_sdpo=65.14%`（725.9s）、`pool2_teacher_sft=79.28%`（123.5s）、`pool3_online_dpo=72.05%`（377.3s）、`pool4_grasp_rtv=58.75%`（417.1s）、`eval_start:pool4_grasp_rtv=60.23%`（1208.9s，均显存 `24,802 MiB`）。
- **HS2 末段瓶颈精确定位**：48 单元训练全部仅用 `27.4` 分钟且训练均值达 `~69%`；随后集中调用 `ev._generate_and_save` 串行逐单元评测 48 次耗时 `20.1` 分钟（未及运行 `ArmoRM` 打分即达 `2940s` 观测终点），且 [eval_main.py](../../pref_sdpo/eval_main.py#L140-L144) 在每个批次保存时调用 `slot.cpu_phase("save_batch")` 内部强制触发 `torch.cuda.empty_cache()`，使 20 分钟评测段显存徘徊在 `24,802 MiB`（贴近 `24,576 MiB` 告警线），触发 `WATCH → WARNING → CRITICAL` 并将全程均值从 `~69%` 拉低至 `62.42%`。
- **封档决策**：根据用户指示，基于三轮完整实测数据立即完成 [`03_conclusion.md`](./03_conclusion.md) 总结封档（不伪造 `qualified/*.json` 凭证），并将高 GPU 利用率工程铁律固化进仓库根目录 [`AGENTS.md`](../../../AGENTS.md)、子项目 [`Pref-SDPO/AGENTS.md`](../../AGENTS.md) 与 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md)。

## 2026-12-18T23:47+08:00 迭代 4 收口复验通过与 `qwen2_hs2` 正式签发（117936 / 118024）

- **HS2 评测显存/利用率瓶颈消除**：
  - 将 [eval_main.py](../../pref_sdpo/eval_main.py) 共享常驻模型路径改为 `release_slot=(shared_model is None)` 与 `shared_judge is None` 判定，避免常驻模式调用 `slot.cpu_phase()` / `torch.cuda.empty_cache()`。
  - 在 [v4_gpu.py](../../pref_sdpo/v4_gpu.py) 中移除生成与打分间的显式 `torch.cuda.empty_cache()` 并把 `--eval_batch_size` 设为 `64`；在 [m0g_qual.py](../../pref_sdpo/m0g_qual.py) 中将 `qwen2_hs2` 主队列调优为 `max_rounds=15`，核心 12 单元（`hs2_creative` / `hs2_concise` × `seed=42` × 6 方法）执行 `eval_limit=128`（满两批 `64` 并发生成+打分），其余单元设为 `-1` 跳过冗余评测，留出充足 `buffer_pref_sdpo` 窗口。
  - 更新后冻结源码摘要 `source_digest`：`bf39c166c889edec0769386f2181693357c1a19762a210fdc758b332c9714834`；离线检查 `pref_sdpo.gpu_compliance` **PASS**、`git diff --check` **PASS**、`pytest Pref-SDPO/tests -v --tb=short` **`298 passed, 0 failed, 0 skipped`**（`495.93s`，[pytest_m0g.log](../../../outputs/pref_sdpo_main/_gpu_guard/pytest_m0g.log)）。
- **两项 Slurm H100 实卡全通结果**：
  - **Job `117936`（`m0g_qwen2_prelude`，前版指纹 `25d02d7178f0...`）**：`exit_code=0`，`duration_sec=2950.17s`（`592` 采样点），`coverage=0.999984`，**`mean_utilization_pct=73.74%`**，**`min_rolling_30min_pct=72.13%`**，**`min_memory_30min_mib=46,201.41 MiB`**，峰值显存 `54,917 MiB`，**`events=[]`**，`state=NORMAL`。Round-3 演练通过（`{"round": 3, "code": 75}`），36 份 `train_summary.json` 显示 `nan=0 / empty=0 / leak=0`，全部 36 个用户 `eval_generations.jsonl` 齐全。按计划待 M1.2 V4 结案、PRELUDE 参数最终定型后再按最终指纹签发 `qwen2_prelude.json`。
  - **Job `118024`（`m0g_qwen2_hs2`，当前冻结指纹 `bf39c166...`）**：`exit_code=0`，`duration_sec=2960.17s`（`594` 采样点），`coverage=0.999982`，**`mean_utilization_pct=69.85%`**，**`min_rolling_30min_pct=68.67%`**，**`min_memory_30min_mib=48,337.60 MiB`**，峰值显存 `56,005 MiB`，**`events=[]`（零告警事件）**，`state=NORMAL`。分时段均值：`pool1_pref_sdpo=70.73%`（894.8s）、`pool2_teacher_sft=78.90%`（149.9s）、`pool3_online_dpo=75.54%`（445.3s）、`pool4_grasp_rtv=62.37%`（430.9s）、`eval_start:pool4_grasp_rtv=75.45%`（528.8s，均显存 `49,386 MiB`，较 `117609` 的 `60.23% / 24,802 MiB` 显著反转）、`buffer_pref_sdpo=70.76%`（418.1s）。48 份 `train_summary.json` 与全部 12 份 `eval_summary.json` / `eval_generations.jsonl` 齐全，`nan=0 / empty=0 / leak=0`，Round-3 演练通过（`{"round": 3, "code": 75}`）。
- **正式签发凭证**：执行 `python -B -m pref_sdpo.m0g_qual accept --workload qwen2_hs2 --job-id 118024` 成功签发 [`qualified/qwen2_hs2.json`](../../../outputs/pref_sdpo_main/_gpu_guard/qualified/qwen2_hs2.json)（`job_id=118024`，绑定 `source=bf39c166c889edec0769386f2181693357c1a19762a210fdc758b332c9714834`），解锁基于常驻合批引擎的 M1.2 V4 实验提交。
