# Stage A1：双支柱精简系统消融实验指令（Table 2 单表 7 行，封板版）

2026-12-26 精简封板版 · 对应全论文计划 Phase P1 · **单数据集 `HelpSteer2`（全部 4 条偏好流）× 单基座 `Qwen2-7B-Instruct` × 3 seeds** · **前置依赖：`Stage_M2a` `Qwen2-7B` `HelpSteer2` `pref_sdpo` 工程完整性验收通过并封档后启动**

> **跨文档一致性声明**：本指令对齐 [technical_design.md](../../plan/technical_design.md) 与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)（参考 `T-POP` / `MATO` / `GRASP` / `MIRROR` 的顶会消融惯例，将消融聚焦到两大核心创新支柱）：
> 1. **统一单数据集单基座**：`HelpSteer2`（4 流 × 3 seeds × 447 正式留出题），主表双数据集三基座已覆盖泛化性，消融无需重复铺开 `PRELUDE`；
> 2. **正文精简至 1 张表 7 行（`Pref-SDPO (Full)` + 6 个核心变体）**，共 `72` 个训练单元（较原 `207` 单元减少 **65.2%**，模拟用户 API 减少 **70%**）；
> 3. **`w/o Anchor KL`（12 单元，0 API）移至 `Stage A2` E1（正文 Table 4 通用能力保持）**，与其防遗忘动机精准对齐；
> 4. 取消 `Natural EOS Mask`、`LoRA Rank`、`Replay K`、`Freeze Window`、三维探针留一等低边际收益/工程正确性消融（由单测与历史 `M1a/M1d/M1e/M1g` 归档覆盖）。

---

## 一、正文核心消融矩阵（Table 2：单表两区块，共 7 行，72 单元）

统一采用 `Qwen2-7B-Instruct`、`HelpSteer2` 全部 4 条偏好流（`creative`, `concise`, `creative_concise`, `formal_concise`）、`seed ∈ {42, 123, 456}`、50 轮在线交互、447 题正式留出评测。

正文 **Table 2** 汇报学生端 5 指标：**`Crea.↑ | Conc.↑ | 2D↑ | JSR↑ | Quality↑`**（两个讨论段落：`Preference Memory and Compilation` 与 `Dual-Trajectory Preference Internalization`）；记忆编译区块的教师端 `Teacher IF / Teacher JSR` 及增益传导 $\Delta_T, \Delta_S$ 放入附录（0 额外训练，仅对已有终态档案做 `Online-ICL` 推理）并在正文定量引用。

### 1.1 区块一：Preference Memory and Compilation（3 组独立在线交互，3 × 12 = 36 单元）
固定下游蒸馏为冻结版 `Pref-SDPO (E)`，全员在**同为独立在线交互**下运行（`≤ 1,800` 次模拟用户 API）：

| 臂代号 (`arm`) | Table 2 显示名 | 相对 `Pref-SDPO (E)` 的唯一改动 | 验证目标与无混杂因果链 |
|---|---|---|---|
| `E_full` *(复用 M2a)* | **Pref-SDPO (Full)** | 无（`Evidence-Backed Dual-Store` + 闭环编译 + 动态置信） | 完整方法（三阶梯终点） |
| **`A1_M1_legacy_dual_store`** | `w/o Behavioral Evidence & Multi-axis Merge` | `memory_backend = "legacy_dual_store"` | 验证行为证据挂载与多轴归并的联合贡献（针对复合偏好防挤占） |
| **`A1_C1_greedy_fixed_conf`** | `Greedy Compiler + Fixed Confidence` | `compiler_mode = "greedy_k1"` + `use_confidence_weight = False`（$w \equiv 1.0$） | 纯净三阶梯起点（独立在线） |
| **`A1_C0_full_fixed_conf`** | `Full Compiler + Fixed Confidence` | 保留完整闭环编译，仅设 `use_confidence_weight = False`（$w \equiv 1.0$） | 纯净三阶梯中点：`C1 → C0` 隔离闭环编译器贡献，`C0 → Full` 隔离动态置信度贡献（无需在参数内化侧重复做固定轨迹 `w/o Confidence`） |

> *诊断重写（Diagnostic Rewrite）*：不再单独耗卡做正文消融，直接利用 `M2a` `Full` 的 `compile_history.jsonl` 在附录统计重写触发率、重写前后探针/门控通过率及 1–2 个定性案例（明确作为行为描述，不宣称独立因果增益）。

### 1.2 区块二：Preference Internalization（3 组复用 `M2a` 轨迹，0 额外 API，3 × 12 = 36 单元）
严格复用 `Stage_M2a` `Pref-SDPO (E)` 同轮档案、师生轨迹与回放顺序（`protocol="v4"`, `replay_mode="historical_aligned"`, **独立 `anchor_rng`**，**0 模拟用户训练 API**）：

| 臂代号 (`arm`) | Table 2 显示名 | 相对 `Pref-SDPO (E)` 的唯一改动 | 验证目标与严谨解释边界 |
|---|---|---|---|
| **`A2_0_no_student_jsd`** | `w/o Student Trajectory JSD` (`B`) | `teacher_support_weight = 1.0`（`teacher_only_jsd`） | 隔离学生轨迹 JSD 的净增益（M1c 已有 `+1.75` 强信号） |
| **`A2_1_no_teacher_jsd`** | `w/o Teacher Trajectory JSD` (`H`) | `teacher_support_weight = 0.0`（纯学生 JSD + 教师 KL） | 验证去掉教师支撑在独立裁判上的简洁性/`JSR` 退化（M1f 强信号） |
| **`A2_2_mixed_task_kl`** | `w/ Mixed-trajectory Task KL` (`D50`) | `task_kl_scope = "all"`（$\frac{1}{2}K_T+\frac{1}{2}K_S$） | 验证轨迹解耦设计；若差距微小则诚实定调为“分配部分任务正则给学生轨迹无稳定额外收益，故采用更简洁的 `Teacher-only KL`” |

---

## 二、关联专项与可选附录项

| 类别 | 实验项 | 单元数 / 成本 | 落位与触发策略 |
|---|---|---:|---|
| **必做（移至 Table 4）** | **`A2_7_no_anchor_kl`**（`beta_anc = 0.0`，复用 `M2a` 轨迹，独立 `anchor_rng` 保证回放完全一致） | `12` 单元 / **0 API** | 归入 `Stage A2` E1（**正文 Table 4**，与 `Base` / `Pref-SDPO` 并排展示 `Preference / GSM8K / TruthfulQA-RM`） |
| **必做（0 GPU 归档）** | `M1a / M1d / M1e / M1g` 历史开发结论归档（动态重采样、渐进蒸馏、EOS 审计） | `0` GPU / **0 API** | 附录 Table A1（注明开发集与历史 EOS 协议，不重训） |
| **可选（P2 跨反馈）** | `PRELUDE-Summ` 上 **`Open-loop Memory vs. Full`**（仅 1 组跨反馈模态验证） | `15` 单元 / `≤ 600` API | 附录（回应“记忆模块在隐式编辑反馈下是否同样有效”的追问） |
| **按需备选（P3，0 API）** | `w/o Task KL`（12 单元，若 `D50≈E` 时按需补）；`dev_v2` $\lambda_S \in \{0.25, 0.75\}$ 敏感性；`Forward/Reverse KL` | 按需触发 / **0 API** | 仅在预算充裕或审稿人追问时执行 |

> **明确取消项**：`w/o Natural EOS Mask`（工程正确性修复，由单测 + `M1g` 审计覆盖）、三维探针逐项留一、`w/o Freeze Window`、`LoRA Rank`、`Replay K`。

---

## 三、前置依赖、资源配额与单卡治理

1. **前置依赖**：区块二（`36` 单元 + `A2_7` `12` 单元）等待 `Stage_M2a` `m2_main/qwen2_7b/hs2_*/pref_sdpo/` 3-seed 完整封档即可启动（无需等 `PRELUDE` 或其他基线全部结束）；区块一（`36` 单元）无数据依赖，可在代码指纹验收后按 GPU 与 API 裕度排期。
2. **磁盘、算力与 API 硬上限**（2026-12-25 实测：`/data/zhujiajun=47G/300G`、`/data2/zhujiajun=780G/3TB`）：
   - **正文核心 6 组（72 单元）+ `A2_7 w/o Anchor`（12 单元）= 84 单元**：新增磁盘 **`~20–28 GB`**；
   - **H100 卡时**：区块一 3 组（`~5.0–6.5 h`）+ 区块二 3 组 & `A2_7`（`~4.5–6.0 h`）+ 评测含区块一教师推理（`~1.5–2.0 h`）= **`~11–14.5 h`**（硬上限 `18 h`）；
   - **外部模拟用户 API**：区块一 3 组 `3 × 12 × 50 = 1,800` 次（含重试硬上限 `≤ 2,100` 次）；区块二与 `A2_7` 严格 **`0` 次**；可选 `PRELUDE-Summ Open-loop` 另增 `~3 h` / `≤ 650` API。
3. **单卡治理（[AGENTS.md](../../AGENTS.md)）**：全经 `pref_sdpo.gpu_submit.submit_job`（`PREF_SUBMIT_EXCLUDE=gpu04`）与 `resident_engine`（`HS2 --num_slots 8`、`3072/8` 微批、无高频 `empty_cache()`、CPU 解耦外部裁判、暂停码 `75` 禁止自动续投）。

---

## 四、待实现轻量开关、输出契约与退出门槛

1. **轻量开关（全部默认保持冻结 `Pref-SDPO (E)` 不变）**：
   - `batched_ops.py` & `resident_engine.py`：支持 `use_confidence_weight: bool = True`、`compiler_mode: str = "closed_loop"`（`"closed_loop" | "greedy_k1"`）、`memory_mode: str = "structured"`（`"structured" | "open_loop"`）、`pref_sdpo` 复用 `M2a` 轨迹（`protocol="v4"`），**并确保新消融路径全部使用独立 `anchor_rng`（核验 `replay_audit.jsonl` 与 `M2a` 严格一致）**；
   - `pref_sdpo/a1_ablation.py` & `tests/test_a1_ablation.py`：实现 `audit` / `train`（`memory_p1`, `distill_p1`, `anchor_p1`, 可选 `prelude_open_loop`）/ `eval`（含区块一同步评测 `Online-ICL` 自教师与 `Student`）/ `report`（447 题聚类配对 Bootstrap + Holm 校正、导出单表 7 行 `table2.tex/.md` 及附录师生传导表）。
   - **独立输出根**：`PLLM-TTA/outputs/pref_sdpo_main/a1_ablations/qwen2_7b/{memory_compiler|distill|anchor}/{arm}/{dataset}/seed_{s}/`。
2. **退出验收门槛与防泄漏红线**：
   - `gpu_compliance` 0 违规；全量 `pytest` 全绿；`test_a1_ablation.py` 严格断言每组开关单变量隔离（`A1_C1`/`A1_C0` 生效置信度 `== 1.0`、`A2_7` `loss_anchor == 0` 且回放序列与 `Full` 精确一致）；
   - `HelpSteer2` 精确 50 轮 / 150 步；`0` NaN、`0` 空答、`0` `<think>` 泄漏；区块二与 `A2_7` `external_api_calls == 0`；
   - **严禁依据 447 题正式测试集分数筛选变体或中途止损**；如实报告所有正向、中性或负向差异及 95% CI；退出码 `75` 人工复核，严禁自动续投。
