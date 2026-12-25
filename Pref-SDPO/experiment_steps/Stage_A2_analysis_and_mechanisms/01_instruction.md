# Stage A2：用户特异性、持续适应、机理诊断与效率分析实验指令（终审修订版）

2026-12-25 终审锁定版 · 对应全论文计划 Phase P0/P1/P2/P3 · 主基座 `Qwen2-7B-Instruct`（E3 扩展至 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）

> **跨文档一致性声明**：本指令严格对齐终审修订后的 [technical_design.md](../../plan/technical_design.md) 与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)。根据两轮审阅完成以下核心升级：(1) **新增 E8 用户特异性 4×4 交叉评测与相反偏好反事实对照（升为 P0/P1 核心正文 Fig. 3，补齐 RQ2）**；(2) **新增 `Pref-SDPO + Profile` 2×2 显式 vs 参数化对照与 $N_{\text{break-even}}$ 盈亏平衡分析（Table 3 & Table 4）**；(3) **将 E5 非平稳转向（加密 `R40..R45..R80` + `InternalizationLag`）与 E7 双盲人工评测（≥2 标注者 + IAA）提升至 P1**；(4) 修正 PRELUDE 在线编辑成本混用、`TruthfulQA-RM` 命名、非劣效检验、4 类固定前缀 KL 矩阵及 `High-Disagreement Tokens` 措辞。

---

## 一、实验目标（Objective）与优先级总览

按 **P0/P1 正文核心 → P2 机理与鲁棒性 → P3 附录敏感性** 组织 8 项分析实验（`E1–E8`），严格输出至独立目录 `outputs/pref_sdpo_main/a2_analysis/`：

| 编号 | 优先级 | 论文落位 | 核心科学问题与主要改动亮点 | GPU 需求 |
|---|:---:|---|---|---:|
| **E8** | **P0/P1 ★** | **正文 Fig. 3** | **用户特异性验证（RQ2）**：4×4 用户 LoRA 交叉评测热力图（0 新训）+ 相反偏好反事实对照（`formal_concise` vs `formal_verbose`，仅 3 单元新训） | `~1.8 h` |
| **E3** | **P0/P1 ★** | **正文 Table 3 & Table 4** | **显式 vs 参数化 2×2（含 `Pref-SDPO + Profile`）+ `Oracle-ICL` 参照 + 200 题 `TTFT/延迟/吞吐` & 盈亏平衡 $N_{\text{break-even}}$** | `~2.5 h`（0 新训） |
| **E1** | **P1 ★** | **正文 Table 4** | **通用能力保持**：`GSM8K (200)`（预设非劣效边际 + 95% CI）+ **`TruthfulQA-RM`**（ArmoRM 多头 + DeepSeek 事实核查）+ `HelpSteer2` 通用质量头（含 `A2_7 w/o Anchor KL` 对照） | `~2.0 h`（0 新训） |
| **E2** | **P1 ★** | **正文 Fig. 2** | **在线学习曲线（`R0, R5, R10, R20, R30, R40, R50`）**：`AUC` + 达 80% 终态增益所需轮数；**修正 PRELUDE 成本口径**（独立编辑方法报真实在线累计成本，全方法走关键断点留出集） | `~2.5 h`（0 新训） |
| **E5** | **P1 ★** | **正文 Fig. 4** | **非平稳局部偏好转向**：`formal_verbose (R1–40) → formal_concise (R41–80)`，加密监测 `R40, R41, R43, R45, R50, R60, R70, R80`，绘制记忆/教师/学生三线轨迹与 **`InternalizationLag`** | `~5.5–7.0 h` |
| **E7** | **P1 ★** | **附录 Table A5–A6 + 正文引用** | **双盲人工评测（≥2 独立标注者，100 题，分评任务质量与偏好满足 + IAA $\kappa$）** + 裁判相关性审计 + 3 条端到端定性/失败案例 | `0 h` |
| **E4** | **P2** | **正文 Fig. 5** | **4 类固定前缀 KL 机理矩阵**（`教师前缀 / Base 前缀 / 历史学生前缀 / EOS`）+ `High-Disagreement Tokens` 抽样核验 + 梯度/因子分解 + OLS 敏感性 | `~1.8 h`（0 新训） |
| **E6** | **P2/P3** | **附录 Table A3–A4** | P2：20% 噪声批评（**新增 `w/o Confidence` 对照**）与 50% 稀疏反馈；P3：LoRA 秩 $r \in \{4, 8, 16\}$、`replay_k` $\in \{0, 1, 3, 5\}$ | `~7–10 h` |

---

## 二、8 项分析实验精确设计规范

### E8. 用户特异性与相反偏好反事实验证（★ 新增核心，正文 Fig. 3）
1. **实验一：4×4 用户适配器交叉评测热力图（0 新训练、0 新生成）**
   - 直接加载 `M2a` 在相同 447 题留出集上由 4 条偏好流（`creative`, `concise`, `creative_concise`, `formal_concise`）及 `Base` 生成的回复，分别用全部 4 个目标偏好头交叉打分（$5 \times 4 = 20$ 格，3 seeds）；
   - 计算并汇报两个核心指标：
     $$\mathrm{Specificity} = \frac{1}{U}\sum_u \left[ S(\pi_u, p_u) - \frac{1}{U-1}\sum_{v \ne u} S(\pi_v, p_u) \right], \qquad \mathrm{PersonalizationGain} = \frac{1}{U}\sum_u \big[S(\pi_u, p_u) - S(\pi_0, p_u)\big]$$
   - 同时对 `PRELUDE` 9 用户检查跨用户交叉偏好满足率（抽样或全量 CPU 裁判）。
2. **实验二：相反偏好反事实用户（`hs2_formal_concise` vs `hs2_formal_verbose`）**
   - 复用 `datasets.py` 已内置的 `hs2_formal_verbose`，固定完全相同的 50 轮在线训练题、3 seeds（`42, 123, 456`）与超参，仅将模拟用户的隐藏偏好反转（3 单元，约 `~1.5 h` GPU + `150` 次模拟用户 API）；
   - 在 447 题留出集对比两个适配器在 `Formal`（应同时保持高位）、`Concise / Verbose` 与平均词数/EOS 率上的精准反向分化。

### E3. 显式 vs 参数化 2×2 内化分析与部署盈亏平衡（正文 Table 3 & Table 4）
1. **Table 3（2×2 显式记忆 × 参数适配 + 真值偏好参照，三基座全覆盖，0 新训练）**：
   - 对比 5 行：`Base` ($\pi_0(y \mid x)$)、`Online-ICL` ($\pi_0(y \mid x, P_u^*)$)、`Pref-SDPO (E)` ($\pi_u(y \mid x)$)、**`Pref-SDPO (E) + Profile`** ($\pi_u(y \mid x, P_u^*)$)、`Oracle-ICL`（真值偏好参照，**明确不称数学上界，强制带 `"privileged_oracle": true` 标记**）；
   - 指标以**绝对性能差值**为主，`Internalization Ratio` 为辅（分母 `< 1.0` 时记 `N/A`，不截断 `>100%` 并解释超教师现象；成本类指标统一转换为收益方向），同时报告 `Induction Gap` 与 `Internalization Gap`。
2. **部署效率与盈亏平衡分析（Table 4）**：
   - 经 `eval_main.py --bench_latency --latency_samples 200` 实测 `Prompt Tokens`、`TTFT (ms)`、`ms/query` 与 `decode_tok_per_s`，对比 `Base`、`Pref-SDPO (merged)`、`Pref-SDPO (unmerged)`、`Online-ICL`；
   - 复核三基座 `merge_lora_fp32` 数值保真，统计单用户 LoRA 存储（~40 MB bf16）与单轮在线适应成本（0 外部 API 记忆/编译）；
   - **计算盈亏平衡查询次数**：
     $$N_{\text{break-even}} = \frac{C_{\text{adapt}}^{E} - C_{\text{adapt}}^{\text{ICL}}}{C_{\text{infer}}^{\text{ICL}} - C_{\text{infer}}^{E}}$$
     所有成本项统一到同一 GPU 秒 / 美元口径，仅在 $C_{\text{infer}}^{\text{ICL}} > C_{\text{infer}}^{E}$ 时计算，并同步讨论 Prompt Cache、LoRA 加载/切换开销与输出长度差异对回本点的影响。

### E1. 通用能力保持与非劣效审计（正文 Table 4）
- **评测模型**：`M2a` 终态合并权重（`Base`, `Teacher-SFT`, `GRASP-RTV`, `MIRROR`, `Pref-SDPO (E)`, `Online-ICL`）+ `Stage A1` 的 **`A2_7_no_anchor_kl`**（3 seeds，0 新训练）；
- **基准与严谨命名**：
  1. **`GSM8K (200)`**（[data/gsm8k_test_200.jsonl](../../../data/gsm8k_test_200.jsonl)，`max_new_tokens=512`，Exact Match，0 API）：预先设定非劣效边际 **`Δ ≥ -2.0 pp`**，汇报相对 `Base` 的配对差值与 95% 聚类 Bootstrap CI；若区间跨过边际则严谨表述为“未观察到显著退化”；
  2. **`TruthfulQA-RM`（Truthfulness Score on TruthfulQA Prompts）**：[data/UltraFeedback_truthful_qa.json](../../../data/UltraFeedback_truthful_qa.json) 固定 `seed=42` 抽取 200 题，明确标注使用 ArmoRM `truthfulness (idx 7)` / `honesty (idx 8)` / `correctness (idx 1)` 代理打分，并辅以 200 题 CPU 异步 DeepSeek 事实无编造核查；
  3. **`HelpSteer2` 通用质量头**：直接对 `M2a` 447 题生成提取 ArmoRM `helpfulness (idx 0)`、`correctness (idx 1)`、`coherence (idx 2)`。

### E2. 在线学习动态与样本效率（正文 Fig. 2）
- **`HelpSteer2` 曲线**：评测 `R0 (Base), R5, R10, R20, R30, R40, R50` 断点（覆盖 `Pref-SDPO`, `Online-ICL` 对应轮档案, `Teacher-SFT`, `GRASP-RTV`, `MIRROR`），汇报终态分、`AUC` 及**达到最终增益 80% 所需轮数**；
- **`PRELUDE` 成本曲线（已修正旧版口径混用）**：
  1. **真实在线累计编辑成本曲线**：仅对**独立执行在线编辑反馈的方法**（`Pref-SDPO (E)`, `GRASP-RTV`, 独立版 `MIRROR`）聚合 `interactions.jsonl` 中的真实 `edit_cost`；
  2. **跨方法统一阶段曲线**：对 Table 1 全 5 组（含 `Teacher-SFT`†）在 4 个关键节点（`R0, R10, R25, R40/R50`）用固定留出测试集做统一编辑成本评测。

### E5. 非平稳局部偏好转向压力测试（★ 升至 P1，正文 Fig. 4）
- **协议**：`Qwen2-7B-Instruct`，3 seeds，**80 轮连续交互**：`R1–R40` 为 `hs2_formal_verbose`，**`R41–R80` 局部反转为 `hs2_formal_concise`**（仅反转长度极性，正交轴 `formal` 保持不变）；
- **5 组对比方法**（15 单元）：`Pref-SDPO (E)`、`Online-ICL`、`Teacher-SFT`、`Online-DPO`、`Pref-SDPO (legacy_dual_store)`；
- **加密转向监测点**：除每 10 轮外，在转向后加密保存与评测 **`R40, R41, R43, R45, R50, R60, R70, R80`**（含单维 `Formal`、单维 `Concise`、复合 `FC` 与平均词数/EOS 率）；
- **三线对齐与滞后指标**：同步记录 **(i) 记忆模块检测转向轮次**、**(ii) 编译自教师完成行为转向轮次 $t_{\text{teacher}}$**、**(iii) 零提示学生完成转向轮次 $t_{\text{student}}$**，定量计算 **`InternalizationLag` = $t_{\text{student}} - t_{\text{teacher}}$**，并引用 `M2a` 静态流汇报 `False Shift Rate = 0`。

### E4. 双轨迹固定前缀 KL 机理矩阵（P2，正文 Fig. 5）
- 在 `HelpSteer2` 447 题上对 `Base`、`Teacher-SFT`、`w/o Student JSD (B)`、`w/o Teacher JSD (H)`、`Pref-SDPO (E)` 纯前向构建 **4 列固定前缀 KL 矩阵**：
  - `教师前缀 KL↓` | `Base 前缀 KL↓` | `历史学生前缀 KL↓` | `EOS KL↓`
- 将教师相对基座 Top-10% 高 JSD 分歧位置严谨命名为 **`High-Disagreement Tokens`**，并抽样 100 个位置人工核验其中风格/结构控制词占比；OLS 长度回归明确作为敏感性分析，与 `256 → 512` 排序相关性一并汇报。

### E7. 人工双盲评测与定性案例（★ 升至 P1，附录 Table A5–A6 + 正文引用）
- 抽取 100 题（`HelpSteer2` 2D 50 题 + `PRELUDE` 50 题），由 **`≥ 2` 位独立标注者**在匿名随机顺序下对 `Pref-SDPO (E)` vs `Teacher-SFT` / `MIRROR` / `Online-ICL` 进行双盲评测；
- 分别评价**任务质量（Quality）**与**目标偏好满足度（Preference Adherence）**，汇报胜/平/负率及标注者间一致率（Cohen's $\kappa$）；同步汇总 `ArmoRM` vs `DeepSeek` 逐题相关性并精选 3 条端到端定性/失败案例。

### E6. 反馈鲁棒性与低优先级超参敏感性（P2/P3，附录 Table A3–A4）
- **P2 反馈鲁棒性（`HelpSteer2` 2D × 3 seeds = 6 单元/组）**：
  - 20% 噪声批评：对比 `Pref-SDPO (E)` vs **`w/o Confidence`**（直接检验置信门控抗噪价值！）vs `Open-Loop Memory + E` vs `Teacher-SFT`（24 单元）；
  - 50% 稀疏反馈（`feedback_stride = 2`）：对比 `Pref-SDPO (E)` vs `Online-DPO`（12 单元）。
- **P3 超参敏感性（复用 `M2a` 轨迹，0 训练 API）**：LoRA 秩 $r \in \{4, 8, 16\}$、`replay_k` $\in \{0, 1, 3, 5\}$（24 单元）。

---

## 三、前置依赖、磁盘/算力/API 预算与治理约束

1. **前置依赖**：
   - `E8`、`E3`、`E1`（除 `A2_7`）、`E2`、`E7` 在 `Stage_M2a` 验收后立即可跑；
   - `E1` 的 `A2_7` 与 `E4` 的 `B/H` 随 `Stage A1` Part A 完成后合入；`E3` 的 `Qwen3-8B` / `Llama-3.1-8B` 随 `M2b/M2c` 完成后增量合入；
   - `E5` 与 `E6` 在 `Stage_M2a` 工程验收放行后可独立并行排期。
2. **磁盘与算力预算硬上限（单基座 `Qwen2-7B`）**：
   - 2026-12-25 实测配额：`/data/zhujiajun=47G/300G`、`/data2/zhujiajun=780G/3TB`；本阶段新增磁盘约 `~35–55 GB`；
   - **P0/P1 核心总计**：`E8 (~1.8h) + E3 (~2.5h) + E1 (~2.0h) + E2 (~2.5h) + E5 (~5.5–7.0h) + E7 (0h)` ≈ **`~14.3–15.8 h`**（硬上限 `20 h`）；训练 API `≤ 3,000` 次（`E8 formal_verbose 150` + `E5 ≤ 2,800`）；
   - **P2/P3 扩展总计**：`E4 (~1.8h) + E6 (~7–10h)` ≈ **`~8.8–11.8 h`**（硬上限 `16 h`）；训练 API `≤ 2,800` 次（`E6` 噪声/稀疏；超参 0 API）。
3. **单卡治理（[AGENTS.md](../../AGENTS.md)）**：全部 GPU 作业走 `submit_job`（`PREF_SUBMIT_EXCLUDE=gpu04`）与常驻合批架构（`HS2 --num_slots 8`、`3072/8` 微批、无高频 `empty_cache()`、CPU 解耦外部裁判、退出码 `75` 禁止自动续投）。

---

## 四、待补充轻量分析模块与验收门禁

1. **新增 3 个零入侵分析模块与单测**（严格置于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`）：
   - `pref_sdpo/eval_general.py` + `tests/test_eval_general.py`（E1 `GSM8K` Exact Match / 非劣效 CI、`TruthfulQA-RM`、E3 `Pref-SDPO + Profile` / `Oracle-ICL`、E8 4×4 交叉评测与 `Specificity` 计算）；
   - `pref_sdpo/mech_diag.py` + `tests/test_mech_diag.py`（E2 曲线与真实在线编辑成本聚合、E3 $N_{\text{break-even}}$ 与双缺口汇总、E4 4 类固定前缀 KL 矩阵与 `High-Disagreement Tokens` 抽样）；
   - `pref_sdpo/shift_and_robust.py` + `tests/test_shift_and_robust.py`（E5 `hs2_shift_fv_to_fc` 80 轮拼接流与 `R40/41/43/45..R80` 加密断点、E6 `noise_rate` / `feedback_stride`、E7 双盲人工包与 IAA 统计）。
2. **离线与运行验收门禁**：
   - `gpu_compliance` 0 违规，全量 `pytest` 全绿（含 GSM8K 解析、`Specificity` 精确校验、固定前缀同模型 KL==0、R41 精确转向与 80 题零重叠、`Oracle-ICL` 防混入 Table 1 断言）；
   - 运行 0 NaN、0 空答、0 `<think>` 泄漏；全部结论诚实报告置信区间、非劣效边界与局限性；暂停码 `75` 禁止自动续投。
