# Stage A2：用户特异性、持续适应、机理诊断与效率分析实验指令（终审修订版）

2026-12-25 终审锁定版 · 对应全论文计划 Phase P0/P1/P2/P3 · 主基座 `Qwen2-7B-Instruct`（E3 扩展至 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）

> **跨文档一致性声明**：本指令严格对齐终审修订后的 [technical_design.md](../../plan/technical_design.md) 与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)。根据两轮审阅完成以下核心升级：(1) **新增 E8 用户特异性 4×4 交叉评测与相反偏好反事实对照（升为 P0/P1 核心正文 Fig. 3，补齐 RQ2）**；(2) **新增 `Pref-SDPO + Profile` 2×2 显式 vs 参数化对照与 $N_{\text{break-even}}$ 盈亏平衡分析（Table 3 & Table 4）**；(3) **将 E5 非平稳转向（加密 `R40..R45..R80` + `InternalizationLag`）与 E7 双盲人工评测（≥2 标注者 + IAA）提升至 P1**；(4) 修正 PRELUDE 在线编辑成本混用、`TruthfulQA-RM` 命名、非劣效检验、4 类固定前缀 KL 矩阵及 `High-Disagreement Tokens` 措辞。

---

## 一、实验目标（Objective）与优先级总览

按 **P0/P1 正文核心 → P2 机理与鲁棒性 → P3 附录敏感性** 组织 8 项分析实验（`E1–E8`），严格输出至独立目录 `outputs/pref_sdpo_main/a2_analysis/`：

| 编号 | 优先级 | 论文落位 | 核心科学问题与主要改动亮点 | GPU 需求 |
|---|:---:|---|---|---:|
| **E8** | **P0/P1 ★** | **正文 Fig. 2** | **用户特异性验证（RQ2）**：4×4 相对 Base 增益热力图 $G_{i,j}$（**含 `Teacher-SFT` / `MIRROR` Specificity 对照**，0 新训）+ 相反偏好反事实对照（`formal_concise` vs `formal_verbose`，3 单元新训） | `~1.8 h` |
| **E3** | **P0/P1 ★** | **正文 Table 3 & Table 4** | **紧凑转置 2×2（含 `Pref-SDPO + Profile` 与交互效应 $\Delta_{\text{interaction}}$）+ `Oracle-ICL` 参照 + 每基座独立 200 题统一效率基准（真实 `max_new_tokens=1` TTFT）& $N_{\text{break-even}}$** | `~2.0 h`（0 新训） |
| **E1** | **P1 ★** | **正文 Table 4** | **通用能力保持（含 `w/o Anchor KL` 专项对照）**：`GSM8K (200)`（非劣效边际 + 95% CI，未过时报“证据不足”）+ **`TruthfulQA-RM`** + `HelpSteer2` 通用质量头；`Base` vs `Pref-SDPO w/o Anchor` vs `Pref-SDPO` | `~2.0 h`（评测；`w/o Anchor` 12 单元 0-API 训练约 `~1.5 h`） |
| **E2** | **P1 ★** | **正文 Fig. 3(a)** | **在线学习曲线（`R0, R5, R10, R20, R25, R30, R40, R50`）**：`AUC` + 达 80% 增益轮数；独立编辑方法报真实在线累计成本，全方法走 `R0/R10/R25/R40(50)` 留出集 | `~2.5 h`（0 新训） |
| **E5** | **P1 ★** | **正文 Fig. 3(b)** | **非平稳局部偏好转向**：`formal_verbose (R1–40) → formal_concise (R41–80)`，监测 `R40, R41, R43, R45, R50, R60, R70, R80`，锁定 $A_t \ge 0.80$（连续两点）阈值与 `InternalizationLag`，**实测报告 `False Shift Rate`** | `~5.5–7.0 h` |
| **E7** | **P1 ★** | **附录 Table A5–A6 + 正文引用** | **双盲人工评测（≥2 独立标注者，100 题明确基座/配对/分配，分评质量与偏好满足 + IAA $\kappa$）** + 裁判相关性 + 3 条定性/失败案例 | `0 h` |
| **E4** | **P2** | **正文 Fig. 4** | **4 类固定前缀 KL 机理矩阵**（`教师前缀 / Base 前缀 / 历史学生前缀 / EOS`）+ `High-Disagreement Tokens` 抽样核验（**谨慎表述为分布相关性而非直接因果机制**）+ OLS 敏感性 | `~1.8 h`（0 新训） |
| **E6** | **P2** | **附录 Table A3** | **反馈鲁棒性**：20% 噪声批评（**含 `w/o Confidence` 对照**）与可选 50% 稀疏反馈（取消常规超参 `LoRA Rank / Replay K` 扫描） | `~4–6 h` |

---

## 二、8 项分析实验精确设计规范

### E8. 用户特异性与相反偏好反事实验证（★ 新增核心，正文 Fig. 2）
1. **实验一：4×4 用户适配器交叉评测热力图（0 新训练、0 新生成）**
   - 直接加载 `M2a` 在相同 447 题留出集上由 4 条偏好流（`creative`, `concise`, `creative_concise`, `formal_concise`）及 `Base` 生成的回复，分别用全部 4 个目标偏好头交叉打分（$5 \times 4 = 20$ 格，3 seeds）；
   - 热力图同时展示原始分与**相对 Base 增益** $G_{i,j} = S(\pi_i, p_j) - S(\pi_0, p_j)$（消除不同偏好流基线难度差异），并**复用主表已有生成同步计算 `Teacher-SFT` 与 `MIRROR` 的 `Specificity` 与 `PersonalizationGain` 对照**（0 新训练、0 新生成），证明 `Pref-SDPO (E)` 的用户分化能力优于现有基线：
     $$\mathrm{Specificity} = \frac{1}{U}\sum_u \left[ S(\pi_u, p_u) - \frac{1}{U-1}\sum_{v \ne u} S(\pi_v, p_u) \right], \qquad \mathrm{PersonalizationGain} = \frac{1}{U}\sum_u \big[S(\pi_u, p_u) - S(\pi_0, p_u)\big]$$
   - 同时对 `PRELUDE` 9 用户检查跨用户交叉偏好满足率（抽样或全量 CPU 裁判）。
2. **实验二：相反偏好反事实用户（`hs2_formal_concise` vs `hs2_formal_verbose`）**
   - 复用 `datasets.py` 已内置的 `hs2_formal_verbose`，固定完全相同的 50 轮在线训练题、3 seeds（`42, 123, 456`）与超参，仅将模拟用户的隐藏偏好反转（3 单元，约 `~1.5 h` GPU + `150` 次模拟用户 API）；
   - 在 447 题留出集对比两个适配器在 `Formal`（应同时保持高位）、`Concise / Verbose` 与平均词数/EOS 率上的精准反向分化。

### E3. 显式 vs 参数化 2×2 内化分析与部署盈亏平衡（正文 Table 3 & Table 4）
1. **Table 3（紧凑转置 2×2 显式记忆 × 参数适配 + 真值偏好参照，三基座全覆盖，0 新训练）**：
   - 采用紧凑转置排版（5 行：`Base`, `Online-ICL`, `Pref-SDPO`, `Pref-SDPO + Profile`, `Oracle-ICL`；横向展开 `Qwen2 2D/JSR | Qwen3 2D/JSR | Llama 2D/JSR`，PRELUDE 同结构小表或附录），`Oracle-ICL` 明确称真值偏好参照且强制带 `"privileged_oracle": true` 标记；
   - 除绝对差值（主）、`Internalization Ratio`（辅，分母 `< 1.0` 记 `N/A`，不截断 `>100%`）与双缺口外，额外汇报**显式档案在适应前后的交互效应**：
     $$\Delta_{\text{interaction}} = \big[S(E+P) - S(E)\big] - \big[S(\text{ICL}) - S(\text{Base})\big]$$
     直接区分已内化（边际递减）、互补（仍有正向增益）与过度强化（负向交互）。
2. **独立统一效率基准与盈亏平衡分析（Table 4，避免逐单元重复测速）**：
   - 每个基座**独立运行 1 次统一效率评测任务**（固定 200 条代表请求、同硬件同解码参数），对比 `Base`、`Pref-SDPO (merged)`、`Pref-SDPO (unmerged)`、`Online-ICL`，使用 `max_new_tokens=1` 实测真实 **TTFT (ms)** 并拆测完整生成 `ms/query` 与 `decode_tok_per_s`；其余主表方法直接复用正常评测日志 token 统计；
   - 复核三基座 `merge_lora_fp32` 数值保真，统计单用户 LoRA 存储（~40 MB bf16）与单轮在线适应成本（0 外部 API 记忆/编译）；
   - **计算盈亏平衡查询次数**：
     $$N_{\text{break-even}} = \frac{C_{\text{adapt}}^{E} - C_{\text{adapt}}^{\text{ICL}}}{C_{\text{infer}}^{\text{ICL}} - C_{\text{infer}}^{E}}$$
     所有成本项统一到同一 GPU 秒 / 美元口径，仅在 $C_{\text{infer}}^{\text{ICL}} > C_{\text{infer}}^{E}$ 时计算，并同步讨论 Prompt Cache、LoRA 加载/切换开销与输出长度差异对回本点的影响。

### E1. 通用能力保持与 Anchor KL 专项审计（正文 Table 4）
- **评测模型**：`M2a` 终态合并权重（`Base`, `Teacher-SFT`, `GRASP-RTV`, `MIRROR`, `Pref-SDPO (E)`, `Online-ICL`）+ **`Pref-SDPO w/o Anchor KL`（`A2_7_no_anchor_kl`，已从 Table 2 移至本节直接对应防遗忘动机**，3 seeds，12 单元 0 训练 API）；
- **基准与严谨命名**：
  1. **`GSM8K (200)`**（[data/gsm8k_test_200.jsonl](../../../data/gsm8k_test_200.jsonl)，`max_new_tokens=512`，Exact Match，0 API）：预先设定非劣效边际 **`Δ ≥ -2.0 pp`**，汇报相对 `Base` 的配对差值与 95% 聚类 Bootstrap CI；**若 CI 下界跨过 `-2.0 pp` 未通过非劣效检验，严格报告“非劣效证据不足”或“未观察到统计学显著退化”**；
  2. **`TruthfulQA-RM`（Truthfulness Score on TruthfulQA Prompts）**：[data/UltraFeedback_truthful_qa.json](../../../data/UltraFeedback_truthful_qa.json) 固定 `seed=42` 抽取 200 题，明确标注使用 ArmoRM `truthfulness (idx 7)` / `honesty (idx 8)` / `correctness (idx 1)` 代理打分，并辅以 200 题 CPU 异步 DeepSeek 事实无编造核查；
  3. **`HelpSteer2` 通用质量头**：直接对 `M2a` 447 题生成提取 ArmoRM `helpfulness (idx 0)`、`correctness (idx 1)`、`coherence (idx 2)`。

### E2. 在线学习动态与样本效率（正文 Fig. 3a）
- **`HelpSteer2` 曲线**：评测 `R0 (Base), R5, R10, R20, R30, R40, R50` 断点（覆盖 `Pref-SDPO`, `Online-ICL` 对应轮档案, `Teacher-SFT`, `GRASP-RTV`, `MIRROR`），汇报终态分、`AUC` 及**达到最终增益 80% 所需轮数**；
- **`PRELUDE` 成本曲线（`extra_save_rounds=(5, 25)` 已代码对齐）**：
  1. **真实在线累计编辑成本曲线**：仅对**独立执行在线编辑反馈的方法**（`Pref-SDPO (E)`, `GRASP-RTV`, 独立版 `MIRROR`）聚合 `interactions.jsonl` 中的真实 `edit_cost`；
  2. **跨方法统一阶段曲线**：对 Table 1 全 5 组（含 `Teacher-SFT`†）在 4 个关键节点（`R0, R10, R25, R40/R50`）用固定留出测试集做统一编辑成本评测。

### E5. 非平稳局部偏好转向压力测试（★ 升至 P1，正文 Fig. 3b）
- **协议**：`Qwen2-7B-Instruct`，3 seeds，**80 轮连续交互**：`R1–R40` 为 `hs2_formal_verbose`，**`R41–R80` 局部反转为 `hs2_formal_concise`**（仅反转长度极性，正交轴 `formal` 保持不变）；
- **5 组对比方法**（15 单元）：`Pref-SDPO (E)`、`Online-ICL`、`Teacher-SFT`、`Online-DPO`、`Pref-SDPO (legacy_dual_store)`；
- **加密转向监测点**：除每 10 轮外，在转向后加密保存与评测 **`R40, R41, R43, R45, R50, R60, R70, R80`**（含单维 `Formal`、单维 `Concise`、复合 `FC` 与平均词数/EOS 率）；
- **预锁定行为转向阈值与 `InternalizationLag`**：定义相对静态目标偏好参考分的恢复比例
  $$A_t = \frac{S_t - S_{\text{pre}}}{S_{\text{target}} - S_{\text{pre}}}$$
  预先约定**达到 $A_t \ge 0.80$ 且连续两个监测点满足**时，首个达标监测点记为完成转向时间 $t_{\text{teacher}}$ / $t_{\text{student}}$（若至 R80 仍未满足，如实报告“未达到 80% 恢复阈值”）；据此计算 **`InternalizationLag` = $t_{\text{student}} - t_{\text{teacher}}$**，并在 `M2a` 静态流上**实测并报告 `False Shift Rate`**（不预设结果）。

### E4. 双轨迹固定前缀 KL 机理矩阵（P2，正文 Fig. 4）
- 在 `HelpSteer2` 447 题上对 `Base`、`Teacher-SFT`、`w/o Student JSD (B)`、`w/o Teacher JSD (H)`、`Pref-SDPO (E)` 纯前向构建 **4 列固定前缀 KL 矩阵**：
  - `教师前缀 KL↓` | `Base 前缀 KL↓` | `历史学生前缀 KL↓` | `EOS KL↓`
- 将教师相对基座 Top-10% 高 JSD 分歧位置严谨命名为 **`High-Disagreement Tokens`** 并抽样 100 个位置人工核验其中风格/结构控制词占比；**明确将固定前缀 KL 与最终生成指标之间的关系表述为分布层面的相关性支撑而非直接因果证明**；OLS 长度回归明确作为敏感性分析，与 `256 → 512` 排序相关性一并汇报。

### E7. 人工双盲评测与定性案例（★ 升至 P1，附录 Table A5–A6 + 正文引用）
- **明确抽样、基座、配对与标注分配**：固定 `seed=42` 在主基座 **`Qwen2-7B-Instruct`** 上分层抽取 **100 题**（`HelpSteer2` 2D 50 题：`creative_concise` 25 + `formal_concise` 25；`PRELUDE` 50 题：`summ` 25 + `email` 25），覆盖三组固定配对（`Pref-SDPO (E)` vs `Teacher-SFT` / `MIRROR` / `Online-ICL`，共 300 对双盲比较）；
- 由 **`≥ 2` 位独立标注者全量交叉标注全部 100 题（双人重标以精确计算 IAA）**，随机匿名打乱左右顺序，分别评价**任务质量（Quality）**与**目标偏好满足度（Preference Adherence）**，汇报胜/平/负率及标注者间一致率（Cohen's $\kappa$）；同步汇总 `ArmoRM` vs `DeepSeek` 逐题相关性并精选 3 条端到端定性/失败案例。

### E6. 反馈鲁棒性分析（P2，附录 Table A3）
- **20% 噪声批评（P2 核心，`HelpSteer2` 2D × 3 seeds = 6 单元/组）**：对比 `Pref-SDPO (E)` vs **`w/o Confidence`**（直接检验置信门控抗噪价值！）vs `Open-Loop Memory + E` vs `Teacher-SFT`（24 单元）；
- **50% 稀疏反馈（P2 可选，`feedback_stride = 2`）**：对比 `Pref-SDPO (E)` vs `Online-DPO`（12 单元）；
- *注*：常规超参（LoRA 秩 $r$、`replay_k`）已从正式计划取消，仅在审稿人追问时按需补做。

---

## 三、前置依赖、磁盘/算力/API 预算与治理约束

1. **前置依赖**：
   - `E8`、`E3`、`E1`（除 `A2_7`）、`E2`、`E7` 在 `Stage_M2a` 验收后立即可跑；
   - `E1` 的 `A2_7` 与 `E4` 的 `B/H` 随 `Stage A1` Part A 完成后合入；`E3` 的 `Qwen3-8B` / `Llama-3.1-8B` 随 `M2b/M2c` 完成后增量合入；
   - `E5` 与 `E6` 在 `Stage_M2a` 工程验收放行后可独立并行排期。
2. **磁盘与算力预算硬上限（单基座 `Qwen2-7B`）**：
   - 2026-12-25 实测配额：`/data/zhujiajun=47G/300G`、`/data2/zhujiajun=780G/3TB`；本阶段新增磁盘约 `~35–55 GB`；
   - **P0/P1 核心总计**：`E8 (~1.8h) + E3 (~2.5h) + E1 (~2.0h) + E2 (~2.5h) + E5 (~5.5–7.0h) + E7 (0h)` ≈ **`~14.3–15.8 h`**（硬上限 `20 h`）；训练 API `≤ 3,000` 次（`E8 formal_verbose 150` + `E5 ≤ 2,800`）；
   - **P2 扩展总计**：`E4 (~1.8h) + E6 噪声/可选稀疏 (~4–6h)` ≈ **`~5.8–7.8 h`**（硬上限 `11 h`）；训练 API `≤ 2,800` 次。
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
