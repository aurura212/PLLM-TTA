# `Pref-SDPO (E)` 顶会论文完整实验方案（2026-12-25 终审修订版）

> **文档定位**：
> - 对应冻结框架：[technical_design.md](./technical_design.md)（`Pref-SDPO (E)`：`Evidence-Backed Dual-Store` + `DistillabilityCompiler` + `Mixed50JSD_TeacherKL` + 自然 EOS 掩码 + `merge_lora_fp32` 零提示部署）。
> - 本版本已完成两轮顶会级审阅修订：精简主表为 **5 组零提示方法 × 3 基座（15 行）**、修复 **独立在线 vs 复用公平性**、修正 **PRELUDE 固定测试集** 与 **逐题聚类配对 Bootstrap**、增补 **用户特异性与反事实偏好验证（RQ2）**、**`Pref-SDPO + Profile` 2×2 内化分析** 及 **盈亏平衡分析 $N_{\text{break-even}}$**，并把 **非平稳转向** 与 **人工盲评** 提升至 P1。

---

## §0 六大研究问题（RQ1–RQ6）与完整证据链

本论文围绕在线用户偏好建模、参数内化与持续适应，建立无断点的六步科学证据链：

| RQ | 核心科学问题 | 对应核心实验 | 正文落位 |
|---|---|---|---|
| **RQ1** | 能否从持续模拟交互（显式批评 & 隐式编辑）中有效学习用户偏好？ | 主实验（5 组零提示 × 3 基座，含 `JSR`）+ 在线学习曲线 | **Table 1** + **Fig. 3** |
| **RQ2** | 学到的是否是**特定用户**的偏好（而非通用好回答风格）？ | **用户特异性 4×4 交叉评测热力图（含相对 Base 增益 $G_{i,j}$ 与 SFT/MIRROR 对照）+ 相反偏好反事实** | **Fig. 2** *(核心亮点)* |
| **RQ3** | 显式偏好记忆能否有效内化到零提示参数中？参数与文本记忆如何互补？ | **`Base / Online-ICL / Pref-SDPO / Pref-SDPO + Profile / Oracle-ICL`** 紧凑转置 2×2 表 + 交互效应 $\Delta_{\text{interaction}}$ | **Table 3** |
| **RQ4** | 为什么需要“记忆闭环编译 + 混合轨迹解耦蒸馏”双支柱？ | 单表 7 行双支柱精简消融（Table 2：`HelpSteer2` 3 组记忆编译 + 3 组参数内化，6 个核心变体）+ **4 类固定前缀 KL 机理矩阵** | **Table 2** + **Fig. 4** |
| **RQ5** | 能否快速响应非平稳偏好转向并保持通用能力无明显退化？ | 非平稳局部转向（锁定 $A_t \ge 0.80$ 连续两点阈值 + `InternalizationLag` + 实测 `False Shift Rate`）+ `GSM8K` / `TruthfulQA-RM` 审计 | **Fig. 3** + **Table 4** |
| **RQ6** | 相比显式记忆推理，参数化零提示部署的实际工程收益与回本点是什么？ | 每基座独立 200 题统一效率基准（真实 `max_new_tokens=1` TTFT / 延迟 / 吞吐）+ `merge_lora_fp32` + **$N_{\text{break-even}}$** | **Table 4** |

---

## 第一部分：主实验方案（Table 1 + Table 3）

### 1.1 Table 1：零提示在线个性化主结果（5 组方法 × 3 基座 = 15 行）
详细规范见 [main_table_experiment_plan.md](./main_table_experiment_plan.md) 与 [Stage_M2a_dual_dataset_baselines/01_instruction.md](../experiment_steps/Stage_M2a_dual_dataset_baselines/01_instruction.md)：
- **3 个基座（2 个模型家族）**：`Qwen2-7B-Instruct`、`Qwen3-8B`（`enable_thinking=False`）、`Llama-3.1-8B-Instruct`（`<|eot_id|>`）。
- **双数据集（固定正式留出测试集）**：
  - `HelpSteer2`（模拟显式批评，4 流 × 50 轮，固定 447 题留出集；主预算 `256`，`--eval_tag budget_512` 独立目录增补 `512` 敏感性对照）；
  - `PRELUDE`（模拟隐式编辑，9 用户：`Summ` 40 轮/`256`、`Email` 50 轮/`384`；**固定每用户留出测试集 `test_seed=0`**，仅按训练 `seed ∈ {42, 123, 456}` 随机化训练样本与顺序）。
- **5 组严格零提示方法（三基座共 468 训练单元，较原 8 方法减少 42.9%）**：
  1. `Base`（零训练下界）
  2. `Teacher-SFT`†（受控监督模仿对照：复用 `Pref-SDPO` 教师示范，检验 SFT 是否足够）
  3. `GRASP-RTV`（**独立在线交互**，记忆驱动蒸馏 SOTA）
  4. `MIRROR`（**独立在线交互**，自身学生轨迹 + **冻结初始基座参考解教师 $\pi_{\theta_0}$** 纯 JSD，对齐官方 MIRROR Appendix A.4 / Table 12；`PRELUDE` 用真实编辑作参考解，`HS2` 用本地冻结基座按中性修订提示生成参考解；如实标注为适配在线任务版）
  5. **`Pref-SDPO (E)`**（**独立在线交互**，冻结完整框架）
  - *移出主表的方法*：`Teacher-Only JSD` → **Table 2 消融（仅 Qwen2）**；`Online-DPO` → **附录（仅 Qwen2）+ 非平稳转向**；`GKD-style` → **正式矩阵取消（保留代码与单测）**。
- **7 个核心结果列**：`Summ.↓ | Email↓ | Acc.↑ | Crea.↑ | Conc.↑ | 2D↑ | JSR↑`（`Quality` 纳入 Table 2 & Table 4，延迟/成本纳入 Table 4）。
- **统计与评测严谨口径**：
  - 采用**问题级聚类配对 Bootstrap**（`HelpSteer2`, $N=447$）与**用户-文档层级配对 Bootstrap**（`PRELUDE`）+ Holm 校正 + 3-seed `Mean ± Std` 与逐 seed 差值；
  - 模拟用户（OpenAI）与独立 LLM 裁判（DeepSeek Pointwise，消除 A/B 顺序偏置，$\kappa=0.9646$）对三基座严格跨家族；`ArmoRM-Llama3-8B` 在 `Llama-3.1` 上同属 Llama 家族，以 DeepSeek 与人工双盲交叉复核；
  - **正式留出集严格防泄漏**：禁止基于正式测试集分数做任何筛选、调参或止损决策。

### 1.2 Table 3：显式记忆 vs 参数化内化 2×2 对照与真值参照（0 新训练）
紧接主结果呈现，正面回答“为何不直接把档案放进 Prompt？”与“参数记忆和文本记忆能否互补？”：
- 对比 5 行（三基座全覆盖，**0 新训练**）：`Base`、`Online-ICL`（`π_0(·|x, P_u*)`）、`Pref-SDPO (E)`（`π_u(·|x)`）、**`Pref-SDPO (E) + Profile`**（`π_u(·|x, P_u*)`）、`Oracle-ICL`（真值偏好参照，明确不称为数学绝对上界）；
- 汇报绝对性能差（主）+ `Internalization Ratio`（辅，分母 `< 1.0` 时报 `N/A`，不截断 `>100%`）+ `Induction Gap` 与 `Internalization Gap`。

---

## 第二部分：精简系统消融方案（Table 2 单表 7 行：`HelpSteer2` × `Qwen2-7B` × 3 seeds）

参考 `T-POP` / `MATO` / `GRASP` / `MIRROR` 的顶会消融组织方式，正文消融聚焦单数据集 `HelpSteer2`（全部 4 条偏好流，447 题正式留出集），精简为 **1 张表 7 行（`Full` + 6 个核心变体，2 个讨论段）**，训练单元减少 **65.2%**、训练期模拟用户 API 减少 **70%**；详细指令见 [Stage_A1_systematic_ablations/01_instruction.md](../experiment_steps/Stage_A1_systematic_ablations/01_instruction.md)：

### 2.1 区块一：Preference Memory and Compilation（3 组独立在线交互，36 单元）
1. **`w/o Behavioral Evidence & Multi-axis Merge`**（`Legacy Dual-Store`，验证行为证据与多轴归并联合贡献）
2. **`Greedy Compiler + Fixed Confidence`**（`A1_C1`，独立在线三阶梯起点）
3. **`Full Compiler + Fixed Confidence`**（`A1_C0`，独立在线三阶梯中点：`C1 → C0` 隔离闭环编译贡献，`C0 → Full` 隔离动态置信度贡献）
- *师生传导与重写*：正文 Table 2 汇报学生端 `Crea. | Conc. | 2D | JSR | Quality` 5 列，将教师端 `Teacher IF / Teacher JSR` 及 $\Delta_T, \Delta_S$ 传导明细放入附录（0 额外训练）并在正文定量引用；诊断重写利用 `Full` 日志做触发率/通过率描述统计与案例展示。

### 2.2 区块二：Preference Internalization（3 组复用 `M2a` 轨迹，0 额外 API，36 单元）
1. **`w/o Student Trajectory JSD`**（`B`，$\lambda_S = 0$，隔离学生轨迹 JSD 净贡献）
2. **`w/o Teacher Trajectory JSD`**（`H`，$\lambda_S = 1$，验证去掉教师支撑在独立裁判上的简洁性/`JSR` 退化）
3. **`w/ Mixed-trajectory Task KL`**（`D50`，`task_kl_scope="all"`，验证 `Teacher-only KL` 轨迹解耦）

- **移位、可选与取消项**：
  - **`w/o Anchor KL`（12 单元，0 API）** → 移至 **§5.5 Table 4（通用能力保持分析）**，与 `Base` / `Pref-SDPO` 并排直接验证防遗忘作用；
  - **可选跨反馈附录项**：`PRELUDE-Summ` 上仅补 1 组 `Open-loop Memory vs. Full`（15 单元）；`w/o Task KL`、`dev_v2` $\lambda_S \in \{0.25, 0.75\}$、`Forward/Reverse KL` 仅作按需备选；
  - **取消项**：`w/o Natural EOS Mask`（工程正确性修复，由单测 + M1g 审计说明）、三维探针留一、`w/o Freeze Window`、`LoRA Rank`、`Replay K`；`M1a/M1d/M1e` 直接复用历史开发结果归档（0 GPU）。

---

## 第三部分：深度分析实验（Fig. 2–4, Table 3–4 & 附录）

详细指令见 [Stage_A2_analysis_and_mechanisms/01_instruction.md](../experiment_steps/Stage_A2_analysis_and_mechanisms/01_instruction.md)：

1. **E8 — 用户特异性 4×4 交叉评测与相反偏好反事实实验（★ 新增，P0/P1 → 正文 Fig. 2）**：
   - **实验一（0 新训练、0 新生成）**：复用 `M2a` 447 题生成，4×4 交叉评测 4 个用户 LoRA，绘制相对 Base 增益热力图 $G_{i,j}$ 并计算 `Specificity`（含 `Teacher-SFT`/`MIRROR` 对照）与 `PersonalizationGain`；
   - **实验二（仅 3 单元新训）**：固定相同 50 轮问题与 3 seeds，训练相反偏好用户 `hs2_formal_verbose` 对照 `hs2_formal_concise`，直接证明同一模型按用户反馈向相反极性精准分化且保持 `formal` 不变。
2. **E5 — 非平稳局部偏好转向（★ 升至 P1 → 正文 Fig. 3b）**：
   - 80 轮拼接流 `formal_verbose (R1–40) → formal_concise (R41–80)`，加密转向监测点 `R40, R41, R43, R45, R50, R60, R70, R80`，同步绘制记忆/教师/学生三条转向轨迹并定量计算 `InternalizationLag = t_student - t_teacher`（锁定 $A_t \ge 0.80$ 且连续两监测点判定）；对比 `Pref-SDPO (E)`、`Online-ICL`、`Teacher-SFT`、`Online-DPO`、`Legacy Dual-Store`，实测报告 `False Shift Rate`。
3. **E1 + E3 — 通用能力保持与部署成本 / 盈亏平衡（P1 → 正文 Table 4）**：
   - `GSM8K (200)` Exact Match（预设非劣效边际 + 95% CI）、`TruthfulQA-RM`（明确命名为 Truthfulness Score on TruthfulQA Prompts + 200 题 DeepSeek 事实核查）及 `HelpSteer2` 通用质量头；
   - 每基座独立 200 题统一效率测速（`Prompt Tokens / 真实 max_new_tokens=1 TTFT / ms/q / tok/s`）、`merge_lora_fp32` 数值保真、单用户存储（~40 MB bf16）与 **盈亏平衡分析 $N_{\text{break-even}}$**（纳入适应训练开销、Prompt Cache、LoRA 切换与输出长度差异）。
4. **E2 — 在线学习曲线与样本效率（P1 → 正文 Fig. 3a）**：
   - 断点加密为 `R0, R5, R10, R20, R30, R40, R50`，汇报 `AUC` 与达 80% 终态增益所需轮数；
   - `PRELUDE` 严格区分：独立在线编辑方法（`Pref-SDPO`, `GRASP-RTV`, 独立 `MIRROR`）报真实在线累计编辑成本；全方法对比走关键断点（`R0, R10, R25, R40/50`）留出集评测。
5. **E4 — 双轨迹固定前缀 KL 机理分析（P2 → 正文 Fig. 4）**：
   - 构造 **4 列固定前缀 KL 矩阵**（`教师前缀 / Base 前缀 / 历史学生前缀 / EOS`），验证 `Teacher-only`、`Student-only` 与 `Mixed50` 的互补性；高分歧位置严谨命名为 **`High-Disagreement Tokens`** 并抽样核验；OLS 长度回归作为敏感性分析。
6. **E7 — 人工双盲评测与定性案例（★ 升至 P1 → 附录 Table A5–A6 + 正文引用）**：
   - `≥ 2` 位独立标注者对 100 题（`HS2` 2D 50 + `PRELUDE` 50）做双盲评审，分别评任务质量与偏好满足并汇报 IAA（Cohen's $\kappa$）；精选 3 条端到端记忆演化、重写救活与失败案例。
7. **E6 — 反馈鲁棒性（P2 → 附录 Table A3）**：
   - P2 核心：20% 噪声批评（含 **`w/o Confidence`** 对照验证门控抗噪！）与可选 50% 稀疏反馈；常规超参（LoRA 秩、`replay_k`）取消。

---

## 第四部分：最终论文图表蓝图（4 表 4 图紧凑正文 + 附录）

正文严格对齐 Method 章节顺序（先支柱一记忆编译，再支柱二参数内化；先主结果与消融，再 §5 深度分析），避免编号倒挂并压缩篇幅至 **4 表 4 图**（含框架图）：

| 章节 | 编号 | 内容与回答的 RQ |
|---|---|---|
| §3 Method | **Fig. 1** | `Pref-SDPO (E)` 完整框架图（RQ4） |
| §4.2 Main Results | **Table 1** | 主结果表：3 基座（2 家族）× 双数据集 × 5 组零提示方法（15 行，7 指标含 `2D JSR`；问题级 447 题聚类 / PRELUDE 两级分层 Bootstrap + 固定 Table 1 族 Holm 校正）（RQ1） |
| §4.3 Ablation Study | **Table 2** | **单表 7 行双支柱核心消融（`HelpSteer2`, `Qwen2-7B`, 3 seeds）**：区块一记忆与闭环编译（3 组独立在线含 `C1 → C0 → Full` 纯净三阶梯）；区块二参数内化（3 组 0-API：`w/o Student JSD`、`w/o Teacher JSD`、`w/ Mixed Task KL`）；师生传导明细放附录并在正文引用（RQ4） |
| §5.1 Preference Internalization | **Table 3** | 显式 vs 参数化紧凑转置 2×2 表：`Base / Online-ICL / Pref-SDPO / Pref-SDPO+Profile / Oracle-ICL` + 交互效应 $\Delta_{\text{interaction}}$ 与双缺口归因（RQ3） |
| §5.2 User-Specific Personalization | **Fig. 2** | **用户特异性 4×4 相对 Base 增益热力图 $G_{i,j}$（含 SFT/MIRROR Specificity 对照）+ `formal_concise` vs `formal_verbose` 反事实对比**（RQ2） |
| §5.3 Online Adaptation Dynamics | **Fig. 3** | **多子图合图**：(a) 静态在线学习曲线（`R0/R5/R10..R50` + `PRELUDE` 真实在线累计成本）；(b) 非平稳局部偏好转向（`R40..R45..R80` 三线轨迹、$A_t \ge 0.80$ 判定与 `InternalizationLag`）（RQ1, RQ5） |
| §5.4 Dual-Trajectory Mechanism | **Fig. 4** | 4 类固定前缀 KL 内化矩阵 + `High-Disagreement Tokens` 抽样核验与梯度/因子机理（谨慎区分相关性与因果）（RQ4） |
| §5.5 Capability & Efficiency | **Table 4** | 通用能力保持（含 `Base / Pref-SDPO w/o Anchor / Pref-SDPO` 专项对照：`GSM8K`, `TruthfulQA-RM`, `Quality`）+ 每基座独立 200 题统一效率基准（真实 `max_new_tokens=1` TTFT / 吞吐 / 存储）与盈亏平衡 $N_{\text{break-even}}$（RQ5, RQ6） |
| 附录 | **Table A1–A6** | `Online-DPO` 单基座对照；记忆编译师生传导明细与重写日志统计；可选 `PRELUDE-Summ Open-loop` 跨反馈验证；M1a/M1d/M1e/M1g 简化与 EOS 审计归档；`256/512` 预算；20% 噪声（含 `w/o Conf`）与可选稀疏反馈；人工双盲详细协议与定性/失败案例 |

---

## 第五部分：执行优先级与重新核算的算力预算（单卡 H100 80GB）

| 优先级 | 实验模块 | 预估 H100 卡时 | 核心交付 |
|---|---|---:|---|
| **P0** | P0 代码与统计修复（PRELUDE 固定测试集、独立 `MIRROR`、`R5` 断点、`--eval_tag`、200 题 TTFT、聚类 Bootstrap） | `0 h`（CPU） | 扫清所有公平性与统计隐患 |
| **P0** | **M2a (`Qwen2-7B`) 核心 5 组主表**（156 训练单元）+ **Table 3 (`ICL / E+Profile / Oracle`)** + **E8 用户交叉热力图 & `formal_verbose` 反事实** | `~35–44 h` | Table 1 (Qwen2)、Table 3、Fig. 2 |
| **P0** | **M2b (`Qwen3-8B`) & M2c (`Llama-3.1-8B`) 核心 5 组主表**（各 156 训练单元）+ 跨基座 Table 3 | `~68–84 h` | 完整 15 行 Table 1 + 跨基座 Table 3 |
| **P1** | **Stage A1 精简消融核心**（Table 2 6 变体 72 单元 + 归入 Table 4 的 `w/o Anchor KL` 12 单元 = 84 单元） | `~11–14.5 h` | 完整 Table 2（单表 7 行）+ `w/o Anchor` 专项 |
| **P1** | **E5 非平稳转向** + **E1/E3 通用能力与延迟盈亏平衡** + **E2 曲线** + **E7 人工双盲（0 GPU）** | `~11–15 h` | Fig. 3、Table 4、人工背书 |
| **P2** | **E4 4 类前缀 KL 机理** + **E6 20% 噪声/可选稀疏鲁棒性（含 `w/o Conf`）** + **附录 `Online-DPO`（Qwen2）** + 可选 `PRELUDE-Summ Open-loop`（15 单元） | `~13–18 h` | Fig. 4 + 核心附录表 |
| **P3（按需）** | `w/o Task KL`、`dev_v2` $\lambda_S \in \{0.25, 0.75\}$、`Forward/Reverse KL`（仅按需触发） | `~0–6 h` | 预算充裕或 rebuttal 按需补 |
