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
| **RQ4** | 为什么需要“记忆闭环编译 + 混合轨迹解耦蒸馏”双支柱？ | 双支柱核心消融（Table 2a 记忆编译含独立在线固定置信桥接、Table 2b 参数内化）+ **4 类固定前缀 KL 机理矩阵** | **Table 2** + **Fig. 4** |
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
  4. `MIRROR`（**独立在线交互**，自身学生轨迹 + 参考解自教师 JSD；`PRELUDE` 用真实编辑作参考解，`HS2` 用本地冻结基座按批评修订生成参考解；如实标注为适配在线任务版）
  5. **`Pref-SDPO (E)`**（**独立在线交互**，冻结完整框架）
  - *移出主表的方法*：`Teacher-Only JSD` → **Table 2b 消融（仅 Qwen2）**；`Online-DPO` → **附录（仅 Qwen2）+ 非平稳转向**；`GKD-style` → **正式矩阵取消（保留代码与单测）**。
- **7 个核心结果列**：`Summ.↓ | Email↓ | Acc.↑ | Crea.↑ | Conc.↑ | 2D↑ | JSR↑`（`Quality` 纳入 Table 2b & Table 4，延迟/成本纳入 Table 4）。
- **统计与评测严谨口径**：
  - 采用**问题级聚类配对 Bootstrap**（`HelpSteer2`, $N=447$）与**用户-文档层级配对 Bootstrap**（`PRELUDE`）+ Holm 校正 + 3-seed `Mean ± Std` 与逐 seed 差值；
  - 模拟用户（OpenAI）与独立 LLM 裁判（DeepSeek Pointwise，消除 A/B 顺序偏置，$\kappa=0.9646$）对三基座严格跨家族；`ArmoRM-Llama3-8B` 在 `Llama-3.1` 上同属 Llama 家族，以 DeepSeek 与人工双盲交叉复核；
  - **正式留出集严格防泄漏**：禁止基于正式测试集分数做任何筛选、调参或止损决策。

### 1.2 Table 3：显式记忆 vs 参数化内化 2×2 对照与真值参照（0 新训练）
紧接主结果呈现，正面回答“为何不直接把档案放进 Prompt？”与“参数记忆和文本记忆能否互补？”：
- 对比 5 行（三基座全覆盖，**0 新训练**）：`Base`、`Online-ICL`（`π_0(·|x, P_u*)`）、`Pref-SDPO (E)`（`π_u(·|x)`）、**`Pref-SDPO (E) + Profile`**（`π_u(·|x, P_u*)`）、`Oracle-ICL`（真值偏好参照，明确不称为数学绝对上界）；
- 汇报绝对性能差（主）+ `Internalization Ratio`（辅，分母 `< 1.0` 时报 `N/A`，不截断 `>100%`）+ `Induction Gap` 与 `Internalization Gap`。

---

## 第二部分：系统消融实验方案（Table 2a + Table 2b，主基座 `Qwen2-7B`）

详细指令见 [Stage_A1_systematic_ablations/01_instruction.md](../experiment_steps/Stage_A1_systematic_ablations/01_instruction.md)：

### 2.1 Table 2a — 支柱一：记忆与闭环编译器端到端核心消融（P1 最高优先级）
在 `HelpSteer2`（4 流 × 3 seeds）与 `PRELUDE-Summ`（5 用户 × 3 seeds）上端到端验证 $\text{Better Memory} \to \text{Better Teacher} \to \text{Better Student}$，**同步汇报 `Teacher IF / Student IF / Teacher JSR / Student JSR / Edit Cost` 及 $\Delta_T, \Delta_S$**：
- **P1 核心 5 组（正文 Table 2a，全员独立在线交互）**：
  1. `Open-loop Memory`（`open_loop_summarize`，验证完整结构化记忆+编译的总收益）
  2. `Legacy Dual-Store`（去行为证据短语与多轴精确归并）
  3. **`w/o Compiler (Greedy K=1, Fixed Conf=1.0)`**（纯净三阶梯起点）
  4. **`Full Compiler + Fixed Conf=1.0` (`A1_C0_full_fixed_conf`)**（**纯净三阶梯中点**，独立在线交互，与 `C1` 和 `Full` 彻底消除交互机制与动态置信度双混杂！）
  5. `w/o Diagnostic Rewrite`（保留 $K=4$ 与三维探针，仅关闭 1 轮重写）
- **P2 精细 4 组（附录，`HelpSteer2`）**：三维探针留一（`w/o M_adv`、`w/o M_ent`、`w/o M_ctrl`）与 `w/o Consolidation Freeze Window`。

### 2.2 Table 2b — 支柱二：参数内化核心消融（P1 正文，0 额外训练 API）
严格复用 `M2a` `Pref-SDPO (E)` 在线档案与轨迹（`HelpSteer2` 4 流 × 3 seeds，独立 `anchor_rng` 隔离 Anchor 随机流），汇报 `Crea.↑ | Conc.↑ | 2D↑ | JSR↑ | Quality↑`：
1. **`Pref-SDPO (Full)`**（复用 `M2a`）
2. **`w/o Student JSD` (`B`, `teacher_only_jsd`)**（$\lambda_S = 0$，隔离学生轨迹 JSD 净贡献）
3. **`w/o Teacher JSD` (`H`, `student_only_jsd`)**（$\lambda_S = 1$，验证去掉教师支撑的长度/JSR 退化）
4. **`w/ Mixed Task KL` (`D50`)**（`task_kl_scope="all"`；严谨表述为“将部分任务正则预算分给学生轨迹未带来稳定额外收益，故采用更简洁的 Teacher-only KL”）
5. **`w/o Task KL`**（`beta_kl=0.0`，验证任务正则必要性）
6. **`w/o Confidence`**（$w(P_u^*) \equiv 1.0$，验证相同历史监督下的动态置信度加权贡献）
7. **`w/o Anchor KL`**（`beta_anc=0.0`，与 `GSM8K`/`TruthfulQA-RM` 通用审计联动）

- **附录扩展（P2/P3，0 训练 API）**：
  - 开发集（`dev_v2`）补 $\lambda_S \in \{0.25, 0.75\}$ 形成 $\{0, 0.25, 0.5, 0.75, 1.0\}$ 完整配比敏感性曲线（及固定 $1.0 K_T$ 叠加 $K_S$ 的机理对照）；
  - 同 50/50 轨迹下的散度族对比（`Mixed-Forward-KL` / `Mixed-Reverse-KL` vs `Mixed-JSD`，同步汇报有效梯度范数）；
  - `w/o Natural EOS Mask`（工程修复审计，放附录）；
  - M1a/M1d/M1e 负向/简化消融归档（复用已有开发结果，注明开发集与历史 EOS 协议，不重训）。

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
7. **E6 — 反馈鲁棒性与低优先级超参敏感性（P2/P3 → 附录 Table A3–A4）**：
   - P2：20% 噪声批评（新增 **`w/o Confidence`** 对照验证门控抗噪！）与 50% 稀疏反馈；
   - P3：LoRA 秩 $r \in \{4, 8, 16\}$、`replay_k` $\in \{0, 1, 3, 5\}$。

---

## 第四部分：最终论文图表蓝图（4 表 4 图紧凑正文 + 附录）

正文严格对齐 Method 章节顺序（先支柱一记忆编译，再支柱二参数内化；先主结果与消融，再 §5 深度分析），避免编号倒挂并压缩篇幅至 **4 表 4 图**（含框架图）：

| 章节 | 编号 | 内容与回答的 RQ |
|---|---|---|
| §3 Method | **Fig. 1** | `Pref-SDPO (E)` 完整框架图（RQ4） |
| §4.2 Main Results | **Table 1** | 主结果表：3 基座（2 家族）× 双数据集 × 5 组零提示方法（15 行，7 指标含 `2D JSR`；问题级 447 题聚类 / PRELUDE 两级分层 Bootstrap + 固定 Table 1 族 Holm 校正）（RQ1） |
| §4.3 Ablation Study | **Table 2** | 双支柱核心消融：**Table 2a 记忆与闭环编译**（5 组端到端在线含独立 `Full+Fixed Conf` 桥接，师生双指标 $\Delta_T, \Delta_S$）；**Table 2b 参数内化**（7 组 0-API，独立 `anchor_rng` 消除回放偏移）（RQ4） |
| §5.1 Preference Internalization | **Table 3** | 显式 vs 参数化紧凑转置 2×2 表：`Base / Online-ICL / Pref-SDPO / Pref-SDPO+Profile / Oracle-ICL` + 交互效应 $\Delta_{\text{interaction}}$ 与双缺口归因（RQ3） |
| §5.2 User-Specific Personalization | **Fig. 2** | **用户特异性 4×4 相对 Base 增益热力图 $G_{i,j}$（含 SFT/MIRROR Specificity 对照）+ `formal_concise` vs `formal_verbose` 反事实对比**（RQ2） |
| §5.3 Online Adaptation Dynamics | **Fig. 3** | **多子图合图**：(a) 静态在线学习曲线（`R0/R5/R10..R50` + `PRELUDE` 真实在线累计成本）；(b) 非平稳局部偏好转向（`R40..R45..R80` 三线轨迹、$A_t \ge 0.80$ 判定与 `InternalizationLag`）（RQ1, RQ5） |
| §5.4 Dual-Trajectory Mechanism | **Fig. 4** | 4 类固定前缀 KL 内化矩阵 + `High-Disagreement Tokens` 抽样核验与梯度/因子机理（谨慎区分相关性与因果）（RQ4） |
| §5.5 Capability & Efficiency | **Table 4** | 通用能力保持（`GSM8K`, `TruthfulQA-RM`, `Quality`）+ 每基座独立 200 题统一效率基准（真实 `max_new_tokens=1` TTFT / 吞吐 / 存储）与盈亏平衡 $N_{\text{break-even}}$（RQ5, RQ6） |
| 附录 | **Table A1–A6** | `Online-DPO` 单基座对照；M1a/M1d/M1e 简化归档；$\lambda_S$ 5 点敏感性与散度/EOS 掩码；三维探针留一与冻结窗；`256/512` 预算；噪声/稀疏鲁棒性（含 `w/o Conf`）与 LoRA/Replay 敏感性；人工双盲详细协议与定性/失败案例 |

---

## 第五部分：执行优先级与重新核算的算力预算（单卡 H100 80GB）

| 优先级 | 实验模块 | 预估 H100 卡时 | 核心交付 |
|---|---|---:|---|
| **P0** | P0 代码与统计修复（PRELUDE 固定测试集、独立 `MIRROR`、`R5` 断点、`--eval_tag`、200 题 TTFT、聚类 Bootstrap） | `0 h`（CPU） | 扫清所有公平性与统计隐患 |
| **P0** | **M2a (`Qwen2-7B`) 核心 5 组主表**（156 训练单元）+ **Table 3 (`ICL / E+Profile / Oracle`)** + **E8 用户交叉热力图 & `formal_verbose` 反事实** | `~35–44 h` | Table 1 (Qwen2)、Table 3、Fig. 2 |
| **P0** | **M2b (`Qwen3-8B`) & M2c (`Llama-3.1-8B`) 核心 5 组主表**（各 156 训练单元）+ 跨基座 Table 3 | `~68–84 h` | 完整 15 行 Table 1 + 跨基座 Table 3 |
| **P1** | **Stage A1 消融核心**（Table 2a 5 组独立在线含 `A1_C0` + Table 2b 6 组 0-API） | `~25–32 h` | 完整 Table 2a + Table 2b |
| **P1** | **E5 非平稳转向** + **E1/E3 通用能力与延迟盈亏平衡** + **E2 曲线** + **E7 人工双盲（0 GPU）** | `~11–15 h` | Fig. 3、Table 4、人工背书 |
| **P2** | **E4 4 类前缀 KL 机理** + **Table 2a 探针留一/冻结窗** + **E6 噪声/稀疏鲁棒性（含 `w/o Conf`）** + **附录 `Online-DPO`（Qwen2）** | `~18–24 h` | Fig. 4 + 核心附录表 |
| **P3** | 开发集 $\lambda_S \in \{0.25, 0.75\}$、散度族（Forward/Reverse KL）、`No EOS Mask`、LoRA Rank / Replay 敏感性 | `~8–12 h` | 预算充裕时补全附录 |
