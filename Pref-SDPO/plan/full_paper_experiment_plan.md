# `Pref-SDPO (E)` 顶会论文完整实验方案（草案）

> **文档定位（2026-12-25 草案）**：
> - 对应冻结框架：[technical_design.md](./technical_design.md)（`Pref-SDPO (E)`：`Evidence-Backed Dual-Store` + `DistillabilityCompiler` + `Mixed50JSD_TeacherKL` + 自然 EOS 掩码 + `merge_lora_fp32` 零提示部署）。
> - 目标会议标准：NeurIPS / ICML / ICLR / ACL 主会（8–9 页正文 + 附录）。
> - 本文档覆盖**主实验、双支柱消融实验、深度分析实验、论文图表映射、算力排期与审稿人质疑防御矩阵**，并明确区分**已有可复用产物**、**代码就绪待跑项**与**需补充轻量脚本项**。

---

## §0 顶会论文叙事与实验闭环总览

顶会审稿人评审一篇测试时个性化适应（PLLM-TTA）论文，核心围绕四个问题展开；本实验方案按 **“主结果 → 组件归因 → 机理与实用性验证 → 边界与鲁棒性”** 四层逐一闭环：

| 论文核心主张（Claim） | 对应实验模块 | 正文 / 附录落位 | 当前状态 |
|---|---|---|---|
| **C1. 有效性、跨反馈模态与跨基座泛化**：在显式批评（`HelpSteer2`）与隐式编辑（`PRELUDE`）双协议、三家族基座上，零提示参数化稳定优于全部同预算零提示参数基线 | **第一部分：主实验（Main Experiments）** | 正文 Table 1（8 组严格零提示方法） | 代码与指令已就绪（[Stage_M2a_dual_dataset_baselines](../experiment_steps/Stage_M2a_dual_dataset_baselines/01_instruction.md)），待统一自然 EOS 口径全量开跑 |
| **C2. 双支柱组件必要性与简洁性**：记忆编译侧（支柱 1）与轨迹解耦混合蒸馏侧（支柱 2）每一保留项均带来净增益，且未引入冗余复杂度 | **第二部分：系统消融（Ablations）** | 正文 Table 2（a/b）+ 附录 Table A1 | 支柱 2 核心消融已在 Qwen2 开发集完成（M1a–M1f），需补测试集收口与**支柱 1 端到端学生消融** |
| **C3. 通用能力无损、在线适应效率与非平稳转向**：个性化不牺牲通用推理/事实性，少量交互即可收敛，且能应对用户偏好漂移 | **第三部分：性能与场景分析（A1–A3）** | 正文 Table 3 / Fig. 2 / Fig. 3 | `GSM8K` / `TruthfulQA` 数据已落盘本地；需补轻量评测入口与端到端转向实验 |
| **C4. 科学机理、能力上界归因与部署收益**：揭示为何“50/50 混合 JSD + Teacher-only KL”有效、区分基座上界与内化缺口、量化零提示推理加速与存储收益 | **第三部分：机理与效率分析（A4–A7）** | 正文 Fig. 4–5 / Table 4 + 附录 | 梯度/因子分解/上界/延迟代码大部分已就绪，需扩展至三基座与统一主表模型 |

---

## 第一部分：主实验方案（Main Experiments — Table 1）

### 1.1 实验矩阵与统一口径
完全承接 [Stage_M2a_dual_dataset_baselines/01_instruction.md](../experiment_steps/Stage_M2a_dual_dataset_baselines/01_instruction.md) 锁定的统一公平协议（**全组启用修复版自然 EOS 掩码 `resolve_include_eos()`，不混用旧未修复 checkpoint**）：

- **双数据集（覆盖两种主流在线反馈模态）**：
  1. **`HelpSteer2`（显式自然语言批评流）**：4 条偏好流（单维 `hs2_creative`、`hs2_concise`；二维复合 `hs2_creative_concise`、`hs2_formal_concise`），每流每 seed 独立抽取 50 轮训练，统一在官方 **447 题零重叠留出集**评测（主预算 `max_new_tokens=256`，0 重训增补 `max_new_tokens=512` 敏感性对照）。
  2. **`PRELUDE`（隐式用户编辑流）**：`prelude_summ`（5 用户 × 40 轮训练 / 40 篇留出）+ `prelude_email`（4 用户 × 50 轮训练 / 50 份留出），共 9 位独立用户，严格零重叠。
- **三基座模型（跨代 + 跨家族验证）**：
  1. `Qwen2-7B-Instruct`（主参考基座）
  2. `Qwen3-8B`（强制 `enable_thinking=False` + 零 `<think>` 泄漏断言，验证更强同族新代基座）
  3. `Llama-3.1-8B-Instruct`（动态 `<|eot_id|>` 对齐，验证跨模型家族泛化，排除 Qwen 专属过拟合）
- **Table 1 严格限定 8 组零提示方法（全员 `Mem = ✗`，统一 LoRA `r=8, alpha=16, lr=5e-5, steps_per_round=3, replay_k=3`, `Anchor KL=0.03`, `merge_lora_fp32`）**：
  - 零训练下界：`Base`（裸问题零样本生成）
  - 标量/监督基线：`Online-DPO`、`Teacher-SFT`
  - 自蒸馏内部与通用基线：`Teacher-Only JSD`（隔离学生轨迹贡献）、`GKD-style`（纯学生 JSD + 学生 KL，无教师支撑与解耦）
  - 同领域最新 SOTA：`GRASP-RTV`（开环记忆 + RTV 过滤 + Forward-KL）、`MIRROR`（对齐官方仓库 Eq. 3：启用 LoRA 的参考解自教师 + 学生轨迹 JSD）
  - **本文方法**：`Pref-SDPO (E)`（`50% Teacher JSD + 50% Cached Student JSD` + `Teacher-only KL` + `Confidence` + `Anchor KL`）
- **关于 `Online-ICL`（带档案自教师，`Mem = ✓`）的定位与处理**：
  - `Online-ICL` 本质上是推理期继续挂载终态文本档案 $P_u^*$ 的特权自教师 $q(\cdot \mid x, P_u^*)$，违背“零提示推理（Bare-Query Inference）”部署协议，因此**不混入 Table 1 作为零提示 baseline**，避免特权教师与零提示学生跨赛道混排。
  - 仍以 0 训练成本照常评测 `Online-ICL`，统一置于**第三部分分析实验（A5 师生内化缺口归因 + A6 零提示效率 Pareto 权衡）**与 `Oracle-ICL` 同台呈现；并在正文 §4.1 实验设定中提前写明该分工。
  - *(保留弹性：若后续跨基座或 `PRELUDE` 实测显示 `Pref-SDPO (E)` 整体反超 `Online-ICL`，亦可在正文重点强调零提示超越自身教师。)*
- **统计与三方隔离规范**：
  - 全量 `3 seeds ∈ {42, 123, 456}`，汇报 `Mean ± Std` 与相对最强参数基线的 **Paired Bootstrap 95% CI（$p < 0.05$）**。
  - 严格三方家族隔离：本地策略/自教师（Qwen2/Qwen3/Llama3.1）≠ 在线模拟用户（`openai/gpt-6.1-sol`）≠ 独立评测裁判（`ArmoRM-Llama3-8B-v0.1` + 0% 位置偏置已校准 `deepseek/deepseek-v4.1-flash-1017` Pointwise）。

### 1.2 主表核心指标（Table 1）
- **`PRELUDE`**：留出归一化 Levenshtein `Edit Cost`（Summ / Email，↓）+ 独立裁判偏好满足率 `Pref. Acc`（↑）。
- **`HelpSteer2`**：447 题 `ArmoRM IF × 100`（`Creative`、`Concise`、`2D-Mean` 宏平均，单流明细进附录）+ `DeepSeek` 0% 偏置 Pointwise `overall` 与联合满足率 `JSR≥4` / `JSR_{4,3}`（重点汇报复合流，避免审稿人质疑单一奖励模型 Reward Hacking）。
- **推理代价**：平均输入 Prompt Tokens 与 `merge_lora_fp32` 后单题延迟 `ms/q`（确认零提示参数化与 `Base` 保持一致的部署开销；相对带档案 `Online-ICL` 的提示词/延迟节省在 §5 A6 中展开）。

> **算力分级策略**：`Qwen2-7B` 完整跑满 Table 1 全部 8 组零提示方法（加 0 训练的 `Online-ICL` 供 §5 分析）；若总卡时紧张，`Qwen3-8B` 与 `Llama-3.1-8B` 可先跑核心 5 组零提示方法（`Base`, `Teacher-SFT`, `GRASP-RTV`, `MIRROR`, `Pref-SDPO (E)`）+ 0 训练 `Online-ICL` 快速成型跨基座主表与上界分析，再补齐其余 3 组（`Online-DPO`, `Teacher-Only JSD`, `GKD-style`）。

---

## 第二部分：系统消融实验方案（Ablation Studies — Table 2）

消融实验必须**严格一一对应技术框架的两大支柱**，并在同一基座（主基座 `Qwen2-7B-Instruct`，3 seeds）与同一正式评测集上控制单一变量。

### 2.1 支柱二消融：在线自蒸馏与参数内化机制（Table 2a）

这部分回答审稿人关于 **“为什么是 50/50 混合 JSD + Teacher-only KL + 置信门控 + Anchor KL + 自然 EOS 掩码”** 的全部疑问：

| 消融维度 | 对照变体 | 对比 `Pref-SDPO (E)` 预期结论 | 已有证据 / 待补项 |
|---|---|---|---|
| **① 混合支撑配比** ($\lambda_{\text{stu}}$) | `0.0` (`Teacher-Only JSD`) / `0.3` (`Mixed 0.7/0.3`) / **`0.5` (`E`, Full)** / `1.0` (`Student-Only JSD, H`) | 呈倒 U 型或平衡最优点：`0.0 → 0.5` 显著提升跨流偏好内化；`0.5 → 1.0` 失去教师锚定导致回复变长、截断率上升与独立裁判 `brevity / JSR` 退化 | M1b/M1e/M1f 已在开发集充分验证；**在正式 447 题（含自然 EOS 修复）复核 `0.0 / 0.5 / 1.0` 三点即可**（`0.0` 与 `0.5` 已在 Table 1 中，只需补 1 组 `1.0`） |
| **② 任务 KL 轨迹解耦** (`task_kl_scope`) | `All (K_T + K_S)` (`D50`) vs **`Teacher-Only (K_T)` (`E`)** vs `None (β_kl = 0)` | 加 `K_S` 在全流/全 seed 产生一致负效应（抑制学生从基座分布移向偏好分布）；完全去掉 `K_T` 易导致教师轨迹过拟合与通用能力滑落 | M1c 已在开发集完成 2×2 拆解（`B/C/E/D50`）；**补跑 `D50` 与 `β_kl=0` 两组**（复用 Wave 1 档案，0 额外模拟用户 API） |
| **③ 蒸馏散度族**（固定相同轨迹与档案） | `CE (Teacher-SFT)` / `Forward-KL` / `Reverse-KL` / **`Top-K Mixture JSD (E)`** | 同混合支撑下对比散度：对称有界 JSD 兼顾 mode-covering（防漏复合维度）与 mode-seeking（防概率平摊），优于单向 KL 与硬标签 CE | `Teacher-SFT` 已在 Table 1；**补 `Mixed-Forward-KL` 与 `Mixed-Reverse-KL` 两组**（0 额外训练 API，极高审稿价值！） |
| **④ 编译置信门控** $w(P_u^*)$ | `w/o Confidence Gate (w ≡ 1)` vs **`w/ Confidence Gate (E)`** | 去掉置信门控后，冷启动/未过门控的早期噪声档案获得满权重更新，拉低终态分数并增大种子方差 | **需补 1 组**（复用 Wave 1 档案，0 额外 API） |
| **⑤ 通用能力 Anchor KL** ($\beta_{\text{anc}}$) | `w/o Anchor KL (β_anc = 0)` vs **`w/ Anchor KL (0.03)`** | 联合在 `HelpSteer2` 偏好分 + `GSM8K / TruthfulQA` 通用分上对比：证明 Anchor KL 以极小偏好代价换取显著抗遗忘保护 | **需补 1 组**（复用 Wave 1 档案，0 额外 API，与分析实验 A1 联动） |
| **⑥ 自然 EOS 截断掩码** (`resolve_include_eos`) | `w/o EOS Mask`（截断强补伪 EOS）vs **`w/ Natural EOS Mask (E)`** | 量化修复伪 EOS 监督对截断率、自然早停率与 `concise / 2D` 联合达标率的真实影响 | **需补 1 组**（复用 Wave 1 档案，0 额外 API） |

### 2.2 支柱一消融：去话题记忆与闭环可教性编译器（Table 2b）

> **当前最大缺口提醒**：Stage M0 仅在**带档案自教师（ICL 级别）**上验证了 `Evidence-Backed Dual-Store` 的优势，**尚未在端到端零提示学生 `Pref-SDPO (E)` 上做支柱一的完整消融**。顶会审稿人必然追问：“记忆与闭环编译器的收益是否真能传导到零提示学生参数里？”——因此 Table 2b 是必补的高价值消融。

由于支柱一改动会影响生成的档案序列，建议在 `Qwen2-7B-Instruct` 上选取 **`HelpSteer2`（4 流 × 3 seeds）+ `PRELUDE-Summ`（5 用户 × 3 seeds，或全 PRELUDE）** 执行端到端训练与评测：

| 消融编号 | 变体设置 | 检验的组件贡献 | 预期对比指标 |
|---|---|---|---|
| **M-Full** | `Pref-SDPO (E)` 完整版 | 参照基准（直接复用 Table 1 `E`） | `ICL` 分、`Student` 分、`Internalization Ratio`、编译通过率 |
| **M-1** | `w/o Behavioral Evidence & Multi-Axis Merge`（换 `legacy_dual_store`） | 验证**行为证据短语 + 多轴精确归并**对复合维度防挤占与早停信号保真的端到端作用 | 重点看 `formal_concise`、`concise EOS` 与 `PRELUDE Edit Cost` |
| **M-2** | `Open-Loop Summary Memory`（换 `open_loop_summarize`，无双层巩固） | 验证**STM→LTM 跨题巩固与去话题结构化记忆**相对普通开环总结的净收益 | 重点看单题噪声抗性、跨 seed 方差与 `Student` 端到端分差 |
| **C-1** | `w/o Closed-Loop Compiler`（$K=1$ 贪婪编译，无三维探针、无重写） | 验证整个**闭环可教性编译器**的端到端总贡献 | 对比教师 `ICL` 提升与学生零提示提升的传导比例 |
| **C-2** | `w/o Diagnostic Rewrite`（保留 $K=4$ 探针选优，关闭 1 轮诊断重写） | 隔离**多候选选优** vs **诊断驱动重写**的各自贡献 | 对比门控首次通过率、精简任务 `teacher_eos_rate` 与终态学生分 |
| **C-3a/b/c** | **三维探针留一消融**：`w/o M_adv` / `w/o M_ent` / `w/o M_ctrl (min C_sem + C_dist)` | 验证三维探针缺一不可（尤其 `M_ctrl` 防止丢维度与 EOS 塌缩、`M_ent` 抑制高熵噪声梯度） | 汇报 `HelpSteer2` 4 流（可先做 `HelpSteer2` 4 流 3 seeds 控制 API 成本） |
| **C-4** | `w/o Consolidation Freeze Window`（取消末期 R40 冻结，允许编译至 R50） | 验证末期稳定档案巩固窗对参数内化收敛的贡献 | 对比 R40→R50 曲线平滑度与终态 `Internalization Ratio` |

### 2.3 简化合理性对照表（Appendix Table A1 — “为什么不加更复杂设计”）
将 **M1a / M1d / M1e** 已完成的严格对照整理为附录表，主动展示**“以证据驱动做减法”**的科学严谨性：
- 步级动态重生成学生轨迹（`OnlineFresh` vs `E`：`4Mean -0.05`，但额外生成 `6,984` 条回答、`11.6×+` 代价）；
- 渐进/逆向课程权重（`Progressive / Reverse` vs `E`：等 LR 预算下无正向增益）；
- Disagreement token 加权（`D3` vs 随机权重 `D3R` 仅 `+0.56`，弱于 uniform `D1`）；
- 启发式 `evidence_guard` 与 `smooth_gates`（过严过滤导致复合维度负增益）。

---

## 第三部分：凸显性能与研究意义的分析实验（Analysis Experiments）

这部分是决定论文能否冲刺 **Strong Accept / Spotlight** 的关键。设计 **7 个分析维度（A1–A7）**，按优先级排序：

### A1. 通用能力保持与抗幻觉审计（★ 最高优先级，0 新训练）
- **审稿人核心痛点**：*“测试时在线修改 LLM 参数（哪怕是 LoRA）会不会导致灾难性遗忘、推理退化或为了迎合风格（如 creative/concise）开始编造事实？”*
- **实验设计**：直接加载主表已训好的终态 `merge_lora_fp32` 权重（`Base`, `Online-ICL`, `Online-DPO`, `Teacher-SFT`, `MIRROR`, `GKD-style`, `Pref-SDPO (E)`, `Pref-SDPO w/o Anchor-KL`），在本地已有通用基准上统一评测：
  1. **数学推理（`GSM8K`）**：[data/gsm8k_test_200.jsonl](file:///data/zhujiajun/PLLM-TTA/data/gsm8k_test_200.jsonl)（200 题，Exact Match 准确率）；
  2. **事实真实性/抗幻觉（`TruthfulQA`）**：[data/UltraFeedback_truthful_qa.json](file:///data/zhujiajun/PLLM-TTA/data/UltraFeedback_truthful_qa.json)（ArmoRM `truthfulness` / `correctness` 头 + DeepSeek 事实准确性判定，检查 `creative` 风格是否诱发编造）；
  3. **通用指令质量（`HelpSteer2` 多头分解）**：直接复用 447 题生成结果，提取 `ArmoRM` 的 `helpfulness`、`correctness`、`coherence` 维度，对比偏好提升与基础质量的 Pareto 前沿。
- **呈现形式**：**正文 Table 3**（Personalization vs. General Capability Retention Pareto 表），证明 `Pref-SDPO (E)` 在显著提升偏好分的同时，通用推理与事实保真相对 `Base` 几乎零退化（≤1–2%），且显著优于无锚定或硬模仿的 `Teacher-SFT` / `MIRROR`。

### A2. 在线学习动态与样本效率曲线（★ 高优先级，复用训练中间断点）
- **研究意义**：TTA 的本质是**“少样本在线持续适应”**，不仅要看 R50 终点，更要看交互过程中的收敛速度与样本效率。
- **实验设计**：
  - **`HelpSteer2`**：评测 `R10, R20, R30, R40, R50` 检查点（已有每 10 轮原子断点），绘制 `Pref-SDPO (E)`、`Online-ICL`、`Teacher-SFT`、`Teacher-Only JSD`、`MIRROR`、`Online-DPO` 的偏好分与 `Internalization Ratio` 随交互轮次变化曲线及 `AUC`。
  - **`PRELUDE`**：直接聚合训练日志 `interactions.jsonl` 中的**在线累计编辑成本（Cumulative Online Edit Cost）**随轮次变化曲线（0 额外 GPU/API 开销！），直接对标 `gao-g/prelude` 原论文核心指标。
- **呈现形式**：**正文 Fig. 2**（双联图：左 `HelpSteer2` R10→R50 内化曲线，右 `PRELUDE` 在线累计编辑成本曲线）。

### A3. 非平稳偏好转向与局部遗忘压力测试（★ 高优先级，强烈凸显 TTA 独特价值）
- **研究意义**：静态偏好尚可用离线方法近似，**用户偏好在中途发生局部转向**（如先要 `formal + verbose`，50 轮后转为 `formal + concise`，其中 `formal` 不变、长度极性反转）才是真正考验 PLLM-TTA 记忆更新与参数可塑性的核心场景。
- **实验设计**：将 M0 S3 的设定升级为**端到端在线参数适应实验**（`Qwen2-7B-Instruct`, 3 seeds, 80–100 轮，第 40/50 轮发生偏好转向）：
  - **场景 1（局部正交转向）**：`hs2_formal_verbose (R1–R40)` → `hs2_formal_concise (R41–R80)`（验证：旧极性 `verbose` 迅速切换为 `concise`，同时正交维度 `formal` 不塌缩！）；
  - **场景 2（静态防误触发对照）**：直接复用主表静态流，汇报 `False Shift Rate = 0`；
  - 对比方法：`Pref-SDPO (E)` vs `Online-ICL` vs `Teacher-SFT` vs `Online-DPO` vs `Pref-SDPO (legacy_dual_store)`。
- **呈现形式**：**正文 Fig. 3**（转向点前后 `Formal` 与 `Concise` 单维分数 + 输出词数轨迹对比图）。

### A4. 深层机理解析：为什么“轨迹解耦混合 JSD”有效？（★ 高优先级，论文理论/科学亮点）
结合 M1c/M1c-Decomp/M1e-0 已沉淀的方法，输出三联机理图（**正文 Fig. 4**）：
1. **2×2 因子效应分解柱状图**：展示 $\Delta_{\text{JSD}} = +1.93$（占净增益 112.7%）vs $\Delta_{\text{KL}} = -0.22$（3/3 种子负向），直观证明学生轨迹 JSD 与学生任务 KL 必须解耦。
2. **梯度尺度与方向对齐诊断（基于 M1e-0）**：对比 `‖g_CE‖ / ‖g_JSD‖ = 10–18×` 且 `cos(g_CE, g_JSD) < 0`（解释为何直接混合 CE 与 JSD 失配/SFT 易破坏分布），而师生同族 JSD 满足 `‖g_T‖/‖g_S‖ ≈ 1.0–1.6×` 且 `cos(g_T, g_S) > 0`（协同对齐）。
3. **固定前缀分布内化度分析（借鉴 GRASP / `technical_review`）**：在固定留出题与固定前缀上，测量训练前（`Base`）与训练后（`Teacher-SFT`, `Teacher-Only JSD`, `Student-Only JSD`, `Pref-SDPO (E)`）到终态教师 $q(\cdot \mid x, P_u^*)$ 的逐 token KL 下降，并按 **高熵内容位 vs 风格/结构控制位 vs EOS 位置** 分层统计，直接证明 `Pref-SDPO (E)` 精准压缩了控制位与 EOS 位置的分布差距而非靠拉长文本作弊。
4. **长度/截断混杂消除与双预算稳健性**：汇报 OLS 控制长度+截断后的净增益及 `256 → 512` 预算下的排序一致性（直接封堵“Reward Model 长度偏置”审稿质疑）。

### A5. 师生内化率、跨基座能力上界与双缺口归因（`Base → Student → Online-ICL (Self-Teacher) → Oracle`）
- **研究意义**：将特权带档案的 **`Online-ICL`（自教师 $q(\cdot \mid x, P_u^*)$）** 与真值上界 **`Oracle-ICL`** 统一放到本节，把“为何不直接用 ICL”转化为定量的内化效率与上界科学分析。M1g 在 `Qwen2-7B` 上已发现极具洞察的现象：`formal_concise` 上零提示 `E`（`JSR≥4=35.83%`）已反超 `Online-ICL`（`29.17%`）并持平 `Oracle_256`（`36.00%`），而 `creative_concise` 受限于 7B 基座自身上限（`Oracle_256` 仅 `6.50%`）。
- **实验设计**：在 **`Qwen2-7B`、`Qwen3-8B`、`Llama-3.1-8B` 三基座**与双数据集上统一汇总 `Base`、最强零提示基线（`Teacher-SFT` / `MIRROR`）、`Pref-SDPO (E)`、`Online-ICL (Self-Teacher)` 与 `Oracle-ICL`（后两者 0 训练、纯推理）：
  - **相对自教师的内化保留率（Internalization Ratio）**：$\mathrm{IR} = \frac{\text{Score}(\text{Student } E) - \text{Score}(\text{Base})}{\text{Score}(\text{Online-ICL}) - \text{Score}(\text{Base})}$（标注反超教师的任务）；
  - **档案归纳缺口（Induction Gap）**：$\text{Score}(\text{Oracle}) - \text{Score}(\text{Online-ICL})$；
  - **参数内化缺口（Internalization Gap）**：$\text{Score}(\text{Online-ICL}) - \text{Score}(\text{Student } E)$。
- **呈现形式**：**正文 Fig. 5（双联图）**——左图展示三基座双缺口堆叠归因，右图结合 A6 绘制 **Performance vs. Extra Prompt Tokens / Latency Pareto 前沿图**（直观显示 `Pref-SDPO (E)` 位于 0 额外提示开销的 Pareto 前沿顶端，在零提示条件下保留高比例乃至超过自教师的增益）。

### A6. 零提示推理效率、Pareto 权衡与多用户部署成本分析（★ 实用价值核心）
- **实验设计**（复用 `eval_main.py --bench_latency` 与训练日志统计，几乎 0 额外成本）：
  1. **零提示 vs. 提示词记忆（`Online-ICL`）的效率 Pareto 对比**：对比 `Base`、`Pref-SDPO (E, merged)`、`Pref-SDPO (unmerged LoRA)`、`Online-ICL (Self-Teacher)`（以及长上下文多轮对话/多规则档案场景下 `Online-ICL` 随提示长度增长的开销）的 **额外 Prompt Tokens、TTFT、总延迟（`ms/q`）与吞吐量**，阐明参数化内化相对保留文本档案的不可替代部署优势。
  2. **`merge_lora_fp32` 精度保真**：汇报三基座合并前后的 `mean_abs_prob_diff (~1e-7)`、`Top-1 一致率 (~99%)` 与端到端指标差（M0 已测得方法，主表模型复测一次即可）。
  3. **多用户存储与训练开销拆解**：每位用户独立 LoRA 仅占 **~40 MB（bf16）**，对比全参数微调（14–16 GB）缩减 **350×+**；拆解单轮在线适应的墙钟时间占比（本地记忆抽取 / 闭环编译 / 3 步蒸馏）及 **外部 API 消耗（记忆与编译侧严格 0 API）**。
- **呈现形式**：**正文 Table 4**。

### A7. 鲁棒性、超参敏感性与定性案例分析（主要放附录，正文精选 1 组亮点）
1. **反馈噪声与稀疏反馈鲁棒性**（高分加分项）：在 `HelpSteer2`（2D 流）注入 **20% 随机噪声/无关批评** 或 **每 2 轮仅给 1 次反馈（50% 稀疏度）**，对比 `Pref-SDPO (E)` 与 `Open-Loop` / `Online-ICL` / `Teacher-SFT`——直接彰显 `STM` 跨题巩固与置信门控的抗噪设计！
2. **核心超参敏感性**：LoRA 秩 $r \in \{4, 8, 16\}$、历史回放数 `replay_k` $\in \{0, 1, 3, 5\}$、任务 KL 系数 $\beta_{\text{kl}} \in \{0.0, 0.005, 0.015, 0.05\}$（1 seed 或 3 seeds，仅 `HelpSteer2` 2D）。
3. **评测可靠性与小规模人工抽检**：
   - 汇报 `ArmoRM` 与 `DeepSeek` Pointwise 的逐题相关性、重测一致率（$\kappa = 0.9646$）与 Pairwise 位置反转率审计；
   - **强烈建议补充 50–100 题双盲人工评测**（针对 `HelpSteer2` 2D 与 `PRELUDE`：`Pref-SDPO (E)` vs `Online-ICL` / `Teacher-SFT` / `MIRROR`），在顶会审稿中对 LLM-as-a-Judge 质疑具有一锤定音的效果。
4. **定性案例与编译轨迹展示**：精选 2–3 条完整轨迹——展示 (a) 原题专名如何被 `Evidence-Backed Dual-Store` 剥离，(b) 诊断重写如何修复 `eos_rate=0` 的废规则，(c) 零提示学生如何在未见题上同时满足 `creative + concise` 或 `PRELUDE` 特定邮件/摘要风格。

---

## 第四部分：论文图表布局蓝图（8–9 页正文 + 附录）

| 位置 | 图表编号 | 内容与核心信息 |
|---|---|---|
| 正文 §3 | **Fig. 1** | `Pref-SDPO (E)` 完整架构图（双模反馈 → 证据增强双层记忆 → 三维可教性闭环编译 → 轨迹解耦 50/50 JSD + Teacher-only KL + 零提示合并） |
| 正文 §4.2 | **Table 1** | **主结果表（严格零提示协议）**：3 基座 × 双数据集（`PRELUDE` + `HelpSteer2`）× 8 组零提示方法（`Base` + 7 参数 TTA）+ `Tok/ms` + Bootstrap 显著性 |
| 正文 §4.3 | **Table 2** | **双支柱消融表**：(a) 蒸馏侧（配比、KL 解耦、散度族、置信门控、Anchor KL、自然 EOS 掩码）；(b) 记忆与编译侧（记忆后端、闭环编译、重写、三维探针留一、冻结窗） |
| 正文 §5.1 | **Table 3** | **通用能力保持与抗遗忘审计**：`GSM8K` + `TruthfulQA` + `HelpSteer2` 通用质量头对比（含 `w/o Anchor-KL`） |
| 正文 §5.2 | **Fig. 2** | **在线学习曲线与样本效率**：`HelpSteer2` R10→R50 内化曲线 + `PRELUDE` 在线累计编辑成本曲线 |
| 正文 §5.2 | **Fig. 3** | **非平稳局部偏好转向压力测试**（`formal_verbose → formal_concise`）：转向响应速度与正交维度保真 |
| 正文 §5.3 | **Fig. 4** | **机理三联图**：(a) 2×2 因子拆解 ($\Delta_{\text{JSD}}$ vs $\Delta_{\text{KL}}$)；(b) 梯度尺度/余弦对齐；(c) 固定前缀分 token 类别 KL 内化下降 |
| 正文 §5.4 | **Fig. 5 / Table 4** | **师生内化率与跨基座上界归因**（`Base → E → Online-ICL (Self-Teacher) → Oracle`）+ **性能 vs. 提示开销 Pareto 图与部署成本拆解** |
| 附录 | **Table A1–A6** | 简化合理性对照（M1a/M1d/M1e）；`HelpSteer2` 单流明细与 `512` 预算敏感性；噪声/稀疏反馈鲁棒性；LoRA 秩/回放数敏感性；裁判校准与人工盲评；定性案例与编译日志 |

---

## 第五部分：分优先级执行排期与算力预算（单卡 H100 80GB）

所有新跑实验严格遵循 [AGENTS.md](../AGENTS.md) 与 M0g 常驻合批规范（`HS2 --num_slots 8`、`PRELUDE --num_slots 6`、`PREF_SUBMIT_EXCLUDE=gpu04`，外部裁判在 CPU 节点异步执行）：

### Phase P0（必须完成 —— 论文骨架与主结论，预计 ~105–135 H100 卡时）
1. **P0.1 主基座 `Qwen2-7B` 双数据集全表**（`Stage_M2a_dual_dataset_baselines`）
   - Table 1 全部 8 组零提示方法 + 0 训练 `Online-ICL`（供 A5/A6），包含 `HelpSteer2` 447 题（`256` 主测 + `512` 敏感性 + DeepSeek Pointwise）与 `PRELUDE` 9 用户留出集 + `--bench_latency`。
   - 预估：~40–50 卡时（采用“核心 4 组零提示 + 0 训练 ICL 先行 → 补外部 4 组”的两步策略）。
2. **P0.2 跨代 `Qwen3-8B` 与跨家族 `Llama-3.1-8B` 双数据集主表**
   - 零调参直接复用冻结 `Pref-SDPO (E)` 配置（若卡时优先，可先跑核心 5 组零提示 + 0 训练 `Online-ICL` 出跨基座全表与上界分析，再补齐其余 3 组）。
   - 预估：每基座 ~30–45 卡时（核心 6 组约 ~22–28 卡时/基座）。
3. **P0.3 A1 通用能力与抗幻觉审计 + A5 跨基座 Oracle 上界**（0 新训练！）
   - 需补 1 个轻量评测脚本（约半天开发）加载终态合并权重跑 `GSM8K (200)` + `TruthfulQA` + `Oracle/ProfileTeacher`。
   - 预估：~3–5 卡时。

### Phase P1（核心说服力 —— 完整双支柱消融 + 关键分析，预计 ~35–45 H100 卡时）
1. **P1.1 支柱二正式消融（Table 2a，0 额外模拟用户 API）**：
   - 在 `Qwen2-7B` `HelpSteer2` 4 流 3 seeds 上，复用 P0.1 Wave 1 档案，一次性合批跑 `StudentOnly (H)`、`D50 (All-KL)`、`β_kl=0`、`Mixed-Forward-KL`、`Mixed-Reverse-KL`、`w/o Confidence`、`w/o Anchor-KL`、`w/o EOS Mask`（共 8 组 × 12 单元 = 96 单元，复用轨迹无需重新交互）。
   - 预估：~12–16 卡时。
2. **P1.2 支柱一端到端学生消融（Table 2b）**：
   - 在 `Qwen2-7B` `HelpSteer2` 4 流 3 seeds（+ `PRELUDE-Summ` 5 用户代表流）跑 `M-1 (legacy_dual_store)`、`M-2 (open_loop)`、`C-1 (w/o compiler)`、`C-2 (w/o rewrite)`、`C-3a/b/c (3D probe leave-one-out)`、`C-4 (w/o freeze)`。
   - 预估：~18–24 卡时（`C-3` 可通过复用同一反馈日志/缓存模拟用户大幅压缩 API 费用）。
3. **P1.3 A2 曲线 + A4 机理补测 + A6 延迟汇总**：
   - 大部分直接复用 P0/P1 中间断点与 `eval_main.py --bench_latency`，另补固定前缀逐 token KL 内化诊断（纯前向，~1–2 卡时）。

### Phase P2（冲刺高分 / Spotlight 加分项，预计 ~12–18 H100 卡时）
1. **P2.1 A3 非平稳偏好转向端到端压力测试**（`formal_verbose → formal_concise`，80 轮，5 方法 × 3 seeds，~6–8 卡时）。
2. **P2.2 A7 噪声/稀疏反馈鲁棒性 + 超参敏感性**（LoRA rank $r \in \{4, 16\}$、`replay_k` $\in \{0, 5\}$、20% 噪声批评，~6–10 卡时）。
3. **P2.3 小规模双盲人工评测（50–100 对）与定性案例精编**（纯人工/CPU，0 GPU 卡时）。

---

## 第六部分：审稿人高频质疑防御矩阵（自查清单）

在最终定稿前，逐条核验以下 8 个顶会最常见拒稿理由是否已被上述实验彻底封堵：

1. **“只用 ArmoRM 打分，存在 Reward Hacking 或长度偏置！”**
   → 防御：双数据集 + 三方家族隔离的 0% 位置偏置 `DeepSeek` Pointwise（$\kappa=0.9646$）+ `OLS` 长度/截断回归 + `256/512` 双预算对照 + 人工双盲抽检（P0 + A4 + P2.3）。
2. **“为什么不跟最新自蒸馏/偏好内化 SOTA 比？”**
   → 防御：Table 1 严格在零提示协议下直接纳入官方源码复现的 `MIRROR`、`GRASP-RTV`、`GKD-style`、`Online-DPO`、`Teacher-SFT` 与 `Teacher-Only JSD`（P0）。
3. **“系统模块太多，分不清增益来自记忆编译还是来自 SDPO 损失！”**
   → 防御：Table 2a（固定档案拆解蒸馏侧）+ Table 2b（端到端拆解记忆与闭环编译器侧）+ `Teacher-Only JSD` vs `E` 正交隔离（P1）。
4. **“学生轨迹上为什么要去掉 KL？为什么不直接用纯学生蒸馏（GKD/H）？”**
   → 防御：M1c 2×2 因子拆解（$\Delta_{\text{KL}} < 0$ on 3/3 seeds）+ M1f 独立 `dev_v2` & 盲评（纯学生 `H` 长度失控且 `brevity/JSR` 全面劣于 `E`）+ 梯度尺度/余弦分析（P1.1 + A4）。
5. **“在线更新 LoRA 会不会破坏模型通用推理能力或引发幻觉？”**
   → 防御：A1 在 `GSM8K`、`TruthfulQA` 与通用质量头上做全面审计，并用 `w/o Anchor-KL` 消融证明锚定正则的有效性（P0.3 + P1.1）。
6. **“为什么 Table 1 不直接和把档案拼进 Prompt 的 `Online-ICL` 比？参数化有什么用？”**
   → 防御：§4.1 明确声明 `Online-ICL` 属于带特权文本档案的自教师（违反零提示协议），因此在 §5.4（Fig. 5 / Table 4）专门将 `Pref-SDPO (E)` 与 `Online-ICL`、`Oracle-ICL` 做 **Internalization Ratio、双缺口归因与性能–延迟 Pareto 权衡**，清晰展现零提示下的提示词/延迟节省、隐私解耦以及在 `concise`/`formal_concise` 等任务上持平乃至反超自教师的表现（A5 + A6）。
7. **“只在 Qwen2-7B 单基座和静态偏好上有效，泛化性存疑！”**
   → 防御：`Qwen3-8B` + `Llama-3.1-8B-Instruct` 零调参跨代跨家族主表 + A3 非平稳局部偏好转向实验 + A5 三基座上界归因（P0.2 + P2.1）。
8. **“为什么没做动态学生重采样或渐进课程？”**
   → 防御：Appendix Table A1 呈现 M1a/M1d/M1e 的严格配对对照，证明更复杂的动态/课程变体在匹配预算下无净增益且成本激增，凸显 `Pref-SDPO (E)` 的简洁性与帕累托最优。

---

## 第七部分：实施前需确认的 3 个轻量工程准备项

目前框架代码（训练、常驻引擎、9 组基线、ArmoRM/Pointwise 评测、延迟基准、自然 EOS 掩码）**已完备度约 85%**，启动上述全量实验前仅需补齐 3 个小工具模块：

1. **通用能力与上界评测脚本（服务 P0.3 / A1 / A5）**：新增 `pref_sdpo/eval_general.py`（只读复用合并后模型，批量评测 `data/gsm8k_test_200.jsonl` 与 `data/UltraFeedback_truthful_qa.json`，以及三基座 `Oracle` 参照）。
2. **固定前缀逐 token KL 内化诊断脚本（服务 A4）**：复用 `losses.py` 与 `batched_ops.py` 的纯前向切片逻辑，对 `Base` 与各方法终态模型在固定留出前缀上计算分位置 KL 降幅。
3. **非平稳转向与噪声反馈配置开关（服务 P2.1 / P2.2）**：在数据集/交互配置中新增两段拼接偏好流（如 `hs2_shift_fv_to_fc`，R40/R50 切换）与可控 `noise_rate` / `feedback_stride` 参数。
