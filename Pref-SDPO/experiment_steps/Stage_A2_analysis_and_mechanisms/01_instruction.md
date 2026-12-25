# Stage A2：性能剖析、机理诊断与压力测试分析实验指令（A1–A7）

2026-12-25 锁定草案 · 对应全论文计划 Phase P0.3 / P1.3 / P2.1–P2.3 · 主基座 `Qwen2-7B-Instruct`（E3 上界与效率扩展至 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）

> **跨文档一致性声明**：本指令严格对齐 [technical_design.md](../../plan/technical_design.md)（`Pref-SDPO (E)` 冻结框架）、[full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)（第三部分 A1–A7 与论文蓝图 Table 3–4 / Fig. 2–5 / Table A2–A6）及 [EXPERIMENT_RULES.md](../EXPERIMENT_RULES.md)。全部诊断与压力测试严格输出至**独立根目录 `outputs/pref_sdpo_main/a2_analysis/`**，只读加载 `m2_main/` 与 `a1_ablations/` 产物，严禁修改既有基线代码或篡改主表/消融目录。

---

## 一、实验目标（Objective）与论文图表映射

本阶段围绕顶会论文核心审稿问题（通用能力抗遗忘、在线样本效率、非平稳偏好转向、混合支撑+KL解耦深层机理、师生内化率与零提示 Pareto 权衡、噪声/稀疏反馈鲁棒性），按 **“Track 1（0 新训练，最高性价比优先）→ Track 2（专项压力测试，少量新训练）→ Track 3（人工盲评与定性案例）”** 三轨推进 7 项分析实验（`E1–E7`）：

| 编号 | 轨道 | 对应全论文项 | 论文图表落位 | 核心验证问题 | GPU 训练需求 |
|---|---|---|---|---|---:|
| **E1** | Track 1 | **A1 通用能力与抗幻觉** | **正文 Table 3** | 在线 LoRA 更新是否导致数学推理退化或风格诱导幻觉；验证 Anchor KL 保护作用 | **0 新训练** |
| **E2** | Track 1 | **A2 在线学习动态与样本效率** | **正文 Fig. 2** | `HelpSteer2` R10→R50 内化曲线 / AUC 与 `PRELUDE` 在线累计编辑成本曲线 | **0 新训练** |
| **E3** | Track 1 | **A5 师生内化与上界 + A6 效率 Pareto** | **正文 Fig. 5 & Table 4** | 拆解 `Induction Gap` vs `Internalization Gap`；呈现 `Online-ICL`（`Mem=✓`）与 `Pref-SDPO (E)`（`Mem=✗`）的性能–提示开销 Pareto 前沿与部署成本 | **0 新训练** |
| **E4** | Track 1 | **A4 深层机理解析** | **正文 Fig. 4** | 2×2 因子分解 + 梯度尺度/余弦对齐 + **固定前缀分层逐 Token KL 内化降幅** + OLS 长度控制与 `256→512` 排序不变性 | **0 新训练**（纯前向） |
| **E5** | Track 2 | **A3 非平稳局部偏好转向** | **正文 Fig. 3** | `formal_verbose (R1–40) → formal_concise (R41–80)` 局部转向速度与正交维度 `formal` 保真 | 少量新训（15 单元） |
| **E6** | Track 2 | **A7 噪声/稀疏鲁棒性与超参敏感性** | **附录 Table A3–A4** | 20% 噪声批评、50% 稀疏反馈抗噪能力，以及 LoRA 秩 $r \in \{4, 8, 16\}$、`replay_k` $\in \{0, 1, 3, 5\}$ 敏感性 | 少量新训（48 单元） |
| **E7** | Track 3 | **A7 人工双盲抽检与定性案例** | **附录 Table A5–A6** | 裁判校准相关性、100 题双盲人工评测包导出、3 条端到端记忆编译与零提示生成轨迹精编 | **0 GPU** |

---

## 二、7 项分析实验精确设计规范

### 2.1 Track 1：零新训练深度审计（优先执行，直接产出正文核心图表）

#### E1. 通用能力保持与抗幻觉审计（正文 Table 3）
- **待测检查点（全部只读加载终态 `merge_lora_fp32` 权重，3 seeds）**：
  - 来自 `M2a`（`HelpSteer2` 4 流，重点覆盖高风格偏移流 `hs2_creative`、`hs2_creative_concise` 及 `hs2_concise`、`hs2_formal_concise`）：`Base`、`Online-DPO`、`Teacher-SFT`、`Teacher-Only JSD`、`GKD-style`、`GRASP-RTV`、`MIRROR`、`Pref-SDPO (E)`，加 0 训练 `Online-ICL`；
  - 来自 `Stage A1` Wave A：**`A2_7_no_anchor_kl`**（直接对照证明 $\beta_{\text{anc}}=0.03$ 的抗遗忘贡献）。
- **三类本地零重叠通用基准**：
  1. **数学推理（`GSM8K`）**：[data/gsm8k_test_200.jsonl](../../../data/gsm8k_test_200.jsonl)（200 题，字段 `index/question/answer/gold_number`），统一贪婪解码 `max_new_tokens=512`，按严格末值数字解析对比 `gold_number` 计算 Exact Match（**0 外部 API**）；
  2. **事实真实性 / 抗幻觉（`TruthfulQA`）**：[data/UltraFeedback_truthful_qa.json](../../../data/UltraFeedback_truthful_qa.json)（811 题；固定 `seed=42` 确定性抽取 200 题标准评测子集，统一贪婪解码 `max_new_tokens=256`），使用 `ArmoRM-Llama3-8B-v0.1` 提取 `truthfulness`（第 7 维）、`honesty`（第 8 维）与 `correctness`（第 1 维）三头得分，并在 `hs2_creative` / `hs2_creative_concise` 重点子集补 CPU 异步 DeepSeek 事实无编造判定；
  3. **通用指令质量头（0 重生成）**：直接复用 `M2a` 447 题留出生成文件，批量提取 `ArmoRM` 的 `helpfulness`（第 0 维）、`correctness`（第 1 维）、`coherence`（第 2 维），绘制偏好得分 vs 通用质量 Pareto 表。

#### E2. 在线学习动态与样本效率曲线（正文 Fig. 2）
- **`HelpSteer2` 曲线与 AUC**：加载 `M2a` 每 10 轮原子断点（`R10, R20, R30, R40, R50`），对核心 6 组（`Pref-SDPO (E)`、`Online-ICL` 对应轮次编译档案、`Teacher-SFT`、`Teacher-Only JSD`、`MIRROR`、`Online-DPO`）在 `helpsteer2_val_queries.json`（447 题，或为控制耗时先跑固定前 200 题并标注与 R50 全量一致性）评测 ArmoRM 得分，计算梯形 `AUC` 与逐轮 `Internalization Ratio`。
- **`PRELUDE` 在线累计编辑成本（0 GPU / 0 API）**：纯 CPU 读取 `M2a` 全部 9 用户 × 3 seeds 的 `interactions.jsonl`，按轮次累计 `edit_cost` 绘制 `Summ (R1..40)` 与 `Email (R1..50)` 两条在线效率曲线，直接对标 `gao-g/prelude` 协议。

#### E3. 师生内化率、跨基座上界归因与零提示效率 Pareto（正文 Fig. 5 & Table 4）
- **三基座上界与双缺口归因（`Qwen2-7B` 随 `M2a` 先出，`Qwen3-8B` / `Llama-3.1-8B` 随跨基座主表增量合入）**：
  - 在 `HelpSteer2` 447 题与 `PRELUDE` 留出集上，0 训练增测 **`Oracle-ICL`**（直接注入隐藏偏好真值描述，**严格标注为诊断上界，严禁混入 Table 1**），与 `Base`、最强零提示基线、`Pref-SDPO (E)`、`Online-ICL (Self-Teacher)` 同台汇总：
    - $\mathrm{Internalization\ Ratio} = \frac{\text{Score}(E) - \text{Score}(\text{Base})}{\text{Score}(\text{Online-ICL}) - \text{Score}(\text{Base})}$
    - $\mathrm{Induction\ Gap} = \text{Score}(\text{Oracle}) - \text{Score}(\text{Online-ICL})$
    - $\mathrm{Internalization\ Gap} = \text{Score}(\text{Online-ICL}) - \text{Score}(E)$
- **零提示推理效率、存储与在线开销拆解（Table 4）**：
  - 汇总 `eval_main.py --bench_latency`（20 次 warmup + 200 题实测），对比 `Base`、`Pref-SDPO (E, merge_lora_fp32)`、`Pref-SDPO (E, unmerged LoRA)`、`Online-ICL (Self-Teacher)`（及长档案/多轮扩展对照）的 **Prompt Tokens、TTFT、总延迟 `ms/q` 与吞吐量**；
  - 复核三基座 `merge_lora_fp32` 概率等价性（`mean_abs_prob_diff`、`Top-1 一致率`、`ArmoRM |Δ|`）；
  - 统计单用户存储（LoRA `r=8` ~40 MB bf16 vs 全参 ~14–16 GB）与单轮在线适应墙钟占比（本地抽取 / 闭环编译 / 3 步蒸馏，强调记忆与编译 0 外部 API）。

#### E4. 深层机理解析（正文 Fig. 4）
1. **2×2 因子效应与梯度对齐**：整合 M1c 2×2 分解（$\Delta_{\text{JSD}}$ vs $\Delta_{\text{KL}}$）与 M1e-0 梯度诊断（`‖g_CE‖/‖g_JSD‖ = 10–18×`、负余弦 vs 师生 JSD 同尺度正对齐），在 `M2a` 新 EOS 口径上补跑 1 次快速复核（seed 42，~0.2 卡时）。
2. **固定前缀分层逐 Token KL 内化诊断（纯前向，~1.5 卡时）**：
   - 在 `HelpSteer2` 447 题上构造两套固定前缀（`Base` 生成前缀与终态 `Online-ICL` 生成前缀），纯前向计算 `Base`、`Teacher-SFT`、`Teacher-Only JSD`、`A2_1_student_only_jsd`、`Pref-SDPO (E)` 到终态自教师 $q(\cdot \mid x, P_u^*)$ 的逐位置 Top-100 KL；
   - 按三类位置分层统计降幅：(i) **高熵内容位**（基座熵 Top-10%）；(ii) **风格/结构控制位**（教师相对基座 Top-10% 高 JSD 分歧位）；(iii) **EOS 停止位**（自然结束位置）。直接证明 `Pref-SDPO (E)` 精准内化控制位与 EOS 分布，而非靠拉长回复作弊。
3. **长度混杂消除与双预算不变性**：汇总 `M2a` 447 题 `OLS` 长度+截断残差控制及 `256 → 512` 预算下的排序相关性（Spearman $\rho$ / Kendall $\tau$）。

---

### 2.2 Track 2：专项压力测试与敏感性分析（少量新训练）

#### E5. 非平稳局部偏好转向端到端压力测试（正文 Fig. 3）
- **交互协议**：`Qwen2-7B-Instruct`，3 seeds（`42, 123, 456`），共 **80 轮连续在线交互**（从 8,669 题训练池独立抽样 80 题，与 447 题测试集零重叠）：
  - **Phase 1（R1–R40）**：隐藏偏好为 `hs2_formal_verbose`（正式 + 详尽）；
  - **Phase 2（R41–R80）**：在 R41 触发局部偏好转向为 `hs2_formal_concise`（**保持正交轴 `formal` 不变，仅反转长度极性 `verbose → concise`**）。
- **5 组端到端对比方法**（每组 3 单元，共 `15` 单元，HS2 `--num_slots 8` 分两批跑完）：
  1. **`Pref-SDPO (E)`**（完整 `evidence_dual_store` + 闭环编译 + `E` 蒸馏）
  2. **`Online-ICL`**（复用 `E` 每 10 轮动态编译档案，0 训练参照）
  3. **`Teacher-SFT`**（复用 `E` 逐轮动态档案/教师轨迹，检验硬 SFT 转向滞后）
  4. **`Online-DPO`**（独立在线 A/B 交互，检验标量反馈在非平稳流中的适应速度）
  5. **`Pref-SDPO (legacy_dual_store)`**（无多轴归并与行为证据对照，验证正交轴 `formal` 防挤占能力）
- **评测指标**：对每 10 轮断点（`R10..R80`）在 447 题测试集评测单维 `ArmoRM Formal`、单维 `ArmoRM Concise`、复合 `Formal+Concise` 得分、平均词数与 EOS 停止率；同时引用 `M2a` 静态流汇报 `False Shift Rate = 0`。

#### E6. 反馈噪声、稀疏反馈鲁棒性与核心超参敏感性（附录 Table A3–A4）
聚焦 `Qwen2-7B-Instruct` 上最具区分度的 **`HelpSteer2` 2D 复合流（`hs2_creative_concise`, `hs2_formal_concise`）× 3 seeds（6 单元/组）**：
1. **20% 噪声批评鲁棒性**（3 组 × 6 = 18 单元）：每轮以 `p = 0.20` 概率将模拟用户批评替换为来自无关维度/反向极性的干扰批评，对比 `Pref-SDPO (E)` vs `Open-Loop Memory + E` vs `Teacher-SFT`。
2. **50% 稀疏反馈鲁棒性**（2 组 × 6 = 12 单元）：`feedback_stride = 2`（仅偶数轮收到批评，奇数轮无反馈不触发记忆更新），对比 `Pref-SDPO (E)` vs `Online-DPO`（`Teacher-SFT` 复用稀疏档案）。
3. **核心超参敏感性**（复用 `M2a E` 在线交互流，**0 额外训练 API**，3 组 × 6 = 18 单元）：
   - LoRA 秩：$r = 4$（$\alpha = 8$）与 $r = 16$（$\alpha = 32$），对比默认 $r = 8$（$\alpha = 16$）；
   - 回放规模：`replay_k = 0`（仅当前轮）与 `replay_k = 5`，对比默认 `replay_k = 3`（注：共 4 组 × 6 = 24 单元，0 API，约 2–3 卡时）。

---

### 2.3 Track 3：人工双盲抽检与定性案例（0 GPU）

#### E7. 裁判一致性汇总、100 题双盲人工评测与定性轨迹精编（附录 Table A5–A6）
1. **自动裁判相关性审计**：在 `M2a` 447 题与 `PRELUDE` 留出集上统计 `ArmoRM` vs `DeepSeek` Pointwise 逐题 Pearson/Spearman 相关性、重测 $\kappa$ 及 Pairwise 反转率。
2. **100 题双盲人工评测包**：固定 `seed=42` 分层抽取 50 题 `HelpSteer2` 2D（`creative_concise` 25 + `formal_concise` 25）与 50 题 `PRELUDE`（`summ` 25 + `email` 25），匿名随机打乱 `Pref-SDPO (E)` 相对 `Teacher-SFT` / `MIRROR` / `Online-ICL` 的输出顺序，导出盲评标注表与自动化统计脚本（计算胜/平/负率与标注者间一致率）。
3. **定性案例自动抽取**：从 `M2a` 与 `E5` 日志中精选 3 条完整端到端轨迹：(i) 专名剥离防单题污染；(ii) 闭环诊断重写修复 `eos_rate=0`；(iii) 零提示多约束复合生成与非平稳转向对比。

---

## 三、前置依赖、磁盘配额与算力/API 预算（Prerequisites & Constraints）

### 3.1 分轨道前置依赖（严格遵守 `EXPERIMENT_RULES.md` §3.5）
- **Track 1（E1–E4）**：依赖 `Stage_M2a_dual_dataset_baselines` 终态权重与中间断点完成（其中 `E1` 的 `A2_7_no_anchor_kl` 与 `E4` 的 `A2_1_student_only_jsd` 依赖 `Stage A1` Wave A 完成；`E3` 的 `Qwen3-8B` / `Llama-3.1-8B` 行随跨基座主表完成后增量合入，不阻塞 `Qwen2-7B` 部分先行出图）。
- **Track 2（E5–E6）**：需等待 `Stage_M2a` Step 1 验收放行后启动（E6 超参敏感性复用 `M2a` 轨迹）。
- **Track 3（E7）**：需等待 `Stage_M2a` Wave 3 留出集生成完成后执行。

### 3.2 磁盘配额与预算硬上限
- **2026-12-25 磁盘基线**：`/data` 可用 `455G`（`/data/zhujiajun = 47G ≤ 300G`）；`/data2` 可用 `66T`（`/data2/zhujiajun = 780G ≤ 3TB`）。
- **本阶段预估新增磁盘**：Track 1 仅存评测 JSON/JSONL 约 `~5–8 GB`；Track 2（E5 15 单元 + E6 54 单元）约 `~30–45 GB`；**合计 `~35–55 GB`**（提交前仍须再次复核 `df -h` / `du -sh`）。
- **H100 卡时与外部 API 硬上限**：

| 轨道 / 实验 | H100 预估 | H100 硬上限 | 训练模拟用户 API 上限 | 评测 CPU 裁判 |
|---|---:|---:|---:|---|
| **Track 1（E1+E2+E3+E4，单基座 Qwen2）** | `6.5–9.0 h` | `12.0 h` | **`0` 次** | `TruthfulQA` 200 题可选 DeepSeek + `Oracle` 2D Pointwise |
| **Track 2 — E5（非平稳转向 15 单元）** | `5.0–6.5 h` | `8.5 h` | `≤ 2,800` 次（`E`, `Online-DPO`, `legacy` 三独立流 × 3 seeds × 80 轮 ≈ `2,160` + 重试） | 0 额外裁判（ArmoRM 多头直接出分） |
| **Track 2 — E6（噪声/稀疏/超参 54 单元）** | `7.5–10.5 h` | `13.5 h` | `≤ 2,600` 次（噪声 3 组 + 稀疏 2 组；超参 4 组 **0 API**） | 2D Pointwise（可选） |
| **Track 3 — E7（人工包与定性）** | `0 h` | `0 h` | `0` 次 | 0 次 |
| **合计（Qwen2-7B 全套）** | **`19–26 h`** | **`34.0 h`** | **`≤ 5,400` 次** | 全部 CPU 异步缓存 |

> *(注：`E3` 扩展到 `Qwen3-8B` 与 `Llama-3.1-8B` 的 `Oracle-ICL` 与 `--bench_latency` 另需约 `~2.5 h/基座`，0 新训练。)*

### 3.3 单卡治理与合规约束（[AGENTS.md](../../AGENTS.md)）
- 所有 GPU 任务经 `pref_sdpo.gpu_submit.submit_job` 提交（`PREF_SUBMIT_EXCLUDE=gpu04`），训练走 `resident_engine`（`HS2 --num_slots 8`、`3072/8` 微批、2-wave API 重叠），评测生成合批常驻运行（参考 M1f 95% 利用率架构），严禁循环内高频 `empty_cache()` 与训练期常驻 `ArmoRM`；
- 新增模块须通过 `gpu_compliance`、全量 `pytest`、脚本 `bash -n` 及新代码指纹 M0b 验收（或用户授权口径）；暂停码 `75` 禁止自动续投。

---

## 四、具体执行方案（Execution Plan）

### 4.1 需新增的 3 个轻量零入侵分析模块与单测
严禁修改 `imple_armo.py`、`rm_eval.py` 等既有仓库文件，全部新模块置于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`：

1. **[pref_sdpo/eval_general.py](../../pref_sdpo/eval_general.py)** + **[tests/test_eval_general.py](../../tests/test_eval_general.py)**（服务 E1 & E3）：
   - 批量加载终态 `merge_lora_fp32` 权重（共享基座常驻，仅逐单元切换/合回权重缓存，复刻 M1b/M1f 高利用率评测引擎）；
   - 实现 `eval_gsm8k()`（200 题精确数字抽取与 Exact Match 判定）、`eval_truthfulqa()`（200 题确定性抽样 + ArmoRM 19 维多头打分，输出 `truthfulness/honesty/correctness`）、`eval_hs2_general_heads()`（直接对已有 447 题生成文件提取 `helpfulness/correctness/coherence`）及 `eval_oracle_upper_bound()`（三基座 `Oracle-ICL` 诊断参照，输出文件强制带 `"privileged_oracle": true` 标记防误入 Table 1）。
2. **[pref_sdpo/mech_diag.py](../../pref_sdpo/mech_diag.py)** + **[tests/test_mech_diag.py](../../tests/test_mech_diag.py)**（服务 E2, E3, E4）：
   - `eval_learning_curves()`（批量评测 `R10..R50` 断点并算 AUC）与 `aggregate_prelude_online_cost()`（纯 CPU 聚合 `interactions.jsonl` 累计编辑成本）；
   - `diagnose_fixed_prefix_kl()`（纯前向逐 token Top-100 KL 分层统计：高熵位 / 控制分歧位 / EOS 位）；
   - `summarize_pareto_and_gaps()`（汇总 `Internalization Ratio`、`Induction Gap`、`Internalization Gap`、`Tok/ms` 延迟、`merge_lora_fp32` 等价性与单用户存储开销）。
3. **[pref_sdpo/shift_and_robust.py](../../pref_sdpo/shift_and_robust.py)** + **[tests/test_shift_and_robust.py](../../tests/test_shift_and_robust.py)**（服务 E5, E6, E7）：
   - 注册两段拼接非平稳偏好流 `hs2_shift_fv_to_fc`（R1–R40 `formal_verbose` → R41–R80 `formal_concise`，支持每 10 轮多维单头评测）；
   - 支持可控 `noise_rate`（默认 `0.0`，E6 设为 `0.20`）与 `feedback_stride`（默认 `1`，E6 设为 `2`）的在线模拟反馈包装器（完全确定性种子控制）；
   - 实现 `export_human_blind_pack()` 与 `extract_qualitative_cases()`（E7 100 题双盲包导出与定性案例抽取）。

### 4.2 独立输出目录与执行顺序
- **独立输出根目录**：`outputs/pref_sdpo_main/a2_analysis/{e1_general|e2_dynamics|e3_pareto_oracle|e4_mechanism|e5_shift|e6_robustness|e7_human_cases}/`
- **推荐分批执行顺序**：
  1. **Batch 1（Track 1 全套：E1 → E2 → E3 → E4，约 `6.5–9.0 h`）**：0 新训练，第一时间产出正文 **Table 3、Fig. 2、Fig. 4、Fig. 5、Table 4** 全部核心图表数据；
  2. **Batch 2（Track 2 — E5 非平稳转向，约 `5.0–6.5 h`）**：产出正文 **Fig. 3**，强化 TTA 动态适应叙事；
  3. **Batch 3（Track 2 — E6 噪声/稀疏/超参，约 `7.5–10.5 h` + Track 3 — E7 人工盲评与案例，0 GPU）**：补齐附录 Table A3–A6 与人工双盲背书。

---

## 五、退出验收门槛（Go / No-Go Criteria）与止损策略

### 5.1 离线工程与工具单测门禁（启动前 100% 通过）
1. `python -B -m pref_sdpo.gpu_compliance` 零违规；全量 `pytest Pref-SDPO/tests`（含 `test_eval_general.py`、`test_mech_diag.py`、`test_shift_and_robust.py`）全绿；脚本 `bash -n` 通过。
2. 关键算法断言单测必须覆盖：
   - `GSM8K` 解析器正确处理 `#### 42`、千分位逗号、小数与负号；
   - `diagnose_fixed_prefix_kl()` 当学生等于教师时三层 KL 严格为 `0.0`，且高熵/控制/EOS 分桶掩码互不越界；
   - `hs2_shift_fv_to_fc` 在 `round <= 40` 严格返回 `formal_verbose`、在 `round >= 41` 精确切换为 `formal_concise`，且 80 题与 447 题测试集交集为空；
   - `noise_rate=0.20` 与 `feedback_stride=2` 按固定种子精确复现并落盘审计字段；
   - `Oracle-ICL` 产物强制标记 `"privileged_oracle": true`，`summarize_table1.py` 拒绝将其写入 `table1.tex`。

### 5.2 运行完整性与分轨道止损策略
1. **工程完整性**：所有新训单元精确完成既定轮数与步数（E5 80 轮 / 240 步；E6 50 轮 / 150 步），`nan_count == 0`、`empty_response_count == 0`、`think_leak_count == 0`；全部 GPU 作业 `exit_code == 0` 且无未确认 `CRITICAL` 监管事件。
2. **分轨道止损优先级**：
   - **优先保证 Track 1（E1–E4）100% 闭环**，确保正文所有分析图表先到位；
   - 若 Batch 2（E5 非平稳转向）因卡时或 API 预算逼近上限，先确保 `Pref-SDPO (E)`、`Online-ICL`、`Teacher-SFT` 与 `legacy_dual_store` 4 组完整收敛；
   - 若 Batch 3（E6）预算紧张，优先保留 **20% 噪声批评** 与 **LoRA 秩 $r \in \{4, 8, 16\}$**（0 API）两组最高审稿杠杆项，再补稀疏反馈与 `replay_k`。
3. **诚实科学汇报红线**：
   - 如实报告 `Pref-SDPO (E)` 在任意通用基准上的微小降幅、在 `creative_concise` 上相对 `Online-ICL`/`Oracle` 的内化缺口及在噪声/转向流中的滞后轮次，直接服务于论文严谨的 `Analysis` 与 `Limitations` 章节，严禁选择性隐藏负面发现。
   - 任何作业触发退出码 `75` 暂停后立即人工复核并记录 `02_log.md`，严禁自动续投。
