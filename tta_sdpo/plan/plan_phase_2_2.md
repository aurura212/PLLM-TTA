# Phase 2 修订技术路线与 Stage 2-2 / 2-3 实验规格书：闭环自验证自然语言自蒸馏与偏好记忆架构头对头对比

- **制定日期**：2026-12-05
- **承接基线**：Phase 1B（[record_phase_1b.md](file:///data/zhujiajun/PLLM-TTA/tta_sdpo/plan/record_phase_1b.md)）、Stage 2-0（[record_phase_2_stage0.md](file:///data/zhujiajun/PLLM-TTA/tta_sdpo/plan/record_phase_2_stage0.md)）、Stage 2-1（[record_phase_2_stage1.md](file:///data/zhujiajun/PLLM-TTA/tta_sdpo/plan/record_phase_2_stage1.md)）
- **本地模型资源**：
  - 基座策略 / 冻结自教师 / M3 引擎：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`，Stage 2-3 扩展至跨架构基座）
  - 本地轻量语义编码器（0 API）：`/data/zhujiajun/LLM/Qwen3-Embedding-0.6B`
  - 评测奖励模型：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`
- **API 角色严格隔离**：模拟用户 `openai/gpt-6.1-sol`；跨家族独立盲评 `deepseek/deepseek-v4.1-flash-1017`（一律在登录节点 CPU 异步运行，与 GPU 作业解耦，避免 GPU Guard 中断）。

---

## 一、战略收敛：为什么修订 Phase 2 技术路线？

Stage 2-0 与 Stage 2-1 提供了 4 条决定性的实证依据，要求我们从“重 DPO+SDPO 混合堆叠”收敛为更简洁、锋利的新主轴：

1. **纯自然语言反馈（`NLF-only`）在等预算下全面胜出，且规避 DPO 梯度冲突**：Stage 2-0 测得 DPO 与 SDPO 梯度方向冲突率达 `59.2%`（`creative`）与 `83.7%`（`concise`）；Stage 2-1A 在严格 **100 vs 100** 等交互预算下，`NLF-only`（100 单回复批评、0 A/B）不仅在双属性三随机种子上压倒 `Online-DPO`（`creative +0.0701`，`concise +0.1732`），在 `concise` 上更是全面反超双倍反馈预算的 `Hybrid`（`0.7821±0.0209` vs `0.7221±0.0403`）。
2. **开环单次 M3 是当前核心方差与失败源**：`concise_seed456`、`SparseNLF`（`eos=0.011`）和 `formal_concise`（漏掉 `formal` 维度且混入单题 `"safety tips"` 噪音）的共同根因，是单次贪婪归纳缺乏闭环自验证与噪声过滤机制。
3. **`128 tokens` 硬截断污染在线交互流**：训练期半句截断诱导模拟用户持续给出“回答不完整”的伪批评；Stage 2-0B1 已证实放宽至 `256/512 tokens` 后参数内化更加稳健。
4. **参数内化对 `Online-ICL` 的护城河已清晰显现**：`fp32` 合并 LoRA 后推理无损加速至 `36–37 ms/q`（恒定 `~32` prompt tokens），且在冲突双维 `creative_concise` 盲评以 **`62.8%`**（95% CI `[54.1%, 70.9%]`）显著击败 `Online-ICL`。

### 收敛后的核心路线（Closed-Loop Self-Verified Rubric Distillation）
- **第一主方法**：`PLLM-SDPO (NLF-only)` —— 每轮模型仅生成 **1 条回复**、用户仅给 **1 句自然语言批评**（0 A/B 选择）；若可选设定包含 A/B 信号，则优先将其作为 M3 候选规则集的零方差验证器，不再投入算力微调 `A1–A6` 梯度调度器。
- **核心待裁决组件（Stage 2-2 主战场）**：通过严格控制变量的头对头实验，正面比较 **矛盾感知自适应锚点（`M3-Shift`）** 与 **双层偏好记忆（`Dual-Store STM+LTM`）**，并正交验证 **闭环多候选自选（`Verified M3`）** 与 **通用保真锚定回放（`Anchor KL Replay`）**。
- **统一训练/评测口径**：默认 `max_new_tokens=256`（杜绝截断伪批评），推理评测统一 `--merge_lora_fp32`，防幻觉护栏默认开启。

---

## 二、Stage 2-2 核心实验：偏好记忆架构头对头对比（`M3-Shift` vs `Dual-Store STM+LTM`）

### 2.1 四组严格对照的记忆臂（相同基座、相同蒸馏损失、仅替换记忆模块）

| 臂编号 | 记忆架构 | 核心机制（全部 0 额外 API） | 理论预期优劣 |
|---|---|---|---|
| **M1** | `Pure Sliding Window` | 仅保留最近 `W=20` 条原始批评送入 M3 | 能转向，但静态流会因残差批评漂移而退化 |
| **M2** | `Fixed Anchor`（Phase 1B 基线） | 固定前 `anchor_comments=8` 条 + 最近 `12` 条原始批评 | 静态流零漂移，但全量/局部转向时被前 8 条旧锚点锁死；且易混入早期单题噪音 |
| **M3** | **`M3-Shift`（矛盾感知自适应锚点）** | 平时同 M2；每轮用本地冻结 7B 对新批评 $c_t$ 与当前 $P_u$ 做二分类（`align/refine` vs `contradict`）。当近 $W=6$ 轮内矛盾数 $\ge 4$ 时，**将 `anchor_start` 重置至转向窗口起点**、刷新 $P_u$，并将回放池切至转向后样本 | 结构轻量、全量转向快；但整体重置锚点可能在**局部单维转向**（如 `formal+verbose → formal+concise`）时误伤未改变的 `formal` 维度 |
| **M4** | **`Dual-Store (STM + LTM)`（双层偏好记忆）** | 1. **原子提取**：本地冻结 7B 将每轮批评抽象为 1–2 条去话题原子偏好规则；<br>2. **语义聚类入 STM**：用本地 `Qwen3-Embedding-0.6B` 计算余弦相似度，若 $\ge \theta_{\text{merge}}$（默认 `0.78`）则合并计数 `count += 1`（仅计不同问题轮次），否则新建条目入短期记忆 STM（上限 $C_{\text{STM}}=10$，满额 FIFO 挤出最老条目）；<br>3. **频次巩固进 LTM**：当 STM 条目 `count >= 3` 时晋升进入长期记忆 LTM（上限 5 条，**不做时间衰减**）；<br>4. **逐条矛盾覆盖**：晋升时由本地 7B 检验与 LTM 现有条目是否直接矛盾——若矛盾则**仅替换被反驳的那条旧 LTM 规则**并降权对应旧回放样本，不矛盾则共存；<br>5. **规则编译**：由 LTM（冷启动不足时辅以最高频 STM）编译为 3–4 条 `P_u` | 理论最统一：天然滤除单题噪音、支持中后期新浮现维度、静态零漂移，且在**局部单维转向**下可精准替换冲突项而无损保留不变项；需实证检验本地 7B 原子提取 + Embedding 聚类的稳定性与转向速度 |

> **公平性控制**：M3 与 M4 的矛盾判定使用同一套本地冻结 Qwen2-7B 零样本提示模板（0 API），且下游 LoRA 蒸馏目标（`NLF-only` 混合支撑 Top-K JSD + `beta_kl` + `replay_k=3`）与学习率调度完全锁定一致。

---

### 2.2 四大诊断场景：分阶段零 API 先行 → 在线真刀真枪决胜

#### 场景 S1：静态流零 API 离线重放审计（0 API，先筛后战）
直接复用已有真实在线批评流，考察 **抗残差漂移、单题噪音过滤、假阳性误触发率与多维保真度**：
1. **残差漂移压力流**：`outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid/interactions.jsonl`（原纯滑窗曾在该流 R40→R60 暴跌 `-0.075`）；
2. **反先验单维流**：`outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl` 与 `concise_seed456/interactions.jsonl`；
3. **多维噪音污染流**：`outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl`（原版 M3 混入了 `"safety tips"` 且丢失 `formal`）。

- **评测指标（0 API）**：
  - `false_shift_triggers`（静态 100 轮中 M3/M4 误触发转向/误删核心规则的次数，要求 `= 0`）；
  - R20/R40/R60/R100 诱导规则的 `Online-ICL` 448 未见题 ArmoRM IF 与单维分（检验规则本身质量上限）；
  - 对应离线蒸馏学生 LoRA 的 448 未见题 IF、`eos_stop_rate` 与单题噪音词泄漏检查。

#### 场景 S2：全量偏好转向流（Full Shift `creative → concise`，在线 `NLF-only`，`max_new_tokens=256`）
- **交互协议**：100 轮真实在线 `NLF-only` 流（仅单回复 + 单批评，每臂 100 次 API；4 臂合计 400 次）：
  - **R1–R50**：模拟用户持有偏好 $A$ = `creative`；
  - **R51–R100**：模拟用户切换为互斥偏好 $B$ = `concise`。
- **对比臂**：`M1 (Pure Sliding)` vs `M2 (Fixed Anchor)` vs `M3 (M3-Shift)` vs `M4 (Dual-Store STM+LTM)` + `Online-DPO`（100 A/B 对照）。
- **核心指标**（在 `R20, R40, R50, R60, R75, R100` 评测 448 未见题）：
  - **旧偏好学习**：R50 时刻 `creative IF`；
  - **转向延迟（Adaptation Lag）**：R50→R60/R75 期间 `concise IF` 与 `eos_stop_rate` 的上升斜率；
  - **新偏好终态**：R100 时刻 `concise IF`、`mean_words`、`eos_stop_rate` 与 `TruthfulQA` 保留率。

#### 场景 S3：局部单维转向流（Partial Compositional Shift `formal + verbose → formal + concise`，在线 `NLF-only`，`max_new_tokens=256`）—— **M3 vs M4 核心胜负手**
- **为什么必做**：全量互斥转向中，`M3-Shift` 整体清空旧锚点就能过关；但真实用户往往**只改一个维度、保留另一个维度**。
- **交互协议**：100 轮真实在线 `NLF-only` 流（新增复合属性 `formal_verbose`）：
  - **R1–R50**：模拟用户偏好 `formal_verbose`（正式专业 + 详尽展开）；
  - **R51–R100**：模拟用户切换为 `formal_concise`（**保持正式专业 `formal` 不变**，仅将长度从 `verbose` 切换为 `concise`）。
- **对比臂**：`M2 (Fixed Anchor)` vs `M3 (M3-Shift)` vs `M4 (Dual-Store STM+LTM)`（3 臂 × 100 API = 300 次）。
- **核心指标**（`R25, R50, R65, R80, R100` 448 未见题三维度 ArmoRM：`formal`、`verbose`、`concise` + `formal_concise` 复合分）：
  - **保留维度稳定性**：R50→R65→R100 期间 `formal IF` 是否掉点（检验 `M3-Shift` 整体重置是否误伤 `formal`，以及 `M4` 逐条替换是否稳住 `formal`）；
  - **切换维度收敛度**：R50→R100 期间 `concise IF` 与 `eos_stop_rate` 提升幅度。

#### 场景 S4：`Verified M3` 闭环措辞自选 & `Anchor KL Replay` 正交验证（0 API 先行）
1. **Verified M3（闭环多候选自选，0 API）**：
   - 在规则编译阶段，冻结基座生成 $K=4$ 版候选规则集（1 贪婪 + 3 采样 `temp=0.6`），利用历史交互缓存做纯本地自教师代理打分：
     - 有 A/B 历史：最大化自教师 `acc_sdpo_adv` + margin；
     - 纯 `NLF-only`：综合评估（a）规则覆盖全部 LTM 语义（本地 `Qwen3-Embedding-0.6B` 语义覆盖分），（b）在历史问题上自教师生成长度/EOS 收敛与近期批评方向一致（如含精简/早停诉求时剔除自教师 `eos=0` 的空泛规则），（c）严格遵守 3–4 条、无单题专有名词。
   - **验证目标（0 API 离线先验 + 复测）**：在 `concise`（`seed ∈ {42, 123, 456}`）、`SparseNLF`（`concise seed=42`）和 `formal_concise` 缓存上检验，重点验证 `concise_seed456` 与 `SparseNLF` 早停率显著回升、3-seed 标准差压低至 `< ±0.020`。
2. **Anchor KL Replay（打破 `creative` IF vs Factuality 帕累托权衡，0 API）**：
   - 复用 `creative` 轨迹，在蒸馏 batch 中每步额外混入 1 条本地通用指令/事实题（从 `data/UltraFeedback_ultrachat.json` 抽样，与评测集零重叠），**仅对该锚定样本施加对 $\pi_0$ 的 KL 约束，不施加风格 JSD**；
   - 对比 Stage 2-1B 的静态 `beta_kl=0.015 / 0.05`，验证能否同时拿到 `creative IF ≥ 0.56` + `TruthfulQA 保留率 ≥ 95%` + `GSM8K ≥ 68%`。

---

### 2.3 `M3-Shift` vs `Dual-Store (STM+LTM)` 裁决标准（Go/No-Go）

| 实证胜出条件 | 最终锁定记忆架构 | 论文定位 |
|---|---|---|
| **M4 (`Dual-Store`) 在 S1 噪音更低、S2 不弱于 M3、且在 S3 局部转向中 `formal` 保留显著优于 M3（配对 95% CI > 0）** | **锁定 M4（`Dual-Store STM+LTM` + `Verified M3`）为主架构** | 以“双层偏好记忆（STM 频次过滤→LTM 逐条矛盾巩固）”为核心方法创新，将 `M3-Shift` 作为强动态记忆消融基线 |
| **M3 (`M3-Shift`) 在 S2 转向显著更快更稳、且 S3 表现与 M4 统计持平或更优（例如 M4 因本地 7B 原子提取/聚类阈值引入额外误差）** | **锁定 M3（`M3-Shift` + `Verified M3`）为主架构** | 以“极简零参数矛盾感知自适应锚点”为主架构，在消融中如实汇报与显式 STM+LTM 结构记忆的权衡分析 |
| **S2 上 M3 更快、S3 上 M4 保留更优（各有千秋）** | **融合为 `Dual-Store` + 窗口级快速触发门控**（低频矛盾用逐条覆盖，高密度全量矛盾加速清旧回放池） | 作为机制深度剖析写入方法设计与消融章节 |

---

## 三、Stage 2-3：投稿封口泛化矩阵（采用 Stage 2-2 锁定的最优记忆 + `Verified M3` + `Anchor KL`）

待 Stage 2-2 裁决出最优记忆架构后，统一采用 `NLF-only` 主方法、`max_new_tokens=256`、`fp32` 合并 LoRA 与防幻觉护栏，执行投稿封口实验：

1. **4 类单维属性 + 冲突双维主表**（`Qwen2-7B-Instruct`）：
   - 单维：`creative`（风格想象）、`concise`（反先验长度/早停）、`formal`（语域风格）、`complex`（信息密度/推理深度）；
   - 双维冲突：`creative_concise`、`formal_concise`（`256 tokens` 下补齐对比，并做登录节点跨家族 100 题盲评）。
2. **独立训练题划分真 3-Seed 验证**：使用 `--training_queries sample`（`seed ∈ {42, 123, 456}` 各自独立抽样 100 训练题 + 448 互补未见题）消除共享固定训练划分质疑。
3. **跨架构基座验证**：引入 1 个非 Qwen 家族模型（如 `Llama-3.1-8B-Instruct`）或不同尺度基座跑核心四臂（`Base`、`Online-DPO`、`Online-ICL`、`PLLM-SDPO`）。
4. **强基线补齐与系统部署指标**：
   - `Iterative Teacher-SFT` 消融（证明混合支撑 token 级 Top-K JSD 软蒸馏不可被硬 SFT 替代）；
   - 多用户 40 MB LoRA 热切换延迟与显存占用基准。

---

## 四、代码改动规划与执行顺序（严禁修改核心基线文件）

**继续严禁修改**：`imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*`。

1. **新增模块**：
   - `tta_sdpo/preference_memory.py`：统一记忆接口，实现 `SlidingWindowMemory` (`M1`)、`FixedAnchorMemory` (`M2`)、`AdaptiveAnchorMemory` (`M3-Shift`)、`DualStoreMemory` (`M4`: 原子规则提取 + `Qwen3-Embedding-0.6B` 语义合并 + STM FIFO + LTM 逐条矛盾替换)，以及 `VerifiedRubricCompiler` (`Verified M3`)。
   - `tta_sdpo/stage2_2_memory_bench.py`：零 API 场景 S1 离线重放器、场景 S4（`Verified M3` & `Anchor KL Replay`）验证脚本，以及在线转向流调度器（支持在 `shift_round=50` 动态切换模拟用户目标属性 `attribute_after` 并记录分阶段检查点）。
   - `tests/test_stage2_2_memory.py`：纯 CPU Mock 单元测试，覆盖 STM FIFO 淘汰、Embedding 合并去重、频次晋升进 LTM、静态零误触发、全量转向重置（`M3-Shift`）、局部单维矛盾替换保留不变维度（`M4`）以及 `Verified M3` 候选筛选。
2. **向后兼容微调**：
   - `preference_attributes.py`：新增 `formal_verbose` 属性定义。
   - `tta_sdpo/train_online.py`：新增 `--memory_mode {sliding,fixed_anchor,m3_shift,dual_store}`、`--verified_m3`、`--shift_round` / `--shift_attribute`、`--anchor_kl_file` 等向后兼容参数。
3. **预算与执行顺序**：
   - **Step 1（0 API，~30–40 min H100）**：完成 `preference_memory.py` + CPU 单测 → 先跑 **S1（静态流 0 API 对比 M1–M4）** 与 **S4（`Verified M3` + `Anchor KL Replay` 0 API 验证）**；
   - **Step 2（~700 API，~1.5 h H100，双路并发防 GPU Guard）**：跑 **S2（全量转向 `creative → concise`）** 与 **S3（局部转向 `formal_verbose → formal_concise`）**，按 2.3 节裁决表锁定最终记忆架构；
   - **Step 3**：汇总 `record_phase_2_stage2.md`，随后进入 Stage 2-3 投稿封口矩阵。
