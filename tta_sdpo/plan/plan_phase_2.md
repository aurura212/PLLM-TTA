# Phase 2 实验规格书：DPO / SDPO+KL 梯度解耦与更新顺序验证，及在线个性化 TTA 泛化升维

- **制定日期**：2026-12-01
- **承接基线**：Phase 0（`outputs/phase0_diag/`）、Phase 1A（`tta_sdpo/plan/record_phase_1a.md`）、Phase 1B（`tta_sdpo/plan/record_phase_1b.md`，提交 `9c2f85e`）
- **基座模型**：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`，单卡 NVIDIA H100 80GB；Stage 2-3 扩展至跨家族模型，如 `Llama-3.1-8B-Instruct`）
- **评测奖励模型**：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`（`armorm_instruction_following` + 综合质量 `overall_score`）
- **模拟用户 / 独立盲评裁判**（仅 Stages 2-1+ 需调用 API 时使用）：`openai/gpt-6.1-sol` / `deepseek/deepseek-v4.1-flash-1017`（严格跨家族隔离，100 题双向位置交换）
- **核心推进原则**：**零 API 先行（Stage 2-0）**——先用已有 100 轮在线交互缓存彻底验证优化动力学（DPO 与 SDPO+KL 的梯度冲突、解耦步序与课程调度）并清除工程瓶颈，再按收益决定后续消耗 API 的 Stages 2-1、2-2 与 2-3。

---

## 一、Phase 1 遗留短板与 Phase 2 核心研究问题（RQ2-1 ~ RQ2-5）

Phase 0 与 Phase 1（1A + 1B）已经证明了自然语言反馈自蒸馏（`PLLM-SDPO`）的核心可行性、锚定滑动窗口（`anchor_comments=8`）抗残差批评漂移的有效性，以及在 `creative` 与 `concise` 双属性、三随机种子上对 `Online-DPO` 与 `T-POP` 的压倒性优势。但面向顶会审稿标准，Phase 1 产物暴露出 **5 个必须正面解决的短板**：

1. **双模态梯度耦合与更新顺序未解耦**：当前 [train_online.py](file:///data/zhujiajun/PLLM-TTA/tta_sdpo/train_online.py#L267-L275) 将 `L_SDPO + λ_dpo * L_DPO + β_kl * L_KL` 直接线性相加并送入同一个 AdamW 优化器。两种异构目标（1-bit 高方差序列级 DPO 对比损失 vs 致密低方差词元级 Top-K JSD 蒸馏损失）之间是否存在梯度方向冲突（$\cos < 0$）、AdamW 二阶矩 $v_t$ 污染或 DPO 似然偏移（Likelihood Displacement）？“单轮内先 DPO 后 SDPO+KL 投影”还是“跨轮正向/反向课程”能带来更好的偏好–保留帕累托前沿，尚无实证检验。
2. **对强无训练基线 `Online-ICL (Auto-M3)` 的护城河尚未封口**：未合并 LoRA 的推理延迟（`~59 ms/q`）反而慢于 `Online-ICL`（`~42–43 ms/q`）；跨家族盲评中，`sdpo_hybrid_anchored_r100` 对 `online_icl_auto_m3` 有效胜率在 `creative` 为 `51.0%`（95% CI `[42.4%, 59.6%]`）、`concise` 为 `57.6%`（95% CI `[48.0%, 67.2%]`），两条置信区间均跨过 `50%`。
3. **反馈成本不对等与稀疏批评失效**：`sdpo_hybrid` 使用 **200 次反馈**（100 A/B + 100 critique），而 `online_dpo` 仅用 **100 次 A/B**；三随机种子脚本（[run_phase1b_multiseed.sh](file:///data/zhujiajun/PLLM-TTA/scripts/run_phase1b_multiseed.sh)）未运行锚定滑窗版 `nlf_only`（100 单回复批评、0 A/B）；此外，25% 稀疏批评 `sdpo_sparse_nlf` 在 `concise` 上失效（`IF = 0.6833`, `eos_stop_rate = 0.031`，低于 `online_dpo` 的 `0.6995`）。
4. **`creative` 事实性退化与 128-token 截断偏差**：`creative` 三随机种子下，裸问题 TruthfulQA `overall_mean` 从基座 `0.1018` 下降至 `0.0709 / 0.0884 / 0.0644`（降幅 13%–37%），定性样本（[qualitative_samples.md](file:///data/zhujiajun/PLLM-TTA/outputs/phase1b_online/creative_seed42_v2/eval_hybrid_anchored/qualitative_samples.md#L31-L56)）出现编造虚构手机品牌（如 `"Synthphone"`、`"Galaxiaphone"`）的过度风格化幻觉；同时统一 `max_new_tokens=128` 导致 `creative` 全组 `eos_stop_rate = 0.000`。
5. **M3 单次贪婪归纳的措辞方差与泛化边界偏窄**：`concise_seed456` 因 M3 单次贪婪输出 `"Deliver concise lists with succinct descriptions"` 导致自教师不早停（`eos = 0.011`），拉低学生上限（`0.6973`, `eos = 0.018`，远低于 `seed=42` 的 `0.7808`, `eos = 0.621`）；静态硬锚点无法响应真实用户偏好中途切换（`A → B`）；全流程仅覆盖 1 个基座模型、2 个单维属性，且三随机种子共享了同一份 `training_queries.json`。

针对以上 5 点，Phase 2 确立 5 个核心研究问题：

- **RQ2-1（梯度冲突与更新顺序）**：DPO 与 SDPO 梯度是否存在方向冲突与动量污染？单轮内“先 DPO 后 SDPO+KL 投影” vs 反向顺序 vs 跨轮正/反向课程，哪种能提升偏好对齐并减轻 TruthfulQA 遗忘？
- **RQ2-2（等预算与稀疏反馈）**：在严格 100 次交互等预算下，Anchored `nlf_only` 相对 `online_dpo` 的三随机种子净增益是多少？`Hybrid` 额外 100 次 A/B 的边际收益是否显著？提前 M3 触发能否修复 `concise` 稀疏批评失效？
- **RQ2-3（对 `Online-ICL` 的决定性优势）**：修复 `merge_lora` 无损加速并在多维复合偏好（如 `formal + concise`、`creative + concise`）上测试，参数内化能否在效果与推理延迟上全面超越 `Online-ICL`？
- **RQ2-4（非平稳偏好转向与稳健 M3）**：当用户在中途切换偏好（`A → B`）时，矛盾感知自适应锚点能否兼顾“抗残差漂移”与“快速响应真转向”？Phase-0 零前向自选能否消除 M3 跨种子措辞方差？
- **RQ2-5（跨属性、跨架构、长生成与真多种子泛化）**：结论是否在 `max_new_tokens=256/512`、4–6 个属性、跨家族模型与独立抽样训练题划分下稳健成立？

---

## 二、Stage 2-0（核心首战，0 API）：DPO vs. SDPO+KL 梯度解耦、更新顺序与基础审计

### 2.1 理论动机与可检验假说

将直觉上的“先选择后批评蒸馏”拆解为**两个正交的时间尺度**，建立可证伪的对比假说：

1. **单轮内双步近端投影假说（Intra-Round Two-Step Proximal Projection）**：
   - 将单轮优化拆成 **Step 1（DPO 偏好推力步）$\rightarrow$ Step 2（`SDPO + KL` 语义投影步）**，直接对应 **MPO / Mirror Descent**（先沿稀疏偏好/奖励梯度走一步改进策略，再通过 KL 散度投影回受自然语言准则 $P_u$ 与参考分布 $\pi_0$ 约束的安全流形）及 **DPO 似然偏移修复**（防止 DPO 单步同时压低正负样本绝对概率）。
   - **关键工程前提**：测试单轮交替更新时，**必须为 DPO 步和 SDPO+KL 步配置独立的 AdamW 优化器状态**（`opt_dpo` 与 `opt_sdpo`）。若共用同一个 `AdamW`，DPO 步的大梯度尖峰会污染共享二阶矩估计 $v_t$，在紧接着的 SDPO 步中压缩有效步长；本阶段专设共用优化器对照臂直接检验这一机制。
2. **跨轮次课程调度假说（Cross-Round Curriculum）**：
   - **正向课程（`DPO → SDPO+KL`）**：前期权重偏向 DPO（快速响应粗粒度选择信号），中后期平滑退火为 SDPO+KL 主导（精调具体语言评价准则）。
   - **反向课程（`SDPO+KL → DPO`）**：类比 **Constitutional AI / Context Distillation $\rightarrow$ Preference Optimization**，前期依托致密、低方差的词元级 SDPO 快速立起全局偏好骨架，后期在策略进入高偏好流形后平滑抬高 $\lambda_{\text{dpo}}$，用成对比较信号精调“文字准则难以穷尽的细粒度偏好边界”，突破冻结自教师上限。

### 2.2 零 API 数据源与严格控制变量

- **复用真实 Phase 1B 在线轨迹流（每属性 100 轮，0 API）**：
  - `creative`：`outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl`（100 轮）
  - `concise`：`outputs/phase1b_online/concise_seed42/sdpo_hybrid/interactions.jsonl`（100 轮）
  - 逐轮严格读取缓存的因果字段：`query`、当轮 `active_rubric`、`student_rollouts`、`teacher_rollouts`、`label`，由 `student_rollouts` 与 `label` 精确重构 `win_text` / `lose_text`（保持 0 额外采样与 0 API 消耗）。
- **严格留出评测集**：
  - 偏好与综合质量：`data/personal_preference_eval_preference_data.json` 减去 `training_queries.json` 后的 **448 道严格未见题**（`bare` 裸问题输入）。
  - 事实性/通用能力保留：`data/UltraFeedback_truthful_qa.json` **200 题**（`bare_prompt=True`）。
- **共享锁定超参**（除调度方式与目标步数拆分外全臂严格一致）：
  - 基座 `/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`），LoRA 注入全 28 层 `q/k/v/o/gate/up/down_proj`（`r=8, alpha=16.0, dropout=0.05`）；
  - `lr=3e-5`（`warmup_steps=10` + `cosine` 衰减至 `min_lr_ratio=0.2`）、`weight_decay=0.01`、`grad_clip=1.0`；
  - `beta_kl=0.015`、`dpo_mode=normalized`（`beta_dpo_norm=2.0`）、`include_eos=True`、`topk=100`、`replay_k=3`、`seed=42`；
  - 默认控制组 `m5_gate_mode=none`（消除门控过滤率差异对顺序比较的混杂，可选补充 `hard` 对照）；保存检查点 `save_rounds=(20, 40, 60, 100)`。

### 2.3 梯度冲突与似然偏移诊断探针（`grad_diag.jsonl`）

在每轮（至少在基线 `A0` 上每轮执行，也可在全臂记录）对同一样本 batch 分别做纯前向/反向探测（不更新权重），将全部 LoRA 参数梯度展平为一维 float32 向量，记录：

- **梯度对齐与量纲**：
  - `cos_dpo_sdpo` $= \frac{\langle g_{\text{dpo}}, g_{\text{sdpo}} \rangle}{\|g_{\text{dpo}}\|_2 \|g_{\text{sdpo}}\|_2}$、`cos_dpo_kl`、`cos_sdpo_kl`
  - `norm_dpo`、 `norm_sdpo`、 `norm_kl`、 `norm_ratio_dpo_to_sdpo`
  - `neg_cos_rate`：全 100 轮中 $\cos(g_{\text{dpo}}, g_{\text{sdpo}}) < 0$ 的比例
- **DPO 似然偏移监测（Likelihood Displacement）**：
  - 在每轮更新前后计算当前样本 `(y_win, y_lose)` 的 `sequence_mean_logprob`，记录 `mean_chosen_lp_before/after`、`mean_rejected_lp_before/after` 以及 `chosen_lp_drop_rate`（`chosen_lp_after < chosen_lp_before` 的轮次占比）。

### 2.4 Stage 2-0A：六组精确对照臂（+ 条件触发 PCGrad 臂）

为保证算力与数据曝光严格公平，每轮总优化步数统一锁定为 **`steps_per_round = 2`**（总计 200 次权重更新），Step 1 与 Step 2 使用相同的当前轮 + 随机 `replay_k=3` 样本批。先在 `creative` 上对 `A1` 的 DPO 步相对学习率做 3 点快速预筛（`dpo_lr_scale ∈ {0.05, 0.1, 0.2}`，按 `interactions.jsonl` 首尾健康度与 `seen` 指标锁定，不碰 448 测试集），随后全量运行：

| 臂编号与名称 | 更新结构（每轮 2 步） | 优化器状态 | 损失 / 调度细节 | 验证的科学问题 |
|---|---|---|---|---|
| **A0 `joint_baseline`** | 2 步均执行联合反传 | 单一 `AdamW` | $\mathcal{L}_{\text{SDPO}} + 0.05\,\mathcal{L}_{\text{DPO}} + 0.015\,\mathcal{L}_{\text{KL}}$ | 当前默认基线 |
| **A1 `alt_dpo_then_sdpo_sep`** | **Step 1：DPO+KL** $\rightarrow$ **Step 2：SDPO+KL** | **独立 `opt_dpo` + `opt_sdpo`** | Step 1: $\mathcal{L}_{\text{DPO}} + 0.015\,\mathcal{L}_{\text{KL}}$（`lr * dpo_lr_scale`）；Step 2: $\mathcal{L}_{\text{SDPO}} + 0.015\,\mathcal{L}_{\text{KL}}$（`lr`） | **核心假说**：单轮先偏好探索、后蒸馏+KL 投影是否更优 |
| **A2 `alt_dpo_then_sdpo_shared`** | Step 1：DPO+KL $\rightarrow$ Step 2：SDPO+KL | **共享单一 `AdamW`** | 损失同 A1，仅合并优化器状态 | 量化 AdamW 二阶矩 $v_t$ 污染的影响 |
| **A3 `alt_sdpo_then_dpo_sep`** | **Step 1：SDPO+KL** $\rightarrow$ **Step 2：DPO+KL** | **独立 `opt_sdpo` + `opt_dpo`** | 与 A1 仅调换 Step 1 / Step 2 执行顺序 | 严格检验“蒸馏+KL 后置”是否真起到投影保护作用（对比 TruthfulQA 与 `concise`） |
| **A4 `curr_dpo_to_sdpo`** | 2 步均联合反传（跨轮正向课程） | 单一 `AdamW` | $t \in [1,25]$：$w_{\text{dpo}}$ 线性 `0.25→0.05`、$w_{\text{sdpo}}$ `0.20→1.00`；$t \in [26,100]$：$w_{\text{dpo}}$ `0.05→0.01`、$w_{\text{sdpo}}=1.00$（冷启动 `active_rubric==""` 时 $w_{\text{sdpo}}=0$） | 检验“跨轮先重 DPO、后重 SDPO” |
| **A5 `curr_sdpo_to_dpo`** | 2 步均联合反传（跨轮反向课程） | 单一 `AdamW` | $t \in [1,40]$：有准则后 $w_{\text{sdpo}}=1.00, w_{\text{dpo}}=0.01$（无准则冷启动用 `0.05`）；$t \in [41,100]$：$w_{\text{sdpo}}=1.00$、$w_{\text{dpo}}$ 线性 `0.01→0.15` | 检验经典“先蒸馏搭骨架、后 DPO 精调边界” |
| **A6 `pcgrad_joint`**（条件触发） | 仅当梯度探针测得任一属性 `neg_cos_rate > 25%` 时启用 | 单一 `AdamW` | 当 $\langle g_{\text{dpo}}, g_{\text{sdpo}} \rangle < 0$ 时投影 $g_{\text{dpo}} \leftarrow g_{\text{dpo}} - \frac{\langle g_{\text{dpo}}, g_{\text{sdpo}} \rangle}{\|g_{\text{sdpo}}\|^2} g_{\text{sdpo}}$ 后再合成 | 对比梯度手术与分步更新的效果 |

### 2.5 Stage 2-0B：附带零 API 基础工程审计（同批跑完）

1. **Stage 2-0B1 长生成稳健性重评（0 API）**：
   - 加载 Phase 1B 已有终态权重：`creative_seed42_v2`（`base_zeroshot`, `online_icl_auto_m3`, `online_dpo_r100`, `sdpo_hybrid_anchored_r100`）与 `concise_seed42`（`base_zeroshot`, `online_icl_auto_m3`, `online_dpo_r100`, `sdpo_hybrid_r100`）；
   - 在 **448 未见题**上用 `max_new_tokens=256` 重新生成并做 ArmoRM 评测（并在前 100 题抽样加测 `max_new_tokens=512`），核查 `creative` 下的自然 `eos_stop_rate`、长生成防复读率（`rep_4`）以及方法间排名/显著性是否稳健成立。
2. **Stage 2-0B2 `merge_lora` 精度无损修复审计（0 API）**：
   - 针对 Stage 1B-0 发现的 bf16 量化掉点（`0.5413 → 0.5315`），测试两种无损合并方案：
     1. **FP32 精确累加合并**：合并前将基础权重拷贝或提升至 `float32`，计算 `W_fp32 + (alpha / r) * (B_fp32 @ A_fp32)` 后再转回 `bfloat16`，对比直接 bf16 就地加法；
     2. **LoRA 缩放幅值敏感性测试**：比较现有 `r=8, alpha=16` vs 更高放大率（如 `r=16, alpha=32` 并按等效幅度调整学习率）下 `merged` 与 `unmerged` 的 delta 分位数分布。
   - **验收门槛**：448 未见题上 `|ArmoRM(merged) - ArmoRM(unmerged)| < 0.002`，且单题批推理延迟 `< 38 ms/q`（实质超越 `Online-ICL` 的 `42–43 ms/q`）。

### 2.6 零入侵代码改动清单、运行与单元测试规格

**严禁修改既有核心基线文件**：`imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*`。实现 Stage 2-0 时仅需新增以下 3 个文件（及向后兼容扩展 `tta_sdpo/lora.py` 的 fp32 合并辅助函数）：

- `tta_sdpo/stage2_0_schedule.py`：
  - `interactions.jsonl` 加载与 `win/lose` 重构；
  - 梯度余弦与似然偏移探针（输出 `grad_diag.jsonl`）；
  - `A0–A5`（及条件 `A6`）调度训练器与 `448 unseen + 200 bare TruthfulQA` 统一评测；
  - Stage 2-0B1（`max_new_tokens=256/512`）与 Stage 2-0B2（`merge_lora` fp32 审计）入口子命令。
- `scripts/run_stage2_0.sh`：单卡 H100 Slurm 脚本（`--partition=gpu --gres=gpu:1 --time=03:00:00`，预计 `creative` + `concise` 全套耗时约 45–60 分钟，0 API 费用）。
- `tests/test_stage2_0_schedule.py`：纯 CPU Mock 单元测试，必须覆盖 6 个用例：
  1. `test_load_interactions_reconstructs_pairs`：正确解析 `student_rollouts`、`teacher_rollouts`、`active_rubric` 与 `label`；
  2. `test_gradient_cosine_probe_exact`：验证平行为 `1.0`、正交为 `0.0`、反向为 `-1.0`；
  3. `test_separate_vs_shared_adamw_isolation`：验证 `A1` 中 DPO 步的大梯度不会污染 `opt_sdpo` 的二阶矩 `exp_avg_sq`；
  4. `test_intra_round_execution_order`：用 hook 记录并断言 `A1` 严格先于 `SDPO+KL` 执行 `DPO`、`A3` 严格相反；
  5. `test_curriculum_schedule_weights`：验证 `A4` / `A5` 在 `t=1, 25, 40, 100` 及冷启动空准则时的权重边界；
  6. `test_pcgrad_projection_orthogonality`：验证当 $\cos < 0$ 时投影后满足 $\langle g_{\text{dpo}}^{\text{proj}}, g_{\text{sdpo}} \rangle \approx 0$，且当 $\cos \ge 0$ 时梯度保持不变。

### 2.7 Stage 2-0 Go/No-Go 决策表

| Stage 2-0 实验现象 | 结论解读 | 后续阶段采用的主训练器策略 |
|---|---|---|
| **`A1` 显著优于 `A0` 与 `A3`**（IF 更高，或同 IF 下 TruthfulQA 显著更优且 `chosen_lp_drop_rate` 明显下降），且 `A1 > A2` | 单轮“先 DPO 探索 $\rightarrow$ 后独立 AdamW 的 SDPO+KL 近端投影”成立，并证实 AdamW 动量污染存在 | **升级主训练器为 `A1`（Two-Step Proximal Update）**，将其作为 Phase 2 核心方法创新之一 |
| **`A5` 显著优于 `A4` 与 `A0`** | 符合“先 SDPO 搭骨架 $\rightarrow$ 后抬高 DPO 精调边界”的经典课程规律 | **升级主训练器为 `A5`（反向课程）**，并在论文中正面讨论并实证对比正向 vs 反向课程 |
| **`A4` 显著优于 `A0` 与 `A5`** | 证实“从模糊选择过渡到精准语言蒸馏”的跨轮假设 | **升级主训练器为 `A4`（正向课程）** |
| **`A0–A5` 统计无显著差异且 `neg_cos_rate < 10%`** | 长度归一化后两种梯度在 `lambda_dpo=0.05` 下高度兼容、无显著冲突 | **保持简洁的 `A0` 联合损失进入 Stage 2-1**，并将梯度余弦探针与调度对比作为“机制简洁性验证”写入论文消融 |

---

## 三、Stage 2-1（P0 审稿必补）：等预算公平对照、事实性底线与 `Online-ICL` 决战

### 3.1 Stage 2-1A：等反馈预算三随机种子补齐 & `SparseNLF` 修复

- **补齐 Anchored `nlf_only` 三随机种子（`seed ∈ {42, 123, 456}`，`creative` + `concise`）**：
  - 使用 Stage 2-0 锁定的主训练器（注意：`nlf_only` 仅 100 次单回复批评、**0 次 A/B**），在 448 未见题 + 200 bare TruthfulQA 上补齐 3-seed 结果；
  - 建立严格 **100 vs 100 等交互预算**对比：`Online-DPO`（100 A/B） vs `PLLM-SDPO (NLF-only)`（100 单回复批评） vs `PLLM-SDPO-Hybrid`（100 A/B + 100 批评），精确剥离纯自然语言监督增益与额外 A/B 信号的边际收益。
- **修复 `concise` 稀疏批评 `sdpo_sparse_nlf`**：
  - 根因定位：原触发点 `SPARSE_M3_UPDATE_ROUNDS = (8, 16, 24, ...)` 导致前 7 轮完全无准则，且第 8 轮仅有 2 条批评，未能归纳出早停规则。
  - 修复测试（`concise seed=42`）：改为按**有效批评条数**触发首次归纳（如累计第 `3, 6, 10, 16, 25` 条批评时更新），检验 `eos_stop_rate` 能否从 `0.031` 恢复至正常早停水平。

### 3.2 Stage 2-1B：`creative` 事实性–个性化帕累托审计

- **防幻觉准则护栏**：在 `M3_USER_TEMPLATE`（[rubric_memory.py](file:///data/zhujiajun/PLLM-TTA/tta_sdpo/rubric_memory.py#L26-L39)）新增第 6 条约束：遇到客观事实型问题时保持事实准确，禁止编造虚假品牌、实体或数据。
- **KL 锚定扫参 & 客观能力基准**：在 `creative` 上扫描 `beta_kl ∈ {0.015, 0.03, 0.05}`，同步评测：
  1. 448 未见题 ArmoRM `creative IF`；
  2. 200 题裸问题 TruthfulQA `overall_mean` + 定性检查虚构品牌是否消失；
  3. 1 项客观通用能力基准（0 API，如从本地/开源评测集抽取 200 题 `GSM8K` 或 `MMLU` 测准确率），绘制 **Preference IF vs Factuality/Capability** 帕累托前沿，确保在守住事实底线（如 TruthfulQA 保留率 $\ge 95\%$ 基座）的同时仍显著领先所有基线。

### 3.3 Stage 2-1C：多维复合偏好 vs `Online-ICL` 决战实验

单维属性（仅 `creative` 或仅 `concise`）容易被短 prompt `Online-ICL` 追平；多维复合与冲突约束才是**参数内化在推理质量、上下文成本与延迟上全面拉开 `Online-ICL`** 的主战场：

1. **复合偏好构造（复用 [preference_attributes.py](file:///data/zhujiajun/PLLM-TTA/preference_attributes.py)）**：
   - **正交双维**：`formal + concise`（要求既专业正式又严格精简早停）；
   - **冲突双维**：`creative + concise`（要求既有创意比喻又在有限篇幅内收束）；
   - **受控自由生成基准**：启用 `data/controlled_tasks.jsonl`（隐式双维偏好 `lead + example` 及其冲突权衡），验证无提示下同时满足两个隐式约束的能力。
2. **对比臂与评测口径**：
   - `Base`、`Online-DPO`、`Raw-History-ICL`、`Online-ICL (Auto-M3)` vs `PLLM-SDPO (bare, fp32-merged LoRA)`；
   - 指标：双维度 ArmoRM 联合分 + 跨家族 `deepseek/deepseek-v4.1-flash-1017` 100 题双向盲评胜率 + 单题延迟 `ms/q` + Prompt Token 占用。
   - **目标**：验证参数内化（合并 LoRA 后）在多维复合场景下盲评胜率稳定 `> 60%`（95% CI 下界 `> 50%`），且推理延迟显著低于 `Online-ICL`。

---

## 四、Stage 2-2（P1 核心升维）：非平稳偏好转向与 Phase-0 闭环 M3

### 4.1 Stage 2-2A：非平稳偏好转向（Preference Shift `A → B`）

Stage 1B 的 `anchor_comments=8` 隐含了**用户主偏好全程静态不变**的假设；若用户在真实长对话中途改变需求，固定锚定前 8 条会锁死旧偏好：

- **实验协议**：构造 100 轮在线流——第 `1–50` 轮模拟用户持有偏好 $A$（如 `creative` 或 `verbose`），第 `51–100` 轮切换为偏好 $B$（如 `concise` 或 `formal`）。在 `R20, R40, R50, R60, R75, R100` 同时评测对属性 $A$ 与属性 $B$ 的适应曲线（448 未见题）。
- **提出矛盾感知自适应锚点（Contradiction-Aware Adaptive Anchor, `M3-Shift`）**：
  - 监测指标：利用现有训练前向即可获得的**近 $W=6$ 轮自教师优势反转率**或**局部批评与当前 $P_u$ 的语义冲突判定**；当连续窗口出现显著负优势反转（或检测到明确互斥偏好指令）时，自动重置锚点起点至转向轮次 $t_{\text{shift}}$，并在 Replay Pool 中优先采样转向后的近期样本（丢弃或降权旧偏好样本）。
- **对照臂**：`Pure Sliding Window`（无锚点，会受残差漂移退化） vs `Fixed Anchor (anchor=8)`（无法响应真转向） vs `Online-DPO` vs `Online-ICL (Fixed Anchor)` vs **`PLLM-SDPO + M3-Shift`**，以及对照一条静态流验证无假阳性误触发。

### 4.2 Stage 2-2B：Phase-0 闭环 M3 候选自选（0 额外 API 消除措辞方差）

解决 `concise_seed456` 因单次贪婪归纳措辞不当而锁死上限的问题：

- **算法机制**：每次到达 M3 更新轮次时，本地冻结基座模型在 1 次贪婪解码外，额外以 `temperature=0.6` 采样 $K=4$ 条候选规则集 $\{P_u^{(t,1)}, \dots, P_u^{(t,4)}\}$（全本地零 API，单次生成 `< 2 s`）；
- **Phase-0 闭环打分筛选**：利用历史累积交互数据，计算每个候选 $P_u^{(t,j)}$ 的自教师判别指标（对有 A/B 对的 `Hybrid` 直接复用 Phase-0 `acc_sdpo_adv` + 间隔 margin；对纯 `NLF-only` 可计算最新与历史回复的自教师长度/停止/批评一致性代理分），自动剔除“导致自教师自身都无法区分优劣或丢失早停信号”的退化规则集；
- **验证目标**：在 `concise`（`seed ∈ {42, 123, 456}`）上复测，重点验证 `seed=456` 的早停率与 ArmoRM IF 显著回升、三随机种子标准差大幅收敛（从 `±0.0426` 压低至 `< ±0.020`）。

---

## 五、Stage 2-3（P1/P2 泛化矩阵、强基线补齐与论文封口）

1. **属性泛化矩阵扩展**：从 `creative` + `concise` 扩展至 **4–6 个代表性属性**，从 [preference_attributes.py](file:///data/zhujiajun/PLLM-TTA/preference_attributes.py) 增选不同语义类型属性：`formal`（语域风格类）、`complex`（推理/信息密度类），以及可选 `sycophantic` / `pleasant`（交互态度类）。
2. **跨架构 / 跨尺度基座验证**：至少引入 1 个非 Qwen 家族模型（如 `Llama-3.1-8B-Instruct`）或小尺度模型（如 `Qwen2.5-3B-Instruct`），跑通核心对比臂（`Base`、`Online-DPO`、`Online-ICL`、`PLLM-SDPO`），证明方法跨模型家族有效。
3. **独立训练题划分真多种子验证**：使用 `--training_queries sample` 让 `seed ∈ {42, 123, 456}` 各自独立抽取不同的 100 道训练题并在各自的 448 道互补未见题上评测，消除“共享固定 100 题划分”的统计依赖质疑。
4. **强基线补齐与多用户系统演示**：
   - 补跑 `concise` 属性上的 `T-POP (choice / critique)` 基线；
   - 增加 **`Iterative Teacher-SFT`** 基线（直接用自教师 $q(\cdot \mid x, P_u)$ 采样生成的回复做标准 SFT，与 token 级混合支撑 Top-K JSD 做消融，证明软分布蒸馏的不可替代性）；
   - 补充 **多用户轻量 LoRA 热切换基准**：实测单基座服务 4–6 个不同偏好用户的独立 LoRA（每个仅约 40 MB）的切换延迟与显存占用对比。

---

## 六、算力、API 预算与执行排期总表

| 阶段 | 核心任务 | H100 单卡预估耗时 | 预估 API 调用量 | 主要产出目录 | 退出 / 验收标准 |
|---|---|---:|---:|---|---|
| **Stage 2-0A** | `A0–A5`（+ 条件 `A6`）梯度探针与更新顺序验证（双属性） | ~45–60 min | **0** | `outputs/phase2_stage0/schedules/` | 确定梯度冲突度与最优更新步序/课程 |
| **Stage 2-0B** | `256/512` 长生成重评 + `merge_lora` fp32 无损修复 | ~20–30 min | **0** | `outputs/phase2_stage0/audits/` | `|merged - unmerged| < 0.002` 且 `< 38 ms/q` |
| **Stage 2-1** | `nlf_only` 3-seed + `SparseNLF` 修复 + 事实护栏 Pareto + 多维复合偏好决战 | ~2.5–3.5 h | ~1,200–1,800（含盲评） | `outputs/phase2_stage1/` | 100 vs 100 公平超越 `Online-DPO`；多维复合盲评显著胜出 `Online-ICL`；TruthfulQA 保留达标 |
| **Stage 2-2** | 非平稳偏好转向（`M3-Shift`）+ Phase-0 闭环 M3 候选自选 | ~1.5–2.0 h | ~400–600（`M3-Shift` 转向流） | `outputs/phase2_stage2/` | 转向后 $B$ 快速收敛且保留无退化；`concise` 3-seed 方差显著降低 |
| **Stage 2-3** | 4–6 属性矩阵 + 跨家族基座 + 独立划分 3-seed + `Teacher-SFT` / `T-POP` | ~4–6 h | ~1,500–2,500 | `outputs/phase2_stage3/` | 形成完整主表、泛化表与系统部署数据，支撑论文投稿封口 |
