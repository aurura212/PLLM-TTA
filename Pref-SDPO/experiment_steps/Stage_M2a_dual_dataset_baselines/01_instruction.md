# Stage M2a：双数据集 Baseline 与 `Pref-SDPO (E)` 正式主表指令

2026-12-25 锁定版 · 对应全论文计划 Phase P0.1 · 主基座 `Qwen2-7B-Instruct`（冻结配置零调参复用到 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）

> **跨文档一致性声明**：本指令严格对齐 [technical_design.md](../../plan/technical_design.md)（`Pref-SDPO (E)` 冻结框架）、[main_table_experiment_plan.md](../../plan/main_table_experiment_plan.md)（Table 1 严格零提示主表规范）与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)（全论文实验闭环 Phase P0.1 / A1–A6 / Table 2a）。所有对比组统一采用 M1g 修复后的自然 EOS 掩码（`resolve_include_eos()`）并输出至**独立新根目录 `outputs/pref_sdpo_main/m2_main/{backbone}/`**，**停止任何局部超参搜索，严禁混用或覆盖历史未修复 checkpoint**。

---

## 1. 实验目标（Objective）与冻结的 `Pref-SDPO (E)` 配置

本阶段目标是在主基座 `Qwen2-7B-Instruct` 上，于 `HelpSteer2`（4 流 × 447 题正式留出集）与 `PRELUDE`（9 用户留出集）双数据集完成全部 **8 组严格零提示 Table 1 方法**与 **0 训练特权自教师参照 `online_icl`**（供 §5 A5/A6 分析）的正式 3-seed 训练与评测，并产出可直接复用于下游 **A1–A6 分析**与 **Table 2a 支柱二消融**的完整原子产物。

```yaml
method: Pref-SDPO
version: E
status: frozen_for_evaluation
protocol_and_replay:
  protocol: v4                          # 必须显式锁定 v4，确保 Wave 2 精确复用 interactions.jsonl / replay_audit.jsonl
  replay_mode: historical_aligned       # 严格按历史采样版本对齐回放与监督
memory_and_compiler:
  memory_backend: evidence_dual_store   # M0 锁定，0 外部 API
  evidence_guard: false                 # M1a 否决，禁止开启
  strict_semantics: false               # M1a 否决，禁止开启
  smooth_gates: false                   # M1a 否决，禁止开启
  consolidation_freeze_window: true     # 50 轮任务 R40 后冻结重编译
preference_distillation:
  teacher_support_weight: 0.5           # 50% Teacher JSD + 50% Student JSD（显式锁定）
  jsd_scale: 2.0
  weighting: uniform                    # M1a 否决 disagreement
  topk: 100
  confidence_weighting: true            # w(P_u*) ∈ [0.20, 1.0]
task_regularization:
  task_kl_scope: teacher_only           # M1c 锁定（显式剔除学生任务 KL）
  beta_kl: 0.015
  beta_anc: 0.03                        # UltraFeedback_ultrachat.json 锚定池
online_protocol:
  progressive_training: false           # M1e 否决
  additional_dynamic_resampling: false  # M1d 否决；直接缓存交互期学生回答供回放复用
  natural_eos_mask: true                # resolve_include_eos() 全组统一生效
optimization_and_deployment:
  lora_targets: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  lora_r: 8
  lora_alpha: 16.0
  lora_dropout: 0.05
  lr: 5e-5
  weight_decay: 0.01
  grad_clip: 1.0
  steps_per_round: 3
  replay_k: 3
  max_new_tokens:
    helpsteer2: 256                     # 主训练与主评测 256；评测期 0 重训增补 512 对照
    prelude_summ: 256
    prelude_email: 384                  # 保留 384（与 M0g 压测一致，防止邮件落款被截断）
  deployment_merge: merge_lora_fp32     # 零偏好提示单次前向部署
```

---

## 2. 对比方法清单与论文落位（Table 1 严格 8 组零提示 + §5 自教师参照）

代码评测清单（`TABLE1_METHODS` 共 9 组）在本阶段一次性跑齐，并按论文协议严格分流落位（`summarize_table1.py` 已同步实现：`table1.tex` 与 `table1.md` 主表仅输出 8 组零提示方法，`online_icl` 单独列于 §5 参照区块）：

| 组别 | `method` 标识 | 论文落位 | 推理带档案 | 核心机制与对照意义 | 在线数据来源 |
|---|---|---|:---:|---|---|
| 零训练下界 | `base` | **Table 1** | ✗ | 0 训练，裸问零样本生成 | 共享基座 |
| 标量偏好 | `online_dpo` | **Table 1** | ✗ | 独立在线每轮 2 条学生回答 + A/B 选择（0 批评）+ 长度归一化 DPO (`β=2.0`) + KL 锚定 | 独立在线交互 |
| 监督模仿 | `teacher_sft` | **Table 1** | ✗ | 复用 `E` 同轮档案/教师回答 → 标准 CE SFT + KL 锚定 | 复用 `E` 在线记录 |
| 直接蒸馏 | `teacher_only_jsd` | **Table 1** | ✗ | 仅教师轨迹 Top-K JSD + Teacher-only KL + Confidence（隔离学生轨迹 JSD 净贡献） | 复用 `E` 在线记录 |
| 通用学生蒸馏 | `gkd_style` | **Table 1** | ✗ | 仅学生轨迹 Top-K JSD + 学生 KL（**无**教师 JSD、**无**置信门控、**无**轨迹解耦） | 复用 `E` 在线记录 |
| 同领域 SOTA | `grasp_rtv` | **Table 1** | ✗ | 开环总结记忆 + 本地冻结裁判 RTV 过滤 + 学生轨迹 Forward-KL + KL 锚定 | 独立在线交互 |
| 同领域 SOTA | `mirror` | **Table 1** | ✗ | 对齐官方 `external/MIRROR/train/train_mirror.py` Eq. 3：启用 LoRA 的自教师 $\mathrm{sg}[\pi_\theta](\cdot \mid c_T)$（`eval` + `no_grad`，含 `MIRROR_REF_HEAD/HINT`）+ 学生轨迹纯广义 JSD（$\beta=0.5$，无 SFT / 无置信门控 / 无任务 KL） | 复用 `E` 在线记录（`PRELUDE` 用 `pos_text`；`HS2` 用同轮 `teacher_rollouts[0]`） |
| **本文方法** | **`pref_sdpo` (`E`)** | **Table 1** | **✗** | `Evidence-Backed Dual-Store` + 闭环三维可教性编译 + `50/50` 混合 JSD + `Teacher-only` KL + Anchor KL + `Confidence` + `merge_lora_fp32` | 独立在线交互（缓存学生回答供回放复用） |
| 特权自教师参照 | `online_icl` | **§5 分析 (A5/A6)** | ✓ | 0 训练，推理期拼入与 `E` 一致的终态档案 $P_u^*$（用于测算 `Internalization Ratio`、双缺口归因与性能–延迟 Pareto 前沿） | 复用 `E` 终态档案 |

> **关于 `HypReflect`**：因无官方开源代码且推理期依赖显式假设记忆（`MEMORY_PROMPT_METHODS`），保留在 `ALL_METHODS` 中，不进入零提示参数主表；如需对照仅作附录扩展并明确标注复现近似。

---

## 3. 双数据集、三方隔离与独立产物契约

### 3.1 双数据集精确协议（严格零重叠）
| 维度 | `HelpSteer2`（显式自然语言批评流） | `PRELUDE`（隐式用户编辑流） |
|---|---|---|
| 流 / 用户 | `hs2_creative`, `hs2_concise`, `hs2_creative_concise`, `hs2_formal_concise` | `prelude_summ`（5 用户：`cnn_dailymail`, `slf5k`, `wikipedia`, `CShorten/ML-ArXiv-Papers`, `imdb`）+ `prelude_email`（4 用户：`ccby`, `slf5k`, `ampere`, `paper_tweet`）= **9 用户** |
| 在线训练轮数 | 每流每 seed **50 轮**（从 8,669 题训练池独立抽样） | `summ`：**40 轮/用户**（200 轮/seed）；`email`：**50 轮/用户**（200 轮/seed） |
| 正式留出测试集 | `helpsteer2_val_queries.json`（**447 题**，与训练池及 M1a–M1g 开发集 0 重叠，仅跑一次） | `summ`：40 篇/用户（**200 题/seed**）；`email`：50 份/用户（**200 题/seed**） |
| 随机种子与显著性 | `seed ∈ {42, 123, 456}`，`Mean ± Std` + Paired Bootstrap 95% CI（$p < 0.05$） | 同左 |
| 主评测指标 | `ArmoRM instruction_following × 100`（`Crea.` / `Conc.` / `2D-Conf.` 宏平均）+ `DeepSeek` 0% 偏置 Pointwise（`quality/style/brevity/overall`、`JSR≥4`、`JSR_{4,3}`）+ EOS/截断率 + `Cost (Tok / ms)` | 留出归一化 Levenshtein `Edit Cost` ($\downarrow$) + `DeepSeek Pref. Acc` ($\uparrow$) + 在线累计编辑成本 + `Cost (Tok / ms)` |
| 长度预算口径 | 主训练与主评测 **`max_new_tokens=256`**；0 重训增设 **`max_new_tokens=512`** 长度敏感性对照 | **`prelude_summ`: `256`**；**`prelude_email`: `384`**（与 M0g 压测一致，避免邮件落款截断） |
| M0g 并发槽位 | **`--num_slots 8`** | **`--num_slots 6`** |

### 3.2 三方跨家族隔离协议
1. **本地策略 / 自教师 / 记忆与编译器（0 API）**：`Qwen2-7B-Instruct`（后续零调参外推至 `Qwen3-8B` `enable_thinking=False`、`Llama-3.1-8B-Instruct` `<|eot_id|>`）；
2. **在线模拟用户（仅交互期使用）**：跨家族闭源强模型 `openai/gpt-6.1-sol`；
3. **独立评测模型 / 裁判（仅评测期使用）**：`ArmoRM-Llama3-8B-v0.1` + 第三家族 0% 位置偏置已校准裁判 `deepseek/deepseek-v4.1-flash-1017`（$\kappa = 0.9646$，纯 CPU 异步调用 + 内容哈希缓存）。

### 3.3 独立输出根目录与下游复用契约（直通全论文 A1–A6 & Table 2a）
- **独立输出根目录（方案 B，物理隔离历史 V3）**：`PLLM-TTA/outputs/pref_sdpo_main/m2_main/{backbone}/{dataset}/{method}/seed_{s}/`（`PRELUDE` 按 `.../users/{user_id}/` 分用户存档；不动旧 `outputs/pref_sdpo_main/qwen2_7b/`，保持历史文档链接完整且 100% 零污染）。
- **必须保留的中间产物**（零重复训练直供后续阶段）：
  1. **每 10 轮原子断点**（`R10/R20/R30/R40/R50`）：供 **A2** 绘制在线学习曲线与 AUC；
  2. **终态 LoRA 权重**：供 **P0.3 / A1**（`GSM8K` 200 题 + `TruthfulQA` 通用能力/抗幻觉审计）与 **A4**（固定前缀逐 token KL 诊断）直接加载；
  3. **Wave 1 `Pref-SDPO (E)` 完整在线档案与 `interactions.jsonl`（含 `student_eos_hits` / `teacher_eos_hits`）**：供本阶段 Wave 2（0 训练 API）及 **P1.1 Table 2a 支柱二 8 组消融**（0 额外模拟用户 API）直接复用；
  4. **`--bench_latency` 与 `PRELUDE` 在线编辑日志**：直接产出 Table 1 `Tok/ms`、**A2** 在线累计编辑成本曲线与 **A6** 性能–延迟 Pareto 数据。

---

## 4. 前置依赖、磁盘/算力/API 预算与单卡治理硬约束

### 4.1 磁盘容量与配额核查（2026-12-25 实测）
- **`/data`**：已用 `46G / 500G`（可用 `455G`，`10%`）；`/data/zhujiajun = 47G`（远低于 `300G` 配额红线）。
- **`/data2`**：已用 `138T / 204T`（可用 `66T`，`68%`）；`/data2/zhujiajun = 780G`（远低于 `3TB` 配额红线）。
- **预估本阶段增量**：`Qwen2-7B` 219 单元（含每 10 轮 LoRA 断点、交互日志与 447/400 题评测生成）预计新增 **`~75–110 GB`**（全部落盘 `/data2` 软链目录），安全余量超过 `20×` 且总占用仍 `< 0.9 TB / 3 TB`。

### 4.2 算力与外部 API 预算硬上限
- **H100 卡时总硬上限**：**`55` 卡时**（单基座 `Qwen2-7B`，含 M0b 新指纹验收 + Wave 1–3；其中 Step 1 先行预算 `~16–20` 卡时）。
- **外部 API 调用预算上限**（均走 `outputs/pref_sdpo_main/_cache/api_cache` 哈希去重）：
  - 训练期模拟用户（仅 Wave 1 独立流，Wave 2 严格 0 次）：HS2 `3 方法 × 12 单元 × 50 轮 = 1,800` + PRELUDE `3 方法 × (15×40 + 12×50) = 3,600`，上限 **`≤ 6,000`** 次（含必要重试）；
  - 评测期独立裁判（纯 CPU 节点异步）：PRELUDE 模拟用户 Edit Cost & DeepSeek `Pref. Acc` + HS2 447 题复合流 DeepSeek Pointwise，全量缓存复用。

### 4.3 卫生门禁、M0b 验收与单卡治理红线（[AGENTS.md](../../AGENTS.md)）
1. **代码与测试前置全绿**：提交前必须通过 `python -B -m pref_sdpo.gpu_compliance`、全量 `pytest Pref-SDPO/tests -v --tb=short` 与启动脚本 `bash -n`。
2. **M0b 新代码指纹实卡验收**：由于本版本合入了自然 EOS 掩码（`resolve_include_eos`）与 `mirror` / `gkd_style` / `teacher_only_jsd` 新基线并更新了 `resident_engine.py`，大规模投产前须按 [Stage_M0b_gpu_guard/operations.md](../Stage_M0b_gpu_guard/operations.md) 对当前 `source_digest` 完成 `qwen2_hs2` 与 `qwen2_prelude` 实卡资源验收（或经用户书面授权豁免）。
3. **单卡高利用率硬约束（M0g）**：
   - 仅经 `pref_sdpo.gpu_submit.submit_job` 提交，严格携带 `PREF_SUBMIT_EXCLUDE=gpu04`；
   - 强制经 `pref_sdpo.resident_engine` 执行，锁定 `HS2 --num_slots 8`、`PRELUDE --num_slots 6`、`max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`、`wave_cap=(num_slots+1)//2`；
   - 严禁训练期常驻加载 `ArmoRM`、严禁常驻循环内高频调用 `torch.cuda.empty_cache()`；外部 API 裁判全在 CPU 节点与 `--eval_mode gen_only` 解耦运行；
   - 触发 Guard 安全暂停（退出码 `75`）后必须人工确认，严禁自动续投。

---

## 5. 具体执行方案与标准 CLI 参数（单卡 H100 80GB）

### 5.1 两步推进策略（对齐 `full_paper_experiment_plan.md` §五 P0.1）
- **Step 1（核心先行，约 `16–20` 卡时）**：先跑 Table 1 核心 4 组零提示（`base`, `teacher_sft`, `teacher_only_jsd`, `pref_sdpo`）+ 0 训练 `online_icl`（供 A5/A6），最快验证双数据集核心对比、自然 EOS 掩码效果与内化率信号；通过阶段核查后再放行 Step 2。
- **Step 2（补齐外部基线，约 `22–28` 卡时）**：补齐其余 4 组零提示外部基线（`online_dpo`, `gkd_style`, `grasp_rtv`, `mirror`），封齐 `Qwen2-7B` 完整主表，随后转入跨基座（`Qwen3-8B` / `Llama-3.1-8B-Instruct`）与 P0.3（A1 通用能力 + A5 Oracle 上界）。

### 5.2 各波次执行内容与标准参数模板（均经 `pref_sdpo.gpu_submit.submit_job` 提交）
1. **Wave 1 — 独立在线交互（产出可复用档案与师生轨迹）**
   - `HelpSteer2`（`--num_slots 8`）：`pref_sdpo`（Step 1，12 单元）→ `online_dpo,grasp_rtv`（Step 2，24 单元）；合计 `~7.0–8.5` 卡时
   - `PRELUDE`（`--num_slots 6`）：`pref_sdpo`（Step 1，27 单元）→ `online_dpo,grasp_rtv`（Step 2，54 单元）；合计 `~12.5–15.5` 卡时
   - 核心引擎参数（`resident_engine`）：
     ```bash
     python -B -m pref_sdpo.resident_engine \
       --backbone qwen2_7b \
       --datasets hs2_all \            # PRELUDE 替换为 prelude_all
       --methods pref_sdpo \           # Step 2 替换为 online_dpo,grasp_rtv
       --seeds 42,123,456 \
       --output_root outputs/pref_sdpo_main/m2_main/qwen2_7b \
       --num_slots 8 \                 # PRELUDE 替换为 6
       --protocol v4 --replay_mode historical_aligned \
       --teacher_support_weight 0.5 --task_kl_scope teacher_only \
       --eval_mode none --resume
     ```
2. **Wave 2 — 复用 Wave 1 `E` 档案与师生轨迹（0 额外模拟用户训练 API）**
   - `HelpSteer2`（`--num_slots 8`）：Step 1 `teacher_sft,teacher_only_jsd`（24 单元）→ Step 2 `gkd_style,mirror`（24 单元）；合计 `~6.0–7.5` 卡时
   - `PRELUDE`（`--num_slots 6`）：Step 1 `teacher_sft,teacher_only_jsd`（54 单元）→ Step 2 `gkd_style,mirror`（54 单元）；合计 `~12.0–14.5` 卡时
   - 核心引擎参数与 Wave 1 相同（`--methods teacher_sft,teacher_only_jsd` / `gkd_style,mirror`，`build_unit_specs()` 自动绑定 `reuse_profile_from` 到同根目录下 `pref_sdpo` 路径）。
3. **Wave 3 — 统一留出集评测、512 对照、测速与 CPU 独立裁判**
   - `HelpSteer2` 447 题全量生成（`256` 主测 + 0 重训 `512` 敏感性对照）+ `ArmoRM` + `--bench_latency`（含 `base` 与 0 训练 `online_icl`）→ `~3.5–4.5` 卡时
   - `PRELUDE` 留出集全量生成（`summ=256`, `email=384`）+ `--bench_latency`（含 `base` 与 0 训练 `online_icl`）→ `~2.0–2.5` 卡时
   - **CPU 异步评分（0 GPU）**：`PRELUDE` 模拟用户 Edit Cost & DeepSeek `Pref. Acc` + `HelpSteer2` 447 题 DeepSeek Pointwise 独立裁判；最后执行：
     ```bash
     python -B -m pref_sdpo.summarize_table1 \
       --root_dir outputs/pref_sdpo_main/m2_main \
       --out_dir outputs/pref_sdpo_main/m2_main/summary_qwen2_7b
     ```

---

## 6. 退出验收门槛（Go / No-Go Criteria）与止损策略

### 6.1 工程与数据完整性硬门禁（全项必须通过）
1. **离线合规与回归**：`pref_sdpo.gpu_compliance` 0 违规，`pytest Pref-SDPO/tests` 全量通过。
2. **训练完整性**：全部参数化单元精确完成既定轮数与优化步（`HelpSteer2` 50 轮 / 150 步；`prelude_summ` 40 轮 / 120 步；`prelude_email` 50 轮 / 150 步），`nan_count == 0`、`empty_response_count == 0`、`think_leak_count == 0`；Wave 2 全部单元 `external_api_calls == 0`；每 10 轮断点与终态 LoRA 权重 100% 落盘且 SHA-256 校验通过。
3. **评测与卫生门禁**：`HelpSteer2` 447 题与 `PRELUDE` 9 用户留出集 100% 完整覆盖（`complete_users == True`）；`hs2_concise` 全方法最小 EOS 停止率 `≥ 0.10`；`table1.tex` 仅含 8 组零提示方法，`online_icl` 准确分流至 §5 参照区块。
4. **单卡监管健康度**：全部 GPU 作业 `exit_code == 0`、无未确认 `CRITICAL` 事件，30 分钟滑动均值利用率与显存符合 M0g 约束。

### 6.2 阶段止损策略（Step 1 → Step 2 Gate）
- **Step 1 复核放行点**：完成核心 4 组零提示（`base`, `teacher_sft`, `teacher_only_jsd`, `pref_sdpo`）+ `online_icl` 后，先检查双数据集完整性与方向健康度——若 `pref_sdpo (E)` 在自然 EOS 修复后出现异常退化（如 `hs2_concise` EOS 塌缩 `< 0.10`、或 4Mean 明显劣于 `teacher_sft` / `teacher_only_jsd` 且超出正常种子方差、或 `PRELUDE` 出现大量截断/空回复），**立即止损暂停 Step 2**，定位原因后再决策，避免浪费 Step 2 的 22–28 卡时。
- **异常中断止损**：任何单作业触发 Guard 暂停（退出码 `75`）、节点故障或连续 API 异常率超 `5%` 时，按 [EXPERIMENT_RULES.md](../EXPERIMENT_RULES.md) 记录 `02_log.md` 并等待人工确认，严禁自动续投。
