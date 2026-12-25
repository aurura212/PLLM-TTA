# Stage M1 双数据集 Baseline 与 `Pref-SDPO (E)` 正式主表指令

2026-12-25 锁定草案 · 主基座 `Qwen2-7B-Instruct`（零调参复用到 `Llama-3.1-8B-Instruct` / `Qwen3-8B`） · **等待 Slurm `124905`（M1g）完成后按第 4 节卫生门禁启动**

> **算法冻结声明**：`Pref-SDPO (E)` 已在 M1b–M1f 完成消融定型并正式冻结。本阶段**停止局部超参搜索**，在 `HelpSteer2`（447 题正式留出集）与 `PRELUDE`（9 用户严格留出集）双数据集上统一运行全部 8 个 Baseline 与 `Pref-SDPO (E)`，其中正式纳入官方开源的 **[MIRROR](https://github.com/rabbitrose/MIRROR.git)**（已克隆至 `PLLM-TTA/external/MIRROR/`）。

---

## 1. 冻结的 `Pref-SDPO (E)` 配置

```yaml
method: Pref-SDPO
version: E
status: frozen_for_evaluation
preference_distillation:
  teacher_trajectory_weight: 0.5
  student_trajectory_weight: 0.5
  confidence_weighting: true
task_regularization:
  trajectory: teacher_only
  coefficient: 0.015
anchor_coefficient: 0.03
progressive_training: false
additional_dynamic_resampling: false
online_student_trajectory: cached_from_interaction_and_reused_in_replay
```

---

## 2. 对比方法清单（8 个 Baseline + `Pref-SDPO (E)` = 9 组）

| 组别 | `method` 标识 | 推理带档案 | 核心机制与与本文区分 | 在线数据来源 |
|---|---|:---:|---|---|
| 下界 | `base` | ✗ | 0 训练，裸问零样本生成 | 共享基座 |
| 显式参照 | `online_icl` | ✓ | 0 训练，推理时拼入与 `E` 一致的终态档案 $P_u^*$（用于计算 `Internalization Ratio`） | 复用 `E` 终态档案 |
| 标量偏好 | `online_dpo` | ✗ | 每轮 2 条学生回答 + A/B 选择（0 批评）+ 长度归一化 DPO (`β=2.0`) + KL 锚定 | 独立在线交互 |
| 监督模仿 | `teacher_sft` | ✗ | 复用与 `E` 同轮档案/教师回答 → 标准 CE SFT + KL 锚定 | 复用 `E` 在线记录 |
| 直接蒸馏 | `teacher_only_jsd` | ✗ | 仅教师轨迹 Top-K JSD + Teacher-only KL + Confidence（隔离学生轨迹 JSD 净贡献） | 复用 `E` 在线记录 |
| 通用学生蒸馏 | `gkd_style` | ✗ | 仅学生轨迹 Top-K JSD + 学生 KL（**无**教师 JSD、**无**置信度门控、**无**轨迹解耦） | 复用 `E` 在线记录 |
| 同领域 SOTA | `grasp_rtv` | ✗ | 开环总结记忆 + 本地冻结裁判 RTV 过滤 + 学生轨迹 Forward-KL + KL 锚定 | 独立在线交互 |
| 同领域 SOTA | **`mirror`** | ✗ | 对齐官方 `external/MIRROR/train/train_mirror.py` Eq. 3：自教师 $\mathrm{sg}[\pi_\theta](\cdot \mid c_T)$（**LoRA 启用、eval、no_grad**，含参考解 `MIRROR_REF_HEAD/HINT`）+ 学生轨迹纯广义 JSD ($\beta=0.5$)，无 SFT、无置信度门控、无任务 KL | 复用 `E` 在线记录（`PRELUDE` 用 `pos_text` 作参考解；`HS2` 用同轮 `teacher_rollouts[0]`） |
| 本文方法 | **`pref_sdpo`** (`E`) | **✗** | `50% Teacher JSD + 50% Student JSD` + `Teacher-only KL (0.015)` + `Anchor (0.03)` + `Confidence` | 独立在线交互（缓存学生回答供回放复用） |

> **关于 `HypReflect`**：因无官方开源代码且推理期依赖显式假设记忆（`MEMORY_PROMPT_METHODS`），不进入零提示参数主表；如需对照仅作为附录扩展并明确标注复现近似。

---

## 3. 双数据集与公平控制协议

| 维度 | `HelpSteer2`（显式批评流） | `PRELUDE`（隐式编辑流） |
|---|---|---|
| 流 / 用户 | `hs2_creative`, `hs2_concise`, `hs2_creative_concise`, `hs2_formal_concise` | `prelude_summ`（5 用户）+ `prelude_email`（4 用户）= 9 用户 |
| 在线训练轮数 | 每流每 seed **50 轮**（从 8,669 题训练池独立采样） | `summ`: 40 轮/用户；`email`: 50 轮/用户 |
| 正式留出测试集 | `helpsteer2_val_queries.json`（**447 题**，严格 0 重叠，仅跑一次） | `summ`: 40 篇/用户（200 题/seed）；`email`: 50 份/用户（200 题/seed） |
| 随机种子 | `{42, 123, 456}` | `{42, 123, 456}` |
| 主评测指标 | `ArmoRM instruction_following × 100` + `DeepSeek` Pointwise（0% 偏置）`quality/style/brevity/overall` & `JSR≥4 / JSR_{4,3}` + EOS/截断率 | 留出归一化 Levenshtein `Edit Cost` ($\downarrow$) + `DeepSeek Pref. Acc` ($\uparrow$) + 累计编辑成本 |
| M0g 并发槽位 | **`--num_slots 8`** | **`--num_slots 6`** |

**统一超参与工程约束**：
- 所有参数化方法统一 LoRA：`q/k/v/o/gate/up/down_proj`, `r=8, alpha=16.0, dropout=0.05`, `lr=5e-5`, `steps_per_round=3`, `replay_k=3`，`UltraFeedback_ultrachat.json` Anchor KL (`beta_anc=0.03`)，推理前统一 `merge_lora_fp32`。
- `mirror` 忠实保留官方目标函数（不强加任务 KL 与置信度门控），由外层训练引擎按统一公平规则控制 Anchor KL（可在报告中注明并视需要补 `mirror` 无 Anchor 消融对照）。
- 所有 GPU 作业经 `pref_sdpo.gpu_submit.submit_job` 提交，携带 `PREF_SUBMIT_EXCLUDE=gpu04`，严禁在常驻循环内高频 `empty_cache()`，外部裁判全在 CPU 节点异步运行。

---

## 4. 启动前卫生门禁（等待 Slurm `124905` 结束）

`124905`（M1g D2/D3）完成后，必须一次性拍板以下两项并写入本次运行清单，**所有 9 组严格统一**：

1. **统一 `max_new_tokens`**：依据 D3（`256 vs 512`，`1024` 截断子集抽样）决定正式主表默认预算；
2. **统一截断样本伪 EOS 掩码**：依据 D1/D2/D3 决定是否在正式主表统一修复 `batched_ops.py` 的 `include_eos` 掩码（若修复，则 9 组全部使用修复版代码，不混用历史 checkpoint）。

---

## 5. 执行波次与卡时预估（单基座 `Qwen2-7B-Instruct`）

1. **Wave 1（独立在线交互 + 产出可复用档案）**
   - `HelpSteer2`（`--num_slots 8`）：`pref_sdpo (E)`（12 单元）+ `online_dpo`（12 单元）+ `grasp_rtv`（12 单元）→ `~7.0–8.5` H100 卡时
   - `PRELUDE`（`--num_slots 6`）：`pref_sdpo (E)`（27 单元）+ `online_dpo`（27 单元）+ `grasp_rtv`（27 单元）→ `~12.5–15.5` H100 卡时
2. **Wave 2（复用 Wave 1 `E` 档案与师生轨迹，0 额外模拟用户训练 API）**
   - `HelpSteer2`（`--num_slots 8`）：`teacher_sft` + `teacher_only_jsd` + `gkd_style` + `mirror`（48 单元）→ `~6.0–7.5` H100 卡时
   - `PRELUDE`（`--num_slots 6`）：`teacher_sft` + `teacher_only_jsd` + `gkd_style` + `mirror`（108 单元）→ `~12.0–14.5` H100 卡时
3. **Wave 3（统一正式留出集评测 + 延迟/Token 测速 + CPU 独立裁判）**
   - `HelpSteer2` 447 题全量生成 + ArmoRM + `--bench_latency`（含 `base`、`online_icl`）→ `~3.0–3.5` H100 卡时
   - `PRELUDE` 留出集全量生成 + `--bench_latency`（含 `base`、`online_icl`）→ `~2.0–2.5` H100 卡时
   - CPU 异步 API 评分：`PRELUDE` Edit Cost / `Pref. Acc` + `HelpSteer2` 447 题 DeepSeek Pointwise 独立裁判。

> **建议启动策略**：两步提交优先出主表信号——先跑核心 5 组（`base`, `online_icl`, `teacher_sft`, `teacher_only_jsd`, `pref_sdpo`），再补外部基线（`mirror`, `gkd_style`, `online_dpo`, `grasp_rtv`）。
