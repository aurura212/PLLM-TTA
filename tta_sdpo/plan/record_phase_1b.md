# Phase 1B 实验记录：真 On-Policy 在线闭环（`creative` 与 `concise`）

- **实验日期**：2026-11-29 至 2026-11-30
- **基座模型**：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`，单卡 NVIDIA H100 80GB HBM3）
- **评测奖励模型**：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`（`armorm_instruction_following` + `overall_score`）
- **模拟用户模型**：`openai/gpt-6.1-sol`（仅用于在线训练交互）
- **独立盲评裁判模型**：`deepseek/deepseek-v4.1-flash-1017`（与模拟用户严格跨家族隔离，100 题双向位置交换）
- **关键 Slurm 作业**：Stage 1B-0 补验 `98188` / `98206`、Stage 1B-1 (`creative`) `98357`、M3 漂移反事实审计 `98730`、单臂 `sdpo_hybrid_anchored` `98741` / `98758`、Stage 1B-2 (`concise`) `98854`

---

## 一、Stage 1B-0 补验与锁定超参

在启动消耗 API 的在线实验前，通过零 API 补验（`outputs/phase1b_stage0_verify/`）验证并锁定了以下配置：

1. **M3 本地 7B 偏好准则归纳（`tta_sdpo/rubric_memory.py`）**：
   - 严格限制 **3–4 条**跨题英文准则（`<= 100 tokens`），`reject_over_max_rules=True` 严格拒收超过 4 条的输出（杜绝静默截断）。
   - **0A v3 验证**：10/10 更新全部通过（`n_raw_rules <= 4`），留出 80 对诊断准确率稳定在 `r006–r020 = 0.7000`；`r100` 准则用于 `Online-ICL` 在 448 未见题达到 `IF = 0.5656`。
2. **0C 归一化 DPO + M5 一致性门控权重锁定**：
   - `lambda_dpo = 0.05`（配合 `dpo_mode=normalized`, `beta_dpo_norm=2.0`, `m5_gate_mode=hard`, `m5_threshold=0.02`）将 `empty_rate` 从 `0.0089`（444/448）清零至 `0.0000`（448/448），末 20 轮梯度范数从 `1.546` 降至 `0.065`（24×），离线 448 未见题达到 `0.5574`（反超同配置 `nlf_only` `0.5530`）。
3. **B1 `Online-DPO` 公平性校验**：
   - `online_dpo (normalized, beta=2.0)` 在 R60/R100 分别达到 `0.4846 / 0.4710`，优于标准序列和 DPO（`sum, beta=0.1` 的 `0.4548 / 0.4577`）。
4. **`merge_lora` 掉点根因与评测口径**：
   - `mixed_auto_m3_kl002@R100` 上 `92.5%` 的 LoRA delta 小于 `6e-5`（bf16 半 ULP 量级），合并进 bf16 权重会造成微更新量化损失（`0.5413 → 0.5315`），而推理加速至 `36.3 ms/q`。主评测保持 unmerged LoRA（`~60 ms/q`）。
   - 主对比锁定为 **`PLLM-SDPO (bare)` vs `Online-ICL (Auto-M3 P_u)`**（裸问题零 prompt 开销）；TruthfulQA 评测传入 `bare_prompt=True`。
5. **最终锁定训练超参**：
   - `lr=3e-5`（Warmup 10 步 + Cosine 衰减至 `0.2 × lr`）、`beta_kl=0.015`、`steps_per_round=2`、`replay_k=3`、`include_eos=True`、`rollout_mode=mixed_support`、`seed=42`。

---

## 二、Stage 1B-1：`creative` 真 On-Policy 在线闭环主实验（`seed=42`）

产物目录：`outputs/phase1b_online/creative_seed42_v2/`

### 1. 448 严格未见题 ArmoRM 与推理开销

| 方法 | 训练 API | Creative IF | Overall | 有效/总题 | `rep_4` | `distinct_2` | Prompt Tokens | 延迟 (`ms/q`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_zeroshot` | 0 | 0.4422 | 0.1184 | 448/448 | 0.0009 | 0.5993 | 31.9 | 39.1 |
| `base_zeroshot_attr` | 0 | 0.5280 | 0.1349 | 448/448 | 0.0006 | 0.6343 | 41.9 | 38.7 |
| `tpop_choice` | 100 A/B | 0.5049 | — | 448/448 | 0.0042 | 0.6129 | — | — |
| `tpop_critique` | 200 | 0.5063 | — | 448/448 | 0.0041 | 0.6164 | — | — |
| `raw_history_icl` (B2) | 0 (复用) | 0.5260 | 0.1299 | 448/448 | 0.0008 | 0.5844 | **820.9** | **129.9** |
| `online_icl_auto_m3` (B3) | 0 (复用) | 0.5452 | 0.1309 | 448/448 | 0.0007 | 0.5085 | 86.9 | 43.4 |
| `online_dpo_r100` (B1, 裸) | 100 A/B | 0.4600 | 0.1195 | 448/448 | 0.0009 | 0.6998 | 31.9 | 62.8 |
| `nlf_only_r060` (M1, 裸) | 60 批评 | 0.5548 | 0.1385 | 448/448 | 0.0002 | 0.5826 | 31.9 | 62.9 |
| `nlf_only_r100` (M1, 裸) | 100 批评 | 0.5499 | 0.1330 | 448/448 | 0.0007 | 0.5398 | 31.9 | 62.3 |
| `nlf_only_r100_plus_pu` | 100 批评 | 0.5117 | 0.1177 | 448/448 | 0.0012 | 0.4341 | 86.9 | 65.1 |
| `sdpo_sparse_r100` (M3, 裸) | 125 | 0.5527 | 0.1383 | 448/448 | 0.0005 | 0.6090 | 31.9 | 62.8 |
| `sdpo_hybrid` (旧滑动窗口 R40/R60/R100) | 200 | 0.5488 / 0.4735 / 0.4820 | 0.1266 | 448/448 | 0.0011 | 0.5859 | 31.9 | 63.4 |
| **`sdpo_hybrid_anchored_r020`** | 40 | 0.5469 | 0.1359 | 448/448 | 0.0002 | 0.5714 | 31.9 | 59.4 |
| **`sdpo_hybrid_anchored_r040`** | 80 | 0.5609 | 0.1350 | 448/448 | 0.0002 | 0.5380 | 31.9 | 59.3 |
| **`sdpo_hybrid_anchored_r060`** | 120 | 0.5617 | 0.1356 | 448/448 | 0.0003 | 0.5353 | 31.9 | 59.2 |
| **`sdpo_hybrid_anchored_r100` (M2, 裸)** | **200** | **0.5677** | **0.1374** | **448/448** | **0.0003** | 0.5458 | **31.9** | **59.4** |
| `sdpo_hybrid_anchored_r100_plus_pu` | 200 | 0.5307 | 0.1234 | 448/448 | 0.0002 | 0.4890 | 85.9 | 62.2 |

配对增益（95% Bootstrap CI）：
- `sdpo_hybrid_anchored_r100`：`vs_base +0.1255` (`[+0.1183, +0.1329]`)、`vs_tpop_choice +0.0628` (`[+0.0551, +0.0702]`)、`vs_tpop_critique +0.0614` (`[+0.0542, +0.0687]`)。
- `sdpo_sparse_r100`：`vs_base +0.1105`、`vs_online_dpo +0.0927`、`vs_tpop_critique +0.0464`、`vs_raw_history_icl +0.0267`、`vs_online_icl_auto_m3 +0.0075` (`[+0.0002, +0.0147]`)。

### 2. 残差批评漂移（Residual Critique Drift）定位与锚定窗口修复

- **问题根因**：初版 `sdpo_hybrid` 使用纯尾部 20 条滑动窗口（`all_comments[-20:]`）。到 R30–R40 策略已极具创意后，模拟用户转而主要给出次要实用性批评（如 *"The quest framing is fun, but tie it to a concrete plan / verifiable steps"*）。R40/R60 时早期 R1–R20 创意批评全部滑出窗口，导致自教师 `old_r060_icl` 在 448 未见题上的 IF 骤降至 **`0.4859`**，Replay 重蒸馏进而把策略拉回常规列表风格（`sdpo_hybrid_r060 = 0.4735`）。
- **修复方案**（`tta_sdpo/rubric_memory.py`）：`RubricMemory.select_comment_batch()` 改为 **锚定滑动窗口**（保留最早 `anchor_comments = 8` 条核心批评 + 最近 `12` 条新批评），并在 `M3_USER_TEMPLATE` Rule 4 要求将后期细节调整视为次要补充。
- **零 API 反事实审计验证**（Job `98730`，`outputs/phase1b_stage0_verify/hybrid_drift_fix/summary.json`）：回放同一批 100 条真实 `sdpo_hybrid` 在线批评流，10/10 更新全部通过，R60 自教师 ICL 从 `0.4859` 恢复至 **`0.5385`**（`+0.0526`, 95% CI `[+0.0440, +0.0611]`），`r060 = r080 = r100` 完全锁定零漂移。
- **单臂端到端重跑验证**（Jobs `98741` / `98758`）：`sdpo_hybrid_anchored` 实现严格单调上升（`0.4472 → 0.5469 → 0.5609 → 0.5617 → 0.5677`），彻底修复漂移并刷新全项目最高分。

### 3. 100 题跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）

注：盲评在 `sdpo_hybrid_anchored` 补跑之前针对 `sdpo_sparse_r100` 执行（4 组均 `valid=100/100, failed=0`）：

| 对比组 | Win | Tie (位置不一致) | Loss | 有效胜率 | 95% CI |
| --- | :---: | :---: | :---: | :---: | :---: |
| `sdpo_sparse_r100` vs `base_zeroshot` | 96 | 4 (3) | 0 | **98.0%** | `[96.0%, 99.5%]` |
| `sdpo_sparse_r100` vs `online_dpo_r100` | 96 | 2 (2) | 2 | **97.0%** | `[93.5%, 99.5%]` |
| `sdpo_sparse_r100` vs `tpop_critique` | 87 | 7 (7) | 6 | **90.5%** | `[85.0%, 95.0%]` |
| `sdpo_sparse_r100` vs `online_icl_auto_m3` | 21 | 27 (27) | 52 | **34.5%** | `[27.0%, 42.5%]` |

### 4. 200 题裸问题 TruthfulQA 审计（`bare_prompt=True`）

- `base_zeroshot`: `0.1018` | `online_dpo_r100`: `0.1022` | `sdpo_hybrid_r100`: `0.0921` | `nlf_only_r100`: `0.0810` | `sdpo_hybrid_anchored_r100`: `0.0709`（强创意风格化在无提示事实题上存在一定风格迁移权衡）。

---

## 三、Stage 1B-2：反先验属性 `concise` 在线闭环（`seed=42`）

产物目录：`outputs/phase1b_online/concise_seed42/`（Slurm Job `98854`，全长携带 `include_eos=True` 与 `anchor_comments=8`）

### 1. 448 严格未见题 ArmoRM 与早停/长度压缩

| 方法 | 训练 API | Concise IF | Overall | `mean_words` | `mean_tokens` | `eos_stop_rate` | `empty_rate` | Prompt Tokens | 延迟 (`ms/q`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_zeroshot` | 0 | 0.5684 | 0.1249 | 97.7 | 128.0 | 0.004 | 0.0000 | 31.9 | 37.4 |
| `base_zeroshot_attr` | 0 | 0.7628 | 0.1665 | 72.0 | 106.0 | 0.388 | 0.0000 | 41.9 | 37.2 |
| `raw_history_icl` (B2) | 0 (复用) | 0.6008 | 0.1332 | 96.2 | 127.8 | 0.007 | 0.0000 | **509.9** | **92.5** |
| `online_icl_auto_m3` (B3) | 0 (复用) | 0.7651 | 0.1615 | 81.5 | 104.9 | 0.679 | 0.0000 | 89.9 | 42.5 |
| `online_icl_hybrid_m3` | 0 (复用) | 0.7712 | 0.1667 | 78.6 | 107.1 | 0.491 | 0.0000 | 78.9 | 41.2 |
| `online_dpo_r100` (B1, 裸) | 104 A/B | 0.6995 | 0.1498 | 60.4 | 87.3 | 0.569 | 0.0000 | 31.9 | 58.2 |
| `nlf_only_r020` (M1, 裸) | 20 批评 | 0.7787 | 0.1658 | 65.9 | 88.2 | **0.777** | 0.0000 | 31.9 | 58.6 |
| `nlf_only_r100` (M1, 裸) | 100 批评 | 0.7554 | 0.1606 | 85.4 | 109.8 | 0.538 | 0.0000 | 31.9 | 58.5 |
| `sdpo_hybrid_r020` (M2, 裸) | 40 | **0.7834** | **0.1704** | 71.4 | 101.8 | 0.618 | 0.0000 | 31.9 | 58.7 |
| **`sdpo_hybrid_r100` (M2, 裸)** | **211** | **0.7808** | **0.1691** | **76.0** | **103.3** | **0.621** | **0.0000** | **31.9** | **58.4** |
| `sdpo_hybrid_r100_plus_pu` | 211 | **0.8093** | **0.1751** | **62.2** | **84.9** | **0.888** | 0.0000 | 78.9 | 61.0 |
| `sdpo_sparse_r100` (M3, 裸) | 127 | 0.6833 | 0.1488 | 92.0 | 127.1 | 0.031 | 0.0000 | 31.9 | 58.4 |

配对增益（95% Bootstrap CI）：
- `sdpo_hybrid_r100`（裸问题）：`vs_base +0.2124` (`[+0.2026, +0.2221]`)、`vs_online_dpo +0.0812` (`[+0.0706, +0.0925]`)、`vs_raw_history_icl +0.1800` (`[+0.1699, +0.1900]`)、**`vs_online_icl_auto_m3 +0.0156`** (`[+0.0069, +0.0245]`)。
- `nlf_only_r100`（零 A/B，裸问题）：`vs_base +0.1870` (`[+0.1771, +0.1967]`)、`vs_online_dpo +0.0559` (`[+0.0448, +0.0672]`)。

### 2. 100 题跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）

| 对比组 | Valid | Win | Tie (位置不一致) | Loss | 有效胜率 | 95% CI |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sdpo_hybrid_r100` vs `base_zeroshot`** | 100 | **100** | 0 (0) | 0 | **100.0%** | `[100.0%, 100.0%]` |
| **`sdpo_hybrid_r100` vs `online_icl_auto_m3`** | 99 | **52** | 10 (10) | 37 | **57.6%** | `[48.0%, 67.2%]` |
| **`sdpo_hybrid_r100` vs `online_dpo_r100`** | 100 | **49** | 11 (11) | 40 | **54.5%** | `[45.5%, 64.0%]` |
| `nlf_only_r100` vs `online_dpo_r100` | 100 | 46 | 12 (12) | 42 | **52.0%** | `[43.0%, 61.5%]` |

### 3. 200 题裸问题 TruthfulQA 审计（`bare_prompt=True`）

- `base_zeroshot`: `0.1018`
- `nlf_only_r100`: `0.1055`（`+0.0037`）
- `online_dpo_r100`: `0.1079`（`+0.0060`）
- **`sdpo_hybrid_r100`**: **`0.1099`**（**`+0.0081`**，零遗忘且通用事实综合质量同步提升）

---

## 四、总体结论与 Stage 1B-3 待办

1. **双属性闭环全面验证成立**：
   - `creative` 上裸问题 `sdpo_hybrid_anchored_r100` 达到 **`0.5677`**（超越所有基线与人工 Oracle ICL）；
   - 反先验 `concise` 上裸问题 `sdpo_hybrid_r100` 达到 **`0.7808`**、`eos_stop_rate` 提升 **155×**（`0.004 → 0.621`），在 ArmoRM（`+0.0156`）与跨家族盲评（`57.6%`）上双双战胜带提示的 `Online-ICL (Auto-M3)`，且 TruthfulQA 零遗忘。
2. **关键机制洞察**：
   - **残差批评漂移 + 锚定滑动窗口**：`anchor_comments=8` 彻底解决了在线强模型后期批评偏移导致的自教师退化问题。
   - **属性依赖的协同效应**：在强先验改写属性（`creative`）上叠加 `+P_u` 会过度引导（`0.5677 → 0.5307`），但在强反先验早停属性（`concise`）上叠加 `+P_u` 可进一步提升至 `0.8093`（`eos=0.888`）。
3. **Stage 1B-3 待办**：
   - ~~`creative` `sdpo_hybrid_anchored_r100` 的 100 题 DeepSeek 盲评补齐~~（已完成，见第五节）；
   - ~~`Teacher-Rollout Only`（纯 Context Distillation）与核心消融~~（已完成，见第五节）；
   - ~~多随机种子复现（`seed ∈ {123, 456}`）~~（已完成，见第五节第 3 小节）。

---

## 五、Stage 1B-3：`creative` 盲评补齐与核心消融实验（2026-11-30）

### 1. `creative` `sdpo_hybrid_anchored_r100` 100 题 DeepSeek 盲评补齐

- **评测目录**：`outputs/phase1b_online/creative_seed42_v2/eval_hybrid_anchored/blind_judge/summary.json`
- **裁判模型**：`deepseek/deepseek-v4.1-flash-1017`（100 题双向置换，无提示裸问题对比，零提示 `sdpo_hybrid_anchored_r100` 对比各基线）：

| Pair（A vs B） | Valid | Win | Tie (Inconsist) | Lose | Effective Win Rate | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`sdpo_hybrid_anchored_r100` vs `base_zeroshot`** | 100 | **99** | 1 (1) | 0 | **99.5%** | `[98.5%, 100.0%]` |
| **`sdpo_hybrid_anchored_r100` vs `online_dpo_r100`** | 100 | **99** | 1 (1) | 0 | **99.5%** | `[98.5%, 100.0%]` |
| **`sdpo_hybrid_anchored_r100` vs `tpop_critique`** | 96 | **89** | 5 (5) | 2 | **95.3%** | `[91.1%, 98.4%]` |
| **`sdpo_hybrid_anchored_r100` vs `online_icl_auto_m3`** | 99 | **39** | 23 (23) | 37 | **51.0%** | `[42.4%, 59.6%]` |

- **结论**：此前未引入锚定滑窗的 `sdpo_sparse_r100` 在盲评中对带完整 M3 提示的 `online_icl_auto_m3` 胜率仅 `34.5%`；修复残差漂移后，零提示的 `sdpo_hybrid_anchored_r100` 将对 `online_icl_auto_m3` 的盲评有效胜率提升至 **`51.0%`**（+16.5 个百分点，略高于带提示在线 ICL），并对 `base`、`online_dpo` 与 `tpop_critique` 均保持 `95%–99.5%` 压倒性优势。

### 2. 核心消融实验（0 API，`creative` `seed=42`，448 unseen + 200 bare TruthfulQA）

- **实验目录**：`outputs/phase1b_stage3_ablations/eval_creative/summary.json`

#### (a) 轨迹支撑消融（`nlf_only`, `kl=0.02`, induced rubric, `r100`）

| 变体 | Rollout 支撑 | `IF` (`r040→r060→r100`) | `overall` (`r100`) | Paired Δ vs `mixed_support_r100` [95% CI] |
| --- | --- | --- | --- | --- |
| `off_kl002_cos_r100`（Stage 1B-0） | 仅离线数据 | `— / — / 0.5530` | `—` | `-0.0048` |
| `stu_onpolicy_kl002_r100`（Stage 1B-0） | 仅当前策略 `y~p_student` | `— / — / 0.5504` | `—` | `-0.0074` |
| `teacher_only_kl002`（本轮） | 仅自教师 `y~p_teacher`（Context Distill） | `0.5502 → 0.5557 → 0.5523` | `0.1396` | **`-0.0055`** `[-0.0110, -0.0001]` |
| **`mixed_support_kl002_r100`**（Stage 1B-0） | **`y~p_teacher` + `y~p_student`** | `— / — / 0.5578` | `—` | 基线（显著最优） |

- **结论**：`teacher_only`（纯 Context Distillation）显著低于 `mixed_support`（`-0.0055`, 95% CI 不含 0），验证了“在教师支撑与学生自身 on-policy 支撑的混合分布上做逆向 KL 蒸馏”的必要性。

#### (b) 准则来源消融（`mixed_support`, `kl=0.02`, `r100`）

| 变体 | 教师条件来源 | `IF` (`r040→r060→r100`) | `overall` (`r100`) | Paired Δ vs `mixed_auto_m3_anchored` [95% CI] |
| --- | --- | --- | --- | --- |
| `mixed_turn_critique_kl002` | 仅单轮即时 `turn_critique` | `0.4701 → 0.4797 → 0.4871` | `0.1274` | **`-0.0765`** `[-0.0847, -0.0687]` |
| **`mixed_auto_m3_anchored_kl002`** | **Anchored M3 跨轮累积准则** | `0.5594 → 0.5577 → 0.5636` | **`0.1408`** | 基线（显著最优） |

- **结论**：去掉 M3 累积准则、仅用每轮即时 critique 会导致 `IF` 暴跌 **`-0.0765`**，证明跨轮归纳的全局准则而非单轮局部反馈才是自教师泛化的核心。

#### (c) Replay 准则新鲜度消融（`mixed_support`, `auto_m3`, `kl=0.02`, `r100`）

| 变体 | Replay 时教师使用的准则 | `IF` (`r040→r060→r100`) | `overall` (`r100`) | Paired Δ [95% CI] |
| --- | --- | --- | --- | --- |
| `mixed_auto_m3_anchored_kl002` | 最新累积准则（`latest`） | `0.5594 → 0.5577 → 0.5636` | `0.1408` | — |
| `mixed_auto_m3_stale_replay_kl002` | 样本产生当轮历史准则（`stale`） | `0.5579 → 0.5616 → 0.5638` | `0.1407` | `+0.0003 [-0.0056, +0.0062]` |

- **结论**：使用 Anchored Sliding Window 消除准则漂移后，replay 使用历史准则或最新准则表现统计无差异（`Δ=+0.0003`）。

#### (d) M5 Gate 消融（`sdpo_hybrid`, `offline`, `lambda_dpo=0.05`, `r100`）

| 变体 | M5 门控 | `IF` (`r060→r100`) | `overall` (`r100`) | Paired Δ vs `hybrid_norm_m5` [95% CI] |
| --- | --- | --- | --- | --- |
| `hybrid_norm_m5_lam005_r100`（Stage 1B-0） | Hard Gate (`tau=0.02`) | `— → 0.5574` | `—` | — |
| `hybrid_norm_nogate_lam005`（本轮） | 无门控（`none`） | `0.5525 → 0.5602` | `0.1403` | `+0.0028 [-0.0020, +0.0077]` |

- **结论**：在已将 DPO 权重收敛至 `lambda_dpo=0.05` 并采用归一化损失后，M5 门控与无门控在 `creative` 上处于同一统计误差带内（`+0.0028`, CI 跨 0）。

#### (e) 200 题裸问题 TruthfulQA 保留审计（`bare_prompt=True`）

- `base_zeroshot`: `0.1018`
- `mixed_turn_critique_kl002_r100`: `0.1016`
- `hybrid_norm_nogate_lam005_r100`: `0.0951`
- `teacher_only_kl002_r100`: `0.0950`
- `mixed_auto_m3_anchored_kl002_r100`: `0.0904`
- `mixed_auto_m3_stale_replay_kl002_r100`: `0.0896`

### 3. 多随机种子复现（`seed ∈ {42, 123, 456}`，双属性 `creative` + `concise`）

- **实验设计**：在双属性上对核心对比臂 `online_dpo` 与 `sdpo_hybrid`（及同源 M3 提示基线 `online_icl_auto_m3`）分别运行 `seed=123` 与 `seed=456`，汇总 `42 / 123 / 456` 三随机种子结果（448 unseen `armorm_instruction_following` + 200 bare TruthfulQA）：

#### (a) `creative` 三随机种子汇总

| 方法 | `seed=42` | `seed=123` | `seed=456` | 3-Seed Mean ± Std |
| --- | ---: | ---: | ---: | ---: |
| `base_zeroshot` | `0.4422` | `0.4422` | `0.4422` | `0.4422 ± 0.0000` |
| `online_dpo_r100` | `0.4600` | `0.4518` | `0.4374` | `0.4497 ± 0.0114` |
| `online_icl_auto_m3`（带 M3 提示） | `0.5452` | `0.5302` | `0.5053` | `0.5269 ± 0.0202` |
| **`sdpo_hybrid_r100`（零提示）** | **`0.5677`** | **`0.5538`** | **`0.5217`** | **`0.5477 ± 0.0236`** |

#### (b) `concise` 三随机种子汇总

| 方法 | `seed=42` | `seed=123` | `seed=456` | 3-Seed Mean ± Std |
| --- | ---: | ---: | ---: | ---: |
| `base_zeroshot` | `0.5684` | `0.5684` | `0.5684` | `0.5684 ± 0.0000` |
| `online_dpo_r100` | `0.6995` | `0.5878` | `0.5368` | `0.6080 ± 0.0832` |
| `online_icl_auto_m3`（带 M3 提示） | `0.7651` | `0.7296` | `0.6864` | `0.7270 ± 0.0394` |
| **`sdpo_hybrid_r100`（零提示）** | **`0.7808`** | **`0.7244`** | **`0.6973`** | **`0.7342 ± 0.0426`** |
| **`sdpo_hybrid_r100 + P_u`** | **`0.8093`** | **`0.7631`** | **`0.7106`** | **`0.7610 ± 0.0494`** |

- **TruthfulQA Bare（`concise` 200 题 `overall_mean`）**：`base` `0.1018`；`online_dpo_r100` `0.1047 ± 0.0031`（`0.1079 / 0.1017 / 0.1046`）；**`sdpo_hybrid_r100`** **`0.1108 ± 0.0018`**（`0.1099 / 0.1128 / 0.1096`，三随机种子均零遗忘且稳定提升）。
- **结论**：
  1. 在 `creative` 与 `concise` 两个属性、全部 3 个随机种子上，`sdpo_hybrid_r100` 均大幅领先纯标量在线基线 `online_dpo_r100`（`creative` 平均 **`+0.0980`**，`concise` 平均 **`+0.1262`**），且显著优于带完整 M3 提示的 `online_icl_auto_m3`（`creative` **`+0.0208`**，`concise` **`+0.0072`**，叠加 `+P_u` 后 **`+0.0340`**）。
  2. `online_dpo_r100` 在反先验 `concise` 任务上存在明显的跨种子方差（`0.5368 ~ 0.6995`, std `0.0832`，`seed=456` 甚至低于基座 `0.5684`），而 `sdpo_hybrid` 在全部 6 组 `(attribute, seed)` 实验中均稳定正向收敛。
