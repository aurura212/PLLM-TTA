# Stage M2a：双数据集 Baseline 与 `Pref-SDPO (E)` 正式主表指令（终审修订版）

2026-12-25 终审锁定版 · 对应全论文计划 Phase P0 · 主基座 `Qwen2-7B-Instruct`（冻结配置零调参复用到 `Qwen3-8B` / `Llama-3.1-8B-Instruct`）

> **跨文档一致性声明**：本指令严格对齐终审修订后的 [technical_design.md](../../plan/technical_design.md)、[main_table_experiment_plan.md](../../plan/main_table_experiment_plan.md) 与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)。所有对比组统一采用修复版自然 EOS 掩码（`resolve_include_eos()`）、**跨 seed 固定的 PRELUDE 留出测试集**、以及**独立根目录 `outputs/pref_sdpo_main/m2_main/{backbone}/`**；**正式留出测试集严格仅用于冻结确认，严禁参与任何基于性能的筛选或止损决策**。

---

## 1. 实验目标（Objective）与冻结的 `Pref-SDPO (E)` 配置

在主基座 `Qwen2-7B-Instruct` 上完成双数据集（`HelpSteer2` 4 流 × 447 题 + `PRELUDE` 9 用户固定留出集）的正式 3-seed 主表训练与评测，交付：
1. **Table 1（严格 5 组零提示方法 × 7 指标）**：`Base`、`Teacher-SFT`†、`GRASP-RTV`（独立在线）、`MIRROR`（**独立在线学生轨迹版**）、`Pref-SDPO (E)`（独立在线）；
2. **Table 3（0 训练显式 vs 参数化 2×2 内化对照）**：同步评测 `Online-ICL`（`π_0(·|x, P_u*)`）、**`Pref-SDPO (E) + Profile`**（`π_u(·|x, P_u*)`）及真值偏好参照 `Oracle-ICL`；
3. **附录单基座标量偏好参照**：`Online-DPO`（仅在 `Qwen2-7B` 跑一次供附录参照，不占三基座主表；`Teacher-Only JSD` 归入 `Stage A1` 消融；`GKD-style` 从正式矩阵取消）。

```yaml
method: Pref-SDPO
version: E
status: frozen_for_evaluation
protocol_and_replay:
  protocol: v4                          # 锁定 v4，确保 Teacher-SFT 与下游 A1 精确复用 interactions.jsonl / replay_audit.jsonl
  replay_mode: historical_aligned       # 严格按历史采样版本对齐回放与监督
memory_and_compiler:
  memory_backend: evidence_dual_store   # M0 锁定，0 外部 API
  evidence_guard: false                 # M1a 否决
  strict_semantics: false               # M1a 否决
  smooth_gates: false                   # M1a 否决
  consolidation_freeze_window: true     # 50 轮任务 R40 后冻结重编译
preference_distillation:
  teacher_support_weight: 0.5           # 50% Teacher JSD + 50% Cached Student JSD
  jsd_scale: 2.0
  weighting: uniform                    # M1a 否决 disagreement
  topk: 100
  confidence_weighting: true            # w(P_u*) ∈ [0.20, 1.0]
task_regularization:
  task_kl_scope: teacher_only           # M1c 锁定
  beta_kl: 0.015
  beta_anc: 0.03                        # UltraFeedback_ultrachat.json 锚定池
online_protocol:
  progressive_training: false           # M1e 否决
  additional_dynamic_resampling: false  # M1d 否决；直接缓存交互期学生回答供回放复用
  natural_eos_mask: true                # resolve_include_eos() 全组统一生效
  extra_save_rounds: [5, 25]            # 除每 10 轮外额外保存 R5/R25 断点供 E2 曲线与 PRELUDE 阶段对比
  independent_anchor_rng: true          # Anchor 采样使用独立 anchor_rng，避免 w/o Anchor 偏移回放序列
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
    helpsteer2: 256                     # 主训练与主评测 256；评测期 0 重训用 --eval_tag budget_512 增补 512 对照
    prelude_summ: 256
    prelude_email: 384                  # 保留 384（与 M0g 压测一致，防止邮件落款截断）
  deployment_merge: merge_lora_fp32     # 零偏好提示单次前向部署
```

---

## 2. 对比方法清单、公平性分组与论文落位

| 组别 | `method` 标识 | 论文落位 | 在线交互协议 | 核心机制与对照意义 |
|---|---|---|---|---|
| 零训练下界 | `base` | **Table 1** | 无训练 | 冻结基座零样本生成（同时充当 R0 起点） |
| 受控监督模仿 | `teacher_sft`† | **Table 1** | 复用 `E` 教师示范 | 给定相同编译教师，验证直接 CE SFT 是否足够（隔离软分布蒸馏增益） |
| 记忆驱动 SOTA | `grasp_rtv` | **Table 1** | **独立在线交互** | 开环总结记忆 + 本地冻结裁判 RTV 过滤 + 自身学生轨迹 Forward-KL + Anchor KL |
| 自蒸馏 SOTA | `mirror` | **Table 1** | **独立在线交互** | 适配在线任务的官方 `MIRROR` 主表设定（Appendix A.4 / Table 12）：**冻结初始基座教师 $\pi_{\theta_0}(\cdot \mid c_T)$** + **自身策略在线学生轨迹**纯 JSD（`PRELUDE` 用真实编辑 `pos_text` 作参考解；`HS2` 用本地冻结基座经**中性无偏 `MIRROR_REVISION_USER_TEMPLATE`** 按批评修订生成参考解；如实标注为适配在线任务版）+ 统一外层 Anchor KL |
| **本文方法** | **`pref_sdpo` (`E`)** | **Table 1** | **独立在线交互** | `Evidence-Backed Dual-Store` + 闭环三维可教性编译 + `50/50` 混合 JSD + `Teacher-only` KL + Anchor KL + `Confidence` + `merge_lora_fp32` |
| 特权显式参照 | `online_icl` | **Table 3 (2×2)** | 复用 `E` 终态档案 | 0 训练推理带 $P_u^*$（$\pi_0(\cdot \mid x, P_u^*)$） |
| 混合互补参照 | `pref_sdpo_plus_profile` | **Table 3 (2×2)** | 复用 `E` 权重 + 档案 | 0 新训练：在 `E` 合并权重推理时同时注入 $P_u^*$（$\pi_u(\cdot \mid x, P_u^*)$），检验参数与文本记忆互补性 |
| 标量偏好对照 | `online_dpo` | **附录 (仅 Qwen2)** | 独立在线 A/B 选择 | 每轮 2 条回答 + A/B 选择（0 批评）+ 长度归一化 DPO (`β=2.0`) + Anchor KL（仅主基座跑 1 组） |

---

## 3. 双数据集、评测隔离边界与独立产物契约

### 3.1 双数据集精确协议（固定正式留出集 + 严格零重叠）
| 维度 | `HelpSteer2`（模拟显式批评流） | `PRELUDE`（模拟隐式编辑流） |
|---|---|---|
| 流 / 用户 | `hs2_creative`, `hs2_concise`, `hs2_creative_concise`, `hs2_formal_concise`（4 流） | `prelude_summ`（5 用户）+ `prelude_email`（4 用户）= **9 用户** |
| 在线训练轮数 | 每流每 seed **50 轮**（从 8,669 题训练池独立抽样） | `summ`：**40 轮/用户**；`email`：**50 轮/用户**（从每用户固定测试集外的 110/100 篇中按 seed 随机抽样与打乱） |
| 正式留出测试集 | `helpsteer2_val_queries.json`（**固定 447 题**，0 重叠） | **固定留出测试集（`test_seed=0` 预先切分）**：`summ` 40 篇/用户（200 题）、`email` 50 份/用户（200 题），**3 seeds 共享完全一致的测试集** |
| 随机种子与统计检验 | `seed ∈ {42, 123, 456}`，汇报 `Mean ± Std`、逐 seed 差值、**447 题聚类配对 Bootstrap（同题先聚合 2 流×3 seed，严禁 894 展开）+ 固定 Table 1 族 Holm 校正** | `seed ∈ {42, 123, 456}`，汇报 `Mean ± Std`、逐 seed 差值、**用户→文档两级分层配对 Bootstrap + 逐用户文档 CI + 固定 Table 1 族 Holm 校正** |
| 预先锁定主指标 | 复合流双主指标：**`2D ArmoRM IF` + `2D JSR (DeepSeek)`**；单维报 `Crea.` / `Conc.`；`Quality` 进 Table 2a/4 | 首要指标：**留出归一化 Levenshtein `Edit Cost` ($\downarrow$)**；辅报独立裁判 `Pref. Acc` ($\uparrow$) |
| 长度预算与隔离目录 | 主训练与主评测 **`256`**；0 重训经 `--eval_tag budget_512` 写入独立子目录 `eval_512/` 补 `512` 对照 | **`prelude_summ`: `256`**；**`prelude_email`: `384`** |
| M0g 并发槽位 | **`--num_slots 8`** | **`--num_slots 6`** |

### 3.2 评测隔离边界（诚实表述）
- **模拟用户**（`openai/gpt-6.1-sol`）与 **独立 LLM 裁判**（`deepseek/deepseek-v4.1-flash-1017` Pointwise，消除 A/B 顺序/位置偏置，$\kappa = 0.9646$）对全部 3 个基座（2 个家族：Qwen 与 Llama）严格跨家族隔离；
- **`ArmoRM-Llama3-8B-v0.1`** 对 Qwen2/Qwen3 跨家族、对 Llama-3.1 同属 Llama 家族，因此在 Llama-3.1 上以 DeepSeek `2D JSR` 与双盲人工评测交叉核验。

### 3.3 独立输出根目录与下游复用契约
- **独立根目录**：`PLLM-TTA/outputs/pref_sdpo_main/m2_main/{backbone}/{dataset}/{method}/seed_{s}/`（`PRELUDE` 下分 `users/{user_id}/`；不动旧 `outputs/pref_sdpo_main/qwen2_7b/`）。
- **必须保留的产物**（零重训直供下游 Stage A1 与 Stage A2）：
  1. **中间断点**（`R5, R10, R20, R25, R30, R40, R50`）：直供 E2 冷启动与 PRELUDE 阶段性留出集曲线；
  2. **终态 LoRA 权重**：直供 Table 3（`Pref-SDPO + Profile`）、E1（`GSM8K` / `TruthfulQA-RM`）、E4（4 类固定前缀 KL）、E8（4×4 用户交叉评测热力图）；
  3. **Wave 1 `Pref-SDPO (E)` 完整交互与回放审计（`interactions.jsonl`, `compile_history.jsonl`, `replay_audit.jsonl`）**：直供 `Teacher-SFT`† 与 `Stage A1` 参数内化消融 & `w/o Anchor KL`（0 额外模拟用户 API）；
  4. **独立统一效率基准日志（每基座 1 次 200 题对比 `Base / Merged / Unmerged / Online-ICL`，真实 `max_new_tokens=1` TTFT + 完整生成，避免逐单元重复测速）与独立在线方法真实 `PRELUDE` 编辑日志**。

---

## 4. 前置依赖、精确单元核算、磁盘/算力/API 预算与单卡治理

### 4.1 精确单元数与磁盘配额核查（已修正旧版 219 笔误）
- **核心 Table 1 参数训练单元（`Qwen2-7B`）**：`4 方法 (pref_sdpo, teacher_sft, grasp_rtv, mirror) × (HS2 12 + PRELUDE 27 = 39) = 156` 训练单元；
- **附录单基座 `Online-DPO`**：`1 × 39 = 39` 训练单元（合计 `195` 训练单元，较原 8 方法 `273` 单元缩减 **28.6%**；三基座主表合计 `468` 单元，较原 `819` 单元缩减 **42.9%**）；
- **2026-12-25 实测磁盘**：`/data/zhujiajun = 47G / 300G`（`/data` 可用 `455G`）；`/data2/zhujiajun = 780G / 3TB`（`/data2` 可用 `66T`）。
- **本阶段预估新增磁盘**：156 核心单元（含 `R5/R10..R50` 断点与评测生成）约 `~55–75 GB` + 附录 `Online-DPO` 39 单元约 `~12–18 GB` ≈ **`~67–93 GB`**（安全余量 > 20×）。

### 4.2 算力与外部 API 预算硬上限（主基座 `Qwen2-7B`）
- **H100 卡时总硬上限**：核心 Table 1 + Table 3（156 训练单元 + 评测/测速/512 对照）预估 **`~33–43 h`**（硬上限 `48 h`）；附录 `Online-DPO`（39 单元）预估 **`~7–9 h`**（硬上限 `11 h`）。
- **外部模拟用户 API 预算上限**（均走内容哈希缓存）：
  - 核心 3 组独立在线方法（`pref_sdpo`, `grasp_rtv`, `mirror`）：HS2 `3 × 12 × 50 = 1,800` + PRELUDE `3 × (15×40 + 12×50) = 3,600` = `5,400` 次（含重试上限 `≤ 6,000` 次）；
  - 附录 `Online-DPO`（独立 A/B 选择）：HS2 `600` + PRELUDE `1,200` = `1,800` 次（上限 `≤ 2,000` 次）；
  - `Teacher-SFT`†：严格 **`0` 次**模拟用户训练 API。

### 4.3 单卡治理与 M0b 验收约束（[AGENTS.md](../../AGENTS.md)）
1. 提交前必须全通 `python -B -m pref_sdpo.gpu_compliance`、`pytest Pref-SDPO/tests -v --tb=short` 与脚本 `bash -n`；
2. 对本版 P0 修订后的新代码指纹（固定 PRELUDE 测试集、独立在线 `MIRROR`、`R5` 断点、`--eval_tag`），按 [Stage_M0b_gpu_guard/operations.md](../Stage_M0b_gpu_guard/operations.md) 完成实卡验收签发（或经用户书面授权例外）后投产；
3. 强制走 `pref_sdpo.gpu_submit.submit_job`（携带 `PREF_SUBMIT_EXCLUDE=gpu04`）与 `pref_sdpo.resident_engine`（`HS2 --num_slots 8`、`PRELUDE --num_slots 6`、`3072/8` 微批、2-wave API 重叠、严禁训练期常驻 `ArmoRM` 与循环内高频 `empty_cache()`、退出码 `75` 禁止自动续投）。

---

## 5. 具体执行波次与标准 CLI 参数模板

1. **Wave 1 — 核心独立在线交互（`pref_sdpo`, `grasp_rtv`, `mirror`）**
   - `HelpSteer2`（`--num_slots 8`，36 单元，约 `7.0–9.0 h`）+ `PRELUDE`（`--num_slots 6`，81 单元，约 `13.5–17.0 h`）：
     ```bash
     python -B -m pref_sdpo.resident_engine \
       --backbone qwen2_7b \
       --datasets hs2_all \            # PRELUDE 替换为 prelude_all
       --methods pref_sdpo,grasp_rtv,mirror \
       --seeds 42,123,456 \
       --output_root outputs/pref_sdpo_main/m2_main/qwen2_7b \
       --num_slots 8 \                 # PRELUDE 替换为 6
       --protocol v4 --replay_mode historical_aligned \
       --teacher_support_weight 0.5 --task_kl_scope teacher_only \
       --eval_mode none --resume
     ```
2. **Wave 2 — 受控教师模仿对照（`teacher_sft`†，0 训练 API）+ 可选附录 `online_dpo`**
   - `teacher_sft`†：`HelpSteer2`（12 单元，约 `1.5–2.0 h`）+ `PRELUDE`（27 单元，约 `3.0–4.0 h`），`build_unit_specs()` 自动绑定 `reuse_profile_from` 到同根目录 `pref_sdpo`；
   - 附录 `online_dpo`（单独批次，39 单元，约 `7–9 h`）。
3. **Wave 3 — 统一留出评测、Table 3 推理、`512` 独立目录对照、独立效率基准与 CPU 裁判合入**
   - `HelpSteer2` 447 题主测（`256`）+ `--eval_tag budget_512 --max_new_tokens 512` 对照 + Table 3 推理（`base`, `online_icl`, `pref_sdpo --with_profile --eval_tag with_profile`）+ `ArmoRM`（约 `3.0–4.0 h`）；
   - `PRELUDE` 固定留出集生成（`summ=256`, `email=384`）+ Table 3 推理（约 `1.8–2.5 h`）；
   - **独立效率基准任务（每基座仅跑 1 次，约 `~0.5 h`）**：固定 200 条代表请求对比 `Base / Merged LoRA / Unmerged LoRA / Online-ICL`，真实测 `max_new_tokens=1` TTFT 与完整生成吞吐量，其余主表方法直接复用正常评测日志 token 统计；
   - **CPU 异步评分与逐题合入（0 GPU）**：`PRELUDE` Edit Cost & DeepSeek `Pref. Acc` + `HelpSteer2` 447 题 DeepSeek Pointwise，随后调用 `python -B -m pref_sdpo.eval_main --run_dir <dir> --merge_pointwise <pointwise.jsonl>` 将逐题 `jsr_ge4 / quality` 写入 `eval_item_scores.jsonl` 与 `eval_summary.json`；
   - 最后执行汇总（严格按 447 题聚类 / PRELUDE 两级分层 Bootstrap + 固定 Table 1 族 Holm 校正，缺少逐题分时禁止输出显著性）：
     ```bash
     python -B -m pref_sdpo.summarize_table1 \
       --root_dir outputs/pref_sdpo_main/m2_main \
       --out_dir outputs/pref_sdpo_main/m2_main/summary_qwen2_7b
     ```

---

## 6. 退出验收门槛（Go / No-Go Criteria）与工程止损策略

> **正式测试集防泄漏铁律**：本节所有阶段放行与止损门禁**仅检验工程完整性、数值健康度与数据卫生**，**严禁根据正式留出测试集的偏好分数高低来筛选方法、修改超参或中途停跑其他基线**。

1. **离线合规与 P0 回归门禁**：`pref_sdpo.gpu_compliance` 0 违规；全量 `pytest Pref-SDPO/tests` 全绿（覆盖 PRELUDE 固定测试集、独立在线 `MIRROR`、`R5` 断点、`--eval_tag` 隔离、200 题 TTFT/吞吐量测速及问题级聚类 Bootstrap）。
2. **训练完整性硬门禁（尊重过滤型方法算法语义）**：
   - **在线交互轮数严格一致**：`HelpSteer2` 精确 `50` 轮、`prelude_summ` 精确 `40` 轮、`prelude_email` 精确 `50` 轮；每轮最大优化预算统一 `3` 步；
   - **实际优化步数与过滤审计**：`pref_sdpo`、`teacher_sft`、`mirror` 按既定监督完成全部有效步；对带显式过滤机制的 **`grasp_rtv`**，如实统计实际优化步数与 RTV 过滤率，跳过优化必须有可审计记录（如 `rtv_passed=False` 或冷启动无准则），**绝不将合法过滤判为失败**；
   - **数值与健康红线**：全方法严格 `nan_count == 0`、`empty_response_count == 0`、`think_leak_count == 0`、**禁止任何因数值异常导致的跳步**；`teacher_sft`† 严格 `external_api_calls == 0`；`R5`、`R25`、每 10 轮断点及终态 LoRA 权重 100% 落盘且 SHA-256 校验通过。
3. **评测完整性硬门禁**：`HelpSteer2` 447 题主测与 `eval_512/` 对照互不覆盖且 100% 落盘；`PRELUDE` 3 seeds 共享同一固定测试集且 `complete_users == True`；`hs2_concise` 全方法 EOS 停止率 `≥ 0.10`；`table1.tex` 精确包含 5 组零提示方法与 7 个结果列（含 `2D JSR`）。
4. **工程异常止损**：任何单作业触发 Guard 暂停（退出码 `75`）、出现非零 NaN / 空回复、或连续 API 异常率超 `5%` 时立即停止后续波次，在 `02_log.md` 定位根因并经人工确认后再恢复，严禁自动续投。
