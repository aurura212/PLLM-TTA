# Stage A1：双支柱系统消融实验指令（Table 2a + Table 2b）

2026-12-25 锁定草案 · 对应全论文计划 Phase P1.1 / P1.2 · 主基座 `Qwen2-7B-Instruct` · **前置依赖：`Stage_M2a_dual_dataset_baselines` Step 1 验收通过并封档后启动**

> **跨文档一致性声明**：本指令严格对齐 [technical_design.md](../../plan/technical_design.md)（`Pref-SDPO (E)` 冻结框架）、[full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)（第二部分 Table 2a/2b 与 Appendix Table A1）及 [EXPERIMENT_RULES.md](../EXPERIMENT_RULES.md)（先建目录锁定指令、独立输出隔离、三方跨家族隔离与零入侵铁律）。所有实验统一采用修复版自然 EOS 掩码口径（除专门消融组 `A2_8_no_eos_mask` 外），**绝不修改或覆写 `outputs/pref_sdpo_main/m2_main/` 下的主表产物**。

---

## 一、实验目标（Objective）与双支柱消融矩阵

在主基座 `Qwen2-7B-Instruct` 上，围绕 `Pref-SDPO (E)` 的两大核心支柱开展**严格单变量控制**的系统消融，在正式留出测试集上定量证明每一保留组件均带来真实净增益，并彻底补齐“支柱一（记忆与闭环编译器）收益是否真正传导至零提示学生权重”这一核心证据链：

- **Part A（Table 2a — 支柱二：在线自蒸馏与参数内化消融）**：
  严格复用 `Stage_M2a` Wave 1 产出的 `Pref-SDPO (E)` 同轮档案、师生轨迹与回放顺序（`protocol="v4"`, `replay_mode="historical_aligned"`, **0 额外模拟用户训练 API**），在 `HelpSteer2`（4 流 × 3 seeds × 447 正式留出题）上逐项剥离/替换蒸馏侧的 6 类设计要素。
- **Part B（Table 2b — 支柱一：去话题记忆与闭环编译器端到端消融）**：
  固定下游蒸馏为完全一致的冻结版 `Pref-SDPO (E)`，在 `HelpSteer2`（4 流 × 3 seeds）与 `PRELUDE-Summ`（5 用户 × 3 seeds，覆盖隐式编辑模态）上逐项剥离记忆后端与闭环三维可教性编译器组件；**每组同时评测编译自教师（`Online-ICL`）与零提示学生（`Pref-SDPO E`）**，完整量化“记忆编译增益 → 零提示参数内化”的端到端传导。
- **Part C（Appendix Table A1 — 简化合理性归档，0 GPU / 0 API）**：
  只读汇总已完成且归档的负向/冗余机制对照（M0 `anti_drift_m3_shift`、M1a `evidence_guard / disagreement / smooth_gates`、M1d `OnlineFresh / OnlineCached`、M1e `Progressive / Reverse`），作为“以证据驱动做减法”的附录支撑，不重复消耗算力。

### 1.1 Part A 精确实验臂（Table 2a：蒸馏侧，共 8 组新训 + 3 组复用 `M2a`）

| 消融维度 | 臂代号 (`arm`) | 相对 `Pref-SDPO (E)` 的唯一改动 | 数据源 / 训练 API | 重点验证指标 |
|---|---|---|---|---|
| **完整参照** | `E_full` *(复用 M2a)* | 无（`0.5/0.5 JSD`, `teacher_only KL=0.015`, `Anchor=0.03`, `Conf=True`, `Natural EOS=True`） | 只读复用 `m2_main` | 基准锚点 |
| **支撑配比** | `teacher_only_jsd` *(复用 M2a)* | $\lambda_{\text{stu}} = 0.0$（仅教师轨迹 JSD） | 只读复用 `m2_main` | 隔离学生轨迹净贡献 |
| **散度对照** | `teacher_sft` *(复用 M2a)* | 硬标签 CE SFT（教师轨迹） | 只读复用 `m2_main` | 隔离分布蒸馏 vs 硬标签 |
| **① 支撑配比** | **`A2_1_student_only_jsd`** | `teacher_support_weight = 0.0`（$\lambda_{\text{stu}} = 1.0$，纯学生 JSD + 教师 KL） | 复用 `M2a E` / **0 API** | 验证去掉教师支撑在 447 题与独立裁判下的 `brevity` / 截断 / `JSR` 退化 |
| **② KL 解耦** | **`A2_2_all_task_kl`** | `task_kl_scope = "all"`（恢复学生轨迹任务 KL，即 `D50`） | 复用 `M2a E` / **0 API** | 正式留出集复核学生 KL 的负效应 |
| **② KL 解耦** | **`A2_3_no_task_kl`** | `beta_kl = 0.0`（完全去除任务 KL，保留 Anchor KL） | 复用 `M2a E` / **0 API** | 验证 `K_T` 对教师轨迹过拟合与通用质量的稳定作用 |
| **③ 散度族** | **`A2_4_mixed_forward_kl`** | `distill_loss = "forward_kl"`（同 50/50 混合支撑换前向 KL） | 复用 `M2a E` / **0 API** | 对比 mode-covering 前向 KL 与有界对称 Top-K JSD |
| **③ 散度族** | **`A2_5_mixed_reverse_kl`** | `distill_loss = "reverse_kl"`（同 50/50 混合支撑换反向 KL） | 复用 `M2a E` / **0 API** | 对比 mode-seeking 反向 KL 在复合偏好上的掉维风险 |
| **④ 置信门控** | **`A2_6_no_confidence_gate`** | `use_confidence_weight = False`（$w(P_u^*) \equiv 1.0$） | 复用 `M2a E` / **0 API** | 验证编译门控加权对冷启动/噪声轮次的保护与方差收敛 |
| **⑤ 通用锚定** | **`A2_7_no_anchor_kl`** | `beta_anc = 0.0`（去除 `UltraFeedback` 通用锚定 KL） | 复用 `M2a E` / **0 API** | **联动 A1**：同时评测 `HelpSteer2` 447 题 + `GSM8K (200)` + `TruthfulQA` |
| **⑥ EOS 掩码** | **`A2_8_no_eos_mask`** | `natural_eos_mask = False`（截断序列强补伪 `<\|im_end\|>`） | 复用 `M2a E` / **0 API** | 因果量化 M1g 伪 EOS 修复对早停率与 `concise / 2D` 的净收益 |

### 1.2 Part B 精确实验臂（Table 2b：记忆与闭环编译器端到端消融，共 8 组新训 + 1 组复用 `M2a`）

> 所有 Part B 变体均使用完全一致的冻结版 `Pref-SDPO (E)` 下游蒸馏配置（`teacher_support_weight=0.5`, `task_kl_scope="teacher_only"`, `beta_kl=0.015`, `beta_anc=0.03`, `natural_eos_mask=True`），采用独立在线交互（模拟用户 `openai/gpt-6.1-sol`，启用共享内容哈希缓存），按 **B1（核心结构 4 组，双模态）→ B2（精细探针与冻结窗 4 组，HS2）** 两波推进。

| 波次 | 臂代号 (`arm`) | 相对 `Pref-SDPO (E)` 的唯一改动 | 数据集范围（3 seeds） | 重点验证指标（同步测 `Online-ICL` 与零提示 `Student`） |
|---|---|---|---|---|
| **参照** | `E_full` *(复用 M2a)* | 完整 `Evidence-Backed Dual-Store` + 闭环三维编译器 + R40 冻结窗 | `HS2 (4流)` + `PRELUDE-Summ (5用户)` | 基准锚点 |
| **B1** | **`A1_M1_legacy_dual_store`** | `memory_backend = "legacy_dual_store"`（去行为证据挂载与多轴精确归并） | `HS2 (12单元)` + `PRELUDE-Summ (15单元)` | 验证行为证据与多轴归并对 `formal_concise`、`concise EOS` 及 `Edit Cost` 的端到端传导 |
| **B1** | **`A1_M2_open_loop_memory`** | `memory_mode = "open_loop"`（用 `open_loop_summarize` 替代双层记忆与闭环编译器） | `HS2 (12单元)` + `PRELUDE-Summ (15单元)` | 验证“结构化巩固记忆 + 闭环编译”相对普通开环总结的总净收益与跨种子方差收窄 |
| **B1** | **`A1_C1_no_compiler`** | `compiler_mode = "greedy_k1"`（保留 `evidence_dual_store`，关闭 $K=4$、三维探针与重写，固定中性置信 `0.825`） | `HS2 (12单元)` + `PRELUDE-Summ (15单元)` | 隔离整个闭环可教性编译器在教师与学生两端的净增益 |
| **B1** | **`A1_C2_no_rewrite`** | `enable_rewrite = False`（保留 $K=4$ + 三维探针选优，关闭 1 轮诊断重写） | `HS2 (12单元)` + `PRELUDE-Summ (15单元)` | 隔离诊断驱动重写对 `teacher_eos_rate`、门控救活率及终态学生分的贡献 |
| **B2** | **`A1_C3a_no_m_adv`** | `enable_m_adv = False`（评分与门控移除成对优势 $\mathcal{M}_{\text{adv}}$） | `HS2 (12单元)` | 三维探针留一：验证成对轨迹优势对区分有效规则的作用 |
| **B2** | **`A1_C3b_no_m_ent`** | `enable_m_ent = False`（评分 `lambda_e=0` 且移除 `m_ent>0.45` 门控） | `HS2 (12单元)` | 三维探针留一：验证抑制高熵无关词位噪声梯度的作用 |
| **B2** | **`A1_C3c_no_m_ctrl`** | `enable_m_ctrl = False`（评分 `lambda_c=0` 且移除 $C_{\text{sem}}^{\min}$ 与 `eos_rate` 门控，置信映射用中性 `m_ctrl=0.5`） | `HS2 (12单元)` | 三维探针留一：验证木桶短板语义覆盖与早停控制探针防丢维/防截断的作用 |
| **B2** | **`A1_C4_no_freeze_window`** | `disable_freeze_window = True`（取消 R40 巩固冻结窗，允许编译至 R50） | `HS2 (12单元)` | 验证末期档案冻结窗对 R40→R50 参数内化收敛与 `Internalization Ratio` 的作用 |

---

## 二、前置依赖、环境边界与资源预算（Prerequisites & Constraints）

### 2.1 硬性前置依赖（按 `EXPERIMENT_RULES.md` §3.5）
1. **`Stage_M2a_dual_dataset_baselines` Step 1 必须先行完成并通过验收**：
   - `outputs/pref_sdpo_main/m2_main/qwen2_7b/{hs2_*,prelude_summ}/pref_sdpo/seed_{42,123,456}/` 的 `train_summary.json`、`interactions.jsonl`、`compile_history.jsonl`、`replay_audit.jsonl` 与正式评测 `eval_summary.json` 均完整落盘且通过 SHA-256 与完整性校验；
   - `Stage_M2a_dual_dataset_baselines/03_conclusion.md`（或至少经人工确认的 Step 1 验收记录）放行后，方可提交 Stage A1 生产作业。
2. **本地模型与数据集路径核查**：
   - 基座与本地辅助模型：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`、`/data/zhujiajun/LLM/Qwen3-Embedding-0.6B`、`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`；
   - 数据集：`data/helpsteer2/helpsteer2_{train,val}_queries.json`、`data/prelude/summarization_pool.jsonl`、`data/UltraFeedback_ultrachat.json`、`data/gsm8k_test_200.jsonl`、`data/UltraFeedback_truthful_qa.json`。

### 2.2 磁盘配额与预估增量核查
- **2026-12-25 基线实测**：`/data` 可用 `455G`（`/data/zhujiajun = 47G ≤ 300G`）；`/data2` 可用 `66T`（`/data2/zhujiajun = 780G ≤ 3TB`）。
- **Stage A1 预估新增体积**：
  - Part A：8 组 × 12 单元 = `96` 单元（仅保存终态 LoRA + R10–R50 断点或仅保留 R50 终态权重 + 评测生成，建议 Part A 仅保留终态 LoRA 与 `R50` 评测生成以节约磁盘，约 `~22–30 GB`）；
  - Part B：B1 `4 × (12 + 15) = 108` 单元 + B2 `4 × 12 = 48` 单元 = `156` 单元（约 `~40–55 GB`）；
  - **合计预估新增 `~65–85 GB`**（提交前仍须再次执行 `df -h /data /data2 && du -sh /data/zhujiajun /data2/zhujiajun` 复核并记录于 `02_log.md`）。

### 2.3 H100 卡时与外部 API 预算硬上限
| 波次 | 单元数 | H100 卡时预估 | H100 硬上限 | 训练期模拟用户 API 上限 | 评测期 CPU 裁判（异步缓存） |
|---|---:|---:|---:|---:|---|
| **Wave A**（Part A 8 组蒸馏消融） | 96 (`HS2`) | `12–15 h` | `18.0 h` | **`0` 次** | `HS2` 2D 复合流 447 题 DeepSeek Pointwise（`A2_1/A2_2/A2_4/A2_5/A2_8` 优先） |
| **Wave B1**（Part B 核心 4 组，双模态） | 108 (`48 HS2 + 60 Summ`) | `13–16 h` | `19.0 h` | `≤ 5,200` 次（含缓存命中实耗更低） | `PRELUDE-Summ` Edit Cost & Pref. Acc + `HS2` 2D Pointwise |
| **Wave B2**（Part B 精细 4 组，`HS2`） | 48 (`HS2`) | `6–8 h` | `10.0 h` | `≤ 2,600` 次 | `HS2` 2D Pointwise |
| **Wave C**（`512` 敏感性 + `A2_7` 通用能力 + 汇总） | 复用权重 | `2–3 h` | `4.0 h` | `0` 次 | `TruthfulQA` / `GSM8K` 自动评分 |
| **合计** | **252 单元** | **`33–42 h`** | **`51.0 h`** | **`≤ 7,800` 次** | 全走本地内容哈希缓存 |

### 2.4 单卡治理与合规硬约束（严格遵守 [AGENTS.md](../../AGENTS.md)）
- 全量 GPU 训练与生成统一经 `pref_sdpo.gpu_submit.submit_job` 提交并携带 `PREF_SUBMIT_EXCLUDE=gpu04`，强制复用 `pref_sdpo.resident_engine` + `batched_ops` + `batch_lora_adapters`；
- 严格凑满并发槽位：**`HelpSteer2` 固定 `--num_slots 8`、`PRELUDE-Summ` 固定 `--num_slots 6`**，`max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`、`wave_cap=(num_slots+1)//2`；
- 严禁训练期常驻 `ArmoRM`、严禁常驻循环内高频 `torch.cuda.empty_cache()`；外部 API 裁判全在 CPU 节点运行；
- 新增轻量消融开关后，须完成离线 `gpu_compliance`、全量 `pytest` 及对应新代码指纹的 M0b 实卡验收（或用户书面授权例外）再投产。

---

## 三、具体执行方案（Execution Plan）

### 3.1 启动前需补充的轻量消融开关与编排模块（严守零入侵与默认向后兼容）
全部改动严格限定于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`，**所有新增开关默认值 100% 保持现行冻结版 `Pref-SDPO (E)` 行为不变**：

1. **[batched_ops.py](../../pref_sdpo/batched_ops.py) 与 [resident_engine.py](../../pref_sdpo/resident_engine.py)**（支持 Part A）：
   - `UnitSpec` 与 `execute_batched_optimizer_step()` / `_compute_slot_loss_from_logits()` 新增 3 个默认向后兼容字段：
     - `distill_loss: str = "jsd"`（支持 `"jsd" | "forward_kl" | "reverse_kl"`，直接复用 `losses.py` 已有 `topk_forward_kl` / `topk_reverse_kl`）；
     - `use_confidence_weight: bool = True`（为 `False` 时强制 `confidence = 1.0`）；
     - `natural_eos_mask: bool = True`（为 `False` 时跳过截断掩码、强置 `include_eos = True`，仅用于 `A2_8_no_eos_mask` 因果对照）。
   - `resident_engine.py` 对 `pref_sdpo` 复用 `M2a` 轨迹时允许走 `reuse_profile_from + protocol="v4"`（与 M1b/M1c/M1e 同机制，精确锁定 `source_rows` 与 `replay_audit.jsonl`）。
2. **[compiler.py](../../pref_sdpo/compiler.py) 与 [resident_engine.py](../../pref_sdpo/resident_engine.py)**（支持 Part B）：
   - `DistillabilityCompiler` 新增默认开启的独立消融开关：`enable_probes: bool = True`、`enable_rewrite: bool = True`、`enable_m_adv: bool = True`、`enable_m_ent: bool = True`、`enable_m_ctrl: bool = True`；
   - `UnitSpec` 新增：`memory_mode: str = "structured"`（`"open_loop"` 时在 `pref_sdpo` 流程中改用 `open_loop_summarize` 替代 `Evidence-Backed Dual-Store` + `DistillabilityCompiler`）与 `disable_freeze_window: bool = False`（为 `True` 时取消 `_consolidation_freeze_round` 冻结）。
3. **新增专用消融编排与报告模块 [pref_sdpo/a1_ablation.py](../../pref_sdpo/a1_ablation.py)** 与 **CPU 单测 [tests/test_a1_ablation.py](../../tests/test_a1_ablation.py)**：
   - 统一实现 `audit`（核验 `M2a` 源产物完整性与 SHA-256）、`train`（按波次 `wave_a / wave_b1 / wave_b2` 组装 `UnitSpec` 并驱动 `resident_engine`）、`eval`（447 题 `256` 主测 + `512` 对照 + Part B 同步测 `Online-ICL` 自教师）、`report`（配对 3-seed `Mean ± Std`、Paired Bootstrap 95% CI、OLS 长度/截断控制、导出 `table2a.{json,md,tex}` 与 `table2b.{json,md,tex}`）；
   - 单测覆盖全部 16 组消融开关的精确隔离断言（见第四节离线门禁）。

### 3.2 统一输出根目录与隔离规范
- **本阶段独立输出根**：`PLLM-TTA/outputs/pref_sdpo_main/a1_ablations/qwen2_7b/`
  - Part A：`.../part_a_distill/{arm}/{dataset}/seed_{s}/`
  - Part B：`.../part_b_memory_compiler/{arm}/{dataset}/seed_{s}/`（`PRELUDE-Summ` 下分 `users/{user_id}/`；每臂同时产出 `eval_summary.json`（零提示学生）与 `eval_icl_summary.json`（同臂自教师 `Online-ICL`））
  - 汇总报告：`.../summary/table2a.{json,md,tex}`、`table2b.{json,md,tex}`、`a1_report.json`

### 3.3 分波次执行命令模板（均通过 `pref_sdpo.gpu_submit.submit_job` 提交）
1. **前置审计（CPU，0 GPU / 0 API）**：
   ```bash
   PYTHONPATH=Pref-SDPO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
     python -B -m pref_sdpo.a1_ablation audit \
       --m2a_root outputs/pref_sdpo_main/m2_main/qwen2_7b \
       --out_root outputs/pref_sdpo_main/a1_ablations/qwen2_7b
   ```
2. **Wave A（Part A 8 组蒸馏消融，HS2 `--num_slots 8`，0 训练 API）**：
   - 按 8 组 × 12 单元分批合批训练（每批 4 组 = 48 单元，约 `6–7.5 h/批`），每完成 1 批立即常驻评测 447 题 `256` 主测 + `ArmoRM`（与 M1e/M1f 同架构，保持 `85%–95%` 评测利用率）；
   - 对 `A2_7_no_anchor_kl` 与 `E_full` 同步执行 `GSM8K (200)` + `TruthfulQA` 通用能力对照（复用 Phase P0.3 通用能力评测入口）。
3. **Wave B1（Part B 核心 4 组：`M1, M2, C1, C2`）**：
   - `HelpSteer2`（`--num_slots 8`，48 单元，约 `5–6 h`）+ `PRELUDE-Summ`（`--num_slots 6`，60 单元，约 `8–10 h`）；
   - 评测期同步生成零提示 `Student` 与同臂 `Online-ICL`（`--eval_mode gen_only` / `ArmoRM`），外部裁判在 CPU 节点异步完成 `PRELUDE-Summ` Edit Cost / Pref. Acc 与 `HS2` 2D Pointwise。
4. **Wave B2（Part B 精细 4 组：`C3a, C3b, C3c, C4`，通过 B1 门禁后启动）**：
   - `HelpSteer2`（`--num_slots 8`，48 单元，约 `6–8 h`），同步评测零提示 `Student` 与同臂 `Online-ICL` 及编译器遥测统计（首过率、重写触发/救活率、`teacher_eos_rate`、`C_sem_min`）。
5. **Wave C（汇总封表，CPU 0 GPU）**：
   - 运行 `python -B -m pref_sdpo.a1_ablation report ...`，核验全部硬门禁后导出 `table2a.{json,md,tex}`、`table2b.{json,md,tex}` 及完整 `a1_report.json`。

---

## 四、退出验收门槛（Go / No-Go Criteria）与止损策略

### 4.1 离线工程与开关隔离门禁（开跑前必须 100% 通过）
1. `python -B -m pref_sdpo.gpu_compliance` 零违规；全量 `~/.conda/envs/verl/bin/pytest Pref-SDPO/tests -v --tb=short` 全部通过（含新增 `test_a1_ablation.py`）；所有启动脚本 `bash -n` 通过。
2. **开关精确隔离单测必须全通**：
   - `A2_3_no_task_kl` 全步 `weighted_kl_teacher == 0.0` 且 `loss_kl == 0.0`；
   - `A2_6_no_confidence_gate` 全步生效置信度严格为 `1.0`；
   - `A2_7_no_anchor_kl` 全步 `loss_anchor == 0.0`；
   - `A2_8_no_eos_mask` 在截断轨迹上 `response_ids[-1] == eos_token_id`，而默认 `E` 不含伪 EOS；
   - `A2_4` / `A2_5` 在相同 logits 下严格等于 `topk_forward_kl` / `topk_reverse_kl`；
   - `A1_C1_no_compiler` 仅生成 1 个贪婪候选、0 探针前向、0 重写；`A1_C2_no_rewrite` 100% 满足 `did_rewrite == False`；`A1_C3a/b/c` 精确屏蔽对应探针项与门控；`A1_C4` 在 R41–R50 仍正常响应 `ltm_dirty` 与里程碑触发编译。

### 4.2 训练与评测完整性硬门禁（每波次验收）
1. **精确步数与零异常**：`HelpSteer2` 全部单元精确 `50` 轮 / `150` 有效优化步（`582` 回放位）；`PRELUDE-Summ` 全部单元精确 `40` 轮 / `120` 有效优化步；全局 `nan_count == 0`、`empty_response_count == 0`、`think_leak_count == 0`。
2. **零额外 API 与源一致校验**：Wave A 全部 96 单元严格 `external_api_calls == 0`，且每条监督记录的 `query`、`active_rubric_hash`、`replay_audit.jsonl` 与 `M2a` 源目录精确一致。
3. **评测完备性**：全部 `HelpSteer2` 单元 447 题 100% 落盘，全部 `PRELUDE-Summ` 单元 5 用户 × 40 篇 100% 落盘（`complete_users == True`）；Part B 每臂均齐备 `Student` 与 `Online-ICL` 双评测结果及编译遥测日志。
4. **单卡监管健康度**：全部 GPU 作业 `exit_code == 0`、无未确认 `CRITICAL` 事件，30 分钟均值利用率与显存符合 M0g 红线。

### 4.3 分波次止损与诚实科学裁决策略
1. **Wave A → Wave B1 止损点**：
   - 若 Wave A 出现系统性工程异常（如任一组出现 NaN、非零训练 API、或与 `M2a` 源回放对齐失败），立即暂停并排查，不得进入 Wave B1。
2. **Wave B1 → Wave B2 止损点**：
   - 完成 Wave B1 后先核查 `A1_C1_no_compiler` 与 `A1_C2_no_rewrite` 相对 `E_full` 的端到端差值：
     - 若整个闭环编译器相对 `greedy_k1` 展现出清晰正向增益（`E_full − A1_C1 > 0`），正常放行 Wave B2 做三维探针留一拆解；
     - 若 `E_full − A1_C1` 在双数据集上几乎为零或为负（说明编译器本身收益有限），**触发止损评估**：先完成 B1 诊断（拆解问题出在档案质量还是内化传导）再决定是否缩减或跳过 B2 的 4 组精细探针拆解，避免无效算力消耗。
3. **诚实汇报红线**：
   - 任何单组件若在正式 447 题留出集上未达预期显著性或呈现中性效应（如某单项探针收益较小、或 `A2_7` 显示偏好分略升但通用分显著下跌），**必须在 `03_conclusion.md` 与论文中如实呈现并做机理分析**，严禁事后篡改门禁、挑种子或隐瞒中性结果。
4. **中断处理**：任何作业触发 GPU Guard 安全暂停（退出码 `75`）或连续 API 异常率超 `5%`，立即记录 `02_log.md` 并等待人工确认，严禁自动续投。
