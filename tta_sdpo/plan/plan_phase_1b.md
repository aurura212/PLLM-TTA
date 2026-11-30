# Phase 1B 实验规格书：真 On-Policy 在线闭环、自动偏好记忆 M3 与反先验属性泛化

- **制定日期**：2026-11-29
- **承接基线**：Phase 0（`outputs/phase0_diag/`）与 Phase 1A（`tta_sdpo/plan/record_phase_1a.md`，提交 `d8b3af7`）
- **基座模型**：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`，单卡 H100 80GB）
- **评测奖励模型**：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`（`armorm_instruction_following` + 综合质量 `score` 防遗忘）
- **模拟用户模型**：`openai/gpt-6.1-sol`（仅扮演真实用户给出 A/B 选择或自然语言批评）
- **独立盲评裁判模型**：`deepseek/deepseek-v4.1-flash-1017`（与模拟用户严格隔离，100 题双向位置交换，800 次调用/属性）
- **评测属性**：主属性 `creative` + 反先验对照属性 `concise`

---

## 一、Phase 1A 根因复盘与 Phase 1B 必须解决的 5 个问题

Phase 1A 已证明在零 A/B 标签、裸问题测试下，`PLLM-SDPO (NLF only)` 60 轮即可达到 **0.5217**（超越带提示 + 40-beam 的 `T-POP critique` `0.5063`，对 `Base 0.4397` 逐题胜率 **87.9%**，推理快 **150×–500×**）。但训练日志与逐题样本暴露了 5 个瓶颈：

1. **离线轨迹支撑天花板 + R60→R100 轻微回落（`0.5217 → 0.5123`）**：
   - Phase 1A 仅在旧 T-POP 的静态常规回复 `(r1, r2)` 上做 JSD，学生从未在“自己已生成高偏好前缀”的状态下接受教师蒸馏；
   - R40–R60 后 `loss_sdpo` 降至 `0.011`，而 `beta_kl * loss_kl = 0.05 * 0.28 = 0.014` 反超蒸馏损失，配合恒定 `lr=3e-5` 导致后期过拟合并被 KL 锚定拉回基座。
2. **静态 Oracle $P_u$ 尚未在线闭环**：
   - Phase 1A 使用人工从前 20 条批评离线归纳的固定 `GUIDELINE_INDUCED`。Phase 0 已证明单轮原始批评 `turn_critique` 判别力近乎随机（`acc=0.5300, auc=0.5028`），因此必须实现**自动在线偏好准则记忆 M3**。
3. **`sdpo_hybrid` 退化的根因是 100× 梯度量纲失配**：
   - 日志实测：`nlf_only` 梯度范数 `0.027–0.077`（token 平均 JSD），而 `online_dpo` 梯度范数 `3.0–14.2`（序列总和 log-prob DPO）。即使 `lambda_dpo = 0.2`，DPO 梯度仍占总梯度 90% 以上，淹没纯净自蒸馏信号。
4. **`align_response` 截断 `<|im_end|>` 会在 `concise` 上丢失停止监督**：
   - `diag_teacher.py` 的 `full_ids[start:-2]` 剔除了 `<|im_end|>` 与 `\n`。进入反先验属性 `concise` 时，必须保留 `<|im_end|>`（`full_ids[start:-1]`）以传递精确的早停分布监督。
5. **单一属性与单一 RM 指标不足以支撑完整论文结论**：
   - 需要补齐反先验属性 `concise`、独立盲评裁判 `deepseek/deepseek-v4.1-flash-1017`（双向位置交换）、通用能力防遗忘监测以及与公平 `Online-ICL (Auto-M3)` / `Raw-History-ICL` 的系统对比。

---

## 二、核心研究问题（RQ1–RQ4）

- **RQ1（全自动闭环）**：从 $P_u^{(0)} = \varnothing$ 冷启动，仅靠本地冻结 7B 自动归纳并演化 $P_u^{(t)}$（M3），真 On-Policy 闭环能否稳定超越 Phase 1A 离线峰值（`0.5217`）与真 On-Policy `Online-DPO`？
- **RQ2（混合轨迹支撑与零提示推理）**：结合学生 On-Policy 采样与本地自教师参考轨迹（Mixed Support，零额外 API），能否消除 R60→R100 回落，并在**裸问题（zero-prompt）**测试下超越公平 `Online-ICL (Auto-M3 P_u)`？（注：Stage 1B-0 已实测发现参数内化 $P_u$ 后叠加 `+P_u` 会引起过度引导与多样性塌缩，因此主评测锁定为 `PLLM-SDPO (bare)` vs `Online-ICL (Auto-M3 P_u)`，`+P_u` 仅作补充观察项。）
- **RQ3（双模态梯度校准与稀疏反馈）**：修复长度归一化 DPO 并加入 M5 一致性门控后，`Hybrid` 能否在全量反馈下不再退化，并在**稀疏批评（100% A/B + 25% 批评）**的实用场景下大幅领先 `Online-DPO`？
- **RQ4（反先验泛化与防遗忘）**：在反对 Qwen2-7B 啰嗦先验的 `concise` 上，能否内化早停与精简表达（`eos_stop_rate` 上升、`mean_words` 下降、ArmoRM `concise` 显著提升），同时保持通用质量无明显退化？

---

## 三、核心技术升级规格（零入侵既有基线）

保持 `imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*` 完全不动；对 `tta_sdpo/` 现有模块仅做向后兼容扩展，并新增在线闭环模块：

### 1. M3：本地冻结 7B 自动偏好准则记忆（`tta_sdpo/rubric_memory.py`）
- **归纳器**：本地冻结 `Qwen2-7B-Instruct`（通过 `disable_lora(model)` 零显存开销复用，**0 额外 API 费用**），贪婪解码（`do_sample=False`）。
- **输出格式**：严格约束为 **3–4 条**跨题可迁移、可执行的英文 bullet 规则（总长 `<= 100 tokens`），同时覆盖“应该做什么”与“避免做什么”，严格禁止提及单题具体名词或主题词。
- **更新节奏与锚定滑动窗口**：冷启动后在 $t \in \{3, 6, 10, 15, 20, 30, 40, 60, 80, 100\}$ 增量更新（喂入上一版 $P_u^{\text{prev}}$ 与**最早 `anchor_comments=8` 条早期核心批评 + 最近 12 条新批评（共 20 条）**，既确保早期统计支撑又防止后期残差批评漂移）。
- **鲁棒护栏**：严格校验条目数（1–4 条，超过 4 条直接拒绝而非静默截断）、长度上限、非空与无模板套话；校验失败时回滚保留 $P_u^{\text{prev}}$，完整记录 `n_raw_rules` 与每轮版本到 `rubric_history.jsonl`。
- **历史回放重蒸馏**：Replay Pool 仅存原始交互，每次采样回放时动态用**最新版 $P_u^{(t)}$** 构造教师 prompt。

### 2. 轨迹支撑模式（`rollout_mode`）
- `offline`：复用静态离线轨迹（仅用于 Stage 1B-0 / 消融对照）；
- `student_onpolicy`：每轮由当前 LoRA 策略 $\pi_{\theta_{t-1}}(\cdot \mid x_t)$ 采样 2 条轨迹做 Top-100 JSD；
- `mixed_support`（主力推荐）：每轮由当前 LoRA 策略生成 1 条 On-Policy 轨迹 $y^{\text{stu}}$ + 由本地冻结自教师 $q(\cdot \mid x_t, P_u^{(t)})$ 生成 1 条参考轨迹 $y^{\text{tea}}$（零额外 API），在 $\{y^{\text{stu}}, y^{\text{tea}}\}$ 上同时做 Top-100 JSD。

### 3. 损失与对齐升级（`tta_sdpo/losses.py`、`tta_sdpo/diag_teacher.py`、`tta_sdpo/lora.py`）
- **长度归一化 DPO**：`sequence_mean_logprob` + `normalized_dpo_loss`（默认 `beta_dpo_norm = 2.0`，使 DPO 梯度与 Top-100 JSD 同处 `O(0.05)` 量级）。
- **M5 一致性门控**：利用同一步已算出的教师/参考 logits 计算自教师优势差 $\Delta \bar{A} = \bar{A}_{P_u}(y^+) - \bar{A}_{P_u}(y^-)$；当 $P_u$ 非空且 $\Delta \bar{A} < -\tau$（默认 $\tau = 0.02$）时门控置 0（支持 `hard` / `soft` 两种模式），并记录门控过滤率。
- **学习率与 KL 锚定**：支持 `warmup + cosine` 衰减（末端 `min_lr_ratio = 0.2`）与可配 `beta_kl`（Stage 1B-0 实测锁定 `0.01` vs `0.02` vs `0.05`）。
- **EOS 对齐修复**：`align_response(..., include_eos=True)` 保留 `<|im_end|>` token（仅丢弃模板末尾 `\n`）。
- **LoRA 推理合并**：`merge_lora(model)` / `unmerge_lora(model)` 支持零推理开销部署测速。

---

## 四、四阶段执行路线与 Go/No-Go 门控

### Stage 1B-0：零 API 预验与机制锁定（单卡 H100 ~25–35 min，**0 API**）
复用 `outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl` 与 448 严格未见题：

1. **0A — M3 本地 7B 离线自归纳验证**：
   - 在真实批评流上按 $t \in \{3, 6, 10, 15, 20, 40, 60, 100\}$ 递进归纳 $P_u^{(t)}$；
   - 在严格留出的后 80 对样本（`split_offset=20`）上用 Phase 0 诊断器评测 $P_u^{(5 / 6)}, P_u^{(10)}, P_u^{(20)}$ 与人工 `GUIDELINE_INDUCED`（`0.7625 / 0.6927`）的对比。
   - **Go 门槛**：格式 100% 合规，无题干实体泄漏，$P_u^{(20)}$ 的 `acc_sdpo_adv >= 0.72`。
2. **0B — KL + Cosine LR + 轨迹支撑消融（448 未见题）**：
   - `off_kl002_cos`：`nlf_only` 离线轨迹 + `beta_kl=0.02` + Cosine LR（核查 R60→R100 是否止跌）；
   - `off_kl001_cos`：`nlf_only` 离线轨迹 + `beta_kl=0.01` + Cosine LR；
   - `stu_onpolicy_kl002`：纯学生 On-Policy 2 路采样（`GUIDELINE_INDUCED`）+ `beta_kl=0.02` + Cosine LR；
   - `mixed_support_kl002`：学生 On-Policy 1 路 + 自教师 1 路混合支撑 + `beta_kl=0.02` + Cosine LR；
   - `mixed_auto_m3_kl002`：完全因果 **Auto-M3**（第 $t$ 轮仅使用 $0\dots t-1$ 轮批评归纳的 $P_u^{(t)}$，冷启动零泄漏）+ 混合支撑 + `beta_kl=0.02` + Cosine LR。
   - **Go 门槛**：`mixed_support` 与 `mixed_auto_m3` 裸问题显著超过 Phase 1A 峰值 `0.5217`（目标 `>= 0.540`），且防崩坏指标健康（`empty_rate = 0`, `rep_4_mean < 0.002`），同时验证合并 LoRA 后的推理延迟。
3. **0C — 长度归一化 DPO + M5 门控校验（448 未见题）**：
   - `hybrid_norm_nogate`：离线 `sdpo_hybrid`（`normalized_dpo`, `beta_dpo_norm=2.0`, `lambda_dpo=0.5`, `beta_kl=0.02`, Cosine LR）；
   - `hybrid_norm_m5`：同上 + M5 硬门控（`tau=0.02`）。
   - **Go 门槛**：`grad_norm` 稳定在 `< 0.25`，448 题得分追平或反超同配置 `off_kl002_cos`（彻底解决 Phase 1A 掉点问题）。
4. **0D — 反先验属性 `concise` 零 API 基线与 ArmoRM 区分度校验（448 未见题）**：
   - 评测 `concise_base_bare`、`concise_base_attr`、`concise_base_guideline` 的 ArmoRM `concise` 得分、综合质量分 `score`、`mean_words`、`eos_stop_rate`。
   - **Go 门槛**：ArmoRM 对 `concise` 区分度清晰（`attr - bare >= +0.06`），且 `mean_words` 显著压缩、`eos_stop_rate` 明显提升。

---

### Stage 1B-1：`creative` 真 On-Policy 在线闭环主实验（~45 min 墙钟，~525 训练 API + 800 盲评 API）
沿用相同 100 训练题顺序 + 448 未见题（`seed=42`，模拟用户 `openai/gpt-6.1-sol`，登录节点代理 + 磁盘 API 缓存 + 逐轮断点续跑）；经 Stage 1B-0 补验锁定超参为 **`beta_kl=0.015`, `lr=3e-5` (Cosine, `min_lr_ratio=0.2`), `dpo_mode=normalized` (`beta_dpo_norm=2.0`), `lambda_dpo=0.05`, M5 hard gate (`tau=0.02`)**：
- **B1** `Online-DPO (On-Policy, norm-DPO beta=2.0)`（100 A/B API；Stage 1B-0 实测 `norm` 在 R60/R100 均优于标准 `sum beta=0.1`）
- **B2** `Raw-History-ICL`（0 API，复用在线批评流）
- **B3** `Online-ICL (Auto-M3)`（0 API，复用在线归纳的 $P_u^{(100)}$）
- **M1** `PLLM-SDPO (NLF-only, Auto-M3)`（100 单回复批评 API，零 A/B，裸问题推理）
- **M2** `PLLM-SDPO-Hybrid (Auto-M3 + Norm-DPO + M5)`（200 API：100 A/B + 100 批评，裸问题推理）
- **M3** `PLLM-SDPO-SparseNLF (25% 批评)`（125 API：100 A/B + 每 4 轮 1 次批评，裸问题推理）
- 主对比与盲评口径：固定为 **`PLLM-SDPO (bare)` vs `Online-ICL (Auto-M3 P_u)`** / `Online-DPO` / `Base` / `T-POP`（`+P_u` 仅作补充观察项），`deepseek/deepseek-v4.1-flash-1017` 100 题双向交换 × 4 核心对比对 = 800 次调用。

### Stage 1B-2：反先验属性 `concise` 在线闭环验证（~35 min 墙钟，~400–525 训练 API + 800 盲评 API）
- 运行 `Base (bare/+attr)`、`Online-DPO (On-Policy)`、`Online-ICL (Auto-M3)`、`PLLM-SDPO (NLF-only, Auto-M3)`、`PLLM-SDPO-Hybrid (Auto-M3 + M5)`（及可选 `SparseNLF`）；
- 全程开启 `include_eos=True`；重点核查 ArmoRM `concise`、`mean_words`、`eos_stop_rate`、综合质量 `score` 与 `deepseek/deepseek-v4.1-flash-1017` 双向盲评胜率。

### Stage 1B-3：核心消融、多随机种子与防遗忘审计（按需精跑，~200–400 API）
- 消融：`Off-Policy` vs `Pure Student On-Policy` vs `Teacher-Rollout Only`（纯 Context Distillation 对照）vs `Mixed Support`；`Turn-Critique` vs `Auto-M3` vs `Oracle P_u`；最新版 $P_u^{(t)}$ 回放重蒸馏 vs 旧版 $P_u^{(s)}$；有/无 M5 门控；
- 3 随机种子复现（`seed ∈ {42, 123, 456}`）；
- 防遗忘审计：裸问题 ArmoRM `overall_score` 审计 + `data/UltraFeedback_truthful_qa.json` 200 题裸问题评测（`bare_prompt=True`，0 API）。
