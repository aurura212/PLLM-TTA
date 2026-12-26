# `Pref-SDPO (E)` 主表（Table 1）实验计划（2026-12-25 终审修订版）

> **范围与协议声明**：本计划针对论文正文 **Table 1（严格零提示在线个性化主结果表，5 组方法 × 3 基座 = 15 行）**；显式记忆参照 **`Online-ICL`**、**`Pref-SDPO + Profile`** 与真值参照 **`Oracle-ICL`** 置于正文 **Table 3（2×2 显式 vs 参数化内化分析）**；`Teacher-Only JSD` 归入 **Table 2 消融**；`Online-DPO` 归入 **附录（单基座 Qwen2-7B）+ 非平稳转向分析**；完整规划见 [full_paper_experiment_plan.md](./full_paper_experiment_plan.md)。

---

## 一、主表（Table 1）精确结构与表头（5 组零提示方法 × 3 基座 = 15 行）

Table 1 采用双栏通栏表格（`\begin{table*}`），横向 **7 个结果指标列**、纵向 **3 个基座（2 个模型家族：Qwen 与 Llama）× 5 组严格零提示方法 = 15 行**。全部汇报 **3 个独立随机种子（`seed ∈ {42, 123, 456}`）的 `Mean ± Std`**，最优结果**加粗**，次优结果<u>下划线</u>，并基于**问题级聚类配对 Bootstrap（`HelpSteer2`, $N=447$）/ 用户-文档层级配对 Bootstrap（`PRELUDE`）+ Holm 校正**标注统计显著性（`*` $p < 0.05$）。

| Backbone | Method | **PRELUDE**: Summ. ($\downarrow$) | **PRELUDE**: Email ($\downarrow$) | **PRELUDE**: Acc ($\uparrow$) | **HelpSteer2**: Crea. ($\uparrow$) | **HelpSteer2**: Conc. ($\uparrow$) | **HelpSteer2**: 2D ($\uparrow$) | **HelpSteer2**: JSR ($\uparrow$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen2-7B-Instruct`** | `Base` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` |
| | `Teacher-SFT`† | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` |
| | `GRASP-RTV` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` |
| | `MIRROR` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` |
| | **`Pref-SDPO (Ours)`** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`XX.X`** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`XX.X`** |
| **`Qwen3-8B`** *(non-thinking)* | `Base` … `Pref-SDPO` | `…` | `…` | `…` | `…` | `…` | `…` | `…` |
| **`Llama-3.1-8B-Instruct`** | `Base` … `Pref-SDPO` | `…` | `…` | `…` | `…` | `…` | `…` | `…` |

* **公平性分组与标注规范**：
  * `GRASP-RTV`、`MIRROR`（独立在线学生轨迹版）、`Pref-SDPO (E)` 三者均执行**完全独立的端到端在线交互**；
  * `Teacher-SFT`† 明确标注为受控教师模仿对照（复用与 `Pref-SDPO` 相同的编译教师示范，专门回答“给定相同高质量个性化教师，直接 SFT 是否足够？”）。
* **预先锁定的主指标**：
  * `PRELUDE`：**首要指标为留出归一化 Levenshtein `Edit Cost`（`Summ.` / `Email`，↓）**，辅助指标为独立裁判 `Pref. Acc`（↑）；
  * `HelpSteer2`：**复合流首要双指标为 `2D ArmoRM IF`（`creative_concise` 与 `formal_concise` 宏平均，↑）与独立裁判联合满足率 `2D JSR`（`JSR≥4` 主报、`JSR_{4,3}` 附报，↑）**，单维 `Crea.` / `Conc.` 同步展示；`Quality` 纳入 Table 2 与 Table 4，部署延迟与盈亏平衡纳入 Table 4。

---

## 二、双数据集划分与防泄漏规范（2026-12-25 修订）

### 1. `PRELUDE`（模拟隐式用户编辑反馈流）
- **本地离线池**：`data/prelude/summarization_pool.jsonl`（5 用户 × 150 篇）与 `data/prelude/email_writing_pool.jsonl`（4 用户 × 150 份便签）。
- **固定留出测试集 + 随机在线训练序列（已修正跨 seed 测试集漂移）**：
  - 对每位用户，使用**固定测试集切分种子（`test_seed = 0`）** 预先切出严格留出的正式测试集（`Summ`: 40 篇/用户，共 200 篇；`Email`: 50 份/用户，共 200 份），**三个随机种子共享完全相同的正式测试集**；
  - 对每个训练随机种子 `seed ∈ {42, 123, 456}`，仅从各自剩余未见训练池（`Summ` 110 篇 / `Email` 100 份）中随机抽取并打乱在线训练序列（`Summ` 40 轮 / `Email` 50 轮），确保训练与测试 100% 物理零重叠。
- **长度预算**：`prelude_summ` 统一 `max_new_tokens=256`，`prelude_email` 保留 `max_new_tokens=384`（防止完整邮件落款截断，与 M0g 压测一致）。

### 2. `HelpSteer2`（模拟显式自然语言批评流）
- **划分**：每 `seed ∈ {42, 123, 456}` 从 `helpsteer2_train_queries.json`（8,669 题）独立抽取 50 轮训练题，统一在固定官方验证集 `helpsteer2_val_queries.json`（**447 题**，严格零重叠）上评测。
- **4 条偏好流**：`hs2_creative`、`hs2_concise`、`hs2_creative_concise`、`hs2_formal_concise`。
- **长度预算与隔离目录**：训练与主评测统一 `max_new_tokens=256`；评测期 0 重训通过 `--eval_tag budget_512` 写入独立子目录 `eval_512/` 补充 `512` 敏感性对照（严禁覆写 `256` 主评测产物）。
- **正式测试集防泄漏铁律**：447 题正式测试集与 PRELUDE 固定留出测试集**严格仅用于算法冻结后的确认性评测**，禁止基于正式测试集分数执行任何调参、剪枝或早停决策。

---

## 三、3 个基座（2 个模型家族）与 5 组主表方法公平配置

| 基座模型 | 家族 | 关键模板设置 | 备注 |
|---|---|---|---|
| `Qwen2-7B-Instruct` | Qwen | 默认 `apply_chat_template` | 主参考基座（同时承载消融与分析实验） |
| `Qwen3-8B` | Qwen | 强制 `enable_thinking=False` + 零 `<think>` 泄漏断言 | 同家族跨代升级验证 |
| `Llama-3.1-8B-Instruct` | Llama | 动态识别 `<\|eot_id\|>`（无尾随 `\n`），`pad=eos` | 跨家族泛化验证 |

所有参数化方法统一 LoRA（全层 `q/k/v/o/gate/up/down_proj`, `r=8, alpha=16.0, dropout=0.05`）、`lr=5e-5`、`steps_per_round=3`、`replay_k=3`、Anchor KL（`UltraFeedback_ultrachat.json`, `beta_anc=0.03`）、自然 EOS 掩码（`resolve_include_eos()`）、推理前 `merge_lora_fp32`：

| 方法 | 交互协议 | 核心更新逻辑 |
|---|---|---|
| `Base` | 无训练 | 裸问题零样本生成 |
| `Teacher-SFT`† | 复用 `Pref-SDPO` 教师示范 | 标准 CE SFT + Task KL + Anchor KL |
| `GRASP-RTV` | 独立在线交互 | 开环总结记忆 + 本地冻结裁判 RTV 过滤 + 自身学生轨迹 Forward-KL + KL 锚定 |
| `MIRROR` | 独立在线交互 | 适配在线任务的官方 `MIRROR` 主表设定（Appendix A.4 / Table 12）：**冻结初始基座教师 $\pi_{\theta_0}(\cdot \mid c_T)$** + 自身学生轨迹纯 JSD（`PRELUDE` 用真实用户编辑作参考解；`HS2` 用本地冻结基座经中性修订模板按当轮批评生成参考解）+ 统一外层 Anchor KL |
| **`Pref-SDPO (E)`** | 独立在线交互 | `Evidence-Backed Dual-Store` + 闭环三维可教性编译 + `50/50` 混合支撑 Top-100 JSD + `Teacher-only` KL + Confidence + Anchor KL |

---

## 四、评测隔离边界与统计检验规范

1. **隔离边界诚实说明**：
   - 在线模拟用户（`openai/gpt-6.1-sol`）与独立 LLM 裁判（`deepseek/deepseek-v4.1-flash-1017` Pointwise，消除 A/B 顺序/位置偏置，$\kappa=0.9646$）对全部 3 个基座**严格跨家族隔离**；
   - 自动奖励模型 `ArmoRM-Llama3-8B-v0.1` 对 `Qwen2-7B` / `Qwen3-8B` 跨家族，但与 `Llama-3.1-8B-Instruct` 同属 Llama 家族，因此在 `Llama-3.1` 上重点结合 DeepSeek 独立裁判 `2D JSR` 与双盲人工评测交叉核验，不宣称全程绝对三方跨家族隔离。
2. **统计显著性计算规范**：
   - 严禁对 3 个 seed 聚合标量做 Bootstrap；
   - `HelpSteer2`：对每道题先聚合 3 seed 配对差值 $\bar{\delta}_i$，再对 $N=447$ 道独立题执行**问题级聚类配对 Bootstrap**（2,000 次）并实施 Holm 校正；
   - `PRELUDE`：基于固定测试集按用户-文档层级做分层配对 Bootstrap，并附每用户明细；所有表格同时汇报 3-seed `Mean ± Std` 与逐 seed 差值。

---

## 五、主表分阶段排期（独立输出根 `outputs/pref_sdpo_main/m2_main/`）

- 三基座主表共 `3 基座 × 4 参数方法 × 39 单元 = 468` 训练单元（较原 8 方法 819 单元缩减 **42.9%**），每基座含 `Base`、`Online-ICL` 与 `Pref-SDPO + Profile` 0 训练评测，全部落盘于独立根目录 `outputs/pref_sdpo_main/m2_main/{backbone}/`：
  1. **Stage M2a（`Qwen2-7B-Instruct` 主表 + 单基座附录 `Online-DPO`）**：核心 4 参数方法 156 单元（约 `28–36 h`）+ 评测/测速/Table 3 推理（约 `5–7 h`）+ 附录 `Online-DPO` 39 单元（约 `7–9 h`）；
  2. **Stage M2b（`Qwen3-8B` 跨代主表）**：核心 4 参数方法 156 单元 + 评测（约 `34–42 h`）；
  3. **Stage M2c（`Llama-3.1-8B-Instruct` 跨家族主表）**：核心 4 参数方法 156 单元 + 评测（约 `34–42 h`）。
