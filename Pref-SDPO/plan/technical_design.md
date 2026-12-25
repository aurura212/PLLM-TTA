# `Pref-SDPO`（暂定名）技术框架与设计文档

> **文档状态（2026-12-25 冻结修订）**：
> - 本文档依据截至 **2026-12-25** 的实际代码实现与 **Stage M0–M1g** 全阶段实验结论全面更新，正式确立并冻结 **`Pref-SDPO (E)`（`Mixed50JSD_TeacherKL`）** 为 PLLM-TTA 的默认技术框架。
> - **`Pref-SDPO` 为暂定工程名称**，不代表最终论文对外命名。
> - **代码位置与零入侵原则**：所有新代码与文档位于 `Pref-SDPO/`（Python 包 `Pref-SDPO/pref_sdpo/`，设计文档 `Pref-SDPO/plan/`，实验记录 `Pref-SDPO/experiment_steps/`，单测 `Pref-SDPO/tests/`）；严禁修改仓库既有基线文件 `imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*` 与 `tta_sdpo/*`。

---

## §0 核心技术框架总览（冻结版 `Pref-SDPO (E)`）

PLLM-TTA 解决**无 Oracle Rubric 的真实在线交互场景**下，“异构自然语言偏好反馈如何无损内化为零提示个性化参数策略”的核心问题。经 Stage M0–M1g 系统验证，当前确定的技术框架由**两大算法支柱**与**一套工程执行底座**构成：

1. **记忆与编译侧（0 外部 API，本地冻结基座执行）**：
   - **去话题证据增强双层记忆（`Evidence-Backed Dual-Store`，M0 唯一通过并锁定）**：统一接入显式批评（`HelpSteer2`）与隐式编辑对（`PRELUDE`），在本地冻结基座上完成去话题原子规则抽取、原题/改稿专名拦截、跨题频次巩固（`STM → 无衰减 LTM`）、行为证据挂载及多轴精确归并/互斥替换。
   - **闭环三维可教性编译器（`DistillabilityCompiler`）**：生成 $K=4$ 候选规则集，以 0-API 三维探针（成对轨迹优势 $\mathcal{M}_{\text{adv}}$、高熵无效扩散惩罚 $\mathcal{M}_{\text{ent}}$、语义木桶短板与控制分布校准 $\mathcal{M}_{\text{ctrl}}$）筛选并经 1 轮诊断驱动重写，输出高可教性紧致档案 $P_u^*$ 与置信门控权重 $w(P_u^*)$。
2. **参数内化与部署侧（`Pref-SDPO (E)`：`Mixed50JSD_TeacherKL`，M1b–M1g 消融冻结）**：
   - **零额外显存自教师**：复用单一冻结基座，通过 `disable_lora` 上下文切换出参考策略 $\pi_{\theta_0}(\cdot \mid x)$ 与特权自教师 $q(\cdot \mid x, P_u^*)$。
   - **轨迹解耦混合支撑自蒸馏**：在**50% 教师轨迹 + 50% 交互期缓存学生轨迹**上执行统一权重 `float32` Top-100 Mixture JSD（乘置信权重 $w(P_u^*)$）；**将任务 KL 正则解耦为仅作用于教师轨迹（`task_kl_scope="teacher_only"`）**，叠加通用锚定 KL 与**自然 EOS 掩码**（`resolve_include_eos`，M1g 缺陷修复），在线更新全层轻量 LoRA（$r=8$）。
   - **零提示无损部署**：训练结束后经 `merge_lora_fp32` 合并权重，推理期彻底移除偏好文本 $P_u^*$，与裸基座保持完全一致的 Prompt 长度与单次前向延迟。
3. **跨基座与常驻合批工程底座（M0b–M0g 固化）**：
   - 统一支持 `Qwen2-7B-Instruct`、`Qwen3-8B`（强制 `enable_thinking=False` + 零泄漏断言）与 `Llama-3.1-8B-Instruct` 的无硬编码 EOS 对齐契约。
   - 单卡常驻多槽位合批引擎（`resident_engine` + `batched_ops` + 异构 LoRA `torch.bmm` + 双波次异步 API 重叠），将单 H100 利用率稳定在 `70%–95%`。

```mermaid
flowchart LR
    F["在线反馈流<br/>HelpSteer2 批评 / PRELUDE 编辑对"] --> E["§2 去话题双模抽取 + 专名拦截<br/>(本地冻结基座, 0 API)"]
    E --> DS["§2 Evidence-Backed Dual-Store<br/>STM跨题巩固 → 无衰减LTM + 行为证据"]
    DS --> C["§3 多候选编译 K=4<br/>(3–4条英文规则, ≤100 tok, 事实护栏)"]
    C --> P["§3 三维分布可教性探针 (0 API)<br/>M_adv / M_ent / M_ctrl (含 min C_sem)"]
    P -- "门控未通过" --> RW["§3 1轮诊断驱动重写 (K'=2)"] --> P
    P -- "验收: P_u*, w(P_u*)" --> T["§4 共享基座自教师 q(·|x, P_u*)<br/>(disable_lora, 0 额外基座显存)"]
    T --> SDPO["§4 Pref-SDPO (E) 轨迹解耦自蒸馏<br/>0.5 JSD(tea) + 0.5 JSD(cached stu)<br/>+ Teacher-only KL + Anchor-KL + 自然EOS掩码"]
    SDPO --> DEP["§4 merge_lora_fp32<br/>零偏好提示单次前向部署"]
```

---

## §1 问题形式化与核心研究定位

### 1.1 统一在线交互与零提示评测协议
在第 $t = 1, \dots, T$ 轮交互中，给定冻结基座 $\pi_{\theta_0}$ 与用户专属低秩增量 $\Delta\theta_t$，当前学生策略为 $\pi_{\theta_t}(y \mid x_t) \triangleq \pi_{\theta_0 + \Delta\theta_t}(y \mid x_t)$。**交互采集与留出集评测均对学生严格隐藏用户真实偏好与文本档案**（仅输入原始任务 $x_t$）。本框架统一两类无 Oracle Rubric 的在线反馈接口：

1. **显式自然语言批评流（`HelpSteer2`）**：学生生成单条回复 $y_t \sim \pi_{\theta_t}(\cdot \mid x_t)$ 后，用户返回一句自然语言批评 $f_t = c_t$（50 轮/流，0 A/B 额外查询开销）。
2. **隐式用户编辑对比流（`PRELUDE`）**：学生生成初稿 $y_t \sim \pi_{\theta_t}(\cdot \mid x_t)$ 后，若用户不满意则提供改写文本 $y_t^{\text{edit}}$（`summarization` 40 轮/用户、`email` 50 轮/用户）；当归一化编辑距离 `normalized_edit_cost > 5.0` 时构造对比编辑对 $f_t = (y_t, y_t^{\text{edit}})$，否则视为正向接受。

目标是在线联合更新符号记忆状态 $\mathcal{M}_t$ 与参数增量 $\Delta\theta_t$，使终态零提示模型 $\pi_{\theta_0 + \Delta\theta_T}(\cdot \mid x)$ 在未见查询上最大化隐藏（单维及多维复合）偏好效用，同时防止通用能力退化。

### 1.2 核心机制洞察（来自理论与 M0–M1g 实证）
传统“开环文本总结 + 教师单侧 SFT/蒸馏”在复合偏好场景存在三层结构性断层：

1. **语义可读性 $\neq$ 分布可教性**：人类视角等价的规则在冻结自教师 $q(\cdot \mid x, P_u)$ 上诱发的词元级分布偏移与早停行为差异巨大；同时单题专名泄漏会误导自教师在无关问题上过拟合局部内容。
2. **仅在教师轨迹上监督无法覆盖学生真实分布，但纯学生蒸馏会失去边界约束**：
   - M1b/M1c 证明，将 `Teacher-SFT` 替换为纯教师 JSD（`B`）并无正向收益（`4Mean -0.25`）；真正驱动跨流增益的是**在学生分布前缀上计算师生 JSD 分歧**（纯学生 JSD 主效应 $\Delta_{\text{JSD}}$ 解释了 `D50 − B` 全部正增益的 **112.7%**，`4Mean +1.93`、`2D +1.15`）。
   - 同时 M1f 在 400 题全新 `dev_v2` 与独立裁判下证实，若彻底丢掉教师轨迹只做纯学生 JSD（`H`），输出长度与截断率显著上升，简洁维与联合满足率（`JSR≥4`）全面劣于 50/50 混合支撑（`E`）。
3. **学生轨迹上的任务 KL 与偏好迁移方向冲突**：M1c 2×2 因子拆解证实，在学生轨迹上施加对基座的 KL 正则（`K_S`）在 3/3 种子与全部 4 条流上均产生一致负效应（`4Mean -0.22`、`2D -0.19`）；将任务 KL 严格解耦至仅作用于教师轨迹（`task_kl_scope="teacher_only"`）是更干净且更优的结构。

---

## §2 去话题证据增强双层记忆（`Evidence-Backed Dual-Store`）

实现位于 [pref_sdpo/memory.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/memory.py)，默认后端锁定为 `--memory_backend evidence_dual_store`（`DEFAULT_MEMORY_BACKEND`）。全部操作由本地冻结基座（`disable_lora`）与本地嵌入模型 `Qwen3-Embedding-0.6B`（`DEFAULT_EMBEDDER_PATH`）完成，**0 外部 API 消耗**。

### 2.1 双模式去话题抽取与专名拦截
每轮反馈 $f_t$ 进入 `PreferenceMemory.ingest_feedback()` 后按反馈类型路由：
- **`critique` 模式（`HelpSteer2`）**：经 `CRITIQUE_EXTRACT_SYSTEM/USER` 抽取 1–2 条 `Rule + Evidence` 结构的去话题原子规则与行为证据短语。
- **`edit_pair` 模式（`PRELUDE`）**：若 `accepted=True` 或 `normalized_edit_cost(orig, edited) <= 5.0`，跳过抽取并为当前所有 LTM 槽位累加 `support_count += 1`；否则经 `EDIT_EXTRACT_SYSTEM/USER` 对比初稿与改稿在语气、结构、篇幅与修辞上的系统性差异，抽取 1–2 条 `Rule + Evidence`。
- **源专名与元提示泄漏拦截**：通过 `_extract_source_proper_names` 与 `strip_source_proper_names` 拦截原题、初稿、改稿中的专有名词，同时用 `_META_LEAK_RE` 与 `_RULE_EV_PREFIX_RE` 清洗提示词元泄漏。

### 2.2 STM 跨题巩固、无衰减 LTM 与多轴防挤占
每条抽取规则经 `Qwen3-Embedding-0.6B`（last-token pooling + $L_2$ 归一化）编码，并经 `infer_rule_axes` 识别其所属语义轴集合（`length`、`formality`、`creativity`、`structure` 等）：

1. **多轴精确归并与 LTM 强化（`ltm_capacity = 5`，无时间衰减）**：
   - 若规则同时覆盖多个已有 LTM 轴，逐轴为对应槽位累加 `support_count` 并挂载行为证据短语（`_attach_evidence`），仅将未覆盖的新轴继续向后流转，防止单一高频维度（如 `concise`）吞并正交维度（如 `formal`）。
   - 单轴规则优先按语义余弦相似度 $\ge \theta_{\text{merge}} = 0.78$ 或同维同极性相似度 $\ge 0.52$ 归并至已有 LTM 槽位，更新证据短语而非重复占槽。
2. **STM 跨题频次缓冲（`stm_capacity = 10`）**：
   - 未命中 LTM 的规则进入 FIFO 短期缓冲 `STM`；按余弦 $\ge 0.78$ 聚类，且**强制按不同问题 `query` 去重累计跨题次数**（禁止单题反复刷票）。
3. **晋升与逐条互斥替换（`ltm_promote_count = 3`）**：
   - 当 STM 条目跨题计数达到阈值时晋升入 `LTM` 并置 `ltm_dirty = True`。
   - 晋升时结合 `_OPPOSITE_POLARITY` 与本地冻结基座互斥判定：若与 `LTM[k]` 为同维反极性，仅原地替换第 $k$ 条并保留其余正交维度；否则共存于 `LTM`（满槽时淘汰最小 `support_count` 条目）。

> **实验收口说明**：M0 复验已正式否决备选后端 `anti_drift_m3_shift`（静态流误触发 18 次、局部转向塌缩）；M1a 已正式否决 V4 的 `evidence_guard=True`（过度过滤复合维度证据，使 `C+C` 暴跌至 `60.11`、`2D -2.31`）。因此生产配置固定为 `memory_backend="evidence_dual_store"`、`evidence_guard=False`、`strict_semantics=False`。

---

## §3 闭环三维可教性编译器（`DistillabilityCompiler`）

实现位于 [pref_sdpo/compiler.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/compiler.py)，将文本记忆编译为在自教师分布上真正可蒸馏的黄金准则 $P_u^*$。

### 3.1 触发时机与末期巩固冻结窗
由 `train_online._should_compile_round()` 控制：
- **冷启动立即编译**：当尚无档案且已有新证据到达时立即编译；
- **事件与里程碑触发**：`ltm_dirty=True`、`shift_detected=True`，或处于里程碑轮次 `{4, 8, 14, 22, 32, 40, 50, 65, 80, freeze_round}` 且存在新反馈时触发；
- **末期巩固冻结窗**：当 `round_idx > max_rounds - max(8, max_rounds // 5)`（50 轮任务即 R40 之后）冻结周期与脏标重编译，确保终态档案在最后阶段获得充足的 LoRA 蒸馏步数。

### 3.2 多候选生成与在位稳定性保留
本地冻结基座（`disable_lora`）基于 LTM 核心规则与行为证据短语生成 $K=4$ 份候选（1 份贪婪 + 3 份 `temperature=0.6, top_p=0.9`），强制通过 `parse_and_validate_rubric` 结构校验（`3–4` 条英文 `- ` 规则、`≤ 100` tokens、事实保真护栏、无 `_META_PROMPT_LEAK_RE` 元泄漏）。若当前已有合法在位档案 `current_rubric`，一并纳入候选池参与同台打分，且在 `not ltm_dirty` 时给予 `incumbent_bonus = 0.15` 以抑制无谓抖动。

### 3.3 0-API 三维可教性探针与诊断驱动重写
构造分层探测缓冲池 $\mathcal{B}_{\text{probe}}$（`max_probe_items = 16`，早期半窗 + 近期半窗；`HelpSteer2` 缺失正样本时由本地冻结基座批量生成轻量修订 $y_i^+$，与 `PRELUDE` 编辑对共用同一套成对接口），纯前向计算三项指标：

1. **成对轨迹优势判别力 $\mathcal{M}_{\text{adv}}(P_u)$**：
   $$\mathcal{M}_{\text{adv}}(P_u) = \frac{1}{|\mathcal{B}_{\text{pair}}|} \sum_{i \in \mathcal{B}_{\text{pair}}} \Big[\bar{A}(y_i^+ \mid x_i, P_u) - \bar{A}(y_i^- \mid x_i, P_u)\Big]$$
   其中 $\bar{A}(y \mid x, P_u) = \frac{1}{|y|} \sum_{k=1}^{|y|} \big(\log q(y_k \mid x, P_u, y_{<k}) - \log \pi_{\theta_0}(y_k \mid x, y_{<k})\big)$。
2. **高熵无效扩散惩罚 $\mathcal{M}_{\text{ent}}(P_u) \in [0, 1]$**：统计自教师相对基座的绝对对数优势 $|\Delta_{i,k}|$ 落在基座熵最高 Top-10% token 集合 $\mathcal{T}_{10\%}$ 中的质量占比，惩罚在无关高熵词位制造噪声梯度的规则。
3. **语义覆盖与行为控制校准 $\mathcal{M}_{\text{ctrl}}(P_u) = 0.5\, C_{\text{sem}}(P_u) + 0.5\, C_{\text{dist}}(P_u)$**：
   - **语义覆盖含木桶短板**：$C_{\text{sem}} = 0.5\,\bar{C}_{\text{sem}} + 0.5\,\min_r c_r$，以 `Qwen3-Embedding-0.6B` 逐条检查核心 LTM 维度覆盖度（短板下限 `theta_cov = 0.55`）；
   - **分布控制探针 $C_{\text{dist}}$**：在最近 `max_dist_queries = 4` 道题上运行冻结自教师采样，针对精简偏好检测早停率 `teacher_eos_rate`（门槛 `≥ 0.25`），针对列表偏好检测项目符号触发率。

候选池经 min-max 标准化后按 $S_{\text{distill}} = \tilde{\mathcal{M}}_{\text{adv}} - 0.5\,\tilde{\mathcal{M}}_{\text{ent}} + 1.0\,\tilde{\mathcal{M}}_{\text{ctrl}}$ 排序，并执行门控检验（$\mathcal{M}_{\text{adv}} > 0$、$\mathcal{M}_{\text{ent}} \le 0.45$、$C_{\text{sem}}^{\min} \ge 0.55$、精简任务 `teacher_eos_rate ≥ 0.25`）。若最优候选未过门控，则拼接结构化失败诊断执行 **1 轮定向重写**（`rewrite_candidates = 2`）并合池重评；若全部格式非法则确定性回退至 LTM 核心规则。

最终输出置信门控权重 $w(P_u^*)$（见 [compiler.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/compiler.py#L862-L866)）：
- 通过全部门控：$w(P_u^*) = \mathrm{clip}(0.65 + 0.35\,\mathcal{M}_{\text{ctrl}},\; 0.45,\; 1.0)$
- 未完全通过门控：$w(P_u^*) = \mathrm{clip}(0.20 + 0.25\,\mathcal{M}_{\text{ctrl}},\; 0.20,\; 0.45)$（纯回退时为 `0.35`）

> **实验收口说明**：M1a 实测 `smooth_gates=True` 未带来正向增量，故保持 `smooth_gates=False`。

---

## §4 冻结版 `Pref-SDPO (E)` 在线自蒸馏与零提示部署

### 4.1 跨家族模板契约与自然 EOS 掩码（M1g 修复并锁定）
实现位于 [pref_sdpo/templates.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/templates.py)，彻底摆脱硬编码特殊 token 字符串：

| 基座模型 | 注册键 | 模板调用要求 | 助手结束符 | 自然 EOS 监督范围 |
|---|---|---|---|---|
| **`Qwen2-7B-Instruct`** | `qwen2_7b` | `apply_chat_template(..., add_generation_prompt=...)` | `<\|im_end\|>` + `\n` | 截去尾随 `\n`，命中自然 EOS 时保留 `<\|im_end\|>` |
| **`Qwen3-8B`** | `qwen3_8b` | **强制 `enable_thinking=False`** + `assert_no_thinking_leak` | `<\|im_end\|>` + `\n` | 截去尾随 `\n`，命中自然 EOS 时保留 `<\|im_end\|>` |
| **`Llama-3.1-8B-Instruct`** | `llama31_8b` | `pad_token_id` 回退至 `eos_token_id` | `<\|eot_id\|>`（无 `\n`） | 命中自然 EOS 时保留至 `<\|eot_id\|>`，严禁多切 1 token |

- **自然 EOS 掩码修复（`resolve_include_eos`，M1g 固化）**：M1g D1 审计发现旧版代码对截断序列（约占教师 49.7%、学生 54.7%）无条件补入伪 `<|im_end|>`。现已在 [templates.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/templates.py#L136-L149)、[batched_ops.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/batched_ops.py#L293-L530) 与 [baselines.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/baselines.py) 全链路修复：**仅当 `eos_hit=True`（或未触及 `max_new_tokens` 上限）时 `include_eos=True`**，被截断回答不再引入伪早停监督。

### 4.2 混合支撑轨迹与回放机制
- 每轮优化由当前轮样本 + 从历史经验池随机采样的 `replay_k = 3` 条样本组成批次（每轮执行 `steps_per_round = 3` 次更新）。
- 每条样本配对两路轨迹：
  1. **自教师支撑轨迹 $y^{\text{tea}}$**：冻结基座带当前编译档案 $P_u^*$ 生成，为冷启动及反先验约束提供高偏好密度支撑；
  2. **缓存历史学生轨迹 $y^{\text{stu}}$**：**直接复用在线交互阶段学生已生成的回复并缓存入经验池**，不在每个优化步前重复在线重采样（M1d 已证实步级重生成 `OnlineFresh` 带来 11.6×+ 生成开销且无可靠增益）。
- 训练循环内冻结基座前向去重合批计算（同一 `full_ids` 仅前向一次），通过 `disable_lora` 同时产出参考 logits 与教师 logits，0 额外基座显存。

### 4.3 冻结目标函数：`Mixed50JSD_TeacherKL`（`Pref-SDPO (E)`）
在每个有效回答序列上，计算 `float32` 精度的 `Top-100 Mixture JSD`（取混合分布 $0.5(p_S + p_T)$ 的 Top-100 词元 + 尾概率桶，避免低概率截断偏差，实现见 [losses.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/losses.py#L12-L66)）：

$$\mathcal{L}_{\text{JSD}}^{\text{mix}}(\Delta\theta) = 0.5\, \mathcal{L}_{\text{JSD}}^{\text{Top-}100}\!\big(\pi_\theta \| q_{P_u^*} \mid y^{\text{tea}}\big) + 0.5\, \mathcal{L}_{\text{JSD}}^{\text{Top-}100}\!\big(\pi_\theta \| q_{P_u^*} \mid y^{\text{stu}}\big)$$

叠加**仅作用于教师轨迹的任务 KL** 与**通用锚定 KL**：

$$\mathcal{L}_{\text{total}}(\Delta\theta) = s_{\text{jsd}} \cdot w(P_u^*) \cdot \mathcal{L}_{\text{JSD}}^{\text{mix}}(\Delta\theta) + \beta_{\text{kl}}\, \mathcal{L}_{\text{KL}}^{\text{Top-}100}\!\big(\pi_\theta \| \pi_{\theta_0} \mid y^{\text{tea}}\big) + \beta_{\text{anc}}\, \mathbb{E}_{x_{\text{anc}} \sim \mathcal{D}_{\text{anc}}}\!\Big[\mathcal{L}_{\text{KL}}^{\text{Top-}100}\!\big(\pi_\theta \| \pi_{\theta_0} \mid x_{\text{anc}}\big)\Big]$$

**冻结核心超参表（`Pref-SDPO (E)`）**：

| 维度 | 参数名 | 冻结正式值 | 说明与代码兼容性备注 |
|---|---|---|---|
| 记忆后端 | `memory_backend` | `evidence_dual_store` | M0 锁定；`evidence_guard=False`、`strict_semantics=False` |
| 师生 JSD 配比 | `teacher_support_weight` | **`0.5`**（50% 教师 + 50% 学生） | M1b/M1c/M1f 锁定；*注：旧代码 dataclass 默认值保留 `0.7` 以兼容历史单测，正式运行须显式设 `0.5`* |
| 任务 KL 作用域 | `task_kl_scope` | **`teacher_only`** | M1c 锁定（剔除学生 KL）；*注：旧代码默认值保留 `all` 以兼容历史单测，正式运行须显式设 `teacher_only`* |
| JSD 缩放与加权 | `jsd_scale` / `weighting` / `topk` | `2.0` / `uniform` / `100` | M1a 否决 `disagreement` 加权；全 `float32` 计算 |
| 置信门控 | `confidence_weighting` | `True`（$w(P_u^*) \in [0.20, 1.0]$） | 由 `DistillabilityCompiler` 输出 |
| 正则系数 | `beta_kl` / `beta_anc` | `0.015` / `0.03` | 锚定池为与测试集零重叠的 `data/UltraFeedback_ultrachat.json` |
| 课程 / 重采样 | `progressive` / `dynamic_resampling` | `False` / `False` | M1d/M1e 正式否决，直接复用缓存学生轨迹 |
| LoRA 规格 | `lora_r` / `lora_alpha` / `lora_dropout` | `8` / `16.0` / `0.05` | 全部 Decoder 层 `q/k/v/o/gate/up/down_proj`，`float32` 存储 |
| 优化器与调度 | `lr` / `weight_decay` / `grad_clip` | `5e-5` / `0.01` / `1.0` | `AdamW`，10 步线性 Warmup + 余弦衰减至 `0.2×lr` |
| 在线更新节奏 | `steps_per_round` / `replay_k` | `3` / `3` | `HelpSteer2` 50 轮；`PRELUDE` 40/50 轮 |
| 生成长度与 EOS | `max_new_tokens` / `resolve_include_eos` | 主训练与主评测 `256`（附 `512` 评测对照） | 启用自然 EOS 掩码，截断序列不补伪 EOS |

### 4.4 无损零提示合并部署（`merge_lora_fp32`）
训练完成后调用 [lora.py](file:///data/zhujiajun/PLLM-TTA/Pref-SDPO/pref_sdpo/lora.py#L61-L73) 的 `merge_lora_fp32()`：
$$W_{\text{merged}} = \mathrm{cast}_{\text{bf16}}\!\left(W_{\text{base}}^{\text{fp32}} + \frac{\alpha}{r} B^{\text{fp32}} A^{\text{fp32}}\right)$$
在 `float32` 下精确累加后转回 `bfloat16`，避免 `bf16` 原地加法 ULP 量化损失。部署推理时仅传入裸查询 $x$，彻底卸载 $P_u^*$。

---

## §5 实验收口路线图与已否决分支归档（M0–M1g）

本框架的每一项保留与简化均对应有据可查的实卡对照结论（`Qwen2-7B-Instruct` 开发集，严守未触碰 447 题正式留出集纪律）：

| 阶段 | 检验核心问题 | 关键量化证据 | 框架定型裁决 |
|---|---|---|---|
| **M0** | 记忆后端二选一（0-API 复验 S1/S3/S4A） | `evidence_dual_store` 唯一全过硬门槛（`Macro=0.6975`, 0 误触发, 0 `EOS<0.05`）；`anti_drift_m3_shift` 静态误触发 18 次 | **锁定 `evidence_dual_store`** |
| **M0b–M0g** | 单卡 H100 利用率、合规与数值等价性 | 常驻 6/8 槽 + `torch.bmm` + 双波次 API 重叠将利用率从 `45.6%` 抬升至 **`70%–95%`**，合批与串行误差 `< 1e-5` | **锁定常驻合批执行底座** |
| **M1a (V4)** | `evidence_guard` / `disagreement` / `smooth_gates` | `evidence_guard` 致 `2D -2.31`；`disagreement` 相对随机权重仅 `+0.56`；`smooth_gates` 未过门禁 | **No-Go 止损**，剔除三项启发式微调 |
| **M1b** | 固定监督下 SFT (`A`) vs 教师 JSD (`B`) vs 混合支撑 (`D`/`D50`) | `B − A = -0.25`（纯换 JSD 无益）；`D50 − B` `4Mean +1.71`、`2D +0.96`（3/3 种子正），长度无漂移 | 确立**学生轨迹混合支撑**为主增益来源 |
| **M1c** | 2×2 因子拆解：学生 JSD ($J_S$) vs 学生 KL ($K_S$) | $\Delta_{\text{JSD}}$ `4Mean +1.93 / 2D +1.15`（占净增益 **112.7%**）；$\Delta_{\text{KL}}$ `4Mean -0.22 / 2D -0.19`（3/3 全负）；`E` 达全场最高 `4Mean 69.67` | **锁定 `task_kl_scope="teacher_only"`（`E` 组）** |
| **M1c-Decomp** | 长度/截断控制 + 单维 ArmoRM + 第三方 Pointwise 盲评（$\kappa=0.9646$） | OLS 控制长度/截断后 `E − B` 完整保留增益；EOS 完成子集 `2D` 领先 `+1.53 ~ +1.81`；`E` 在 `formal_concise` `JSR≥60` 达 `77.00%`（`+6.50 pp` vs `B`） | 排除长度伪影，定位 `256` 截断与复合瓶颈 |
| **M1d** | 动态重生成学生轨迹（`OnlineCached F` / `OnlineFresh G`）vs 固定缓存 `E` | `G − E` `4Mean -0.05`、`2D +0.36`（未过 `+0.50` 门槛），但额外生成 `6,984` 条回答（`11.6×+` 成本） | **保留缓存学生轨迹 `E`**，否决动态重采样 |
| **M1e** | 分阶段课程蒸馏（`Progressive J` / `Reverse K`）与端点 `StudentOnlyJSD (H)` | `J − I`（`4Mean -0.078`）与 `J − E`（`-0.066`）未过门禁；`H` 在原 200 题最高但截断升至 `54.0%` | 否决课程调度，单列 `H` 进入独立复验 |
| **M1f** | 400 题全新 `dev_v2` + 第三方独立盲评复验 `H vs E` | `dev_v2` 上 `H − E` 归零（`2D +0.027`，OLS **`-0.223`**），盲评 `brevity`/`JSR≥4`（`-3.17 pp`）/配对净胜率（`-4.42 pp`）全面劣于 `E`；**`E − B` 稳健保持 `2D +1.23 / 4Mean +1.72`（3/3 正）** | **`STOP_KEEP_E`：正式冻结 `Pref-SDPO (E)`** |
| **M1g** | EOS 监督审计 + 教师/Oracle 上界 + `256→512` 预算敏感性 | 检出截断伪 EOS 缺陷并修复；`formal_concise` 上 **`E (35.83%) ≈ Oracle_256 (36.00%)`** 且反超带档案教师（`29.17%`）；`creative_concise` 上 `Oracle_256` 仅 `6.50%`；`512` 使 EOS 率升至 `84%–91%` 且不反转排序 | 触发 7B 损失搜索收口，**转入双数据集主表与跨基座验证** |

---

## §6 对比基线体系与双数据集评测架构

依据 [Stage_M2a_dual_dataset_baselines/01_instruction.md](../experiment_steps/Stage_M2a_dual_dataset_baselines/01_instruction.md) 与 [baselines.py](../pref_sdpo/baselines.py)，正式主表（Table 1）采用精简聚焦的 **5 组严格零提示方法 × 3 基座（2 个模型家族）= 15 行**结构，避免将内部消融与不同反馈模态混入主表：

| 类别 | 方法标识 | 论文落位 | 在线交互模式 | 核心机制与对照意义 |
|---|---|---|---|---|
| 零训练下界 | `base` | **Table 1** | 无训练 | 冻结基座零样本生成（衡量绝对适应增益） |
| 受控监督模仿 | `teacher_sft` (`†`) | **Table 1** | 复用 `E` 教师示范 | 给定相同编译教师，验证直接 CE SFT 是否足够（隔离软分布自蒸馏增益） |
| 记忆驱动 SOTA | `grasp_rtv` | **Table 1** | **独立在线交互** | 开环总结记忆 + 本地冻结裁判 RTV 过滤 + 学生轨迹 Forward-KL + Anchor KL |
| 自蒸馏 SOTA | `mirror` | **Table 1** | **独立在线交互** | 适配在线任务的官方 `MIRROR` Eq. 3：启用 LoRA 的 `sg[π_θ]` 参考解自教师 + 自身学生轨迹纯 JSD（`PRELUDE` 用真实编辑作参考解；`HS2` 用本地冻结基座按批评修订生成参考解） |
| **本文方法** | **`pref_sdpo` (`E`)** | **Table 1** | **独立在线交互** | **证据增强双层记忆 + 闭环可教性编译 + `50/50` 混合支撑 JSD + `Teacher-only` KL + Anchor KL + 零提示合并** |
| 特权自教师参照 | `online_icl` | **Table 3 (2×2 内化分析)** | 复用 `E` 终态档案 | 0 训练推理带 $P_u^*$，与 `Base` / `Pref-SDPO (E)` / `Pref-SDPO + Profile` / `Oracle-ICL` 构成显式 vs 参数化内化分析 |
| 内部消融臂 | `teacher_only_jsd` | **Table 2a (`w/o Student JSD`)** | 复用 `E` 轨迹（仅 Qwen2） | 隔离学生轨迹 JSD 净贡献（移出主表，归入消融） |
| 标量偏好对照 | `online_dpo` | **附录 (Qwen2) + 非平稳转向** | 独立在线 A/B 选择 | 对比传统成对标量偏好优化（不同反馈模态，不占三基座主表） |

> 注：`gkd_style`（代码与单测保留）与 `hyp_reflect`（无官方开源代码且推理带记忆）不进入正式主实验矩阵。

**主评测指标、数据划分与统计口径（2026-12-25 终审修订锁定）**：
- **双数据集固定测试集**：`HelpSteer2` 固定 447 题官方留出集；`PRELUDE`（9 用户）采用**跨 seed 固定的每用户留出测试集（`test_seed=0`）**，仅按 `seed ∈ {42, 123, 456}` 随机抽样与打乱在线训练顺序，彻底消除测试集组成方差。
- **Table 1 七项核心指标**：`PRELUDE` 汇报 `Summ. Edit Cost (↓)`、`Email Edit Cost (↓)`、`Pref. Acc (↑)`；`HelpSteer2` 汇报 `Crea. (↑)`、`Conc. (↑)`、`2D IF (↑)` 及独立裁判复合联合满足率 **`2D JSR (↑)`**（`Quality` 纳入 Table 2a 与 Table 4；延迟/吞吐/盈亏平衡纳入 Table 4）。主预算 `HS2 / PRELUDE-Summ = 256`、`PRELUDE-Email = 384`，评测期 0 重训通过 `--eval_tag budget_512` 独立目录增补 `HS2 512` 敏感性对照。
- **跨家族隔离诚实边界**：模拟用户（OpenAI）与独立 LLM 裁判（DeepSeek Pointwise，消除 A/B 顺序/位置偏置，$\kappa = 0.9646$）对全部三基座严格跨家族隔离；自动奖励模型 `ArmoRM-Llama3-8B` 在 Qwen2/Qwen3 上跨家族、在 Llama-3.1 上同属 Llama 家族，由 DeepSeek 与双盲人工评测交叉核验。
- **严格统计检验与测试集防泄漏**：放弃 3-seed 均值 Bootstrap，统一采用**问题级聚类配对 Bootstrap**（`HelpSteer2`, $N=447$）与**用户-文档层级配对 Bootstrap**（`PRELUDE`）+ Holm 校正 + 3-seed `Mean ± Std` 与逐 seed 差值；正式留出测试集严格仅用于冻结确认，严禁参与任何基于性能的筛选或止损决策。

---

## §7 工程代码架构与单卡资源治理规范

### 7.1 核心目录与模块契约
```text
Pref-SDPO/
├── plan/
│   ├── technical_design.md               # 本文档（冻结框架设计规范）
│   └── main_table_experiment_plan.md     # Table 1 主表实验规划
├── pref_sdpo/
│   ├── templates.py                      # Qwen2/Qwen3(enable_thinking=False)/Llama-3.1 对齐与 resolve_include_eos
│   ├── memory.py                         # Evidence-Backed Dual-Store（默认）与历史对照记忆后端
│   ├── compiler.py                       # DistillabilityCompiler（K=4、三维探针、1轮诊断重写、置信门控）
│   ├── losses.py                         # float32 Top-K Mixture JSD、KL、长度归一化 DPO、探针底层原语
│   ├── lora.py                           # LoRALinear、disable_lora、batch_lora_adapters、merge_lora_fp32
│   ├── baselines.py                      # TABLE1_METHODS 9 组方法与 HypReflect 统一抽象
│   ├── batched_ops.py                    # 微批化去重前向/反向、AnchorResponseCache、自然 EOS 掩码与轨迹解耦损失
│   ├── resident_engine.py                # 单进程常驻多槽位合批引擎（HS2 8槽 / PRELUDE 6槽，2-Wave 异步 API 重叠）
│   ├── train_online.py                   # 单流训练参考实现与共享辅助函数（编排/调度/冻结窗/断点序列化）
│   ├── eval_main.py                      # 统一留出评测（gen_only / ArmoRM / bench_latency / 跨家族盲评）
│   ├── decomp_eval.py / blind_eval.py    # 长度分层 OLS 归因、单维 ArmoRM 与 0% 偏置 Pointwise 分解评测
│   ├── gpu_guard.py / gpu_slot.py / gpu_submit.py / gpu_compliance.py / guard_checkpoint.py
│   │                                     # Slurm 监督器、设备锁、静态合规扫描与原子断点提交
│   └── datasets.py / user_sim.py / replay.py / repro.py / summarize_table1.py
└── tests/                                # 全量 CPU 单元测试（覆盖模板、记忆、编译、损失、常驻合批、双数据集基线与合规）
```

### 7.2 单卡高利用率与运行治理硬约束（M0b–M0g 固化）
1. **统一提交与静态门禁**：所有 GPU 作业必须通过 `pref_sdpo.gpu_submit.submit_job` 提交（携带 `PREF_SUBMIT_EXCLUDE=gpu04`），提交前必须全通 `python -B -m pref_sdpo.gpu_compliance`、`pytest Pref-SDPO/tests` 与脚本 `bash -n`，并核查磁盘配额（`/data/zhujiajun ≤ 300G`、`/data2/zhujiajun ≤ 3TB`）。
2. **强制常驻合批与槽位下限**：所有生产训练与生成统一经 `resident_engine` + `batched_ops` + `batch_lora_adapters` 执行；`HelpSteer2` 固定 `--num_slots 8`、`PRELUDE` 固定 `--num_slots 6`，保持双波次异步 API 重叠（`wave_cap = (num_slots + 1) // 2`），单方法运行亦须凑满并发槽位。
3. **显存黄金带与零高频清池**：微批上限锁定 `max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`，冻结分支响应切片 `.clone()` 后立即 `del logits`；严禁训练期常驻加载 `ArmoRM`、严禁常驻循环内高频调用 `torch.cuda.empty_cache()`；外部裁判全部在 CPU 节点与 `--eval_mode gen_only` 解耦运行。
4. **原子断点与竞态防护**：每 10 轮及安全暂停（退出码 `75`）将 CPU 快照写入独立代目录并逐文件 SHA-256 校验，以原子替换 `resume_state.json` 为提交点；读取 `_gpu_guard/` 状态文件一律使用带重试的 `gpu_guard.read()`。
