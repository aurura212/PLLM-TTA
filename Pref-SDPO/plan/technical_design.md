# `Pref-SDPO`（暂定名）技术细节设计文档

> **工程定位与边界声明**：
> - **`Pref-SDPO` 为暂定工程名称**，不代表最终论文对外命名。
> - 本设计的所有新代码统一存放在 `d:\USTC\科研\研究方向\PLLM\PLLM-TTA\Pref-SDPO\`；由于目录名含连字符无法直接作为 Python 包导入，可导入代码包统一置于 `Pref-SDPO/pref_sdpo/`，设计文档与实验计划置于 `Pref-SDPO/plan/`。
> - **严格零入侵原则**：严禁修改既有基线文件 `imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*` 与 `tta_sdpo/*`（新模块可独立实现或只读复用其中的纯函数工具）。

---

## §0 核心技术路线总览

模型由两大紧密耦合的技术支柱构成，解决**无 Oracle Rubric 真实在线交互场景**下“文字偏好记忆如何无损编译为零提示个性化策略”的核心问题：

1. **训练侧（去话题结构化记忆 + 闭环可教性编译）**：对原始异构反馈去噪、去话题提炼、跨题巩固与冲突更新，生成保留高保真操作措辞的结构化偏好记忆；在送入自蒸馏前，经**学生轨迹三维可教性探针 + 诊断驱动闭环重写**，将“对人类可读的笔记”编译为“对自教师概率分布可教的黄金准则 $P_u^*$”。*(注：经 **Stage M0 0-API 头对头复验**对比 `Evidence-Backed Dual-Store` 与 `Anti-Drift M3-Shift` 及历史对照，**`Evidence-Backed Dual-Store`（`--memory_backend evidence_dual_store`）唯一全项通过硬门槛并已正式锁定为主模型默认记忆架构**，详见 §2.3。)*
2. **参数侧（在线混合支撑 SDPO-LoRA + 零提示合并部署）**：冻结基座权重，仅通过共享权重的自教师（`disable_lora`）在**学生 on-policy 轨迹与教师轨迹的混合支撑**上执行含 `<EOS>` 的 `Top-K Mixture JSD` 蒸馏与 `Anchor-KL` 通用保真，在线更新极轻量 LoRA（$r=8$），并在推理期通过 `merge_lora_fp32` 无损合并，彻底卸载文本记忆提示，实现**零偏好提示开销、超越多维冲突 ICL** 的单次前向推理。

```mermaid
flowchart LR
    F["在线反馈流<br/>(PRELUDE编辑 / NLF批评)"] --> E["§2 去话题抽取/改写<br/>(Critique / Edit-Diff 双模)"]
    E --> DS["§2 结构化偏好记忆<br/>(Stage M0 已锁定: Evidence-Backed Dual-Store)"]
    DS --> C["§3 多候选编译 K=4<br/>(3-4条, ≤100 tok, 事实护栏)"]
    C --> P["§3 学生轨迹三维可教性探针<br/>M_adv / M_ent / M_ctrl (0 API)"]
    P -- "不达标: 失败诊断" --> RW["§3 1轮诊断驱动重写"] --> P
    P -- "达标: P_u*" --> T["§4 共享基座自教师 q(·|x, P_u*)<br/>(disable_lora, 零额外显存)"]
    T --> SDPO["§4 混合支撑 Top-K JSD + Anchor-KL<br/>在线更新 LoRA (r=8)"]
    SDPO --> DEP["§4 merge_lora_fp32<br/>零偏好提示高速推理"]
```

---

## §1 问题形式化与核心动机（Open-Loop Distillability Gap）

### 1.1 统一在线交互协议形式化
针对第 $t = 1, \dots, T$ 轮到达的用户查询 $x_t$，设基座策略为 $\pi_{\theta_0}$，用户专属轻量低秩增量为 $\Delta\theta_t$，当前学生策略为 $\pi_{\theta_t}(y \mid x_t) \triangleq \pi_{\theta_0 + \Delta\theta_t}(y \mid x_t)$。**训练采集与最终评测均对学生严格隐藏用户真实偏好**（仅输入任务本身 $x_t$）。本设计统一两类真实在线反馈接口：

1. **隐式用户编辑流（`PRELUDE` 协议）**：学生给出初稿 $y_t \sim \pi_{\theta_t}(\cdot \mid x_t)$ 后，用户决定是否接受，若不满意则给出改写文本 $y_t^{\text{edit}}$（对应编辑成本 $c_{\text{edit}}(y_t, y_t^{\text{edit}})$）。当 $y_t^{\text{edit}} \neq y_t$ 时，反馈信号为对比编辑对 $f_t = (y_t, y_t^{\text{edit}})$。
2. **显式自然语言批评流（`HelpSteer2` 协议）**：学生给出单条回复 $y_t \sim \pi_{\theta_t}(\cdot \mid x_t)$ 后，用户返回一句自然语言批评 $f_t = c_t$（0 A/B 额外查询开销）。

目标是在线维护符号记忆状态 $\mathcal{M}_t$ 与参数状态 $\Delta\theta_t$，使终态零提示模型 $\pi_{\theta_0 + \Delta\theta_T}(\cdot \mid x)$ 在未见查询上最大化隐藏多维偏好的期望效用，同时保持基座通用事实与推理能力不发生退化。

### 1.2 为什么现有“开环文本记忆 + SDPO”会失效？
既有工作（如 `GRASP`、`HypReflect`）将“归纳文本记忆 $\mathcal{M}_t \to P_u^{(t)}$”与“自蒸馏 $\mathcal{L}_{\text{SDPO}}(P_u^{(t)})$”当作单向开环流水线，存在三层结构性断层：

1. **语义可读性 $\neq$ 分布可教性（Text-to-Logit Distillability Gap）**：人类视角语义几乎等价的两条准则，在冻结自教师 $q(\cdot \mid x, P_u)$ 上诱发的词元级概率偏移可以相差一个数量级。例如反先验精简任务中，含 `"lists"` 的准确摘要反而激活教师列举惯性，导致 `<EOS>` 早停概率接近 `0`；部分抽象准则还会把大部分优势质量洒在无关高熵 token 上（`2608.09263`），产生噪声梯度。
2. **单题细节泄漏与虚假置信度（`Kim et al., 2603.24472`）**：若记忆未严格去话题，自教师看到了推理期学生无法从 $x$ 推导出的局部内容要求，学生就会被迫模仿“过度自信断言无支撑属性”，放大幻觉。
3. **推理期保留文本记忆的指令竞争瓶颈（vs. `Online-ICL` / `HypReflect`）**：当用户偏好跨多维且相互冲突（如 `creative + concise`）时，将文本记忆留在推理 Prompt 中会引发注意力槽位竞争与延迟上升；而 `HypReflect` 因单侧蒸馏 logit 差距过大被迫把假设留给学生，无法实现真正的零提示参数化。

---

## §2 去话题双层偏好记忆架构（Topic-Agnostic Dual-Store Memory）

该模块继承并扩展自 `tta_sdpo/preference_memory.py` 中的 `DualStoreMemory`，全部由**本地冻结基座（`disable_lora`）与本地轻量嵌入模型 `Qwen3-Embedding-0.6B` 执行，0 外部 API 消耗**。

### 2.1 双模式去话题原子规则抽取
本地冻结基座每轮从反馈 $f_t$ 中抽取 $1\text{--}2$ 条去话题（Topic-Agnostic）、单条 $\le 15$ 词的原子风格/结构/语气规则，强制剥离所有具体话题实体名词（如地名、菜品、产品名、单题安全细节等）：

* **模式 A：自然语言批评抽取模板（`Critique-Extract`）**：
  - 输入：单轮批评 $c_t$。
  - 输出：1–2 条以 `"- "` 开头、剥离具体题材的通用风格/结构/长度/语气规则。
* **模式 B：隐式用户编辑对比抽取模板（`Edit-Diff-Extract`，用于 `PRELUDE`）**：
  - 输入：$(x_t, y_t, y_t^{\text{edit}})$（当编辑发生且归一化编辑距离 $> \epsilon_{\text{min}}$ 时触发；若模型回复被原样接受，则跳过抽取但记为当前激活规则的正向支撑轮次）。
  - 提示要求：仅对比 $y_t^{\text{edit}}$ 相对 $y_t$ 在**行文语气、结构格式、受众视角、篇幅节奏、修辞习惯**上的系统性改动，禁止抄录文章具体事件或邮件专有名词，输出 1–2 条通用原子规则。

### 2.2 STM $\rightarrow$ LTM 巩固与逐条冲突处理
抽取出的每条原子规则 $a$ 经 `Qwen3-Embedding-0.6B`（last-token pooling + $L_2$ 归一化）编码为 $e(a) \in \mathbb{R}^d$：

1. **长期记忆强化检查**：先与现有 $\text{LTM}$（容量上限 $C_{\text{LTM}} = 5$，**不做时间衰减**，从根本上免疫在线后期“残差批评漂移”）逐条计算余弦相似度。若 $\max_{r \in \text{LTM}} \cos(e(a), e(r)) \ge \theta_{\text{merge}} = 0.78$，仅累加该核心规则的支撑计数 `support_count += 1`，不新增条目。
2. **短期缓冲聚类（`STM`）**：否则与 $\text{STM}$（FIFO 容量上限 $C_{\text{STM}} = 10$）匹配；若 $\cos \ge 0.78$ 且当前问题 $x_t$ 未计入过该条目，则跨题计数 `count += 1`（**严禁同一问题重复刷计数**，过滤单题偏执噪音）；否则新插入 $\text{STM}$ 尾部，超容时 FIFO 淘汰最老低频条目。
3. **跨题频次晋升与逐条互斥替换**：当 $\text{STM}$ 某条目满足 `count >= c_promote`（`HelpSteer2` 50 轮默认 $c_{\text{promote}} = 3$；`PRELUDE` 单角色多文档长流按总轮次自适应设 $c_{\text{promote}} = 2$ 或 $3$）时晋升入 $\text{LTM}$。晋升瞬间由本地冻结基座执行**逐条互斥判定（`REPLACE k` vs `NONE`）**：
   - 若新规则与 $\text{LTM}[k]$ 为同一维度直接相反极性（如“详细展开” vs “极简两三句”），**仅原地替换第 $k$ 条**并标记旧偏好关联样本在后续重蒸馏中降权，其余正交维度（如 `formal`）无损保留；
   - 若不互斥（含存在张力但需协同满足的多维组合，如 `creative` + `concise`），则作为独立条目共存于 $\text{LTM}$；若超出 $C_{\text{LTM}}$ 则淘汰最小 `support_count` 条目。

### 2.3 Stage 2-2 历史隐患与 Stage M0 0-API 架构二选一候选设计
回查 `tta_sdpo/plan/record_phase_2_stage2.md` 与 `tta_sdpo/preference_memory.py` 的历史实测，直接照搬老版 `Dual-Store` 或老版 `M3-Shift` 均存在明确短板：
- **老版 `Dual-Store` 的两大工程 Bug**：
  1. **二次有损压缩（导致 S4A `Verified M3` 四组全输）**：老版先将反馈硬压为 `<15 words` 短句再丢弃原始措辞，导致如 *"3–4 sentences, stop immediately"* 等触发早停的强操作措辞被压没，仅剩空洞的 *"Be concise"*，`EOS` 掉零；
  2. **LTM 槽位被单维挤占（导致 S3 局部转向 `r080/r100` 崩盘）**：`LTM` 上限 5 条且按 `support_count` 淘汰；当某维度（如 `concise`）连续来批评时，多个措辞略异的精简变体挤占 3–4 个槽位，把原本的 `formal` 挤出 `LTM`，致使 `formal IF` 跌至 `0.4584`、平均词数塌缩至 33 词。
- **老版 `M3-Shift` 的缺陷**：在静态流中因单轮 7B 易误判 `CONTRADICT` 触发 5–10 次误重置，导致 `creative` 从 `0.72` 跌至 `0.5851`。

因此，本设计在 `pref_sdpo/memory.py` 中并行实现两个升级候选架构，并于 **Stage M0 通过 0-API 离线复验（复用 Stage 2-2 S1/S4A/S3 真实日志）同台裁决并锁定唯一主记忆后端**：

* **候选 A（推荐默认）：`Evidence-Backed Dual-Store`（证据增强型双层记忆）**
  1. **行为证据挂载（修 S4A 二次失真）**：每个 `LTM` 槽位除浓缩原子规则外，额外保留 **1–2 条去话题的行为证据短语**（保留 *"limit to 3–4 sentences"*、*"use bullet points"* 等可操作措辞，仅剥离题材实体）；编译器输入为“LTM 核心规则 + 行为证据短语”，不再丢失强分布控制信号。
  2. **同维语义归并防挤占（修 S3 槽位崩盘）**：入库与晋升时按语义维度归并同维微调变体至已有同维槽位（更新证据短语而非重复占用新 `LTM` 槽位），确保正交维度（如 `formal`）不被单一高频维度挤出。
  3. **联动编译器短板检测**：配合 §3.2 的 $\min C_{\text{sem}}$（木桶短板覆盖率）强制防止编译漏掉任一既有 LTM 维度。
* **候选 B：`Anti-Drift M3-Shift`（抗漂移自适应锚点窗）**
  1. **去话题单句改写前置**：每轮原始反馈先经本地冻结基座去话题改写为 1 句完整行为约束（避免 `PRELUDE` 长文编辑爆窗及单题实体噪声泄漏）再进入锚定滑窗。
  2. **防误重置双门控**：将转向判定由“单轮 7B 二分类”升级为**嵌入余弦反极性/语义冲突校验 + 连续多轮确认门控**，将静态流误触发压至 `0`，同时保留锚点滑窗丰富的原始操作上下文。

> **Stage M0 正式锁定裁决（2026-12-10）**：在 `Stage_M0_infra_and_smoke` 的 S1（静态防误触发）、S4A（闭环编译）与 S3（局部转向）同台 0-API 复验中，**候选 A（`evidence_dual_store`）是唯一全部通过三项硬门槛的架构**（`Macro = 0.6975`；S1 `False Shifts = 0`, `Noise Leak = False`, `S1 Mean IF = 0.6837`；S3 `R80/R100 Formal = 0.7311 / 127.6w`, `FC = 0.7528`；S4A `Mean IF = 0.6558`, 0 例 `EOS < 0.05`），而候选 B（`anti_drift_m3_shift`）因 S1 误触发 18 次及 S3 R80 塌缩未通过门禁。**正式锁定 `evidence_dual_store` 为主模型默认记忆后端**（`train_online.py` 默认 `--memory_backend evidence_dual_store`），并在 M0 实测中巩固了以下配套工程定型：
> 1. **多轴精确归并防吞噬**：抽取与入库阶段通过 `infer_rule_axes` 与 `axes` 精确集合匹配记录多正交维度，防止 `concise` 优先匹配吞并 `formal` 槽位；过滤提示 `Rule:`/`Evidence:` 及 `tokens` 字样元泄漏；
> 2. **正式-简洁双维编译器校准**：`DistillabilityCompiler` 探测生成窗口设为 `180` tokens（`wants_formal=True`），纳入在位 `current_rubric` 单调稳定性保留，并在 `wants_formal and wants_concise` 共现时激活 `formal_bullet_fragmentation` 门禁引导完整散文句式。
>
> **Stage M1 V2 修订锁定（2026-12-12，基于 M1.1 R50 审计 `112535` 与 V2 R50 试点 `112837`）**：
> 1. **记忆与编译器鲁棒性加固**：`memory.py` 新增 `strip_source_proper_names` 拦截原题/改稿专名实体泄漏并从 `_FORMAL_CUE_RE` 剔除 `objective`；`compiler.py` 对 `formal_bullet_fragmentation` 与散文门禁增加 `not wants_bullets` 保护（防误伤 `PRELUDE` 要点型用户），移除 `"under 65 words"`/`'starting with "- "'` 模板元泄漏并新增 `meta_prompt_leak` 拦截，`_prepare_probe_pairs` 改为早期+近期分层探针窗且稳定期 `incumbent_bonus = 0.15`；
> 2. **50 轮快速内化校准**：`HelpSteer2` 对齐 `PRELUDE` 统一为 **50 轮**交互预算，混合支撑默认 `teacher_support_weight = 0.7`（`0.7 tea + 0.3 stu`）、`jsd_scale = 2.0`、`lr = 5e-5`、`steps_per_round = 3`（实测 50 轮 `Pref-SDPO` 4-Mean 达 `68.75`，4/4 全任务零提示反超 `Online-ICL` `68.17` 与同预算 `Teacher-SFT` `66.78`）。

---

## §3 面向学生轨迹分布可教性的闭环记忆编译器（核心创新）

本节将文本记忆编译从“单向开环总结”升级为**面向学生与历史轨迹分布的闭环反馈编译系统**（`Closed-Loop Distillability Compiler`），替代 GRASP 仅看教师单次回答的被动 RTV 过滤。

### 3.1 触发时机与多候选生成
当 `ltm_dirty == True`（有新晋升或替换）或达到冷启动/周期编译节点（如 `HelpSteer2` 前期轮次 `r in {4, 8, 14, 22, ...}`；`PRELUDE` 每发生 $\Delta = 3\text{--}5$ 次有效编辑）时，将 $\text{LTM}$ 核心规则（不足 2 条时辅以最高频 $\text{STM}$ 规则）送入本地冻结基座，生成 $K = 4$ 份候选准则集 $\{P_u^{(1)}, \dots, P_u^{(4)}\}$（1 份贪婪 + 3 份 `temperature=0.6, top_p=0.9`）：
* **硬结构约束**：严格 `3–4` 条英文规则、总长度 $\le 100$ tokens、不得出现单题实体词，且默认附加事实保真护栏（*"On factual or objective questions, remain accurate and never fabricate brands, names, or facts."*）；
* 若存在多维张力规则（如同时要求风格与简洁），编译提示显式要求给出**协同折中表达**（如何同时满足而不互相抵消）。

### 3.2 学生轨迹三维可教性探针（0 外部 API）
构造本地历史探测缓冲池 $\mathcal{B}_{\text{probe}}$（优先抽取近期已收集的真实交互三元组 $(x_i, y_i, f_i)$，最多取最近 $N_{\text{probe}} = 16$ 条，含编辑对比对或单回复批评）。利用当前学生策略 $\pi_\theta$（或历史样本）与共享权重自教师 $q(\cdot \mid x, P_u)$ 做纯前向打分，计算以下 3 个严格对齐的探针指标：

1. **轨迹优势判别力 $\mathcal{M}_{\text{adv}}(P_u) \in \mathbb{R}$**：
   - 当缓冲池存在对比对 $(y_i^+, y_i^-)$（如 `PRELUDE` 中的 $(y_i^{\text{edit}}, y_i)$）：
     $$\mathcal{M}_{\text{adv}}(P_u) = \frac{1}{|\mathcal{B}_{\text{pair}}|} \sum_{i \in \mathcal{B}_{\text{pair}}} \Big[ \bar{A}(y_i^+ \mid x_i, P_u) - \bar{A}(y_i^- \mid x_i, P_u) \Big]$$
     其中均值对数优势 $\bar{A}(y \mid x, P_u) \triangleq \frac{1}{|y|} \sum_{k=1}^{|y|} \big(\log q(y_k \mid x, P_u, y_{<k}) - \log \pi_{\theta_0}(y_k \mid x, y_{<k})\big)$。
   - 当缓冲池为纯单回复批评流 $(x_i, y_i, c_i)$（如 `HelpSteer2`）：固定由**本地冻结基座**（`disable_lora`，0 外部 API）基于 $(x_i, y_i, c_i)$ 快速生成 1 条满足批评改进方向的轻量修订对照 $y_i^+$，与原回复 $y_i^- = y_i$ 组成探测对 $(y_i^+, y_i^-)$，从而使 `PRELUDE` 与 `HelpSteer2` **完全共用同一套成对优势公式** $\bar{A}(y_i^+ \mid x_i, P_u) - \bar{A}(y_i^- \mid x_i, P_u)$。

2. **高熵无效扩散惩罚 $\mathcal{M}_{\text{ent}}(P_u) \in [0, 1]$**（呼应 `2608.09263`）：
   在学生采样/历史轨迹 $y_i$ 上，计算每步学生基座熵 $H_k = \mathcal{H}(\pi_{\theta_0}(\cdot \mid x_i, y_{i,<k}))$ 与特权优势幅值 $|\Delta_k| = |\log q(y_{i,k} \mid x_i, P_u, y_{i,<k}) - \log \pi_{\theta_0}(y_{i,k} \mid x_i, y_{i,<k})|$。统计处于最高熵十分位（Top-10% 最高不确定 token 集合 $\mathcal{T}_{10\%}$）上的绝对优势质量占比：
   $$\mathcal{M}_{\text{ent}}(P_u) = \frac{\sum_{i} \sum_{k \in \mathcal{T}_{10\%}} |\Delta_{i,k}|}{\sum_{i} \sum_{k=1}^{|y_i|} |\Delta_{i,k}| + \varepsilon}$$
   $\mathcal{M}_{\text{ent}}$ 越高，说明 $P_u$ 越容易在无关高熵位置制造无意义梯度噪音，而非精准作用于风格/结构控制点。

3. **行为控制分布校准度与语义覆盖 $\mathcal{M}_{\text{ctrl}}(P_u) \in [0, 1]$**：
   - **语义覆盖率与木桶短板 $C_{\text{sem}}(P_u)$**：计算每条既有核心维度规则 $r \in \mathcal{R}_{\text{core}}$（`LTM` 条目或活跃锚点维度）与 $P_u$ 各分句的最大 `Qwen3-Embedding-0.6B` 余弦相似度 $c_r = \max_{s \in P_u} \cos(e(r), e(s))$，同时记录均值 $\bar{C}_{\text{sem}}$ 与**木桶短板最小维度覆盖 $C_{\text{sem}}^{\min} = \min_r c_r$**，令 $C_{\text{sem}}(P_u) = 0.5\, \bar{C}_{\text{sem}} + 0.5\, C_{\text{sem}}^{\min}$（防止编译漏掉核心维度，如 `formal_concise` 丢掉 `formal`）；
   - **关键控制分布对齐度 $C_{\text{dist}}(P_u)$**：从最近 $m=4$ 道历史题生成自教师采样（或前向 `<EOS>` 校准探针）：当记忆包含精简/早停需求时，检测自教师生成长度是否明显低于基座且 `<EOS>` 停止率 $\ge 0.25$（直接拦截 `concise_seed456` 类的“不早停”废规则）；当包含特定格式需求（如 bullet points / greeting）时，检测结构模式触发率。
   - 合并为 $\mathcal{M}_{\text{ctrl}}(P_u) = 0.5\, C_{\text{sem}}(P_u) + 0.5\, C_{\text{dist}}(P_u)$。

### 3.3 综合打分、门控与 1 轮诊断驱动闭环重写
对通过硬结构约束的候选集内指标做 min-max（或 z-score）标准化，计算综合可教性得分：
$$S_{\text{distill}}(P_u) = \tilde{\mathcal{M}}_{\text{adv}}(P_u) - \lambda_e \tilde{\mathcal{M}}_{\text{ent}}(P_u) + \lambda_c \tilde{\mathcal{M}}_{\text{ctrl}}(P_u), \qquad (\text{默认 } \lambda_e = 0.5,\; \lambda_c = 1.0)$$

选出得分最高者 $P_u^{\text{best}}$ 并做**可教性门控检验**：若同时满足（1）非对抗条件下 $\mathcal{M}_{\text{adv}} > 0$，（2）$\mathcal{M}_{\text{ent}} \le 0.45$，（3）所有核心维度满足木桶短板下限 **$C_{\text{sem}}^{\min}(P_u) \ge \theta_{\text{cov}}$** 且无控制分布失效（如早停任务自教师 `eos_rate == 0`），则直接验收 $P_u^* = P_u^{\text{best}}$。

**诊断闭环重写（Diagnostic Rewrite）**：若任一门控条件未通过，则自动拼接具体失败诊断条目（例如：*`[Diagnostic] Rule set fails to trigger early stopping (teacher eos_rate=0.00); replace abstract "succinct lists" with explicit sentence-count and stop instructions.`* 或 *`[Diagnostic] Missing LTM dimension: "formal tone".`*）反馈回本地编译提示，执行 **1 轮定向重写**（生成 $K'=2$ 个修正候选）并重新过探针打分，择优作为 $P_u^*$；若仍全部格式非法，确定性回退至 $\text{LTM}$ 原始原子规则列表，确保线上永不崩溃。

---

## §4 在线混合支撑 SDPO-LoRA 与零提示无损部署

### 4.1 跨家族通用对话模板与 `<EOS>` 对齐契约（极重要工程规范）
前期 `tta_sdpo/diag_teacher.py` 硬编码了 Qwen2 的 `<|im_end|>\n` 结尾检查，**无法直接运行于 `Qwen3-8B` 与 `Llama-3.1-8B-Instruct`**。在 `Pref-SDPO/pref_sdpo/templates.py` 中，必须重构通用 `align_response(tokenizer, family, user_text, response, include_eos=True)` 接口，显式支持三大基座：

| 基座模型 | 对话模板调用参数 | 助手回合结束序列（EOS token 界定） | `include_eos=True` 保留区间 |
|---|---|---|---|
| **`Qwen2-7B-Instruct`** | `apply_chat_template(..., add_generation_prompt=...)` | `<|im_end|>` + `\n` | 截去末尾 `\n`，保留 `<|im_end|>` 监督 |
| **`Qwen3-8B`** | **强制 `enable_thinking=False`**（消除 `<think>...</think>` 思考链对 token 长度、延迟与 KL 对齐的干扰） | `<|im_end|>` + `\n` | 截去末尾 `\n`，保留 `<|im_end|>` 监督 |
| **`Llama-3.1-8B-Instruct`** | `apply_chat_template(..., add_generation_prompt=...)` | `<|eot_id|>`（**无尾随 `\n`**） | 完整保留至 `<|eot_id|>` 为止（**严禁多切 1 token**） |

> 通用对齐算法：始终先 tokenize 不含助手回复的 `prompt_ids`（`add_generation_prompt=True`），再 tokenize 含完整助手回复的 `full_ids`（`add_generation_prompt=False`）；断言 `full_ids[:len(prompt_ids)] == prompt_ids`；通过检测 `tokenizer.eos_token_id` 在 `full_ids[len(prompt_ids):]` 中首次出现的位置精确切片到包含 1 个 EOS token 为止（`response_ids = full_ids[start : eos_pos + 1]`），从而彻底摆脱硬编码 token 字符串。

### 4.2 LoRA 注入与混合支撑轨迹构造
* **LoRA 规格**：全部 Transformer Decoder 层的 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`，秩 $r = 8$，$\alpha = 16.0$，`dropout = 0.05`，参数以 `float32` 保存并在前向与基座 `bfloat16` 对齐。
* **零显存翻倍自教师**：仅需加载 1 份冻结基座权重；通过 `disable_lora(model)` 上下文管理器切换出冻结基座参考分布 $\pi_{\theta_0}(\cdot \mid x)$ 与带 $P_u^*$ 的特权自教师分布 $q(\cdot \mid x, P_u^*)$。
* **混合支撑轨迹（`Mixed-Support Rollouts`）**：针对当前轮问题 $x_t$ 与从经验池随机抽取的 `replay_k = 3` 条历史问题，均配对构造两路轨迹：
  1. **学生 on-policy 轨迹** $y^{\text{stu}} \sim \pi_\theta(\cdot \mid x)$（消除暴露偏差，且是评估当前策略是否真能落地的真实前缀）；
  2. **自教师支撑轨迹** $y^{\text{tea}} \sim q(\cdot \mid x, P_u^*)$（在冷启动或反先验早期，为学生补足其自身几乎采样不到的高偏好/早停支撑分布）。
  *(注：在 `PRELUDE` 流中，用户的真实编辑 $y_t^{\text{edit}}$ 仅用于回忆回放中的可教性探测，核心蒸馏仍以学生与编译记忆自教师的混合支撑为主，避免直接硬背用户局部措辞。)*

### 4.3 混合支撑 Top-K JSD + 可教性门控 + Anchor-KL 目标函数
单条样本 $(x, y)$ 上的词元级蒸馏采用包含 `<EOS>` 在内的 `Top-K Mixture JSD`（$K=100$，按混合分布 $0.5(p_S + p_T)$ 取 Top-100 加尾概率桶，全部在 `float32` 下计算）：
$$\mathcal{L}_{\text{SDPO}}(\Delta\theta) = \mathbb{E}_{(x, y) \in \mathcal{B}_{\text{mix}}} \!\left[ w(P_u^*) \cdot \frac{1}{|y|} \sum_{k=1}^{|y|} D_{\text{JSD}}^{\text{Top-}K}\!\big(\pi_\theta(\cdot \mid x, y_{<k}) \,\|\, q(\cdot \mid x, P_u^*, y_{<k})\big) \right]$$
其中可教性置信门控权重 $w(P_u^*) \in [0.25, 1.0]$ 由当轮编译记忆的可教性得分决定（防止未完全巩固前的冷启动早期过度拉偏权重）。

为严防个性风格化压垮通用事实/推理能力，叠加两层 KL 正则：
$$\mathcal{L}_{\text{total}}(\Delta\theta) = \mathcal{L}_{\text{SDPO}}(\Delta\theta) + \beta_{\text{kl}} \cdot \mathcal{L}_{\text{KL}}^{\text{Top-}K}\!\big(\pi_\theta(\cdot \mid x, y_{<k}) \,\|\, \pi_{\theta_0}(\cdot \mid x, y_{<k})\big) + \beta_{\text{anc}} \cdot \mathbb{E}_{x_{\text{anc}} \sim \mathcal{D}_{\text{anc}}} \!\Big[\mathcal{L}_{\text{KL}}^{\text{Top-}K}\!\big(\pi_\theta(\cdot \mid x_{\text{anc}}) \,\|\, \pi_{\theta_0}(\cdot \mid x_{\text{anc}})\big)\Big]$$
* **锁定超参**：$\beta_{\text{kl}} = 0.015$，$\beta_{\text{anc}} = 0.03$；每步从 `data/UltraFeedback_ultrachat.json` 随机抽取 1 条通用指令作为锚定样本 $x_{\text{anc}}$（与主评测集零重叠），仅施加对冻结基座 $\pi_{\theta_0}$ 的 KL 约束，不施加风格蒸馏。
* **优化调度**：`AdamW`（`lr = 5e-5`，线性 Warmup 10 步 + 余弦衰减至 `0.2 × lr`，`weight_decay = 0.01`，`grad_clip = 1.0`），每轮执行 `steps_per_round = 3`（含当前样本 + `replay_k = 3` 历史回放）；混合支撑默认采用 `0.7` 教师轨迹 + `0.3` 学生轨迹权重及 `jsd_scale = 2.0`（2026-12-12 V2 校准）。

### 4.4 无损零提示合并部署（`merge_lora_fp32`）
训练结束后，利用 `W_fp32 = W_base.float() + (alpha / r) * (B.float() @ A.float())` 在 `float32` 精度精确累加后再转回 `bfloat16`（消除直接 `bf16` 原地加法导致的微更新 ULP 量化丢失）。推理期输入仅含裸任务查询 $x$，**不携带任何偏好文本记忆 $P_u^*$**，与 `Base Zero-Shot` 保持完全一致的 Prompt Token 长度与单次前向解码延迟。

---

## §5 `Pref-SDPO` 工程目录结构与模块接口契约

所有代码严格组织在 `d:\USTC\科研\研究方向\PLLM\PLLM-TTA\Pref-SDPO\` 下：

```text
PLLM-TTA/Pref-SDPO/
├── plan/
│   ├── technical_design.md               # 本文档
│   └── main_table_experiment_plan.md     # 主表（Table 1）实验执行计划
├── pref_sdpo/                            # 可导入 Python 包（PYTHONPATH 指向 Pref-SDPO）
│   ├── __init__.py
│   ├── templates.py                      # Qwen2 / Qwen3(enable_thinking=False) / Llama-3.1 统一模板与 align_response
│   ├── lora.py                           # LoRA 注入、disable_lora、save/load 与 merge_lora_fp32
│   ├── losses.py                         # float32 Top-K Mixture JSD、KL Anchor、长度归一化 DPO、三维探针底层计算
│   ├── memory.py                         # 统一偏好记忆接口（EvidenceBackedDualStore [Opt-A] / AntiDriftM3Shift [Opt-B] / Legacy 对照）
│   ├── compiler.py                       # DistillabilityCompiler（K=4 生成、M_adv/M_ent/M_ctrl[含min C_sem] 探针、1轮诊断重写）
│   ├── datasets.py                       # PRELUDE（offline summarization/email pools）与 HelpSteer2 统一加载器
│   ├── user_sim.py                       # 跨家族模拟用户客户端（PRELUDE 编辑模拟器 & HelpSteer2 批评模拟器，含严格本地缓存）
│   ├── baselines.py                      # 统一封装 6 大对比基线（Base, Online-ICL, Online-DPO, Teacher-SFT, HypReflect, GRASP-RTV）
│   ├── bench_memory_m0.py                # Stage M0 专用 0-API 记忆架构头对头复验脚本（Opt-A vs Opt-B，复用 Stage 2-2 日志）
│   ├── train_online.py                   # 主训练入口（支持 --backbone, --dataset, --method, --memory_backend, --seed, --resume）
│   ├── eval_main.py                      # 主表统一评测入口（Edit Cost, Pref Acc, ArmoRM, 跨家族盲评, Latency/Tok 测速, Table 1 导出）
│   └── summarize_table1.py               # 汇总 3-seed mean±std、Bootstrap 95% CI 并自动生成 Markdown/LaTeX Table 1
└── tests/                                # 纯 CPU Mock 单元测试（覆盖 3 基座模板对齐、Opt-A/B 记忆、探针与基线隔离）
    ├── test_templates.py
    ├── test_memory_and_compiler.py
    └── test_losses_and_lora.py
```

### 核心模块接口契约（最小输入/输出约定）
1. `templates.align_response(tokenizer, model_family, user_text, response, include_eos=True) -> dict`：返回 `prompt_ids`, `full_ids`, `response_ids`, `logit_start`, `logit_end`，保证任何模型家族都不会触发 `<|im_end|>` 硬编码报错。
2. `memory.PreferenceMemory`（通过 `memory_backend ∈ {"evidence_dual_store", "anti_drift_m3_shift", "legacy_dual_store", "legacy_m3_shift"}` 工厂实例化；**Stage M0 已正式锁定默认后端 `"evidence_dual_store"`**）：
   - `ingest_feedback(round_idx, query, feedback, *, feedback_type, model, tokenizer, embedder) -> dict`：`feedback_type in {"critique", "edit_pair"}`，自动路由至去话题抽取/改写模板，返回新增/合并/晋升/替换/重置事件字典；
   - `build_compiler_context() -> dict`：输出供编译器消费的结构化规则列表、核心维度向量与行为证据短语。
3. `compiler.DistillabilityCompiler.compile(model, tokenizer, embedder, memory, probe_buffer) -> CompiledRubricResult`：返回 `rubric_text`（$P_u^*$）、`distillability_score`、三维探针明细 `(m_adv, m_ent, m_ctrl)` 及是否触发了诊断重写 `did_rewrite`。
4. `train_online.run(cfg)`：按严格统一随机种子、断点续跑与独立 API 缓存目录执行，输出标准化的 `checkpoints/`、`interactions.jsonl`、`compile_history.jsonl`、`train_summary.json`。

## M1a / V4 内化实验增补（2026-12-16）
在 M1a 中使用显式 V4 协议，未启用的 PRELUDE 与旧作业保持原语义。历史学生支撑来自采样时的策略。历史教师支撑使用原档案及其置信度，或将历史题交给当前冻结教师重新生成，缓存按模型、模板、解码配置、问题和档案精确匹配。逐条校验实际监督版本，Teacher-SFT 读取同一份监督记录。GRASP-RTV 保留 RTV 判定，沿原判定对应的档案回放。
证据增强区分长期行为、局部条件及引用示例。普通定量限制至少由两个不同问题独立支持，明确长期要求可直接使用。编译及回退均需检查来源。行为探针沿用任务生成上限，相同档案的连续两次探针可合并，漂移清空。
候选损失在每个含 EOS 的回答内计算 d=Top100-JSD(q,π0)，u=min(3,1+0.5d/(mean(d)+1e-8))，以停止梯度的 u/mean(u) 加权原 JSD。对照打乱同一权重向量，单独设置随机流。保持 KL、Anchor、混合比例、学习率与梯度裁剪不变。记录实际优化及调度次数、跳步、各项损失和教师刷新成本。原有实验数字只属于历史协议。

## 单卡资源监管接口（M0b）
GPU 作业由一个 `pref_sdpo.gpu_guard run` 进程监督。统一 `PREF_GUARD_DIR` 和 `PREF_SDPO_GPU_LOCK` 贯穿作业与所有阶段，`gpu_scheduler.Task` 用唯一名称、参数数组、先决任务和显存估算描述独立工作。禁止跨依赖抢跑、改写轨迹顺序或用验证分数决定资源优先级。每个子进程有单独的随机状态，训练和评测均经过相同设备锁。外部裁判不占 GPU，ArmoRM 在 GPU 本地评分。

训练将 CPU 快照写到独立代目录，逐文件 SHA256 校验，以原子更新的 `resume_state.json` 为提交点，兼容路径只供完成后审计使用。保留原每 10 轮存档要求。生成批次按提示、权重、版本和解码配置隔离，评分以完整生成文件与实际 RM 输入为键，保持去重和批次不变。旧冻结快照仍使用原训练与恢复协议，只支持在原可恢复边界交接。详情见 [M0b 运行手册](../experiment_steps/Stage_M0b_gpu_guard/operations.md)。


## M0c GPU 提交与运行约束
开发指令见仓库和子项目两级 AGENTS.md。启动器向 `pref_sdpo.gpu_submit.submit_job` 传递作业名、参数数组、profile、墙钟预算和日志路径。提交前对 Pref-SDPO 的 Python 与 Shell 文件做离线检查，核对资源验收证明及受限离线入口。监督器绑定参数、直接传入的脚本、源码摘要与 Slurm 分配，训练和评测入口验证监督器祖先进程、启动时刻、命令行、GPU UUID、最新采样与 GpuSlot。运行中的控制文件须由当前作业产生。

M0c 只验收工程约束。M0b 负责实卡资源验收。冻结版本的 V4 训练子进程由当前父进程在启动前验证，再由原有设备锁交接。修改冻结快照将导致兼容性检查失败。

## M0d 单卡效率复验设计（待实施）

沿用 M0b 监督器与 M0c 提交器。增加按进程记录的阶段起止、设备锁区间、任务就绪时间及显存余量，以时间区间并集计算空档。允许在设备锁外准备只读 CPU 输入，在依赖满足后优先运行剩余工作较长的流。保持已有数值运算顺序、批次和随机状态。新试验使用独立限额与清单，禁止重置 M0b 账本。资格必须绑定实际训练快照、调度版本、配置和原始验收证据，现行资格校验在扩展完成前保持拒绝。详见 [M0d 指令](../experiment_steps/Stage_M0d_gpu_efficiency/01_instruction.md)。

### 2026-12-17 方案 C 修订

按用户选择，M0d 采用一次独立零 API 复验。仅 Qwen2 HS2 Pref-SDPO 单序列贪婪学生与教师生成可持共享锁，最多两路，锁切换前同步，按显存余量准入，独占请求等待时阻止新读者插队。生产最低均值 55%、最低完整窗口 53%，目标仍为 65%/60%。仅适用于 M0d 新路径，不修改 M0b 结论、集群保护线、风险策略或旧训练快照。未适配的冻结 V4 禁止使用新证明。

### M0e 训练分叉诊断

独立离线诊断仅通过受限 m0e 入口执行。比较单次分配中的独占重复、共享生成、严格确定性与数学注意力后端。只记录诊断摘要，不向生产路径签发资格。见 [M0e 指令](../experiment_steps/Stage_M0e_gradient_diagnosis/01_instruction.md)。

### M0f 可复现训练和约束验证

依据 M0e 同卡对照，新增默认关闭的 policy_math、strict 与 repro_audit。仅带梯度策略前向和反向重算进入数学 SDPA。严格模式按有效反馈证据绑定数量、单位、方向与范围，覆盖候选、旧档案、回退和历史监督。新增受限离线入口，不修改已冻结快照，禁止跨协议复用。详见 [M0f 指令](../experiment_steps/Stage_M0f_reproducibility_semantics/01_instruction.md)。
