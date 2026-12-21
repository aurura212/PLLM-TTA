# `Pref-SDPO`（暂定名）主表（Table 1）实验计划

> **范围严格声明**：本计划**仅针对 ACL 8 页论文中的唯一主结果表（Table 1）**，不包含消融实验（Table 2）、机理可视化（Fig. 2–3）、通用能力/幻觉保真审计及扩展基线附录实验。所有实验均在 `Pref-SDPO/pref_sdpo/` 独立模块中运行，严禁修改既有基线文件。

---

## 一、ACL 8 页主表（Table 1）精确结构与表头

主表采用 ACL 双栏通栏表格（`\begin{table*}`），横向 **10 列**、纵向 **3 个基座 × 6 个方法 = 18 行**（注：`HypReflect` `2609.00251` 因无官方开源代码不纳入主表），全部汇报 **3 个独立随机种子（`seed ∈ {42, 123, 456}`）的 `Mean ± Std`**（正文 LaTeX 建议用紧凑下标形式 `XX.X_{\pm X.X}`），最优结果**加粗**，次优结果<u>下划线</u>，并与最强对比基线做配对 Bootstrap 95% CI 显著性检验（`*` 标注 $p < 0.05$）。

| Backbone | Method | Mem | **PRELUDE**: Summ. ($\downarrow$) | **PRELUDE**: Email ($\downarrow$) | **PRELUDE**: Acc ($\uparrow$) | **HelpSteer2**: Crea. ($\uparrow$) | **HelpSteer2**: Conc. ($\uparrow$) | **HelpSteer2**: 2D-Conf. ($\uparrow$) | **Cost**: Tok / `ms` |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen2-7B-Instruct`** | `Base` | ✗ | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `32 / 37` |
| | `Online-ICL` ($P_u^*$) | ✓ | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `~88 / 48` |
| | `Online-DPO` | ✗ | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `32 / 37` |
| | `Teacher-SFT` | ✗ | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `32 / 37` |
| | `GRASP-RTV` | ✗ | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X` | `XX.X ± X.X` | `XX.X ± X.X` | `XX.X ± X.X` | `32 / 37` |
| | **`Ours (Pref-SDPO)`** | **✗** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`XX.X`** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`XX.X ± X.X`** | **`32 / 37`** |
| **`Qwen3-8B`** *(non-thinking)* | `Base` … `Ours` | ✗/✓ | `…` | `…` | `…` | `…` | `…` | `…` | `…` |
| **`Llama-3.1-8B-Instruct`** | `Base` … `Ours` | ✗/✓ | `…` | `…` | `…` | `…` | `…` | `…` | `…` |

* **表头字段说明**：
  * **Mem**：推理期是否在输入 Prompt 中携带文本偏好记忆（`✓` 表示携带，`✗` 表示零偏好提示）。
  * **PRELUDE — Summ. / Email ($\downarrow$)**：在留出测试集上的零提示/测试期归一化 Levenshtein 编辑距离成本（百分制 $\times 100$，越低越好）。
  * **PRELUDE — Acc ($\uparrow$)**：Summarization 与 Email 两项留出测试集上的平均偏好满足通过率（`%`，由官方 `resolution_prompt` 经跨家族独立裁判判定）。
  * **HelpSteer2 — Crea. / Conc. / 2D-Conf. ($\uparrow$)**：`HelpSteer2` 官方验证集 447 道严格未见题上的 `ArmoRM instruction_following × 100`（`2D-Conf.` 为 `creative_concise` 与 `formal_concise` 两项的宏平均；同时记录跨家族 100 题双向盲评胜率与 `Concise` 的 `eos_stop_rate` 供正文与图表交叉佐证）。
  * **Cost — Tok / `ms`**：同一测试批次下的平均输入 Prompt Tokens 与单题推理延迟（`ms/q`，参数方法统一使用 `merge_lora_fp32` 后测速）。

---

## 二、主表数据集落盘清单与划分规范

所有主表数据均已核实并下载至 `d:\USTC\科研\研究方向\PLLM\PLLM-TTA\data\`，支持单卡 GPU 节点**完全离线**加载：

### 1. 数据集 1：`PRELUDE`（隐式用户编辑反馈流）
* **官方源码与本地离线池路径**：
  * 官方仓库：`PLLM-TTA/data/prelude/`（克隆自 `https://github.com/gao-g/prelude`）
  * 原始源切片：`PLLM-TTA/data/prelude/downloaded_sources/`（已完整下载全部 8 个上游源：`slf5k_1000.jsonl` [1,000]、`cnn_dailymail_600.jsonl` [600]、`wikipedia_simple_150.jsonl` [150]、`ml_arxiv_papers_250.jsonl` [250]、`imdb_250.jsonl` [250]、`elsevier_ccby_250.jsonl` [250]、`ampere_250.jsonl` [250]、`paper_tweet_250.jsonl` [250]）
  * 统一离线任务池：
    * `PLLM-TTA/data/prelude/summarization_pool.jsonl`（**750 条** = 5 种偏好画像 × 每画像 150 篇）
    * `PLLM-TTA/data/prelude/email_writing_pool.jsonl`（**600 条** = 4 种偏好画像 × 每画像 150 份便签）
* **Per-User 协议与划分方式**（严格对齐 `gao-g/prelude` 的 `type_2_pref` 风格定义）：
  * 将 **Summarization 的 5 种偏好画像**（`cnn_dailymail`, `slf5k`, `wikipedia`, `CShorten/ML-ArXiv-Papers`, `imdb`）与 **Email Writing 的 4 种偏好画像**（`ccby`, `slf5k`, `ampere`, `paper_tweet`）视为 **9 位独立模拟用户**。
  * 对每位用户、每个随机种子 `seed ∈ {42, 123, 456}`，随机打乱其 150 条文档后切分为**严格不相交**的两段：
    * **Summarization**：每用户 **40 轮在线编辑训练**（5 用户 × 40 = 200 轮，严格对齐 `summarization-0.json` 的 `num_train_ex=200`）+ **40 篇严格留出测试文档**（每用户独立训出终态 `LoRA_u` 后在各自 40 篇留出题上统一评测，共 200 题/seed）；
    * **Email Writing**：每用户 **50 轮在线编辑训练**（4 用户 × 50 = 200 轮，严格对齐 `email-0.json` 的 `num_train_ex=200`）+ **50 份严格留出测试便签**（共 200 题/seed）。
  * 交互过程同时记录在线累计编辑成本，主表统一汇报**留出测试集上的 3-seed 跨用户均值 $\pm$ 标准差**（保证训练/测试零重叠且对参数方法与 ICL 方法绝对公平）。

### 2. 数据集 2：`HelpSteer2`（显式自然语言批评流）
* **本地数据路径**（提取自官方 `HelpSteer2-Preference`：`PLLM-TTA/data/helpsteer2/preference.jsonl.gz`，已去重且零重叠）：
  * 训练集池：`PLLM-TTA/data/helpsteer2/helpsteer2_train_queries.json`（**8,669 条**去重训练题，字段 `index`, `question`）
  * 验证集池：`PLLM-TTA/data/helpsteer2/helpsteer2_val_queries.json`（**447 条**官方验证题，与训练集严格 0 重叠）
* **划分与任务设定**：
  * **任务子集（共 4 个属性流，主表占 3 列）**：
    1. `creative`（单维风格偏好）
    2. `concise`（单维反先验早停偏好）
    3. `2D-Conflict`：分别运行 `creative_concise`（风格 × 篇幅互斥冲突）与 `formal_concise`（正交复合约束）两个独立流，主表汇报两者的宏平均，单流明细分别存档。
  * **严格独立抽样与零泄漏协议**：
    * 对每个 `seed ∈ {42, 123, 456}`，从 `helpsteer2_train_queries.json`（8,669 题）中各自独立抽取 **50 道在线训练题**（与 `PRELUDE` 40/50 轮交互规模对齐，2026-12-12 V2 修订），统一在官方 `helpsteer2_val_queries.json`（**447 道**严格未见验证题）上评测；
    * 学生输入仅包含裸 `question`（严禁出现目标属性提示），统一 `apply_chat_template`（`Qwen3-8B` 强制 `enable_thinking=False`），训练与评测统一设 `max_new_tokens=256`。

---

## 三、3 个基座模型与 5 个代表性 Baseline 公平配置

### 1. 三基座模型规格与模板要求
| 基座模型 | 精度与显存模式 | 对话模板关键设置 | 备注 |
|---|---|---|---|
| `Qwen2-7B-Instruct` | `bfloat16`，单卡 H100 80GB | 默认 `apply_chat_template` | 承接既有积累的主参考基座 |
| `Qwen3-8B` | `bfloat16`，单卡 H100 80GB | **强制 `enable_thinking=False`** | 同家族跨代升级，关闭思维链保公平 |
| `Llama-3.1-8B-Instruct` | `bfloat16`，单卡 H100 80GB | 识别 `<|eot_id|>` 作为唯一 EOS | 跨家族验证，严禁硬编码 `<|im_end|>` |

### 2. 6 个对比臂（5 Representative Baselines + `Ours`）预算与机制锁定表
所有参数方法统一注入相同的 LoRA 规格（全层 `q/k/v/o/gate/up/down_proj`, `r=8, alpha=16.0, dropout=0.05`）、`lr=5e-5`、`steps_per_round=3`、`replay_k=3`、推理前统一 `merge_lora_fp32`；在等交互轮数下对比（`PRELUDE` 40/50 轮，`HelpSteer2` 50 轮）：
* **训练期 Anchor KL 正则池**（非评测基准）：所有在线 KL 正则方法均统一从 `PLLM-TTA/data/UltraFeedback_ultrachat.json`（3,845 条，与 `PRELUDE` 及 `HelpSteer2` 零重叠）中每步抽取 1 条通用问题执行 Anchor KL 回放，以防 LoRA 偏离基座通用能力。

| 方法名 | 推理携带记忆 | `PRELUDE` 交互反馈与更新逻辑 | `HelpSteer2` 交互反馈与更新逻辑 | 核心对比角色 |
|---|:---:|---|---|---|
| `Base` | `✗` | 0 训练，裸问题零样本生成 | 0 训练，裸问题零样本生成 | 基座下界 |
| `Online-ICL` ($P_u^*$) | `✓` | 推理时将与 `Ours` 完全一致的终态编译记忆 $P_u^*$ 拼入系统提示，不更新 LoRA | 同左 | **核心强无训练对照**（剥离参数内化 vs. 纯记忆收益） |
| `Online-DPO` | `✗` | 在线采样 2 条回复由模拟器判定偏好的二选一（`0/1`）+ 长度归一化 DPO（`beta=2.0`）+ KL 锚定 | 50 轮 A/B 选择（0 批评）+ 长度归一化 DPO + KL 锚定 | **标量偏好优化派**（含直接构造 A/B 选择） |
| `Teacher-SFT` | `✗` | 复用与 `Ours` 完全一致的编译记忆 $P_u^*$，由冻结自教师采样回答做标准 SFT 训 LoRA | 同左 | **离线硬标签模仿派**（隔离软分布自蒸馏 vs. 硬 SFT） |
| `GRASP-RTV` | `✗` | 用开环总结记忆（无闭环可教性探针与诊断重写）+ 原版 **RTV 过滤**（本地冻结 LLM 裁判按准则覆盖度打分，仅当教师回答通过过滤时沿学生 on-policy 轨迹做 Forward-KL） | 同左 | **2026 准则自蒸馏 SOTA**（`2609.35262`） |
| **`Ours (Pref-SDPO)`** | **`✗`** | 去话题结构化记忆（Edit-Diff 模式，M0 0-API 裁决锁定）+ **三维学生轨迹可教性闭环编译** + Mixed-Support Top-K JSD + Anchor-KL + `merge_lora_fp32` | 去话题结构化记忆（Critique 模式，M0 0-API 裁决锁定）+ **三维学生轨迹可教性闭环编译** + Mixed-Support Top-K JSD + Anchor-KL + `merge_lora_fp32` | **本文主方法** |

---

## 四、指标计算口径与三方跨家族隔离协议

### 1. 严格三方角色跨家族隔离（杜绝同源偏差）
1. **本地策略 / 自教师 / 记忆编译模型**：`Qwen2-7B-Instruct`、`Qwen3-8B` 或 `Llama-3.1-8B-Instruct`（三者彼此独立运行，均由本地冻结基座执行记忆与探针，0 API）；
2. **在线模拟用户（仅训练与在线交互期使用）**：统一使用跨家族闭源强模型（如 `openai/gpt-6.1-sol`），在 `PRELUDE` 按官方 `resolution_prompt + edit_prompt` 输出接受判定或改写稿，在 `HelpSteer2` 按隐藏属性输出单句自然语言批评（`Online-DPO` 为二选一）；
3. **独立评测模型 / 裁判（仅评测期使用）**：
   * `HelpSteer2` 主客观自动打分：`ArmoRM-Llama3-8B-v0.1` 的 `instruction_following`（第 6 维，乘 100 呈现）；
   * `PRELUDE` 留出测试集 `Pref. Acc` 判定及所有自由生成双向盲评：严格使用**与模拟用户、学生模型均跨家族隔离**的第三家族强裁判（如 `deepseek/deepseek-v4.1-flash-1017`）。

### 2. 主表指标精确公式
* **`PRELUDE` Edit Cost ($\downarrow$)**：对齐官方 `src/correction.py` 的字符/词级 Levenshtein 编辑距离除以参考/编辑长度后乘 100（取保留两位/一位小数），由测试期留出样本上的模拟用户改写计算；若用户接受（`resolution = yes`），该样本编辑成本记为 `0.0`。
* **`PRELUDE` Pref. Acc ($\uparrow$)**：留出测试集上由跨家族独立裁判按官方 `resolution_prompt` 判定“满足目标风格无需改写”的样本百分比。
* **`HelpSteer2` 分数 ($\uparrow$)**：`ArmoRM-Llama3-8B-v0.1` 对全部 447 道官方验证题生成结果打分并乘 `100`；`2D-Conf.` 为 `0.5 × (IF_creative_concise + IF_formal_concise) × 100`。
* **`Cost (Tok / ms)`**：在固定验证集批/逐题生成脚本（`eval_main.py --bench_latency`）下，先做 20 次 GPU warmup，再测 200 题的平均 `prompt_tokens` 与墙钟延迟 `ms/query`（所有参数化方法均在 `merge_lora_fp32` 后实测）。

---

## 五、主表分阶段执行排期（Stage M0 → Stage M4）

### 产物目录与工程纪律
* **统一输出根目录**：`PLLM-TTA/outputs/pref_sdpo_main/{backbone}/{dataset}/{method}/seed_{s}/`
  * `{backbone} ∈ {qwen2_7b, qwen3_8b, llama31_8b}`
  * `{dataset} ∈ {prelude_summ, prelude_email, hs2_creative, hs2_concise, hs2_creative_concise, hs2_formal_concise}`
* **API 缓存与断点续跑**：所有模拟用户与裁判 API 调用按 `(model, prompt_hash)` 落盘本地 JSON 缓存，且每 10 轮保存断点状态，支持任意中断零浪费恢复；裁判 API 脚本一律异步运行于 CPU 节点，不占用 GPU 卡时。

### 执行阶段表（单卡 NVIDIA H100 80GB 估算）

| 阶段 | 执行内容 | H100 耗时预估 | 退出验收门槛（Go/No-Go） |
|---|---|---:|---|
| **Stage M0：基础设施、记忆架构裁决与 0-API 冒烟** | 实现 `Pref-SDPO/pref_sdpo/` 全部模块及 CPU 单测；先复用 Stage 2-2 真实日志执行 0-API 记忆架构二选一复验（`Evidence-Backed Dual-Store` vs `Anti-Drift M3-Shift`）并锁定最优主记忆后端；再在 3 个基座（重点检查 `Qwen3-8B` `enable_thinking=False` 与 `Llama-3.1-8B` `<|eot_id|>`）跑通 5 轮离线冒烟与 `merge_lora_fp32` 精度一致校验 | ~1.5 h (0 API) | 记忆架构 0-API 复验完成裁决且胜出后端在 S1/S4A/S3 均无静态误触发、无噪声泄漏、无多维崩盘；3 个基座单测全绿；`merge_lora_fp32` 合并前后输出差异 `|Δ| < 0.002`；`Qwen3-8B` 无 `<think>` 泄漏 |
| **Stage M1：主基座 `Qwen2-7B-Instruct` 全表** | 跑完 `PRELUDE`（Summ. 5 用户 + Email 4 用户）× 6 方法 × 3 seeds，以及 `HelpSteer2`（4 个属性流）× 6 方法 × 3 seeds | ~15–19 h | 3-seed 全部完成且 0 空回复；`Ours` 在 `Concise` 3-seed std 显著收敛，在 `PRELUDE` 与 `2D-Conf.` 全面领先 `Online-ICL` 与 `GRASP-RTV`（$p < 0.05$） |
| **Stage M2：跨代基座 `Qwen3-8B` 全表** | 同 M1 全部 6 方法 × 6 子流 × 3 seeds（可直接复用 M1 部分模拟用户离线参考或按同源在线流独立交互） | ~17–21 h | 趋势与 M1 一致，验证新一代更强基座下“闭环可教性编译 + 零提示 LoRA”增益不衰减 |
| **Stage M3：跨家族基座 `Llama-3.1-8B-Instruct` 全表** | 同 M1 全部 6 方法 × 6 子流 × 3 seeds | ~17–21 h | 跨模型家族结论完全复现，排除 Qwen 系列专属过拟合质疑 |
| **Stage M4：统一测速、显著性检验与 Table 1 自动封表** | 统一跑完所有终态 `merge_lora_fp32` 延迟基准、`HelpSteer2` 2D 跨家族盲评胜率校验与 Paired Bootstrap 95% CI，运行 `summarize_table1.py` 导出 `table1.json` / `table1.md` / `table1.tex` | ~2–3 h | 生成无缺失单元格的最终主表（Table 1）与完整统计检验日志 |

## 2026-12-16 M1a 与 M1.2 V4
[专项方案](../experiment_steps/Stage_M1_qwen2_7b_main/M1.2_V4_execution_plan.md)使用训练池独立的 200 题开发集。正式 447 题仅供锁定配置后的统一验证。六方法、四流、三种子使用统一验证程序。Base 无训练，DPO、GRASP 按方法整体审计后可复用已训练权重，缺少可复现证据或训练语义变化时整组补跑。ICL 复用同版终态档案，SFT 使用对应逐步教师数据。报告实际步数、额外生成成本、配对 seed 与缺失记录。开发结果不纳入主表，沿用原 M1 门禁。
