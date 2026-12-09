# Stage M0 实验指令：基础设施构建、0-API 记忆架构二选一裁决与三基座冒烟

> **宏观规则声明**：本实验步严格遵循 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md)。实验执行期间同步创建并更新 `02_log.md`；**仅在全部验收完成后**方可生成 `03_conclusion.md`。
> **设计依据**：[`technical_design.md`](../../plan/technical_design.md) §2–§5、[`main_table_experiment_plan.md`](../../plan/main_table_experiment_plan.md) 第五节（Stage M0）。

---

## 一、实验元信息

| 项目 | 设定 |
|---|---|
| **阶段编号** | `Stage M0` |
| **对应主表排期** | 基础设施、记忆架构裁决与 0-API 冒烟（进入 `Stage M1` 前的强制门禁） |
| **算力与 API 预算** | 单卡 NVIDIA H100 80GB 约 `~1.5 h`；**外部 API 消耗严格为 `0`（0-API）** |
| **正式代码作用域** | `PLLM-TTA/Pref-SDPO/pref_sdpo/` 与 `PLLM-TTA/Pref-SDPO/tests/` |
| **冒烟输出根目录** | `PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/`（严禁写入正式 M1–M4 结果目录） |

---

## 二、实验目标（Objective）

Stage M0 不产生正式论文主表数值，核心目标是**先用 0-API 实测数据裁决并锁定主记忆架构，再打通并验证整套跨基座工程基础设施**：

1. **完整实现 `Pref-SDPO/pref_sdpo/` 核心包与 M0 记忆复验脚本**：按 [`technical_design.md`](../../plan/technical_design.md) §2.3 与 §5 契约完成全部 13 个模块（含 `bench_memory_m0.py`），严格遵守零入侵原则（不改动任何既有基线代码）。
2. **纯 CPU Mock 单元测试全绿**：在 `Pref-SDPO/tests/` 完成覆盖三家族模板对齐、选项 A（`Evidence-Backed Dual-Store`）与选项 B（`Anti-Drift M3-Shift`）记忆修复机制、三维探针（含 $\min C_{\text{sem}}$ 短板门控）、混合支撑 `Top-K JSD` / `Anchor-KL` / `merge_lora_fp32` 与数据集零重叠隔离的单元测试套件并全部通过。
3. **完成 0-API 记忆架构头对头复验与二选一锁定（M0 核心决策点）**：
   - 复用 Stage 2-2 真实交互日志（S1 静态流、S4A 闭环编译 4 组流、S3 局部转向流），在 0-API 条件下同台实测对比 `legacy_dual_store`、`legacy_m3_shift`、**选项 A（`opt_a_evidence_dual_store`）** 与 **选项 B（`opt_b_anti_drift_m3_shift`）**；
   - 实证消除老版 `Dual-Store` 的“二次有损压缩（S4A 全输）”与“LTM 单维槽位挤占（S3 `r080` `formal` 崩盘）”两大 Bug，以及老版 `M3-Shift` 的“静态流高频误重置（5–10 次）”缺陷；
   - 按量化裁决规则正式锁定 `Stage M1–M4` 唯一主记忆后端。
4. **三基座真实权重模板与 0-API 5 轮全链路冒烟**：基于锁定的胜出记忆后端，在 `Qwen2-7B-Instruct`、`Qwen3-8B`（强制 `enable_thinking=False`）与 `Llama-3.1-8B-Instruct`（`<|eot_id|>` 唯一 EOS）上跑通 5 轮在线闭环训练与断点续跑（`--resume`），确保 0 `<think>` 泄漏、0 OOM、0 NaN、0 空回复、0 外部 API 调用。
5. **数值等价与全基线/评测通路验证**：
   - 验证三基座上 `merge_lora_fp32` 合并前后对同一输入的前向输出差异满足 `|Δ| < 0.002`；
   - 在主基座上对 6 个对比基线（`Base`、`Online-ICL`、`Online-DPO`、`Teacher-SFT`、`HypReflect`、`GRASP-RTV`）完成 2 轮离线干跑，并验证 `eval_main.py --bench_latency` 与 `summarize_table1.py` 导出格式正确。

---

## 三、前置依赖与环境边界（Prerequisites & Constraints）

### 3.1 核查本地离线资产（执行 M0.3/M0.4 前必须在 `02_log.md` 中登记实测路径）
1. **主表数据池**（均位于 `PLLM-TTA/data/`）：
   - `data/prelude/summarization_pool.jsonl`（750 条）与 `data/prelude/email_writing_pool.jsonl`（600 条）；
   - `data/helpsteer2/helpsteer2_train_queries.json`（8,669 条）与 `data/helpsteer2/helpsteer2_val_queries.json`（447 条）；
   - `data/UltraFeedback_ultrachat.json`（Anchor KL 通用问题锚定池）。
2. **Stage 2-2 0-API 复验真实交互日志**（位于 `PLLM-TTA/outputs/`）：
   - **S1 静态流**：
     - `outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl`
     - `outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl`
     - `outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl`
     - *(可选加测冲突双维)* `outputs/phase2_stage1/stage2_1c/creative_concise/sdpo_hybrid/interactions.jsonl`
   - **S4A 闭环编译 4 组流**：
     - `concise_seed42`（同上）
     - `concise_seed456`：`outputs/phase1b_online/concise_seed456/sdpo_hybrid/interactions.jsonl`
     - `sparse_nlf_fixed`：`outputs/phase2_stage1/stage2_1a/sparse_nlf_fixed/concise_seed42/interactions.jsonl`
     - `formal_concise`（同上）
   - **S3 局部转向流（`formal_verbose → formal_concise`）**：
     - 优先读取 GPU 节点上 Stage 2-2 落盘的 `outputs/phase2_stage2/s3_partial_shift/*/interactions.jsonl`（执行时在 `02_log.md` 登记具体路径）；
     - 若执行节点缺少 `outputs/phase2_stage2/s3_partial_shift/` 缓存，则在 `bench_memory_m0.py` 中注明采用本地拼接流（前 50 轮由 `formal_verbose` 静态/既有反馈流截取 + 后 50 轮接 `formal_concise/sdpo_hybrid/interactions.jsonl`）作为压力回归流。
3. **本地模型权重**（按算力节点实际共享权重目录核实具体路径）：
   - 三基座：`Qwen2-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`；
   - 嵌入与奖励模型：`Qwen3-Embedding-0.6B`、`ArmoRM-Llama3-8B-v0.1`。
4. **Python 环境**：Conda 环境（参考 `scripts/run_full.sh` 中的 `tpop` 或同节点环境），运行时设置 `PYTHONPATH=d:\USTC\科研\研究方向\PLLM\PLLM-TTA\Pref-SDPO`（Linux GPU 节点为对应绝对路径 `$ROOT/Pref-SDPO`）。

### 3.2 本步硬边界
- **严禁调用任何外部计费 API**：`user_sim.py` 在 M0 必须通过 `--offline_mock_sim`（或 `api_mode="offline_mock"`）运行确定性本地模板反馈（同时测试本地 JSON 缓存写入逻辑）；`bench_memory_m0.py` 完全复用本地日志与本地模型，严禁向 `openai/*` 或 `deepseek/*` 发起真实网络请求。
- **严禁修改既有基线**：执行前及验收前通过 `git status` 确认 `imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*`、`tta_sdpo/*` 与 `data/*` 均未发生任何修改。

---

## 四、具体执行方案（How to Execute）

### M0.1 实现 `Pref-SDPO/pref_sdpo/` 全部核心模块
严格按照 [`technical_design.md`](../../plan/technical_design.md) §2–§5 的接口契约依次实现以下 13 个文件：

| 模块路径 | 必须实现的核心能力与锁定参数 |
|---|---|
| `pref_sdpo/__init__.py` | 包导出与版本元信息 |
| `pref_sdpo/templates.py` | 实现 `align_response(tokenizer, model_family, user_text, response, include_eos=True) -> dict`（返回 `prompt_ids`, `full_ids`, `response_ids`, `logit_start`, `logit_end`）；统一封装 `apply_chat_template`：**`Qwen3-8B` 强制 `enable_thinking=False`**；基于 `tokenizer.eos_token_id` 精确切片至首个 EOS（含），兼容 `Qwen2`（`<|im_end|>`+`\n` 去尾换行）、`Qwen3` 与 `Llama-3.1`（`<|eot_id|>` 无尾随 `\n`，严禁多切 1 token）。 |
| `pref_sdpo/lora.py` | 注入全层 `q/k/v/o/gate/up/down_proj` LoRA（`r=8, alpha=16.0, dropout=0.05`，参数 `float32`）；提供 `disable_lora(model)` 上下文管理器、checkpoint save/load，以及 `merge_lora_fp32`（`W_fp32 = W_base.float() + (alpha/r)*(B.float() @ A.float())` 后转 `bfloat16`）。 |
| `pref_sdpo/losses.py` | 全部在 `float32` 计算：含 `<EOS>` 的 `Top-K Mixture JSD`（`K=100`，混合支撑 `0.5*(p_S + p_T)` + 尾桶）、`Anchor-KL`（`beta_kl=0.015`, `beta_anc=0.03`）、长度归一化 DPO（`beta=2.0`，供 `Online-DPO` 使用），以及三维探针底层计算原语（$\bar{A}$、基座熵十分位 $\mathcal{T}_{10\%}$）。 |
| `pref_sdpo/memory.py` | 统一抽象 `PreferenceMemory` 工厂，支持 `critique` 与 `edit_pair` 双模去话题输入及 `build_compiler_context()` 输出，并同时实现 4 种后端：<br>1. **`evidence_dual_store`（选项 A）**：每个 `LTM` 槽位除原子规则外额外挂载 **1–2 条去话题的行为证据短语**（保留 *"limit to 3–4 sentences"*、*"use bullet points"* 等可操作措辞，仅剥离题材实体）；入库/晋升阶段执行**同维语义归并**（防单维变体占满 LTM 槽位挤出正交维度如 `formal`）；<br>2. **`anti_drift_m3_shift`（选项 B）**：每轮反馈先经本地冻结基座去话题改写为 1 句完整行为约束再入锚定滑窗；转向检测升级为**嵌入余弦反极性/语义冲突校验 + 连续多轮确认门控**（压低静态流误重置至 0）；<br>3. **`legacy_dual_store` 与 `legacy_m3_shift`**：严格还原老版逻辑，专供 M0.3 同台对照验证修复收益。 |
| `pref_sdpo/compiler.py` | `DistillabilityCompiler`：`K=4` 候选编译（1 贪婪 + 3 采样 `temperature=0.6, top_p=0.9`，3–4 条英文规则 $\le 100$ tokens，含事实保真护栏）；消费 `memory.build_compiler_context()` 提供的规则与证据短语；计算 $\mathcal{M}_{\text{adv}}, \mathcal{M}_{\text{ent}}, \mathcal{M}_{\text{ctrl}}=0.5 C_{\text{sem}} + 0.5 C_{\text{dist}}$，其中 **$C_{\text{sem}} = 0.5 \bar{C}_{\text{sem}} + 0.5 C_{\text{sem}}^{\min}$（加入木桶短板最小维度覆盖）**；门控检验（$\mathcal{M}_{\text{adv}}>0$、$\mathcal{M}_{\text{ent}}\le 0.45$、**$C_{\text{sem}}^{\min} \ge \theta_{\text{cov}}$**、控制触发如 `eos_rate >= 0.25`）与 1 轮诊断驱动重写（`K'=2`）及确定性回退。 |
| `pref_sdpo/datasets.py` | 统一加载 `PRELUDE`（Summarization 5 用户 × 40 train / 40 test；Email 4 用户 × 50 train / 50 test，按 `seed` 严格切分零重叠）与 `HelpSteer2`（按 `seed` 从 8,669 条训练题独立抽 100 题，固定 447 条验证题零重叠；支持 `creative`/`concise`/`creative_concise`/`formal_concise`），以及 `UltraFeedback_ultrachat.json` Anchor 抽样池；内置训练/测试 ID 交集断言（交集非空直接抛异常）。 |
| `pref_sdpo/user_sim.py` | 跨家族模拟用户客户端：实现 `(model, prompt_hash)` 本地 JSON 缓存；内置 `offline_mock` 模式（0-API 确定性返回编辑文本或单句批评及 A/B 偏好选择，供 Stage M0 冒烟与 CPU 测试使用）。 |
| `pref_sdpo/baselines.py` | 统一封装 6 个对比基线：`Base`、`Online-ICL`（复用终态 $P_u^*$）、`Online-DPO`（2 采样 + 长度归一化 DPO + KL）、`Teacher-SFT`（复用 $P_u^*$ 硬 SFT）、`HypReflect`（反思窗口加权假设记忆 + 双侧 Reverse-KL 蒸馏）、`GRASP-RTV`（开环总结 + 原版 RTV 过滤 + Forward-KL）。 |
| `pref_sdpo/bench_memory_m0.py` | Stage M0 专用 0-API 记忆架构头对头复验脚本：加载 Stage 2-2 真实日志，在 S1/S4A/S3 上同台评测 `legacy_dual_store`、`legacy_m3_shift`、`evidence_dual_store`（Opt-A）、`anti_drift_m3_shift`（Opt-B），输出全量对比 JSON 与 Markdown 决策矩阵。 |
| `pref_sdpo/train_online.py` | 统一训练入口 `run(cfg)`：支持 `--backbone`、`--dataset`、`--method`、`--memory_backend`、`--seed`、`--resume`、`--max_rounds`、`--offline_mock_sim`；`AdamW(lr=3e-5, weight_decay=0.01)` + 线性 Warmup 10 步 + 余弦衰减至 `0.2*lr` + `grad_clip=1.0`、`steps_per_round=2`、`replay_k=3`；每 10 轮保存断点，输出 `checkpoints/`、`interactions.jsonl`、`compile_history.jsonl`、`train_summary.json`。 |
| `pref_sdpo/eval_main.py` | 统一评测入口：支持 `PRELUDE` Edit Cost（归一化 Levenshtein 编辑距离 $\times 100$，接受记 `0.0`）与 `Pref. Acc`、`HelpSteer2` `ArmoRM` 第 6 维 `instruction_following × 100` 及 `eos_stop_rate`、以及 `--bench_latency`（20 次 warmup + 测算平均 `prompt_tokens` 与 `ms/query`）。 |
| `pref_sdpo/summarize_table1.py` | 读取产物目录汇总 3-seed `Mean ± Std`、执行 Paired Bootstrap 95% CI 显著性检验，导出 `table1.json`、`table1.md` 与 `table1.tex`。 |

---

### M0.2 编写并运行纯 CPU Mock 单元测试
在 `Pref-SDPO/tests/` 创建以下测试文件（全部使用轻量 Mock tokenizer / Mock 模型张量，不依赖 GPU 与外部网络）：

1. **`tests/test_templates.py`**：
   - 构造分别模拟 `Qwen2`（`<|im_end|>\n`）、`Qwen3`（`enable_thinking=False` 且校验无 `<think>` 标签注入）、`Llama-3.1`（`<|eot_id|>` 无尾随 `\n`）的 Mock Tokenizer；
   - 断言 `full_ids[:len(prompt_ids)] == prompt_ids`、`response_ids[-1] == eos_token_id`、`logit_start` / `logit_end` 切片长度严格对齐，确保不会误切 `Llama-3.1` 最后一个 EOS token。
2. **`tests/test_memory_and_compiler.py`**：
   - 验证 `critique` 与 `edit_pair` 双模式路由与去话题过滤；
   - **针对选项 A（`evidence_dual_store`）**：验证 `LTM` 槽位保留了行为证据短语（如句数约束）、同题不刷计数、同维高频变体归并而不挤出已有正交维度（如 `formal` 稳居 `LTM`）；
   - **针对选项 B（`anti_drift_m3_shift`）**：验证去话题单句改写前置、以及嵌入冲突+连续多轮确认门控在静态孤立噪音下 `False Shifts == 0`；
   - **针对编译器**：验证当任一核心维度覆盖 $C_{\text{sem}}^{\min} < \theta_{\text{cov}}$（木桶短板触发）、$\mathcal{M}_{\text{ent}} > 0.45$ 或 `eos_rate == 0` 时，均会触发 1 轮诊断重写（`did_rewrite == True`），全非法时确定性回退。
3. **`tests/test_losses_and_lora.py`**：
   - 验证 `disable_lora` 上下文切换后参数输出恢复基座等价；
   - 验证 `Top-K Mixture JSD` 对 `p_S == p_T` 时 loss 为 `0`、非负且 `float32` 梯度无 `NaN/Inf`；
   - 验证 `merge_lora_fp32` 合并前后在线性层上的绝对差值 `< 1e-5`（CPU 精度校验）；
   - 验证 `datasets.py` 在 3 个 seed 下 `PRELUDE` 与 `HelpSteer2` 训练/验证集零重叠断言生效。

**执行命令**：
```bash
PYTHONPATH=Pref-SDPO pytest Pref-SDPO/tests -v
```
*要求：全部用例 `PASSED`，0 failed，0 skipped（核心断言不可跳过）。*

---

### M0.3 0-API 记忆架构头对头复验与二选一锁定（GPU, ~15–25 min, 0 API）
使用 `Qwen2-7B-Instruct`（`bfloat16`）+ `Qwen3-Embedding-0.6B` + `ArmoRM-Llama3-8B-v0.1` 运行复验脚本：
```bash
PYTHONPATH=Pref-SDPO python -m pref_sdpo.bench_memory_m0 \
  --model_path /data/zhujiajun/LLM/Qwen2-7B-Instruct \
  --embedder_path /data/zhujiajun/LLM/Qwen3-Embedding-0.6B \
  --armorm_path /data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1 \
  --arms legacy_dual_store,legacy_m3_shift,evidence_dual_store,anti_drift_m3_shift \
  --suites s1,s4a,s3 \
  --output_dir outputs/pref_sdpo_main/_smoke_m0/memory_ab_bakeoff
```
*(若节点权重路径不同，按实测路径替换参数并在 `02_log.md` 登记。)*

1. **三项复验内容（均接入新版 `DistillabilityCompiler` 并于 `helpsteer2_val` 未见题用 ArmoRM 统一打分）**：
   - **S1（3 条静态流：`creative`、`concise`、`formal_concise`）**：记录 `False Shifts`、`Noise Leak`、`R100 ICL IF`、`R100 EOS`；
   - **S4A（4 组疑难编译：`concise_seed42`、`concise_seed456`、`sparse_nlf_fixed`、`formal_concise`）**：记录终态 `IF` 与 `EOS`，并与 Stage 2-2 历史基线（老版 `Verified Fixed-Anchor` 均值 `0.7200`、老版 `Verified Dual-Store` 均值 `0.6696`）直接对比；
   - **S3（局部转向：`formal_verbose → formal_concise`）**：在 `R50 / R65 / R80 / R100` 记录 `formal IF`、`concise IF`、`formal_concise IF`、`EOS` 与 `mean_words`。

2. **量化裁决规则（在 `02_log.md` 逐项打表后执行裁决）**：
   - **硬否决门槛（不满足者直接淘汰）**：
     1. **静态零误触发**：S1 三流 `False Shifts == 0` 且 `Noise Leak == False`；
     2. **局部转向零崩盘**：S3 在 `R80/R100` 必须守住 `formal IF >= 0.70` 且 `mean_words >= 80`（严禁出现老版 `r080` `formal=0.4584, words=33.3` 的塌缩）；
     3. **修复 S4A 二次压缩失真**：S4A 四组平均 `IF` 必须明显高于老版 `Verified Dual-Store`（`0.6696`）且达到老版 `Verified Fixed-Anchor`（`~0.7200`）或更高水平，同时 `concise_seed456` / `sparse_nlf_fixed` 不得出现 `EOS < 0.05` 的失活。
   - **最终锁定准则**：
     - 若仅一方通过全部硬门槛，直接锁定该架构为主模型后端；
     - 若**选项 A（`evidence_dual_store`）** 与 **选项 B（`anti_drift_m3_shift`）** 均通过全部硬门槛：比较 S1（R100 3流均值）、S4A（4组均值）与 S3（R80/R100 `formal_concise IF`）的综合宏平均分——若两者综合差距在 `±0.005` 以内，**优先锁定选项 A（`evidence_dual_store`）**（对 `PRELUDE` 长文编辑流天然零爆窗、双层记忆叙事更完整）；若选项 B 综合分领先 `> 0.010` 或在多维 `formal_concise` 与 S4A 上均显著更强，则锁定 **选项 B（`anti_drift_m3_shift`）**。
   - 裁决完成后，在 `train_online.py` 中将胜出后端设为默认 `--memory_backend`，并将结果写入 `02_log.md` 后再进入 M0.4–M0.5。

---

### M0.4 三基座真实 Tokenizer 与对话模板合规校验（GPU, 0-API）
分别加载本地真实的 `Qwen2-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct` tokenizer 与模型（`bfloat16`），各执行一次短验证：
1. 对每基座构造 5 条测试样本运行 `align_response(..., include_eos=True)`，断言 `full_ids[:len(prompt_ids)] == prompt_ids` 且 `response_ids[-1] == tokenizer.eos_token_id`；
2. 对 `Qwen3-8B` 使用 `enable_thinking=False` 执行 10 条 `max_new_tokens=64` 的裸问题生成，**断言生成文本与完整 token 解码中均 0 次出现 `<think>` 或 `</think>`**；
3. 对 `Llama-3.1-8B-Instruct` 执行 10 条简短回答生成，核实正常终止于 `<|eot_id|>`。

---

### M0.5 基于锁定记忆后端的三基座 5 轮 0-API 全链路冒烟、基线通路与 `merge_lora_fp32` 数值校验（GPU, 0-API）

1. **三基座 `Ours (Pref-SDPO)` 5 轮 0-API 全链路冒烟（共 6 组小跑，统一使用 M0.3 锁定的胜出记忆后端）**：
   - 数据流：`prelude_summ`（1 名测试用户，5 轮编辑流，`Edit-Diff`）与 `hs2_concise`（5 轮批评流，`Critique`），`seed=42`，`--max_rounds 5`，`--offline_mock_sim`；
   - 分别在 `qwen2_7b`、`qwen3_8b`、`llama31_8b` 上执行：
     ```bash
     PYTHONPATH=Pref-SDPO python -m pref_sdpo.train_online \
       --backbone <qwen2_7b|qwen3_8b|llama31_8b> \
       --dataset <prelude_summ|hs2_concise> \
       --method pref_sdpo \
       --memory_backend <M0.3_WINNER> \
       --seed 42 \
       --max_rounds 5 \
       --save_every 2 \
       --offline_mock_sim \
       --output_dir outputs/pref_sdpo_main/_smoke_m0/<backbone>/<dataset>/pref_sdpo/seed_42
     ```
   - 额外断点续跑验证：选定 `qwen2_7b / hs2_concise`，先跑 `--max_rounds 3`，再带 `--resume --max_rounds 5` 续跑至第 5 轮，校验轮次连续无重复、日志与检查点完整衔接。

2. **三大基座 `merge_lora_fp32` 数值等价校验（核心门槛）**：
   - 使用上述 5 轮训练后的三个基座 LoRA 检查点，在同一批 `N = 16` 条验证问题（`max_new_tokens=64` 下的前向序列）上，对比：
     - **状态 A（未合并）**：加载基座 `bfloat16` + 挂载 LoRA（`float32` 适配器）前向计算的 logits；
     - **状态 B（已合并）**：执行 `merge_lora_fp32` 并将 LoRA 卸载后的纯基座 `bfloat16` 前向 logits；
   - 统计并记录 `mean_abs_diff`、`max_abs_diff`（即 `|Δ|`）与 greedy top-1 token 一致率，要求三基座均严格满足 **`|Δ| < 0.002`**。

3. **6 大对比基线离线干跑（主基座 `qwen2_7b`，`--max_rounds 2`，0-API）**：
   - 依次对 `base`、`online_icl`、`online_dpo`、`teacher_sft`、`hyp_reflect`、`grasp_rtv` 在 `hs2_concise` 上运行 2 轮离线冒烟，确认全部基线均可正常加载、更新/推理并落盘标准 `train_summary.json`。

4. **评测、测速与汇总脚本端到端干跑**：
   - 在 `_smoke_m0` 产物上运行 `eval_main.py`（含 `ArmoRM` 打分小样本校验与 `--bench_latency` 20 warmup + 20 题测速）；
   - 运行 `summarize_table1.py` 对 `_smoke_m0` 干跑目录生成样例 `table1.json` / `table1.md` / `table1.tex`，确认脚本无 KeyError 或格式缺失。

---

### M0.6 收尾纪律与文档回写
- 执行过程中实时在 `Stage_M0_infra_and_smoke/02_log.md` 记录每一步命令行、实测耗时、M0.3 选项 A vs B 全量对照表、数值校验结果及任何修 bug 过程；
- 待 M0.1–M0.5 全部跑完且收集齐所有证据后，按 `EXPERIMENT_RULES.md` 编写 `Stage_M0_infra_and_smoke/03_conclusion.md`（正式宣布锁定的主记忆架构及所有门槛判定），并同步回写锁定结果至 [`technical_design.md`](../../plan/technical_design.md)。

---

## 五、退出验收门槛（Go / No-Go Criteria）与止损回退策略

### 5.1 Go / No-Go 验收核查表

| 编号 | 验收项 | 量化通过标准（缺一不可） |
|---|---|---|
| **G1** | 纯 CPU 单元测试 | `pytest Pref-SDPO/tests -v` 全部通过（0 failed / 0 skipped 核心测试） |
| **G2** | **0-API 记忆架构二选一裁决** | 完成选项 A vs 选项 B 在 S1/S4A/S3 的 0-API 同台复验，胜出后端满足：`False Shifts == 0`、`Noise Leak == False`、S3 `R80/R100 formal IF >= 0.70` 且 `mean_words >= 80`、S4A 明显超越老版 `Verified Dual-Store`（`0.6696`）且无 `EOS=0` 失效 |
| **G3** | 三基座 5 轮 0-API 冒烟 | `qwen2_7b` / `qwen3_8b` / `llama31_8b` 使用锁定记忆后端在 `Edit-Diff` 与 `Critique` 双流均完整跑通 5 轮，0 OOM、0 NaN/Inf、0 空回复、外部 API 调用次数 `== 0` |
| **G4** | `Qwen3-8B` 模板合规 | 强制 `enable_thinking=False`，所有校验样本及 5 轮冒烟产物中 `<think>` 泄漏次数 `== 0` |
| **G5** | `Llama-3.1-8B` EOS 对齐 | 动态识别 `<|eot_id|>`（无尾随 `\n`），`align_response` 断言 100% 通过且正常生成 EOS 停止 |
| **G6** | `merge_lora_fp32` 精度一致 | 三个基座合并前后前向输出差异均满足 `|Δ| < 0.002` |
| **G7** | 工程纪律与通路完整 | `git status` 确认未改动任何既有基线文件；`--resume` 断点续跑无误；6 大基线 + `eval_main.py --bench_latency` + `summarize_table1.py` 干跑成功 |

### 5.2 止损与排查策略
- 若 **G1** 失败：立即停止 GPU 提交，优先在 CPU 修复模块逻辑与边界条件后再重跑单测。
- 若 **G2** 出现选项 A 与选项 B 均未通过硬门槛（如静态误触发 > 0、或 S4A 仍偏低、或 S3 仍崩盘）：**立即止损，禁止进入 M0.5 与 Stage M1**；优先检查原子抽取/行为证据挂载 prompt、嵌入归并阈值、$\min C_{\text{sem}}$ 短板阈值 $\theta_{\text{cov}}$ 或多轮确认窗口数，在 0-API 条件下调准后再重跑 `bench_memory_m0`。
- 若 **G4 / G5** 出现模板或 `<think>` 泄漏：检查 `transformers` 版本下 `apply_chat_template` 的参数签名与 `tokenizer.eos_token_id` 返回值，严禁通过正则后处理掩盖问题，必须从 `templates.py` token 切片根源修复。
- 若 **G6** `|Δ| >= 0.002`：检查 `lora.py` 中是否在 `float32` 执行加法并核实 `scaling = alpha / r` 与 `bfloat16` 权重回写顺序，确认无 dropout 未在 `eval()` 模式下关闭的问题。
- **门禁铁律**：以上 G1–G7 任一项未通过，**严禁进入 `Stage M1`**（不得启动任何正式 3-seed 训练或消费外部模拟用户 API）。
