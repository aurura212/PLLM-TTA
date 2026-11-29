# Phase 1A 实验记录：零 API 离线 LoRA 自蒸馏验证

- **实验日期**：2026-11-29
- **代码提交**：`d8b3af7`（`master` 分支，全部 39 项单元测试通过）
- **基座模型**：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`bfloat16`）
- **评测奖励模型**：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`（`rm_eval.PersonalizationRMEvaluator`，`attribute="creative"`，指标 `armorm_instruction_following`）
- **运行硬件**：Slurm GPU 分区单卡 NVIDIA H100 80GB HBM3（Pilot Job `97106`、Full Job `97394`）
- **API 费用**：0 元（全离线复用已有数据与本地模型）

---

## 一、实验目的与背景

在 Phase 0 诊断（`outputs/phase0_diag/qwen2_7b_pref_induced/summary.json`）确认 `Qwen2-7B-Instruct` 在跨题偏好准则 $P_u$ 下具备有效自教师信号（`acc_sdpo_adv = 0.7625`、`auc_sdpo_adv = 0.6927`、`topk_mass_mean = 0.9964`）后，Phase 1A 旨在**零 API 成本**下验证：

1. 将自然语言偏好反馈通过 **LoRA 自蒸馏（`PLLM-SDPO`）** 内化进 7B 参数后，在严格未见测试集上能否稳定超越 `Base-ZeroShot`、`Online-DPO (LoRA)` 和 `T-POP`；
2. 对比 `T = 0, 10, 20, 40, 60, 100` 轮的学习曲线，验证自然语言自蒸馏在前期（前 20–60 轮）的样本效率优势；
3. 锁定稳态超参（`lr`、`lambda_dpo`、`beta_kl`），确认无复读/截断/崩坏现象，为进入 Phase 1B 真实 On-Policy 在线闭环提供基准。

---

## 二、数据划分与零泄漏控制

- **全量题库**：`data/personal_preference_eval_preference_data.json`（548 道唯一问题）。
- **离线训练流（100 题）**：
  - 问题集：`outputs/tpop-increment/20261127_162707/assistant-critique/training_queries.json`（与 `choice/training_queries.json` 完全一致）。
  - 交互记录：`outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl`（100 条完整记录，0 条跳过；`label=0` 52 条、`label=1` 48 条；回复均长 ~100 词 / `max_new_tokens=128`）。
  - 训练时严格剥离原属性提示词 `"Your answer should be creative as much as possible."`，学生模型仅见裸问题 `query`。
- **严格留出未见测试集（448 题）**：全量 548 题减去 100 训练题的精确补集，与训练集及跨题准则 $P_u$ 来源（前 20 条 `critique.comment` 归纳的 `GUIDELINE_INDUCED`）零重叠。
- **已有 T-POP 基线（直接提取同 448 题）**：
  - `T-POP (choice)`：`0.504894`（`20261127_162707/choice/scores.jsonl`）
  - `T-POP (assistant-critique)`：`0.506311`（`20261127_162707/assistant-critique/scores.jsonl`）

---

## 三、实现规格与核心模块

`tpop` 环境未安装 `peft`，因此采用零新增依赖的纯 PyTorch 实现，且保持零入侵不破坏原有基线：

- `tta_sdpo/lora.py`：纯 PyTorch `LoRALinear` 与 `disable_lora(model)` 上下文管理器，单份 `Qwen2-7B-Instruct` 权重即可同时充当可训练学生 $\pi_\theta$、冻结参考 $\pi_0$ 与冻结自教师 $q(\cdot \mid x, P_u)$。
  - 注入层：28 层全部 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`（共 196 个线性层）。
  - 参数配置：`r = 8`, `alpha = 16.0`, `dropout = 0.05`，可训练参数 **20,185,088**（占总参数 7,635,801,600 的 **0.26%**），$B = 0$ 初始化保证 $T=0$ 与基座严格等价。
- `tta_sdpo/losses.py`（全 `float32` 计算）：
  - **混合支撑集 Top-100 JSD（$\mathcal{L}_{\text{SDPO}}$）**：在混合分布 $m_k = \frac{1}{2}(\pi_\theta^{\text{detach}} + q_k)$ 的 Top-100 + 1 个尾项上计算 $\mathrm{JSD}(\tilde{\pi}_\theta \| \tilde{q}_k)$，保证同时覆盖学生与教师高概率词元。
  - **DPO 损失（$\mathcal{L}_{\text{DPO}}$）**：标准序列总对数似然 DPO（$\beta_{\text{DPO}} = 0.1$）。
  - **Top-100 KL 锚定（$\mathcal{L}_{\text{KL}}$）**：$\mathrm{KL}(\tilde{\pi}_\theta \| \tilde{\pi}_0)$（$\beta_{\text{KL}} = 0.05$）。
- `tta_sdpo/train_offline.py`：按 `query_index = 0..99` 模拟在线到达；每轮执行 `steps_per_round = 2` 步（当前样本 + 随机回放最多 `replay_k = 3` 条历史样本），共 200 次 AdamW 更新（`weight_decay = 0.01`, `warmup_steps = 10`, `grad_clip = 1.0`, `seed = 42`）。
  - `online_dpo`：仅用 `(x, y_win, y_lose)`，损失 $\mathcal{L}_{\text{DPO}} + \beta_{\text{KL}}\mathcal{L}_{\text{KL}}$。
  - `nlf_only`：**完全不读取 `label`**，仅用 $P_u$ 对无标签 `(r1, r2)` 对称计算 $\mathcal{L}_{\text{SDPO}} + \beta_{\text{KL}}\mathcal{L}_{\text{KL}}$。
  - `sdpo_hybrid`：$\mathcal{L}_{\text{SDPO}} + \lambda_{\text{DPO}}\mathcal{L}_{\text{DPO}} + \beta_{\text{KL}}\mathcal{L}_{\text{KL}}$（$\lambda_{\text{DPO}} = 0.2$）。
- `tta_sdpo/eval_offline.py`：统一 Qwen2 `chat_template`、贪婪解码（`do_sample=False`）、`max_new_tokens=128`、`eval_batch_size=32`、ArmoRM `rm_batch_size=128`，自动输出防崩坏统计（`empty_rate`, `rep_4_mean`, `distinct_2`）、配对 95% Bootstrap CI 与 10 题定性并排样本。
- `tests/test_train_offline.py`：5 项纯 CPU 单元测试；全仓库共 39 项单元测试全部通过。

---

## 四、超参稳态 Pilot（Job `97106`，零测试集泄漏）

仅在 100 条训练集上观察 `sdpo_hybrid` 的训练曲线与训练集重生成防崩坏指标（全程未接触 448 道测试题）：

| `lr` | `final_loss_sdpo` | `final_loss_dpo` | `mean_loss_kl_last10` | `rep_4_mean`（100 题） | `distinct_2` | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `base_seen` | — | — | — | 0.00062 | 0.7686 | — |
| `1e-5` | 0.0365 | 0.2226 | 0.1418 | 0.00060 | 0.7721 | 217.5 s |
| **`3e-5`（选定）** | **0.0260** | **0.0885** | **0.2452** | **0.00065** | **0.7751** | **220.7 s** |
| `5e-5` | 0.0269 | 0.0724 | 0.2629 | 0.00047 | 0.7860 | 223.5 s |

结论：三组学习率均无崩坏（`empty_rate = 0`，`rep_4_mean < 0.0007`），选定 `lr = 3e-5`（`sdpo` 收敛最低、`KL < 0.25`、梯度范数平稳）进入全量 6 组对照。

---

## 五、全量 6 组对照实验结果（Job `97394`，448 道严格未见题）

完整原始指标见 `outputs/phase1a_offline/eval_unseen/summary.json`，定性抽样见 `outputs/phase1a_offline/eval_unseen/qualitative_samples.md`。

### 1. 主分数与防崩坏指标

| 组别 | 反馈来源 | 测试 Prompt | ArmoRM 均分 | Δ vs `Base` (95% CI) | Δ vs `T-POP critique` | `mean_words` | `rep_4_mean` | `distinct_2` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **1a. `Base-ZeroShot`** | 无 | 裸问题 | **0.4397** | — | -0.0666 | 97.7 | 0.00067 | 0.6015 |
| **1b. `Base-ZeroShot (+attr)`** | 无 | 原属性提示 | **0.5329** | +0.0932 `[+0.0865, +0.0999]` | +0.0266 | 98.7 | 0.00048 | 0.6348 |
| **2a. `T-POP (choice)`**（已有） | 100 A/B | 原属性提示 + 40-beam | **0.5049** | +0.0652 | -0.0014 | 100.0 | 0.00419 | 0.6129 |
| **2b. `T-POP (critique)`**（已有） | 100 A/B + critique | 原属性提示 + 40-beam | **0.5063** | +0.0666 | — | 99.9 | 0.00411 | 0.6164 |
| **3. `Prompt-Guideline (ICL)`** | $P_u$（无训练） | `query + P_u` | **0.5642** | +0.1245 `[+0.1174, +0.1317]` | +0.0578 | 100.4 | 0.00014 | 0.6128 |
| **4. `Online-DPO (LoRA)` @100** | 仅 100 A/B | **裸问题** | **0.4780** | +0.0383 `[+0.0326, +0.0441]` | -0.0283 | 97.3 | 0.00037 | 0.6274 |
| **5a. `PLLM-SDPO (NLF only)` @60** | **仅 $P_u$（零 A/B）** | **裸问题** | **0.5217** | **+0.0820** | **+0.0154** | 99.0 | 0.00044 | 0.6315 |
| **5b. `PLLM-SDPO (NLF only)` @100** | **仅 $P_u$（零 A/B）** | **裸问题** | **0.5123** | **+0.0727** `[+0.0661, +0.0792]` | **+0.0060** | 99.4 | 0.00052 | 0.6212 |
| **6a. `PLLM-SDPO-Hybrid` @100** | A/B + $P_u$ | **裸问题** | **0.4981** | +0.0584 `[+0.0523, +0.0647]` | -0.0083 | 97.7 | 0.00049 | 0.6341 |
| **6b. `PLLM-SDPO-Hybrid (+P_u)`** | A/B + $P_u$ | `query + P_u` | **0.5697** | **+0.1300** `[+0.1221, +0.1379]` | **+0.0634** | 100.2 | 0.00036 | 0.5960 |
| **6c. `PLLM-SDPO-Hybrid (+attr)`** | A/B + $P_u$ | 原属性提示 | **0.5582** | **+0.1185** `[+0.1110, +0.1261]` | **+0.0519** | 99.1 | 0.00065 | 0.6318 |

> 关键配对检验：
> - `PLLM-SDPO (NLF only) @100` vs `Online-DPO @100`：**+0.0343**（95% CI `[+0.0278, +0.0409]`，显著领先）
> - `PLLM-SDPO (NLF only) @100` vs `T-POP (choice)`：**+0.0075**（95% CI `[+0.0003, +0.0147]`，裸题反超带提示的 T-POP）
> - `PLLM-SDPO-Hybrid @100` vs `Online-DPO @100`：**+0.0200**（95% CI `[+0.0140, +0.0262]`）

### 2. 学习曲线（$T = 0, 10, 20, 40, 60, 100$，裸问题测试）

| 方法 \ 轮次 $T$ | `T=0` | `T=10` | `T=20` | `T=40` | `T=60` | `T=100` |
|---|---:|---:|---:|---:|---:|---:|
| `Online-DPO (LoRA)` | 0.4397 | 0.4479 | 0.4508 | 0.4525 | 0.4603 | 0.4780 |
| **`PLLM-SDPO (NLF only)`** | 0.4397 | 0.4473 | **0.4689** | **0.5087** | **0.5217** | **0.5123** |
| `PLLM-SDPO-Hybrid` (`λ_dpo=0.2`) | 0.4397 | 0.4458 | 0.4539 | 0.4736 | 0.4795 | 0.4981 |

---

## 六、公平口径耗时对比（训练 + 推理）

按同口径拆分为「100 条离线纯训练」「在线增量单轮更新」与「测试推理」三项：

| 方法 | 100 条纯训练耗时 | 第 100 轮单轮更新耗时 | 推理单题延迟 | 备注 |
|---|---:|---:|---:|---|
| **`Base` / `Prompt-Guideline (ICL)`** | 0 s | 0 s | **66.0–66.8 ms/题** | 448 题总耗时 ~29.6–29.9 s |
| **`T-POP (choice)` 第 100 轮拟合** | **105 s (1.75 min)** | **105 s**（$O(t)$ 从头重训 100 ep） | **~18–37 s/题** | `19:19:52→19:21:37`（双路共享单卡）；40-beam 重排 |
| **`T-POP (critique)` 第 100 轮拟合** | **164 s (2.73 min)** | **164 s**（$O(t)$ 从头重训 100 ep） | **~18–37 s/题** | `20:16:52→20:19:36`（双路共享单卡）；含 99 条改写 |
| **`Online-DPO (LoRA)`** | **186.7 s (3.11 min)** | **1.87 s**（$O(1)$ 2 步 replay） | **114.2 ms/题** | 合并 LoRA 后降回 ~66 ms/题 |
| **`PLLM-SDPO-Hybrid (LoRA)`** | **213.6 s (3.56 min)** | **2.14 s**（$O(1)$ 2 步 replay） | **115.5 ms/题** | 合并 LoRA 后降回 ~66 ms/题 |
| **`PLLM-SDPO (NLF only, LoRA)`** | **216.9 s (3.62 min)** | **2.17 s**（$O(1)$ 2 步 replay） | **114.8 ms/题** | 合并 LoRA 后降回 ~66 ms/题 |

- **离线单次拟合**：`T-POP` 第 100 轮拟合（1.75–2.73 min）与 `PLLM-SDPO` 100 轮全流（3.56–3.62 min）同量级，且 T-POP 略快；
- **在线增量累计训练**：`T-POP` 每轮从头重训复杂度 $O(T^2)$，`PLLM-SDPO` 固定小步 replay 复杂度 $O(T)$（第 100 轮仅 ~2.1 s）；
- **推理部署速度**：`PLLM-SDPO` 相比 `T-POP` 快 **150×–500×**。

---

## 七、核心发现与对 Phase 1B 的直接启示

1. **自然语言自蒸馏（`NLF only`）机制在 7B 上充分成立**：完全不依赖 A/B 标签，仅用 $P_u$ 做词元级 Top-100 JSD 自蒸馏，40 轮即超越带提示的 `T-POP`，60 轮达 `0.5217`，前 40 轮提分速率约为 `Online-DPO` 的 5 倍，且零崩坏。
2. **离线 `Hybrid` 略低于 `NLF only` 的原因定位**：`online_dpo` 后期梯度范数震荡至 `12.16–14.25`（而 `nlf_only` 稳定在 `0.025–0.065`）；旧 T-POP 离线正样本 `y_win` 本身由裸续写生成、仍偏向常规列表风格，`lambda_dpo = 0.2` 引入的离线偏好噪声部分抵消了自教师的纯净信号。进入 Phase 1B 真 On-Policy 在线闭环后，应调低 `lambda_dpo`（如 `0.05`）并配合样本门控 M5 过滤噪声对。
3. **与强无训练基线 `Prompt-Guideline (ICL)`（0.5642）的关系**：纯参数内化 `NLF only` 在零提示条件下已追回 ICL 全部增益的约 **66%**，且与 $P_u$ 叠加后达到全场最高 **0.5697**。后续 Phase 1B / Phase 2 应重点补齐自动偏好准则归纳更新模块 M3，并在**逆模型先验属性（如 `concise`）、多维隐式约束、在线偏好漂移**以及**长交互历史下对比 ICL 上下文膨胀**等场景中拉开与纯 ICL 的核心优势。
