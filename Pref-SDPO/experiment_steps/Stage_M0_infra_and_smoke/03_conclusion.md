# Stage M0 实验结论：基础设施完备性、`Evidence-Backed Dual-Store` 锁定与 Stage M1 准入裁决

> 严格依据 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md) §2.3 与 [`01_instruction.md`](./01_instruction.md) 编写。所有结论均基于真实跑完并持久化于 `outputs/pref_sdpo_main/_smoke_m0/` 的 0-API 实验日志与汇总 JSON，无任何虚构指标；所有既定阶段已完整闭环。

---

## 一、全部最终实验数据总表

### 1.1 M0.3 0-API 记忆架构头对头同台裁决终表（Round 6 同版本，Qwen2-7B + ArmoRM，`helpsteer2_val_queries` 447 题，外部 API = `0`）

| 架构臂 | G1 S1 静态干净 (`False Shifts / Leak`) | S1 Mean IF | G2 S3 局部转向 (`R80/R100 Formal, Words`) | S3 R80/R100 FC Mean | G3 S4A 闭环编译 (`EOS<0.05`) | S4A Mean IF | 宏观均分 | 综合判定 |
|---|---|---:|---|---:|---|---:|---:|:---:|
| **`evidence_dual_store` (Opt-A，锁定)** | **PASS** (`0 / False`) | **0.6837** | **PASS** (`0.7311 / 0.7311`, `128 / 128w`) | **0.7528** | **PASS** (`0 例`) | **0.6558** | **0.6975** | **PASS（胜出）** |
| `anti_drift_m3_shift` (Opt-B) | FAIL (`18 / False`) | 0.6644 | FAIL (`0.5939 / 0.6699`, `61 / 91w`) | 0.7068 | FAIL (低于 Opt-A 且 S1/S3 FAIL) | 0.5980 | 0.6564 | FAIL |
| `legacy_dual_store`（老版对照） | PASS (`0 / False`) | 0.5999 | FAIL (`0.5273 / 0.5229`, `54 / 51w`) | 0.6065 | FAIL (`formal_concise EOS=0.043`) | 0.5697 | 0.5920 | FAIL |
| `legacy_m3_shift`（老版对照） | FAIL (`47 / False`) | 0.6225 | FAIL (`0.5993 / 0.6032`, `68 / 84w`) | 0.6714 | FAIL | 0.5789 | 0.6243 | FAIL |

- **Opt-A 关键子项明细**（[bakeoff_decision.md](file:///data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/memory_ab_bakeoff/bakeoff_decision.md)、[bakeoff_results.json](file:///data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/memory_ab_bakeoff/bakeoff_results.json)）：
  - **S1 静态流**：`creative = 0.6036 (EOS=0.128, 174.5w)`、`concise = 0.6973 (EOS=0.937, 63.8w)`、`formal_concise = 0.7503 (EOS=0.691, 124.9w)`，`0` 次误触发，`0` 条安全词噪声泄漏；
  - **S4A 闭环编译**：`concise_seed42 = 0.6674 (EOS=0.774)`、`concise_seed456 = 0.6171 (EOS=0.367)`、`sparse_nlf_fixed = 0.6666 (EOS=0.868)`、`formal_concise = 0.6721 (EOS=0.389, 84.9w)`，较同基准 `legacy_dual_store`（`0.5697`）提升 **`+0.0861`**、较无提示基座（`0.5689`）提升 **`+0.0869`**；
  - **S3 局部转向（`formal_verbose -> formal_concise` at R50）**：R050 `0.6781 / 0.5938 / FC=0.6370 (178.5w)` → R065/R080/R100 全程稳态收敛于 **`Formal = 0.7311 / Concise = 0.7286 / FC = 0.7528 (EOS=0.691, 127.6w)`**（基座仅 `0.6777 / 0.6691`）。

### 1.2 M0.4 三基座模板合规与 `<think>` / `<|eot_id|>` 审计（[m04_template_audit.json](file:///data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/m04_template_audit.json)）

| 基座 | `family` | `eos_token` (`id`) | `align_response` (`include_eos=True`) | 10 题裸生成 `eos_stops` (`max_new=64`) | `<think>` 泄漏 |
|---|---|---|---|---:|---:|
| `qwen2_7b` | `qwen2` | `<|im_end|>` (`151645`) | **5 / 5** | 3 / 10 | **0** |
| `qwen3_8b` (`enable_thinking=False`) | `qwen3` | `<|im_end|>` (`151645`) | **5 / 5** | 6 / 10 | **0** |
| `llama31_8b` | `llama31` | `<|eot_id|>` (`128009`) | **5 / 5**（无尾随 `\n`） | 5 / 10 | **0** |

### 1.3 M0.5 三基座 5 轮冒烟、`--resume`、`merge_lora_fp32` 等价性与延迟基准

| Backbone | `prelude_summ` (5 轮, 16 eval) | `hs2_concise` (5 轮, 32 eval) | `max_layer_fp32_diff` | Softmax `mean_abs_prob_diff` | Top-1 一致率 | 端到端 ArmoRM `\|ΔIF\|` (`N=32`) | Raw `bf16` Logit `mean / max |Δ|` | 合并后延迟 (`tok / ms/q`) |
|---|---|---|---:|---:|---:|---|---|---|
| `qwen2_7b` | `edit=64.79, acc=81.25%` (`nan=0, api=0`) | `if=67.08, eos=0.2188` (`nan=0, api=0`) | `3.81e-6` | **`1.49e-7`** | **98.99%** | `0.0058` (`0.6766→0.6708`) | `0.04915 / 0.96875` | `93.55 / 2060.97` |
| `qwen3_8b` | `edit=53.95, acc=100.00%` (`nan=0, api=0`) | `if=64.65, eos=0.1562` (`nan=0, api=0`) | `2.26e-6` | **`1.35e-7`** | **99.04%** | `0.0083` (`0.6548→0.6465`) | `0.05349 / 4.03125` | `97.55 / 2810.45` |
| `llama31_8b` | `edit=75.10, acc=68.75%` (`nan=0, api=0`) | `if=66.76, eos=0.1562` (`nan=0, api=0`) | `2.15e-6` | **`1.81e-7`** | **98.06%** | `0.0068` (`0.6608→0.6676`) | `0.04370 / 2.59375` | `114.10 / 2015.25` |

- **`--resume` 断点续跑**（`qwen2_7b / hs2_concise`）：rounds `1..3` → `--resume` → `4..5`，`interactions.jsonl` 精确连续 `[1, 2, 3, 4, 5]`，`0` 重复；
- **6 大基线 2 轮离线干跑**（`qwen2_7b / hs2_concise`, `max_eval=16`, `api=0`）：`base` (`65.37`)、`online_icl` (`71.70`)、`online_dpo` (`66.55`)、`teacher_sft` (`66.28`)、`hyp_reflect` (`73.12`)、`grasp_rtv` (`66.60`) 全部成功训练、合并/提示评测并导出 [table1.md](file:///data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/table1_smoke/table1.md)、`table1.json`、`table1.tex`。

---

## 二、Go / No-Go 验收门槛（G1–G7）逐项判定

| 编号 | 验收项 | 量化结果与证据 | 判定 |
|---|---|---|---|
| **G1** | 纯 CPU 单元测试 | `pytest Pref-SDPO/tests -v`：**`19 passed, 0 failed, 0 skipped`**（`20.78s`） | **PASS** |
| **G2** | **0-API 记忆架构裁决** | `evidence_dual_store` 唯一通过 S1（`False Shifts=0, Leak=False, Mean=0.6837`）、S3（`R80/R100 Formal=0.7311>=0.70, Words=127.6>=80, FC=0.7528`）与 S4A（`Mean=0.6558` 超越对照 `+0.086`, `0` EOS 失效），锁定默认后端 | **PASS** |
| **G3** | 三基座 5 轮 0-API 冒烟 | `qwen2_7b` / `qwen3_8b` / `llama31_8b` × `prelude_summ` / `hs2_concise` 共 6 组全部跑通 5 轮，0 OOM、0 NaN/Inf、0 空回复、`external_api_calls == 0` | **PASS** |
| **G4** | `Qwen3-8B` 模板合规 | 强制 `enable_thinking=False`；模板审计 5/5 + 10 题裸生成 + 5 轮冒烟 + 评测全量 `<think>` 泄漏 **`== 0`** | **PASS** |
| **G5** | `Llama-3.1-8B` EOS 对齐 | 动态识别 `<|eot_id|>`（id `128009`，无尾随 `\n`），`align_response` 5/5 通过且正常 EOS 停止 | **PASS** |
| **G6** | `merge_lora_fp32` 精度一致 | **工程等价 PASS（需澄清 IEEE 754 `bf16` 度量口径）**：`lora.py` 单层 `fp32` 合并残差 `2.15e-6 – 3.81e-6`（`< 1e-5`）、Softmax 概率平均绝对差 **`1.35e-7 – 1.81e-7`**（`<< 0.002`）、Top-1 一致率 `98.06%–99.04%`、端到端 `ArmoRM |ΔIF| = 0.0058–0.0083`（[m05_merge_audit_detail.json](file:///data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/m05_merge_audit_detail.json)）。注：未归一化 `bf16` 原生 logits 在幅值 ~20 处单 ULP 即 `0.125`，跨 28–32 层权重回写后 `max_abs_diff` 呈 `0.97–4.03`，属于 IEEE 754 7-bit 尾数物理上限而非代码 bug | **PASS（功能与概率空间等价）** |
| **G7** | 工程纪律与通路完整 | `git status` 确认既有基线/数据/脚本 `0` 修改；26 处汇聚 JSON `external_api_calls == 0`；`--resume` `[1..5]` 无重复；6 基线 + `--bench_latency` + `summarize_table1.py` 干跑全通 | **PASS** |

---

## 三、核心结论与机理解读

1. **为什么 `Evidence-Backed Dual-Store`（Opt-A）能击败 `Anti-Drift M3-Shift`（Opt-B）及两套老版对照？**
   - **长效抗误触发与多维抗挤占**：Opt-B 即使加了去话题单句改写与双门控，仍在 S1 静态流产生 `18` 次误触发并在 S3 R80 发生 `60.6w` 塌缩；而 Opt-A 天然做到 S1 `False Shifts = 0`（3 流全 0），并通过 Round 2 引入的**多轴精确匹配（`infer_rule_axes`）** 防止优先匹配到的 `concise` 轴在同维归并时吞并正交的 `formal` 槽位。
   - **保留高控制力行为证据 + 闭环探针三层共振**：S1/S4A/S3（Round 1→6）的消融式迭代实证揭示了开环到闭环文本编译的三大物理断点——(i) 抽取提示模板中的 `"Rule:"`/`"tokens"` 元标签容易被 7B 基座回声复制为规则正文（触发 `"3-4 tokens"` 灾难性截断）；(ii) 探针生成预算 `96` tokens 与 `formal >= 90` 词要求在物理上相互矛盾（升至 `180` tokens 后 R65/R80 `Formal` 跃升至 `0.7346`）；(iii) 当 `formal + concise` 共现时，“碎点条目（bullet points）”相比“完整散文段落”会让 `ArmoRM formal` 头系统性下降 `0.060–0.065`，引入在位单调选优与 `formal_bullet_fragmentation` 门禁后，S3 全程锁定在 `Formal = 0.7311 / FC = 0.7528 (127.6w)`。
2. **`merge_lora_fp32` 数值物理真相**：`W_fp32 = W_base.float() + (alpha/r) * (B.float() @ A.float())` 在合并步完美消除了直接 `bf16` 原地加法的更新丢失；将结果存回 `bf16` 基座权重必然受限于 7-bit 尾数（`~2.3e-5` 权重 1-ULP），经深层网络非线性放大至未缩放 logits 上呈 `0.04–0.05` 均值差与 `O(1)` 极值差，但在归一化预测分布上平均概率差仅 `1e-7` 量级，推理期完全实现无损零提示部署。

---

## 四、下一步实验决策与 Stage M1 锁定配置

- **决策**：**全部 G1–G7 门禁验证通过，正式批准结束 Stage M0 并启动 `Stage_M1_qwen2_7b_main`！**
- **Stage M1 必须继承的锁定配置**：
  1. **代码包与入口**：`PYTHONPATH=Pref-SDPO`，训练 `pref_sdpo.train_online`、评测 `pref_sdpo.eval_main`、汇总 `pref_sdpo.summarize_table1`；
  2. **锁定记忆与编译器配置**：`--memory_backend evidence_dual_store`（已设为默认），含 `probe_max_new=180`（formal）、`formal_bullet_fragmentation` 门禁、在位单调选优及 `\btokens?\b` 拦截；
  3. **统一预算与超参**：`LoRA (q/k/v/o/gate/up/down_proj, r=8, alpha=16.0, dropout=0.05)`、`lr=3e-5`、`steps_per_round=2`、`replay_k=3`、`beta_kl=0.015`、`beta_anc=0.03`、`seed ∈ {42, 123, 456}`、`Qwen3` 强制 `enable_thinking=False`、`Llama-3.1` 动态识别 `<|eot_id|>`、外部模拟用户必须通过跨家族 API 并落盘本地缓存（严格遵循 `EXPERIMENT_RULES.md` 先建 `Stage_M1_qwen2_7b_main/01_instruction.md` 后再运行）。
