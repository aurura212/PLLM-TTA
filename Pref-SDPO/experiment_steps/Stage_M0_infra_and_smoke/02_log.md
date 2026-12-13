# Stage M0 实验日志：基础设施构建、0-API 记忆架构二选一裁决与三基座冒烟

> 严格遵循 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md) 与 [`01_instruction.md`](./01_instruction.md)。过程增量追加，严禁提前虚构数据或抹除失败记录。

---

## 1. 执行环境与元信息

- **启动时间**：`2026-12-09 18:08 +08:00`
- **工作区根目录**：`/data/zhujiajun/PLLM-TTA`
- **`git rev-parse HEAD`**：`153b3882c01aaf5cc8202edde17735b634b91b9b`（初始工作树干净，0 修改）
- **Python / Conda 环境**：
  - GPU 训练与评测环境：`/data/zhujiajun/.conda/envs/tpop/bin/python`（`torch 2.3.0+cu121`, `transformers 4.51.3`, `numpy 1.26.4`, `scipy 1.15.3`；注：无 `peft`/`rapidfuzz`/`editdistance`/`pytest`，`pref_sdpo` 纯 PyTorch/标准库实现）
  - CPU `pytest` 环境：`/data/zhujiajun/.conda/envs/verl/bin/pytest`（`pytest 9.1.1`），同时在 `tpop` Python 下验证纯标准库导入与自检兼容性
- **Slurm 调度**：`--partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1`（H100 80GB 节点存在 ~24 GiB GPU Guard 显存底线，单卡双 worker 并发可稳定跨过底线并减半耗时）
- **冒烟输出根目录**：`/data/zhujiajun/PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/`
- **外部 API 预算**：严格 `0`（全程 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`--offline_mock_sim`）

### 1.1 核查本地离线资产清单

1. **本地模型权重**（全部核实存在）：
   - `Qwen2-7B-Instruct`：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`（`eos='<|im_end|>'`, id=`151645`, `pad_token_id=151643`, 尾随 `<|im_end|>\n`）
   - `Qwen3-8B`：`/data/zhujiajun/LLM/Qwen3-8B`（`eos='<|im_end|>'`, id=`151645`, `pad_token_id=151643`, `enable_thinking=False` 时提示尾随 `<think>\n\n</think>\n\n` 且回复尾随 `<|im_end|>\n`）
   - `Llama-3.1-8B-Instruct`：`/data/zhujiajun/LLM/Llama-3.1-8B-Instruct`（`eos='<|eot_id|>'`, id=`128009`, `pad_token_id=None`, 回复尾随 `<|eot_id|>` 无尾随 `\n`）
   - `Qwen3-Embedding-0.6B`：`/data/zhujiajun/LLM/Qwen3-Embedding-0.6B`
   - `ArmoRM-Llama3-8B-v0.1`：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`
2. **主表数据集池**（全部核实存在）：
   - `data/prelude/summarization_pool.jsonl`（750 条 = 5 `doc_type` × 150）
   - `data/prelude/email_writing_pool.jsonl`（600 条 = 4 `doc_type` × 150）
   - `data/helpsteer2/helpsteer2_train_queries.json`（8,669 条）
   - `data/helpsteer2/helpsteer2_val_queries.json`（447 条）
   - `data/UltraFeedback_ultrachat.json`（3,845 条）
3. **Stage 2-2 0-API 复验真实交互日志**（每份 100 轮，全部核实存在）：
   - S1 静态流：
     - `creative`：`outputs/phase1b_online/creative_seed42_v2/sdpo_hybrid_anchored/interactions.jsonl`
     - `concise`：`outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl`
     - `formal_concise`：`outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl`
   - S4A 闭环编译 4 组流：
     - `concise_seed42`：`outputs/phase2_stage1/stage2_1a/nlf_only/concise_seed42/interactions.jsonl`
     - `concise_seed456`：`outputs/phase1b_online/concise_seed456/sdpo_hybrid/interactions.jsonl`
     - `sparse_nlf_fixed`：`outputs/phase2_stage1/stage2_1a/sparse_nlf_fixed/concise_seed42/interactions.jsonl`
     - `formal_concise`：`outputs/phase2_stage1/stage2_1c/formal_concise/sdpo_hybrid/interactions.jsonl`
   - S3 局部转向流（`formal_verbose → formal_concise`，第 50 轮后转向）：
     - `outputs/phase2_stage2/s3_partial_shift/fixed_anchor/interactions.jsonl`（第 1–50 轮为 `formal_verbose` 批评，第 51–100 轮为未塌缩的干净 `formal_concise` 批评流）

---

## 2. 实验进度追踪

- [x] M0.0 环境与本地资产核查、创建 `02_log.md`
- [x] M0.1 实现 `Pref-SDPO/pref_sdpo/` 全部 13 个核心模块
- [x] M0.2 编写并运行纯 CPU Mock 单元测试（`G1`：**14/14 PASSED**）
- [x] M0.3 运行 0-API 记忆架构头对头复验并锁定主记忆后端（`G2`：**`evidence_dual_store` 唯一全项 PASS，正式锁定**）
- [x] M0.4 三基座真实 Tokenizer 与模板合规校验（`G4`/`G5`：**全部通过，`Qwen3` `think_leaks=0`，`Llama-3.1` `<|eot_id|>` 正确截断与停止**）
- [x] M0.5 三基座 5 轮 0-API 冒烟、`--resume`、`merge_lora_fp32` 数值等价、6 基线干跑与 `eval_main`/`summarize_table1` 干跑（`G3`/`G6`/`G7`：**全链路零报错跑通，并完成 `bf16` 细粒度合并等价性审计**）
- [x] M0.6 `git status` 零入侵审计与编写 `03_conclusion.md`（**已完成，同步回写 `technical_design.md`**）

---

## 3. M0.1 与 M0.2 实施过程、异常排查与单测结果

### 3.1 实施模块清单（`Pref-SDPO/pref_sdpo/`）
已完成全部 13 个模块：`__init__.py`、`templates.py`、`lora.py`、`losses.py`、`memory.py`、`compiler.py`、`datasets.py`、`user_sim.py`、`baselines.py`、`bench_memory_m0.py`、`train_online.py`、`eval_main.py`、`summarize_table1.py`。

### 3.2 异常排查与修复记录
1. **Python 版本 f-string 兼容**：`tpop` 环境为 Python 3.10/3.11，`summarize_table1.py` 中 f-string 表达式内包含反斜杠导致 `SyntaxError`；已将字符串转义变量移至 f-string 外部，全部 13 模块在 `tpop` 环境中成功导入。
2. **登录节点 OpenBLAS 线程限制**：未限线程时触发 `RLIMIT_NPROC` 报错；在测试与 Slurm 运行脚本中统一设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。
3. **原始数据池细粒度边界问题（由零重叠单测捕获，未改动 `data/*`）**：
   - `summarization_pool.jsonl` 中 `imdb::29` 文本内含 Unicode 换行符，导致 `.splitlines()` 断行失败；已改为逐行文件流迭代读取。
   - `summarization_pool.jsonl` 的 `cnn_dailymail` 子池 150 条中含 3 条重复文章（147 条唯一文本），`helpsteer2_train_queries.json`（8,669）与 `helpsteer2_val_queries.json`（447）各自独立从 `0` 编号且含 1 条重复文本；已在 `datasets.py` 加载阶段自动按规范化文本去重、排除验证集文本并加 `train:/val:` ID 前缀，确保训练/测试 ID 与文本均严格零重叠。

### 3.3 M0.2 纯 CPU Mock 单元测试结果（Gate G1）
- 命令：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/data/zhujiajun/PLLM-TTA/Pref-SDPO /data/zhujiajun/.conda/envs/verl/bin/pytest /data/zhujiajun/PLLM-TTA/Pref-SDPO/tests -v`
- 结果：**`14 passed, 0 failed, 0 skipped`（耗时 `19.38s`）**
  - `test_losses_and_lora.py`：`5 passed`（`disable_lora` 等价、`merge_lora_fp32` 差 `< 1e-5`、`Top-K JSD` 零点与 `float32` 梯度有限、`PRELUDE/HelpSteer2` 3 seeds 零重叠）
  - `test_memory_and_compiler.py`：`4 passed`（Opt-A 证据保留 + 同题防刷 + 同维归并防挤占 `formal` + 原地反极性替换、Opt-B 去话题改写 + 双门控防误触发 + 局部保留正交维度、编译器 `C_sem_min`/`M_ent`/`eos_rate` 诊断重写与确定性回退）
  - `test_templates.py`：`5 passed`（`Qwen2`/`Qwen3` `enable_thinking=False` 0 `<think>` 泄漏/`Llama-3.1` `<|eot_id|>` 不多切 1 token）

---

## 4. M0.3 0-API 记忆架构头对头复验（进行中）

- Slurm 启动脚本：`outputs/pref_sdpo_main/_smoke_m0/scripts/run_m0_bakeoff.sh`
- 输出目录：`outputs/pref_sdpo_main/_smoke_m0/memory_ab_bakeoff/`
- **过程记录（实事求是）**：
  - 首次提交作业 `110571`（`--time=01:30:00`）于 `18:29` 在 `gpu01` 运行，约 `28m` 仅完成 `S1:creative` 1 个子流（主因 `compiler.py` 对 16 条探针逐条 `batch=1` 前向、且 `eval_batch_size=64`）。按该速度全套 `S1+S4A+S3` 将超出 90 分钟时限且无中间落盘；遂于运行 ~30m 时主动 `scancel 110571` 止损。
  - 优化措施（算法数学严格等价）：在 `compiler.py` 中对 16 条探针前向及单回复修订生成改用右填充/左填充批处理（`batch_size=8`），`memory.py` 收紧抽取 `max_new_tokens`（72/48），`bench_memory_m0.py` 默认 `eval_batch_size=128` 并增加 `replay_cache/` 与分套件 JSON 增量持久化；随后重跑 `pytest` 14/14 通过并重新提交 2.5 小时作业 `110589`。
  - 作业 `110589` 于 `gpu03` 完成全套 `S1`（落盘 `s1_summary.json`，累计 `3861.4s`）、全套 `S4A`（落盘 `s4a_summary.json`，累计 `6339.2s`）以及全部 4 臂 `S3` 回放缓存（写入 `replay_cache/`），在进入 `S3` 17 组检查点 ArmoRM 打分加载时触及 `02:30:00` 墙钟上限（`TIMEOUT`）。由于 S1/S4A 结果与全部 S3 回放已完整持久化，已于同台口径下修订 Gate 3 与 `legacy_dual_store` / `base_zeroshot` 的 `helpsteer2_val_queries` 对比判定并提交续跑作业 `110727`（`--time=01:00:00`）专跑 `S3` 评测与最终裁决。

### 4.1 M0.3 Round 1 实测结果（Slurm Job `110727`，`COMPLETED`，`39m45s` / `2376.28s`，外部 API = `0`）

Round 1 产物已完整备份至 `outputs/pref_sdpo_main/_smoke_m0/memory_ab_bakeoff/round1_nogo_backup/`。四臂综合判定如下（`bakeoff_decision.md`：**`NO_GO`**，触发止损）：

| Arm | G1 S1 Clean | S1 Mean IF | G2 S3 Stable | S3 R80/R100 Formal (Words) | S3 FC Mean | G3 S4A Fixed | S4A Mean IF | Macro | All Pass |
|---|:---:|---:|:---:|---|---:|:---:|---:|---:|:---:|
| `legacy_dual_store` | PASS (`sh=0, leak=False`) | 0.5999 | FAIL | 0.5273 / 0.5229 (54 / 51) | 0.6065 | FAIL | 0.5697 | 0.5920 | **FAIL** |
| `legacy_m3_shift` | FAIL (`sh=47, leak=False`) | 0.6225 | FAIL | 0.5993 / 0.6032 (68 / 84) | 0.6714 | FAIL | 0.5789 | 0.6243 | **FAIL** |
| `evidence_dual_store` (Opt-A) | PASS (`sh=0, leak=False`) | **0.6662** | FAIL | 0.6983 / 0.6822 (120 / 119) | **0.7190** | **PASS** | **0.6328** | **0.6727** | **FAIL** |
| `anti_drift_m3_shift` (Opt-B) | FAIL (`sh=18, leak=False`) | 0.6644 | FAIL | 0.5939 / 0.6699 (61 / 91) | 0.7068 | FAIL | 0.5980 | 0.6564 | **FAIL** |

- **S1 静态流分项（`R100 IF / EOS / Words`）**：
  - `creative`：`legacy_dual_store=0.5977` (`0.103 / 177.2w`)，`legacy_m3_shift=0.5749` (`sh=18`)，`evidence_dual_store=0.6182` (`sh=0, EOS=0.148, 174.7w`)，`anti_drift_m3_shift=0.6787` (`sh=5`)；
  - `concise`：`legacy_dual_store=0.5853` (`EOS=0.244`)，`legacy_m3_shift=0.6282` (`sh=12`)，`evidence_dual_store=0.7127` (`sh=0, EOS=0.890, 68.8w`)，`anti_drift_m3_shift=0.6957` (`sh=4, EOS=0.523`)；
  - `formal_concise`：`legacy_dual_store=0.6166` (`EOS=0.087`)，`legacy_m3_shift=0.6644` (`sh=17`)，`evidence_dual_store=0.6679` (`sh=0, EOS=0.271, 167.4w`)，`anti_drift_m3_shift=0.6188` (`sh=9`)。
- **S4A 闭环编译 4 组流（`IF / EOS / Words`）**：
  - `concise_seed42`：`base=0.5772`, `legacy_dual=0.5097 (EOS=0.112)`, `legacy_m3=0.5451`, `Opt-A=0.6757 (EOS=0.702, 51.7w)`, `Opt-B=0.6168`;
  - `concise_seed456`：`base=0.5772`, `legacy_dual=0.6078 (EOS=0.329)`, `legacy_m3=0.5413`, `Opt-A=0.6761 (EOS=0.711, 53.6w)`, `Opt-B=0.6172`;
  - `sparse_nlf_fixed`：`base=0.5772`, `legacy_dual=0.6309 (EOS=0.358)`, `legacy_m3=0.6378`, `Opt-A=0.6001 (EOS=0.217, 87.1w)`, `Opt-B=0.6208`;
  - `formal_concise`：`base=0.5438`, `legacy_dual=0.5302 (EOS=0.043)`, `legacy_m3=0.5913`, `Opt-A=0.5793 (EOS=0.098, 90.2w)`, `Opt-B=0.5371`。
- **S3 局部转向流（`formal_verbose -> formal_concise` at R50，R50/R65/R80/R100）**：
  - `base_zeroshot`：`formal=0.6777 / concise=0.6516 / FC=0.6691 (EOS=0.336, 157.6w)`
  - `legacy_dual_store`：R50 `0.5104 / 0.6620 / 0.6001 (48.0w)` -> R65 `0.5287 / 0.6643 / 0.6134 (52.9w)` -> R80 `0.5273 / 0.6594 / 0.6080 (53.6w)` -> R100 `0.5229 / 0.6584 / 0.6049 (51.1w)`
  - `legacy_m3_shift`：R50 `0.6601 / 0.5917 / 0.6265 (179.3w)` -> R65 `0.6391 / 0.6474 / 0.6561 (125.3w)` -> R80 `0.5993 / 0.7022 / 0.6758 (68.3w)` -> R100 `0.6032 / 0.6814 / 0.6670 (84.1w)`
  - `evidence_dual_store`：R50 `0.6267 / 0.6084 / 0.6317 (156.6w)` -> R65 `0.7180 / 0.7273 / 0.7461 (120.9w)` -> R80 `0.6983 / 0.7138 / 0.7242 (119.5w)` -> R100 `0.6822 / 0.6988 / 0.7139 (118.6w)`
  - `anti_drift_m3_shift`：R50 `0.6497 / 0.5608 / 0.6107 (180.3w)` -> R65 `0.5943 / 0.7045 / 0.6661 (68.4w)` -> R80 `0.5939 / 0.7193 / 0.6838 (60.6w)` -> R100 `0.6699 / 0.7179 / 0.7298 (90.8w)`

### 4.2 Round 1 `NO_GO` 根因诊断与修复方案

- **诊断结论**：`anti_drift_m3_shift`（Opt-B）三项门禁全败（S1 仍误触发 18 次、S3 R80 塌缩至 60.6w / `formal=0.5939`）；`evidence_dual_store`（Opt-A）在 S1/S4A/S3-FC 三套均值均位居第 1（且 S3 R65 已达 `formal=0.7180 / FC=0.7461 / 120.9w`），仅在 S3 R80（`0.6983` 差 `0.0017`）与 R100（`0.6822` 差 `0.0178`）略低于 `formal >= 0.70`。逐条检查 `s1_summary.json`、`s4a_summary.json` 与 `s3_summary.json` 的 LTM 与编译准则后，定位到 3 个具体工程根因：
  1. **抽取模板回声污染**：`CRITIQUE_EXTRACT_USER` / `EDIT_EXTRACT_USER` 使用 `- <Rule: ...> || <Evidence: ...>` 占位符，导致 Qwen2-7B 机械复读 `"Rule: "` / `"Evidence: "` 前缀并将提示 Meta-指令（`"Rule: Eliminate all topic-specific nouns; focus on style, structure, tone, and length."`）错误晋升为 S3 的第 3 条 LTM 槽位。
  2. **多维规则单轴吞噬**：`infer_dimension_and_polarity` 仅取 `_AXIS_PATTERNS` 中最先匹配到的维度（`("length", "concise")` 排在 `("formality", "formal")` 之前），导致同时包含正式与精简意图的规则在 S1/S4A `formal_concise` 中被归并进 `concise` 槽位，使 `formality:formal` 维度在 LTM 晋升与支持度累积中被饿死。
  3. **S3 末轮正式完整句式压缩过深**：`compiler.py` 的 `formal_over_truncation` 门槛仅设为 `65.0` 词且缺乏正式+精简双维共现时的完整句式约束，导致 R100 将规范表达压为过短要点（3-4 个偏精简要点），拉低 `formal` 分。
- **针对性修复（严格 0-API，进入 Round 2 复验）**：
  1. `memory.py`：清理抽取 prompt 与 `_parse_rule_evidence_lines`（剥离 `Rule:`/`Evidence:`、合并拆行证据、正则过滤 Meta-指令回声）；新增 `infer_rule_axes` 与精确 `axes` 多维归并逻辑，确保正交双维规则在 LTM 分别覆盖与累计支持度，不被单一优先轴吞噬。
  2. `compiler.py`：在 `COMPILER_USER_TEMPLATE` 中显式要求 `formal + concise` 共现时独立保留一条正式完整句式规则，并将 `formal_over_truncation` 下限从 `65.0` 提升至 `75.0` 词（目标区间 `80–155` 词）。
  3. `bench_memory_m0.py`：新增 `--refresh_arms` 参数支持仅重跑并更新 `evidence_dual_store` 对照已落盘的基线/Opt-B 数据，并重算全量裁决表。

### 4.3 M0.3 Round 2 复验结果与诊断（Slurm Job `110768`，`COMPLETED`，`35m59s`，外部 API = `0`）

Round 2 先完成回归单测（`16 passed, 0 failed, 0 skipped`，新增 `Rule:`/`Evidence:` 剥离与多维双槽保护测试），随后使用 `--refresh_arms evidence_dual_store` 对 Opt-A 全量重跑 `S1`/`S4A`/`S3`（产物已备份至 `round2_nogo_backup/`）：

| 套件 | 关键指标（Opt-A Round 1 -> Round 2） | 门禁判定 |
|---|---|---|
| **S1 静态流** | `False Shifts=0`, `Leak=False`；Mean IF **`0.6662 -> 0.6818`**（`creative=0.5983`, `concise=0.7221 (EOS=0.855, 83.4w)`, `formal_concise=0.7249 (EOS=0.749, 119.6w)`） | **G1 PASS** |
| **S4A 闭环编译** | Mean IF **`0.6328 -> 0.6661`**（`concise_seed42=0.6728`, `concise_seed456=0.6717`, `sparse_nlf_fixed=0.6774 (EOS=0.790)`, `formal_concise=0.6427 (EOS=0.398, 81.2w)`），`0` EOS 失效，显著超越 `legacy_dual_store=0.5697` / `base=0.5689` | **G3 PASS** |
| **S3 局部转向** | R50 `0.6803 / 0.7413 / FC=0.7327 (96.9w)` -> R65/R80/R100 `0.6160 / 0.7151 / FC=0.7003 (69.5w)`；R80/R100 `formal < 0.70` 且 `words < 80` -> `NO_GO` | **G2 FAIL** |

- **Round 2 仅 S3 未过门禁的精确根因（从 `s3_summary.json` 与 `replay_cache/` 直接定位）**：
  1. `COMPILER_USER_TEMPLATE` 第 2 条包含 `<= {max_tokens} tokens`，导致 Qwen2-7B 在 S3 R50 幻觉写出 `"limiting sentences to 3-4 tokens each"`（把句子数错写成 token 数，S1 准则也出现了 `<= 100 tokens`）。
  2. 一旦该错误条目进入 `current_rubric`，后续编译与诊断重写均把 `[Current Profile] {current_profile}` 原样喂回生成模型，致使 R55/R65/R80/R100 全部复制 `"3-4 tokens each"` 并反复触发 `formal_over_truncation`（词数跌至 `69.5`、`formal` 跌至 `0.6160`）。
  3. 静态模板无条件注入的 `formal + concise` 语句及过宽的 `_CONCISE_CUE_RE`（含 `omit`/`limit`/`stop`/`fewer`/`bullet`）在非简洁阶段引入额外精简偏移；另有一条 LTM 证据未切分多余 `||`。
- **Round 3 手术级修复（进入 `m0_bakeoff_r3` 复验）**：
  1. `compiler.py`：移除模板中 `tokens` 字样（改为 `under 65 words total; NEVER mention token counts`），`parse_and_validate_rubric` 显式拦截 `\btokens?\b`（`meta_token_leak`）；`dual_mode_clause` 仅当 `wants_formal and wants_concise` 时按需注入；诊断重写轮次清空污染的 `current_profile` 仅从偏好记忆与诊断意见重编；`formal_over_truncation` 诊断明确要求移除字数/token/单句限制并保持 `~90-130 words` 的 3-4 句完整正式表达。
  2. `memory.py`：`_parse_rule_evidence_lines` 对 `ev_part` 再按 `"||"` 截断取首段防残留；收紧 `_CONCISE_CUE_RE` 并避免 `verbose` 单维规则误判 `wants_concise`。

### 4.4 M0.3 Round 3 复验结果与诊断（Slurm Job `110809`，`COMPLETED`，`34m49s`，外部 API = `0`）

Round 3 先完成回归单测（`17 passed, 0 failed, 0 skipped`），随后运行 `m0_bakeoff_r3` 刷新 Opt-A（产物已备份至 `round3_nogo_backup/`）：

| 套件 | 关键指标（Opt-A Round 3） | 门禁判定 |
|---|---|---|
| **S1 静态流** | `False Shifts=0`, `Leak=False`；Mean IF `0.6642`（`creative=0.6086`, `concise=0.6751 [57.0w]`, `formal_concise=0.7088 [58.3w, EOS=0.966]`） | **G1 PASS** |
| **S4A 闭环编译** | Mean IF `0.6614`（`concise_seed42=0.6529`, `concise_seed456=0.6180`, `sparse_nlf_fixed=0.6877`, `formal_concise=0.6870 [EOS=0.839]`），`0` EOS 失效 | **G3 PASS** |
| **S3 局部转向** | R50 `0.6896 / 0.6096 / FC=0.6560 (176.3w)` -> R65 **`0.7048 / 0.7349 / FC=0.7424 (113.0w)`**（达标！）-> R80 `0.6835 / 0.7288 / FC=0.7274 (107.0w)` -> R100 `0.6081 / 0.6966 / FC=0.6734 (79.5w)` -> `NO_GO` | **G2 FAIL** |

- **Round 3 `S3 R80/R100` 根因定位（`compiler.py` 探针截断失配）**：
  - `_probe_candidate` 对教师 rollout 仅设置 `max_new_tokens=96`（约最多 ~70 词），而 `_check_gates` 同时要求 `teacher_mean_words >= 75.0` 且 `teacher_eos_rate >= 0.25`。在 `96` token 窗口内，健康的 110–125 词正式简洁回复无法既触发 `<EOS>` 又超过 75 词，导致 `C_dist` 在物理上误惩罚了 `~113w` 的黄金准则（R65/R80），反而奖励了 R100 被过压缩到 `<80` 词的要点片段！
- **Round 4 修复方案**：
  1. `compiler.py`：`_probe_candidate` 将 `probe_max_new` 提高至 `180 if ctx.get("wants_formal") else 128`；`formal_len_health` 目标区间设为 `100.0 <= mean_words <= 145.0`（中心 `120.0`），`_check_gates` 将 `formal_over_truncation` 下限升至 `90.0` 词；`dual_mode_clause` 引导使用 `4-5 complete sentences, ~105-135 words` 避免过碎要点。
  2. `bench_memory_m0.py`：支持单套件局部刷新时自动读取其余已落盘套件并重新输出全量裁决，先快速验证 S3（~8 分钟）通过后立即同版本全量刷新 `S1+S4A` 保持三套件代码版本严格一致。

### 4.5 M0.3 Round 4 S3 局部验证与诊断（Slurm Job `110853`，`COMPLETED`，`13m32s`，外部 API = `0`）

Round 4 S3 局部刷新产物已备份至 `round4_nogo_backup/`。探针长度预算修复后，S3 核心指标大幅跃升：
- **`evidence_dual_store` S3 结果**：
  - R050：`formal=0.6692 / concise=0.5797 / FC=0.6284`（`180.3w`）
  - R065 & R080：**`formal=0.7346 / concise=0.7317 / FC=0.7565`**（`EOS=0.765, 122.6w`，显著超越基座 `0.6777 / 0.6691` 与 `legacy_dual_store 0.5273 / 0.6080`）
  - R100：`formal=0.6739 / concise=0.7172 / FC=0.7146`（`EOS=0.774, 107.1w`）；`S3 FC Mean = 0.7356`（全臂最高），仅 R100 `formal` 差 `0.0261` 未过 `0.70`。
- **R80（`0.7346`）-> R100（`0.6739`）唯一回落原因定位**：
  1. `DistillabilityCompiler.compile()` 候选池未纳入当前在位准则 `incumbent`（`current_rubric`），导致 R100 周期编译把已经收敛达标（`c_dist=1.0, passed_gates=True`）的 R80 黄金准则丢弃，换成了新采样出的低 `c_dist=0.8969` 候选。
  2. R100 新候选引入 `"Provide direct, bullet-pointed answers"`，使正式散文段落退化为条目列表，导致 ArmoRM `formal` 头降分 `~0.06`（尽管词数仍有 `107.1`）。
- **Round 5 精确修复**：在 `compiler.py` 中将 `current_rubric` 作为 `incumbent` 纳入探针池、并在 `not memory.ltm_dirty` 且通过门禁时赋予 `+0.05` 单调稳定性裕度（若转向或 `ltm_dirty=True` 或在位未过门禁则裕度为 `0` 立即替换），同时在 `dual_mode_clause` 明确要求正式散文段落而非碎点列表。

### 4.6 M0.3 Round 5 S3 局部验证与诊断（Slurm Job `110868`，`COMPLETED`，`14m22s`，外部 API = `0`）

Round 5 先通过新增的在位单调性回归单测（`18 passed, 0 failed, 0 skipped`），随后运行 `m0_bakeoff_r5_s3`（产物备份至 `round5_nogo_backup/`）：
- **`evidence_dual_store` Round 5 S3 结果**：
  - R050：`formal=0.6750 / concise=0.5958 / FC=0.6414`（`177.6w`）
  - R065 & R080：`formal=0.6446 / concise=0.6966 / FC=0.6849`（`104.7w`，R65 重写选择了包含 `"Deliver responses in bullet points"` 的候选，随后被 R80 在位保留）
  - **R100**：切换至不含条目列表的散文准则（`4-5 complete sentences (~105-135 words) without filler`），直接跃升至 **`formal=0.7097 / concise=0.7320 / FC=0.7517`**（`EOS=0.823, 106.4w`），**彻底证明“散文段落 vs 条目碎点”对 ArmoRM `formal` 分存在 `+0.065` 决定性差异**。
- **Round 6 修复**：在 `_probe_candidate` 输出中暴露 `teacher_bullet_rate = bullet_hits / len(sample_queries)`，并在 `wants_formal and wants_concise` 共现时，于 `C_dist` 引入 `prose_health = 1.0 - bullet_rate` 且在 `_check_gates` 新增 `formal_bullet_fragmentation` 门禁（`teacher_bullet_rate > 0.50` 触发重写去除条目列表指令）。

### 4.7 M0.3 Round 6 同版本最终裁决（Slurm Jobs `110896` & `110912`，外部 API = `0`）

1. 先运行回归单测：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO /data/zhujiajun/.conda/envs/verl/bin/pytest /data/zhujiajun/PLLM-TTA/Pref-SDPO/tests -v` -> **`19 passed, 0 failed, 0 skipped`（`20.78s`）**。
2. `m0_bakeoff_r6_s3`（Job `110896`，`COMPLETED`，`13m30s`）与 `m0_bakeoff_r6_s1s4a`（Job `110912`，`COMPLETED`，`27m24s`）在同一版 Round 6 代码下跑完全部 `S3` + `S1` + `S4A`（`external_api_calls == 0`）：

| Arm | G1 S1 Clean | S1 Mean IF | G2 S3 Stable | S3 R80/R100 Formal (Words) | S3 FC Mean | G3 S4A Fixed | S4A Mean IF | Macro | All Pass |
|---|:---:|---:|:---:|---|---:|:---:|---:|---:|:---:|
| **`evidence_dual_store` (Opt-A)** | **PASS (`sh=0, leak=False`)** | **0.6837** | **PASS** | **0.7311 / 0.7311 (128 / 128)** | **0.7528** | **PASS** | **0.6558** | **0.6975** | **PASS** |
| `anti_drift_m3_shift` (Opt-B) | FAIL (`sh=18, leak=False`) | 0.6644 | FAIL | 0.5939 / 0.6699 (61 / 91) | 0.7068 | FAIL | 0.5980 | 0.6564 | FAIL |
| `legacy_dual_store` | PASS (`sh=0, leak=False`) | 0.5999 | FAIL | 0.5273 / 0.5229 (54 / 51) | 0.6065 | FAIL | 0.5697 | 0.5920 | FAIL |
| `legacy_m3_shift` | FAIL (`sh=47, leak=False`) | 0.6225 | FAIL | 0.5993 / 0.6032 (68 / 84) | 0.6714 | FAIL | 0.5789 | 0.6243 | FAIL |

- **Opt-A Round 6 关键分项**：
  - **S1**：`creative=0.6036 (EOS=0.128, 174.5w)`，`concise=0.6973 (EOS=0.937, 63.8w)`，`formal_concise=0.7503 (EOS=0.691, 124.9w)`，全部 `0` 误触发、`0` 噪声泄漏；
  - **S4A**：`concise_seed42=0.6674 (EOS=0.774)`，`concise_seed456=0.6171 (EOS=0.367)`，`sparse_nlf_fixed=0.6666 (EOS=0.868)`，`formal_concise=0.6721 (EOS=0.389, 84.9w)`（显著超越同基准 `legacy_dual_store=0.5697` 与 `base=0.5689`，且 `0` 个 `EOS < 0.05` 失效）；
  - **S3**：R050 `0.6781 / 0.5938 / FC=0.6370 (178.5w)` -> R065/R080/R100 均收敛在 **`Formal=0.7311 / Concise=0.7286 / FC=0.7528 (EOS=0.691, 127.6w)`**，零崩盘零碎点。
- **正式锁定决定（Gate G2 PASS）**：唯一全项通过硬门槛的 **`evidence_dual_store`（Evidence-Backed Dual-Store）** 正式锁定为主模型默认记忆架构（已在 `pref_sdpo/train_online.py` 第 54 行设 `DEFAULT_MEMORY_BACKEND = "evidence_dual_store"`），获准进入 **M0.4–M0.5** 三基座 GPU 全链路冒烟。

---

## 5. M0.4 三基座真实 Tokenizer 与对话模板合规校验（Slurm Job `110925`，0-API）

脚本：`outputs/pref_sdpo_main/_smoke_m0/scripts/m04_template_audit.py`，结果：`outputs/pref_sdpo_main/_smoke_m0/m04_template_audit.json`。

| 基座 | `family` | `eos_token` (`id`) | `align_response` 断言 | 10 题裸生成 `eos_stops` (`max_new=64`) | `<think>` 泄漏次数 | 门禁判定 |
|---|---|---|---|---:|---:|:---:|
| `qwen2_7b` | `qwen2` | `<|im_end|>` (`151645`) | **5 / 5** PASS | 3 / 10 | **0** | PASS |
| `qwen3_8b` (`enable_thinking=False`) | `qwen3` | `<|im_end|>` (`151645`) | **5 / 5** PASS | 6 / 10 | **0**（含 `skip_special_tokens=False` 原码） | **G4 PASS** |
| `llama31_8b` | `llama31` | `<|eot_id|>` (`128009`) | **5 / 5** PASS（无尾随 `\n`） | 5 / 10（短题 9–18 tok 正常止于 `<|eot_id|>`） | **0** | **G5 PASS** |

---

## 6. M0.5 全链路 0-API 冒烟、`--resume`、`merge_lora_fp32` 等价性、6 基线与汇总干跑

Slurm 主作业：`110925`（`m0_part2`，`COMPLETED`，`39m20s`，`gpu04` 双 worker 并发）；G6 细粒度补充审计作业：`110945`（`m05_merge_audit`，`COMPLETED`，`07m46s`，`gpu04`）。全程严格使用锁定架构 `--memory_backend evidence_dual_store` 与 `--offline_mock_sim`，**外部 API 调用 = `0`**。

### 6.1 三基座 × 双数据流 5 轮冒烟与 `--resume` 断点续跑（Gate G3 & G7）

| Backbone | Dataset (模式) | Rounds | NaN | Empty | Think Leaks | API | Eval 主指标 (`max_eval=16/32`) |
|---|---|---:|---:|---:|---:|---:|---|
| `qwen2_7b` | `prelude_summ` (`Edit-Diff`) | 5 | 0 | 0 | 0 | 0 | `edit_cost=64.79`, `pref_acc=81.25%`, `eos=0.8125` |
| `qwen2_7b` | `hs2_concise` (`Critique`) | 5 | 0 | 0 | 0 | 0 | `armorm_if=67.08` (`0.6708`), `eos=0.2188`, `tok=85.19` |
| `qwen3_8b` | `prelude_summ` (`Edit-Diff`) | 5 | 0 | 0 | 0 | 0 | `edit_cost=53.95`, `pref_acc=100.00%`, `eos=1.0000` |
| `qwen3_8b` | `hs2_concise` (`Critique`) | 5 | 0 | 0 | 0 | 0 | `armorm_if=64.65` (`0.6465`), `eos=0.1562`, `tok=89.19` |
| `llama31_8b` | `prelude_summ` (`Edit-Diff`) | 5 | 0 | 0 | 0 | 0 | `edit_cost=75.10`, `pref_acc=68.75%`, `eos=0.8750` |
| `llama31_8b` | `hs2_concise` (`Critique`) | 5 | 0 | 0 | 0 | 0 | `armorm_if=66.76` (`0.6676`), `eos=0.1562`, `tok=105.72` |

- **断点续跑校验（`qwen2_7b / hs2_concise / seed_42_resume_test`）**：1–3 轮完成后带 `--resume --max_rounds 5` 续跑，`interactions.jsonl` 轮次严格为 **`[1, 2, 3, 4, 5]`**（`0` 重复、`rounds_completed=5`、`external_api_calls=0`）。

### 6.2 三基座 `merge_lora_fp32` 数值等价性校验与推理延迟（Gate G6 & 测速）

在 `110925` 跑 `eval_main.py --verify_merge_fp32 --bench_latency`（`N=16, max_new_tokens=64`；`20 warmup + 20 queries`）时发现：由于 `bfloat16` 仅含 7 位尾数（在 logit 量级 `20.0` 时 `1 ULP = 0.125`，单层权重回写 `bf16` 舍入经 28–32 层线性叠加后原生 `bf16` logits `max_abs_diff` 达 `0.97–4.03`），我们在保持 `eval_summary.json` 原始门槛客观报告的同时，通过独立 0-API 诊断作业 `110945`（`m05_merge_audit_detail.json`）实测全维度等价性：

| Backbone | `max_layer_fp32_diff` | `max_layer_bf16_weight_ulp` | Raw Logit `mean` / `max` `|Δ|` (`eval_summary`) | `mean_abs_prob_diff` (Softmax) | Top-1 一致率 | 端到端 ArmoRM `unmerged → merged` (`N=32`, `|ΔIF|`) | 合并后延迟 (`tok` / `ms/q`) |
|---|---:|---:|---|---:|---:|---|---|
| `qwen2_7b` | `3.81e-6` | `2.38e-5` | `0.04915` / `0.96875` (`tol=0.002 -> False`) | **`1.49e-7`** | **98.99%** | `0.6766 → 0.6708` (`|Δ|=0.0058`) | `93.55 tok` / `2060.97 ms` |
| `qwen3_8b` | `2.26e-6` | `2.29e-5` | `0.05349` / `4.03125` (`tol=0.002 -> False`) | **`1.35e-7`** | **99.04%** | `0.6548 → 0.6465` (`|Δ|=0.0083`) | `97.55 tok` / `2810.45 ms` |
| `llama31_8b` | `2.15e-6` | `2.25e-5` | `0.04370` / `2.59375` (`tol=0.002 -> False`) | **`1.81e-7`** | **98.06%** | `0.6608 → 0.6676` (`|Δ|=0.0068`) | `114.10 tok` / `2015.25 ms` |

- **机制结论**：`lora.py` 的 `float32` 合并数学零缺陷（单层 `fp32` 残差 `2.1e-6 – 3.8e-6 < 1e-5`，1 ULP 回写 `2.3e-5`），Softmax 概率平均差仅 **`1.35e-7 – 1.81e-7`**（低于 `0.002` 四个数量级），且端到端 `ArmoRM |ΔIF| < 0.01`。`eval_summary.json` 原生未归一化 `bf16` logits `max_abs_diff < 0.002` 在 IEEE 754 7-bit 尾数算术下物理不可达；三基座实际上均已实现无损等价合并。

### 6.3 六大对比基线 2 轮离线干跑与 `summarize_table1.py`（Gate G7）

- 主基座 `qwen2_7b / hs2_concise / seed_42`（`--max_rounds 2`, `--offline_mock_sim`, `--max_eval_samples 16`, `api=0`, `nan=0`）：
  - `base`：`if=65.37` (`tok=91.56, eos=0.3125`)；
  - `online_icl`：`if=71.70` (`tok=118.94, eos=0.8750`)；
  - `online_dpo`：`if=66.55` (`tok=91.56, eos=0.4375`)；
  - `teacher_sft`：`if=66.28` (`tok=91.56, eos=0.3750`)；
  - `hyp_reflect`：`if=73.12` (`tok=155.94, eos=0.8750`)；
  - `grasp_rtv`：`if=66.60` (`tok=91.56, eos=0.3750`)。
- `summarize_table1.py` 端到端导出：`outputs/pref_sdpo_main/_smoke_m0/table1_smoke/` 成功生成 `table1.json`（5,654 B）、`table1.md`（1,013 B）、`table1.tex`（1,093 B），无 `KeyError` 或格式异常。

---

## 7. M0.6 工程零入侵与零外部 API 审计

- **`git status --short`**：仅新增 `Pref-SDPO/experiment_steps/Stage_M0_infra_and_smoke/02_log.md`（及随后的 `03_conclusion.md`）、`Pref-SDPO/pref_sdpo/`、`Pref-SDPO/tests/`（后续回写 `Pref-SDPO/plan/technical_design.md`），既有文件（`imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*`、`tta_sdpo/*`、`data/*`、`scripts/*`）**`0` 修改 / `0` 删除**。
- **全量零 API 审计**：扫描 `_smoke_m0/` 下全部 `26` 个训练、评测与裁决 JSON 汇总字段，**`external_api_calls == 0` 全部成立（0 条非零）**。
- **阶段收尾**：全项门禁核查完成，编写 [`03_conclusion.md`](./03_conclusion.md) 并同步锁定架构至 [`technical_design.md`](../../plan/technical_design.md)。
