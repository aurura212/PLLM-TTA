# Stage M1 实验指令：主参考基座 `Qwen2-7B-Instruct` 主表全量实验（6 方法 × 6 子流 × 3 Seeds）

> **宏观规则声明**：本实验步严格遵循 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md)。**先建目录、锁定指令，再执行任何代码加固与算力/API 运行**；实验启动后同步创建并增量追加 `02_log.md`；**仅在全部实验及验收门槛通过后**方可生成 `03_conclusion.md`。
> **前置依据**：[`Stage_M0_infra_and_smoke/03_conclusion.md`](../Stage_M0_infra_and_smoke/03_conclusion.md)（G1–G7 全项 PASS，锁定 `evidence_dual_store`）、[`technical_design.md`](../../plan/technical_design.md)、[`main_table_experiment_plan.md`](../../plan/main_table_experiment_plan.md) 第五节（Stage M1）。

---

## 一、实验元信息

| 项目 | 设定 |
|---|---|
| **阶段编号** | `Stage M1`（`Stage_M1_qwen2_7b_main`） |
| **对应主表排期** | ACL Table 1 主参考基座 `Qwen2-7B-Instruct` 全部 6 行（`Base`, `Online-ICL`, `Online-DPO`, `Teacher-SFT`, `GRASP-RTV`, `Ours (Pref-SDPO)`）× 6 个数据子流 × 3 seeds（`seed ∈ {42, 123, 456}`）（注：`HypReflect` `2609.00251` 因无官方开源代码不纳入主表） |
| **继承 M0 / V2 锁定配置** | `--memory_backend evidence_dual_store`（含 V2 记忆/编译器加固：`strip_source_proper_names`、剔除 `objective`、`not wants_bullets` 散文门禁保护、`meta_prompt_leak` 拦截、分层探针窗、`incumbent_bonus=0.15`）；LoRA `q/k/v/o/gate/up/down_proj (r=8, alpha=16.0, dropout=0.05)`、`lr=5e-5`、`steps_per_round=3`、`replay_k=3`、`beta_kl=0.015`、`beta_anc=0.03`、`teacher_support_weight=0.7`、`jsd_scale=2.0`、`max_new_tokens=256`、`merge_lora_fp32`（2026-12-12 V2 修订，经 M1.1 R50 审计 `112535` 与 V2 R50 试点 `112837` 实证锁定） |
| **算力与 API 预算** | 单卡 NVIDIA H100 80GB 约 `~18–22 h`（支持单卡双 worker 并发越过 ~24 GiB GPU Guard 底线）；外部 API 预算明细（含共享磁盘缓存）：<br>- **在线模拟用户（`openai/gpt-6.1-sol`）**：HelpSteer2 约 `4,800` 次 + PRELUDE 训练约 `7,000–7,700` 次 + PRELUDE 留出测试 Edit Cost 约 `12,000–14,000` 次（**总计上限 `≤ 28,000` 次**）<br>- **第三家族独立裁判（`deepseek/deepseek-v4.1-flash-1017`）**：PRELUDE 留出测试 `Pref. Acc` 约 `8,400` 次（异步 CPU 执行，**0 GPU 卡时**） |
| **代码作用域** | `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`（仅限 M1.0 实网/多用户工程加固，严禁触碰任何既有基线代码） |
| **正式输出根目录** | `PLLM-TTA/outputs/pref_sdpo_main/qwen2_7b/{dataset}/{method}/seed_{s}/`（共享 API 缓存目录：`PLLM-TTA/outputs/pref_sdpo_main/_cache/api_cache/`） |

---

## 二、实验目标（Objective）

Stage M1 旨在**零入侵前提下完成实网 API 与多用户解耦工程加固，并产出主参考基座 `Qwen2-7B-Instruct` 在 Table 1 全量 6 方法 × 6 子流 × 3 seeds 的完整正式实验结果**：

1. **M1.0 实网 API 与多用户/解耦评测工程加固**（启动付费 API 前的强制前置，全部严格置于 `Pref-SDPO/pref_sdpo/`）：
   - 补齐 `user_sim.py` 的登录节点代理隧道（`TPOP2_HTTPS_PROXY` + `DefaultHttpxClient(..., trust_env=False)`）、正式跨家族模拟用户/裁判 Prompt、异常重试机制与原子文件缓存；
   - 在 `train_online.py` 中新增 `--reuse_profile_from`（供 `online_icl` 与 `teacher_sft` 严格复用 `pref_sdpo` 终态编译准则 $P_u^*$，保证公平对照且 0 额外模拟用户 API 消耗）与 `base` 快速建档模式；
   - 在 `eval_main.py` 中实现 `--gen_only` / `--score_only` GPU-CPU 解耦（GPU 仅执行合并后批量生成并持久化 `eval_generations.jsonl`，PRELUDE 的模拟用户 Edit Cost 与第三家族 `Pref. Acc` 裁判全部下沉至 CPU 节点异步并发执行），并加入 `sim_model != judge_model` 强隔离断言；
   - 补强 `baselines.py` 中 `HypReflect` 基于本地冻结基座的周期反思归并，以及 `summarize_table1.py` 对 `PRELUDE` 多用户目录（`users/{user_slug}/`）→ seed 级汇总的支持。
2. **产出 `Qwen2-7B-Instruct` 在 `HelpSteer2`（4 流 × 6 方法 × 3 seeds）的完整主表数据**：
   - 覆盖 `hs2_creative`、`hs2_concise`、`hs2_creative_concise`、`hs2_formal_concise`（每流每 seed 在线训练 **50 轮**，与 `PRELUDE` 40/50 轮交互规模对齐，统一在固定 447 题 `helpsteer2_val_queries.json` 上由 `ArmoRM-Llama3-8B-v0.1` 的 `instruction_following × 100` 评测）；
   - 同步落盘全量 `eval_generations.jsonl`，为 `Stage M4` 2D 冲突跨家族双向盲评预留完整生成产物。
3. **产出 `Qwen2-7B-Instruct` 在 `PRELUDE`（Summ. 5 用户 × 40/40 + Email 4 用户 × 50/50 × 6 方法 × 3 seeds）的完整主表数据**：
   - GPU 端完成 per-user 在线训练与留出测试集生成（`--gen_only`），CPU 节点异步并发完成归一化 Edit Cost（`openai/gpt-6.1-sol`）与 `Pref. Acc`（`deepseek/deepseek-v4.1-flash-1017`）打分。
4. **执行 Seed-42 先行止损门禁与最终 3-seed 统计检验**：
   - 先运行 `HelpSteer2` Seed-42 验证主方法核心趋势（`Concise` 稳定高分、`2D-Conf.` 与 `PRELUDE` 领先），确认无系统性异常后再放行 Seed 123/456 与 PRELUDE 全量；
   - 全部结束后运行 `summarize_table1.py` 导出 `Qwen2-7B-Instruct` 阶段性 `table1.json` / `table1.md` / `table1.tex` 与 Paired Bootstrap 95% CI 显著性检验。

---

## 三、前置依赖与环境边界（Prerequisites & Constraints）

### 3.1 前置依赖与本地资产核查（复用 M0 已核实资产）
1. **前置门禁结论**：[`Stage_M0_infra_and_smoke/03_conclusion.md`](../Stage_M0_infra_and_smoke/03_conclusion.md) 确认 `G1–G7` 全项通过，默认后端已锁定为 `evidence_dual_store`。
2. **本地模型权重**（全程 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`）：
   - 主策略/自教师/记忆编译器：`/data/zhujiajun/LLM/Qwen2-7B-Instruct`
   - 局部语义嵌入模型：`/data/zhujiajun/LLM/Qwen3-Embedding-0.6B`
   - HelpSteer2 自动裁判：`/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1`
3. **数据集与用户清单（训练/测试严格零重叠）**：
   - **HelpSteer2（4 个属性流）**：`hs2_creative`、`hs2_concise`、`hs2_creative_concise`、`hs2_formal_concise`；按 `seed ∈ {42, 123, 456}` 从 `data/helpsteer2/helpsteer2_train_queries.json`（8,669 条）独立抽样 **50 题**（2026-12-12 V2 修订），统一在 `data/helpsteer2/helpsteer2_val_queries.json`（447 条）评测。
   - **PRELUDE（9 位独立用户）**：
     - `prelude_summ`（5 用户，每用户 40 train / 40 test）：`cnn_dailymail`、`slf5k`、`wikipedia`、`CShorten/ML-ArXiv-Papers`（目录 slug 记作 `CShorten__ML-ArXiv-Papers`）、`imdb`；
     - `prelude_email`（4 用户，每用户 50 train / 50 test）：`ccby`、`slf5k`、`ampere`、`paper_tweet`。
   - **Anchor KL 通用锚定池**：`data/UltraFeedback_ultrachat.json`（3,845 条，加载时自动排除全部训练/测试查询）。
4. **Python、Slurm 与代理配置**：
   - GPU Python：`/data/zhujiajun/.conda/envs/tpop/bin/python`；CPU `pytest`：`/data/zhujiajun/.conda/envs/verl/bin/pytest`；
   - 线程限制：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`；
   - API 环境与代理：通过 `source scripts/env_api.sh` 加载 `TPOP2_API_KEY`、`TPOP2_BASE_URL`；由于 Slurm GPU 计算节点无法直连 `cn2us02.opapi.win`，必须确认登录节点 `scripts/api_proxy.py`（监听 `172.16.177.9:18765`）正常运行，并向 Slurm 作业导出 `TPOP2_HTTPS_PROXY="http://tpop:<token>@172.16.177.9:18765"`。

### 3.2 本步硬红线（违反任一条即判定实验无效）
- **三方跨家族角色绝对隔离**：
  - 本地策略 / 自教师 / 编译器：`Qwen2-7B-Instruct`；
  - 在线模拟用户 & PRELUDE Edit Cost 模拟器：`openai/gpt-6.1-sol`；
  - PRELUDE 留出测试 `Pref. Acc` 独立裁判：`deepseek/deepseek-v4.1-flash-1017`；
  - HelpSteer2 主客观裁判：`ArmoRM-Llama3-8B-v0.1`（第 6 维 `instruction_following`）。
  - **严禁**模拟用户与裁判使用同一模型（代码中强制断言 `sim_model != judge_model`）。
- **零偏好提示契约**：`Base`、`Online-DPO`、`Teacher-SFT`、`GRASP-RTV` 与 `Ours (Pref-SDPO)` 在推理与评测输入 Prompt 中严禁携带任何偏好文本或属性标签；仅 `Online-ICL` 携带记忆提示（`uses_memory_prompt == True`）。
- **算力与目录隔离**：裁判 API 评测任务一律运行于 CPU/登录节点，**严禁占用 GPU 等待网络 API**；严禁修改 `imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*`、`tta_sdpo/*` 与 `data/*`；严禁将调试/冒烟产物写入 `outputs/pref_sdpo_main/qwen2_7b/`。

---

## 四、具体执行方案（Execution Plan）

### M1.0 实网 API 与多用户/解耦评测工程前置加固（CPU + 极轻量连通校验，≤ 15 次 API）

在启动任何大规模付费 API 运行前，先在 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/` 完成以下工程加固并通过回归单测：

1. **`pref_sdpo/user_sim.py`**：
   - 复用 `DefaultHttpxClient(proxy=..., trust_env=False)` 支持 `TPOP2_HTTPS_PROXY` 隧道（与 `tta_sdpo/online_user.py` 对齐），加入指数退避重试（`max_retries=4`）与基于内容哈希的原子磁盘文件缓存（支持多进程安全共享目录 `outputs/pref_sdpo_main/_cache/api_cache/`）；
   - 补齐 `openai_compat` 实网分支的正式系统/用户 Prompt（对齐 `tta_sdpo/online_user.py` 的 HelpSteer2 单句批评、`judger.py` / A-B 二选一选择，以及 `data/prelude/src/task/` 的官方 `resolution_prompt` 与 `edit_prompt`），并增加解析失败安全回退与调用计数统计。
2. **`pref_sdpo/train_online.py`**：
   - 新增 `--cache_dir`（指向共享 API 缓存目录）与 `--reuse_profile_from <pref_sdpo_run_dir>`：当运行 `online_icl` 或 `teacher_sft` 时，若指定 `--reuse_profile_from`，则从对应 `pref_sdpo` 产物的 `compile_history.jsonl` / `train_summary.json` 按轮次对齐复用其编译准则与终态 $P_u^*$（`online_icl` 跳过在线 LoRA 训练直接继承终态 $P_u^*$ 与轮次元数据，**额外模拟用户 API 消耗 = 0**；`teacher_sft` 复用每轮对应 $P_u^*$ 采样自教师训练，**额外模拟用户 API 消耗 = 0**）；
   - 当 `--method base` 时支持零轮快速建档落盘标准 `train_summary.json`（不浪费交互轮次）。
3. **`pref_sdpo/eval_main.py`**：
   - 统一保存每个生成样本至 `eval_generations.jsonl`（字段含 `id`, `query`, `response`, `uses_memory_prompt`, `prompt_tokens`, `eos_stopped`），确保 `Stage M4` 可直接用于 2D 跨家族盲评而无需重跑推理；
   - 新增 `--gen_only`（GPU 端：`merge_lora_fp32` + 批量生成 + 落盘 `eval_generations.jsonl` 及本地生成指标）与 `--score_only`（CPU 端：读取 `eval_generations.jsonl` 并调用 `UserSimulatorClient` 完成 PRELUDE Edit Cost 与 `Pref. Acc` 异步打分，写出完整 `eval_summary.json`）；
   - 加入实网强隔离校验：非 `--offline_mock_sim` 模式下评测 PRELUDE 时，断言 `sim_model`（如 `openai/gpt-6.1-sol`）与 `judge_model`（如 `deepseek/deepseek-v4.1-flash-1017`）均非 `"offline_mock"` 且 **`sim_model != judge_model`**。
4. **`pref_sdpo/baselines.py` & `pref_sdpo/summarize_table1.py`**：
   - `baselines.py`：`HypReflect` 增加本地冻结基座周期性合并/精炼高置信假设的逻辑（保持 0 外部 API）；
   - `summarize_table1.py`：支持将 `PRELUDE` 同一 `(backbone, method, dataset, seed)` 下各 `users/{user_slug}/eval_summary.json` 等权聚合并写出 seed 级 `eval_summary.json`，确保 `table1.json/.md/.tex` 准确汇总 5 用户 / 4 用户均值与 3-seed `Mean ± Std`。
5. **单元测试与极轻量实网自检**：
   - 在 `Pref-SDPO/tests/` 补充针对 `--reuse_profile_from`、`--gen_only`/`--score_only`、`sim_model != judge_model` 断言与代理/缓存机制的纯 CPU Mock 测试，执行：
     ```bash
     OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
     /data/zhujiajun/.conda/envs/verl/bin/pytest /data/zhujiajun/PLLM-TTA/Pref-SDPO/tests -v
     ```
   - 确认登录节点 `scripts/api_proxy.py` 存活后，执行 **1 次极轻量实网连通自检**（HelpSteer2 2 条批评 + PRELUDE 2 条编辑 + 2 条 `deepseek` 裁判，≤ 10 次 API，并在同缓存下重跑验证 `external_api_calls == 0`、`cache_hits > 0`），将自检结果登记入 `02_log.md` 后再放行 M1.1。

---

### M1.1 HelpSteer2 Seed-42 先行止损门禁（4 流 × 6 方法，50 轮 V2 协议，~2 h H100，~700 API）

优先跑通 `seed=42` 在 4 个 HelpSteer2 属性流（`hs2_creative`, `hs2_concise`, `hs2_creative_concise`, `hs2_formal_concise`）上的全部 6 个方法，严格按以下依赖顺序执行：
1. **`base`**（0 训练 API，立即跑 `eval_main.py` 完成 447 题 `ArmoRM` 评测与 `eval_generations.jsonl` 落盘）；
2. **`pref_sdpo`**（`--memory_backend evidence_dual_store --max_rounds 50 --save_every 10 --lr 5e-5 --steps_per_round 3 --teacher_support_weight 0.7 --jsd_scale 2.0 --sim_model openai/gpt-6.1-sol`）；
3. **`online_icl` 与 `teacher_sft`**（带 `--reuse_profile_from outputs/pref_sdpo_main/qwen2_7b/{dataset}/pref_sdpo/seed_42`，其中 `teacher_sft` 必须带 `--align_reused_profile --lr 5e-5 --steps_per_round 3` 与 `pref_sdpo` 严格保持逐轮准则及相同训练预算，0 训练 API）；
4. **`online_dpo`、`grasp_rtv`**（带 `--max_rounds 50 --save_every 10 --lr 5e-5 --steps_per_round 3 --sim_model openai/gpt-6.1-sol`）。

**标准训练 + 评测命令模板（单卡双 worker 并发提交至 Slurm）**：
```bash
# 训练（支持中断后直接加 --resume 续跑）
PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
/data/zhujiajun/.conda/envs/tpop/bin/python -m pref_sdpo.train_online \
  --backbone qwen2_7b \
  --dataset <hs2_creative|hs2_concise|hs2_creative_concise|hs2_formal_concise> \
  --method <method> \
  --memory_backend evidence_dual_store \
  --seed 42 \
  --max_rounds 50 \
  --save_every 10 \
  --lr 5e-5 \
  --steps_per_round 3 \
  --teacher_support_weight 0.7 \
  --jsd_scale 2.0 \
  --sim_model openai/gpt-6.1-sol \
  --cache_dir outputs/pref_sdpo_main/_cache/api_cache \
  --output_dir outputs/pref_sdpo_main/qwen2_7b/<dataset>/<method>/seed_42

# 评测（merge_lora_fp32 + 447 题 ArmoRM 打分 + 保存 eval_generations.jsonl，0 外部 API）
PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
/data/zhujiajun/.conda/envs/tpop/bin/python -m pref_sdpo.eval_main \
  --run_dir outputs/pref_sdpo_main/qwen2_7b/<dataset>/<method>/seed_42
```

> **Seed-42 先行门禁检查点**：M1.1 全部 24 个正式主表单元（含 6 方法 × 4 流）完成后，立即在 `02_log.md` 汇总 `seed=42` 的 4 流 × 6 方法 `armorm_if_100` 与 `eos_stop_rate` 对照表，核实无 `nan_count > 0`、无 `empty > 0`、无 `Concise` 失活（`EOS < 0.10`）及实网 API 解析异常后，方可启动 M1.2 与 M1.3。

---

### M1.2 HelpSteer2 全量补齐（Seed 123 & 456，4 流 × 6 方法，~5–6 h H100，~2,800 API）

1. 按与 M1.1 完全相同的依赖顺序（`pref_sdpo` → 复用 $P_u^*$ 的 `online_icl` / `teacher_sft` → `online_dpo` / `grasp_rtv`）依次补齐 `seed=123` 与 `seed=456`（共 48 个运行单元；`base` 因 447 题官方验证集固定，统一按规范路径落盘 3 seed `eval_summary.json`）。
2. 每完成一批次立即在 `02_log.md` 登记进度、API 命中与缓存增量，并检查 `eval_generations.jsonl` 行数均为 `447`。

---

### M1.3 PRELUDE 全量 3-Seed GPU 训练与留出生成（Summ. 5 用户 + Email 4 用户 × 6 方法 × 3 seeds，~7–10 h H100）

1. **目录规范**：
   `outputs/pref_sdpo_main/qwen2_7b/{prelude_summ|prelude_email}/{method}/seed_{s}/users/{user_slug}/`
   *(其中 `CShorten/ML-ArXiv-Papers` 的 `{user_slug}` 统一映射为 `CShorten__ML-ArXiv-Papers`)*。
2. **先导单用户端到端校验（Seed-42, `prelude_summ/wikipedia`）**：
   先在 1 名用户（40 train / 40 test）上跑通 `pref_sdpo` 训练 + `--gen_only` + CPU `--score_only`（Edit Cost + DeepSeek `Pref. Acc`），确认实网 Edit-Diff 去话题抽取正常、`eval_generations.jsonl` 对齐、裁判 API 返回格式无异常后，再批量提交全部 27 个 `(user, seed)` 槽位（`prelude_summ` 15 槽位 + `prelude_email` 12 槽位）。
3. **GPU 端训练 + 立即留出生成（不占 GPU 跑裁判 API）**：
   - `prelude_summ`：`--max_rounds 40 --save_every 10`；`prelude_email`：`--max_rounds 50 --save_every 10`；
   - `online_icl` 与 `teacher_sft` 严格通过 `--reuse_profile_from` 复用同 `(dataset, seed, user_id)` 下 `pref_sdpo` 的终态 $P_u^*$；
   - 每个用户训练完成后**紧接着在同一 GPU 作业内**执行 `--gen_only` 完成留出测试集（40/50 题）生成：
     ```bash
     PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
     /data/zhujiajun/.conda/envs/tpop/bin/python -m pref_sdpo.eval_main \
       --run_dir outputs/pref_sdpo_main/qwen2_7b/<prelude_ds>/<method>/seed_<s>/users/<user_slug> \
       --gen_only
     ```

---

### M1.4 PRELUDE 异步 CPU 评测与 Stage M1 全量汇总（CPU 节点，0 GPU 卡时）

1. **CPU 异步并发评测 PRELUDE 留出生成**：
   在登录/CPU 节点对所有已完成 `--gen_only` 的 PRELUDE 用户目录并发运行 `--score_only`（不占任何 GPU 卡时）：
   ```bash
   PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
   /data/zhujiajun/.conda/envs/tpop/bin/python -m pref_sdpo.eval_main \
     --run_dir outputs/pref_sdpo_main/qwen2_7b/<prelude_ds>/<method>/seed_<s>/users/<user_slug> \
     --score_only \
     --sim_model openai/gpt-6.1-sol \
     --judge_model deepseek/deepseek-v4.1-flash-1017 \
     --cache_dir outputs/pref_sdpo_main/_cache/api_cache
   ```
2. **多用户聚合与 Stage M1 阶段性 Table 1 导出**：
   - 运行聚合与汇总脚本，对每个 `(prelude_ds, method, seed)` 聚合出 seed 级 `eval_summary.json`（5 用户 / 4 用户等权均值），并导出 Stage M1 专属汇总表与 Paired Bootstrap 95% CI 检验：
     ```bash
     PYTHONPATH=/data/zhujiajun/PLLM-TTA:/data/zhujiajun/PLLM-TTA/Pref-SDPO \
     /data/zhujiajun/.conda/envs/tpop/bin/python -m pref_sdpo.summarize_table1 \
       --root_dir outputs/pref_sdpo_main/qwen2_7b \
       --out_dir outputs/pref_sdpo_main/qwen2_7b/summary_m1
     ```

---

### M1.5 收尾纪律与文档回写
- 实验启动时创建 `Stage_M1_qwen2_7b_main/02_log.md`，按时间线实事求是记录每次作业 ID、耗时、中间指标、API 缓存统计及异常修复；
- 待 M1.0–M1.4 全部跑完且通过 M1-G1–M1-G7 全部门禁后，编写 `Stage_M1_qwen2_7b_main/03_conclusion.md`（汇总 `Qwen2-7B-Instruct` 全部 `Mean ± Std`、统计显著性结果与准入裁决），并更新 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md) 第四节状态后再开启 `Stage M2 (Qwen3-8B)`。

---

## 五、退出验收门槛（Go / No-Go Criteria）与止损回退策略

### 5.1 Go / No-Go 验收核查表

| 编号 | 验收项 | 量化通过标准（缺一不可） |
|---|---|---|
| **M1-G1** | 前置工程与隔离 | `pytest Pref-SDPO/tests -v` 全部通过（0 failed / 0 skipped）；实网代理 + 缓存连通自检通过（二次命中 `external_api_calls == 0`）；`sim_model != judge_model` 强制断言生效 |
| **M1-G2** | 数据完整性与运行健康度 | `qwen2_7b` 全部 6 方法 × 6 子流 × 3 seeds 完整闭环（HelpSteer2 共 72 单元、PRELUDE 共 162 用户-种子单元及 36 聚合单元无缺失），全程 `nan_count == 0`、`empty_response_count == 0`、0 OOM |
| **M1-G3** | HelpSteer2 核心趋势与收敛性 | `Ours (Pref-SDPO)` 在 `hs2_concise` 上 3-seed std 显著收敛且无 `EOS < 0.10` 塌缩；在 `hs2_2d_conf`（`creative_concise` + `formal_concise` 宏平均）领先 `Base`、`Online-ICL` 与 `GRASP-RTV`（记录 Paired Bootstrap 95% CI 检验结果） |
| **M1-G4** | PRELUDE 留出集表现 | `Ours (Pref-SDPO)` 在 `prelude_summ` 与 `prelude_email` 的留出 `Edit Cost` ($\downarrow$) 与跨家族 `Pref. Acc` ($\uparrow$) 上较 `Base` 大幅改善，全面优于零提示参数基线 `Online-DPO`、`Teacher-SFT`、`GRASP-RTV`，且不逊于或优于携带提示基线 `Online-ICL` |
| **M1-G5** | 公平性与零提示契约 | `online_icl` 与 `teacher_sft` 100% 复用 `pref_sdpo` 同 seed/同用户终态 $P_u^*$；`base` / `online_dpo` / `teacher_sft` / `grasp_rtv` / `pref_sdpo` 测试期 `uses_memory_prompt == False` 且 `mean_prompt_tokens` 与 `base` 严格一致 |
| **M1-G6** | 跨家族隔离与算力纪律 | 核查全部汇总与 API 缓存日志：模拟用户统一为 `openai/gpt-6.1-sol`，PRELUDE 独立裁判统一为 `deepseek/deepseek-v4.1-flash-1017`（0 混用）；PRELUDE 评测 API 全部在 CPU 异步完成 |
| **M1-G7** | 工程零入侵与封表输出 | `git status` 确认既有基线/数据/脚本 `0` 修改；`outputs/pref_sdpo_main/qwen2_7b/summary_m1/table1.{json,md,tex}` 无缺失单元格 |

### 5.2 止损与排查回退策略
- **M1.0 失败**：立即停止任何大规模作业，优先在 CPU 与 ≤ 5 次实网样本下排查代理隧道、JSON 解析或缓存键一致性。
- **M1.1 Seed-42 门禁触发止损**（出现以下任一情形立即暂停放行 M1.2）：
  1. `Ours (Pref-SDPO)` 在 `hs2_concise` 出现 `eos_stop_rate < 0.10` 或低于 `GRASP-RTV` / `Base`；
  2. `Ours (Pref-SDPO)` 在 `hs2_2d_conf` 显著落后于 `Online-ICL`（`> 2.0` 分）；
  3. 实网 API 返回解析失败率 `> 5%` 或出现高频限流失败。
  - **排查顺序**：先核查 `compile_history.jsonl` 与 `interactions.jsonl`（确认实网批评未被 `memory.py` 误过滤且 $P_u^*$ 保留了动作证据）→ 核查 `sim_cache` 确认 `openai/gpt-6.1-sol` 返回格式与预期一致 → 如有问题仅在单 seed 单流复现修复后再重跑，**绝不带病扩大到 3-seed**。
- **M1.3 PRELUDE 先导单用户校验止损**：若 `prelude_summ/wikipedia` 出现 `Edit-Diff` 抽取大量空规则或话题实体泄漏（如泄露文章人物/术语名词），或 `Pref. Acc` 裁判 JSON 解析失败，立即停在单用户调准 `EDIT_EXTRACT` 过滤与解析器后再放行其余 26 槽位。
- **阶段门禁铁律**：M1-G1 至 M1-G7 任一项未通过且未完成 `03_conclusion.md`，**严禁启动 `Stage M2 (Qwen3-8B)`**。

### 2026-12-16 M1.2 V4 整改补充
V3 seed 42 的 2D 差额 3.54 已触发先行止损。按 [V4 方案](M1.2_V4_execution_plan.md) 回到 M1 内部整改。旧执行计划的 seed 42 锁定适用于历史版本。保留原始记录，V4 通过 M1a 后方可重新验证 seed 42。M1.3 单独隔离，M1 整体验收条件不变。
