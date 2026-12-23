# M1c-Decomp：复合偏好双层分解与长度控制评测
2026-12-22 锁定。与 [Stage M1c 因子拆解](../Stage_M1c_jsd_kl_decoupling/01_instruction.md) 同步并行推进，直接复用 [Stage M1b 结论](../Stage_M1b_student_trajectory/03_conclusion.md) 已落盘的 48 个 R50 单元（9,600 条回答，不重新训练模型），定位复合偏好（`creative_concise`、`formal_concise`）及单流（尤其 `creative`）性能变化背后的真实维度与长度控制效应。

## 1. 实验目标（Objective）
1. **Layer 1（零外部 API，立即执行）**：
   - **长度与 EOS 截断控制分析**：对 M1b 全部 48 个 R50 单元（4 组 × 4 流 × 3 种子 × 200 题 = 9,600 条回答）按 `eos_stopped`（截断 vs 未截断）分层及长度控制 OLS 残差检验，确认 `Mixed` / `Mixed50` 相对 `Teacher` / `SFT` 的 `Creative (+4.16)` 与 `4Mean (+1.71)` 增益是否独立于截断率与字数变化。
   - **单维 ArmoRM 拆解评分**：将两条 2D 复合流（`hs2_creative_concise`、`hs2_formal_concise`，共 24 单元 × 200 题 = 4,800 条回答 × 2 单维 = 9,600 次 RM 评分）分别送入单维 `ArmoRM-Llama3-8B-v0.1`（`creative` + `concise`；`formal` + `concise`），计算确定性单维分、两维相关性与单维联合满足率 $\text{JSR}_{\text{RM}}$，排除顺序反转噪音，识别复合偏好是否存在“风格与简洁互相拉扯”。
2. **Layer 2（裁判稳定性先校准，通过门槛后才放大）**：
   - 吸取 [M1b-0 盲评](../Stage_M1b0_blind_evaluation/03_conclusion.md) 双向完全反转率达 `21%–30%`（超过 `15%` 红线）的教训，在 50 题小样本上先校准两种低反转协议（独立逐条 Pointwise 1–5 分制 vs 含明确平局区间的双向 Pairwise 制）。仅当校准达标后，才在 CPU 节点对全部 200 题 × 3 种子开展低成本多维分解盲评（`Task Quality` / `Creativity` / `Formality` / `Brevity` / `JSR` / 长度控制胜率）。

## 2. 前置依赖与环境边界（Prerequisites & Constraints）
- **输入数据**：只读读取 `outputs/pref_sdpo_main/_m1b_fixed/resume_121996/{SFT,Teacher,Mixed,Mixed50}/{stream}/{seed}/eval_generations.jsonl` 与 `.score/` 缓存；严禁修改 M1b 任何原始产物。
- **算力与 API 预算**：
  - Layer 1 长度/截断控制分析：**纯 CPU，~10 秒，0 API**；
  - Layer 1 单维 ArmoRM 评分：单卡 H100 **~5 分钟，0 API**（需经 `pref_sdpo.gpu_submit.submit_job` 提交，且不违反 M0g/M0b 显存与利用率规则，因耗时 ≪ 30 分钟且使用 `rm_batch_size=64` 高吞吐打分）；
  - Layer 2 稳定性校准：**纯 CPU，~200–400 次第三方裁判 API**（`deepseek` 系列，严禁使用模拟用户模型或本地基座模型同源当裁判）；**未通过校准前禁止提交全量 3 种子盲评**。
- **磁盘容量与配额**：当前 `/data` `48G/300G`（可用 `453G`），`/data2` `605G/3TB`（可用 `70T`）。本阶段输出落盘 `outputs/pref_sdpo_main/_m1c_decomp_eval/`，预计新增 `< 50 MB`。

## 3. 具体执行方案（Execution Plan）
1. **模块实现**（置于 `Pref-SDPO/pref_sdpo/decomp_eval.py`，单测置于 `Pref-SDPO/tests/test_decomp_eval.py`）：
   - `analyze_length_and_truncation()`：纯 CPU 读取 M1b 48 单元 `eval_generations.jsonl` 与 `eval_summary.json` / `.score/` 逐题 RM 分数，计算每组×每流×每题的 `char_len`、`eos_stopped`、`armorm_if_100`；输出按 `eos_stopped` 分层的分组均值差，以及控制 `char_len` + `eos_stopped` 后的 OLS 线性回归处理效应（3 种子均值±标准差）。
   - `score_single_dim_armorm()`：GPU 入口（严格遵守 M0c，`GpuSlot("cuda:0")` + `require_gpu_guard(..., locked=True)`），对 `hs2_creative_concise`（24 单元）分别用 `PREFERENCE_ATTRIBUTES["creative"]` 与 `["concise"]` 打分，对 `hs2_formal_concise`（24 单元）分别用 `["formal"]` 与 `["concise"]` 打分，写入独立产物目录 `_m1c_decomp_eval/armorm_dims/`；并计算多阈值下的单维联合满足率 $\text{JSR}_{\text{RM}}(\tau_1, \tau_2)$ 与两维差值相关性。
   - `calibrate_judge()`（Layer 2 预留）：纯 CPU 50 题校准协议，自动校验 Pointwise 重测加权 $\kappa \ge 0.80$ 与 Pairwise 完全反转率 $< 10\%$（且无长度显著泄露）门禁，未通过则阻断全量盲评。
2. **执行顺序**：
   - 先运行纯 CPU `python -B -m pref_sdpo.decomp_eval length-audit`（立即产出 Layer 1 长度与截断控制分析报告 `length_truncation_report.json`）；
   - 通过 `pref_sdpo.gpu_submit.submit_job` 提交单维 ArmoRM 评分作业 `python -B -m pref_sdpo.decomp_eval score-dims`（约 5 分钟）；
   - 汇总 `Layer 1` 结果至 `03_conclusion.md`（或阶段报告），再依据校准结果决定是否启动 `Layer 2`。

## 4. 验收门槛（Go / No-Go Criteria）
- **Layer 1 工程验收**：48 单元（9,600 题）逐题 RM 分数匹配覆盖率 `100%`；24 个 2D 单元 × 2 单维（4,800 × 2）ArmoRM 覆盖率 `100%`、0 NaN、0 外部 API；通过 `gpu_compliance` 与 `pytest`。
- **Layer 1 科学诊断标准**：
  - 若控制 `char_len` 与 `eos_stopped` 后 `Creative` 与 `4Mean` 处理效应仍保持正向（≥ 原增益 70%），则排除“截断/长度伪影”质疑；
  - 若 2D 单维 ArmoRM 显示“风格维显著上升而简洁维停滞/下降”，则直接解释复合流为何低于单流，为 M1e 复合偏好优化提供明确靶点。
- **Layer 2 校准放行门禁**：Pairwise 完全反转率 **$< 10\%$**（严格严于 M1b-0 的 15% 阈值）**或** Pointwise 重测加权 **$\kappa \ge 0.80$**；未达标禁止放大至全量 3 种子盲评。
