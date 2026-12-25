# M1g 实验日志

## 2026-12-25 00:39 CST 启动 D1（纯 CPU，0 GPU / 0 API EOS 监督审计）

在 `/data/zhujiajun/PLLM-TTA` 新增 [m1g.py](../../pref_sdpo/m1g.py) 与单测 [test_m1g.py](../../../Pref-SDPO/tests/test_m1g.py)，执行 D0 600 条交互（4 流 × 3 种子 × 50 轮）的真实 token 长度、`256` 截断占比、`align_response(..., include_eos=True)` 代码路径核查与 `active_rubric` 简洁性覆盖率审计。

## 2026-12-25 00:40 CST D1 完成：重大根因发现（EOS 截断污染 + E 精准复刻教师截断率）

纯 CPU 运行 `python -B -m pref_sdpo.m1g eos-audit`（27s，0 GPU / 0 API），输出 [d1_eos_audit.json](../../../../outputs/pref_sdpo_main/_m1g_preference_bottleneck_diagnosis/d1_eos_audit.json)：
- **总体截断率（600 条 D0 交互）**：教师 **`298 / 600 (49.67%)`** ≥256 tokens，学生 **`328 / 600 (54.67%)`** ≥256 tokens；
- **代码缺陷核实**：`Pref-SDPO/pref_sdpo/batched_ops.py:368-369` 对所有师生回答无条件传入 `include_eos=True`，且未区分自然 EOS 与 `256` 截断——**上述全部 `298` 条截断教师示范与 `328` 条截断学生回答均被强行补入伪 `<|im_end|>` 参与 JSD/KL/CE 计算**；
- **惊人的 1:1 映射（D0 教师截断率 vs `E` R50 评测截断率）**：
  - `hs2_creative`：教师 **`77.3%`** vs E **`76.0%`**（`rubric_conc=7.3%`）
  - `hs2_creative_concise`：教师 **`59.3%`** vs E **`55.7%`**（`rubric_conc=79.3%`，**20.7% 轮次缺失简洁关键词**）
  - `hs2_formal_concise`：教师 **`35.3%`** vs E **`35.7%`**（`rubric_conc=94.0%`）
  - `hs2_concise`：教师 **`26.7%`** vs E **`28.5%`**（`rubric_conc=93.3%`）
- **下一步**：D1 已触及 `01_instruction.md` 硬规则，建议先经用户确认后推进 **D2（`Oracle / Profile Teacher` 上界）+ D3（`256 vs 512` 预算敏感性）**，再决定同步修复 `include_eos` 掩码与提升生成预算/档案编译。

## 2026-12-25 00:44 CST D2/D3 GPU 作业已入队（Slurm 124846）

`pref_sdpo.gpu_compliance` 与 `test_m1g.py` 通过，磁盘 `/data` 余 `450G`、`/data2` 余 `67T`。带 `PREF_SUBMIT_EXCLUDE=gpu04` 提交 **Slurm `124846`**（`qwen2_hs2_m1g`，单 H100，限时 `01:00:00`，覆盖 `Base / Oracle / ProfileTeacher @ 256`、`ProfileTeacher / E / B / A @ 512`、`E / ProfileTeacher @ 1024` 截断子集及统一 ArmoRM 评分）。设定 30 分钟后自动跟进。

## 2026-12-25 01:10 CST 124846 修复与重提（Slurm 124905）

`124846`（`gpu02`，`01:02:18–01:04:38`，耗时 `2m20s` ≈ `0.036` 卡时）因 `assert_no_thinking_leak(text, model_family=...)` 参数名错误退出 `1`。已修正为 `assert_no_thinking_leak(text, out_ids, tokenizer)`，复过 `gpu_compliance` 与 `test_m1g.py`，带 `PREF_SUBMIT_EXCLUDE=gpu04` 重提为 **Slurm `124905`**（`qwen2_hs2_m1g`，`01:00:00`）。已重设 30 分钟自动跟进。

## 2026-12-25 02:29 CST 124905 完成（COMPLETED 0:0）

- **作业状态**：`COMPLETED 0:0`，节点 `gpu02`，耗时 `00:42:37`（`2545.3s` ≈ `0.71` 卡时），`coverage=0.9999`，`mean_utilization_pct=84.21%`，`min_rolling_30min_pct=86.65%`，`peak_memory_mib=62179`，`events=[]`，`state=NORMAL`。
- **产出**：`outputs/pref_sdpo_main/_m1g_preference_bottleneck_diagnosis/d2_d3/` 全部 **30 个批次**（`Base_256`、`Oracle_256`、`ProfileTeacher_256`×3、`ProfileTeacher_512`×3、`E_512`×3、`B_512`、`A_512` 及 `1024sub` 截断子集）生成与 `ArmoRM-Llama3-8B-v0.1` 评分全部完成。

## 2026-12-25 02:46 CST CPU DeepSeek 裁判评分完成（m1g judge-eval）

- 运行 `python -B -m pref_sdpo.m1g judge-eval`（`16m22s`，退出码 `0`，缓存 `judge_cache/`，模型 `deepseek/deepseek-v4.1-flash-1017` Pointwise）。
- 生成完整报告 [m1g_report.json](../../../../outputs/pref_sdpo_main/_m1g_preference_bottleneck_diagnosis/m1g_report.json) 与结论 [03_conclusion.md](03_conclusion.md)。
- **总判定**：触发 `01_instruction.md` 预设止损规则——**`Oracle_256` 在 Qwen2-7B-Instruct 的 `creative_concise` 上 `JSR≥4 = 6.50% < 10%`**；在 `formal_concise` 上 **`E (35.83%)` 已持平 `Oracle_256 (36.00%)` 并反超 `ProfileTeacher_256 (29.17%)`**。同时 `256 → 512` 将截断率从 `35.7%–55.7%` 降至 `9.3%–16.0%`，大幅提升 `quality`（`+0.168` 至 `+0.282`）与 `ArmoRM`（`+2.6` 至 `+5.8`），但 `JSR≥4` 仅 `+0.34` 至 `+0.83 pp`。已整理结论待用户决策下一步（锁定 `E` 推进跨基座/正式 447 题主表，并同步考虑修复 `include_eos` 掩码与增设 `512` 预算对照）。
