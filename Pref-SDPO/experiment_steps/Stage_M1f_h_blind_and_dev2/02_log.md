# M1f 实验日志

## 2026-12-24 20:30 CST 阶段启动与模块实现

在 `/data/zhujiajun/PLLM-TTA` 启动 Stage M1f（0 新训练：单维 ArmoRM + 全新不相交 `dev_v2` 400 题外推 + Layer 2 跨家族盲评）。当前磁盘：`/data` 余 `450G`（个人 `51G ≤ 300G`）、`/data2` 余 `68T`（个人 `780G ≤ 3TB`）。
已实现 [m1f.py](../../pref_sdpo/m1f.py) 与单测 [test_m1f.py](../../../Pref-SDPO/tests/test_m1f.py)，准备执行离线门禁（`bash -n`、`gpu_compliance`、`pytest`、`build-dev-v2`）。

## 2026-12-24 20:38 CST 离线门禁全过，Layer 1 GPU (124479) 与 Layer 2 盲评并行启动

- `bash -n`、`pref_sdpo.gpu_compliance` 通过；`dev_v2.json`（400 题，零重叠校验）生成完毕；
- 全量 `pytest Pref-SDPO/tests -v --tb=short` 为 **`381 passed, 1 warning`**（489.36s，零失败零跳过）；
- 带 `PREF_SUBMIT_EXCLUDE=gpu04` 提交 Layer 1 GPU 作业 **Slurm `124479`**（`qwen2_hs2_m1f`，限时 `01:30:00`）；
- 同步在 CPU 异步启动 Layer 2 跨家族盲评（`deepseek/deepseek-v4.1-flash-1017`：50 题校准 + `H/A` Pointwise + `H vs E/A/B` 双向 Pairwise）。

## 2026-12-24 20:42 CST Layer 2 Pairwise 校准触发门禁并切换 Pointwise（0% 位置偏置）

50 题 `H vs E` Pairwise 校准统计：`hs2_creative_concise` `H_win=5, E_win=10, tie=6, reversal=4 (16%)`、`hs2_formal_concise` `H_win=5, E_win=6, tie=12, reversal=2 (8%)`，合计 **`reversal_rate=12.0% >= 10%`**（阻断全量 Pairwise 放大，避免浪费 API 与位置噪音）。按 M1c-Decomp 已校准的 Pointwise 协议（$\kappa=0.9646$，0% 位置偏置）继续执行全量 `H / A` Pointwise（`B / E` 复用只读缓存）并计算逐题配对 Pointwise 胜率。

## 2026-12-24 20:51 CST Layer 2 盲评结果出炉：H 在独立裁判下全面劣于 E（P2 未通过）

`task-436` 完成 Layer 2 Pointwise 全量评分（`deepseek/deepseek-v4.1-flash-1017`，0% 顺序偏置，3 种子 × 200 题 × 2 复合流）：
- **`hs2_creative_concise`**：`H` vs `E`：`quality 3.125 vs 3.153`、`style 2.353 vs 2.418`、**`brevity 2.420 vs 2.527 (-0.107)`**、`overall 2.487 vs 2.535`、`JSR≥4 3.17% vs 3.50%`、`JSR_{4,3} 7.17% vs 7.50%`；配对净胜率 **`-4.00 pp`**（`H vs A -2.00 pp`, `H vs B -2.00 pp`）。
- **`hs2_formal_concise`**：`H` vs `E`：`quality 3.452 vs 3.492`、`style 3.728 vs 3.813`、**`brevity 3.242 vs 3.433 (-0.191)`**、`overall 3.347 vs 3.403`、**`JSR≥4 29.83% vs 35.83% (-6.00 pp)`**、**`JSR_{4,3} 60.17% vs 64.83% (-4.66 pp)`**；配对净胜率 **`-4.83 pp`**（`H vs A +5.00 pp`, `H vs B -1.33 pp`）。
- **结论意义**：证实 `H` 在 ArmoRM 上的 `+0.643` 2D 优势主要源自 **长度/截断奖励偏差（`trunc 54.0%`）而非真实复合偏好联合满足**；`E (Mixed50JSD_TeacherKL)` 在独立裁判的全部维度上均领先 `H`。`P2` 判为 **未通过**，等待 `124479`（`dev_v2` 400 题 + `H/I` 单维 ArmoRM）完成后形成最终 `m1f_decision.json` 与 `03_conclusion.md`。

## 2026-12-24 22:10 CST Layer 1 dev_v2 汇总与最终止损决策（STOP_KEEP_E）

`124479`（`qwen2_hs2_m1f`，`gpu05`，`20:38:50–22:02:08`，`4985.2s` ≈ `1.385` 卡时，`mean_util=95.43%`，`events=[]`）已完成全部 **48/48 单元 `dev_v2`（400 题，19,200 条）生成与 ArmoRM 评分**，仅在末尾 `score_dims` 因 `judge.score_batch` 接口名退出 `1`。
修补 `_extract_dev_v2_scores`（兼容自然 EOS 空答 `0.0`）后运行 `summarize-l1` 与 `decide`：
- `dev_v2`（400 题）上 **`H − E` 2D=`+0.0267`、4Mean=`−0.0893`、OLS 2D=`−0.2229`**（对比 `E − B` 2D=`+1.2288`、4Mean=`+1.7172`，`3/3` 全正）；
- 三项门禁全部未通过：`P1=False`, `P2=False`, `P3=False` → **`decision: STOP_KEEP_E`**。
已撰写最终结论 `03_conclusion.md`，Stage M1f 圆满完成并止损锁定 `E (Mixed50JSD_TeacherKL)`，取消原定 `H` 的 KL 消融与 5 新种子训练。
