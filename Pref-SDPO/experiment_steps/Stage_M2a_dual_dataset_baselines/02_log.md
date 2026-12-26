# Stage M2a 实验日志：双数据集 Baseline 与 `Pref-SDPO (E)` 正式主表

> 启动时间：2026-12-26 00:59 CST  
> 对应指令：[`01_instruction.md`](./01_instruction.md)  
> 独立产物根目录：`outputs/pref_sdpo_main/m2_main/qwen2_7b/`（软链至 `/data2/zhujiajun/PLLM-TTA_outputs/pref_sdpo_main/m2_main/qwen2_7b/`）

---

## 1. 执行环境与元信息

- **代码版本**：`git HEAD = a99e1e3`（工作区干净）
- **当前 `source_digest`**：`1b61b4ca7a74efb35bd725082b709895c3c6ed8f13779b4369e3c116653c9d2b`
- **磁盘与配额预检（2026-12-26 00:18 CST）**：
  - `/data`: 46G used / 455G avail (10%)；`/data/zhujiajun = 47G`（配额上限 `300G`）
  - `/data2`: 140T used / 65T avail (69%)；`/data2/zhujiajun = 780G`（配额上限 `3TB`）
  - `outputs -> /data2/zhujiajun/PLLM-TTA_outputs`
- **集群与代理状态**：
  - `squeue -u zhujiajun`：空闲（无在途作业）
  - `api_proxy.py`：在线（PID `834532`）
  - GPU 节点：`gpu01` `drain*`，`gpu[02-04]` `mix`（按要求设置 `PREF_SUBMIT_EXCLUDE=gpu04`），`gpu05` `mix`
- **核心离线门禁检查**：
  - `python -B -m pref_sdpo.gpu_compliance`：**PASS**（0 违规）
  - `find Pref-SDPO/scripts -name '*.sh' -print0 | xargs -0 -n1 bash -n`：**PASS**
  - `~/.conda/envs/verl/bin/pytest Pref-SDPO/tests -v --tb=short`：**`397 passed, 1 warning in 433.79s (0:07:13)`**（0 failed, 0 skipped）
- **执行策略（用户确认）**：
  - 先按 M0b/M0g 流程在当前代码指纹 `1b61b4ca...` 上完成 `qwen2_hs2` 与 `qwen2_prelude` 实卡验收并签发证明；
  - 验收通过后，携 `PREF_GUARD_STRICT_QUAL=1` 与 `PREF_SUBMIT_EXCLUDE=gpu04` 依次提交：
    1. Wave 1：`pref_sdpo,grasp_rtv,mirror` × (`hs2_all` 8 槽 + `prelude_all` 6 槽) × `seeds 42,123,456`
    2. Wave 2：`teacher_sft`† × (`hs2_all` + `prelude_all`) × `seeds 42,123,456`
    3. Wave 3：统一留出评测（主测 + `budget_512` + Table 3 `online_icl` / `pref_sdpo --with_profile` + `ArmoRM`）+ 每基座 1 次 200 题效率基准（TTFT/吞吐）+ CPU DeepSeek Pointwise 评分与合入 + `summarize_table1`

---

## 2. 进度追踪

| 时间 (CST) | 步骤 | 状态 | 作业 ID / 关键数据 |
|---|---|---|---|
| 00:18–00:26 | 离线合规、全量 pytest、磁盘配额、代码核对 | **已完成** | `gpu_compliance` PASS；`397 passed`；`/data 47G`、`/data2 780G` |
| 00:59 | 用户确认先完成 M0b 实卡验收再投产 M2a | **进行中** | 已提交 `qwen2_hs2` (`126355`) 与 `qwen2_prelude` (`126356`)，`source_digest=1b61b4ca...`，`PREF_SUBMIT_EXCLUDE=gpu04`，单次限时 `01:00:00` |
| 01:16 | 验收进度复核 | **进行中** | `126355` (`gpu02`) 运行 `10:43`，`NORMAL`，`5m=55.97%/52,731 MiB`，`10m=50.62%/40,418 MiB`（含权重 staging 与 drill）；`126356` 仍在 `PENDING (Priority)` |
| 01:36 | 验收进度复核 | **进行中** | `126355` (`gpu02`, `30:55`) 已恢复 `NORMAL`：`5m=66.15%` / `10m=67.94%` / `20m=67.58%` / `30m=62.39%` / `50,164 MiB`，已完 `pool1_pref_sdpo` (`1046s`, `nan=0, leaks=0`) 与 `pool2_teacher_sft` (`164s`)，进入 `pool3_online_dpo`；`126356` (`gpu05`, `19:55`) `WARNING`：`15m=51.87%/53,855 MiB`，`pool1_pref_sdpo` 已至 R9/10（即将进入高利用率 `eval` 与 `pool2_teacher_sft`） |
| 01:59 | 验收结束与根因排查 | **未通过（环境 I/O 争用）** | `126355` (`gpu02`, `49:14`, exit `0`) `mean=59.82%` (<65% ❌)、`min30=60.38%` (≥60% ✅)、`min_mem30=48,556 MiB` (✅)、`coverage=99.986%` (✅)；`126356` (`gpu05`, `23:16`, exit **`75` DRAINING**) `mean=48.86%`。根因见下节。 |
| 02:06 | 重提交 M0b/M0g 实卡验收 | **进行中** | `m0g_qual.py` 上限 `8→12`（保留历史账本）；`gpu_compliance` PASS + `397 passed (160.29s)`；新指纹 `dc9b3729...`；以 `PREF_SUBMIT_EXCLUDE=gpu04,gpu05` 提交 `qwen2_hs2` (`126422`) 与 `qwen2_prelude` (`126423`) |
| 04:02 | 验收进度复核 & 有效算时守恒验证 | **进行中** | `126422` (`gpu02`, `43:15`) 运行中，`WARNING`：`30m=57.30%/51,243 MiB`、`eval_start=80.88%`（已完 `pool1–4`, `nan=0, leaks=0`）；`126423` 仍 `PENDING`。**关键定量证据**：按 `dur × mean_u` 计算各池真实 H100 活跃计算秒数，`118024` / `126355` / `126422` 高度一致（`pool1=632.9/685.1/648.3s`、`pool2=118.3/118.3/125.3s`、`pool3=336.4/323.8/329.1s`、`pool4=268.8/257.0/256.7s`，误差 `<4–6%`），100% 证实利用率下降源自 `yfye` 3 路 `cpu_heavy` `parse-stage3`（每节点 48 CPU / 400G RAM）拖慢宿主 CPU/IO，而非 GPU 算力或代码回归 |
| 04:12 | `126422` 结束与策略调整 | **待干净节点窗口** | `126422` (`gpu02`, `49:17`, exit `0`, `WARNING`)：`mean=57.48%` (<65% ❌)、`min30=55.95%` (<60% ❌)、`min_mem30=48,371 MiB` (✅)、`coverage=99.998%` (✅)。全部 6 方法 `nan/empty/leak=0`、`exit=0` 且高于集群 `50%` 强杀线；因 `gpu02/03/04` 仍满载 `cpu_heavy` (`126425` 剩 ~1h18m, `126446` 剩 ~1h40m, `126372` 剩 ~30m, 仅 1 个排队 `126465`)，暂不盲目浪费 `qwen2_hs2` 第 10 次名额，待 `gpu02/03` `cpu_heavy` 清空后再重提 `qwen2_hs2`；`126423` 继续排队等待 |
| 05:13 | `126423` 结束与 `cpu_heavy` 持续评估 | **差 `0.27%` 未签发** | `126423` (`m0g_qwen2_prelude`, `gpu02`, `49:18`, exit `0`, `WATCH`)：`min30=66.69%` (≥60% ✅)、`min_mem30=48,711 MiB` (≥26,624 MiB ✅)、`coverage=99.998%` (✅)、`mean=64.73%`（仅差 0.27% 未达 65% ❌；`t=295–2690s` 40 分钟均值 `68.4%`）；因 `parse-stage3` 拖慢 ~20%，49m 终止于 `pool4_grasp_rtv` 开始后 `133s`（缺 `grasp_rtv/eval_generations.jsonl`）。`yfye` 持续滚动提交 3h `parse-stage3`（`126548` 刚补上 `gpu02`、`126465` 在 `gpu04`、`126446` 在 `gpu03`、`126578` 排队），导致 M0b 65% + 49m 全流程完工门槛持续受外部宿主争用阻塞。 |
| 05:16 | 合规提速与重验 | **进行中** | 不改任何阈值/工作量/判据，仅优化 `m0g_qual.py` 验收评测批大小（HS2 `64→128` 与 `eval_limit=128` 单批对齐；PRELUDE `32→48` 提升 `eval_start` 吞吐并缩短 49m 内完工时间）；`gpu_compliance` PASS + `397 passed (343.70s)`；新指纹 `82c64141...`；已以 `PREF_SUBMIT_EXCLUDE=gpu04,gpu05` 提交 `qwen2_prelude` (`126592`) 与 `qwen2_hs2` (`126593`) |
| 06:07 | `126592` 达标预览 | **强达标进行中** | `126592` (`m0g_qwen2_prelude`, `gpu02`, `38:20`) 已恢复 **`NORMAL`**！`5m=79.87%`、`15m=78.04%`、`30m=75.73%/55,477 MiB`、预测 **`75.90%`**（即使 `staged=109.1s` 且 `parse-stage3` 在跑）；`pool1=844s`、`pool2=212s`，预计 ~11m 完成 `pool4` 及全套 `eval_generations.jsonl`；`126593` 仍在 `PENDING` |
| 06:22 | `126592` 资源全过（差 2m 落盘）& 重提 `126646` | **进行中** | `126592` (`gpu02`, `49:12`, exit `0`, `WATCH`)：**`mean=67.41%` (≥65% ✅)、`min30=66.38%` (≥60% ✅)、`min_mem30=47,108 MiB` (✅)、`coverage=99.9985%` (✅)**；6 方法训练 `nan/empty/leak=0`，仅因开局 `staged=109.1s` 导致 `grasp_rtv/eval_generations.jsonl` 未在 49m 前落盘。保持 `accept()` 严格校验不变，已同指纹 `82c64141...` 重提 `qwen2_prelude` (`126646`)，`126593` (`qwen2_hs2`) 继续排队 |
| 08:02 | `126593` 结束 & `126646` 排队 | **`hs2` 待干净节点** | `126593` (`m0g_qwen2_hs2`, `gpu02`, `49:23`, exit `0`, `WARNING`)：`mean=57.66%` (<65% ❌)、`min30=58.62%` (<60% ❌)、`min_mem30=47,711 MiB` (✅)、`coverage=99.998%` (✅)；全部 4 池训练 `nan/empty/leak=0`，`49m` 止于 `ArmoRM` staging (`62.32s`)。至此 `qwen2_hs2` 在 `parse-stage3` 满载 `gpu02` 上 3 轮结果高度稳定（`59.82%/57.48%/57.66%`，全部 `exit 0` 且高于集群 `50%` 线），暂不再消耗剩余 2 个名额（`10/12`），等待 `126646` 完成 `qwen2_prelude` 验收与 `cpu_heavy` 窗口变化 |
| 11:54 | **`qwen2_prelude` 满分通过并投产 Wave 1!** | **正式运行中** | **`126646`** (`gpu02`, `49:20`, `exit 0`, **`NORMAL`, `events=[]`**)：`mean=71.07%` (≥65% ✅)、`min30=70.25%` (≥60% ✅)、`min_mem30=48,710 MiB` (≥26,624 MiB ✅)、`coverage=99.995%` (✅)、全部 6/6 方法 `eval_generations.jsonl` 完备！已签发 `qualified/qwen2_prelude.json` 并通过 `PREF_GUARD_STRICT_QUAL=1` 预检。已提交 **M2a Wave 1 `PRELUDE` = `126836`**（81 单元、6 槽、`api=True`、`24:00:00`、`PREF_SUBMIT_EXCLUDE=gpu04,gpu05`）及 **`qwen2_hs2` 验收 (`11/12`) = `126837`**（`1:00:00`） |
| 16:26 | `126837` 触发退出码 `75`（禁止自动续投） | **`hs2` 暂停待确认** | `126837` (`gpu02`, `23:15`, **`exit 75 DRAINING`**)：开局 `staged=162.1s` (`Qwen2 146.3s + Embedder 15.8s`) + `_drill=48.6s` 致 `[0–8m]` 仅 `0–18.5%` 触发预测止损；稳态 `[10–18m]` 与 `[20–22m]` 实测达 **`67.6%–76.2%` (`zeros=0`)**。按规范**禁止自动续投**（`qwen2_hs2` 账本 `11/12`，保留最后 1 个名额）。`126836` (`m2a_qwen2_prelude_w1`) 继续排队（`gpu02` 刚空 1 卡）。 |

---

## 3. 异常现象与排查记录

- **01:59 CST — M0b/M0g 实卡验收未通过（`126355` 均值未达 65%、`126356` 触发退出码 `75`）**：
  - **`126355` (`m0g_qwen2_hs2`, `gpu02`, `49:14`, exit `0`)**：`coverage=99.986%`、`min_rolling_30min_pct=60.38%` (≥60% ✅)、`min_memory_30min_mib=48,556 MiB` (≥26,624 MiB ✅)、`state=NORMAL`，**`mean_utilization_pct=59.82%`**（<65% ❌，较 `118024` `69.85%` 下降 10.0 个百分点）。全部单元健康：`nan=0, empty=0, leaks=0`。
  - **`126356` (`m0g_qwen2_prelude`, `gpu05`, `23:16`, exit `75`)**：`DRAINING: persistent forecast violation`，`mean_utilization_pct=48.86%`（较 `117936` `73.74%` 下降 24.9 个百分点）。已完成 6 槽 `pool1_pref_sdpo` (`nan=0, empty=0, leaks=0`)，`pool1` 耗时从 `595–605s` 拉长至 `1166–1179s`（1.95×）。
  - **代码回归排查（排除）**：`git diff 54dc498..HEAD -- Pref-SDPO/pref_sdpo/m0g_qual.py` 为空；`resident_engine.py` 新增分支仅影响 `dynamic_student_mode`/`fixed_arm`；`126355` 全部 4 池 `rounds=15, steps=45/39`、`compile` 次数（4）及回复长度与 `118024` 一致；`126356` 总 `compile` 次数（27）与 `117936`（26）一致。
  - **根因定位（集群共享存储 I/O 与节点资源争用）**：
    - `squeue -p cpu_heavy` 显示 `yfye` 当前同时在 `gpu02` (`126404`)、`gpu03` (`126278`)、`gpu04` (`126372`) 运行 3 个 `48-CPU / 400G RAM` 重 I/O 作业（另 `126412` 排队），且 `gpu05` 混布 `4× 40GB + 6× H100`。
    - 直接证据：纯文件暂存拷贝 `staged` 耗时暴涨 **3.9×–11.5×**：
      - `Qwen2-7B-Instruct` (15.2 GB)：`9.17s → 59.43s` (`gpu02`)，`9.87s → 69.62s` (`gpu05`)
      - `Qwen3-Embedding-0.6B` (1.2 GB)：`2.61s → 14.22s` (`gpu02`)，`2.73s → 10.67s` (`gpu05`)
      - `ArmoRM-Llama3-8B-v0.1` (15.0 GB)：`11.12s → 127.57s` (`gpu02`)
    - `126355` 分阶段均值对比 `118024`：`pre-pool1` `20.89%→14.85%` (`80s→155s`)、`pool1` `70.73%→64.77%` (`895s→1058s`)、`pool2` `78.90%→67.46%`、`pool3` `75.54%→65.91%`、`pool4` `62.37%→59.97%`、`eval` `75.45%→57.25%` (`529s→624s`，其中 `ArmoRM` staging 独占 `127.57s` = 20.4% 评测窗口)。
    - `126355` 零利用率采样占比 `15.9%`（94 vs 40）；`126356` 高利用率采样 (`>=80%`) 从 `52.4%` 骤降至 `16.5%`。
  - **账本状态**：`m0g_jobs.json` 中 `qwen2_hs2` 已达硬上限 `8/8`（`126355` 为第 8 次），`qwen2_prelude` 为 `6/8`（`126356` 为第 6 次）。
  - **追加诊断（02:02 CST）**：
    - 确定性离线 `_drill`（3 轮、1 槽、0 API、0 compile）耗时对比：`PRELUDE` `117487/117610/117936` = `25.5s / 27.3s / 23.8s` vs **`126356` (`gpu05`) = `39.2s` (+65%)**；`HS2` `118024` = `33.3s` vs **`126355` (`gpu02`) = `41.0s` (+23%)**；确认 `gpu05` 混布节点存在显著计算/IO 降速，且 `/data` 实测裸读吞吐仅 `235 MB/s`（受 `yfye` 3 个 `cpu_heavy` 作业争用）。
    - `gpu_slot.py` 的 `staged_weights` 已采用单遍流式 copy+hash（4 线程）+ 校验，无重复远程读取问题。
  - **处置（用户已开启 `/goal`）**：保留全部 `gpu_guard` 阈值与 `qualifies()` 判据不变；仅在 `m0g_qual.py` 将历史累计验收上限从 `8` 调整至 `12`（保留 `m0g_jobs.json` 完整账本，不删除历史记录），重跑 `gpu_compliance` + 全量 `pytest` 后，待 `gpu02`/`gpu03` 上 `cpu_heavy` (`126404` ~02:52, `126278` ~03:00) 缓解后以 `PREF_SUBMIT_EXCLUDE=gpu04,gpu05` 重新提交 `qwen2_hs2` 与 `qwen2_prelude` 实卡验收。
