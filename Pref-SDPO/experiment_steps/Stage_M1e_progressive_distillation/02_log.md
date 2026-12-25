# M1e 实验日志

## 2026-12-23 22:41 CST 离线准备

在 /data/zhujiajun/PLLM-TTA，HEAD 4eb4491314de7cb7cf4fdf08065b08636a9ccccb，保留 M1d 未提交改动。22:19 起执行 git status --short、sha256sum、df -h /data /data2 和 du -sh /data/zhujiajun /data2/zhujiajun。M1d audit/report 与锁定 SHA-256 一致。两盘分别余 450G、69T，个人使用 51G、679G。登录节点无本地 GPU，Slurm 可查询。尚未生成快照或提交作业，M1e-0、验收和正式实验均 0 卡时。

## 2026-12-23 22:45 CST 首轮离线回归

tpop 离线单线程运行 python -B -m pref_sdpo.gpu_compliance，逐个 bash -n 通过。verl 运行 pytest Pref-SDPO/tests -v --tb=short，初版 359 passed，1 warning，135.45s，见 outputs/pref_sdpo_main/_m1e_progressive_distillation/pytest.initial.log。回归期间新增梯度探针，扫描曾报 GPU-03，补入 require_gpu_guard(device, locked=True) 后复扫通过。补充 torch.random.fork_rng 与 AdamW 副本验证后，verl 运行 pytest Pref-SDPO/tests/test_m1e.py -q --tb=short 得 13 passed，1 warning。最终代码仍需全量重测。未提交 GPU 作业，累计 0 卡时。

## 2026-12-23 23:03 CST 诊断与门禁实现

已接入 M1e-0 只读诊断、资格验收、正式运行及报告入口。锁定 seed 42 的 A/E × 四流 × 六检查点，混合虚拟步使用 J 在对应轮的系数（R0 对应 R1），同一模型和回放批次从相同随机状态分别计算三个梯度。核对 A、B、E 各 12 个 R50 汇总，2D/四流均值分别为 66.233333/68.167500、65.945000/67.919167、66.856667/69.670833。python -B -m pref_sdpo.bench_stage estimate --model qwen2_7b --stage all --num-samples 200 --max-new-tokens 256 已输出 estimate.json。
检查中发现固定监督更新路径缺少 stop_after_round 支持。中断仍使用旧代码的专项测试，修正 M1e 固定前缀断点后重跑，使用紧凑的模拟分词模板以缩短 CPU 测试。单独运行 pytest Pref-SDPO/tests/test_m1e.py -k 'not real_batched_resume'，28 passed、1 deselected（恢复测试单独运行）、1 warning，见 guard.log。当前启动新一轮全量回归，尚未提交 GPU 作业，0 卡时。

## 2026-12-23 23:09 CST 恢复验证

23:03 再查 df -h /data /data2、du -sh /data/zhujiajun /data2/zhujiajun，分别余 450G/69T、占用 51G/679G，bash -n 与 tpop GPU 合规复查通过。递归审计预检通过，B/E 均值与指令相符。独立 CPU 测试批次 21 passed、1 warning（cpu2.log），其中真实合批小模型在 R10、R29 两次中断，续训至 R50 后与连续训练的 LoRA、AdamW、scheduler、随机状态、步日志、监督审计、回放及探针记录完全相同。最终全套回归与 python -B -m pref_sdpo.m1e audit 仍在运行。无 GPU 作业。

## 2026-12-23 23:14 CST 全量 CPU 回归

verl 执行 pytest Pref-SDPO/tests -v --tb=short，全套 376 passed、零失败零跳过，1 条 pynvml 弃用提示，512.89s，见 pytest.log。tpop 正式输入审计仍在执行。累计 GPU 0 卡时。

## 2026-12-23 23:20 CST 提交前复核

tpop 的 python -B -m pref_sdpo.m1e audit 通过。audit.json 绑定 187 个输入文件、24 个 B/E 单元、48 个新增单元，源摘要 92d2943595abf28f7f0664c69f2fd242bdc2f3f2ecfbb09d86d0cefd9bbb8b56。fast_audit_check 耗时 0.094 秒。schedule.json 中 T=0.004495，I/J/K 的 rho 分别为 0.4370558653687163、0.4370558653687163、0.43705586536871643。复跑 estimate，训练配置 8 槽、3072 tokens/8 序列。静态 15240 MiB 低于 Guard 阈值，实测以监管为准。23:18–23:19 执行 df -h /data /data2 与 du -sh /data/zhujiajun /data2/zhujiajun，分别余 450G/69T、占用 51G/679G。执行 python -B -m pref_sdpo.m1e submit-diag，等待提交器重验。

## 2026-12-23 23:38 CST M1e-0 进入队列

受监管提交成功，Slurm 123520，qwen2_hs2_m1e_diag，单 H100，00:30:00，快照 outputs/pref_sdpo_main/_gpu_guard/snapshots/92d2943595abf28f7f0664c69f2fd242bdc2f3f2ecfbb09d86d0cefd9bbb8b56。squeue -j 123520 为 PD (Priority)，尚未消耗卡时。账本见 outputs/pref_sdpo_main/_m1e_progressive_distillation/jobs.json。

## 2026-12-24 00:38 CST M1e-0 作业 123520 失败根因与整改批准

123520（qwen2_hs2_m1e_diag，gpu04，23:41:37–00:12:03）触发 `DRAINING (exit_code=75)` 后于 `00:12:04` 撞上 30 分钟时限被 Slurm `TIMEOUT`（`00:30:26`，实耗约 `0.51` 卡时；`m1e0_grad_diag.json` 未生成，48 个诊断点均未执行）。根因为 `gpu04` 严重退化（`SystemCPU 39:02`、`staged Qwen2-7B-Instruct` 耗时 `650.67s` 对比健康节点 `57–70s`、加载分片到显存耗时约 `5m46s`、`_admit_slots()` 8 槽耗时约 `5.5m`），与 M1d 验收 `122941` 在 `gpu04` 上的故障完全一致；`00:06:04` 落盘 `drain` 后，因 `_admit_slots()` 缺少 `boundary()` 检查继续运行约 4 分钟才于 `diagnose_slots()` 首行退出，清理 `/tmp` 15.24G 暂存文件时超时。
用户已批准：① 保留 `jobs.json` 中 `123520` 记录；② `gpu_submit.py` 增加 `PREF_SUBMIT_EXCLUDE` 支持以排除 `gpu04`；③ `m1e.py` 将 `diag` 提交上限从 1 放宽至 2（允许本次重跑，累计 M1e-0 预算放宽至约 0.7–1.0 卡时）；④ `resident_engine.py` 在 `_admit_slots()` 循环内补入 `boundary()`；⑤ 重跑离线门禁、刷新 `audit.json` 后带 `PREF_SUBMIT_EXCLUDE=gpu04` 重提 M1e-0。

## 2026-12-24 01:14 CST 离线门禁复验与 M1e-0 重提（排除 gpu04）

完成改动：`gpu_submit.py` 支持 `PREF_SUBMIT_EXCLUDE`（校验节点表达式并透传 `--exclude`），`m1e.py` 将 `diag` 提交上限放宽至 2，`resident_engine.py` 在 `_admit_slots()` 循环内补入 `boundary()`，并新增 `test_submit_exclude` 与 `test_diag_retry_limit`。
离线复验通过：`bash -n` 通过；`pref_sdpo.gpu_compliance` 通过；`/data` 余 `450G`（个人 `51G`）、`/data2` 余 `69T`（个人 `679G`）；全量 `pytest Pref-SDPO/tests -v --tb=short` 为 **`378 passed, 1 warning`**（580.75s，零失败零跳过，旧日志已留档 `pytest.123520.log`）；旧 `audit.json` 已留档 `audit.123520.json`，刷新 `audit.json` 通过（187 输入文件、24 基线均值核对一致，新源摘要 `19f35b04fbd51a7173fdf8f6a06fec343e7baa5449ecf48baeb0bd23fdb689dd`）。
带 `PREF_SUBMIT_EXCLUDE=gpu04` 执行 `python -B -m pref_sdpo.m1e submit-diag` 成功提交 **Slurm `123575`**（`m1e_qwen2_hs2_m1e_diag`，单 H100，限时 `00:30:00`，已核实 `ExcNodeList=gpu04`、`SchedNodeList=gpu02`，当前 `PENDING (Priority)`，预计 `01:41:01` 启动）。账本 `jobs.json` 已完整保留 `123520` 与 `123575`。

## 2026-12-24 01:58 CST M1e-0 完成（Slurm 123575）与诊断结论

`123575`（`qwen2_hs2_m1e_diag`，`gpu02`）于 `01:49:45–01:54:40` 顺利完成（`COMPLETED 0:0`，耗时 `00:04:55`，实耗约 **`0.082` 卡时**，M1e-0 累计含 `123520` 约 `0.59` 卡时）。`gpu_guard` 报告：`samples=59`、`duration=285.13s`、`coverage=99.97%`、`mean_util=24.12%`、`peak_memory=52,155 MiB`、`state=NORMAL`、`events=[]`、`exit_code=0`。`staged Qwen2-7B-Instruct` 耗时 `60.92s`（对比 `gpu04` 的 `650.67s` 快 `10.7×`）。
`m1e.check_diag()` 通过，48 个诊断点（A/E × 4 流 × R0/10/20/30/40/50，seed 42）全部有限有效，输出见 `outputs/pref_sdpo_main/_m1e_progressive_distillation/m1e0_grad_diag.json`。

四流均值摘要（Arm A / Arm E）：
- **Arm A (SFT)**：
  - R0：`||g_C||/||g_S||=1.28×`、`||g_T||/||g_S||=0.48×`、`cos(T,S)=+0.138`、`cos(C,S)=+0.193`、`cos(C,T)=+0.661`、`upd_C/S=1.000×`、`upd_T/S=0.998×`
  - R10：`C/S=0.94×`、`T/S=0.56×`、`cos(T,S)=+0.550`、`cos(C,S)=-0.108`、`cos(C,T)=-0.176`、`upd_C/S=1.110×`、`upd_T/S=0.989×`
  - R20：`C/S=0.95×`、`T/S=0.56×`、`cos(T,S)=+0.631`、`cos(C,S)=-0.054`、`cos(C,T)=-0.142`、`upd_C/S=1.092×`、`upd_T/S=0.990×`
  - R30：`C/S=1.57×`、`T/S=0.87×`、`cos(T,S)=+0.797`、`cos(C,S)=-0.176`、`cos(C,T)=-0.257`、`upd_C/S=1.131×`、`upd_T/S=0.996×`
  - R40：`C/S=1.30×`、`T/S=0.78×`、`cos(T,S)=+0.680`、`cos(C,S)=-0.072`、`cos(C,T)=-0.134`、`upd_C/S=1.128×`、`upd_T/S=0.988×`
  - R50：`C/S=1.67×`、`T/S=1.02×`、`cos(T,S)=+0.767`、`cos(C,S)=-0.035`、`cos(C,T)=-0.009`、`upd_C/S=1.141×`、`upd_T/S=1.003×`
- **Arm E (Mixed50JSD_TeacherKL)**：
  - R0：`C/S=1.28×`、`T/S=0.48×`、`cos(T,S)=+0.138`、`cos(C,S)=+0.193`、`cos(C,T)=+0.661`、`upd_C/S=1.000×`、`upd_T/S=0.998×`
  - R10：`C/S=10.06×`、`T/S=1.22×`、`cos(T,S)=+0.235`、`cos(C,S)=+0.168`、`cos(C,T)=+0.429`、`upd_C/S=1.221×`、`upd_T/S=1.027×`
  - R20：`C/S=11.37×`、`T/S=0.99×`、`cos(T,S)=+0.226`、`cos(C,S)=+0.085`、`cos(C,T)=+0.177`、`upd_C/S=1.522×`、`upd_T/S=0.990×`
  - R30：`C/S=18.11×`、`T/S=1.62×`、`cos(T,S)=+0.531`、`cos(C,S)=+0.210`、`cos(C,T)=+0.363`、`upd_C/S=1.875×`、`upd_T/S=1.031×`
  - R40：`C/S=11.50×`、`T/S=1.05×`、`cos(T,S)=+0.300`、`cos(C,S)=+0.048`、`cos(C,T)=+0.254`、`upd_C/S=1.761×`、`upd_T/S=1.011×`
  - R50：`C/S=10.96×`、`T/S=1.11×`、`cos(T,S)=+0.367`、`cos(C,S)=+0.109`、`cos(C,T)=+0.395`、`upd_C/S=1.600×`、`upd_T/S=1.010×`
- **关键解读**：同族 JSD（`g_T` 与 `g_S`）梯度范数比在 E 上仅 `0.99×–1.62×`、AdamW 模拟更新比 `0.990×–1.031×`、余弦全程为正（`+0.138` 至 `+0.797`），无工程/数值异常，支持按原锁定方案推进 M1e；而 CE（`g_C`）在 E 轨迹上较 `g_S` 大 `10.06×–18.11×`（AdamW 后仍 `1.22×–1.88×`），在 A 轨迹上 `cos(C,S)`/`cos(C,T)` 转负，证实修订将跨损失（CE → JSD）顺延至 M1f 的必要性。
- **下一步**：启动 ③ 独立实卡验收（`PREF_SUBMIT_EXCLUDE=gpu04 python -B -m pref_sdpo.m1e submit-qual`）。

## 2026-12-24 02:16 CST 独立实卡验收已入队（Slurm 123620）

执行 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun`（分别余 `450G / 69T`、个人 `51G / 679G`），随后带 `PREF_SUBMIT_EXCLUDE=gpu04` 执行 `python -B -m pref_sdpo.m1e submit-qual` 成功提交 **Slurm `123620`**（`m1e_qwen2_hs2_m1e_qual`，单 H100，限时 `01:00:00`，已核实 `ExcNodeList=gpu04`，当前 `PENDING (Priority)`）。

## 2026-12-24 09:59 CST 验收 123620 全项通过并签发证明

`123620`（`qwen2_hs2_m1e_qual`，`gpu03`）于 `02:25:46–03:15:01` 顺利完成（`COMPLETED 0:0`，耗时 `00:49:15`，实耗约 **`0.817` 卡时**）。`gpu_guard` 报告：`samples=590`、`duration=2941.38s`（≥2700s）、`coverage=99.96%`（≥99%）、`mean_util=72.26%`（≥65%）、`min_30m_util=66.06%`（≥60%）、`min_30m_mem=47,910.7 MiB`（≥26,624）、`peak_mem=55,873 MiB`、`state=NORMAL`（启动期短暂 `WATCH` 约 4m 自动恢复）、`exit_code=0`。
`verified.json` 完备（8 槽 R1→R2 存盘恢复与 16 题短评零泄漏、API=0；另交叉核验 R1–5 阶段 `H` 与 `K` 分数完全一致：`creative=64.39`、`concise=71.07`，符合 `K[0:5]≡1`）。`load` 共跑完 `865` unit-rounds（`seed_123` 16 单元 × 45 轮平均 `2.90s/unit-round`；`staged Qwen2-7B 48.64s`、`staged ArmoRM 59.15s`），预计正式 48 单元训练约 `1.9` 卡时，连 19,200 条评测合计约 **`2.5–2.8` 卡时**（远低于 `8.0` 卡时上限）。
已执行 `python -B -m pref_sdpo.m1e accept --job-id 123620`（`Accepted qwen2_hs2_m1e qualification from job 123620`）与 `PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.gpu_guard preflight --profile qwen2_hs2_m1e` 通过。磁盘核查：`/data` 余 `450G`（个人 `51G`）、`/data2` 余 `69T`（个人 `702G`）。启动正式 48 单元提交（携带 `PREF_SUBMIT_EXCLUDE=gpu04`）。

## 2026-12-24 10:13 CST 正式 48 单元训练已入队（Slurm 123952）

带 `PREF_SUBMIT_EXCLUDE=gpu04 PREF_GUARD_STRICT_QUAL=1` 执行 `python -B -m pref_sdpo.m1e submit` 成功提交 **Slurm `123952`**（`m1e_qwen2_hs2_m1e`，单 H100，限时 `08:00:00`，源摘要 `19f35b04fbd51a7173fdf8f6a06fec343e7baa5449ecf48baeb0bd23fdb689dd`）。已核实 `ExcNodeList=gpu04`、`SchedNodeList=gpu03`（与验收通过节点一致），当前 `PENDING (Resources)`，Slurm 预计启动时间 `2026-12-24 15:30:00`。账本 `jobs.json` 已完整记录 `123520`、`123575`、`123620`、`123952`。

## 2026-12-24 11:15 CST 正式作业 123952 首个完整 30m 窗口复核

`123952` 已提前于 `10:20:43` 在 `gpu02` 启动（`TIME 53:52`），`state=NORMAL`，**零 Guard 事件**（`events.jsonl` 为空）。滚动窗口：`30m` **`76.24% / 56,711 MiB`**、`10m` **`81.13% / 56,711 MiB`**、`5m` **`79.61% / 56,711 MiB`**。训练进度 **`1,117 / 2,400` unit-rounds（46.5%）**，已完成 **`16 / 48` 单元**（`seed_123` 首批 R40/50），预计 ~1 小时内完成训练并转入 19,200 条开发评测。已设定每 45 分钟自动跟进。

## 2026-12-24 11:59 CST 正式作业 123952 中期进度复核

`123952`（`gpu02`，`TIME 1:39:05`）仍为 `state=NORMAL`，**零 Guard 事件**。滚动窗口：`30m` **`74.81% / 57,406 MiB`**、`10m` **`75.46% / 57,447 MiB`**、`5m` **`74.07% / 57,447 MiB`**。训练进度 **`1,918 / 2,400` unit-rounds（79.9%）**，已完成 **`32 / 48` 单元**（`seed_42`、`seed_123` 全毕，`seed_456` 首批至 R40/50）。预计 ~28 分钟后完成训练并进入 19,200 条开发评测，已续订 45 分钟跟进（约 `12:44`）。

## 2026-12-24 12:45 CST 正式作业 123952 训练 100% 完成、评测准备期触发 DRAINING(75)

`123952`（`qwen2_hs2_m1e`，`gpu02`，`10:20:43–12:38:56`，耗时 `02:18:13`，实耗 **`2.301` 卡时**，正式预算余 **`5.699` 卡时**）退出码 **`75`**（`DRAINING`）。`gpu_guard` 报告：`samples=1659`、`duration=8285.37s`、`coverage=99.999%`、`mean_util=69.54%`、`min_30m_util=48.08%`、`min_30m_mem=45,048.5 MiB`、`peak_mem=57,447 MiB`。
**训练阶段全部完成**：`48/48` 单元、`2,400/2,400` unit-rounds、`nan=0`、`leaks=0`，`train_summary.json` 齐全（最后单元于 `12:29:24` 完成）。
**根因定位**：`12:29:32–12:37:48`（约 `8m16s`）期间，`m1e.evaluations(specs, False)` 在进入 GPU 生成前串行在 CPU 执行了全部 48 单元 `verify_train(u)` 与 240 个 `eval_binding.json`（R50 `48/48` + curve `192/192`），导致 GPU 连续空转（`0% / 17,949 MiB`），叠加 `12:22–12:26` 的短暂 `WATCH`，先后触发 `WATCH (12:31:44) → WARNING (12:33:09) → CRITICAL (12:34:14) → DRAINING (12:36:19)`。进入 `evaluate_streams()` 后在 `boundary()` 安全退出，`eval_generations.jsonl` 与 `eval_summary.json` 尚未开始（`0/48`）。
只读核验 `python -B -m pref_sdpo.gpu_guard resume --job-id 123952` 已通过（`checkpoint` 与 `source` 一致）。按 `01_instruction.md` §4.3，退出码 `75` 禁止自动重投，保留现场等待人工确认后执行 `PREF_SUBMIT_EXCLUDE=gpu04 python -B -m pref_sdpo.m1e resume --job-id 123952 --submit`（无需改动代码、不重训，仅补跑评测；另待确认是否需加速 CPU 校验）。

## 2026-12-24 12:53 CST 批准方案 A：并行化评测预检并重建新摘要门禁

精确剖析确认 `123952` 的 `8m 16s` CPU 空转主因为 `eval_binding()` 串行计算 240 个 LoRA（~18.7 GB）SHA-256（单单元中位 `10.14s`、暖读 `6.35s`、冷读最慢 `26.32s`），而 `m1e.verify_train` 热读单单元仅 `0.50s`。用 M1c/M1d 真实评测 GPU 轨迹模拟 `gpu_guard.Policy`：`cpu=8–10m` 会于 `t≈23.1m` 再次触发 `DRAINING`，而 `cpu=1–3m` 则可安全完成（`NORMAL`/`WARNING`）。
已实施最小改动（不削弱任何加密校验或实卡验收）：
1. `m1e.evaluations()` 使用 `ThreadPoolExecutor(max_workers=min(8, len(specs)))` 并行执行 `verify_train` + `eval_binding`、按流缓存 `load_dev`、跳过无变化的 `curve/*/train_summary.json` 重复写入，并打印 `pre-eval verify` 耗时；
2. `m1e.submit()` 将硬编码次数上限改为严格对齐 `01_instruction.md` 预算上限（`diag ≤ 1.0h`、`qual ≤ 2.0h`、`prod ≤ 8.0h`）；
3. 新增 `test_evaluations_parallel_precheck_preserves_order`。
保留 48 单元全部训练产物、240 个 LoRA 与 `jobs.json` 账本；仅归档绑定旧 `source_digest`（`19f35b04...`）且尚未产生评测结果的 `audit.json`、`m1e0_grad_diag.json`、`pytest.log` 及 240 个 `eval_binding.json`。现启动离线门禁、全量 `pytest` 与新 `audit.json` 刷新。

## 2026-12-24 13:11 CST 方案 A 离线门禁全过，提交新摘要 M1e-0

- `bash -n` 与 `pref_sdpo.gpu_compliance` 通过；
- `/data` 余 `450G`（个人 `51G`）、`/data2` 余 `69T`（个人 `757G`，48 单元训练增量约 `55G`）；
- 全量 `pytest Pref-SDPO/tests -v --tb=short` 为 **`379 passed, 1 warning`**（772.70s，零失败零跳过）；
- `m1e audit` 刷新通过（24 基线均值精确一致）。现带 `PREF_SUBMIT_EXCLUDE=gpu04` 启动 `submit-diag`。

## 2026-12-24 13:23 CST 新摘要 M1e-0 已入队（Slurm 124113）

带 `PREF_SUBMIT_EXCLUDE=gpu04` 成功提交 **Slurm `124113`**（`m1e_qwen2_hs2_m1e_diag`，单 H100，限时 `00:30:00`，新源摘要 `051acfbee603c06bda79be4dfa5227db39274197bc8697d606bd6b3377cd70d4`，已核实 `ExcNodeList=gpu04`）。当前 `PENDING (Priority)`。启动每 30 分钟自动跟进（`diag → qual → accept → eval-only → report`）。

## 2026-12-24 13:53 CST 新摘要 M1e-0 完成（Slurm 124113）并提交新验收

`124113`（`qwen2_hs2_m1e_diag`，`gpu02`）于 `13:41:41–13:46:59` 完成（`COMPLETED 0:0`，耗时 `00:05:18`，实耗约 `0.086` 卡时；`coverage=99.98%`、`peak_mem=52,155 MiB`、`state=NORMAL`、`events=[]`）。`m1e.check_diag()` 通过，48 个诊断点与 `123575` 交叉核验 `max_diff=9.43e-4`（完全一致）。磁盘核查 `/data` 余 `450G`、`/data2` 余 `69T`。现带 `PREF_SUBMIT_EXCLUDE=gpu04` 启动 `submit-qual`（`task-273`）。

## 2026-12-24 14:06 CST 新摘要独立实卡验收已入队（Slurm 124135）

带 `PREF_SUBMIT_EXCLUDE=gpu04` 成功提交 **Slurm `124135`**（`m1e_qwen2_hs2_m1e_qual`，单 H100，限时 `01:00:00`，新源摘要 `051acfbee603c06bda79be4dfa5227db39274197bc8697d606bd6b3377cd70d4`）。启动每 45 分钟自动跟进。

## 2026-12-24 14:51 CST 新验收 124135 运行中复核

`124135` 已提前于 `14:24:18` 在 `gpu02` 启动（`TIME 27:12`），`state=NORMAL`，**零 Guard 事件**。滚动窗口：`20m` **`83.17% / 53,501 MiB`**、`10m` **`81.03% / 54,289 MiB`**、`5m` **`75.12% / 55,341 MiB`**；演练阶段 `[m1e] pre-eval verify (8 units) elapsed=0.3s`。预计 `~15:13:18` 达 49m `end_observation` 干净退出，已设 25 分钟后复核（约 `15:16`）。

## 2026-12-24 15:17 CST 新验收 124135 全项零事件通过

`124135`（`qwen2_hs2_m1e_qual`，`gpu02`，`14:24:18–15:13:28`，耗时 `00:49:10`，实耗 **`0.817` 卡时**，验收累计 `1.634` 卡时 ≤ `2.0`）`COMPLETED 0:0`。`gpu_guard` 报告：`samples=590`、`duration=2940.19s`、`coverage=99.998%`、`mean_util=77.08%`、`min_30m_util=74.72%`、`min_30m_mem=49,337.5 MiB`、`peak_mem=55,859 MiB`、`state=NORMAL`、**`events=[]`**（零告警）、`exit_code=0`。`verified.json` 与 `end_observation` 完备。现执行 `accept --job-id 124135` → `preflight` → `PREF_SUBMIT_EXCLUDE=gpu04 PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.m1e submit`（自动跳过已完成训练的 48 单元，仅补跑并行预检 + 19,200 条评测）。

## 2026-12-24 15:48 CST 正式补评作业已入队（Slurm 124220）

`accept --job-id 124135`、`PREF_GUARD_STRICT_QUAL=1 gpu_guard preflight --profile qwen2_hs2_m1e` 通过；磁盘 `/data` 余 `450G`（个人 `51G`）、`/data2` 余 `69T`（个人 `780G`）。带 `PREF_SUBMIT_EXCLUDE=gpu04 PREF_GUARD_STRICT_QUAL=1` 执行 `python -B -m pref_sdpo.m1e submit` 成功提交 **Slurm `124220`**（跳过已完成训练的 48 单元，仅执行并行预检 + 19,200 条开发评测与 `ArmoRM` 评分）。设定 30 分钟后自动跟进。

## 2026-12-24 17:54 CST 正式补评 124220 完成、report 汇总与结论封档

`124220`（`qwen2_hs2_m1e`，`gpu05`，`16:10:15–17:38:53`，耗时 `01:28:38`，实耗 **`1.474` 卡时**）`COMPLETED 0:0`。`[m1e] pre-eval verify (48 units) elapsed=120.6s`（对比 `123952` 串行 `491.9s` 提速 `>4×`）。`gpu_guard` 报告：`samples=1063`、`duration=5305.33s`、`coverage=99.998%`、`mean_util=89.61%`、`min_30m_util=83.63%`、`min_30m_mem=50,748.5 MiB`、`peak_mem=59,491 MiB`、`state=NORMAL`、**`events=[]`**。240/240 生成与 240/240 评分全数完成。
执行 `python -B -m pref_sdpo.m1e report` 通过（`curve_exceptions=[]`，72 单元写入 `units.csv` / `report.json`）。总判定：`primary=False`, `direction=False`, `early_teacher=False`, `practical=False`, **`simple_candidate=True`**, `recommendation='E'`。累计 GPU 卡时 **`6.046h`**（`diag 0.637h` / `qual 1.634h` / `prod 3.775h`）。已撰写最终结论 `03_conclusion.md`，Stage M1e 正式结束，不自动启动下一阶段。
