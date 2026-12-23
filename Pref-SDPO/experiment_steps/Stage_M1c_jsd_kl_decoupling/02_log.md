# M1c 实验日志

- **2026-12-22 23:10 CST** 完成 `01_instruction.md` 锁定与磁盘配额核查（`/data` 48G/300G、可用 453G；`/data2` 605G/3TB、可用 70T）。
- **2026-12-22 23:15 CST** 完成 `batched_ops.py`、`resident_engine.py`、`m1c.py` 最小实现及 `test_m1c.py` 单测，`gpu_compliance` 通过，`verl/bin/pytest` 全量 `327 passed`。
- **2026-12-22 23:51 CST** 运行 `python -B -m pref_sdpo.m1c audit` 通过：`Verified M1c baselines: 24`（已核对 M1b 24 个 `Teacher`/`Mixed50` 基线单元、`audit_four_prod.json` 与 `01_instruction.md` 指纹，产物 `outputs/pref_sdpo_main/_m1c_decouple/audit.json`）。待确认按 M0b 先运行 `m1c submit-qual` 独立验收或显式授权直接提交 `m1c submit`。
- **2026-12-23 00:52 CST** 用户显式授予 M1b 同款例外直接 `m1c submit`。提交前排查并修复了 `resident_engine.py:503` `fixed_arm` 白名单未包含 `TeacherJSD_MixedKL`/`Mixed50JSD_TeacherKL` 的潜在阻断，同时在 `test_m1c.py` 补全 `_prepare_next_round` 参数化单测。准备重跑合规与全量 `pytest`（写入 `_m1c_decouple/pytest.log`）并提交。
- **2026-12-23 00:56 CST** 通过 `gpu_compliance` 与 `329 passed`（写入 `_m1c_decouple/pytest.log`），成功提交 M1c 24 单元（`C`/`E`）正式拆解作业 `122557`（`m1c_qwen2_hs2_m1c`，时限 `06:00:00`，0 API）。
- **2026-12-23 02:40 CST** 作业 `122557` 一次顺利跑通并 `COMPLETED`（`ExitCode 0:0`，总耗时 `01:41:21`，节点 `gpu02`）。GPU Guard 统计：`samples=1216`，覆盖率 `99.999%`，**均值利用率 `84.10%`**，**30 分钟最低滚动利用率 `75.69%`**，**30 分钟最低显存 `49,258 MiB`**，峰值显存 `59,539 MiB`，**`events: []`（0 监管告警）**。24 个新增单元训练（150 步、`loss_jsd_student==0` for `C`、`loss_kl_student==0` for `E`）、24 个 R50 与 96 个曲线评测全部 100% 通过校验（`curve_exceptions: 0`），`report.json` 已自动生成。已输出 `03_conclusion.md`，正式裁决为**情形 1（学生 JSD 绝对主导）**，批准进入 M1d 动态学生轨迹验证。
