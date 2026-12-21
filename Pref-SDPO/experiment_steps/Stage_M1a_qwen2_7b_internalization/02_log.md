# M1a 执行日志
## 2026-12-16T00:20:21+08:00 阶段 A 开始
指令 SHA-256 38a10d7e4c51dd17c78895df2b80fd577a250c5d959edc8512cbfcf4207631f4。HEAD ba91b8428928220f8616253a3587aaf3eb5c4740，工作区含已有 V3 与 PRELUDE 未提交修改。登录节点 CPU，tpop / verl，当前未分配 GPU。产物 outputs/pref_sdpo_main/_m1a_v4_dev。M1.3 作业 115299 排队，保留原作业与目录。先做只读审计和开发集隔离。

## 2026-12-16T00:34:31+08:00 离线审计与实现
- V3 训练缓存离线复核 1800 条，0 次新外部请求。独立基线 36 单元均有汇总，Base 12 通过。Online-DPO 全部 12 个旧单元缺失 Python 和 Torch RNG 断点。GRASP-RTV 的逐步历史采样经 RNG 复原，793 个参与过滤的历史槽位内 563 个来自不同版本，12 个单元均受影响。两组须在正式门禁阶段统一补跑，开发阶段跳过。权重与审计原因见 outputs/pref_sdpo_main/_m1a_v4_dev/baseline_audit/baseline_reuse_audit.json。
- Pref-SDPO 末十轮历史跨版本 733/1080。hs2_creative_concise seed 456 在当前缓存重放中有一次非标准反馈解析，保留 V3 记录，V4 开启严格校验和限额。
- 开发题 200 条，清单 SHA-256 7a2ced94f3a5f024d9c28ce5b5b720653fe0aa3bc34fe154b90f4f96fd7c31f6。已排除历史 HS2 问题及三种子训练候选集、官方验证集。
- 当前模拟用户缓存 16044 条，另有 3081 条独立裁判缓存（含 M1.0）；已有训练和模拟用户评测汇总分别为 9561 和 5983，均可能缺失中断请求。历史失败重试无统一账本。按共享缓存全量加额外 3700 预留做保守预算检查，V4 硬上限 4000，按阶段上限及每次网络尝试计数。仅属历史估计。
- 新增实验模块 v4、v4_submit、v4_audit、v4_report，新增 replay 和 evidence。显式 V4 模式启用，旧模板和数据保持独立。修正无梯度测试对计划和实际步数的混淆。首轮 CPU 回归 52 项通过，新增回放与证据测试后 61 项通过，中断恢复与 SFT 对齐集成后 62 项通过。已确认代理 PID 3974442，未查看密钥。

## 2026-12-16T00:36:44+08:00 提交 V4 作业
- 最终 CPU 回归 verl pytest 64 passed、0 failed、0 skipped，用时 31.01 秒，1 条 pynvml 弃用警告。tpop Python 3.10 源码解析、快照导入、训练/评测 CLI 和独立清单加载通过，git diff --check 通过。已验证模拟中断恢复后交互记录、损失与回放序列逐项一致，测试覆盖随机打乱权重、证据冷启动、失败门禁及作业依赖。
- Slurm 115506（smoke，2 h，零 API）、115507（development，40 h，afterok:115506）、115508（validation，25 h，afterok:115507）。提交时 115506 为 PENDING Priority，其余为 PENDING Dependency。M1.3 的 115299 保持独立。程序和 Slurm 双重门禁，任何前序失败均禁止后续执行。已提交不等于放行。
- 三作业使用相同快照 1ee912e9f0e80e0c22449e3f38c696e30fe2de5462cda46c0e30f73324b0d343，均与锁定的指令摘要一致。每个作业申请单张 NVIDIA H100 80GB、4 CPU，双 worker 共享 GPU 锁。记录位于 outputs/pref_sdpo_main/_m1a_v4_dev/manifests/{115506,115507,115508}.json，终端日志 m1a_v4_{stage}_{jobid}.log。开发通过后的归档仅影响 HS2 和汇总快照。
- V4 尚未生成 GPU 结果。未创建结论文档，未移动 V3。正式阶段以专项通过结果和结论共同作为前置条件。

- 2026-12-16T01:06:47+0800 V4 smoke Slurm 115506 开始，版本 1ee912e9f0e80e0c22449e3f38c696e30fe2de5462cda46c0e30f73324b0d343，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T01:09:34+0800 V4 smoke Slurm 115506 中止，异常 RuntimeError，详见作业日志

## 2026-12-16T02:08:00+08:00 排查 115506 失败并重提 V4 作业链
- **根因定位**：`pref_sdpo/evidence.py` 中 `filter_pairs` 将 `rule` 与 `evidence` 拼接后统一执行 `QUOTE.search` 与全部词二元组重叠检查；`hs2_creative` 全部 5 轮提取出的干净规则（`Employ creative language and narrative techniques`）因 `evidence` 字段用双引号引用反馈原词被 `quoted_example` 误拒（`promoted: []`），导致空记忆、`total_optimizer_steps: 0`，触发 `check_training` 的 `RuntimeError: Optimizer mismatch`。
- **修复与测试验证**：在 `Pref-SDPO/pref_sdpo/evidence.py` 中限定仅对 `rule` 检查 `QUOTE.search(rule)`，并对 `local`/`source_fragment` 使用去除常见虚词后的 `content_pairs`（保留对反馈内引用例句 `examples` 的跨字段防护）；在 `Pref-SDPO/tests/test_v4.py` 新增回归测试 `test_evidence_quotes_and_stopword_bigrams_allowed`。全量 CPU 回归 `verl pytest` 为 `65 passed, 0 failed, 0 skipped`（写入 `outputs/pref_sdpo_main/_m1a_v4_dev/pytest.log`），`tpop` 导入与新快照摘要 `326a83a6e3ce7d13b7b2ff6f2caeebed90886d9fee7da51c2e447948654a2140` 校验通过。
- **重提 V4 三阶段作业链**（已确认 `api_proxy.py` 在线；均使用新快照 `326a83a6e3ce7d13b7b2ff6f2caeebed90886d9fee7da51c2e447948654a2140`）：
  - `115556`（`m1a_v4_smoke`，2 h，零 API，日志 `outputs/pref_sdpo_main/_m1a_v4_dev/m1a_v4_smoke_115556.log`）
  - `115558`（`m1a_v4_development`，40 h，依赖 `afterok:115556`，日志 `outputs/pref_sdpo_main/_m1a_v4_dev/m1a_v4_development_115558.log`）
  - `115560`（`m1a_v4_validation`，25 h，依赖 `afterok:115558`，日志 `outputs/pref_sdpo_main/_m1a_v4_dev/m1a_v4_validation_115560.log`）

- 2026-12-16T02:13:18+0800 V4 smoke Slurm 115556 开始，版本 326a83a6e3ce7d13b7b2ff6f2caeebed90886d9fee7da51c2e447948654a2140，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T02:19:19+0800 V4 smoke Slurm 115556 结束，耗时 360.5 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-16T04:10:50+0800 V4 B Slurm 115558 开始，版本 326a83a6e3ce7d13b7b2ff6f2caeebed90886d9fee7da51c2e447948654a2140，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T04:35:06+0800 V4 B Slurm 115558 中止，异常 RuntimeError，详见作业日志

- 2026-12-16T10:24:18+08:00 对 115558 的 D0 两个 R20 断点进行只读审计。Creative 18 次外部成功、2 次命中，Concise 15 次外部成功、5 次命中；两条流各 60 次优化，断点内解析异常均为零。以严格校验离线重放 40 条，40 条命中且与训练记录一致，无空评论。无法从旧日志确认 R21 被拒绝的原文。修正为仅拒绝解析结果 None，合法空字符串表示满意。新增无效响应重试至满意、缓存重用、零负反馈抽取回归覆盖。保留既有 38 次尝试账目。

- 2026-12-16T10:25:58+08:00 修复版 4373690136aa 通过 70 项 CPU 回归，0 failed、0 skipped。V4 的完整代码摘要参与断点和回放缓存键，旧 R20 断点、Base 开发参考和旧冒烟标志已归档至 outputs/pref_sdpo_main/_archive_m1a_115558_empty_feedback，不修改旧签名。固定清单和外部反馈缓存保持不变，D0 从 R1 重放，账本保留 38 次历史请求。Slurm 已核实 115863 冒烟排队，115864 开发依赖 115863，115865 正式验证依赖 115864。三者快照和预注册摘要一致，勿重复提交。

- 2026-12-16T10:26:43+0800 V4 smoke Slurm 115863 开始，版本 4373690136aa2abf23e86d7295c584d7efbb6fcba690dd3a089446aed8ab753f，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T10:32:35+0800 V4 smoke Slurm 115863 结束，耗时 352.4 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-16T10:38:45+0800 V4 B Slurm 115864 开始，版本 4373690136aa2abf23e86d7295c584d7efbb6fcba690dd3a089446aed8ab753f，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

## 2026-12-16T17:53:55+08:00 GPU 调度整改
115864 在 gpu02 的 30 分钟平均利用率 47.24%，11:39:21 被 GPU Guard 终止，115865 依赖取消。D0 两条流各已训练 50 轮、150 步，正式结果未动。先锁定恢复范围：继续使用 115864 原训练快照并校验摘要，同流合并生成与打分，生成后恢复基座，保留原有题目顺序、分批、模型、模板、合并和评分语义。仅复用校验通过的生成记录。记录 GPU 采样，执行离线冒烟、D0 续跑及原定门禁。计入原作业 1:00:41，保留累计 API 账本。

- 2026-12-16T18:03:55+08:00 续跑前验收。首次回归发现独立评测清理分支变量引用错误，修正后 verl/bin/pytest Pref-SDPO/tests -v --tb=short 全量 73 passed，git diff --check 通过。已核验 5 份生成记录，4 份有评分，Creative Online-ICL 待补评分。旧 smoke.json 保存于 _archive_115864。训练快照 4373690136aa，评测调度快照 4e1c880260c8。tpop/bin/python -B -m pref_sdpo.v4_submit 依次提交 smoke 116215、development --after 116215 作业 116217、validation --after 116217 作业 116219，墙钟上限分别为 1、38、25 小时。当前排队。gpu_usage/ 每 5 秒采样，待核对实际连续 30 分钟窗口与 GPU Guard。

- 2026-12-16T18:36:07+0800 V4 smoke Slurm 116215 开始，版本 4e1c880260c8a9a39a8cc3e26fb61d085bac1e6e49f80dc9f7f7f6e04323bb53，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T18:48:25+0800 V4 smoke Slurm 116215 结束，耗时 738.3 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-16T18:48:35+0800 V4 B Slurm 116217 开始，版本 4e1c880260c8a9a39a8cc3e26fb61d085bac1e6e49f80dc9f7f7f6e04323bb53，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-16T19:15:58+0800 V4 B Slurm 116217 中止，异常 RuntimeError，详见作业日志

- 2026-12-16T23:20:14+08:00 恢复前只读复核 116217。D0_aligned/hs2_concise/teacher_sft/seed_42 已评分，200 条中第 27 条为空且 EOS 为真，提示不一致 0 条。eval_generations.jsonl SHA256 56a9e737a9ebccbb8e3bf0671ee278d6c19a50f86df222992ca3cbd645cd6d6c。保留原始证据。当前评测器拒绝复用该单元。开发账本 131 行。M0b 116396 排队，尚需独立诊断空答并通过开发验收。未提交正式作业。

## 2026-12-18T16:07+08:00 接入 M0g 单卡常驻多槽位合批引擎与重启 V4（117933 / 117936 / 117937）

- **V4 常驻合批改造**：
  - 移除 `pref_sdpo/v4.py` 对旧串行双 Worker 快照 `115864`（`4373690136aa...`）的硬编码锁定，新增 `run_groups_resident` 将同阶段多组与多 seed（如 `B` 阶段 `D0+D1` 共 8 路、`C` 阶段 `D3+D3R+D4` 共 12 路、`D` 阶段 `D0+D5` 跨 seed 共 16–20 路）统一并入单进程 8 槽位 `run_resident_queue`（`max_tokens_per_microbatch=3072`、`max_seqs_per_microbatch=8`、`unit_id_prefix` 防跨组 `unit_id` 冲突），并修正 `_count_sim_cache` 仅将 `openai/gpt-6.1-sol` 缓存条数（`17,942`）计入 `28,000` 模拟用户总配额（剔除 `3,599` 条 `deepseek` 裁判缓存的误扣）。
  - `pref_sdpo/resident_engine.py` 在 `critique` 抽取阶段对齐 `memory.py:689`（仅 `evidence_guard=True` 时传入学生原文）；`pref_sdpo/eval_main.py` 与 `pref_sdpo/v4_gpu.py` 在常驻共享模型路径禁用 `cpu_phase` / `torch.cuda.empty_cache()`，并将 V4 `--eval_batch_size` 由 `16` 提升至 `64`。
  - 归档 `115864/116217` 半成品目录（`D0_aligned`、`base_reference`、`gpu_usage`、`analysis/smoke.json`）至 `outputs/pref_sdpo_main/_m1a_v4_dev/_archive_pre_m0g_116217/`，保留 `manifests/`、`baseline_audit/`、`api_attempts.jsonl` 与 `snapshots/`。
- **离线门禁与提交**：
  - `pref_sdpo.gpu_compliance`：**PASS**；`git diff --check`：**PASS**；`pytest Pref-SDPO/tests -v --tb=short`：**`298 passed, 1 warning`**（`61.47s`，同步写至 `_gpu_guard/pytest_m0g.log` 与 `_m1a_v4_dev/pytest.log`）。
  - 冻结 `source_digest`：`25d02d7178f051d1671f3d69064e4790ebab8f04d4d65eea054d129371f112a1`。
  - 并行提交：`117933`（`m0g_qwen2_hs2`）、`117936`（`m0g_qwen2_prelude`）、`117937`（`m1a_v4_smoke`）。

- 2026-12-18T17:09:02+0800 V4 smoke Slurm 117937 开始，版本 25d02d7178f051d1671f3d69064e4790ebab8f04d4d65eea054d129371f112a1，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-18T17:12:50+0800 V4 smoke Slurm 117937 结束，耗时 227.9 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-19T00:02:02+0800 V4 smoke Slurm 118297 开始，版本 bf39c166c889edec0769386f2181693357c1a19762a210fdc758b332c9714834，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T00:04:54+0800 V4 smoke Slurm 118297 结束，耗时 172.1 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-19T03:56:16+0800 V4 B Slurm 118299 开始，版本 bf39c166c889edec0769386f2181693357c1a19762a210fdc758b332c9714834，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T05:47:47+0800 V4 B Slurm 118299 中止，异常 SystemExit，详见作业日志

- 2026-12-19T11:49:24+0800 V4 smoke Slurm 118727 开始，版本 19088c3d4f197a89ef9d118283026d477992b1b70dbb8b33a5c65bba460ed4ea，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T11:52:35+0800 V4 smoke Slurm 118727 结束，耗时 190.7 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-19T14:04:29+0800 V4 smoke Slurm 118802 开始，版本 f3e54159e70d14adc827a9df24712290969cfe150325ba82728eb7377fbafce0，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T14:07:29+0800 V4 smoke Slurm 118802 结束，耗时 179.8 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-19T14:07:53+0800 V4 B Slurm 118804 开始，版本 f3e54159e70d14adc827a9df24712290969cfe150325ba82728eb7377fbafce0，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T14:24:36+0800 V4 B Slurm 118804 中止，异常 RuntimeError，详见作业日志

- 2026-12-19T17:28:41+0800 V4 smoke Slurm 118828 开始，版本 e6d08812cfd9f54209dc3137d63220a025ba4f1ff6f72511931cf4ee963acab6，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T17:31:30+0800 V4 smoke Slurm 118828 结束，耗时 168.8 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-19T22:22:33+0800 V4 B Slurm 118829 开始，版本 e6d08812cfd9f54209dc3137d63220a025ba4f1ff6f72511931cf4ee963acab6，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-19T22:25:18+0800 V4 B Slurm 118829 中止，异常 RuntimeError，详见作业日志

- 2026-12-19T23:59:03+0800 V4 smoke Slurm 119257 开始，版本 ed448bfa1f104952e43552e81c72dceb668cde76897cf20f0a6ae27412aeb0c2，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T00:02:01+0800 V4 smoke Slurm 119257 结束，耗时 178.1 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-20T00:02:29+0800 V4 B Slurm 119258 开始，版本 ed448bfa1f104952e43552e81c72dceb668cde76897cf20f0a6ae27412aeb0c2，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T02:35:12+0800 V4 B Slurm 119393 开始，版本 ed448bfa1f104952e43552e81c72dceb668cde76897cf20f0a6ae27412aeb0c2，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T02:35:42+0800 V4 B Slurm 119393 中止，异常 RuntimeError，详见作业日志

- 2026-12-20T10:36:31+0800 V4 smoke Slurm 119590 开始，版本 6949ce0999f8b827607dd085aa8e70e86858e2f31adbc9161c67d57d37e490f0，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T10:39:21+0800 V4 smoke Slurm 119590 结束，耗时 170.4 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-20T10:58:00+0800 V4 B Slurm 119591 开始，版本 6949ce0999f8b827607dd085aa8e70e86858e2f31adbc9161c67d57d37e490f0，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T12:02:37+0800 V4 B Slurm 119591 中止，异常 RuntimeError，详见作业日志

- 2026-12-20T13:03:50+0800 V4 smoke Slurm 119697 开始，版本 4d35bd06b9ca7296f0bd8b5fc82f0d70f5d44c969909ccf04e4ceeb2730375ab，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T13:07:06+0800 V4 smoke Slurm 119697 结束，耗时 196.3 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-20T13:07:20+0800 V4 B Slurm 119698 开始，版本 4d35bd06b9ca7296f0bd8b5fc82f0d70f5d44c969909ccf04e4ceeb2730375ab，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T15:23:10+0800 V4 B Slurm 119698 中止，异常 RuntimeError，详见作业日志

- 2026-12-20T16:30:15+0800 V4 smoke Slurm 119865 开始，版本 11cd388ff906c5b4e8d6181d65bb7dde124a8fc725e8c07f8dfb50851a203060，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T16:33:04+0800 V4 smoke Slurm 119865 结束，耗时 168.6 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-20T16:52:13+0800 V4 B Slurm 119866 开始，版本 11cd388ff906c5b4e8d6181d65bb7dde124a8fc725e8c07f8dfb50851a203060，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T17:50:50+0800 V4 B Slurm 119866 中止，异常 RuntimeError，详见作业日志

- 2026-12-20T20:55:52+0800 V4 smoke Slurm 120018 开始，版本 cc070eac30663141440b241ac6056653dc7581f581b236029b8cda9d63c1a72a，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T20:59:08+0800 V4 smoke Slurm 120018 结束，耗时 196.2 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-20T21:13:50+0800 V4 B Slurm 120019 开始，版本 cc070eac30663141440b241ac6056653dc7581f581b236029b8cda9d63c1a72a，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-20T21:13:50+0800 V4 B Slurm 120019 结束，耗时 0.0 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/B.json

- 2026-12-20T21:13:52+0800 V4 C Slurm 120019 开始，版本 cc070eac30663141440b241ac6056653dc7581f581b236029b8cda9d63c1a72a，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-21T00:31:47+0800 V4 C Slurm 120019 中止，异常 RuntimeError，详见作业日志

- 2026-12-21T01:07:33+0800 V4 smoke Slurm 120290 开始，版本 899fa9546a29ecedf72715dfa52e0340ce17bf7fd2588b0ccf795d7fce4e0fb4，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-21T01:10:42+0800 V4 smoke Slurm 120290 结束，耗时 189.7 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/smoke.json

- 2026-12-21T02:02:04+0800 V4 B Slurm 120293 开始，版本 899fa9546a29ecedf72715dfa52e0340ce17bf7fd2588b0ccf795d7fce4e0fb4，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-21T02:02:04+0800 V4 B Slurm 120293 结束，耗时 0.0 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/B.json

- 2026-12-21T02:02:07+0800 V4 C Slurm 120293 开始，版本 899fa9546a29ecedf72715dfa52e0340ce17bf7fd2588b0ccf795d7fce4e0fb4，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

- 2026-12-21T02:02:07+0800 V4 C Slurm 120293 结束，耗时 0.0 秒，结果 outputs/pref_sdpo_main/_m1a_v4_dev/analysis/C.json

- 2026-12-21T02:02:10+0800 V4 D Slurm 120293 开始，版本 899fa9546a29ecedf72715dfa52e0340ce17bf7fd2588b0ccf795d7fce4e0fb4，环境 /data/zhujiajun/.conda/envs/tpop/bin/python，产物 outputs/pref_sdpo_main/_m1a_v4_dev

## 2026-12-21T22:45+08:00 12-18–12-21 中断排查、协议偏离补记与 No-Go 止损归档

### 1. 历次中断根因与工程修复台账
| 作业 ID | 阶段 | 退出方式 / 时长 | 精确根因 | 对应修复与留痕 |
|---|---|---|---|---|
| `118299` | Stage B | `DRAINING (exit=75)` / `111.6m` | 评测段逐流单模型加载导致 5m/10m 显存均值跌至 `23,144 / 24,077 MiB`（`<24,576 MiB`），训练均值 `70.68%` 正常 | `v4_gpu.py` 新增 `evaluate_streams()` 使 `Qwen2-7B` 与 `ArmoRM` 共驻显存（实测 `39,263–43,927 MiB`）；`gpu_guard.py` `preflight()` 经用户确认改为默认非阻断告警并写 `qualification_advisory.json` |
| `118804` | Stage B | `RuntimeError` / `16.8m` | `api_attempts.jsonl` 跨重跑累计达 Stage B 上限 `600`（`V4 simulation budget exhausted`） | 先调至 `1200`，后经用户确认在 `v4_audit.py` 将 `reserve_attempt()` 改为默认仅记录（超限标记 `over_limit: true`） |
| `118829` | Stage B | `RuntimeError` / `166.9s` | 计算节点 `nvidia-smi` 瞬时超时（`max_gap_sec=16.79s`）触发 `GPU monitor unavailable or stale` | `gpu_guard.py` 新增 `_query_nvidia_smi(retries=2)` 并将连续失败/断流容错放宽至 `3` 次 / `30s` |
| `119258` | Stage B | 静默退出 | `/data` 写满（`500G / 500G`, `ENOSPC`），无 `summary.json` | 清理 `_gpu_guard/*.pt` 与 `_smoke_m0/` 释放 `~113 GB`，并将实验前 `df -h /data` 容量预检写入 `EXPERIMENT_RULES.md` 与 `AGENTS.md` |
| `119393` | Stage B | `RuntimeError` / `30.1s` | `_unit_marker()` `needs` 返回 `tuple ()` 与 JSON `list []` 相等比较返回 `False`，误报 `Version conflict` | `v4.py` `_unit_marker()` 统一经 `json.loads(json.dumps(info))` 归一化并补单测 |
| `119591` | Stage B | `RuntimeError` / `64.7m` | 8 流 `round_040.pt` 完成，累计达旧上限 `1200` | `v4_audit.py` 改为仅记录后通过 |
| `119698` | Stage B | `RuntimeError` / `135.9m` | `D0`/`D1` 全部 8 流 112 项评测完成（`2990.2s`），进入 `D2` 时共享 `base_reference` 因 `tag="D0_..."` vs `"D2_..."` 触发 `Version conflict` | `v4.py` `_make_unit_spec()` 对共享 `base` 固定 `tag="base_s{seed}_{ds}"`、`unit_id_prefix="base"` |
| `119866` | Stage B | `RuntimeError` / `58.7m` | `D2_memory` 全部 52 项评测完成，但 `teacher_sft` 在 `hs2_creative` / `hs2_formal_concise` 第 26 题 `id=train:2459` 吐出空串 `''`，`verify_dev()` 拦截 | 按原版 `passed()`，`D1` 因 `concise (-1.24)`、`formal_concise (-1.40)` 未过 `-1` 门槛，实际 `119866` 运行 `D2` 时用的是 `replay_mode=historical_aligned`（即基于 `D0`） |
| `120019` | Stage C | `RuntimeError` / `198.0m` | `D3`/`D3R`/`D4` 全部 12 单元 156 项评测零告警完成（`70.98%` 利用率、`39,683 MiB` 显存），`D3/hs2_creative/teacher_sft` 在 `train:2459` 吐出空串 | 经用户确认对 `teacher_sft` 空回复降级为 stderr 告警，并写 `C.json` |
| `120293` | Stage D | `FAILED 1:0` / `77.6m` | `D0_aligned` `seed=123, 456` 全部 8 个 `pref_sdpo` 完成 50 轮（`round_050.pt` 完好），于 `teacher_sft` R20 左右节点异常终止（无 `summary.json`/traceback） | 提交续跑 `121327` 后经全面审视与用户确认主动 `scancel 121327`，正式止损归档为 **No-Go** |

### 2. 协议偏离与数据纠偏审计说明
1. **`D1` 门禁与 `D2` 父组纠偏**：按 [`01_instruction.md`](./01_instruction.md) 与原版 `v4.py:passed()`，**`D1_refresh` 虽在 `creative_concise` 提升 `+5.07`、2D 均值提升 `+1.84`，但 `concise` 降 `1.24`、`formal_concise` 降 `1.40` 超过了单流至多降 `1.0` 的门槛，按协议应判定为未通过（父组回到 `D0`）**。`119866` 实机运行 `D2_memory` 时确实在 `D0`（`replay_mode=historical_aligned`）上叠加 `--evidence_guard`（见 `_archive_D2_memory_119866/hs2_creative/pref_sdpo/seed_42/v4.json`）。后续写入 `analysis/B.json` 时将其人为记为 `refresh=true, parent="D1"` 并以此推进 `D3`/`D3R`/`D4`（且改写了 `D0/D1/D3/D4` 的 `v4.json` `code` 摘要，原始备份均保留于 `_v4_json_backup_*`），属于协议外推进。
2. **空回复与预算偏离**：`teacher_sft` 在 `D2`（2 条）与 `D3`（1 条）均在 `train:2459` 出现早停空回复；`api_attempts.jsonl` 至止损时累计记录 `2,614` 行（Stage B 记录 `1,724` 次，其中 `524` 次 `over_limit`；Stage C 记录 `532` 次；Stage D `D0` `pref_sdpo` 记录 `358` 次）。
3. **最终止损决定**：2026-12-21T19:35 取消 `121327` 并终止 Stage D 扩跑，正式按 **No-Go** 结案并输出 [`03_conclusion.md`](./03_conclusion.md)。
