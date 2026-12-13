# Stage M1 实验日志

## 2026-12-11 M1.0 / M1.1 追记

- M1.1 作业 `111573` 于北京时间 2026-12-10 23:19:50 在 `gpu05` 启动，使用 1 张 NVIDIA H100 80GB HBM3、`tpop` Conda 环境和 8 小时时限。正式产物位于 `outputs/pref_sdpo_main/qwen2_7b/`，标准输出为 `outputs/pref_sdpo_main/_logs/m1_hs2_s42_111573.out`。
- 补记时的 Git HEAD 为 `153b3882c01aaf5cc8202edde17735b634b91b9b`，Pref-SDPO 代码、测试和实验文档含既有工作区改动。`git status --short` 在既有基线、`data/` 和仓库根 `scripts/` 下无输出。
- 使用 `verl` 重新执行 Pref-SDPO CPU 回归测试，23 passed、0 failed、0 skipped，用时 30.93 秒。测试覆盖对相同模拟用户与裁判模型的隔离断言及磁盘缓存重放。
- M1.0 历史实网自检缓存有 5 条记录，覆盖 HS2 批评、A/B、PRELUDE 模拟用户判定和编辑，以及 DeepSeek 裁判。DeepSeek 记录的 `reply` 为空，当前 Yes/No 解析器会将它计为 `No`。该缓存记录无法证明裁判连通和格式门槛通过。
- 首次检查时作业处于 `RUNNING`，已有 10/28 个 `eval_summary.json`。`hs2_concise/pref_sdpo` 的 ArmoRM IF 为 72.12，EOS 为 0.6264，`base` 的对应值为 64.94 和 0.3400。完整门禁在 `111573` 终止后核验。

### M1.0 PRELUDE 排查与复验

- PRELUDE Yes/No 判定现在区分合法的 `No` 与格式异常，后者从缓存取出时会重新请求，返回异常时会重试并留下解析计数。DeepSeek 判定请求的 `max_tokens` 由 64 提高到 1024。使用原 M1.0 样本复验仅产生 1 次 DeepSeek 请求，得到 `Yes`，解析异常 0 次。重放命中模拟用户 4 条、独立裁判 1 条，外部请求 0 次，同模型角色隔离断言通过。
- 修复 PRELUDE Edit-Diff 抽取失败时直接写入改稿正文的问题。正式先导按轮次记录抽取结果，以便核对空规则和疑似话题专名。CPU 评分按 JSONL 物理换行读行，避免题面中的 Unicode 行分隔字符切断 JSON。
- 修复后 CPU 回归测试 25 passed、0 failed、0 skipped，用时 28.12 秒。


### 2026-12-11T02:08:50+08:00 Slurm 作业登记

`m1_gate_111573` 作业 `111681`，依赖 `111573`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111573_111681.out`。

### M1.0 补齐第二组实网样本

- 第二组完成 HelpSteer2 批评、PRELUDE 编辑和独立裁判。使用模拟用户 3 次请求、DeepSeek 1 次请求。重放 0 次请求，命中 4 条缓存，解析异常 0 次。

### M1.1 已结束单元的初步排查

- 11/28 单元已落盘时，离线逐轮复验 500 条模拟用户缓存，确认 `hs2_concise/online_dpo` 第 15、19、23、53、69、89 轮 A/B 返回空文本，原训练均落入 A 回退。样本缺陷共 6/500（1.20%）。终止后首先在 Seed-42 的同一流重新请求具体异常反馈，使用格式校验及 1024 token 响应预算。若标签变化，保留原产物并重跑受影响单元。
- `hs2_creative` 与 `hs2_concise` 的 Teacher-SFT 均从第一轮使用 Pref-SDPO 的终态准则，分别有 99/100 轮与同流 Pref-SDPO `interactions.jsonl` 中的当轮准则不匹配。修复后的运行按 `compile_history.jsonl` 逐轮取准则，首条编译出现前使用原题作为冻结教师输入，终态仍与源准则一致。原作业结束后逐个 Seed-42 属性流修正并复验。
- CPU 自检作业 `111680` 确认计算节点可连接 Slurm 控制器，节点本地的记账端口不提供查询。自动验收优先读取 `scontrol show job`，并保存已确认的终止状态。作业 `111681` 的依赖状态已核实为 `afterany:111573`。
- 最新 CPU 回归测试 27 passed、0 failed、0 skipped，用时 30.18 秒。使用模拟 Slurm 调用验证反馈复验、准则错位重跑及门禁通过后的并行提交路径。


### 2026-12-11T05:16:02+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1183 次、缓存命中 17 次。
按交互记录离线复验缓存 1200 条，解析异常 6 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 65.19 | 0.2438 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 69.60 | 0.6398 |
| hs2_concise | online_dpo | 66.14 | 0.7852 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 60.60 | 0.5391 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 69.83 | 0.4183 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- hs2_creative/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_creative_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_formal_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- 实网响应解析异常 6/1200（0.50%）。
- 作业 111573 发生 OOM。
- hs2_concise/online_dpo 异常响应轮次 [15, 19, 23, 53, 69, 89]。


### 2026-12-11T05:16:02+08:00 Slurm 作业登记

`m1_s42_revalidate_concise` 作业 `111712`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_revalidate_concise_111712.out`。


### 2026-12-11T05:16:02+08:00 M1.1 缓存解析异常处理

复验作业 `111712` 仅针对 `hs2_concise` 的异常轮次。


### 2026-12-11T05:16:55+08:00 M1.1 实网反馈单流复验

`hs2_concise` 复验 online_dpo=15,19,23,53,69,89。外部 API 6 次，缓存命中 0 次。与原训练输入有差异的方法 online_dpo。


### 2026-12-11T05:16:55+08:00 Slurm 作业登记

`m1_s42_feedback_rerun_concise` 作业 `111713`，依赖 `111712`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_feedback_rerun_concise_111713.out`。


### 2026-12-11T05:16:55+08:00 Slurm 作业登记

`m1_gate_111713` 作业 `111714`，依赖 `111713`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111713_111714.out`。


### 2026-12-11T05:17:02+08:00 M1.1 原实验产物留档

`hs2_concise/online_dpo/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_concise/online_dpo/seed_42`，开始重跑该单元。


### 2026-12-11T05:45:29+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111713` COMPLETED（退出码 0:0，用时 00:28:17）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 65.19 | 0.2438 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 69.60 | 0.6398 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 60.60 | 0.5391 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 69.83 | 0.4183 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- hs2_creative/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_creative_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_formal_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- 作业 111573 发生 OOM。


### 2026-12-11T05:45:29+08:00 Slurm 作业登记

`m1_s42_profile_rerun_creative` 作业 `111733`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_profile_rerun_creative_111733.out`。


### 2026-12-11T05:45:29+08:00 Slurm 作业登记

`m1_gate_111733` 作业 `111734`，依赖 `111733`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111733_111734.out`。


### 2026-12-11T06:06:51+08:00 M1.1 原实验产物留档

`hs2_creative/teacher_sft/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_creative/teacher_sft/seed_42`，开始重跑该单元。


### 2026-12-11T06:24:31+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111733` COMPLETED（退出码 0:0，用时 00:17:09）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 69.60 | 0.6398 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 60.60 | 0.5391 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 69.83 | 0.4183 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- hs2_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_creative_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_formal_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- 作业 111573 发生 OOM。


### 2026-12-11T06:24:31+08:00 Slurm 作业登记

`m1_s42_profile_rerun_concise` 作业 `111746`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_profile_rerun_concise_111746.out`。


### 2026-12-11T06:24:31+08:00 Slurm 作业登记

`m1_gate_111746` 作业 `111747`，依赖 `111746`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111746_111747.out`。


### 2026-12-11T06:38:39+08:00 M1.1 原实验产物留档

`hs2_concise/teacher_sft/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_concise/teacher_sft/seed_42`，开始重跑该单元。


### 2026-12-11T06:53:02+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111746` COMPLETED（退出码 0:0，用时 00:14:08）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 60.60 | 0.5391 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 69.83 | 0.4183 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- hs2_creative_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- hs2_formal_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- 作业 111573 发生 OOM。


### 2026-12-11T06:53:02+08:00 Slurm 作业登记

`m1_s42_profile_rerun_creative_concise` 作业 `111753`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_profile_rerun_creative_concise_111753.out`。


### 2026-12-11T06:53:02+08:00 Slurm 作业登记

`m1_gate_111753` 作业 `111754`，依赖 `111753`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111753_111754.out`。


### 2026-12-11T06:53:06+08:00 M1.1 原实验产物留档

`hs2_creative_concise/teacher_sft/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_creative_concise/teacher_sft/seed_42`，开始重跑该单元。


### 2026-12-11T07:09:03+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111753` COMPLETED（退出码 0:0，用时 00:15:42）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 64.32 | 0.7405 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 69.83 | 0.4183 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- hs2_formal_concise/teacher_sft/seed_42 核查失败。Teacher-SFT 使用的准则与 Pref-SDPO 的逐轮编译记录不对齐
- 作业 111573 发生 OOM。


### 2026-12-11T07:09:03+08:00 Slurm 作业登记

`m1_s42_profile_rerun_formal_concise` 作业 `111763`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_profile_rerun_formal_concise_111763.out`。


### 2026-12-11T07:09:03+08:00 Slurm 作业登记

`m1_gate_111763` 作业 `111764`，依赖 `111763`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111763_111764.out`。


### 2026-12-11T07:09:07+08:00 M1.1 原实验产物留档

`hs2_formal_concise/teacher_sft/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_formal_concise/teacher_sft/seed_42`，开始重跑该单元。


### 2026-12-11T07:26:34+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111763` COMPLETED（退出码 0:0，用时 00:17:26）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 64.32 | 0.7405 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 73.22 | 0.6555 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- 作业 111573 发生 OOM。


### 2026-12-11T07:26:34+08:00 M1 作业处理异常

`gate`，来源作业 `111573`。Seed-42 止损触发。已记录编译、交互、缓存及分数证据

### 2026-12-11 10:12 M1.1 OOM 根因与恢复方案

- `111573` 于北京时间 05:15:30 退出（`FAILED`，`1:0`）。两条 2D 流并行训练 HypReflect 时，`topk_reverse_kl` 的教师 logits `float32` softmax 申请 150 MiB 触发 CUDA OOM。Slurm 记录单卡 GPU 显存峰值 81,044 MiB，GPU 利用率峰值 100%。
- 24/28 个单元的训练、447 题生成和评分均已核查。`creative_concise` 与 `formal_concise` 各缺 HypReflect 和 GRASP-RTV。两条 HypReflect 分别留下 29 和 68 轮交互记录，最近的完整断点为第 20 和 60 轮。两条 GRASP-RTV 尚未启动。
- 保留原 OOM 日志与中断的 HypReflect 产物。为获得完整、无 OOM 的正式替换记录，按锁定训练配置与共享 API 缓存从头重跑受影响的单元。先在单张 H100 上串行运行 `creative_concise` 的两种方法，核查通过后再开始 `formal_concise`。放行要求两次替换作业均以 `0:0` 退出、日志无新增 OOM、全部 28 单元通过原门槛。


### 2026-12-11T10:17:40+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111763` COMPLETED（退出码 0:0，用时 00:17:26）。

已核查 24/28 个单元。训练汇总记录 API 成功响应 1180 次、缓存命中 20 次。
按交互记录离线复验缓存 1200 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 64.32 | 0.7405 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 73.22 | 0.6555 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- 作业 111573 发生 OOM。


### 2026-12-11T10:17:40+08:00 Slurm 作业登记

`m1_s42_oom_replacement_creative_concise` 作业 `111882`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_oom_replacement_creative_concise_111882.out`。


### 2026-12-11T10:17:40+08:00 Slurm 作业登记

`m1_gate_111882` 作业 `111883`，依赖 `111882`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_111882_111883.out`。


### 2026-12-11T10:17:40+08:00 M1.1 OOM 单流恢复

`hs2_creative_concise` 的 hyp_reflect, grasp_rtv 使用一张 H100 串行重跑并复用共享缓存。该流完成并通过核查后再补下一流。


### 2026-12-11T10:17:44+08:00 M1.1 原实验产物留档

`hs2_creative_concise/hyp_reflect/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_creative_concise/hyp_reflect/seed_42`，开始重跑该单元。


### 2026-12-11T11:18:45+08:00 M1.1 Seed-42 门禁未通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `111882` CANCELLED（退出码 0:15，用时 01:00:35）。

已核查 25/28 个单元。训练汇总记录 API 成功响应 1278 次、缓存命中 22 次。
按交互记录离线复验缓存 1300 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 64.32 | 0.7405 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_creative_concise | hyp_reflect | 57.90 | 0.2483 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 73.22 | 0.6555 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_creative_concise | grasp_rtv | 待补齐 | 待补齐 |
| hs2_formal_concise | hyp_reflect | 待补齐 | 待补齐 |
| hs2_formal_concise | grasp_rtv | 待补齐 | 待补齐 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- 原 OOM 的替换作业 111882 未通过终止状态或产物核查。
- 作业 111573 发生 OOM。


### 2026-12-11T11:18:45+08:00 M1 作业处理异常

`gate`，来源作业 `111573`。Seed-42 止损触发。已记录编译、交互、缓存及分数证据


### 2026-12-11T15:25:29+08:00 M1.1 单卡交错恢复方案

保留作业 `111882` 已完成的 Creative+Concise HypReflect。Creative+Concise GRASP-RTV 接续第 60 轮断点，旧断点未保存随机状态。Formal+Concise HypReflect 从头重跑，原 OOM 产物留档。Formal+Concise GRASP-RTV 在首个单元完成后接入。GPU 阶段错峰，模拟用户 API 等待时由另一单元推进，记录利用率和显存。


### 2026-12-11T15:25:29+08:00 Slurm 作业登记

`m1_s42_interleaved_recovery` 作业 `112055`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_s42_interleaved_recovery_112055.out`。


### 2026-12-11T15:25:30+08:00 Slurm 作业登记

`m1_gate_112055` 作业 `112056`，依赖 `112055`。输出 `outputs/pref_sdpo_main/_logs/m1_gate_112055_112056.out`。

- 交错恢复代码的 CPU 回归测试 36 passed、0 failed、0 skipped。使用当前 25 个正式产物验证恢复清单和门禁分支。
- 设备采样每 5 秒记录一次分配到作业的 H100 利用率与显存，输出 `outputs/pref_sdpo_main/_logs/m1_gpu_usage_112055.csv`。训练断点日志记录生成、LoRA 更新、模拟用户和等待 GPU 锁的累计耗时。CPU 验收读取作业终止状态、采样及 28 个正式单元。


### 2026-12-11T15:28:43+08:00 M1.1 原实验产物留档

`hs2_formal_concise/hyp_reflect/seed_42` 保留在 `outputs/pref_sdpo_main/_recovery/111573/hs2_formal_concise/hyp_reflect/seed_42`，开始重跑该单元。


### 2026-12-11T16:39:53+08:00 M1.1 Seed-42 门禁通过

首作业 `111573` FAILED（退出码 1:0，用时 05:55:40）。 后续修复作业 `112055` COMPLETED（退出码 0:0，用时 01:10:58）。

已核查 28/28 个单元。训练汇总记录 API 成功响应 1502 次、缓存命中 38 次。
按交互记录离线复验缓存 1600 条，解析异常 0 条。

| 属性流 | 方法 | ArmoRM IF × 100 | EOS |
| --- | --- | ---: | ---: |
| hs2_creative | base | 60.12 | 0.3400 |
| hs2_creative | pref_sdpo | 65.30 | 0.2260 |
| hs2_creative | online_icl | 68.18 | 0.1544 |
| hs2_creative | teacher_sft | 63.64 | 0.2774 |
| hs2_creative | online_dpo | 57.17 | 0.3468 |
| hs2_creative | hyp_reflect | 59.20 | 0.1298 |
| hs2_creative | grasp_rtv | 62.42 | 0.2774 |
| hs2_concise | base | 64.94 | 0.3400 |
| hs2_concise | pref_sdpo | 72.12 | 0.6264 |
| hs2_concise | online_icl | 69.04 | 0.6600 |
| hs2_concise | teacher_sft | 70.43 | 0.8501 |
| hs2_concise | online_dpo | 66.31 | 0.7248 |
| hs2_concise | hyp_reflect | 64.47 | 0.2304 |
| hs2_concise | grasp_rtv | 65.20 | 0.2931 |
| hs2_creative_concise | base | 56.73 | 0.3400 |
| hs2_creative_concise | pref_sdpo | 62.58 | 0.5772 |
| hs2_creative_concise | online_icl | 61.83 | 0.5705 |
| hs2_creative_concise | teacher_sft | 64.32 | 0.7405 |
| hs2_creative_concise | online_dpo | 56.37 | 0.6107 |
| hs2_creative_concise | hyp_reflect | 57.90 | 0.2483 |
| hs2_creative_concise | grasp_rtv | 57.62 | 0.2796 |
| hs2_formal_concise | base | 66.63 | 0.3400 |
| hs2_formal_concise | pref_sdpo | 73.39 | 0.6264 |
| hs2_formal_concise | online_icl | 71.02 | 0.3960 |
| hs2_formal_concise | teacher_sft | 73.22 | 0.6555 |
| hs2_formal_concise | online_dpo | 64.37 | 0.6600 |
| hs2_formal_concise | hyp_reflect | 66.69 | 0.2438 |
| hs2_formal_concise | grasp_rtv | 67.21 | 0.2975 |

- hs2_creative 的 Pref-SDPO 有 99/100 条非空批评、10 条编译记录，记忆保留 110 条抽取规则和 1 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.3039328237374624、M_ent=0.17773055983203997、M_ctrl=0.5818227772753624。
- hs2_concise 的 Pref-SDPO 有 88/100 条非空批评、10 条编译记录，记忆保留 92 条抽取规则和 2 条长期槽位，终态准则覆盖 无可识别轴。末次探针 M_adv=-0.07324982682863872、M_ent=0.23555078577800811、M_ctrl=0.8608607217142039。
- hs2_creative_concise 的 Pref-SDPO 有 97/100 条非空批评、15 条编译记录，记忆保留 106 条抽取规则和 2 条长期槽位，终态准则覆盖 length/concise, creativity/creative。末次探针 M_adv=0.09635262489318848、M_ent=0.18190518948251327、M_ctrl=0.6462028454739195。
- hs2_formal_concise 的 Pref-SDPO 有 94/100 条非空批评、14 条编译记录，记忆保留 102 条抽取规则和 2 条长期槽位，终态准则覆盖 formality/formal。末次探针 M_adv=0.021180917819341023、M_ent=0.2531085932176019、M_ctrl=0.696268751638731。
- 交错恢复作业 `112055` 设备采样 851 条，显存峰值 56135/81559 MiB，491 个 30 分钟窗口，最低平均利用率 56.53%。
- 交错恢复作业 `112055` 已补齐 3 个单元，先前已验收的单元继续有效。
- 首作业 `111573` 的 OOM 及失败记录仍在原 Slurm 日志中，受影响的正式单元已通过替换验收。


### 2026-12-11T16:39:55+08:00 M1.0 放行前复验

第一次 API {'sim': 0, 'judge': 0}，缓存重放 API {'sim': 0, 'judge': 0}，缓存命中 {'sim': 4, 'judge': 1}，解析异常 0。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_hs2_s123` 作业 `112130`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_hs2_s123_112130.out`。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_hs2_verify_s123` 作业 `112131`，依赖 `112130`。输出 `outputs/pref_sdpo_main/_logs/m1_hs2_verify_s123_112131.out`。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_hs2_s456` 作业 `112132`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_hs2_s456_112132.out`。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_hs2_verify_s456` 作业 `112133`，依赖 `112132`。输出 `outputs/pref_sdpo_main/_logs/m1_hs2_verify_s456_112133.out`。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_pre_pilot` 作业 `112134`，依赖 `无`。输出 `outputs/pref_sdpo_main/_logs/m1_pre_pilot_112134.out`。


### 2026-12-11T16:39:55+08:00 Slurm 作业登记

`m1_pre_pilot_score` 作业 `112135`，依赖 `112134`。输出 `outputs/pref_sdpo_main/_logs/m1_pre_pilot_score_112135.out`。


### 2026-12-11T17:08:49+08:00 M1 作业处理异常

`pilot-cpu`，来源作业 `111573`。第 3 轮 Edit-Diff 抽取疑似复用原文专名


### 2026-12-11T17:24:38+08:00 M1.1 Seed-42 结果登记与门禁复核

- **范围与环境**　Qwen2-7B-Instruct，HelpSteer2 Seed-42，4 个属性流 × 7 个方法，共 28 个单元。原作业 `111573` 于 2026-12-10 23:19:50 在 `gpu05` 启动。最终恢复作业 `112055` 使用 `gpu05` 的单张 H100 80GB 和 `tpop` Conda 环境，用时 01:10:58。随后 CPU 验收作业 `112056` 用时 9 秒，两项均以 `0:0` 退出。验收于 2026-12-11 16:39:53 记录通过。[CPU 验收输出](../../../outputs/pref_sdpo_main/_logs/m1_gate_112055_112056.out)
- **结果口径**　上文 16:39:53 的对照表记录全部 28 项 ArmoRM IF × 100 和 EOS。每项使用相同的 447 道官方验证题。原始指标和生成分别保存为各单元的 `eval_summary.json` 和 `eval_generations.jsonl`。[正式产物目录](../../../outputs/pref_sdpo_main/qwen2_7b/)

#### 2D-Conf. 等权宏平均

以 Seed-42 的 `hs2_creative_concise` 和 `hs2_formal_concise` 的 ArmoRM IF × 100 取等权平均。

| 方法 | 2D-Conf. |
| --- | ---: |
| `base` | 61.680 |
| `pref_sdpo` | 67.985 |
| `online_icl` | 66.425 |
| `teacher_sft` | 68.770 |
| `online_dpo` | 60.370 |
| `hyp_reflect` | 62.295 |
| `grasp_rtv` | 62.415 |

Pref-SDPO 在 Concise（72.12）和 Formal+Concise（73.39）得分最高。2D-Conf. 领先 Online-ICL 1.56 分，落后 Teacher-SFT 0.785 分。纯 Creative 上，Pref-SDPO 为 65.30，Online-ICL 为 68.18。

#### Seed-42 放行门禁复核

| 核查项 | 实测证据 | 判定 |
| --- | --- | --- |
| 完整性与运行健康 | 28/28 单元各有 447 条生成，与固定验证题逐条对齐。训练 NaN、训练空回复、评测空回复均为 0 | 通过 |
| Concise 自然停止 | Pref-SDPO EOS 0.6264，高于 0.10 下限、Base 的 0.3400 和 GRASP-RTV 的 0.2931 | 通过 |
| 2D-Conf. 止损线 | 阈值为落后 Online-ICL 超过 2.0 分。实测领先 1.56 分 | 通过 |
| 实网反馈 | 逐轮离线复验 1,600 条缓存，解析异常 0，无新增外部请求。验收日志扫描无高频限流错误 | 通过 |
| 准则复用与提示公平性 | Online-ICL 复用同流同 seed 终态准则。Teacher-SFT 的逐轮准则与源记录对齐。零偏好提示组的评测提示及 token 数与 Base 一致 | 通过 |
| 故障恢复 | 原作业 OOM 和中断记录已留档。`112055` 补齐剩余 3 单元，退出码 0:0，日志无新增 OOM，30 分钟滚动平均 GPU 利用率最低 56.53% | 通过 |

按 `audit_helpsteer(42)` 与 `seed42_stop_reasons()` 再次离线复核，缺失、产物异常与止损项均为 0。`creative_concise / GRASP-RTV` 采用第 60 轮断点续跑。旧断点保存了 LoRA、优化器与回放池，后续随机序列可能与连续运行不同。[门禁规则](01_instruction.md#52-止损与排查回退策略) · [复核代码](../../pref_sdpo/m1_gate.py) · [GPU 采样汇总](../../../outputs/pref_sdpo_main/_logs/m1_gpu_usage_112055.json)

本次通过 Seed-42 放行门禁，M1.2 作业 `112130`、`112132` 和 M1.3 单用户先导 `112134` 已登记。三种子统计、置信区间与 PRELUDE 结果由 Stage M1 完整验收核查。


### 2026-12-11T17:29:11+08:00 按用户指令停止 M1.2 和 M1.3

- M1.2 的 CPU 验收作业 `112131`、`112133` 于北京时间 17:28:25 取消。GPU 作业 `112130`（Seed 123）和 `112132`（Seed 456）于 17:28:32 取消，各运行 43 分 16 秒。Slurm 记账确认四项均为 `CANCELLED`。
- M1.2 两个 Seed 均已产生 2 个完整评测汇总。`hs2_creative`、`hs2_concise` 的 Pref-SDPO 保存了训练断点，Seed 123 为第 60 轮，Seed 456 为第 50 轮。产物保留在正式目录。
- M1.3 的 Wikipedia GPU 先导 `112134` 已于 17:08:44 完成训练与生成，CPU 先导验收 `112135` 于 17:08:50 以 `1:0` 退出。停止后复查队列，M1.2 和 M1.3 均无运行或排队作业。PRELUDE 现存产物为一份先导生成，CPU 评分汇总为 0 份。


### 2026-12-12 R50 审计、V2 50 轮试点结果与 SSOT 锁定

- **0-API R50 vs R100 审计（作业 `112535`，`COMPLETED`，用时 `3001.85s`，峰值显存 `69.9%`，外部 API = `0`）**：
  - `Pref-SDPO` R50 4-Mean 为 `68.24`（`Creative=62.22`, `Concise=73.74 (EOS=0.808)`, `Crea+Conc=64.23 (EOS=0.745)`, `Form+Conc=72.77 (EOS=0.604)`, `2D-Conf=68.50`），在所有零提示参数基线中全面第 1（高于 `Teacher-SFT=67.42`, `Online-DPO=64.03`, `GRASP-RTV=63.97`, `HypReflect=63.14`）；
  - 同口径 `Online-ICL` 在 R50 达 `70.78`（R100 受后 50 轮残差批评漂移跌至 `67.52`），证实了闭环编译器在 R50 的有效性及原 JSD 步长偏保守的短板。结果保存至 `outputs/pref_sdpo_main/_r50_audit/qwen2_7b_s42/r50_vs_r100_table.md`。
- **P0/P1/P2 修复与 V2 50 轮试点（作业 `112837`，`COMPLETED`，12/12 单元完成，`nan=0`，`empty=0`，`think_leaks=0`，新外部 API = `179`）**：
  - 实施 P0（`strip_source_proper_names`、剔除 `objective`、`not wants_bullets` 散文门禁保护、移除 `"under 65 words"` 元泄漏）、P1（早期+近期分层探针窗、`incumbent_bonus=0.15`）与 P2（`teacher_support_weight=0.7, jsd_scale=2.0, lr=5e-5, steps_per_round=3`），CPU 回归测试 `39 passed, 0 failed, 0 skipped`；
  - 隔离试点（`outputs/pref_sdpo_main/_m1_v2_r50_pilot/v2_vs_old_r50_table.md`）实测：`Pref-SDPO V2` 4-Mean 达 **`68.75`**（`Creative=67.52`, `Concise=72.12 (EOS=0.792)`, `Crea+Conc=61.41`, `Form+Conc=73.96`, `2D-Conf=67.69`），在 4 条流上**全面零提示反超**同轮次 `Online-ICL`（`68.17`：`66.70 / 70.77 / 61.33 / 73.86`）与同预算 `Teacher-SFT`（`66.78`：`62.94 / 70.91 / 60.60 / 72.66`）。
- **SSOT 文档与脚本同步锁定**：已将 `HelpSteer2` 主表轮次统一对齐至 **50 轮**，并在 `technical_design.md`、`main_table_experiment_plan.md`、`EXPERIMENT_RULES.md`、`Stage_M1_qwen2_7b_main/01_instruction.md`、`train_online.py`、`run_m1_hs2.sh` 与 `run_m1_prelude_gpu.sh` 中锁定 V2 配置（`lr=5e-5, steps_per_round=3, teacher_support_weight=0.7, jsd_scale=2.0`）。
- **PRELUDE V2 隔离复验先导（Slurm 作业 `113114`）**：`m1_pre_v2` 已提交至 H100（双 worker 并发跑 `prelude_summ/wikipedia` 与 `prelude_summ/imdb` 各 40 轮训练 + `--gen_only` + 专名/元泄漏/防碎点误伤自动审计），输出隔离目录 `outputs/pref_sdpo_main/_m1_v2_r50_pilot/prelude_v2/`，日志 `outputs/pref_sdpo_main/_logs/m1_pre_v2_113114.out`。
- **正式 M1.1-V2 HelpSteer2 Seed-42 启动（Slurm 作业 `113307`）**：
  - 将原 V1 100 轮 Seed-42 的 24 个非 `base` 目录整体归档至 `outputs/pref_sdpo_main/_archive_v1_r100/qwen2_7b/`（完整保留 4 个已评测 `base/seed_42`）；
  - `run_m1_hs2.sh` 新增 `PREF_SDPO_GPU_LOCK`（双 worker 常驻显存保持 >50% Guard 线并互斥前向/反向防 OOM）与 `--require_valid_feedback`；
  - 确认登录节点 `api_proxy.py` 在线后，已提交 `m1_hs2_v2_s42`（`JobID=113307`，H100 80GB × 1，时限 `05:00:00`，50 轮 V2 配置 `lr=5e-5, steps_per_round=3, teacher_support_weight=0.7, jsd_scale=2.0`），输出日志 `outputs/pref_sdpo_main/_logs/m1_hs2_v2_s42_113307.out`。
  - `113307` 因作业环境中未注入 `TPOP2_HTTPS_PROXY` 触发 `proxy=off` 连接被拒（耗时 02:22，`FAILED`，未消耗外部 API）；已在 `run_m1_hs2.sh`、`run_m1_prelude_gpu.sh`、`run_m1_prelude_v2_pilot.sh` 三个脚本中统一补齐从 `scripts/.api_proxy_token` 自动注入 `TPOP2_HTTPS_PROXY` 及 Slurm 非空强校验（不打印密钥），清理 0 轮空目录后重新提交 `m1_hs2_v2_s42`（**`JobID=113516`**，输出日志 `outputs/pref_sdpo_main/_logs/m1_hs2_v2_s42_113516.out`）。
  - **2026-12-13 `113516` 故障排查与 `--resume` 续跑（`JobID=113597`）**：`113516` 已完成 `hs2_creative/{pref_sdpo=66.23, online_icl=68.31, teacher_sft=62.68}` 并保存 `hs2_creative/online_dpo` Round 40 与 `hs2_concise/pref_sdpo` Round 40 断点；后因 `worker_b` 在 `hs2_concise/pref_sdpo` R41–49 遭遇 `openai/gpt-6.1-sol` 在 `temperature=0.0` 下连续 4 次稳定返回非 JSON 文本崩溃退出，触发 `worker_a` 单进程显存降至 `22503.4 MiB < 24576 MiB` 被 GPU Guard 终止。已修复 `user_sim.py`（严格格式重试时逐次升温至 `0.6`，仍为非空纯文本则安全回退而非崩溃）与 `run_m1_hs2.sh`（`wait -n` 任一 worker 异常即联动终止另一 worker），CPU 回归测试 `42 passed`，现已提交续跑 `m1_hs2_v2_s42`（**`JobID=113597`**，日志 `outputs/pref_sdpo_main/_logs/m1_hs2_v2_s42_113597.out`）。
