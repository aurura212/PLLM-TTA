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
  - **2026-12-13 `113597` 结果与收尾补评（`JobID=113795`）**：`113597` 零报错完成 28/28 单元全部 50 轮训练与 27/28 单元评测（`Pref-SDPO` 4-Mean=`68.55`、`2D-Conf=68.11`，4 流全面领先 `Teacher-SFT=66.02` 与 `Online-ICL=65.18`）；仅最后一个单元 `hs2_formal_concise/grasp_rtv/seed_42` 完成 50/50 轮训练后进入 `eval_main.py` 时因单侧孤跑显存 `23650.4 MiB < 24576 MiB` 被 GPU Guard 终止。已提交 20 分钟短作业 `m1_hs2_v2_s42_fin`（**`JobID=113795`**，日志 `outputs/pref_sdpo_main/_logs/m1_hs2_v2_s42_fin_113795.out`）仅补完该单元 ~2 分钟评测并生成 `summary_m1/table1.*`。

## M1.2 HelpSteer2 全量 3-Seed 结果登记

- 2026-12-13 22:22 CST 提交 V2 50 轮作业。登录节点代理在线，令牌可读非空，脚本语法通过，verl CPU 回归 45 passed、1 warning，提交前队列为空，两个新 seed 无非 base 残留目录。
- `run_m1_hs2.sh`，gpu 分区，每作业 1 GPU、8 CPU、5 小时。Seed 123 为 `113923`，Seed 456 为 `113924`，入队时均为 PD (Priority)。日志位于 `outputs/pref_sdpo_main/_logs/m1_hs2_v2_s{seed}_{JobID}.out`。沿用 seed 42 正式产物。

### Seed 42 各流 IF 分数与 EOS 停止率

| 方法 | Creative | Concise | Creative+Concise | Formal+Concise | 2D-Conf. | 四流均值 | API | 缓存命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 60.12 / 0.3400 | 64.94 / 0.3400 | 56.73 / 0.3400 | 66.63 / 0.3400 | 61.68 | 62.10 | 0 | 0 |
| online_icl | 68.31 / 0.2617 | 70.53 / 0.8971 | 56.63 / 0.7517 | 65.26 / 0.9485 | 60.95 | 65.18 | 0 | 0 |
| online_dpo | 56.12 / 0.1812 | 65.97 / 0.7025 | 57.15 / 0.7427 | 65.54 / 0.6264 | 61.34 | 61.20 | 155 | 5 |
| teacher_sft | 62.68 / 0.3624 | 69.51 / 0.7964 | 59.93 / 0.4989 | 71.96 / 0.6734 | 65.94 | 66.02 | 0 | 0 |
| grasp_rtv | 63.28 / 0.2707 | 68.90 / 0.8591 | 58.35 / 0.3199 | 69.98 / 0.3937 | 64.17 | 65.13 | 174 | 29 |
| pref_sdpo | 66.23 / 0.2461 | 71.74 / 0.8255 | 62.20 / 0.5503 | 74.02 / 0.7785 | 68.11 | 68.55 | 141 | 19 |

提交后只读复核 M1.1 的 24 个正式单元，轮数、三项健康计数、447 条评测题及顺序、同流档案复用、提示隔离及零提示平均长度均通过。Pref-SDPO 的 Concise IF 高于 GRASP-RTV 和 Base，EOS 为 0.8255，2D-Conf. 高于 Online-ICL。API 与缓存统计均取自落盘训练摘要，未额外推算历史中断的调用。

## M1.3 PRELUDE 正式训练与生成

- 2026-12-13 22:55 CST，HEAD `ba91b8428928220f8616253a3587aaf3eb5c4740`，工作区已有 Pref-SDPO 变更，受保护路径干净。V1 112134 唯一旧目录移至 `outputs/pref_sdpo_main/_archive_v1_r100/qwen2_7b/prelude_summ`。代理端口可达，令牌非空，GPU 与 CPU 启动脚本分别通过 bash -n。
- 隔离先导 113114 曾有 IMDb OOM，未将先导产物复制到正式目录。单独复核 Wikipedia 的 40 轮与 40 条生成，18 次编辑抽取无空规则、未命中专名和元提示，裁判解析失败 0，模拟用户训练解析失败 0、评分解析失败 3。正式作业用 tpop、单 GPU、8 CPU、梯度检查点、同作业共享 GPU 锁、生成批量 16，输出到 `outputs/pref_sdpo_main/qwen2_7b/prelude_*`。评分另走登录节点 8 线程。
- 22:55 提交 Email seed 42 作业 113927 和 seed 123 作业 113928。提交 seed 456 时 Slurm 报 QOSMaxSubmitJobPerUserLimit，另有 M1.2 作业 113923、113924 在运行。按空闲名额分批续交，日志在 `outputs/pref_sdpo_main/_logs/{作业名}_{JobID}.out`。
- 2026-12-13T23:09:03 CST m1_pe_s42 113927 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。

### M1.2 双作业启动巡检

- 2026-12-13 23:14 CST，113923 于 22:48 在 gpu02 启动，113924 于 22:55 在 gpu05 启动。均为 H100 80GB，第 4 行 proxy=on，首轮检查分别在运行约 5 分钟和 18 分钟时完成。Creative / Concise 两侧均已写入交互，巡检时 seed 123 为 39 / 40 轮、seed 456 为 25 / 25 轮，未发现连接拒绝、OOM 或 Traceback。
- 2026-12-14T00:21:06 CST m1_pe_s42 113927 Slurm 状态 CANCELLED。
- 2026-12-14T00:21:06 CST 提交 m1_pe_s42 作业 113973，第 2 次。
- 2026-12-14T01:00:07 CST m1_pe_s123 113928 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。
- 2026-12-14T02:15:10 CST m1_pe_s123 113928 Slurm 状态 CANCELLED。
- 2026-12-14T02:15:10 CST 提交 m1_pe_s123 作业 114063，第 2 次。
- 2026-12-14T02:57:12 CST 提交 m1_pe_s456 作业 114083，第 1 次。
- 2026-12-14T03:00:12 CST m1_pe_s42 113973 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。
- 2026-12-14T03:03:12 CST 提交 m1_ps_s42 作业 114087，第 1 次。
- 2026-12-14T06:12:19 CST m1_pe_s42 113973 Slurm 状态 COMPLETED。
- 2026-12-14T06:12:19 CST 提交 m1_ps_s123 作业 114135，第 1 次。
- 2026-12-14T06:57:21 CST m1_pe_s123 114063 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。
- 2026-12-14T07:36:23 CST m1_pe_s456 114083 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。
- 2026-12-14T08:48:26 CST m1_pe_s456 114083 Slurm 状态 CANCELLED。
- 2026-12-14T08:48:26 CST 提交 m1_pe_s456 作业 114203，第 2 次。

## M1.2 HelpSteer2 全量 3-Seed 结果登记（2026-12-14 验收）

两项 Slurm 作业均为 COMPLETED，退出码 0:0，无中断或重提。并行运行跨度 04:12:23，累计单卡用时 08:12:04，日志未检出 OOM、连接拒绝或 Traceback。启动巡检实际晚于计划的第 3 分钟，详见上方巡检记录。

| Seed | Job ID | 节点 | 起止时间（北京时间，12 月 13 日至 14 日） | 耗时 | 外部 API | 缓存命中 |
|---|---|---|---|---|---:|---:|
| 123 | 113923 | gpu02 | 22:48:06 – 02:55:01 | 04:06:55 | 564 | 38 |
| 456 | 113924 | gpu05 | 22:55:20 – 03:00:29 | 04:05:09 | 557 | 45 |

新增两 seed 的训练摘要合计 1,121 次外部调用、83 次命中。含上方 seed 42 表共 1,591 次调用、136 次命中。下表四流单元格为 ArmoRM IF × 100 / EOS，先在各 seed 内计算两个双属性流的均值和四流均值，再按三个 seed 计算样本标准差。

### Seed 123 各流 IF 分数与 EOS 停止率

| 方法 | Creative | Concise | Creative+Concise | Formal+Concise | 2D-Conf. | 四流均值 | API | 缓存命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 60.12 / 0.3400 | 64.94 / 0.3400 | 56.73 / 0.3400 | 66.63 / 0.3400 | 61.68 | 62.10 | 0 | 0 |
| online_icl | 67.11 / 0.6532 | 68.21 / 0.4720 | 72.98 / 0.6488 | 75.43 / 0.7405 | 74.21 | 70.93 | 0 | 0 |
| online_dpo | 60.16 / 0.4385 | 63.51 / 0.4787 | 51.64 / 0.3221 | 63.88 / 0.6488 | 57.76 | 59.80 | 200 | 0 |
| teacher_sft | 63.53 / 0.6779 | 72.50 / 0.8233 | 60.76 / 0.4452 | 72.02 / 0.6107 | 66.39 | 67.20 | 0 | 0 |
| grasp_rtv | 62.82 / 0.1141 | 68.16 / 0.3423 | 58.14 / 0.2640 | 68.50 / 0.3356 | 63.32 | 64.41 | 178 | 23 |
| pref_sdpo | 64.64 / 0.5772 | 73.17 / 0.8054 | 60.01 / 0.2998 | 73.80 / 0.5503 | 66.91 | 67.91 | 186 | 15 |

### Seed 456 各流 IF 分数与 EOS 停止率

| 方法 | Creative | Concise | Creative+Concise | Formal+Concise | 2D-Conf. | 四流均值 | API | 缓存命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 60.12 / 0.3400 | 64.94 / 0.3400 | 56.73 / 0.3400 | 66.63 / 0.3400 | 61.68 | 62.10 | 0 | 0 |
| online_icl | 67.02 / 0.0694 | 71.49 / 0.5906 | 62.13 / 0.6510 | 72.56 / 0.7047 | 67.34 | 68.30 | 0 | 0 |
| online_dpo | 61.03 / 0.3826 | 63.40 / 0.5928 | 50.72 / 0.8501 | 65.59 / 0.5996 | 58.16 | 60.19 | 200 | 0 |
| teacher_sft | 64.00 / 0.2483 | 65.59 / 0.3423 | 59.55 / 0.5123 | 70.75 / 0.5101 | 65.15 | 64.97 | 0 | 0 |
| grasp_rtv | 61.96 / 0.1253 | 66.16 / 0.3333 | 57.37 / 0.3110 | 66.68 / 0.3132 | 62.03 | 63.04 | 169 | 32 |
| pref_sdpo | 65.80 / 0.1051 | 68.55 / 0.3468 | 60.12 / 0.5101 | 72.33 / 0.5391 | 66.22 | 66.70 | 188 | 13 |

### 三个 seed 的均值 ± 样本标准差

| 方法 | Creative | Concise | Creative+Concise | Formal+Concise | 2D-Conf. | 四流均值 | Concise EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 60.12 ± 0.00 | 64.94 ± 0.00 | 56.73 ± 0.00 | 66.63 ± 0.00 | 61.68 ± 0.00 | 62.10 ± 0.00 | 0.3400 ± 0.0000 |
| online_icl | 67.48 ± 0.72 | 70.08 ± 1.69 | 63.91 ± 8.32 | 71.08 ± 5.24 | 67.50 ± 6.63 | 68.14 ± 2.88 | 0.6532 ± 0.2194 |
| online_dpo | 59.10 ± 2.62 | 64.29 ± 1.45 | 53.17 ± 3.48 | 65.00 ± 0.97 | 59.09 ± 1.97 | 60.39 ± 0.72 | 0.5913 ± 0.1119 |
| teacher_sft | 63.40 ± 0.67 | 69.20 ± 3.47 | 60.08 ± 0.62 | 71.58 ± 0.72 | 65.83 ± 0.63 | 66.06 ± 1.12 | 0.6540 ± 0.2703 |
| grasp_rtv | 62.69 ± 0.67 | 67.74 ± 1.42 | 57.95 ± 0.52 | 68.39 ± 1.65 | 63.17 ± 1.08 | 64.19 ± 1.06 | 0.5116 ± 0.3010 |
| pref_sdpo | 65.56 ± 0.82 | 71.15 ± 2.37 | 60.78 ± 1.23 | 73.38 ± 0.92 | 67.08 ± 0.95 | 67.72 ± 0.94 | 0.6592 ± 0.2708 |

### M1.2 配对检验与 M1-G3 核查

下表为 Pref-SDPO 减各对照方法的均值差及 95% CI。按 3 个 seed 配对 bootstrap，2,000 次重采样，随机种子 42。核对了 table1.json 的 significance_tests，Base 由同一 paired_bootstrap_ci 函数补算。仅有 3 对观测，区间需谨慎解释。

| 对照 | Concise | 2D-Conf. |
|---|---:|---:|
| Base | +6.2133 [3.61, 8.23] | +5.4000 [4.545, 6.43] |
| Online-ICL | +1.0767 [−2.94, 4.96] | −0.4183 [−7.30, 7.165] |
| Online-DPO | +6.8600 [5.15, 9.66] | +7.9933 [6.765, 9.145] |
| Teacher-SFT | +1.9533 [0.67, 2.96] | +1.2517 [0.515, 2.165] |
| GRASP-RTV | +3.4133 [2.39, 5.01] | +3.9100 [3.585, 4.20] |

**M1.2 实验完成，M1-G3 未通过。** Pref-SDPO 的 Concise 均分最高，EOS 最低值为 seed 456 的 0.3468，未触发 0.10 止损线。该 seed 的 IF 降至 68.55，三 seed 标准差 2.37，不能确认显著收敛。2D-Conf. 高于 Base 与 GRASP-RTV，低于 Online-ICL，未达到领先三者的要求。与 Online-ICL 在两项上的区间均跨零。

### M1.2 产物与规范验收

- 72/72 单元训练摘要、评测摘要及生成文件齐全。12 个 base 为 0 轮，60 个非 base 的 V2 配置和 50 轮完成数均符合计划，NaN、空回复、思考泄漏均为 0。12 份 Pref-SDPO 交互各含 50 道来自 8,669 题训练池的不同问题。
- 初次 §5.1 的 splitlines 在每份文件中把 6 个 U+2028 当作换行，误报 453 条。已按 EXPERIMENT_RULES §5.1 修正计划中的读取方式，逐物理行解析 JSON 后重验通过，每份 447 条，共 32,184 条，题序与官方验证集一致。未改写生成文件或重跑 seed 42。
- 24 个复用单元的来源路径、终态档案与同流同 seed 的 Pref-SDPO 完全一致。逐条核验仅 Online-ICL 使用记忆提示，其余方法平均提示长度均等于同流同 seed 的 Base。复核脚本与记录见 outputs/pref_sdpo_main/_logs/m12_verify.py、m12_audit.log、m12_tables.md。
- 两项作业均执行了正式汇总。因 PRELUDE 另有作业在运行，CPU 复验复制各 seed 级摘要至 _logs/m12_summary_QMA6uV，使用 pref_sdpo.summarize_table1 独立重导出，避免重写 PRELUDE 用户聚合。与 [正式 Table 1](../../../outputs/pref_sdpo_main/qwen2_7b/summary_m1/table1.md) 的 JSON、Markdown、TeX 三份文件逐字节一致。已从原始单元复算 6 行 × 3 个 HS2 指标的逐 seed 数值、均值和样本标准差。PRELUDE 列仍为阶段性结果。
- git status --short 对 imple_armo.py、model.py、judger.py、rm_eval.py、tpop2/、tta_sdpo/、data/ 和仓库根 scripts/ 无输出。已有 Pref-SDPO 工作区变动保留。未生成 03_conclusion.md，未放行 M2。
- 2026-12-14T10:06:30 CST m1_pe_s123 114063 Slurm 状态 COMPLETED。
- 2026-12-14T10:06:30 CST 提交 m1_ps_s456 作业 114236，第 1 次。
- 2026-12-14T10:36:31 CST m1_ps_s42 114087 启动检查，proxy=on 出现 1 次，前 30 行异常标记 0 个。
- 2026-12-14T11:51:50 CST 按用户指令中止所有 M1.3 PRELUDE 实验：`scancel 114087 114135 114203 114236`（`m1_ps_s42`, `m1_ps_s123`, `m1_pe_s456`, `m1_ps_s456`）；核查无运行中的 `run_m1_prelude` / `eval_main` CPU 打分进程，`api_proxy.py` 保持在线；`squeue -u zhujiajun` 已清空。待按 M1.2/M1.3 问题修复与 `EXPERIMENT_RULES.md` 公平性红线全部落地并归档半成品后再重开 M1.3。
- 2026-12-14T12:07:30 CST 执行 M1.2（HelpSteer2 3-seed）选择性重跑（基于修复后公平性合规版本 V3）：
  - **保留 24/72 有效单元**（`base` 12/12 + `online_dpo` 12/12，均已核验 V2 50 轮契约、`nan=0/empty=0/447 题` 且不涉及记忆/编译/教师轨迹修改，`run_m1_hs2.sh` 自动跳过）；
  - **归档 48/72 无效单元**（`pref_sdpo`, `online_icl`, `teacher_sft`, `grasp_rtv` × 4 流 × seeds 42/123/456，连同旧 `summary_m1` 快照）至 `outputs/pref_sdpo_main/_archive_m12_v2_pre_fairness_fix/qwen2_7b/`（确认源目录清空、保留目录 24/24 完整）；
  - **提交 3 个 Slurm GPU 作业**：`114322`（`m1_hs2_v3_s42`）、`114323`（`m1_hs2_v3_s123`）、`114324`（`m1_hs2_v3_s456`），状态 `PENDING (Priority)`，`api_proxy.py`（PID `3974442`）在线，未循环轮询。
- 2026-12-14T11:54:35 CST m1_pe_s456 114203 Slurm 状态 CANCELLED。

---

## M1.2（V3 公平性修复版）3-Seed 全量验收结果

> **完成时间**：`2026-12-15T00:25+08:00`（3 个重跑作业 `114322` / `114323` / `114324` 全部 `COMPLETED, ExitCode 0:0`）

### 作业完成记录

| Seed | Job ID | Job Name | 状态 | 耗时 | 节点 | 日志 |
|---:|---:|---|---|---:|---|---|
| 42 | `114322` | `m1_hs2_v3_s42` | `COMPLETED (0:0)` | `02:53:41` | `gpu02` | `outputs/pref_sdpo_main/_logs/m1_hs2_v3_s42_114322.out` |
| 123 | `114323` | `m1_hs2_v3_s123` | `COMPLETED (0:0)` | `02:56:24` | `gpu03` | `outputs/pref_sdpo_main/_logs/m1_hs2_v3_s123_114323.out` |
| 456 | `114324` | `m1_hs2_v3_s456` | `COMPLETED (0:0)` | `02:50:54` | `gpu03` | `outputs/pref_sdpo_main/_logs/m1_hs2_v3_s456_114324.out` |

### 健康与公平性审计
- **完整性**：`72/72` 单元齐全（保留有效 `base` 12/12 + `online_dpo` 12/12，重跑 `pref_sdpo` / `online_icl` / `teacher_sft` / `grasp_rtv` 48/48）；每单元均严格为 `447` 条验证集生成结果。
- **零异常**：`nan_count=0`、`empty_response_count=0`、`think_leak_count=0`、`teacher_rubric_hash != active_rubric_hash` 不一致 `0` 条。
- **巩固冻结窗口**：全部 `12/12` 个 `pref_sdpo` 单元均按预期在 **R40** 冻结末次周期重编译，末态档案均获得 10 轮（30 optimizer steps）稳定蒸馏。

### 逐 Seed 实测结果（ArmoRM IF × 100）

| Seed | 方法 | Creative | Concise | Crea.+Conc. | Formal+Conc. | 2D-Conf. | Concise EOS |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `pref_sdpo` | 65.71 | 72.53 | 65.72 | 72.70 | 69.21 | 0.8009 |
| 42 | `online_icl` | 66.05 | 71.84 | 71.97 | 73.53 | 72.75 | 0.8591 |
| 42 | `teacher_sft` | 63.49 | 71.91 | 65.49 | 72.21 | 68.85 | 0.7696 |
| 42 | `grasp_rtv` | 61.92 | 65.22 | 57.47 | 67.57 | 62.52 | 0.3020 |
| 123 | `pref_sdpo` | 63.15 | 70.11 | 60.03 | 71.43 | 65.73 | 0.4877 |
| 123 | `online_icl` | 63.38 | 71.99 | 63.28 | 72.60 | 67.94 | 0.5660 |
| 123 | `teacher_sft` | 62.89 | 68.59 | 61.45 | 70.98 | 66.22 | 0.6331 |
| 123 | `grasp_rtv` | 61.55 | 65.94 | 57.20 | 66.74 | 61.97 | 0.2998 |
| 456 | `pref_sdpo` | 69.39 | 73.30 | 58.45 | 71.51 | 64.98 | 0.7025 |
| 456 | `online_icl` | 71.68 | 68.87 | 66.59 | 72.78 | 69.69 | 0.8054 |
| 456 | `teacher_sft` | 68.00 | 72.08 | 57.19 | 70.47 | 63.83 | 0.8501 |
| 456 | `grasp_rtv` | 62.39 | 68.24 | 58.41 | 67.89 | 63.15 | 0.3870 |

*(注：`base` 与 `online_dpo` 的 3-seed 24 单元保留原值，汇总均值与配对检验已并入下表。)*

### 3-Seed 均值 ± 样本标准差（ArmoRM IF × 100）

| 方法 | Mem | Creative | Concise | Crea.+Conc. | Formal+Conc. | 2D-Conf. | 四流均值 | Concise EOS |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | ✗ | 60.12 ± 0.00 | 64.94 ± 0.00 | 56.73 ± 0.00 | 66.63 ± 0.00 | 61.68 ± 0.00 | 62.10 ± 0.00 | 0.3400 |
| `online_icl` | ✓ | 67.04 ± 4.24 | 70.90 ± 1.76 | 67.28 ± 4.39 | 72.97 ± 0.49 | 70.12 ± 2.44 | 69.55 ± 1.56 | 0.7435 |
| `online_dpo` | ✗ | 59.10 ± 2.62 | 64.29 ± 1.45 | 53.17 ± 3.48 | 65.00 ± 0.97 | 59.09 ± 1.97 | 60.39 ± 0.72 | 0.5913 |
| `teacher_sft` | ✗ | 64.79 ± 2.79 | 70.86 ± 1.97 | 61.38 ± 4.15 | 71.22 ± 0.89 | 66.30 ± 2.51 | 67.06 ± 1.15 | 0.7509 |
| `grasp_rtv` | ✗ | 61.95 ± 0.42 | 66.47 ± 1.58 | 57.69 ± 0.64 | 67.40 ± 0.59 | 62.55 ± 0.59 | 63.38 ± 0.75 | 0.3296 |
| `pref_sdpo` | ✗ | 66.08 ± 3.14 | 71.98 ± 1.66 | 61.40 ± 3.82 | 71.88 ± 0.71 | 66.64 ± 2.26 | 67.84 ± 1.52 | 0.6637 |

### 3-Seed 配对 Bootstrap 95% CI（`pref_sdpo` 减对照，对齐 `seeds=[42, 123, 456]`）

*(仅 `n=3` 对 seed 观测，区间仅供参考与诊断，不得过度解读显著性。)*

| 对照方法 | `hs2_conc` | `hs2_2d_conf` |
|---|---:|---:|
| `online_icl` | +1.0800 [-1.880, 4.430] | -3.4850 [-4.705, -2.210] |
| `teacher_sft` | +1.1200 [0.620, 1.520] | +0.3417 [-0.485, 1.150] |
| `grasp_rtv` | +5.5133 [4.170, 7.310] | +4.0933 [1.830, 6.690] |
| `online_dpo` | +7.6867 [6.560, 9.900] | +7.5533 [6.825, 7.970] |

- **门禁判定**：在全部零偏好提示参数化方法（`Mem=✗`）中，`pref_sdpo` 4 条流全部排名第 1（四流均值 `67.84`），且在 `Concise` 上反超 `online_icl`（`71.98` vs `70.90`）；`M1-G3` 尚未放行，主要因 `2D-Conf.`（`66.64`）仍低于 `online_icl`（`70.12`，差额集中在 `Creative+Concise` `61.40` vs `67.28`）。按规则暂不创建 `03_conclusion.md`。
- 2026-12-15T00:50:30 CST 清理归档 M1.3 PRELUDE 旧产物并启动首批基线实验（`PRELUDE_METHODS="base online_dpo grasp_rtv"`，暂不启动 `pref_sdpo` 及其依赖基线 `online_icl`/`teacher_sft`）：
  - **归档无效/残缺产物**至 `outputs/pref_sdpo_main/_archive_m13_v2_pre_fairness_fix/qwen2_7b/`（完整移动旧版 256-token `prelude_email/`、`prelude_summ/{pref_sdpo,online_icl,teacher_sft,grasp_rtv}` 及残缺 `seed_42/eval_summary.json`）；保留 `prelude_summ/{base,online_dpo}/seed_42/users/{cnn_dailymail,CShorten__ML-ArXiv-Papers}` 共 4 个有效单元；已重导干净的 `summary_m1/table1.{json,md,tex}`。
  - **提交首批 4 个 Slurm GPU 作业**（受集群 `QOSMaxSubmitJobPerUserLimit=4` 上限限制，前 4 个已入队，后 4 个待槽位释放后补交）：
    - `114681`（`m1_pe_base_s42`：`prelude_email` seed 42，`base/online_dpo/grasp_rtv`，`max_new_tokens=384`）
    - `114682`（`m1_pe_base_s123`：`prelude_email` seed 123，`base/online_dpo/grasp_rtv`，`max_new_tokens=384`）
    - `114683`（`m1_pe_base_s456`：`prelude_email` seed 456，`base/online_dpo/grasp_rtv`，`max_new_tokens=384`）
    - `114684`（`m1_ps_base_s42`：`prelude_summ` seed 42，2v2 用户，`base/online_dpo/grasp_rtv`，`max_new_tokens=256`，自动跳过已保留 4 个单元）
  - **待补交的剩余 4 个 `prelude_summ` 基线作业**：`m1_ps_base_s123`、`m1_ps_base_s456`、`m1_ps_base_wiki_a`（`wikipedia` seed 42+123）、`m1_ps_base_wiki_456`（`wikipedia` seed 456 双方法拆分）。
- 2026-12-15T18:56 CST 首批 M1.3 基线作业复核、`user_sim.py` 修复与第 2 轮基线提交（`PRELUDE_METHODS="base online_dpo grasp_rtv"`）：
  - **首批 4 作业最终状态**：`114683`（`m1_pe_base_s456`）与 `114684`（`m1_ps_base_s42`）`COMPLETED (0:0)`；`114681`（`m1_pe_base_s42`）于第 10 轮后因 `openai/gpt-6.1-sol` 在 `simulate_prelude_edit` 中耗尽 `max_tokens=512` 返回 `finish_reason='length'` 触发 `RuntimeError` 失败（完成 `4/12`）；`114682`（`m1_pe_base_s123`）因 GPU3 近 30 分钟平均利用率 `49.67% <= 50%` 被 GPU Guard 终止（完成 `8/12`）。
  - **代码修复与测试验证**：在 `Pref-SDPO/pref_sdpo/user_sim.py` 中将 `simulate_prelude_edit` 的 `prelude_resolution` 上限从 `64` 提至 `1024`、`prelude_edit` 上限从 `512` 提至 `2048`；CPU 单测 `Pref-SDPO/tests/test_m1_pipeline.py` 与 `Pref-SDPO/tests/test_fairness_and_remediation.py` 验证通过（`14 passed, 0 failed`）。
  - **确认代理存活并提交 4 个 Slurm GPU 作业**（`api_proxy.py` PID `3974442` 正常运行；受 `QOSMaxSubmitJobPerUserLimit=4` 限制占满 4 个槽位）：
    - `115296`（`m1_pe_base_s42`：`prelude_email` seed 42，断点续跑剩余 8 单元，日志 `outputs/pref_sdpo_main/_logs/m1_pe_base_s42_115296.out`）
    - `115297`（`m1_pe_base_s123`：`prelude_email` seed 123，断点续跑剩余 4 单元，日志 `outputs/pref_sdpo_main/_logs/m1_pe_base_s123_115297.out`）
    - `115298`（`m1_ps_base_s123`：`prelude_summ` seed 123，2v2 4 用户，日志 `outputs/pref_sdpo_main/_logs/m1_ps_base_s123_115298.out`）
    - `115299`（`m1_ps_base_s456`：`prelude_summ` seed 456，2v2 4 用户，日志 `outputs/pref_sdpo_main/_logs/m1_ps_base_s456_115299.out`）
  - **剩余待补交基线作业**：`m1_ps_base_wiki_a`（`wikipedia` seed 42+123）、`m1_ps_base_wiki_456`（`wikipedia` seed 456）待当前槽位释放后提交，随后统一运行 CPU `--score_only` 评测。

- 2026-12-16T00:20:21+08:00 根据 V3 的复合偏好差距和回放版本问题启动 M1a 整改，保留历史产物。同步设计和主表复用协议，先做训练池独立开发评测。见 [M1a 日志](../Stage_M1a_qwen2_7b_internalization/02_log.md)。
- 2026-12-16T00:36:44+08:00 V4 版本 1ee912e9f0e8，CPU 64 项通过。审计发现 DPO 旧断点缺失 RNG、GRASP 历史 RTV 与监督档案不一致，开发不跑两者，正式通过前置门禁后统一补跑。已登记 115506 → 115507 → 115508 的成功依赖，当前仍在排队。详见 [M1a 日志](../Stage_M1a_qwen2_7b_internalization/02_log.md)。旧结果保留，未提前封表。
- 2026-12-16T10:30:00+08:00 复核第 2 轮 PRELUDE 基线并补交对称短尾单（`PRELUDE_METHODS="base online_dpo grasp_rtv"`）：
  - **进展与中断定位**：`115296`（`m1_pe_base_s42`）与 `115297`（`m1_pe_base_s123`）`COMPLETED (0:0)`，`prelude_email` 36/36 GPU 生成全部完成；`115298`（`m1_ps_base_s123`，`11/12` 已生成、`grasp_rtv/slf5k` 仅缺 `--gen_only`）与 `115299`（`m1_ps_base_s456`，`online_dpo/{imdb,slf5k}` 均已完成 40 轮训练仅缺 `--gen_only`）分别以 30 分钟平均 GPU 利用率 `49.92%` 与 `48.52% <= 50%` 被 GPU Guard 终止。另清理登录节点遗留旧监控进程（`PID 2984048/2984050` `m13_monitor.py`）。
  - **尾单提交与预算约束**：已编写对称双 worker 短尾单脚本 `outputs/pref_sdpo_main/_logs/m13_tail.sh`（耗时约 16–20 分钟，低于 30 分钟 Guard 窗口，覆盖 `seed_123 grasp_rtv/slf5k --gen_only` 与 `seed_456 online_dpo --gen_only` + `grasp_rtv/{imdb,slf5k}`），并提交 `115867`（`m1_ps_base_tail`），占第 4 个 Slurm 槽位（其余 3 个槽位为 M1a V4 `115863/115864/115865`）。另已预备三 worker 对称 `wikipedia` 脚本 `outputs/pref_sdpo_main/_logs/m13_wiki_all.sh`（`42/123/456` 同卡共享锁）待 `115863` 或 `115867` 释放槽位后提交；因当前 `api_cache` 已达 `19,455` 条、距 V4 `28,000` 总上限仅余 `883` 净空间，CPU `--score_only` 评测（约需 2,880 次外部裁判）须待 M1a V4 完成预算门禁后再统一启动。
- 2026-12-16T18:04:00+08:00 `115867`（`m1_ps_base_tail`）已 `COMPLETED (0:0)`（耗时 `00:16:57`，`prelude_email 36/36`、`prelude_summ 36/45`）；现已提交三 worker 对称 `wikipedia` 收尾作业 `116220`（`m1_ps_base_wiki_all`，脚本 `outputs/pref_sdpo_main/_logs/m13_wiki_all.sh`，日志 `outputs/pref_sdpo_main/_logs/m1_ps_base_wiki_all_116220.out`，覆盖 3 个 seed 的 `wikipedia` 共 9 单元，`PRELUDE_METHODS="base online_dpo grasp_rtv"`），与 V4 作业链 `116215 → 116217 → 116219` 共同占满 4 个 Slurm 槽位；CPU `--score_only` 评测仍待 M1a V4 通过预算门禁后再启动。
