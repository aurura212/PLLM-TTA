# M1d 动态学生轨迹实验

2026-12-23 锁定 · Qwen2-7B-Instruct · HelpSteer2 开发集 · **待实现、未提交**

> **接手任务**　先实现并验证 F 与 G，再依照下文的算力门禁运行。B 与 E 只读复用。最终交付可复核的逐步轨迹记录、四组配对报告、成本对比和 M1e 建议。仓库目前没有 `pref_sdpo.m1d`，下文给出待实现的接口。本次交付范围为实验设计，后续执行以接手任务的授权为准。

**接手顺序**　核对 §2 的数据与资源 → 按 §3.1–3.3 实现两组并验证手算样例 → 按 §3.4 分段验收、提交、监控 → 按 §3.5 和 §4 评测、判定、归档。

## 1. 实验目标

[M1c 的固定轨迹对照](../Stage_M1c_jsd_kl_decoupling/03_conclusion.md)显示，将一半 JSD 监督从教师回答移到历史学生回答，保持任务 KL 只作用于教师轨迹，E 相对 B 的复合偏好均值提高 0.91 分，四流均值提高 1.75 分。尚不清楚直接用旧回答能否获得全部收益。

M1d 研究两个问题。第一，让每个学生按自己的学习进度写出回答，能否比共用旧回答学得更好？第二，学生已经进步之后，回放旧问题时重新作答是否值得额外的计算开销？

**用第 40 轮回放第 5 轮问题说明差别。** E 看原 D0 学生在第 5 轮写的回答。F 看自己在第 5 轮写的回答。G 在第 40 轮本次更新前重新作答。三组教师都用第 5 轮的同一份档案、置信度和教师示范，分别在实际送入损失的学生回答前缀上给出下一词分布。学生始终只看裸问题。用户反馈时间线固定，新回答不会改变之后的反馈或教师档案。

| 组 | 训练目录名 | 学生回答如何产生 | 每单元新生成的学生训练回答数 | 操作 |
|---|---|---|---:|---|
| B · Teacher-only | `Teacher` | 只有教师轨迹 JSD 和教师任务 KL | 0 | 复用 M1b |
| E · Fixed-Cached | `Mixed50JSD_TeacherKL` | 使用固定 D0 学生回答 | 0 | 复用 M1c，主基线 |
| F · Online-Cached | `OnlineCached` | 每轮第一次更新前用本组当前学生生成一次，此后按来源轮复用 | 50 | 新训 12 单元 |
| G · Online-Fresh | `OnlineFresh` | 每个优化步开始前，用本组最新学生生成本步所有回答，含当前题与历史题 | 582 | 新训 12 单元 |

主比较 **G−E** 衡量从固定回答到逐步刷新的总增益。**F−E** 检验换成本组自产的历史回答，**G−F** 检验进一步逐步刷新的价值。G−F 同时包含当轮第 2、3 步重生成和历史题重生成，不能单独归因于历史题。B 是教师轨迹 JSD 参照组，区别于 Teacher-SFT。M1d 不增加纯学生组、不改 CE 或调度、不刷新教师、不开展 M1e 分阶段训练。

## 2. 前置依赖与环境边界

### 2.1 接手前核对

先读 [仓库指令](../../../AGENTS.md)、[子项目指令](../../AGENTS.md)、[实验规范](../EXPERIMENT_RULES.md)、[M0b 运行手册](../Stage_M0b_gpu_guard/operations.md)、[M0c 离线验收](../Stage_M0c_gpu_compliance/01_instruction.md)、[M0g §3–4](../Stage_M0g_resident_batched_engine/03_conclusion.md) 和 [M1c 指令](../Stage_M1c_jsd_kl_decoupling/01_instruction.md)。M1c 作业 `122557` 已结束，研究结论支持以 E 进入本步。M1b/M1c 的实卡事前验收例外仅适用于原负载。

以下路径相对于 `PLLM-TTA/`。令 `ROOT=outputs/pref_sdpo_main`，每个单元用 `(组, 流, seed)` 唯一定位。禁止写回旧实验、重跑基线、从旧 LoRA 热启动或修改主表协议。

| 用途 | 只读位置 |
|---|---|
| 冻结 D0 监督 | `$ROOT/_m1a_v4_dev/D0_aligned/<流>/pref_sdpo/seed_<seed>/`，含 `interactions.jsonl`、`compile_history.jsonl`、`teacher_support.jsonl`、`replay_audit.jsonl` |
| D0 生产快照 | `$ROOT/_m1a_v4_dev/manifests/{119698,120293}.json`，42 对应前者，123、456 对应后者 |
| B 与 E | `$ROOT/_m1b_fixed/resume_121996/Teacher/<流>/<seed>/` 和 `$ROOT/_m1c_decouple/runs/Mixed50JSD_TeacherKL/<流>/<seed>/` |
| 训练、Anchor、开发集 | `data/helpsteer2/helpsteer2_train_queries.json`、`data/UltraFeedback_ultrachat.json`、`$ROOT/_m1a_v4_dev/manifests/dev.json`。复用 V4 划分和排除表，禁止对正式 447 题生成、打分或选型 |
| 本地权重 | `/data/zhujiajun/LLM/` 下的 `Qwen2-7B-Instruct` 与 `ArmoRM-Llama3-8B-v0.1`，核对 tokenizer、配置及索引引用的全部分片 |

交接时已核对两套权重各 4 个非空分片，B/E 各 12 个 R50 和 48 个中间评测，12 对 D0/E 的回放记录一致。执行时仍需重验。以下为锁定文件的 SHA-256，任何不符先查数据来源。

```text
e2b7208dd84eab00a3b9379efaa4e95edf72388eae83c8617e8dfd2434eb8068  _m1a_v4_dev/manifests/dev.json
ba7ca43a660d4112ffdace4dd594e17dc9917edc2e214bd63bb70b930f08e3a0  _m1b_fixed/audit_four_prod.json
aa4a5f3bc2488a025ccb65161aa7ad7748b3cbb3fa664883b37825073fb1ae57  _m1b_fixed/report.json
2441fa1988025ec6ca6d0ec7e81ec3dff62b344c282b8cbace4f864f40b32301  _m1c_decouple/audit.json
5ee187f246400717a9c98374e41900080e54eebe9fc05732e816fc562316baf3  _m1c_decouple/report.json
```

### 2.2 范围和资源预算

- 四流 `hs2_creative`、`hs2_concise`、`hs2_creative_concise`、`hs2_formal_concise`，配对种子 42、123、456。新增 2 × 4 × 3 = **24 单元、3,600 次参数更新**。隔离验收不计入正式样本。
- 外部 API 上限 **0 次**。不调用用户模拟器、在线编译器或外部裁判。禁止把空反馈、模拟回包或当前学生回答当作新的偏好证据。
- 单张 H100 80GB。规划上限为独立验收 1 卡时、正式阶段累计 8 卡时（含恢复），执行时与已授权额度、项目剩余预算取最小值。计入所有尝试。M1c 实耗约 1.69 卡时，M1d 需额外生成 F 的 600 条和 G 的 6,984 条训练回答，不能直接套用 M1c 耗时。用验收吞吐估算余量，超限先报告，禁止缩减 G 刷新频率或减少种子。
- 2026-12-23 10:58 CST 核查，`/data`、`/data2` 分别可用 452G、70T，个人占用 50G、633G。输出软链落在 `/data2/zhujiajun/PLLM-TTA_outputs`。M1c 占 28G，本步按正式 55G、验收和临时产物 25G 合计预留 80G。每次提交前重做下文容量检查，个人预计占用不得超过 300G / 3TB，目标盘可用 ≥30G 且 ≥预计新增量的两倍。

## 3. 具体执行方案

### 3.1 冻结训练契约

| 项目 | F、G 共同设置 |
|---|---|
| 初始化 | 每个单元独立从 `qwen2_7b` 开始，bf16，注入前设置该 seed，七投影 LoRA，r=8、alpha=16、dropout=0.05。初始化、每槽 RNG 与 E 对齐 |
| 训练 | `pref_sdpo`，V4，`historical_aligned`，每流按对应 D0 前 50 轮，3 步/轮。AdamW 5e-5、weight decay 0.01、grad clip 1.0，10 步 warmup，余弦降至峰值的 0.2，按 150 步调度 |
| 样本 | 每步当前题 1 条，历史题最多 3 条。按 D0 原顺序及槽位取样，保持逐步 Anchor 一致。来源轮 k 的教师文本、档案和置信度始终成套使用 |
| 蒸馏 | `teacher_support_weight=0.5`，`task_kl_scope="teacher_only"`，`jsd_scale=2.0`，Top100，`weighting="uniform"`，`beta_kl=0.015`，`beta_anc=0.03`，其余沿用 [M1c 的 E 组](../../pref_sdpo/m1c.py) |
| 学生作答 | 默认系统模板 + 裸问题，仅激活本组本槽 LoRA。eval 模式、无梯度、`do_sample=False`、`num_beams=1`、`max_new_tokens=256`，与 D0 的 EOS、解码、再分词对齐。生成后恢复训练模式和槽位 RNG |
| 教师监督 | 冻结基座关闭 LoRA，按来源档案条件化，分别在固定教师回答与本次学生回答上提供目标分布。对每条回答，师生使用相同的回答前缀，对齐含 EOS 的响应 ID。禁止挪用 D0 学生前缀的 logits。教师不重写示范 |

对来源轮 $k$，沿用 E 的单样本目标 $2c_k(0.5J_T+0.5J_S)+0.015K_T$，按原批内归约后每步加入一次 $0.03K_A$。$K_T$ 只在教师轨迹计算，$K_A$ 是独立 Anchor 正则。禁止改成学生 KL、SFT、随机采样或可变权重。

### 3.2 每一步怎样执行

1. 设轮次 `r=1..50`，轮内 `attempt=0,1,2`。当前模型版本 `v=3*(r-1)+attempt` 表示已完成更新数，本次 `optimizer_step=v+1`。按冻结计划取 `[当前, 历史…]`，保留来源轮 k、顺序、置信度和教师监督。逐次验证与 D0 的 `(round, attempt, slot, source_round, optimizer_step)` 一致。
2. **F** 在 `attempt=0` 为当前题生成唯一回答，按单元和来源轮归档。整轮三步以及后续所有回放都用这份回答。来源轮 k 的生成版本恒为 `3*(k-1)`。缺缓存时中止，禁止回退到 D0。
3. **G** 先拿到本步批次，再用版本 v 的学生为批内每条记录各生成一次。在临时样本副本上替换 `student_rollouts`，传给本步损失。下一步先完成上一步更新，再生成。即使同一个问题连续出现也不复用。不能提前生成整轮三步、只刷新历史题、只刷新当前题或覆盖冻结记录。
4. 两组各自在本组的更新前版本 v 上计算本步梯度，执行一次优化器和调度器更新。生成不推进训练 RNG，尤其不能额外消费回放和 Anchor 抽样的随机数。保持历史池每轮追加一次。保留 E 的十轮存盘频率。
5. **手算验收例**　R1 三步只见当前题。F 生成版本依次为 `0,0,0`，G 为 `0,1,2`。R2 三步各见当前题和 R1。F 每步使用版本 `[3,0]`，G 三步分别用 `[3,3] [4,4] [5,5]`。前两轮合计 9 次样本使用，F 仅生成 2 条，G 生成 9 条。相同版本表示同一单元内的参数快照，不能跨组共享回答。

### 3.3 实现与审计清单

- [ ] **入口和输入。** 新增 `Pref-SDPO/pref_sdpo/m1d.py`、`Pref-SDPO/tests/test_m1d.py`。参考 [m1b.audit](../../pref_sdpo/m1b.py) 和 [m1c.units / verify_train](../../pref_sdpo/m1c.py)。复核 D0 生产指纹、50 个教师缓存键、输入与回放、150 个 Anchor 抽样、B/E 训练与评测完整性。重算基线，B 的 2D / 四流应四舍五入为 65.95 / 67.92，E 为 66.86 / 69.67。将指令、源码快照、基线与输入哈希、24 单元清单、解码配置和预算写进独立 `audit.json`。提交与执行时重新比对，失败不覆盖旧清单。
- [ ] **动态生成。** 在 [resident_engine.py](../../pref_sdpo/resident_engine.py) 的固定监督校验、`_prepare_next_round`、`need_update` 和断点恢复路径接入 F/G。冻结分支原来会复制 D0 学生回答，普通 `need_student` 分支会触发反馈流程，均不能原样沿用。新增受限模式，复用教师读取和批量生成原语，跳过新用户请求和档案编译。D0 学生文本仅用于诊断。原 B/C/E/D50 的执行语义和旧断点指纹保持不变。
- [ ] **正确合批。** 用 [v4.run_training](../../pref_sdpo/v4.py)、常驻引擎、[batched_ops](../../pref_sdpo/batched_ops.py) 和 `batch_lora_adapters`。每个 seed 可将四流 × 两组作为 8 槽。按可执行的优化步收集待生成项并按槽位还原，G 同槽多题绑定同一适配器。不得在现有逐槽更新循环里串行逐题生成。保留双波次调度能力，零 API 不模拟等待。微批 3072 tokens / 8 序列，冻结切片 `.clone()` 并释放整段 logits，训练期不常驻 ArmoRM、不高频清显存。
- [ ] **逐步证据。** `interactions.jsonl` 每轮记录首次生成的当前回答；G 该字段只用于追溯。保留原 `replay_audit.jsonl` 与 D0 逐行一致，另写 `student_generations.jsonl`（唯一生成 ID、单元、来源轮、生成版本、文本、token 数、EOS、哈希）及 `student_usage.jsonl`（每次使用的回放键、生成 ID、更新前版本、实际送入损失的回答哈希、是否重用、策略滞后步数）。滞后 = 使用前版本 − 生成版本。F 允许复用同一 ID，G 要求每次新 ID 且滞后为零。贪心解码可产生相同文本，不能用字符串是否变化判断是否重新生成。
- [ ] **断点与成本。** 输出至 `$ROOT/_m1d_dynamic_student/runs/<训练目录名>/<流>/<seed>/`。保留标准训练、评测和检查点文件。每 10 轮及安全暂停时原子提交完整轮次，恢复 LoRA、优化器、调度器、各槽 RNG、回放池、F 缓存、日志游标和预算。按已提交轮次截断未完成尾部，G 不复用未提交回答；单列中断重算成本。按组记录有效生成数、实际新 token、生成耗时及训练耗时，合批共用卡时只报作业实际总量或注明分摊算法。
- [ ] **测试。** 用能区分槽、来源轮和版本的 CPU 假模型走通前两轮手算例、R4 满批与 R50 计数、不同 seed 配对、暂停恢复与不中断运行一致。测试拒绝跨槽串答、旧策略冒充新生成、D0 回退、教师错版、Anchor 漂移、空答、调用模拟用户、学生 KL 非零或漏记、错评测缓存，以及未监管、失效监控、缺锁、错误负载和失配验收证明。不得弱化 M1b/M1c 原有测试。

### 3.4 执行顺序和命令

**第一步，建日志并离线检查。** 接手并实际开工时创建 `02_log.md`。在仓库根执行，先完成上面的实现和测试。下面的 `m1d` 子命令是本阶段需要实现的接口，其他命令沿用仓库。每一段检查通过后才能进入下一段，不要整篇串成自动提交脚本。

```bash
cd /data/zhujiajun/PLLM-TTA
set -euo pipefail
export PATH="$HOME/.conda/envs/tpop/bin:$PATH"
export PYTHONPATH="$PWD/Pref-SDPO:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=outputs/pref_sdpo_main
OUT="$ROOT/_m1d_dynamic_student"
mkdir -p "$OUT"
git rev-parse HEAD
git status --short
df -h /data /data2
du -sh /data/zhujiajun /data2/zhujiajun
find Pref-SDPO/scripts -name '*.sh' -print0 | xargs -0 -n1 bash -n
python -B -m pref_sdpo.gpu_compliance
"$HOME/.conda/envs/verl/bin/pytest" Pref-SDPO/tests -v --tb=short | tee "$OUT/pytest.log"
python -B -m pref_sdpo.m1d audit
python -B -m pref_sdpo.bench_stage estimate --model qwen2_7b --stage all \
  --num-samples 200 --max-new-tokens 256 --output "$OUT/estimate.json"
```

要求零违规、零失败、零跳过，核对估算与实际负载差异。新增代码必须进入提交快照。工作区已有未提交改动，记录源码指纹，保留原改动。每次提交前复查容量、同名运行任务、快照、`jobs.json` 与剩余预算，使用文件锁避免重投。作业输出 `$OUT/job_%j.log`。

**第二步，独立实卡验收。** 新增验收负载 `qwen2_hs2_m1d_qual` 和正式负载 `qwen2_hs2_m1d`。在获准执行 GPU 工作的前提下，在 `gpu_guard.py`、`gpu_submit.py` 中按 M0b/M0c 对接精确命令、验收专用限时、`qualification_for` 映射、观察结束信号和证明校验。只让验收入口执行隔离实测。M1c 的短前缀分支会主动报 `Observation too short`，不能原样复制。参考 [M1b 的观察与签发逻辑](../../pref_sdpo/m1b.py) 和 [GPU Guard](../../pref_sdpo/gpu_guard.py)，覆盖 F/G 的 8 槽真实更新、保存恢复和短开发集生成评分，预排足够的独立训练前缀供连续观察。产物仅存验收作业隔离目录，禁止复用到正式训练。

```bash
python -B -m pref_sdpo.m1d submit-qual
```

记录返回值为 `QUAL_JOB`。待作业结束，核对连续观察 ≥45 分钟、采样覆盖 ≥99%、平均利用率 ≥65%、任一完整 30 分钟窗口利用率 ≥60%、显存 ≥26,624 MiB、退出码 0，无强杀、OOM 或质量失败。验收不足时保留证据并停止。先用下列第一条命令读取报告，仅在通过后执行其余两条。

```bash
python -B -m pref_sdpo.gpu_guard report --job-id "${QUAL_JOB:?填入验收作业号}"
python -B -m pref_sdpo.m1d accept --job-id "$QUAL_JOB"
PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.gpu_guard preflight --profile qwen2_hs2_m1d
```

**第三步，正式运行。** 提交器和执行端均须核实证明对应当前负载、快照和输入。所有验收、正式和恢复作业只通过 `gpu_submit.submit_job`、`gpu_scheduler.Task/schedule`，先 `require_gpu_guard` 后在 `GpuSlot` 内计算。禁止直接提交 Slurm、冒用其他负载证明、空算或占位。每 5 秒采样，保留 Guard 资源阈值，首个完整窗口复核利用率、显存与 F/G 进度。监控文件用 `gpu_guard.read` 读取。

```bash
df -h /data /data2
du -sh /data/zhujiajun /data2/zhujiajun
PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.m1d submit
```

记录正式作业号为 `JOB`。运行中用 `python -B -m pref_sdpo.gpu_guard status --job-id "$JOB"`。完成后生成报告，`m1d report` 仅读已落盘的结果，禁止触发补训或补评。

```bash
python -B -m pref_sdpo.gpu_guard report --job-id "${JOB:?填入正式作业号}"
python -B -m pref_sdpo.m1d report
```

### 3.5 开发评测和结果表

1. 训练完成后按 [V4 批量评测](../../pref_sdpo/v4_gpu.py) 和 M1c 路径执行，fp32 合并 LoRA，生成批量上限 200、ArmoRM 评分批量 64。学生评测禁止注入偏好。按批记录并校验题目 ID、顺序、checkpoint、生成参数、源码与评分缓存指纹，跨组禁止串用。偏好属性仅用于评分。
2. R10/20/30/40 各评同一开发集前 50 题，R50 评全 200 题，共新增 96 个曲线评测和 24 个主评测，合计 9,600 条回答。学习曲线 R50 只取完整评测的前 50 题，复用 `m1b.learning_curve` 的 AUC。主表只用 R50 全量。
3. 以 ArmoRM IF × 100 为分值。每个 seed 先逐流计算配对差，再取两条复合流等权均值 `2D` 和全部四流等权均值 `4Mean`，最后汇总三个 seed 的均值、样本标准差和正向个数。按 ID 配对，不拼不同 seed、不把题数当作独立训练重复。固定报告 G−E、F−E、G−F、F−B、G−B、E−B，核对每个配对单元 G−E = (G−F) + (F−E)。
4. 输出 `$OUT/report.json` 和逐单元明细，含基线出处、每条流和每个 seed、质量门禁、差值、曲线、成本和例外。按当前题/历史题分别汇总策略滞后、学生 JSD、与同来源 D0 回答的完全相同率和 token 重叠率，报告 EOS、截断率、长度及长度控制敏感性。token 重叠以同一 tokenizer 去特殊符号后的多重集 F1 计。轨迹差异仅作机制线索，不替代主指标。需要对齐教师质量时复用固定教师回答的可核验同题评分，缺失标为未测，不擅自新发评审请求。

## 4. 验收、止损与下一步

### 4.1 完整性硬门槛

- 逐单元核验 50 轮、150 次实际 optimizer 和 scheduler 更新、150 条步记录、582 条样本使用记录（150 当前 + 432 历史）。公式为 `3 × (1 + 2 + 3 + 47 × 4)`。F 为 50 个生成 ID，G 为 582 个，全部可从使用记录追溯。教师与来源档案同版，Anchor/回放完全匹配，F 滞后为 `v-3*(k-1)`，G 滞后为 0。验证损失分支真实启用、数值有限、`loss_kl_student` 字段存在且严格为 0，缺字段不能按零处理。
- 训练及 R50 禁止空答、NaN、思考泄漏、跳步、偏好提示泄漏和外部 API。R50 需 200 道完整同题评分，`hs2_concise` 的 EOS 停止率 ≥0.10。中间曲线逐点校验，沿用 M1c 的唯一例外类别，只有单点至多 2 条可追溯的自然 EOS 空答可在逐项复核后显式登记，保留原始数据和评分，其他异常一律停止。不得删题、按结果筛选种子、替换基线或降低门槛。

### 4.2 预设判据

始终以 **R50 的 2D** 为主要判断依据。按未进一步舍入的配对差判定。对 G−E、F−E 和 G−F 分别使用以下增量标准，优先报告 G−E，不根据数据更换主对照。

- **支持增量**　平均 2D ≥ +0.50 分、至少 2/3 种子 2D 正向、4Mean 不下降、任一单流平均下降不超过 1 分，且完整性通过。
- **支持整体实用收益**　候选组相对 B 的 2D ≥ +1.00 分，其他方向和退化约束相同。单独列出，不能以 4Mean 达标替代 2D。未通过的比较报告证据不足或实测退化，不把小差值解释为等价。
- **交给 M1e 的决策**　若 G−E 和 G−F 均支持且 G 对 B 达标，推荐逐步刷新。若 F−E 和 F−B 达标而 G−F 未达标，优先推荐成本较低的 F。若只有 G−E 达标，保留总增益结论，拆分机制仍待验证。两种动态方案均无明确增益时保留 E 作为下一步参考，先核对策略滞后、回答重合、生成预算和截断。报告中的建议不自动触发 M1e。

### 4.3 异常与交接

- 先定位输入指纹、轨迹来源和模型版本，再查采样与 RNG、训练数值、评测缓存和监控记录。异常保留原始现场。暂停或退出 75 时禁止自动重投。先用 `python -B -m pref_sdpo.gpu_guard resume --job-id "$JOB"` 只读核验清单、断点和版本。结合账本检查风险改善、剩余时限和质量门禁，经人工确认后才通过已核验的阶段恢复入口续跑（实现 `python -B -m pref_sdpo.m1d resume --job-id "$JOB" --submit`，内部启用引擎 `resume=True`）。缺有效清单、指纹变化或质量失败时停止，不修改旧指针强行恢复。
- 开始执行后按下表向 `02_log.md` 逐次追加，记录失败尝试和恢复依据。只有全部结束或正式止损后才创建 `03_conclusion.md`。附全表、逐条验收、生成与 GPU 成本、失败记录、研究局限、下一步建议和原始报告链接。缺配对数据时不发布完整比较。

| 时间（CST） | 步骤、命令与作业号 | 环境、版本、快照及磁盘 | 输出位置与实测进度 | 已耗卡时、token、API | 异常、处理及下一步 |
|---|---|---|---|---|---|
| 逐次填写 | 实现 / 离线 / 验收 / 正式 / 恢复 / 报告 | 首次完整记录，后续记录变化 | 含 F/G 完成数与监控摘要 | 标注实际值与剩余预算 | 未完成部分及原因 |
