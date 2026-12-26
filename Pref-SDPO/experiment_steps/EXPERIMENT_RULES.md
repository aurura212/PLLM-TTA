# `Pref-SDPO` 实验宏观约束与执行规范（EXPERIMENT RULES）

> **生效范围**：本规范适用于 `PLLM-TTA/Pref-SDPO/experiment_steps/` 下的全部实验阶段（主表实验 `Stage M0–M4` 及后续消融、机理分析实验）。
> **单一事实来源（SSOT）**：方法设计与工程接口契约以 [`technical_design.md`](../plan/technical_design.md) 为准，主表结构、数据集划分、基线预算与指标口径以 [`main_table_experiment_plan.md`](../plan/main_table_experiment_plan.md) 为准。若实验过程中发现需要修订设计，须先同步更新 `plan/` 下对应文档，并在当步日志或结论中写明变更原因。

---

## 一、实验步目录结构规范

### 1.1 核心铁律：先建目录，后做实验
任何实验步在编写该步专项脚本或启动算力/API 运行前，**必须先在 `experiment_steps/` 下建立对应实验步文件夹并锁定实验指令**。严禁“先跑再补”或无指令直接盲跑。

### 1.2 文件夹命名规范
- 主表阶段：`Stage_M<编号>_<简短英文主题>/`
  - 示例：`Stage_M0_infra_and_smoke/`、`Stage_M1_qwen2_7b_main/`、`Stage_M2_qwen3_8b_main/`、`Stage_M3_llama31_8b_main/`、`Stage_M4_bench_stats_and_table1/`
- 子阶段 / 消融 / 专项实验：`Stage_M1a_<主题>/`、`Stage_A<编号>_<主题>/` 等，保持字典序可追踪。

### 1.3 固定“三件套”文件清单
每个实验步文件夹内固定维护且仅要求以下三个核心 Markdown 文档：

| 文件名 | 中文角色 | 创建时机 | 核心职责 |
|---|---|---|---|
| `01_instruction.md` | **实验指令** | **实验开始前**生成并锁定 | 明确本步要达成的目标、前置条件、具体执行步骤、参数与命令、验收门槛 |
| `02_log.md` | **实验日志** | **实验启动后**创建，过程增量追加 | 如实记录已完成内容、运行环境、中间数据、异常现象与排查过程 |
| `03_conclusion.md` | **实验结论** | **实验完全结束后**生成 | 陈列本步全部最终实验数据、逐项判定验收门槛、给出结论并决定下一步实验方向 |

### 1.4 产物与日志分离原则
- 大体积产物（LoRA 权重、`interactions.jsonl`、`compile_history.jsonl`、`train_summary.json`、API 缓存及完整终端 stdout/stderr 日志）统一落盘至：
  - 正式主表产物：`PLLM-TTA/outputs/pref_sdpo_main/{backbone}/{dataset}/{method}/seed_{s}/`
  - 冒烟/调试产物：`PLLM-TTA/outputs/pref_sdpo_main/_smoke_m0/`（禁止混入正式评测输出目录）
- `experiment_steps/` 内仅存放轻量结构化文档、关键结果汇总表与产物路径指针，不直接复制大体积日志或原始样本缓存。

---

## 二、三文件生命周期与编写标准

### 2.1 `01_instruction.md`（实验指令）
必须在实验启动前完成编写，且必须包含以下四个部分：
1. **实验目标（Objective）**：清晰界定本步要验证的核心假设、工程交付物或主表单元范围。
2. **前置依赖与环境边界（Prerequisites & Constraints）**：前置阶段结论依赖、本地数据集/模型权重路径核查、算力与外部 API 预算上限，以及**磁盘容量与配额预估**（记录 `df -h /data /data2` 可用空间、`du -sh /data/zhujiajun /data2/zhujiajun` 当前占用，确保 **`/data/zhujiajun` ≤ `300G`**、**`/data2/zhujiajun` ≤ `3TB`**，并标注预期新增 checkpoint/日志体积与安全余量）。
3. **具体执行方案（Execution Plan）**：分步列出待实现的模块/脚本、固定超参、随机种子、CLI 启动命令与断点参数、输出路径规范。
4. **退出验收门槛（Go / No-Go Criteria）与止损策略**：可量化的通过标准，以及触发失败时的排查顺序与回退机制。

### 2.2 `02_log.md`（实验日志）
仅在实验真正开始执行时创建，随实验推进按时间线追加更新，**严禁提前虚构数据，也严禁事后抹除失败记录**。必须包含：
1. **执行环境与元信息**：启动时间、GPU 型号/数量、Conda 环境、`git rev-parse HEAD`（或工作区脏状态说明）、实际输出目录。
2. **已完成内容进度追踪**：对照 `01_instruction.md` 的子步骤逐项记录完成状态与耗时。
3. **过程数据与中间指标**：各子任务运行产生的关键过程数据（如单测通过数、loss 趋势、编译探针 `(M_adv, M_ent, M_ctrl)`、缓存命中率、中间检查点指标）。
4. **异常现象、排查与修复记录**：记录任何报错、OOM、格式异常、数值偏差及对应的根因定位与修复方式。

### 2.3 `03_conclusion.md`（实验结论）
**严格禁止在实验尚未全部结束前提前生成 `03_conclusion.md`。** 仅当本步所有计划实验完成（或触发止损正式中止）后编写，必须包含：
1. **全部最终实验数据总表**：完整列出本步所有运行单元的最终指标（含 3-seed `Mean ± Std`、统计检验值、Token/延迟开销等），并与 `outputs/` 下的原始汇总文件一一对应。
2. **Go / No-Go 验收门槛逐项判定**：逐条对照 `01_instruction.md` 的门槛给出「通过 / 未通过」结论及实测数据支撑。
3. **核心结论与机理解读**：归纳本步验证成立或不成立的规律、正交/冲突维度表现、异常现象的深层解释。
4. **下一步实验方向决策**：明确给出决策结论（如 `批准进入 Stage M(k+1)` / `局部重跑` / `修改技术方案并退回规划`），并写明下一阶段必须继承的锁定配置、注意事项与风险提示。

---

## 三、全局工程与科研硬约束（红线）

所有实验步均无条件遵守以下红线，违反任一条即判定该实验步无效：

1. **严格零入侵原则**：
   - 严禁修改既有基线代码：`imple_armo.py`、`model.py`、`judger.py`、`rm_eval.py`、`tpop2/*` 与 `tta_sdpo/*`。
   - 所有新增实现与测试代码严格置于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`。
2. **三方跨家族隔离与数据防泄漏红线**：
   - **角色隔离**：本地策略/自教师/记忆编译（`Qwen2-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`）、在线模拟用户（跨家族闭源模型如 `openai/gpt-6.1-sol`）、独立评测裁判（`ArmoRM-Llama3-8B-v0.1` 及第三家族模型如 `deepseek/deepseek-v4.1-flash-1017`）严禁同源混用。
   - **训练/测试零重叠**：`PRELUDE` 按每用户 150 条切片严格隔离训练与留出测试集；`HelpSteer2` 仅从 `helpsteer2_train_queries.json`（8,669 条）抽样训练，统一在 `helpsteer2_val_queries.json`（447 条）评测；Anchor KL 仅从 `UltraFeedback_ultrachat.json` 抽样。
   - **零偏好提示契约**：`Base`、`Online-DPO`、`Teacher-SFT`、`GRASP-RTV` 与 `Ours (Pref-SDPO)` 在推理与测试期严禁在输入 Prompt 中注入任何偏好描述或用户属性标签。
3. **三基座对齐与随机种子铁律**：
   - 主表所有实验固定使用三独立随机种子 `seed ∈ {42, 123, 456}`。
   - `Qwen3-8B` 对话模板**必须强制设置 `enable_thinking=False`**，并断言输出无 `<think>` 泄漏。
   - `Llama-3.1-8B-Instruct` 必须动态基于 `tokenizer.eos_token_id` 识别 `<|eot_id|>`（无尾随 `\n`），严禁硬编码 `<|im_end|>`。
   - 所有参数化方法保持公平统一预算（全层 `q/k/v/o/gate/up/down_proj` LoRA `r=8, alpha=16.0, dropout=0.05`、`lr=5e-5`、`steps_per_round=3`、`replay_k=3`、推理前 `merge_lora_fp32`）。
4. **API 缓存与断点续跑纪律**：
   - 外部 API 调用必须按 `(model, prompt_hash)` 写入本地 JSON 缓存；
   - 在线训练每 10 轮落盘完整断点状态并支持 `--resume` 幂等恢复；
   - 裁判 API 评测脚本一律在 CPU 节点异步执行，不空占 GPU 卡时。
5. **阶段推进门禁**：
   - 前一实验步未完成 `03_conclusion.md` 且未通过全部 Go/No-Go 门槛前，不得启动下一实验步的大规模算力或付费 API 运行。
6. **Slurm 分区与 GPU 资源选择红线**：
   - 任何作业申请 GPU、CPU、内存或指定节点/分区时，必须严格遵守第五节《Slurm 分区设置与 GPU 资源选择规范》：**实验前的验证**（功能验证、冒烟测试、短程试跑与交互式调试）**统一选用 `debug` 分区显卡**（`gpu05` 4×40G MIG 小卡，允许交互，≤ `10 核/GPU`、≤ `120G/GPU`），避免占用正式 80G 卡；正式批处理训练/评测与 80G 满载验收使用 `gpu` 分区（`gpu[01-03, 05]`，其中 `gpu05` 仅 6 卡，≤ `11 核/GPU`、≤ `125G/GPU`，禁交互）；`gpu_heavy`（`gpu04`）**仅允许 8 卡批处理任务**；`cpu`（≤ `4 核` / `40GB`）与 `cpu_heavy`（≤ `48 核` / `48GB`）严禁申请 GPU。

---

## 四、主表实验步总索引

| 阶段 | 实验步文件夹 | 目标概要 | 当前状态 |
|---|---|---|---|
| **Stage M0** | [`Stage_M0_infra_and_smoke/`](Stage_M0_infra_and_smoke/01_instruction.md) | 基础设施模块实现、CPU 单测、0-API 记忆架构二选一裁决（选项 A vs 选项 B）、三基座 5 轮 0-API 冒烟与 `merge_lora_fp32` 校验 | **已完成（G1–G7 全项 PASS，锁定 `evidence_dual_store`，见 [`03_conclusion.md`](Stage_M0_infra_and_smoke/03_conclusion.md)）** |
| **Stage M0b** | [单卡 GPU 资源验收](Stage_M0b_gpu_guard/01_instruction.md) | M1 内部整改，适用于后续主表及消融 | 依照 [运行日志](Stage_M0b_gpu_guard/02_log.md) 和对应负载的验收记录放行 |
| **Stage M0c** | [GPU 合规门禁](Stage_M0c_gpu_compliance/01_instruction.md) | 开发指令、统一提交、静态检查与运行时校验 | 见 [离线验收记录](Stage_M0c_gpu_compliance/02_log.md) |
| **Stage M0d** | [单卡效率优化与复验](Stage_M0d_gpu_efficiency/01_instruction.md) | Qwen2 HS2 方案 C，独立单次 1 卡时 | 新路径 55%/53%，目标 65%/60%，禁止自动续投 |
| **Stage M0e** | [训练分叉诊断](Stage_M0e_gradient_diagnosis/01_instruction.md) | 单卡短程重复与历史配对 | 仅诊断，不放行正式训练 |
| **Stage M0f** | [训练复现与语义校验](Stage_M0f_reproducibility_semantics/01_instruction.md) | 离线回放、同卡三轮、双流 50 轮 | 独立资格，不恢复正式实验 |
| **Stage M0g** | [单卡常驻多槽位合批引擎](Stage_M0g_resident_batched_engine/03_conclusion.md) | 单卡常驻多槽位、`torch.bmm` 合批、2-wave API 重叠与高利用率防强杀验证 | **已总结封档（PRELUDE 74%–76% 零事件；6 条高利用率硬约束已固化）** |
| **Stage M1** | [`Stage_M1_qwen2_7b_main/`](Stage_M1_qwen2_7b_main/01_instruction.md) | 主参考基座 `Qwen2-7B-Instruct` 全表（7 方法 × 6 子流 × 3 seeds） | **指令已就绪 / 待执行** |
| **Stage M2** | `Stage_M2_qwen3_8b_main/` | 跨代基座 `Qwen3-8B` (`enable_thinking=False`) 全表 | 待 M1 验收后创建 |
| **Stage M3** | `Stage_M3_llama31_8b_main/` | 跨家族基座 `Llama-3.1-8B-Instruct` 全表 | 待 M2 验收后创建 |
| **Stage M4** | `Stage_M4_bench_stats_and_table1/` | 统一延迟/Token 测速、2D 盲评胜率、Bootstrap 95% CI 与 Table 1 封表 | 待 M3 验收后创建 |

---

## 五、常见中断故障排查与防中断工程规范

### 5.1 常见中断类 Bug 与标准解决方案

| 类别 | 典型中断现象与根因 | 标准解决方法（强制执行） |
|---|---|---|
| **GPU 显存溢出** | 单卡双 worker 并发在长文本（如 PRELUDE）前向/反向阶段叠加峰值导致 `CUDA OOM` | 开启 `--gradient_checkpointing`（`use_reentrant=False` + `enable_input_require_grads()`）；导出 `PREF_SDPO_GPU_LOCK` 通过 `GpuSlot` 互斥 GPU 计算阶段并在交接时 `empty_cache()`；设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；长文评测 `--eval_batch_size` 收紧至 `16` |
| **集群 GPU Guard 强杀** | 30 分钟平均计算利用率或平均显存过低，包含 API 等待、串行加载及单侧收尾 | 按 [M0b 手册](Stage_M0b_gpu_guard/operations.md) 启用每作业一个监督器、动态队列与安全暂停。单独核验两项均值，双 worker 和显存峰值均不能替代持续监控。 |
| **常驻多槽位高利用率标准（M0g）** | 单方法或单卡流数不足、`bs=1` 串行微批、常驻 `ArmoRM` 争用显存、或循环内频繁 `empty_cache()` 导致显存跌破 `24,576 MiB` | **强制使用 `pref_sdpo.resident_engine`**：HS2 `--num_slots 8` / PRELUDE `--num_slots 6`（单方法通过多流/多用户/多种子凑满并发槽位）、`max_tokens_per_microbatch=3072`、2-wave API 重叠、禁止训练期常驻 `ArmoRM` 与循环内高频 `empty_cache()`；状态读取统一走 `gpu_guard.read()` |
| **Slurm 墙钟超时** | 逐条 `batch=1` 推理或单作业单元过多触发 `TIMEOUT` | 推理/探针前向尽量改用批处理（左填充生成 / 右填充前向）；每 10 轮及每个单元落盘完整状态，启动脚本校验 `train_summary.json` 实现幂等跳过与 `--resume` |
| **计算节点代理缺失** | 计算节点无法直连外网，`TPOP2_HTTPS_PROXY` 未注入导致 `proxy=off` + `Connection refused` | GPU 脚本统一在 `source scripts/env_api.sh` 前从 `scripts/.api_proxy_token` 自动注入 `TPOP2_HTTPS_PROXY`（严禁打印密钥），并在 `SLURM_JOB_ID` 非空时校验代理非空；客户端使用 `DefaultHttpxClient(..., trust_env=False)`；提交前检查 `api_proxy.py` 在线 |
| **API 限流与空/异常回包** | 网络抖动、上游限流或 `max_tokens` 过小（如 `64`）导致返回空文本或不可解析输出 | 内置指数退避重试（`max_retries=4`）与内容哈希原子共享磁盘缓存；推理型裁判留足 `max_tokens`（`1024`）；区分合法 `No` 与格式异常，训练启用 `--require_valid_feedback` 拒绝缓存异常回包 |
| **JSONL Unicode 断行** | 原始文本含 `\u2028` 等 Unicode 行分隔符，使 `str.splitlines()` 切碎 JSON 行 | 解析 JSONL 一律按物理换行逐行迭代（`for line in handle:`），禁止使用 `str.splitlines()` |
| **多基座模板与 EOS 不匹配** | `Llama-3.1` 尾随 `<|eot_id|>` 无 `\n`、`Qwen3` 默认 `<think>` 泄漏或 `pad_token_id=None` | 统一通过 `templates.py` 动态识别 `model_family`、补齐 `pad_token_id`、`Qwen3` 强制 `enable_thinking=False` + 泄漏断言，并以 CPU 单测锁定对齐 |
| **线程爆炸 `RLIMIT_NPROC`** | PyTorch/NumPy/OpenBLAS 默认按物理核数开线程触发登录节点或容器进程数上限 | 所有命令与脚本固定导出 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false` |
| **并发写坏与旧产物污染** | 多进程并发写缓存；或切换实验协议（如 V1 → V2）未归档旧目录导致 `--resume` 误跳/串轮 | 共享缓存采用单请求独立文件 + `.tmp` 原子 `replace`；`--resume` 按 `last_completed_round` 去重截断 `interactions.jsonl`；切换协议前必须先 `mv` 归档旧产物 |
| **磁盘空间写满（`ENOSPC`）或超配额** | `/data` 写满（如 `119258` 遇 `500G/500G`）或用户目录超配额（`/data/zhujiajun` `300G`、`/data2/zhujiajun` `3TB`）导致无法写 checkpoint、`summary.json` 或 traceback，作业静默异常退出 | 提交前必须执行 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun` 评估当前占用、可用空间与预期增量（**`/data/zhujiajun` ≤ `300G`**、**`/data2/zhujiajun` ≤ `3TB`**，且安全余量 ≥ 30 GB、`≥` 预估增量的 2×）；不足或逼近配额时优先清理离线压测临时 `*.pt`（保留 `summary.json`/`samples.csv`/`qualified/*.json`）、`_smoke_*` 或经确认的旧废弃 `_archive_*` |
| **环境与离线权重不匹配** | `tpop` 与 `verl` 环境依赖不同、Python 3.10 f-string 反斜杠报错、计算节点无网拉 HF | 统一 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 与本地权重路径；核心包避免非标三方依赖；每次改脚本跑 `bash -n`，改代码跑 `verl/bin/pytest Pref-SDPO/tests -v` |

### Slurm 分区设置与 GPU 资源选择规范（强制）

选择与申请 GPU/CPU 资源时，所有脚本、提交器调用与实验指令必须严格符合集群 Slurm 分区配置要求：

| 分区 | 节点列表 | 单节点规格 | CPU 限额 | 内存限额 | GPU 限额 | 备注 |
|---|---|---|---|---|---|---|
| `gpu` | `gpu[01-03, 05]` | `8 [gpu01-03] / 6 [gpu05] * Tesla H100 80G NVLink, 96C192T, 2T内存` | 默认 `11核/GPU`，最高 `11核/GPU` | 默认 `125G/GPU`，最高 `125G/GPU` | 最低 `1GPU/Job`，最高见 QOS | `gpu05` 节点为 6 卡，**不允许提交交互式任务** |
| `gpu_heavy` | `gpu[04]` | `8 * Tesla H100 80G NVLink, 96C192T, 2T内存` | 默认 `11核/GPU`，最高 `11核/GPU` | 默认 `125G/GPU`，最高 `125G/GPU` | 最低 `1GPU/Job`，最高见 QOS | **仅允许 8 卡任务**，**不允许提交交互式任务** |
| `cpu` | `gpu[01-04]` | `8 * Tesla H100 80G NVLink, 96C192T, 2T内存` | `4核每任务` | `40GB每任务` | **不允许提交 GPU 任务** | — |
| `cpu_heavy` | `gpu[01-04]` | `8 * Tesla H100 80G NVLink, 96C192T, 2T内存` | `48核每任务` | `48GB每任务` | **不允许提交 GPU 任务** | — |
| `debug` | `gpu05` | `4 * Tesla H100 40G (MIG切分), 96C192T, 2T内存` | 默认 `10核/GPU`，最高 `10核/GPU` | 默认 `120G/GPU`，最高 `120G/GPU` | 最低 `1GPU/Job`，最高见 QOS | 使用 MIG 切分出 4 张 40G 小卡，**允许提交交互式任务** |

**GPU 与分区选择硬规定**：
1. **实验前的验证强制选用 `debug` 分区显卡**：所有正式实验启动前的验证任务（含代码/入口功能验证、冒烟测试、短程试跑及交互式调试）**必须优先统一选用 `debug` 分区**（`gpu05` 的 4 张 `40G` MIG 切分小卡，允许交互式任务，申请上限 `≤ 10 核/GPU`、`≤ 120G/GPU`），严禁将实验前验证直接投向 `gpu` / `gpu_heavy` 占用正式 80G 算力卡；验证配置须适配单卡 `40G` 显存。因 `debug` 单卡为 `40G` 显存，不得在 `debug` 分区运行依赖 `48–62 GiB` 显存黄金带的正式大规模训练，也不得以 `debug` 分区短测替代 80G H100 满载实卡资源验收证明。
2. **正式 80G H100 批处理作业选 `gpu` 分区**：正式单卡及 1–6 卡训练、全量评测及 80G 满载实卡资源验收统一提交至 `gpu` 分区（`Pref-SDPO` 经 `pref_sdpo.gpu_submit.submit_job` 提交），严禁提交交互式任务（如 `srun --pty` / `salloc`）；因 `gpu05` 仅 6 卡，申请 `7–8` 卡作业不得定向至 `gpu05`。
3. **8 卡整机批处理任务方可选择 `gpu_heavy` 分区**：`gpu_heavy`（`gpu04`）**仅允许 8 卡批处理任务**，严禁提交 1–7 卡作业或交互式任务。
4. **严格遵守单卡 CPU、内存与 QOS 上限**：
   - `gpu` / `gpu_heavy` 分区：`--cpus-per-task ≤ 11 × GPU数`、申请内存 `≤ 125G × GPU数`、GPU `≥ 1` 且不超过 QOS 上限（单卡作业须满足 `cpus ≤ 11`、`mem ≤ 125G`）；
   - `debug` 分区：`--cpus-per-task ≤ 10 × GPU数`、申请内存 `≤ 120G × GPU数`、GPU `≥ 1` 且不超过 QOS 上限；
   - `cpu` 分区：`cpus ≤ 4`、`mem ≤ 40GB`；`cpu_heavy` 分区：`cpus ≤ 48`、`mem ≤ 48GB`；两个 CPU 分区均**严禁**申请 GPU（外部 API 评分与汇总统一走 CPU 分区）。
5. **节点限定须与分区匹配**：使用 `--nodelist` 或 `PREF_SUBMIT_EXCLUDE` 时，指定/保留的节点必须落在目标分区的合法节点列表内（`gpu`: `gpu[01-03, 05]`，`gpu_heavy`: `gpu04`，`debug`: `gpu05`，`cpu`/`cpu_heavy`: `gpu[01-04]`），且不得将目标分区可用节点全部排除。

### 单卡资源验收与恢复（强制）

> 2026-12-22 / 2026-12-23 用户授权例外仅适用于本次 M1b 固定监督四组正式对照（`qwen2_hs2_fixed`）与沿用同常驻 8 槽引擎的 M1c 2×2 因子拆解（`qwen2_hs2_m1c`）。免除独立实卡事前验收和匹配证明要求，保留告警、正式提交入口、运行时监管、资源阈值、预算和质量门禁。

- M1.2、M1.3、M2 及消融所有 GPU 长作业必须经统一入口，锁定任务清单、依赖、资源预算与基座。提交前核对集群当前规定。H100 80GB 历史门槛为最近 30 分钟平均利用率 >50% 和显存 ≥24576 MiB。不同设备和规则须记录依据，禁止降低门槛规避管理。
- 新基座或明显负载变化须独立验收。连续观察 ≥45 分钟，覆盖率 ≥99%，全程平均利用率 ≥65%，任一有效 30 分钟窗口利用率 ≥60% 且显存 ≥26624 MiB，无强杀、OOM、非预期退出。首次真实在线首个完整窗口须追加复核。缺少匹配的验收证明时不得批量扩跑。短时冒烟不能代替长时验收。
- 每 5 秒采样，保存显存、利用率、队列、worker 阶段与暂停原因。只能调度计划内的有效任务，禁止填充显存、空算、重复生成、拆短作业规避检查或调整方法预算。外部 API 裁判仍在 CPU 运行。
- 退出码 75 表示资源暂停，禁止自动重提。人工核对恢复清单、预算、数据、检查点及风险改善依据后方可显式续跑。实验质量失败必须单独止损，禁止通过资源恢复绕过空回复、NaN、泄漏与公平性门禁。

### 新增 GPU 代码的工程门禁（M0c）

1. 开始前读取 [仓库指令](../../AGENTS.md)、[子项目指令](../AGENTS.md)、[运行手册](Stage_M0b_gpu_guard/operations.md) 和本步锁定指令。新的 GPU 启动逻辑集中在 `pref_sdpo/`，不要将实现仅放入 Git 忽略的本地启动脚本。
2. 所有 GPU 提交、恢复、后续阶段均调用 `pref_sdpo.gpu_submit.submit_job`。直接构造 Slurm 命令、直接运行监管子命令、复用其他负载的证明或通过 smoke/pilot 提交任意命令均不允许。
3. 从 PLLM-TTA 根目录运行 `python -B -m pref_sdpo.gpu_compliance`。提交器与全量测试均自动扫描。发现新增底层 CUDA 操作时，在持有 GpuSlot 的路径上先执行 `require_gpu_guard(device, locked=True)` 并增加反例测试。仅经审查后可登记具体的继承锁函数。静态分析不能证明任意动态代码合规，仍需人工复核设备交接、API 释放、异常退出和资源用途。
4. 运行时必须匹配 Slurm 作业、监督器进程与参数、源码版本、设备及最新 15 秒内有效采样。训练轮次、生成及本地评分批次继续核验。既有冻结版本不回写，按运行手册处理。未经资源验收的生产作业仍被拦截。

### 5.2 实验提交前 60 秒自检清单（Pre-Submission Checklist）

- [ ] GPU 合规扫描无违规，GPU 入口有未监管、缺锁及负载不匹配的反例测试。
- [ ] **代码与脚本回归**：改过脚本已通过 `bash -n`，改过 `pref_sdpo/` 已在 `verl` 环境下通过全量纯 CPU `pytest`（`0 failed`）。
- [ ] **代理存活与自动注入**：登录节点 `pgrep -af api_proxy.py` 在线；Slurm 脚本会在计算节点自动注入且校验 `TPOP2_HTTPS_PROXY` 非空（不打印任何密钥/Token）。
- [ ] 已执行 GPU 资源预检，负载验收、剩余卡时与暂停恢复方案已核验。
- [ ] **Slurm 分区与 GPU/CPU 资源合规**：已对照《Slurm 分区设置与 GPU 资源选择规范》核验分区、卡数、显存规格、节点列表及 CPU/内存配额（**实验前验证强制选用 `debug`** `gpu05` 40G MIG 小卡且 `≤ 10 核/GPU`、`≤ 120G/GPU`，允许交互但不替代 80G 正式训练/满载验收；正式批处理走 `gpu` 且 `≤ 11 核/GPU`、`≤ 125G/GPU`、`gpu05` 仅 6 卡、禁交互；`gpu_heavy` 仅 8 卡批处理；`cpu` `≤ 4核/40GB`、`cpu_heavy` `≤ 48核/48GB` 且不申 GPU）。
- [ ] **防 OOM 与防 Guard 保护**：双 worker 并发已配置 `PREF_SDPO_GPU_LOCK`（`GpuSlot`）；长文任务已启用 `--gradient_checkpointing` 且收紧 `--eval_batch_size`；设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- [ ] **M0g 高 GPU 利用率硬配置**：强制走 `pref_sdpo.resident_engine` 常驻合批（HS2 `num_slots=8` / PRELUDE `num_slots=6`，单方法凑满并发槽位），`max_tokens_per_microbatch=3072`，禁止训练期常驻 `ArmoRM` 及循环内高频 `torch.cuda.empty_cache()`，状态读盘调用 `gpu_guard.read()`。
- [ ] **磁盘容量与配额预检（强制）**：已执行 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun`，并对照本作业预期 checkpoint/日志/评测增量核验余量（**`/data/zhujiajun` ≤ `300G`**、**`/data2/zhujiajun` ≤ `3TB`**，且可用空间 ≥ 30 GB、`≥` 预估增量的 2×）；空间不足或逼近配额时必须先清理临时压测 `*.pt`、`_smoke_*` 或经用户确认的旧废弃归档后再提交（严禁误删正式实验结果、API 缓存及监控摘要）。
- [ ] **目录洁净与断点安全**：若更改了训练轮数或超参版本，旧产物已完整归档至 `_archive_*`，避免 `--resume` 误读旧状态；已确认保留的基线（如 `base`）完整可用。
- [ ] **离线、线程与 GPU/CPU 解耦**：脚本已导出 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 及 `OPENBLAS/OMP/MKL_NUM_THREADS=1`；纯 API 评测均通过 `--gen_only` + CPU `--score_only` 分离执行。

---

## 六、实验公平性审查与防偏置红线（Fairness & Anti-Bias Guardrails）

### 6.1 核心公平性红线（强制执行）

1. **严禁无用户证据的硬编码先验与偏置 Few-Shot**：
   - 禁止在记忆抽取 Prompt（`memory.py`）、档案编译 Prompt / 探针打分 / 门禁诊断（`compiler.py`）中硬编码未出现在用户反馈中的具体句数、词数或格式先验（例如 `3-4 sentences`、`105-135 words`、`zero preamble`、`action bullets`、`formal prose paragraphs`、`plain dash bullets` 等）。
   - 禁止按数据集名称、用户 ID 或隐藏目标属性编写特判逻辑分支；所有门禁与探针信号只能基于用户交互流中真实观测到的通用证据，且对不同任务形态保持中性。
   - 抽取/重写类 Few-Shot 示例须采用中性格式占位符或严格覆盖对称维度，禁止给出诱导小模型直接锚定抄袭的具体格式模板。

2. **教师监督轨迹与生效档案严格同版（Teacher-Rubric Alignment）**：
   - 任何闭环编译或档案更新方法（`Pref-SDPO`、`Teacher-SFT`、`GRASP-RTV`）在同一轮必须**先完成记忆更新与档案编译，再用当轮最终生效的 `active_rubric` 生成教师轨迹**；禁止使用旧版档案生成的教师轨迹去监督新版档案记录。
   - `interactions.jsonl` 须同时记录 `active_rubric_hash` 与 `teacher_rubric_hash` 供审计程序校验同版对齐。

3. **同一任务跨方法生成预算、代码版本与训练窗口严格一致**：
   - 同一任务的 `max_new_tokens`（例如 HelpSteer2 与 PRELUDE Summ 为 `256`，PRELUDE Email 为 `384`）必须在训练与评测（涵盖 `Base`、`Online-ICL`、`Online-DPO`、`Teacher-SFT`、`GRASP-RTV`、`Pref-SDPO`）中完全一致，严禁对不同方法设置不对等的长度上限或 EOS 截断条件。
   - 同一 baseline 在跨 Seed 正式主表中必须使用完全一致的代码实现与超参版本，严禁混聚新旧版本产出（例如不得将早期 proxy 打分的 `GRASP-RTV` 与校准后 local-judge `GRASP-RTV` 混入同一 3-seed 统计）。
   - 禁止在训练最后一轮（如 R50）临时重编译，导致参数化方法仅剩 1 轮蒸馏而 `Online-ICL` 在全验证集直接享用终态档案；所有在线归纳方法须在训练末尾保留统一的巩固窗口（达到 `freeze_round` 后冻结周期性重编译，仅在档案为空或检测到真实偏好漂移时例外）。

4. **严禁利用验证集调优与选择偏差控制**：
   - 禁止通过人工检查主表正式验证集（HelpSteer2 447 题测试集或 PRELUDE 测试集）上的具体错误样本来反推手写规则、特定句词约束或调参；任何机制改进必须源自通用算法分析或独立训练/开发切片验证，并在代码定稿后对全部对比方法重跑统一验证。

5. **严谨聚合、完整度门禁与统计配对红线**：
   - PRELUDE 多用户聚合必须校验 `complete_users == True`（Summ 5/5 用户、Email 4/4 用户），正式主表默认严格跳过任何 `complete_users == False` 的残缺 seed 汇总并如实记录在 `skipped_incomplete`。
   - 复合指标（如 `PRELUDE Acc`、`HS2 2D-Conf`）仅在两项子任务均完备的共同 `seed` 交集上计算，禁止用单子任务结果静默填充双任务均值。
   - 配对显著性检验（如 `paired_bootstrap_ci`）必须严格按 `seed` ID 取交集配对，禁止仅按列表长度配对；报告中须如实区分跨 Seed 方差与题间采样不确定性，严禁对 3-seed 配对 bootstrap 结论作过度显著性宣称。

6. **可复现性与真实算力/步数透明披露**：
   - `torch.manual_seed` 与 `torch.cuda.manual_seed_all` 必须在 `inject_lora` 初始化之前设置；`--resume` 断点须持久化并恢复 Python / Torch CPU / CUDA RNG 状态。
   - 主表与实验记录须同时披露交互轮数与真实 optimizer 步数（`total_optimizer_steps = rounds * steps_per_round`）、各任务 `max_new_tokens` 预算及归一化编辑代价口径。

### 6.2 代码修改前 60 秒公平性自检清单（Fairness Pre-Edit Checklist）

- [ ] **无先验偏置**：本次修改的 Prompt、探针、门禁或特征抽取未引入任何无用户证据的数字、体裁或数据集名硬编码先验。
- [ ] **监督同版对齐**：`compile` 严格先于同轮 `teacher_rollouts` 生成，且 `active_rubric_hash == teacher_rubric_hash`。
- [ ] **全方法预算对称**：所有方法在同一任务上共享相同的 `max_new_tokens`、训练集切片、巩固窗口与评测模板。
- [ ] **无验证集过拟合**：未针对测试/验证集具体题目或输出编写特化规则；跨 Seed 主表未混用不同代码版本的结果。
- [ ] **聚合与配对严谨**：`complete_users=False` 被正式汇总拦截；跨方法对比与 `paired_bootstrap_ci` 严格按 `seed` ID 对齐。
- [ ] **随机种子确定性**：`manual_seed` 位于 LoRA 注入之前，断点完整保存并恢复 RNG 状态。
