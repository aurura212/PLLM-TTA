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
2. **前置依赖与环境边界（Prerequisites & Constraints）**：前置阶段结论依赖、本地数据集/模型权重路径核查、算力与外部 API 预算上限。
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

---

## 四、主表实验步总索引

| 阶段 | 实验步文件夹 | 目标概要 | 当前状态 |
|---|---|---|---|
| **Stage M0** | [`Stage_M0_infra_and_smoke/`](Stage_M0_infra_and_smoke/01_instruction.md) | 基础设施模块实现、CPU 单测、0-API 记忆架构二选一裁决（选项 A vs 选项 B）、三基座 5 轮 0-API 冒烟与 `merge_lora_fp32` 校验 | **已完成（G1–G7 全项 PASS，锁定 `evidence_dual_store`，见 [`03_conclusion.md`](Stage_M0_infra_and_smoke/03_conclusion.md)）** |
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
| **集群 GPU Guard 强杀** | 单 7B 进程显存低于 50% 阈值，或同步等外网 API 期间 GPU 利用率长期为 0 | 采用**单卡双 worker 常驻 + `GpuSlot` 交替执行**（维持 >50% 显存占用与持续计算利用率）；纯 API 打分（如 `--score_only`）严格剥离至 CPU/登录节点执行 |
| **Slurm 墙钟超时** | 逐条 `batch=1` 推理或单作业单元过多触发 `TIMEOUT` | 推理/探针前向尽量改用批处理（左填充生成 / 右填充前向）；每 10 轮及每个单元落盘完整状态，启动脚本校验 `train_summary.json` 实现幂等跳过与 `--resume` |
| **计算节点代理缺失** | 计算节点无法直连外网，`TPOP2_HTTPS_PROXY` 未注入导致 `proxy=off` + `Connection refused` | GPU 脚本统一在 `source scripts/env_api.sh` 前从 `scripts/.api_proxy_token` 自动注入 `TPOP2_HTTPS_PROXY`（严禁打印密钥），并在 `SLURM_JOB_ID` 非空时校验代理非空；客户端使用 `DefaultHttpxClient(..., trust_env=False)`；提交前检查 `api_proxy.py` 在线 |
| **API 限流与空/异常回包** | 网络抖动、上游限流或 `max_tokens` 过小（如 `64`）导致返回空文本或不可解析输出 | 内置指数退避重试（`max_retries=4`）与内容哈希原子共享磁盘缓存；推理型裁判留足 `max_tokens`（`1024`）；区分合法 `No` 与格式异常，训练启用 `--require_valid_feedback` 拒绝缓存异常回包 |
| **JSONL Unicode 断行** | 原始文本含 `\u2028` 等 Unicode 行分隔符，使 `str.splitlines()` 切碎 JSON 行 | 解析 JSONL 一律按物理换行逐行迭代（`for line in handle:`），禁止使用 `str.splitlines()` |
| **多基座模板与 EOS 不匹配** | `Llama-3.1` 尾随 `<|eot_id|>` 无 `\n`、`Qwen3` 默认 `<think>` 泄漏或 `pad_token_id=None` | 统一通过 `templates.py` 动态识别 `model_family`、补齐 `pad_token_id`、`Qwen3` 强制 `enable_thinking=False` + 泄漏断言，并以 CPU 单测锁定对齐 |
| **线程爆炸 `RLIMIT_NPROC`** | PyTorch/NumPy/OpenBLAS 默认按物理核数开线程触发登录节点或容器进程数上限 | 所有命令与脚本固定导出 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false` |
| **并发写坏与旧产物污染** | 多进程并发写缓存；或切换实验协议（如 V1 → V2）未归档旧目录导致 `--resume` 误跳/串轮 | 共享缓存采用单请求独立文件 + `.tmp` 原子 `replace`；`--resume` 按 `last_completed_round` 去重截断 `interactions.jsonl`；切换协议前必须先 `mv` 归档旧产物 |
| **环境与离线权重不匹配** | `tpop` 与 `verl` 环境依赖不同、Python 3.10 f-string 反斜杠报错、计算节点无网拉 HF | 统一 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 与本地权重路径；核心包避免非标三方依赖；每次改脚本跑 `bash -n`，改代码跑 `verl/bin/pytest Pref-SDPO/tests -v` |

### 5.2 实验提交前 60 秒自检清单（Pre-Submission Checklist）

- [ ] **代码与脚本回归**：改过脚本已通过 `bash -n`，改过 `pref_sdpo/` 已在 `verl` 环境下通过全量纯 CPU `pytest`（`0 failed`）。
- [ ] **代理存活与自动注入**：登录节点 `pgrep -af api_proxy.py` 在线；Slurm 脚本会在计算节点自动注入且校验 `TPOP2_HTTPS_PROXY` 非空（不打印任何密钥/Token）。
- [ ] **防 OOM 与防 Guard 保护**：双 worker 并发已配置 `PREF_SDPO_GPU_LOCK`（`GpuSlot`）；长文任务已启用 `--gradient_checkpointing` 且收紧 `--eval_batch_size`；设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- [ ] **目录洁净与断点安全**：若更改了训练轮数或超参版本，旧产物已完整归档至 `_archive_*`，避免 `--resume` 误读旧状态；已确认保留的基线（如 `base`）完整可用。
- [ ] **离线、线程与 GPU/CPU 解耦**：脚本已导出 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 及 `OPENBLAS/OMP/MKL_NUM_THREADS=1`；纯 API 评测均通过 `--gen_only` + CPU `--score_only` 分离执行。
