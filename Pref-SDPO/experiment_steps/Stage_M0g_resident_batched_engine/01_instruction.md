# M0g 单卡常驻多槽位合批引擎与实卡资源验收（Stage M0g）

> 锁定于 2026-12-18。继承 [`EXPERIMENT_RULES.md`](../EXPERIMENT_RULES.md)、[`operations.md`](../Stage_M0b_gpu_guard/operations.md) 与 [`Stage_M0c`](../Stage_M0c_gpu_compliance/01_instruction.md) 全部红线与工程规范。禁止修改既有基线、历史快照、`outputs/pref_sdpo_main/qwen2_7b/` 正式产物及 `_gpu_guard/` 历史作业账本。

---

## 1. 实验目标（Objective）

实现并验证 **单卡常驻多槽位合批引擎（Single-GPU Resident Multi-Slot Batched Engine）**，彻底消除 `Pref-SDPO` 与全部主表对比基线（`Base`、`Online-ICL`、`Teacher-SFT`、`Online-DPO`、`GRASP-RTV` 及 `HypReflect`）在 `HelpSteer2` 和 `PRELUDE` 上因 GPU 利用率跌破 `50%` 或显存跌破 `24,576 MiB` 触发集群中断的问题：
1. `pref_sdpo/lora.py`：支持多槽位零拷贝 LoRA 参数绑定（`create_lora_parameter_dict` / `bind_lora_parameters`）与多适配器并发推理（`batch_lora_adapters` `torch.bmm`）。
2. `pref_sdpo/batched_ops.py`：支持 Anchor KL 冻结基座批量预生成缓存（`AnchorResponseCache`）与按 Token 上限微批化的全部参数方法一步更新（`execute_batched_optimizer_step`）。
3. `pref_sdpo/resident_engine.py`：单进程常驻冻结基座 + `N` 槽位异步事件驱动引擎（线程池并发外部模拟反馈 + 冻结批生成 + 动态微批更新 + 跨 seed 队列调度 + 断点续跑与安全暂停退出 `75`），支持任意单方法或全表队列运行。
4. `pref_sdpo/m0g_qual.py`：通过无放宽的 `M0b` 实卡资源门槛（`duration >= 2700s`、`mean_utilization_pct >= 65%`、`min_rolling_30min_pct >= 60%`、`min_memory_30min_mib >= 26,624 MiB`、`coverage >= 0.99`、`exit_code == 0`），分别完成 `qwen2_hs2` 与 `qwen2_prelude` 两个独立工作负载的 H100 80GB 实卡认证。

---

## 2. 前置依赖与预算边界（Prerequisites & Constraints）

- **运行根目录与环境**：`/data/zhujiajun/PLLM-TTA`，运行环境 `/data/zhujiajun/.conda/envs/tpop/bin/python`，单元测试环境 `/data/zhujiajun/.conda/envs/verl/bin/pytest`，离线权重 `/data/zhujiajun/LLM/{Qwen2-7B-Instruct,Qwen3-Embedding-0.6B,ArmoRM-Llama3-8B-v0.1}`，固定 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、单线程 BLAS/OMP/MKL、`TOKENIZERS_PARALLELISM=false`。
- **外部 API 与卡时预算**：
  - 实卡资源认证阶段严格 **0 外部付费 API**（使用 `offline_mock_sim=True` 并注入贴近真实网络 RTT 的异步延迟：`HelpSteer2` `3.2s/次`、`PRELUDE` `6.0s/次`）。
  - 申请单卡 NVIDIA H100 80GB HBM3，`walltime=01:00:00`，`end_observation=2940s`（49 分钟）。首次规划 `m0g_hs2_pilot` 与 `m0g_prelude_pilot` 各 1 次（约 2 卡时）；若某负载出现指标未达标，定位根因并改进后允许最多 1 次对应负载复验。
- **产物隔离**：所有合规记录、单测日志、实卡作业状态及认证凭证落盘于 `outputs/pref_sdpo_main/_gpu_guard/`，账本独立记入 `m0g_jobs.json`，严禁污染正式结果目录。

---

## 3. 具体执行方案（Execution Plan）

1. **核心模块实现与合规登记**：完成 `lora.py`、`batched_ops.py`、`resident_engine.py`、`m0g_qual.py`，并在 `gpu_compliance.py`、`gpu_guard.py`、`gpu_submit.py` 注册受控离线认证 profile（`m0g_hs2_pilot` → `qwen2_hs2`、`m0g_prelude_pilot` → `qwen2_prelude`），严守 `GPU-01`–`GPU-10` 静态扫描与运行时监督器校验。
2. **CPU 单元测试与数值等价校验**：在 `Pref-SDPO/tests/test_resident_engine.py` 中覆盖多槽位 `bmm` 与 `bs=1` 等价性、全部 5 种参数方法微批更新 vs `compute_method_sample_loss` 逐样本循环的 `fp32` 损失与梯度等价性（`< 1e-5`）、`AnchorResponseCache`、多方法并发调度与 `PAUSE (75)` 断点恢复、以及未受控 CUDA 调用拒绝反例；执行全量 `gpu_compliance` + `pytest` + `bash -n` + `git diff --check`。
3. **实卡实验 1：`m0g_hs2_pilot`（`qwen2_hs2`）**：
   - 演练第 3 轮安全暂停（`exit 75`）并 `--resume` 恢复；
   - 以 `num_slots=6`、`max_tokens_per_microbatch=4096`、`eval_batch_size=48`、`rm_batch_size=64`、`simulated_api_delay=3.2s` 依次运行单方法多流池（`pref_sdpo`、`teacher_sft`、`online_dpo`、`grasp_rtv` 及 `base`/`online_icl` 评测，含 50 轮训练与 64 题本地评测）并持续至 49 分钟安全退出；记录逐方法分时段利用率。
4. **实卡实验 2：`m0g_prelude_pilot`（`qwen2_prelude`）**：
   - 演练第 3 轮安全暂停（`exit 75`）并 `--resume` 恢复；
   - 以 `num_slots=6`、`max_tokens_per_microbatch=3072`、`eval_batch_size=32`、`simulated_api_delay=6.0s`、真实 PRELUDE 长文本池（Email `max_new_tokens=384`、Summ `max_new_tokens=256`）依次运行单方法多用户池（`grasp_rtv`、`online_dpo`、`pref_sdpo`、`teacher_sft`、`base`、`online_icl`）并持续至 49 分钟安全退出；记录逐方法分时段利用率。
5. **遥测诊断与认证封档**：解析 `samples.csv`、`events.jsonl`、`method_phases.jsonl`；如任一指标或单方法分时段未达预期，定位瓶颈并改进重跑；全部通过后调用 `python -B -m pref_sdpo.m0g_qual accept` 签发 `qualified/qwen2_hs2.json` 与 `qualified/qwen2_prelude.json`。

---

## 4. 退出验收门槛（Go / No-Go Criteria）

- **G1（静态合规与全量 CPU 单测）**：`gpu_compliance` 零违规；`pytest Pref-SDPO/tests` 零失败、零跳过；`bs=4/8` 与 `bs=1` 数值等价误差 `< 1e-5`；`bash -n` 与 `git diff --check` 全绿。
- **G2（HelpSteer2 实卡资源验收）**：`m0g_hs2_pilot` 通过 `gpu_guard.qualifies(report)`：`duration_sec >= 2700`、`coverage >= 0.99`、`mean_utilization_pct >= 65%`、`min_rolling_30min_pct >= 60%`、`min_memory_30min_mib >= 26624`、`exit_code == 0`，无 OOM/NaN/空回复/思考泄漏，且单方法分时段均值均 `> 60%`。
- **G3（PRELUDE 实卡资源验收）**：`m0g_prelude_pilot` 满足与 G2 同等严格的 `gpu_guard.qualifies(report)` 全部条件，且 `grasp_rtv`、`online_dpo`、`pref_sdpo`、`teacher_sft` 分时段均值均 `> 60%`。
- **G4（可复用生产认证）**：成功签发匹配的 `qualified/qwen2_hs2.json` 与 `qualified/qwen2_prelude.json`，并在 `03_conclusion.md` 记录完整对照表与单方法生产启动命令。
