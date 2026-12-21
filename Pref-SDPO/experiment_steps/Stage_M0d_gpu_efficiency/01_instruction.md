# M0d 单卡资源优化与复验方案

2026-12-17 制定。按用户选择锁定方案 C，覆盖原两次复验草案。适用范围仅为 Qwen2-7B HelpSteer2。沿用 [实验规范](../EXPERIMENT_RULES.md)、[运行手册](../Stage_M0b_gpu_guard/operations.md) 与 [工程门禁](../Stage_M0c_gpu_compliance/01_instruction.md)。

## 1. 目标与依据

在有效工作量、训练语义和资源红线固定时，同时提升持续计算效率并缩短末段空档。先解释低利用率，再验证优化。不得用试验结果替代正式数据。

依据 [116396 采样](../../../outputs/pref_sdpo_main/_gpu_guard/116396/samples.csv)，以首条时间戳为零，按左闭右开区间对利用率做样本算术平均。正式验收仍按监督器时间加权。

| 相对时间 | 样本数 | 平均利用率 | 低于 5% 的样本 |
|---|---:|---:|---:|
| 0–10 分钟 | 121 | 49.98% | 12 |
| 10–40 分钟 | 360 | 56.06% | 3 |
| 40 分钟至结束 | 102 | 40.80% | 17 |

剔除全部 32 个低于 5% 的点后均值仅 55.13%，只作诊断。假设前三段时长不变、仅将末段提升到 65%，全程样本均值仍仅约 56.4%。因此优先查持锁期间的执行效率。

[进程计时](../../../outputs/pref_sdpo_main/_gpu_guard/116396/worker_states.json) 显示两条 50 轮复合流累计持锁 2076.45 秒，其中更新 1156.67 秒、学生和教师生成合计 567.60 秒。两进程等锁 883.19 和 820.97 秒，可能与另一进程计算重叠，不能相加作为空闲。训练摘要约在第 2632、2874 秒落盘，最后评测约第 2904 秒结束。文件修改时间仅作定位，现有记录不能证明具体算子或锁是主因。

## 2. 前置依赖与预算

- M0b 已止损，M0c 离线通过。保留原两次记录及资格检查。先核对项目累计卡时、集群规则、可用节点与当前预算。追加一次单卡综合复验，1 张 H100 80GB，最多 60 分钟，0 外部 API。禁止自动续投。
- 工作目录 /data/zhujiajun/PLLM-TTA。核对 /data/zhujiajun/LLM 下 Qwen2-7B-Instruct、Qwen3-Embedding-0.6B、ArmoRM-Llama3-8B-v0.1。核对 116396.json 中训练池、Anchor、开发清单摘要，记录新指令、工作区、训练与调度代码 SHA256。输出在 outputs/pref_sdpo_main/_gpu_guard/<job_id>/，新账本 m0d_jobs.json 加锁并核对 Slurm 实耗。禁止改写旧账本、正式目录或冻结快照。
- 锁定 seed 42、离线模拟、116396 分流历史等待、双 worker 单锁、原题序。四流按 creative / concise / creative_concise / formal_concise 固定 10/20/50/50 轮，共 130 轮、390 次计划尝试。116396 实际更新 387 次（27、60、150、150），creative R1 三次均未更新。复验逐步比对跳步掩码，禁止补步。沿用原探针与回放，七投影 LoRA 8/16/0.05、AdamW 5e-5、3 步/轮、replay_k=3、梯度检查点、256 tokens、生成批 16、RM 批 64，每流开发切片 16 条。每 10 轮原子断点，creative R3 演练一次安全暂停并校验后 --resume。不得关闭等待、合并跨轮反馈或重复计算。
- 若加速后不足 45 分钟，记录证据不足，不延时占卡。后续新方案若预计过短，可预先锁定独立的 seed 123 同配置真实开发切片及其完整清单，按实测吞吐核算 45–55 分钟可完成量。新增单元独立记账，不混入固定 130 轮配对比较，不临时追加。无法同时满足时长和预算则不提交。

## 3. 执行顺序

### A. 离线回放和实现

1. gpu_slot.py 和 train_online.py 对单序列学生、教师生成实施双读者上限、写者排队、显存不足退回独占。每路临时空间估计 12 GiB，额外保留 4 GiB，首次及每次读准入均保守要求可用 28 GiB。记录共享区间、进程、阶段及余量。其余阶段独占，保留 API 和 CPU 写盘交接。不更改数值计算及随机顺序。
2. 使用独立 m0d 离线 profile，经统一入口提交。生产训练仍固定 115864；验收不向不同路径签发。用 116396 作配对参考，比较每轮输入、生成、回放、有效步数及最终 LoRA。差异先定位，不得手工补步。
3. 回放 112055、112130、112132、116215、116217、116317、116396。测试时间对齐、锁区间去重、顺序、额度、越权、模拟监控中断、断点恢复、缓存失配和资格拒绝。每次变更后执行下列检查，均须通过，测试不得跳过。

```bash
cd /data/zhujiajun/PLLM-TTA
export PYTHONPATH="$PWD:$PWD/Pref-SDPO" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
~/.conda/envs/tpop/bin/python -B -m pref_sdpo.gpu_compliance
~/.conda/envs/verl/bin/pytest Pref-SDPO/tests -v --tb=short
for script in Pref-SDPO/scripts/*.sh; do bash -n "$script" || exit 1; done
```

### B. 单次综合实测

回放与测试通过后，从仓库根目录在上述环境执行一次以下命令。使用独立快照和原计划四流顺序。不得复用旧资格。保存 samples.csv、summary.json、queue.json、各进程共享锁起止记录与四流断点。按不同进程区间交集确认实际重叠。无重叠不得宣称并发有效。记录 65%/60% 长期目标是否达到。

```bash
~/.conda/envs/tpop/bin/python -B -m pref_sdpo.guard_pilot submit --campaign m0d
```

## 4. 验收与止损

同一作业须连续监控 ≥45 分钟，末态 NORMAL、WATCH 或 WARNING，平均利用率 ≥55%，最低滚动 30 分钟 ≥53%，最低滚动 30 分钟显存 ≥26624 MiB，覆盖 ≥99%，无 OOM、强杀、异常或外部请求。四流训练、64 条本地评测、断点恢复及一致性核验完整。全程包括冷启动与收尾，不跨作业拼接。若集群标准更严，取更严者。

沿用 M0b 风险升级、停止领任务及退出 75 协议，原子保存恢复清单，禁止自动续投。质量失败、身份不一致、预算不足或本次未达标即止损。只在实际启动时创建 02_log.md，验收结束或正式止损后创建 03_conclusion.md。

仅对匹配的 Qwen2 HS2 配置人工审核签发证明。M1.2 的 D0 Concise Teacher-SFT seed 42 第 27 条空答须独立查明并通过开发门禁，禁止删除样本、替换答案或以资源通过代替质量验收。恢复前另核预算与人工确认，首个长作业完整 30 分钟窗口单独复核。M1.3、M2 和消融不得借用此证明。
