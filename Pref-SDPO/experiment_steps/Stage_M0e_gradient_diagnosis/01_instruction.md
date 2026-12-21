# M0e 训练分叉及实际影响

2026-12-17 锁定。依据 M0d 止损结论，用户要求开展独立诊断。区分独占运行自身波动、共享生成影响、反向数值路径和最终评测变化。

## 环境和预算

M0b/M0c 监管原样保留。单次 Slurm 分配一张 H100 80GB，上限 45 分钟，外部 API 0，不复用生产输出。核对本地 ../LLM/Qwen2-7B-Instruct、Qwen3-Embedding-0.6B、HelpSteer2、UltraFeedback 及开发清单。输出 outputs/pref_sdpo_main/_gpu_guard/<job>/diagnosis。离线汇总在 _gpu_guard/m0e_impact.json。旧账本与快照只读。

## 执行

1. 配对 116317、116396、116848 可用共同题，记录序列、EOS、有效更新、最终得分和门槛敏感性。只在相同训练长度下比终态。用 0.5 分开发筛选、1 分组合、2 分先导尺度解释风险。没有逐题分数时不推断显著性。
2. 同一作业、同一代码、同一物理卡，按组依次运行 T0、T1 独占重复，T2 双读生成，T3 严格确定性及 T4 数学 SDPA，各后端控制重复一次。每组两独立进程，Creative 和 Concise 复现原双流，seed 42，原 10/20 轮配置到 R3 强制保存并结束，主查 R1–2，R3 观察传播。保留原历史等待、离线模拟、原回放、梯度检查点、LoRA 8/16/0.05、3 步、5e-5、256 tokens、原调度。新目录使用 --resume，拒绝已有断点。记录每步 RNG、分层梯度及权重哈希、策略 logits 摘要和 R3 回答。严格确定性遇不支持算子时记录失败，不静默降级。按 75 退出的 R3 演练须核实标记和断点，资源暂停另行处理。
3. 从 PLLM-TTA 根目录设置 PYTHONPATH 为根与 Pref-SDPO，HF_HUB_OFFLINE、TRANSFORMERS_OFFLINE 为 1，OMP、MKL、OPENBLAS 单线程。tpop 执行 python -B -m pref_sdpo.gpu_compliance，verl 执行 pytest Pref-SDPO/tests -v --tb=short，脚本 bash -n。通过后 tpop 执行 python -B -m pref_sdpo.diagnosis submit，仅一次。

## 判定及止损

逐流对齐首个不同摘要。T0/T1 不同则不能要求串行自身逐位稳定。T2 必须确认共享区间重叠后才解释。T3/T4 重复均一致才称该控制下可重复。禁止仅凭短程一致或 16 题样本认定正式统计等价。监控失效、资源风险、预算不足、非预期错误按 M0b 止损，禁止自动重投。禁止修改正式结论，未结束不写结论。
