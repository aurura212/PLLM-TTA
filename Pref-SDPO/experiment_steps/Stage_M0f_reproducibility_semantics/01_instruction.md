# M0f 训练数值复现与偏好编译语义一致性

2026-12-17 锁定。M0e 已发现默认独占也在第二轮反向分叉。目标为隔离带梯度策略注意力并确保编译约束受原始反馈支持。保留既有 V4、M0d、M0e 证据和独立空答阻断。

## 前置与预算

从 PLLM-TTA 根目录使用 tpop、verl，沿用 M0e 离线环境、数据摘要、../LLM 下 Qwen2-7B-Instruct、Qwen3-Embedding-0.6B 及 ArmoRM-Llama3-8B-v0.1。输出 outputs/pref_sdpo_main/_gpu_guard/m0f* 和对应作业目录。B、C 各限一次 H100 80GB 单卡 60 分钟，共两卡时，零外部请求。不得借用旧资格或自动续投。

## 执行

- A 扩展 evidence、memory、compiler、train_online、baselines、replay 及 Guard。回放 116317、116396、116848、117264，至少 100 条正反例。仓库根目录设置 PYTHONPATH 为根和 Pref-SDPO，HF_HUB_OFFLINE、TRANSFORMERS_OFFLINE 为 1，OMP、MKL、OPENBLAS 单线程。tpop 运行 python -B -m pref_sdpo.gpu_compliance 与 python -B -m pref_sdpo.m0f offline，verl 运行 pytest Pref-SDPO/tests -v --tb=short，逐个 bash -n。
- B 执行 python -B -m pref_sdpo.m0f submit B。seed 42，四流沿用 M0e/M0d 总轮数 10/20/50/50 及历史等待，R3 保存完整断点退出。N0 默认独占，N1/N1R 局部数学独占，N2/N2R 局部数学共享，N3/N3R 局部数学共享加严格语义门禁。N3R 在 R2 额外保存并重启，验证恢复。对固定 R2 当前样本在相同权重、RNG、输入、监督上分别计算默认与局部数学梯度，隔离后端影响。记录逐步摘要，逐流核验。
- C 仅在 B 完成并经 python -B -m pref_sdpo.m0f audit B 通过后运行 python -B -m pref_sdpo.m0f submit C。Creative+Concise 和 Formal+Concise 各 50 轮，R40 冻结，真实漂移例外，R10 起每十轮原子断点。采用 N3，每流 16 道开发题，生成批 16、评分批 64。完成后 audit C。
- 均为离线反馈、双 worker、七投影 LoRA 8/16/0.05、AdamW 5e-5、每轮 3 步，历史同版回放最多 3、Top100、教师权重 0.7、JSD 倍数 2、KL 0.015、Anchor 0.03、梯度检查点、256 tokens。按方案 C 仅生成共享。使用 --resume 且拒绝旧协议。

## 判定与止损

A 全测零失败零跳过，错误约束全部拒绝、等价样例全部通过，覆盖旧档案和回退。B N1/N1R、N2/N2R、N1/N2、N3/N3R 梯度、权重、RNG、损失、回答、回放及档案一致；N0/N1 首次有效更新前输入与监督相同。N2 实测重叠大于零。C 监督无错版、无错误定量档案、无空答、NaN、泄漏、OOM。平均 ≥55%、滚动 30 分钟最低 ≥53%、显存 ≥26624 MiB、覆盖 ≥99%、连续 ≥45 分钟、末态不高于 WARNING。时间不足记录证据不足。全程 M0b/M0c 保护，75 暂停后人工核验，禁止自动重投。失败停止下一阶段。只允许通过后另议新版开发对照，绝不放行正式实验。
