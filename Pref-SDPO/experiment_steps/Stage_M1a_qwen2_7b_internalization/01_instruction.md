# M1a 监督对齐与偏好内化实验指令
锁定于 2026-12-16，属 M1 内部整改，依据 [V4 计划](../Stage_M1_qwen2_7b_main/M1.2_V4_execution_plan.md) 和 [实验规范](../EXPERIMENT_RULES.md)。

## 1 目标
检验教师回放版本、证据范围、分歧 JSD 及置信度对复合偏好内化的影响。先审计 36 个独立基线单元，确保预期预算和真实更新分开统计。正式验证不用于选参。

## 2 依赖与上限
M0 已通过，V3 只读。工作目录 /data/zhujiajun/PLLM-TTA。本地模型位于 /data/zhujiajun/LLM 下 Qwen2-7B-Instruct、Qwen3-Embedding-0.6B、ArmoRM-Llama3-8B-v0.1。模拟用户 openai/gpt-6.1-sol，正式评测及开发使用本地 ArmoRM IF×100。数据 data/helpsteer2 训练池去重并排除官方验证、三个种子各 100 个训练候选及历史使用问题，用 Random(20261215) 选取 200 题并锁定清单。Anchor 仅限 data/UltraFeedback_ultrachat.json 并排除重叠。PRELUDE 隔离。
A/B/C/D 上限分别为 2/12/12/16 H100 小时、0/600/600/1000 模拟用户请求。受 M1 总预算约束。代理必须在线，禁止打印凭据。GPU 双 worker 使用独立锁及梯度检查点。外部裁判仅 CPU 异步。保存运行日志与失败证据。

## 3 执行
先实现 V4 专项模块与测试，所有代码限定在 pref_sdpo/ 和 tests/。输出 outputs/pref_sdpo_main/_m1a_v4_dev，禁止混入正式目录。执行环境如下，GPU 命令在 Slurm 分配的 H100 运行，训练每 10 轮断点，调度器传入 --resume 并校验协议、代码和数据摘要。
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$PWD/Pref-SDPO"
export PATH="$HOME/.conda/envs/tpop/bin:$PATH"
~/.conda/envs/verl/bin/pytest Pref-SDPO/tests -v
python -m pref_sdpo.v4 --stage audit
python -m pref_sdpo.v4 --stage smoke
python -m pref_sdpo.v4 --stage B
python -m pref_sdpo.v4 --stage C
python -m pref_sdpo.v4 --stage D
```
A 审计数据、权重、算法、RNG、优化器及历史回放，5 轮离线双 worker 冒烟。B 以 42 跑四流 D0 历史同版、D1 当前刷新、D2 入选回放加证据增强。C 仅当 D2 低于匹配 ICL 的 2D 超过 1 分时执行 D3 分歧加权、D3R 随机权重和 D4 门禁平滑，各自仅改变 D2 一项。D 用 42/123/456 确认 D0 与唯一入选组合 D5。开发仅使用 Base 固定参考、Pref-SDPO、同档案 ICL 及同监督 SFT。复用须校验依赖摘要。
四流 creative、concise、creative_concise、formal_concise。每 seed 取原训练顺序前 50 题，R40 冻结，真实漂移或空档案例外。七投影 LoRA 8/16/0.05，AdamW 5e-5，10 步预热余弦至 0.2，3 步/轮，历史均匀抽最多 3 条，教师 0.7，JSD 倍数 2，Top100，KL 0.015，Anchor 0.03，任务生成 256，合并 fp32。分歧权重采用技术设计 V4 的 0.5、1e-8、上限 3。相同档案合并最近两次探针。记录 R10 至 R50 分阶段诊断，不反馈训练。

## 4 验收与止损
CPU 全量零失败零跳过，冒烟无异常。每个单因素对其父组要求 2D 至少提高 0.5，四流均值不降，任一流下降至多 1。D3 还须 2D 优于 D3R。D1 失败选历史同版。D2 的证据安全保护保留，若性能未过则记录，最终必须满足组合门槛。D5 对 D0 三种子平均 Creative+Concise 提升至少 2，2D 提升至少 1，至少两个 seed 的 2D 提升，距配套 ICL 至多 2，ICL 的 2D 较 D0 下降至多 0.5。每个 seed 的 Concise EOS 至少 0.10。监督错版、无效反馈、NaN、空回复、泄漏均为零。异常立即停在对应单元，先查版本、缓存、预算及断点，再决定同配置恢复。完成或正式中止后才写专项结论。未通过不得正式扩跑。
