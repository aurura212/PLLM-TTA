# M1e 教师/学生轨迹阶段依赖性与分阶段蒸馏实验（修订版）

2026-12-23 修订锁定 · Qwen2-7B-Instruct · HelpSteer2 开发集 · **待实现，未运行**

> **修订说明**　基于原始训练日志（A/E 共 24 单元 3,600 步）与优化器断点复核，原方案将教师监督由 JSD 改为 CE 同时引入了**监督形式**与**时间调度**双变量耦合，且 CE 与学生 JSD 存在显著梯度量级与 AdamW 历史状态风险。本版将 M1e 修订为**同族 JSD 渐进调度（Teacher JSD → Student JSD）**，并在正式训练前增加轻量只读的 **M1e-0 同模型分支梯度与 AdamW 诊断**。跨损失函数（CE → Student JSD）的初始化研究顺延至 M1f，依据 M1e-0 与 M1e 实测决定；本轮**不修改 AdamW $\beta_2$，不引入未标定的 CE 缩放系数**。

> **给接手智能体**　先读 §1 明确唯一主比较与研究主线，按 §2 核对只读输入，再按 §3 完成 M1e-0 梯度诊断与 M1e（H/I/J/K 共 48 单元，B/E 只读复用）的实现、测试、验收、执行。最后按 §4 判定并交付。本目录当前只有实验指令，`pref_sdpo.m1e` 和 `tests/test_m1e.py` 需由你实现。开始实施时创建 `02_log.md`，结束或正式止损时再写 `03_conclusion.md`。不自动启动下一阶段。

**交接顺序**　在 CPU 上复算 [调度表](#32-如何匹配三种调度的预算) → 按 [实现清单](#33-实现清单) 开发 M1e-0 与 M1e → 跑完 [测试与审计](#34-必须通过的测试和审计) → 先执行 **M1e-0** 同模型梯度诊断并记录证据 → 分段执行 [M1e 验收与正式命令](#35-从离线检查到正式报告) → 按 [预设判据](#42-预设判据与下一步) 写结论。

---

## 1. 实验目标

**在相同的教师偏好监督、相同的 JSD 蒸馏目标和相同的学习率加权预算下，教师生成状态与学生生成状态的相对学习价值，是否会随个性化训练阶段发生系统性变化？**

[M1b](../Stage_M1b_student_trajectory/03_conclusion.md) 与 [M1c](../Stage_M1c_jsd_kl_decoupling/03_conclusion.md) 证实，学生前缀上的 JSD 监督占增益主导，额外学生任务 KL 无稳定正向贡献；[M1d](../Stage_M1d_dynamic_student/03_conclusion.md) 证实实时逐步刷新相对固定历史学生轨迹（E 组）仅在 2D 高 0.36 分、四流均值低 0.05 分，未达增量门槛。因此，本轮所有新组沿用原 D0 的固定历史教师/学生回答、同族 Top-K 混合 JSD 目标与教师任务 KL，**唯一变化是学生轨迹在各训练轮承担的蒸馏权重 $\lambda_r$**。

以第 20 轮回放第 5 轮问题为例：教师示范、历史学生回答、教师档案与置信度全部取第 5 轮；教师轨迹 JSD ($J_T$) 与学生轨迹 JSD ($J_S$) 的混合比例按当前训练轮第 20 轮计算——J 组此时给教师 JSD 权重 $10/19$、给学生 JSD 权重 $9/19$。

### 1.1 前置诊断（M1e-0）与主实验分组（M1e）

- **前置诊断 M1e-0（0 新训练，复用已有断点）**：复用只读的 A（`SFT`）与 E（`Mixed50JSD_TeacherKL`）既有断点（Init、R10、R20、R30、R40、R50），在**完全相同的模型参数、问题和固定训练侧探针批次**上，分别测量 $g_C=\nabla_\theta C_T$、$g_T=\nabla_\theta(2cJ_T)$、$g_S=\nabla_\theta(2cJ_S)$ 的范数比、余弦相似度、裁剪前后范数、复制历史优化器状态的 AdamW 模拟更新范数，以及各分支在联合更新方向上的投影。该诊断既检验同族 JSD 的实际梯度尺度与冲突（不把损失值相近直接等同于梯度范数相近），也为后续 M1f 跨损失函数实验提供实测标定依据。

- **主实验 M1e 分组（6 组：复用 B、E 共 24 单元；新训 H、I、J、K 共 48 单元）**：

| 组 | 训练目录名 | 教师 JSD 权重 $(1-\lambda_r)$ | 学生 JSD 权重 $\lambda_r$ | 调度方式 | 单元 |
|---|---|---:|---:|---|---:|
| B | `Teacher` | 100% | 0% | 固定（纯教师轨迹） | 复用 M1b 12 |
| E | `Mixed50JSD_TeacherKL` | 50% | 50% | 固定（已有最佳基线） | 复用 M1c 12 |
| H | `StudentOnlyJSD` | 0% | 100% | 固定（纯学生轨迹，保留教师任务 KL） | 新训 12 |
| I | `FixedJSD` | 56.29% | 43.71% | 严格 LR 预算匹配固定混合 | 新训 12 |
| **J** | `ProgressiveJSD` | **100% → 0%** | **0% → 100%** | **正向渐进（先教师后学生）** | 新训 12 |
| K | `ReverseJSD` | 0% → 100% | 100% → 0% | 按累计 LR 反向渐进（先学生后教师） | 新训 12 |

> **为何保留严格预算匹配的 I 组而不以 E 替代**：E 的学习率加权学生占比为 `50.00%`，而 J、K 为 `43.71%`（相差 `6.29` 个百分点）。为确保调度效应归因不被总比例差异污染，必须保留 I 组作唯一严格预算匹配基线；E 保留为已有最佳实用参照。

### 1.2 预设比较层级

- **唯一主比较 `J − I`**：检验正向渐进调度相对严格学习率预算匹配固定混合的增量增益。
- **关键次比较 `J − K`**：检验教师优先与学生优先两种预算匹配方向的差异。
- **端点与简化比较 `J − H`**：检验在纯学生 JSD 基础上引入前期教师轨迹与过渡期的整体价值（不可单独归因给前 10 轮）。
- **固定端点消融与实际价值**：
  - `H − B`（纯学生 vs 纯教师）、`H − E`（纯学生 vs 50/50 混合）补齐固定学生占比 $0\% / 50\% / 100\%$ 曲线；
  - `J − B` 与 `J − E` 分别衡量 J 相对两条既有主基线的实际收益；
  - 另报 `I − B`、`I − E`、`K − I`、`K − B`、`E − B`。
- **范围红线**：仅限固定监督开发实验。禁止加入 F/G 动态生成、刷新教师档案、学习率重启、优化器重置、更改 AdamW $\beta_2$、CE 混合、自适应门控或 token 加权。[M1c-Decomp](../Stage_M1c_decomp_eval/03_conclusion.md) 的截断与多维冲突仅作诊断线索，禁止按流或隐藏目标切换策略。

---

## 2. 前置依赖与环境边界

### 2.1 工作区与只读输入核对

从 `/data/zhujiajun/PLLM-TTA` 操作。先读 [仓库指令](../../../AGENTS.md)、[子项目指令](../../AGENTS.md)、[实验规范](../EXPERIMENT_RULES.md)、[GPU Guard 手册](../Stage_M0b_gpu_guard/operations.md)、[M0c](../Stage_M0c_gpu_compliance/01_instruction.md) 和 [M0g §3–4](../Stage_M0g_resident_batched_engine/03_conclusion.md)。保留已有未提交文件（特别是 M1d 的实现与测试）。

约定 `ROOT=outputs/pref_sdpo_main`，`OUT=$ROOT/_m1e_progressive_distillation`，下表产物路径相对 `ROOT`。所有历史产物严格只读，禁止写回、改写旧指针或重跑基线。

| 输入 | 位置与核对要求 |
|---|---|
| D0 监督 | `_m1a_v4_dev/D0_aligned/<流>/pref_sdpo/seed_<seed>/`，含 `interactions.jsonl`、`compile_history.jsonl`、`teacher_support.jsonl`、`replay_audit.jsonl`。用 `manifests/119698.json`（42）和 `120293.json`（123、456）指向的原生产快照复核键 |
| B（M1e 复用基线） | `_m1b_fixed/resume_121996/Teacher/<流>/<seed>/`。R50 的 2D / 四流均值为 `65.945000 / 67.919167`（无历史曲线例外） |
| E（M1e 复用基线 + M1e-0 诊断） | `_m1c_decouple/runs/Mixed50JSD_TeacherKL/<流>/<seed>/`。R50 的 2D / 四流均值为 `66.856667 / 69.670833`（无历史曲线例外）。M1e-0 只读读取其 `checkpoints/round_{010..050}.pt` 及同代 `state-*/optimizer_state.pt` |
| A（仅限 M1e-0 诊断只读） | `_m1b_fixed/resume_121996/SFT/<流>/<seed>/`。R50 的 2D / 四流均值为 `66.233333 / 68.167500`；M1e-0 只读读取其 `checkpoints/round_{010..050}.pt` 与同代 `optimizer_state.pt`（不纳入 M1e 主比较表；若报告中附带引用其学习曲线，须注明 `hs2_creative_concise/456/curve/30` 的 `train:2459` 历史自然 EOS 空答例外） |
| 训练、Anchor、开发 | `data/helpsteer2/helpsteer2_train_queries.json`、`data/UltraFeedback_ultrachat.json`、`_m1a_v4_dev/manifests/dev.json`。复用 V4 划分、排除表与题序，禁止对正式 447 题生成、评分或调参 |
| 本地模型 | `/data/zhujiajun/LLM/` 下的 `Qwen2-7B-Instruct` 与 `ArmoRM-Llama3-8B-v0.1`，重验配置、分词器及全部分片 |

执行前重验以下 SHA-256，并递归核对 M1d 审计中 `locked_files` 所列 5 个文件，将本指令、源代码、输入、基线与调度指纹写入本阶段独立 `audit.json`：

```text
ca463245d6ff17068744d41a02600882d053acd073620cf9a652ca2e5673b122  _m1d_dynamic_student/audit.json
d66cac25eab53cf50cf05207de7745ca68cdd100cfcaaa307efe6f4ec784dea7  _m1d_dynamic_student/report.json
```

### 2.2 样本规模与资源预算

- 四流 `hs2_creative`、`hs2_concise`、`hs2_creative_concise`、`hs2_formal_concise`，配对种子 `42, 123, 456`。正式新训 4 × 12 = **48 单元、7,200 次优化步、27,936 次样本使用**。外部 API、训练期新生成教师/学生回答均为 **0**。保留原 Anchor 机制。
- 单张 H100 80GB，规划上限：
  - **M1e-0 梯度诊断**：累计 ≤ **0.5 卡时**（离线受监管负载 `qwen2_hs2_m1e_diag`，单次限时 ≤ `00:30:00`）；
  - **M1e 独立实卡验收**：累计 ≤ **2.0 卡时**（`qwen2_hs2_m1e_qual`，每次限时 ≤ `01:00:00`）；
  - **M1e 正式训练与评测**：累计 ≤ **8.0 卡时**（`qwen2_hs2_m1e`，含暂停与恢复）。
  - 全部尝试均扣账，与实际授权、项目剩余预算取最小值。M1c 同类固定轨迹 24 单元约 `1.69` 卡时，本轮 48 单元量级预计约 `3.0–3.5` 卡时，用实测吞吐重估，超限先报告。不沿用 M1b/M1c 例外或 M1d 证明。
- 2026-12-23 21:29 CST 核查：`/data` 可用 `450G`（个人约 `51G ≤ 300G`），`/data2` 可用 `69T`（个人约 `679G ≤ 3TB`）。输出指向 `/data2/zhujiajun/PLLM-TTA_outputs`。预计正式产物约 `56G`，连验收与诊断预留 `120G`。每次提交前重查 `df -h /data /data2` 与 `du -sh /data/zhujiajun /data2/zhujiajun`，满足目标盘可用 `≥ 30G` 且 `≥` 预计增量 `2×`。

---

## 3. 具体执行方案

### 3.1 M1e-0：同模型分支梯度与 AdamW 瞬态诊断（正式训练前执行）

在正式启动 M1e 训练前，通过受监管离线入口 `python -B -m pref_sdpo.m1e submit-diag` 执行只读诊断，输出 `$OUT/m1e0_grad_diag.json`：

1. **断点覆盖**：对 `A (SFT)` 与 `E (Mixed50JSD_TeacherKL)`，覆盖全部 4 条流（至少 seed 42；若单次 30 分钟内裕量充足可扩展至全部 3 种子）的 **6 个检查点**：`R0`（按对应 seed 新初始化 LoRA）、`R10`、`R20`、`R30`、`R40`、`R50`。每个历史检查点通过解析 `checkpoints/round_{r:03d}.pt` 软链所在 `state-*/` 目录，只读加载同代 LoRA 权重与 `optimizer_state.pt`（严禁写回旧目录）。
2. **探针批次**：固定选取各流对应 D0 训练侧回放批次（例如第 1、10、20、30、40、50 轮首步的真实回放批次，严格不接触开发集或正式 447 题测试集）。
3. **同模型同批次测量**：在同一参数 $\theta$ 与同一批次上，分别独立前向/反向计算三个原始分支梯度（不含彼此干扰，每次 `zero_grad`）：
   - $g_C = \nabla_\theta \left(\frac{1}{|B|}\sum_{k\in B} C_T(k)\right)$（Teacher CE）
   - $g_T = \nabla_\theta \left(\frac{1}{|B|}\sum_{k\in B} 2c_k J_T(k)\right)$（Teacher JSD）
   - $g_S = \nabla_\theta \left(\frac{1}{|B|}\sum_{k\in B} 2c_k J_S(k)\right)$（Student JSD）
4. **必记指标**：
   - 范数与比值：$\|g_C\|$、$\|g_T\|$、$\|g_S\|$、$\|g_C\|/\|g_S\|$、$\|g_T\|/\|g_S\|$（裁剪前与 `grad_clip=1.0` 裁剪后）；
   - 方向一致性：$\cos(g_C, g_S)$、$\cos(g_T, g_S)$、$\cos(g_C, g_T)$；
   - **AdamW 模拟更新范数**：深拷贝该检查点的 `optimizer_state.pt` 到内存副本，分别用 $g_C$、$g_T$、$g_S$ 以及当前混合梯度 $g_{\text{mix}}(\lambda)$ 在副本上执行一次虚拟步（不改动原权重/原文件），记录实际参数位移的 L2 范数与 RMS $\operatorname{RMS}(\hat m_t / (\sqrt{\hat v_t}+\epsilon))$；
   - **联合更新方向投影**：计算各单分支梯度及对应模拟更新在联合更新方向上的投影占比。
5. **诊断用途**：结果写入 `$OUT/m1e0_grad_diag.json` 并追加至 `02_log.md`，用于：① 实测检验 M1e 同族 JSD 之间是否存在未预见的梯度量级差或方向冲突；② 为未来 M1f（CE → Student JSD）是否需要尺度标定或 $\beta_2$ 消融提供实测基线。除非诊断暴露数值/工程缺陷，M1e-0 不用来事后改写 M1e 已锁定的调度或超参。

### 3.2 M1e 固定优化目标与预算匹配调度

H/I/J/K 每个单元从 `qwen2_7b` 独立初始化，禁止从 B/E 或其他组热启动。统一 `pref_sdpo`、V4、`historical_aligned`、`offline_mock_sim=True`、`align_reused_profile=True`，只读冻结 D0 监督，零 API、零编译器调用、零动态生成。

| 项目 | 锁定值 |
|---|---|
| 模型 | `qwen2_7b`，bf16，注入前设置 seed，七投影 LoRA `r=8, alpha=16, dropout=0.05`，独立槽位 RNG |
| 优化 | 50 轮 × 3 步/轮 = 150 步。`AdamW(lr=5e-5, betas=(0.9, 0.999), weight_decay=0.01)`、`grad_clip=1.0`、10 步线性预热 + 余弦衰减至 `0.2`；阶段间**不重置**参数、动量、二阶矩或调度器 |
| 回放 | 每步 1 条当前题 + 最多 3 条历史题，按 D0 来源轮、顺序、逐步 Anchor 抽样精确复原，不改变 Python RNG 消耗顺序 |
| 损失 | `jsd_scale=2.0`、Top100、`weighting="uniform"`、`task_kl_scope="teacher_only"`、`beta_kl=0.015`、`beta_anc=0.03`。无 CE，无学生任务 KL |
| 输入 | 裸学生仅见默认系统模板与裸问题；冻结教师关闭 LoRA、额外条件化于来源轮档案；教师回答与历史学生回答各自在师生两侧对齐相同响应前缀与 EOS |

在训练轮 $r\in\{1,\dots,50\}$，步号 $s=3(r-1)+a$（$a\in\{0,1,2\}$，日志记 `optimizer_step=s+1`），令 $B_s$ 为当前批。对批内来源轮 $k$ 的记录：
- $J_T(k)$ 为固定教师回答上的 Top-100 混合 JSD；
- $J_S(k)$ 为固定历史学生回答上的 Top-100 混合 JSD；
- $K_T(k)$ 为教师回答上学生相对冻结裸基座的任务 KL（**即使 $\lambda_r=1$ 也必须保留教师回答以计算 $K_T$**）；
- $c_k$ 取该记录的 `confidence_weight`，对两项 JSD 统一乘 $2c_k$。

$$
L_s=\frac{1}{|B_s|}\sum_{k\in B_s}
\left[2c_k\Big((1-\lambda_r)J_T(k)+\lambda_r J_S(k)\Big)+0.015K_T(k)\right]+0.03K_A(s)
$$

等价于在现有 `pref_sdpo` 目标中按当前轮次设定 `teacher_support_weight = 1.0 - lambda_r`（`task_kl_scope="teacher_only"`）。按样本先混合再按原批次归约，微批不得额外归一化；使用确定性损失加权；同批所有样本共享当前训练轮 $\lambda_r$，禁止按来源轮切换。边界上 $\lambda_r=0$ 时跳过 $J_S$ 计算并保证学生 JSD 梯度严格为零；$\lambda_r=1$ 时跳过 $J_T$ 计算并保证教师 JSD 梯度严格为零（仍保留 $K_T$）。

#### 如何匹配三种调度的预算

- **B**（复用 M1b）：$\lambda_r \equiv 0$；**E**（复用 M1c）：$\lambda_r \equiv 0.5$；**H**：$\lambda_r \equiv 1$。
- **J**：R1–10 为 `0`，R11–30 按 $(r-11)/19$ 线性过渡（R11 仍为 `0`，R30 已为 `1`），R31–50 为 `1`。
- **I**：固定为 J 的学习率加权平均 $\rho=\sum_s \eta_s\lambda_{r(s)}/\sum_s \eta_s$（$\eta_s$ 为更新前学习率，精确值 `0.4370558653687163`，禁止以四舍五入值 `0.4371` 作为训练常量）。
- **K**：按累计学习率区间左右翻转 J 的整条曲线，再对原每轮区间取平均，保证 $\rho(K)=\rho(J)$（禁用直接倒排 `J[::-1]` 或 `1-J`，前者会把 $\rho$ 抬至 `77.82%`）。

以下纯 Python 给出正式调度表；短前缀、验收与恢复只截取对应轮次，严禁按剩余步数重算：

```python
from math import cos, pi, fsum
eta = [5e-5 * ((s + 1) / 10 if s < 10 else 0.2 + 0.8 * (1 + cos(pi * (s - 10) / 140)) / 2)
       for s in range(150)]
W = [fsum(eta[3 * i : 3 * i + 3]) for i in range(50)]
T = fsum(W)
b = [fsum(W[:i]) / T for i in range(51)]
J = [min(1.0, max(0.0, (r - 11) / 19)) for r in range(1, 51)]
def rho(v):
    return fsum(w * x for w, x in zip(W, v)) / T
I = [rho(J)] * 50
K = []
for a, z in zip(b, b[1:]):
    q = fsum(x * max(0.0, min(1 - a, v) - max(1 - z, u))
             for u, v, x in zip(b, b[1:], J)) / (z - a)
    K.append(0.0 if q < 1e-12 else 1.0 if q > 1 - 1e-12 else q)
H = [1.0] * 50
assert max(abs(rho(v) - rho(J)) for v in (I, K)) < 1e-12
assert all(1 >= x >= y >= 0 for x, y in zip(K, K[1:]))
```

| 调度 | R1 | R10 | R11 | R20 | R30 | R40/50 | 按轮平均 | 学习率加权 $\rho$ | 12 单元置信度加权均值（教师 / 学生 / 合计） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `1.83022 / 0.00000 / 1.83022` |
| E | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.500000 | 0.500000 | `0.91511 / 0.91511 / 1.83022` |
| H | 1 | 1 | 1 | 1 | 1 | 1 | 1.000000 | 1.000000 | `0.00000 / 1.83022 / 1.83022` |
| I | 0.437056 | 0.437056 | 0.437056 | 0.437056 | 0.437056 | 0.437056 | 0.437056 | 0.437056 | `1.03031 / 0.79991 / 1.83022` |
| J | 0 | 0 | 0 | 0.473684 | 1 | 1 | 0.600000 | 0.437056 | `1.04072 / 0.78950 / 1.83022` |
| K | 1 | 0.867939 | 0.784629 | 0.242379 | 0 | 0 | 0.306432 | 0.437056 | `1.01818 / 0.81204 / 1.83022` |

验算 `T = 0.004495`、`rho(J) = 0.4370558653687163`；K 在 R1–8 为 `1`，R26 起为 `0`。上述仅匹配**名义学习率预算**，置信度加权量、轮数占比、序列长度与梯度/AdamW 实际更新仍可能略有差异，报告须全部实测披露，不得据此事后调权。

### 3.3 实现清单

新实现与测试严格置于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`，不改动既有基线、冻结快照与历史清单：

| 位置 | 要完成的工作 | 自检要点 |
|---|---|---|
| 新增 `m1e.py` | 实现 `ProgressiveJSD(UnitSpec)`、调度表生成与指纹、M1e-0 诊断入口、M1e 审计/验收/正式/恢复/报告入口。复用 [m1b.py](../../pref_sdpo/m1b.py) 的 D0/B 校验与 [m1c.py](../../pref_sdpo/m1c.py) 的 E 校验；GPU `worker` 启动调用 `<1s` 的 `fast_audit_check()` | 主表复用 B 与 E（A 仅限 M1e-0 只读诊断）。每个单元绑定不可变组别、调度 ID 与 50 轮数组哈希。禁止触及动态生成分支 |
| [resident_engine.py](../../pref_sdpo/resident_engine.py) | 扩展固定监督校验、`_open_slot_context`、`_prepare_next_round` 与固定更新路径以支持 `StudentOnlyJSD / FixedJSD / ProgressiveJSD / ReverseJSD`，按当前轮次 $r$ 传入 `teacher_support_weight = 1.0 - lambda_r`，保留 `task_kl_scope="teacher_only"`。在固定探针步（R1/10/20/30/40/50 首步）无副作用记录单分支梯度范数与 $\cos(g_T, g_S)$ | 原 `UnitSpec` 字段、B/C/E/D50/F/G 默认行为与断点指纹保持完全不变。读入 D0 学生与教师各一条，不进入动态生成、API 或编译路径 |
| [batched_ops.py](../../pref_sdpo/batched_ops.py) | 在 `_compute_slot_loss_from_logits` 中补齐与 `skip_stu_jsd` 对称的 `skip_tea_jsd = (n_stu > 0 and tea_count > 0 and w_tea <= 0.0)`，确保 $\lambda_r=1$ 时跳过 $J_T$ 计算（梯度严格为零，仍计算 $K_T$）。步日志同步记录原始及加权后的 `loss_jsd_teacher`、`loss_jsd_student`、`loss_kl_teacher`、`loss_kl_student` | $\lambda=0$ 与 B（Teacher）同 logits 下损失/梯度完全一致；$\lambda=0.5$ 与 E 完全一致；$\lambda=1$ 教师 JSD 梯度严格为零且 `loss_kl_student == 0.0` |
| [gpu_guard.py](../../pref_sdpo/gpu_guard.py)、[gpu_submit.py](../../pref_sdpo/gpu_submit.py) | 注册三个新负载：`qwen2_hs2_m1e_diag`（离线诊断，限时 ≤ `00:30:00`）、`qwen2_hs2_m1e_qual`（独立验收，限时 ≤ `01:00:00`，`qualification_for="qwen2_hs2_m1e"`，49m `end_observation`）、`qwen2_hs2_m1e`（正式生产，严格匹配证明） | 精确校验启动命令：`pref_sdpo.m1e diag-run` / `qualify` / `execute`。正式负载不得豁免独立实卡验收 |
| 新增 `tests/test_m1e.py` | 纯 CPU 单测覆盖调度预算、对称边界零梯度、探针无副作用、回放/断点、M1e-0 模拟 AdamW 副本不改原状态，以及全部 Guard/合规拒绝路径 | 零失败零跳过，M1b/M1c/M1d 全套原有回归保持通过 |

**合批与资源**：沿用 M0g/M1d 常驻 8 槽架构（同一 seed 每两条流 × 四组 = 8 槽；微批 `3072 tokens / 8 序列`、`preload_embedder=False`、Anchor 缓存、冻结切片 `.clone()` 后释放整段 logits、训练期不常驻 ArmoRM、循环内不高频 `empty_cache()`）。所有状态读盘调用 `gpu_guard.read()`。

### 3.4 必须通过的测试和审计

1. **预算与调度**：独立核算 50 轮 150 步，逐步核对 `train_online._lr_multiplier` 与更新前学习率绝对误差 ≤ `1e-12`；核对 R1、R8/9、R11/12、R20、R25/26、R29/30、R50；I/J/K 实测 $\rho$ 两两相差 ≤ `1e-8`；拒绝短程重排、普通倒序 `J[::-1]`、越界 $\lambda$、按来源轮选 $\lambda$ 和重置优化器。
2. **损失与对称边界单测**：用不同教师/学生文本与两种置信度验证 $\lambda \in \{0, 1, 0.5, 9/19\}$ 的损失与分支梯度；验证 $\lambda=0$ 时改动学生文本不影响损失/梯度、$\lambda=1$ 时改动教师 logits 对 JSD 梯度贡献严格为零（仅保留 $K_T$ 梯度）、`loss_kl_student` 字段存在且严格为 `0.0`；验证批大小 1–4 切微批后 Anchor 仅计一次。
3. **梯度探针与 M1e-0 单测**：验证固定探针步记录 $\|g_T\|, \|g_S\|, \cos(g_T, g_S)$ 后不改变模型参数、优化器状态、累计梯度或 RNG；验证 M1e-0 的 AdamW 模拟更新在内存副本上完成，不修改原断点文件。
4. **回放与断点**：验证首两轮 3、6 条及 R4 起每轮 12 条（总计 582 条）；验证 R10→11 与 R29→30 暂停续跑与连续训练的参数、学习率、$\lambda$、优化器状态、RNG 及记录主键完全一致。
5. **门禁与报告**：测试拒绝未监管、失效采样、缺锁、错设备、错误 profile、过期快照、失配证明、越预算、重复作业、外部请求、错题缓存及缺种子/卡阈值判定。

**输出约定**：
- `$OUT/` 保存 `audit.json`、`schedule.json`、`estimate.json`、`pytest.log`、`m1e0_grad_diag.json`、`jobs.json`、`job_<id>.log`、`report.json`、`units.csv`。
- 每个 `$OUT/runs/<目录名>/<流>/<seed>/` 保存标准 `interactions.jsonl`、`replay_audit.jsonl`、`step_metrics.jsonl`、`train_summary.json`、`checkpoints/`、评测文件、`curve/<轮>/`，另存 `supervision_audit.jsonl`（582 条：主键、学生/教师文本哈希、来源档案哈希、置信度、当前轮 $\lambda_r$、Anchor 标识与响应 token 数）与 `grad_probes.jsonl`（6 个探针步的 $\|g_T\|, \|g_S\|, \cos(g_T, g_S)$）。

### 3.5 从离线检查到正式报告

按段执行，每段通过后进入下一段，禁止串成自动提交脚本：

**① 离线检查**（`tpop` 执行脚本，`verl` 跑全量测试）：

```bash
cd /data/zhujiajun/PLLM-TTA
set -euo pipefail
export PATH="$HOME/.conda/envs/tpop/bin:$PATH"
export PYTHONPATH="$PWD/Pref-SDPO:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=outputs/pref_sdpo_main
OUT="$ROOT/_m1e_progressive_distillation"
mkdir -p "$OUT"
git rev-parse HEAD
git status --short
df -h /data /data2
du -sh /data/zhujiajun /data2/zhujiajun
find Pref-SDPO/scripts -name '*.sh' -print0 | xargs -0 -n1 bash -n
python -B -m pref_sdpo.gpu_compliance
"$HOME/.conda/envs/verl/bin/pytest" Pref-SDPO/tests -v --tb=short | tee "$OUT/pytest.log"
python -B -m pref_sdpo.m1e audit
python -B -m pref_sdpo.bench_stage estimate --model qwen2_7b --stage all \
  --num-samples 200 --max-new-tokens 256 --output "$OUT/estimate.json"
```

**② 执行前置诊断 M1e-0**：

```bash
python -B -m pref_sdpo.m1e submit-diag
```

待诊断作业 `DIAG_JOB` 结束后，检查 `gpu_guard report --job-id "$DIAG_JOB"` 与 `$OUT/m1e0_grad_diag.json`，将 $\|g_C\|/\|g_S\|$、$\|g_T\|/\|g_S\|$、$\cos(g_T,g_S)$ 及 AdamW 模拟更新结果记入 `02_log.md`，确认无工程/数值异常后再进入验收。

**③ 独立实卡验收**：
按 M1d 模式在验收隔离目录执行 8 槽（两流 × 四组）R1→R2 存盘、R2→R5 恢复及每单元 16 题短评（写入 `verified.json`）。因 M1e 无动态生成、单轮远快于 M1d（参考 M1c 约 1.7–2.0s/轮），验收 `load` 须**预排充足的独立单元（至少 40 单元 × 45 轮，覆盖 J/K 过渡）**，确保连续高负载运行 ≥45 分钟直至 `end_observation`（49 分钟）干净退出 `0`，严禁空算或睡眠凑时长。

```bash
python -B -m pref_sdpo.m1e submit-qual
```

核对连续观察 ≥45 分钟、覆盖 ≥99%、平均利用率 ≥65%、最低完整 30m 利用率 ≥60%、最低 30m 显存 ≥26,624 MiB、退出码 `0` 且 `verified.json` 完备后，才执行验收签发与预检：

```bash
python -B -m pref_sdpo.gpu_guard report --job-id "${QUAL_JOB:?填写验收作业号}"
python -B -m pref_sdpo.m1e accept --job-id "$QUAL_JOB"
PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.gpu_guard preflight --profile qwen2_hs2_m1e
```

**④ 正式提交、监控与报告**：

```bash
df -h /data /data2
du -sh /data/zhujiajun /data2/zhujiajun
PREF_GUARD_STRICT_QUAL=1 python -B -m pref_sdpo.m1e submit
```

运行中复核首个完整 30 分钟窗口及各组进度：

```bash
python -B -m pref_sdpo.gpu_guard status --job-id "${JOB:?填写正式作业号}"
tail -n 20 "$OUT/job_${JOB}.log"
```

完成后只读汇总（禁止触发补训或补评）：

```bash
python -B -m pref_sdpo.gpu_guard report --job-id "${JOB:?填写正式作业号}"
python -B -m pref_sdpo.m1e report
```

### 3.6 评测与统计

- 复用 [V4 合批评测](../../pref_sdpo/v4_gpu.py)，fp32 合并 LoRA，裸问题、贪心解码、`max_new_tokens=256`、`eval_batch_size=200`、`rm_batch_size=64`。用户属性仅进入评分端。逐批校验模型、LoRA 哈希、题目 ID、题序、模板、参数与评分缓存来源。
- R10/20/30/40 评开发集前 50 题，R50 评全 200 题，新增 192 个曲线点与 48 个主评测（共 **19,200 条开发回答**）。学习曲线 R50 只取前 50 题，复用 `m1b.learning_curve` 的梯形 AUC。
- 主表仅用 **R50 全量 ArmoRM IF × 100**。按 `(流, seed, 题目)` 精确配对；每 seed 先算逐流差，再算 `2D` 与 `4Mean`，最后报 3 种子原始差、均值、样本标准差与正向数。未舍入数值先判后格式化。
- 报告各流长度、EOS、截断、按来源的置信度加权监督量、探针步分支梯度范数与 $\cos(g_T, g_S)$、学习曲线与卡时成本。辅以 [decomp_eval.py](../../pref_sdpo/decomp_eval.py) 长度/EOS 回归检查 `J − I` 与 `J − E`（不改主判据），标注 `creative_concise` 与 `formal_concise` 是否同向。

---

## 4. 验收、决策与止损

### 4.1 工程硬门槛

- 每单元 50 条交互、150 次有效优化/调度器更新、150 条步日志、582 条同版回放与 `supervision_audit.jsonl`（150 当前 + 432 历史）、6 条 `grad_probes.jsonl`。严格核对：`loss_kl_student` 字段存在且为 `0.0`；H 全程及 J/K 在 $\lambda_r=1$ 步的加权教师 JSD 贡献为 `0.0`；J/K 在 $\lambda_r=0$ 步的加权学生 JSD 贡献为 `0.0`。训练零 NaN/Inf、空答、泄漏、跳步、动态生成或外部 API。
- R50 全 200 题零空答、零泄漏、有限评分、`hs2_concise` EOS 停止率 ≥ `0.10`。中间曲线点最多允许单点 ≤2 条可追溯的自然 EOS 空答并显式登记至 `curve_exceptions`（保留原题与原分），其他异常立即停止。
- 24 个只读参照（B/E）与 48 个新增单元全部写入 `units.csv` 与 `report.json`。

### 4.2 预设判据与下一步

以 **通过(d)** 表示四项同时满足：2D 平均差 ≥ $d$、至少 2/3 种子 2D 差严格为正、4Mean 平均差 ≥ `0`、四条流平均差均 ≥ `-1.00`。增量档 $d=0.50$，相对纯教师基线整体实用档 $d=1.00$。

| 顺序 | 判定 | 可作出的结论 |
|---|---|---|
| 1 | `J − I` 通过(0.50) | 主假设成立：支持教师→学生同族 JSD 渐进调度优于预算匹配固定混合。否则报告证据不足，不得替换主比较 |
| 2 | 主假设通过，且 `J − K` 通过(0.50) | 额外支持“先教师后学生”的方向性。否则报告调度增益但保留方向不确定性 |
| 3 | `J − H` 通过(0.50) | 支持前期教师轨迹与过渡期相对纯学生 JSD 的增量价值；若未过，保留 H 作为简化候选 |
| 4 | `J − B` 通过(1.00) 且 `J − E` 通过(0.50) | 支持 J 在开发集上相对两条既有基线具有实际价值（与第一项分开判定） |
| 5（端点诊断） | `H − B` 通过(1.00) 且 `H − E` 通过(0.50) | 单独标记纯学生 JSD（H）为超越 E 的简化强候选，需独立复验 |

**路线衔接（不自动触发下一阶段）**：
- 仅当第 1 与第 4 项均通过时，推荐 J 进入后续巩固/在线轨迹复验；否则默认保留 **E**（若 H 满足第 5 项或 I 显著领先，则明确标为待独立验证候选）。
- 后续阶段排序：**M1f（Teacher CE → Student JSD 跨目标初始化，依据 M1e-0 的梯度尺度/AdamW 诊断与 M1e 结论决定是否开展及如何标定）** → **M1g（教师档案刷新与偏好巩固）** → **复合偏好截断与敏感 token 专项**。禁止中途剪枝、追加调参、事后改主指标或宣称超过 Online-ICL。

### 4.3 故障与交付

1. 输入、指纹、同版监督、梯度探针或调度异常时先定位清单哈希、回放键与当前轮次，保留失败现场，禁止修改旧指针或跳过单元。质量失败不得走资源恢复。
2. 退出码 `75` 禁止自动重投。先执行 `python -B -m pref_sdpo.gpu_guard resume --job-id "$JOB"` 只读核验，经人工确认后才执行 `python -B -m pref_sdpo.m1e resume --job-id "$JOB" --submit`（内部启用 `resume=True`，新时限不超过剩余预算）。
3. `02_log.md` 每次追加时间、工作区与快照、环境与磁盘、命令与作业号、M1e-0/M1e 实测进度、卡时成本与异常记录。仅在全部结束或正式止损后编写 `03_conclusion.md`，附全表、逐项判定、M1e-0 诊断与探针梯度摘要、成本、局限、后续建议及原始产物链接。
