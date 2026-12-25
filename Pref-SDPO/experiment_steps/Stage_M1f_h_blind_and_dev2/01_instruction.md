# M1f：`StudentOnlyJSD (H)` 复合偏好分解盲评与独立 `dev_v2` 泛化验证

2026-12-24 草案（待审阅锁定） · Qwen2-7B-Instruct · HelpSteer2 开发集 · **0 新训练**

> **阶段定位（五步规划之 Step 1）**　在 [M1e](../Stage_M1e_progressive_distillation/03_conclusion.md) 中，极简端点 `H (StudentOnlyJSD, λ≡1)` 取得全场最高 ArmoRM 复合偏好分（2D `67.497`、`H − E = +0.643`、`H − B = +1.552`、`H − A = +1.266`），但同时伴随全场最高截断率（`54.0%` vs `E 49.0%`）与单维微降（`creative −0.299`、`concise −0.191`）。在投入新 D0 种子或 KL 消融前，本阶段通过 **0 重训** 验证一个核心问题：**`H` 相对 `E / A / B` 的收益，究竟是真实的复合偏好联合满足能力提升，还是特定 200 题过拟合或长度/奖励模型偏差？**

---

## 1. 实验目标（Objective）

1. **Layer 1（零外部 API，独立 `dev_v2` + 单维拆解）**：
   - **已有 200 题（`dev.json`）单维 ArmoRM 拆解**：对 `H` 与 `I`（以及复用 M1c-Decomp 的 `A / B / E`）在两条复合流（`hs2_creative_concise`、`hs2_formal_concise`）上的 R50 回答进行单维 `ArmoRM-Llama3-8B-v0.1` 评分（`creative` + `concise`；`formal` + `concise`），计算单维均值、两维差值相关性与 $\text{JSR}_{\text{RM}}$，并按 `eos_stopped` 分层对比。
   - **全新不相交 `dev_v2`（400 题）外推评测**：从 `helpsteer2_train_queries.json`（8,669 题）中**严格排除**全部训练题（3 种子）、`dev.json`（200 题）与 `helpsteer2_val_queries.json`（447 题，严禁触碰），确定性抽样 **400 道全新开发题**，使用已有 `A / B / E / H`（4 组 × 4 流 × 3 种子 = **48 个 R50 检查点**）在无梯度更新下执行贪心解码（`max_new_tokens=256`）与 ArmoRM 评分，检验 `H − E` 在未见开发题上的稳健性。
2. **Layer 2（CPU 节点独立跨家族盲评）**：
   - 直接复用 [M1c-Decomp](../Stage_M1c_decomp_eval/03_conclusion.md) 已通过校准的第三方裁判 `deepseek/deepseek-v4.1-flash-1017`（Pointwise 重测 $\kappa=0.9646 \ge 0.80$，Pairwise 反转率 `8.0% < 10%`），在两条复合流（`hs2_creative_concise`、`hs2_formal_concise`）上执行：
     - **Pointwise 多维分解评分**：对 `H`（6 单元 × 200 题 = 1,200 条；`A/B/E` 可只读复用 `_m1c_decomp_eval/layer2_full/` 同题同协议基线，并抽样 50 题交叉复核一致性），评估 `quality`、`style`、`brevity`、`overall`、`JSR≥4` 与 `JSR_{4,3}`；
     - **双向 Pairwise 盲评（含平局 + 交换 A/B 顺序）**：在 `hs2_creative_concise` 与 `hs2_formal_concise` 上对比 **`H vs E`**（主对照）、**`H vs A`**、**`H vs B`**（匿名回答、双序去偏，先在 50 题核验反转率 `< 10%` 后放大至全 200 题 × 3 种子）。

---

## 2. 前置依赖与环境边界（Prerequisites & Constraints）

- **工作区与只读输入**：从 `/data/zhujiajun/PLLM-TTA` 操作，严禁修改历史目录：
  - `A (SFT)` / `B (Teacher)`：`outputs/pref_sdpo_main/_m1b_fixed/resume_121996/{SFT,Teacher}/{stream}/{seed}/`
  - `E (Mixed50JSD_TeacherKL)`：`outputs/pref_sdpo_main/_m1c_decouple/runs/Mixed50JSD_TeacherKL/{stream}/{seed}/`
  - `H (StudentOnlyJSD)` / `I (FixedJSD)`：`outputs/pref_sdpo_main/_m1e_progressive_distillation/runs/{StudentOnlyJSD,FixedJSD}/{stream}/{seed}/`
  - 既有 Layer 2 Pointwise 缓存（只读参考，校验 prompt 哈希一致）：`outputs/pref_sdpo_main/_m1c_decomp_eval/layer2_full/`
  - 本地权重：`/data/zhujiajun/LLM/{Qwen2-7B-Instruct,ArmoRM-Llama3-8B-v0.1}`；**严禁触碰 `helpsteer2_val_queries.json`（447 题）**。
- **算力与 API 预算**：
  - **Layer 1 单维 ArmoRM + `dev_v2` 48 单元生成与评分**：单卡 H100（排除故障节点 `PREF_SUBMIT_EXCLUDE=gpu04`），预计 **~0.5–0.8 卡时**（上限 `≤ 1.5` 卡时），**0 外部 API**；
  - **Layer 2 盲评**：纯 CPU 节点异步执行（严禁占用 GPU），使用内容哈希磁盘缓存 + `deepseek/deepseek-v4.1-flash-1017`，预计 Pointwise ~1,200 次 + 双向 Pairwise 约 ~3,600–7,200 次调用。
- **磁盘容量与配额**：`/data` 可用 `450G`（个人约 `51G ≤ 300G`），`/data2` 可用 `68T`（个人约 `780G ≤ 3TB`）；本阶段产物落盘 `outputs/pref_sdpo_main/_m1f_h_blind_and_dev2/`，预计增量 `< 2 GB`。

---

## 3. 具体执行方案（Execution Plan）

1. **模块与单测**：在 `Pref-SDPO/pref_sdpo/` 新增 `m1f.py`（复用 `decomp_eval.py` 与 `v4_gpu.py`），在 `Pref-SDPO/tests/` 新增 `test_m1f.py`：
   - `build_dev_v2_manifest()`：生成固定种子抽样的 `dev_v2.json`（400 题），硬断言与 3 种子全部训练题、原 `dev.json`（200 题）、`helpsteer2_val_queries.json`（447 题）**零交集**。
   - `score_dims`（GPU）：对 `H`、`I` 两条复合流（12 单元 × 200 题 × 2 单维）做单维 ArmoRM 评分，合并 `A/B/E` 输出完整单维表与 $\text{JSR}_{\text{RM}}$。
   - `eval_dev_v2`（GPU）：复用 `v4_gpu.evaluate_streams`（`eval_batch_size=200`, `rm_batch_size=64`, `max_new_tokens=256`, `fp32` 合并 LoRA）对 `A/B/E/H` 共 48 个 R50 检查点在 `dev_v2`（400 题）生成与打分（19,200 条回答，无训练），并做 `OLS` 长度/截断控制。
   - `blind_eval`（CPU）：先跑 50 题校准核查（`κ ≥ 0.80`、Pairwise 完全反转率 `< 10%`），通过后执行全量 Pointwise（`H`）与双向 Pairwise（`H vs E`, `H vs A`, `H vs B`）。
2. **离线门禁**：通过 `bash -n`、`pref_sdpo.gpu_compliance` 与全量 `pytest Pref-SDPO/tests`（零失败零跳过）后，方可通过 `pref_sdpo.gpu_submit` 提交 GPU 作业，在 CPU 节点跑盲评。

---

## 4. 验收门槛（Go / No-Go Criteria）与止损决策

### 4.1 工程硬门槛
- `dev_v2` 与全部训练题、旧 `dev.json`（200 题）及正式测试集（447 题）**零重叠**；
- `48` 单元 `dev_v2` 生成/评分覆盖率 `100%`、0 NaN、0 `<think>` 泄漏、`hs2_concise` EOS ≥ `0.10`；
- Layer 2 盲评顺序反转率 `< 10%`，双向平局与非平胜率均按题-种子精确配对统计。

### 4.2 科学判定与下一步分叉（决定是否进入 Step 2 `Stage_M1g_h_kl_ablation`）

| 判据 | 通过条件 |
|---|---|
| **P1（外推泛化）** | `dev_v2`（400 题）上 **`H − E` 2D 平均增益 ≥ `+0.30`**，且至少 **2/3 种子为正**、4Mean ≥ `0`、`OLS` 控制长度与 EOS 后 2D 优势仍为正 |
| **P2（真实联合满足）** | Layer 2 盲评两条复合流均值上：**`H` 的 `JSR≥4` 与 `JSR_{4,3}` 均不低于 `E`**（差值 ≥ `-0.5 pp`），`brevity` 均值不出现显著塌陷（差值 ≥ `-0.10`），且 **`H vs E` 双向净胜率 > `0`**（赢 > 输） |
| **P3（对比基准）** | `H` 在 `dev_v2` 与盲评 `overall` / `JSR` 上均稳定优于 `A (SFT)` 与 `B (Teacher)` |

- **✅ P1 + P2 + P3 全部通过**：确认 `H` 的复合偏好收益真实且可泛化 → **批准进入 Step 2 `Stage_M1g_h_kl_ablation`**（先定型任务 KL 最优配置，再启动 Step 3 5-seed 独立复验）。
- **⚠️ 仅 P1 通过但 P2 显示 `brevity` 明显塌陷 / `JSR` 落后（长度/风格刷分）**：暂不以 `H` 替代 `E`，在 Step 2 中额外评估 `λ=0.75` 折中或长度约束。
- **❌ P1 未通过（`dev_v2` 上 `H` 无法稳定胜过 `E`）**：判定 M1e 中 `H − E` 为特定 200 题/单种子波动，**立即止损，正式锁定 `E (Mixed50JSD_TeacherKL)`**，不再投入 `H` 的 KL 消融与 5 新种子训练。
