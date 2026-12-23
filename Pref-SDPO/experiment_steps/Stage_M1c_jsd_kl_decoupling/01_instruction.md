# M1c：分离固定学生轨迹 JSD 与任务 KL 贡献（2×2 因子对照）
2026-12-22 锁定。承接 [Stage M1b 结论](../Stage_M1b_student_trajectory/03_conclusion.md)，针对 M1b 中 `D50 (Mixed50)` 相对 `B (Teacher)` 一致领先（`4Mean=+1.71±0.52`、`2D=+0.96±0.74`、`3/3` 种子正向）但同时改变了 JSD 监督轨迹与任务 KL 计算范围的问题，开展 $2 \times 2$ 因子拆解实验。不触碰正式测试集，不调用模拟用户或裁判 API（0 API）。

## 1. 实验目标（Objective）
在完全固定 M1b 监督、档案时间表、回放抽样、Anchor 池与初始化种子的前提下，独立分离：
- **纯学生 JSD 贡献**：在固定教师/历史学生轨迹上，将 JSD 从 $J_T$ 改为 $0.5 J_T + 0.5 J_S$ 的主效应 $\Delta_{\text{JSD}} = \frac{1}{2}[(E - B) + (D50 - C)]$；
- **纯学生 KL 贡献**：在任务 KL 正则（$\beta_{\text{kl}} = 0.015$）中纳入固定历史学生轨迹（$K_T \to 0.5 K_T + 0.5 K_S$）的主效应 $\Delta_{\text{KL}} = \frac{1}{2}[(C - B) + (D50 - E)]$；
- **交互效应**：$\Delta_{\text{int}} = (D50 - E) - (C - B)$；
- **混杂排除**：同步校验 `Creative` 与全流在控制回复长度及 EOS 截断状态后的残差增益。

## 2. 前置依赖与环境边界（Prerequisites & Constraints）
- **前置结论**：复用 M1b 已完成并验收的 **B (`Teacher`)** 与 **D50 (`Mixed50`)** 共 24 个单元产物（`outputs/pref_sdpo_main/_m1b_fixed/resume_121996/{Teacher,Mixed50}/`）及锁定输入清单 `audit_four_prod.json`（不修改历史产物）。
- **新增单元**：仅训练与评测 **`C`**、**`E`** 两组 × 4 条 HS2 流（`creative`、`concise`、`creative_concise`、`formal_concise`）× 3 个随机种子（`42, 123, 456`）= **24 单元 / 3,600 optimizer 步**。
- **硬件与预算**：单卡 H100 80GB，预期 24 单元训练+评测合计约 **1.5–2.0 卡时**（设置时限 `06:00:00`），**0 外部 API**。须通过 `pref_sdpo.gpu_submit.submit_job` 正式入口提交，严格保留 GPU Guard（30 分钟均值利用率 >50%、显存 ≥24,576 MiB）、设备锁、M0b/M0c 合规门禁与退出码 75 人工确认规则。
- **磁盘容量与配额**（2026-12-22 核查）：`df -h /data /data2` 可用 `453G / 70T`；`du -sh /data/zhujiajun` 为 `48G`（上限 `300G`），`/data2/zhujiajun` 约 `605G`（上限 `3TB`）。M1c 产物落盘 `outputs/pref_sdpo_main/_m1c_decouple/`，24 单元（含 R10/20/30/40/50 检查点与日志）预计新增 `≤ 55G`，远低于安全余量与配额红线；提交前须再次复查 `df -h` 与 `du -sh`。

## 3. 具体执行方案（Execution Plan）
### 3.1 四组 $2\times 2$ 对照矩阵
冻结参数与 M1b 完全对齐：`Qwen2-7B-Instruct` 7 投影 LoRA `8/16/0.05`、`AdamW lr=5e-5`、10 步线性预热 + 余弦衰减至 `0.2`、50 轮 × 3 步/轮（150 步）、同版历史回放最多 3 条（582 条回放）、`beta_kl=0.015`、`beta_anc=0.03`、`jsd_scale=2.0`、`topk=100`、`max_new_tokens=256`、`fp32` 合并推理。

| 组别 | 代号 | `student_rollouts` | `teacher_support_weight` | `task_kl_scope` | JSD 损失 | 任务 KL | 状态 |
|---|---|---|---|---|---|---|---|
| **B** | `Teacher` | 无 | `1.0` | `all` | $J_T$ | $K_T$ | 复用 M1b |
| **C** | `TeacherJSD_MixedKL` | 固定 D0 历史学生 | `1.0` | `all` | $J_T$（跳过学生 JSD 计算，零学生蒸馏梯度） | $0.5 K_T + 0.5 K_S$ | **新增 12 单元** |
| **E** | `Mixed50JSD_TeacherKL` | 固定 D0 历史学生 | `0.5` | `teacher_only` | $0.5 J_T + 0.5 J_S$ | $K_T$（仅教师轨迹） | **新增 12 单元** |
| **D50** | `Mixed50` | 固定 D0 历史学生 | `0.5` | `all` | $0.5 J_T + 0.5 J_S$ | $0.5 K_T + 0.5 K_S$ | 复用 M1b |

### 3.2 工程实现要点
1. `pref_sdpo/batched_ops.py`：`execute_batched_optimizer_step` / `_compute_slot_loss_from_logits` 新增 `task_kl_scope: str = "all"`（允许 `"all"` 与 `"teacher_only"`）；当 `teacher_support_weight >= 1.0` 时跳过学生轨迹的 `distillation_jsd` 计算（`stu_jsd` 零计算、零梯度）；在 `stats` 中额外记录分解项 `loss_jsd_teacher`、`loss_jsd_student`、`loss_kl_teacher`、`loss_kl_student`。
2. `pref_sdpo/resident_engine.py`：`UnitSpec` 新增 `task_kl_scope: str = "all"`，透传至 `execute_batched_optimizer_step`；当 `fixed_arm in ("Mixed", "Mixed50", "TeacherJSD_MixedKL", "Mixed50JSD_TeacherKL")` 时加载固定 D0 历史 `student_rollouts`。
3. `pref_sdpo/m1c.py`：
   - 继承 M1b 的 `audit()` 与固定监督校验，校验复用 M1b `B`/`D50` 产物（24 单元）的完整性与输入指纹；
   - `C`/`E` 新增 24 单元使用 `resident_engine`（`--num_slots 8`，微批 `3072/8`）训练，评测复用 [v4_gpu.py](../../pref_sdpo/v4_gpu.py)（`eval_batch_size=200` + GPU 基础权重缓存 + 延迟加载 `ArmoRM` + 滑窗预取，`rm_batch_size=64` 兼容 `learning_curve()`）；
   - `report` 阶段：保持 **R50 严格零空答门禁**；对中间 `curve/10,20,30,40` 检查点若出现极个别模型自然 EOS 空答，允许按白名单/审计显式登记至 `curve_exceptions` 而不阻断报告；输出 `table`、`curves`、分流长度/截断控制残差及分解效应。
4. 测试与合规：在 `Pref-SDPO/tests/test_m1c.py` 补充单元测试验证 `C` 组对学生 JSD 零梯度但保留学生 KL 梯度、`E` 组对学生轨迹零任务 KL 梯度但保留学生 JSD 梯度、异常参数拒绝路径及无 Guard 拒绝路径；提交前通过 `pref_sdpo.gpu_compliance` 与全量 `pytest`。

### 3.3 执行命令（从 `PLLM-TTA` 根目录，离线单线程 + `PYTHONPATH=Pref-SDPO:.`）
1. `python -B -m pref_sdpo.m1c audit`（核对 M1b 输入与 B/D50 基线指纹一致）；
2. 按 M0b/M0c 规则完成负载预估（`pref_sdpo.bench_stage estimate`）及独立资格验收或用户显式授权后，运行 `python -B -m pref_sdpo.m1c submit`；
3. 作业完成后运行 `python -B -m pref_sdpo.m1c report`，产物输出至 `outputs/pref_sdpo_main/_m1c_decouple/report.json`。

## 4. 验收门槛与分支决策（Go / No-Go & Branching）
### 4.1 工程与质量验收（硬门禁）
- **训练完整性**：24 个新增单元均实际更新 150 步、582 条同版回放、0 NaN、0 空答、0 思考泄漏、0 跳步、0 外部 API；`C`/`E` 在 `step_metrics.jsonl` 中的 `loss_jsd_student==0`（C）和 `loss_kl_student==0`（E）精确成立。
- **主评测完整性**：24 个新增 R50 单元（完整 200 开发题）0 空答、0 泄漏、有限 ArmoRM 分数、`hs2_concise` EOS 停止率 ≥ 0.10；B/D50 复用单元严格一致。

### 4.2 机制归因判定（决定 M1d 方向）
- **情形 1（学生 JSD 主导）**：$\Delta_{\text{JSD}}$ 解释 $D50 - B$（`2D` 或 `4Mean`）收益的 $\ge 65\%$ 且 $C - B \approx 0$ → 进入 **M1d**，验证动态实时学生轨迹蒸馏（可简化为 `teacher_only` KL）。
- **情形 2（学生 KL 主导）**：$\Delta_{\text{KL}}$ 解释 $\ge 65\%$ 且 $E - B \approx 0$ → 停止扩大纯 JSD 蒸馏叙事，转向研究**学生状态分布覆盖 KL 正则**。
- **情形 3（JSD + KL 强协同）**：$\Delta_{\text{int}} > 0$（至少 2/3 种子正向）且 $D50$ 明显高于 $\max(C, E)$ → 进入 **M1d** 时完整保留双轨迹 JSD + 双轨迹 KL。
- **情形 4（长度/截断混杂）**：控制回复长度与 EOS 截断后，$D50 - B$ 的 `Creative` 与 `4Mean` 增益消失 → 暂停 M1d，优先排查 256 token 截断与长度偏置。
