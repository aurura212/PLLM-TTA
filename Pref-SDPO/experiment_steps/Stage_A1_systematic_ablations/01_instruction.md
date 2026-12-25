# Stage A1：双支柱系统消融实验指令（Table 2a 记忆编译 + Table 2b 参数内化，终审封板版）

2026-12-25 封板版 · 对应全论文计划 Phase P1 / P2 / P3 · 主基座 `Qwen2-7B-Instruct` · **前置依赖：`Stage_M2a_dual_dataset_baselines` 工程完整性验收通过并封档后启动**

> **跨文档一致性声明**：本指令严格对齐封板后的 [technical_design.md](../../plan/technical_design.md) 与 [full_paper_experiment_plan.md](../../plan/full_paper_experiment_plan.md)（§4.3 Table 2 编号与 Method 支柱顺序严格一致：**Table 2a = 支柱一记忆与闭环编译，Table 2b = 支柱二参数内化**）。已完成以下关键修正：(1) 新增独立在线桥接对照 **`A1_C0_full_fixed_conf`**（`Full Compiler + Fixed Conf=1.0`，27 单元），实现真正的同交互机制无混杂三阶梯；(2) `resident_engine.py` / `batched_ops.py` 已引入独立 `anchor_rng`，确保 `w/o Anchor KL` 与 `Full` 保持完全一致的历史回放序列；(3) 严禁使用正式 447 题测试集性能做波次筛选。

---

## 一、实验目标（Objective）与双支柱消融矩阵

在主基座 `Qwen2-7B-Instruct` 上，围绕两大技术支柱开展严格单变量消融，同时明确区分**正文核心消融（P1）**与**附录扩展消融（P2/P3）**：

### 1.1 Part A（Table 2b — 支柱二：参数内化核心消融，P1 正文，0 额外训练 API）
严格复用 `Stage_M2a` `Pref-SDPO (E)` 同轮档案、师生轨迹与回放顺序（`protocol="v4"`, `replay_mode="historical_aligned"`, **独立 `anchor_rng` 隔离 Anchor 随机流**，**0 模拟用户训练 API**），在 `HelpSteer2`（4 流 × 3 seeds × 447 正式留出题）汇报 **`Crea.↑ | Conc.↑ | 2D↑ | JSR↑ | Quality↑`**（共 **6 组 P1 新训** + 1 组复用 `M2a`）：

| 优先级 | 臂代号 (`arm`) | 论文显示名 | 相对 `Pref-SDPO (E)` 的唯一改动 | 验证目标与严谨解释边界 |
|---|---|---|---|---|
| 参照 | `E_full` *(复用 M2a)* | **Pref-SDPO (Full)** | 无（`0.5/0.5 JSD`, `teacher_only KL=0.015`, `Anchor=0.03`, `Conf=Dynamic`, `Natural EOS=True`） | 完整基准锚点 |
| **P1 正文** | **`A2_0_no_student_jsd`** | `w/o Student JSD` (`B`) | `teacher_support_weight = 1.0`（即 `teacher_only_jsd`） | 隔离学生轨迹 JSD 的净增益（已从 Table 1 迁入消融） |
| **P1 正文** | **`A2_1_no_teacher_jsd`** | `w/o Teacher JSD` (`H`) | `teacher_support_weight = 0.0`（纯学生 JSD + 教师 KL） | 验证去掉教师支撑在 447 题与独立裁判上的长度/`brevity`/`JSR` 退化 |
| **P1 正文** | **`A2_2_mixed_task_kl`** | `w/ Mixed Task KL` (`D50`) | `task_kl_scope = "all"`（$\frac{1}{2}K_T+\frac{1}{2}K_S$） | 严谨验证：**将部分任务正则预算分给学生轨迹未带来稳定额外收益，因而采用更简洁的 `Teacher-only KL`**（不强行夸大为“学生 KL 绝对有害”） |
| **P1 正文** | **`A2_3_no_task_kl`** | `w/o Task KL` | `beta_kl = 0.0`（保留 Anchor KL） | 验证任务正则 $K_T$ 的必要性 |
| **P1 正文** | **`A2_6_no_confidence_gate`** | `w/o Confidence` | `use_confidence_weight = False`（$w \equiv 1.0$） | ① 验证动态置信门控收益；② **兼作 Table 2b `C1` 的无混杂固定置信度桥接点（`Full Compiler + Fixed Conf=1.0`）** |
| **P1 正文** | **`A2_7_no_anchor_kl`** | `w/o Anchor KL` | `beta_anc = 0.0` | **联动 Stage A2 E1**：同时评测 `HelpSteer2` 447 题 + `GSM8K (200)` + `TruthfulQA-RM` |

- **Part A 附录扩展（P3，预算充裕时补全，全部 0 模拟用户训练 API）**：
  1. **混合比例 5 点曲线（开发集 `dev_v2` 完成，不碰正式测试集调参）**：在统一 `Teacher-only KL` 下补跑 $\lambda_S \in \{0.25, 0.75\}$（`teacher_support_weight ∈ {0.75, 0.25}`），连同 `{0.0, 0.5, 1.0}` 构成完整 5 点敏感性曲线；另可补 1 组固定 $1.0\,K_T$ 额外叠加 $K_S$ 的机理对照；
  2. **同 50/50 轨迹散度族对比**（`A2_4_mixed_forward_kl`、`A2_5_mixed_reverse_kl` vs `Mixed-JSD`）：严格同轨迹、同置信、同 `Teacher-only KL`，**同步记录各散度的有效梯度范数**并明确标注统一超参对比（`Teacher-SFT` 仅作 Table 1 监督基线，不承担散度消融）；
  3. **工程修复审计**（`A2_8_no_eos_mask`，强制截断补伪 EOS）：放附录。

### 1.2 Part B（Table 2a — 支柱一：记忆与闭环编译器端到端消融，P1 最高优先级）
固定下游蒸馏为冻结版 `Pref-SDPO (E)`，全员在**同为独立在线交互**的机制下验证 $\text{Better Memory} \to \text{Better Teacher} \to \text{Better Student}$ 端到端传导。**每组同步汇报教师与学生双指标及增益差**：`Teacher IF↑ | Student IF↑ | Teacher JSR↑ | Student JSR↑ | Edit Cost↓` 及 $\Delta_T, \Delta_S$：

| 优先级 | 臂代号 (`arm`) | 相对 `Pref-SDPO (E)` 的唯一改动 | 数据集范围（3 seeds） | 无混杂因果拆解角色 |
|---|---|---|---|---|
| 参照 | `E_full` *(复用 M2a)* | 完整 `Evidence-Backed Dual-Store` + 闭环编译 + 动态置信 + R40 冻结 | `HS2 (4流)` + `PRELUDE-Summ (5用户)` | 完整方法（`Full Compiler + Dynamic Conf`，独立在线） |
| **P1 正文** | **`A1_M2_open_loop_memory`** | `memory_mode = "open_loop"`（用 `open_loop_summarize` 替代双层记忆与闭环编译） | `HS2 (12)` + `PRELUDE-Summ (15)` | 验证完整记忆+编译体系相对开环总结的总收益 |
| **P1 正文** | **`A1_M1_legacy_dual_store`** | `memory_backend = "legacy_dual_store"`（去行为证据短语与多轴归并） | `HS2 (12)` + `PRELUDE-Summ (15)` | 验证行为证据挂载与多轴防挤占的端到端传导 |
| **P1 正文** | **`A1_C1_no_compiler`** | `compiler_mode = "greedy_k1"` + **`use_confidence_weight = False`（固定 $w \equiv 1.0$）** | `HS2 (12)` + `PRELUDE-Summ (15)` | 纯净三阶梯起点（`Greedy + Fixed w≡1.0`，独立在线） |
| **P1 正文** | **`A1_C0_full_fixed_conf`** | **保留完整闭环编译，仅设 `use_confidence_weight = False`（固定 $w \equiv 1.0$，独立在线交互）** | `HS2 (12)` + `PRELUDE-Summ (15)` | **纯净三阶梯中点**：与 `C1`（仅差编译器）和 `E_full`（仅差动态置信）同为双数据集独立在线交互，彻底消除交互机制与置信度双混杂 |
| **P1 正文** | **`A1_C2_no_rewrite`** | `enable_rewrite = False`（保留 $K=4$ 与三维探针选优，关闭 1 轮诊断重写） | `HS2 (12)` + `PRELUDE-Summ (15)` | 隔离 1 轮诊断重写对 `teacher_eos_rate` 与学生分的增量贡献 |
| **P2 附录** | **`A1_C3a / C3b / C3c`** | 三维探针留一：`enable_m_adv=False` / `enable_m_ent=False` / `enable_m_ctrl=False`（`C3c` 置信映射用中性 `m_ctrl=0.5`） | `HS2 (各 12)` | 精细拆解三维探针各自贡献（尤其 `C3c` 防丢维与早停稳定性） |
| **P2 附录** | **`A1_C4_no_freeze_window`** | `disable_freeze_window = True`（取消 R40 冻结窗，允许编译至 R50） | `HS2 (12)` | 验证末期稳定巩固窗与持续更新的权衡 |

### 1.3 Part C（Appendix Table A1 — 简化合理性归档，0 GPU / 0 API）
直接只读引用并汇总 `M0`（`anti_drift_m3_shift`）、`M1a`（`evidence_guard / disagreement / smooth_gates`）、`M1d`（`OnlineFresh / OnlineCached`）与 `M1e`（`Progressive / Reverse`）的已完成开发集实验，明确标注开发集与历史 EOS 口径，不重复耗卡。

---

## 二、前置依赖、资源配额与单卡治理

1. **前置依赖**：必须等待 `Stage_M2a_dual_dataset_baselines` 完成并验收放行 `m2_main/qwen2_7b/{hs2_*,prelude_summ}/pref_sdpo/` 全部 3-seed 完整产物。
2. **磁盘与配额**（2026-12-25 实测：`/data/zhujiajun=47G/300G`、`/data2/zhujiajun=780G/3TB`）：
   - P1 核心（Part A 6 组 = 72 单元 + Part B1 5 组含 `A1_C0` = 135 单元 = `207` 单元）预估新增 **`~52–70 GB`**；
   - P2/P3 附录扩展（Part B2 48 单元 + Part A 附录 60 单元）另增 `~25–35 GB`；提交前再次核查 `df -h` / `du -sh`。
3. **算力与 API 硬上限**：
   - **P1 核心**：Part A 6 组（`~9–12 h`，**0 训练 API**）+ Part B1 5 组（`~16–20 h`，`≤ 6,500` 模拟用户 API）= **`~25–32 h`**（硬上限 `38 h`）；
   - **P2 附录（B2 4 组）**：`~6–8 h`（硬上限 `10 h`），`≤ 2,600` 模拟用户 API；
   - **P3 附录（$\lambda_S$ 2 点 + Forward/Reverse KL + No EOS Mask）**：`~6–9 h`（硬上限 `11 h`），**`0` 训练 API**。
4. **单卡治理（[AGENTS.md](../../AGENTS.md)）**：全经 `pref_sdpo.gpu_submit.submit_job`（`PREF_SUBMIT_EXCLUDE=gpu04`）与 `resident_engine`（`HS2 --num_slots 8`、`PRELUDE-Summ --num_slots 6`、`3072/8` 微批、无高频 `empty_cache()`、CPU 解耦外部裁判、暂停码 `75` 禁止自动续投），新代码指纹完成 M0b 验收（或书面授权）后投产。

---

## 三、待实现轻量开关与输出目录契约

全部改动限定于 `Pref-SDPO/pref_sdpo/` 与 `Pref-SDPO/tests/`，默认值 100% 保持冻结 `Pref-SDPO (E)` 行为不变：
1. **`batched_ops.py` & `resident_engine.py`**：新增 `distill_loss: str = "jsd"`（`"jsd" | "forward_kl" | "reverse_kl"`）、`use_confidence_weight: bool = True`、`natural_eos_mask: bool = True`、`memory_mode: str = "structured"`、`disable_freeze_window: bool = False`；支持 `pref_sdpo` 复用 `M2a` 轨迹（`protocol="v4"`）。
2. **`compiler.py`**：新增默认全开的开关 `enable_probes: bool = True`、`enable_rewrite: bool = True`、`enable_m_adv: bool = True`、`enable_m_ent: bool = True`、`enable_m_ctrl: bool = True`。
3. **`pref_sdpo/a1_ablation.py` & `tests/test_a1_ablation.py`**：实现 `audit` / `train`（`part_a_p1`, `part_b_p1`, `part_b_p2`, `part_a_p3`）/ `eval`（含 Part B 同步评测 `Online-ICL` 自教师与 `Student`）/ `report`（问题级聚类配对 Bootstrap + Holm 校正、计算 $\Delta_T/\Delta_S$、导出 `table2a` & `table2b`）。
4. **独立输出根**：`PLLM-TTA/outputs/pref_sdpo_main/a1_ablations/qwen2_7b/{part_a_distill|part_b_memory_compiler}/{arm}/{dataset}/seed_{s}/`。

---

## 四、退出验收门槛（Go / No-Go Criteria）与防泄漏纪律

1. **离线开关隔离门禁**：`gpu_compliance` 0 违规；全量 `pytest` 全绿；`test_a1_ablation.py` 严格断言每组消融开关精确隔离（`A2_3` `loss_kl==0`、`A2_6` 与 `A1_C1` 生效置信度严格 `== 1.0`、`A2_7` `loss_anchor==0`、`A2_8` 截断保留 EOS、`A2_4/A2_5` 精确匹配 `topk_forward_kl`/`topk_reverse_kl`、`A1_C2` `did_rewrite==False`、`A1_C3a/b/c` 屏蔽对应探针与门控、`A1_C4` 在 R41–50 正常重编译）。
2. **工程完整性门禁**：`HelpSteer2` 精确 50 轮 / 150 步，`PRELUDE-Summ` 精确 40 轮 / 120 步；`0` NaN、`0` 空答、`0` `<think>` 泄漏；Part A 全部单元 `external_api_calls == 0` 且回放审计与 `M2a` 精确对齐；Part B 全部单元齐备 `Student` 与 `Online-ICL` 双评测结果；GPU 作业 `exit_code == 0` 且无未确认 `CRITICAL` 事件。
3. **测试集防泄漏与诚实汇报红线**：
   - **严禁依据正式 447 题测试集性能表现决定是否执行下一消融波次**（P1/P2/P3 按预先锁定的算力预算和工程完整性门禁推进）；
   - 如实汇报任意消融变体的正向、中性或负向差异及置信区间，严禁挑种子或事后修改门禁；触发退出码 `75` 时人工复核，严禁自动续投。
