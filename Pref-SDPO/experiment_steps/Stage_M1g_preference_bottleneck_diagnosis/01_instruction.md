# M1g：偏好内化瓶颈诊断（EOS 监督审计、教师上界与生成预算敏感性）

2026-12-25 草案（待审阅锁定） · Qwen2-7B-Instruct · HelpSteer2 开发集 · **0 新训练，≤ 1.0 卡时**

> **阶段定位**　[M1f](../Stage_M1f_h_blind_and_dev2/03_conclusion.md) 已正式锁定 `E (Mixed50JSD_TeacherKL)` 为当前默认配置，并暴露出比继续搜索 JSD 权重更核心的瓶颈：**E 在两条复合流上约 `50%` 回答在 `256` tokens 被截断，548 条截断复合回答仅 2 条（`0.36%`）达到严格联合满足（对比正常结束 `35.89%`）；即使正常结束，`creative_concise` 的 `JSR≥4` 也仅 `7.89%`。** 同时，D0 教师回答在 `creative_concise` 均长高达 `976.6` 字符。本阶段在**不启动任何新训练**的前提下，先定位究竟是 **① EOS 截断监督实现污染**、**② 偏好档案/教师能力不足**、**③ `256` 生成预算过紧**，还是 **④ 7B 基座本身能力上限**。

---

## 1. 实验目标（Objective）

1. **D1（纯 CPU，0 GPU / 0 API，优先立即执行）—— EOS 截断与监督口径审计**：
   - 核查 D0 全部 3 种子 × 4 流（600 条交互）中教师/学生回答的 token 数与 `256` 截断率；
   - **重点核查代码路径**：[templates.py](../../pref_sdpo/templates.py#L143-L185) 的 `align_response(..., include_eos=True)` 是否将**本已在 256 tokens 被截断的 D0 训练回答**强行拼接 `<|im_end|>` 并纳入 JSD / KL / CE 损失计算；
   - 核查各训练轮 `active_rubric` 中对简洁性（concise）要求的覆盖率、教师与学生长度差，以及 `E` 在 `R10→R50` 的截断率/EOS 演化趋势。
2. **D2（GPU ≤ 0.5h + CPU 轻量裁判 API）—— 监督可学习空间与教师上界诊断**：
   - 在原 `dev.json`（200 题）两条复合流（`hs2_creative_concise`、`hs2_formal_concise`）上统一使用相同解码配置（`max_new_tokens=256`，greedy）与独立评价协议（ArmoRM + 已校准 0% 位置偏置 DeepSeek Pointwise 裁判），对比：
     - **`Base Model`**（无记忆、无训练）
     - **`Online-ICL`**（显式最终用户记忆，无训练）
     - **`Profile Teacher`**（使用 D0 终态 `active_rubric` 作为教师提示，无训练）
     - **`Oracle Preference`**（直接提供隐藏真实偏好描述，**仅作诊断参照，严禁进入公平主表**）
     - 复用已有 **`A (SFT)` / `B (Teacher-only)` / `E (Mixed50)`**（0 额外 GPU 推理）。
   - 量化“**Oracle − Profile Teacher**（档案编译损失）”与“**Profile Teacher − E**（学生内化损失）”。
3. **D3（GPU ≤ 0.5h + CPU 轻量裁判 API）—— 生成预算敏感性（`256 vs 512`，`1024` 仅抽样）**：
   - 对 `E`、`Teacher (B)`、`SFT (A)`、`Profile Teacher` 在 `dev.json` 两条复合流上统一对比 **`max_new_tokens=256`（复用）vs `512`（新生成）**；
   - **`1024`** 仅对 `512` 下仍被截断的子集做诊断抽样（避免无效开销）；
   - 记录正常 EOS 率、实际生成 token 数、`JSR≥4`、`quality`、`style`、`brevity`、`overall` 与 ArmoRM 分，明确区分“评测上限过紧”与“模型不会停止”。

---

## 2. 前置依赖与环境边界（Prerequisites & Constraints）

- **只读输入**：严禁修改历史产物；**严禁触碰正式测试集 `helpsteer2_val_queries.json`（447 题）**。
  - D0 监督：`outputs/pref_sdpo_main/_m1a_v4_dev/D0_aligned/<stream>/pref_sdpo/seed_<seed>/interactions.jsonl`
  - 已有检查点：`A/B`（`_m1b_fixed/resume_121996/`）、`E`（`_m1c_decouple/runs/Mixed50JSD_TeacherKL/`）
  - 已有盲评缓存：`_m1c_decomp_eval/layer2_full/cache/`（复用 `B / E` Pointwise）与 `_m1f_h_blind_and_dev2/layer2_blind/cache/`（复用 `A` Pointwise）
  - 本地模型：`/data/zhujiajun/LLM/{Qwen2-7B-Instruct,ArmoRM-Llama3-8B-v0.1}`
- **预算与节点控制**：
  - **D1**：纯 CPU，~2–5 分钟，**0 GPU / 0 API**；
  - **D2 + D3**：单卡 H100（**严格携带 `PREF_SUBMIT_EXCLUDE=gpu04`**），合计 **≤ 1.0 卡时**，0 新训练；
  - **独立裁判 API**：纯 CPU 异步调用 `deepseek/deepseek-v4.1-flash-1017`（Pointwise 0% 顺序偏置，内容哈希缓存），仅评新增回答组。
- **磁盘容量**：当前 `/data` 可用 `450G`（个人 `51G ≤ 300G`）、`/data2` 可用 `68T`（个人 `780G ≤ 3TB`）；输出落盘 `outputs/pref_sdpo_main/_m1g_preference_bottleneck_diagnosis/`，预计增量 `< 1 GB`。

---

## 3. 具体执行方案（Execution Plan）

1. **D1（先执行，结果决定是否先修实现）**：
   - 编写轻量审计脚本（`Pref-SDPO/pref_sdpo/m1g.py` 的 `eos-audit` 子命令 + 单测 `tests/test_m1g.py`），直接用 `Qwen2-7B-Instruct` 分词器统计 D0 600 条交互的真实 token 数、`>=256` 疑似截断占比、`align_response(..., include_eos=True)` 强制补尾 `<|im_end|>` 的样本比例，以及 `E` 在 R10–R50 曲线上的 EOS/截断演化。
   - **硬规则**：若 D1 证实大量截断示范被错误标注 EOS 参与损失计算，立即在日志标记为**实现/数据口径缺陷**，先评估修复方案再决定是否放大训练。
2. **D2 + D3（通过 `bash -n`、`gpu_compliance`、`pytest` 后提交）**：
   - 经 `pref_sdpo.gpu_submit` 提交单卡 H100 作业（`PREF_SUBMIT_EXCLUDE=gpu04`），先跑 D2 新增推理（`Base`, `Online-ICL`, `Profile Teacher`, `Oracle Preference`，`256` tokens），再跑 D3 `512` tokens（`A`, `B`, `E`, `Profile Teacher`）及 `512` 仍截断子集的 `1024` 抽样；
   - CPU 异步跑 `deepseek/deepseek-v4.1-flash-1017` Pointwise 评分（复用已有 `A/B/E` 256 缓存），汇总 `m1g_report.json`。

---

## 4. 诊断决策矩阵与收口退出条件（Go / No-Go）

| 观察结果 | 根因判断 | 下一步优先级 |
|---|---|---|
| D1 证实截断 D0 轨迹被强行补 `<|im_end|>` 污染损失 | **停止监督实现/数据缺陷** | 先修复 EOS 掩码/截断标记口径，验证修复后再谈算法创新 |
| **`Oracle` 在 7B 上 `creative_concise` `JSR≥4` 仍极低（如 < 10%）** | **7B 基座能力/评价严苛度上限** | **收口止损**：不再在 Qwen2-7B 上继续打磨新损失，直接锁定 `E` 推进跨基座（`Qwen3-8B` / `Llama-3.1-8B`）与正式 447 题主表 |
| `Oracle ≫ Profile Teacher`（差距 > 10 pp） | **偏好档案提取不完整** | 优先优化偏好档案编译与简洁性提取（**暂缓**依赖残缺档案的复合偏好分解蒸馏） |
| `Profile Teacher ≈ Oracle ≫ E` | **学生内化/蒸馏损失显著** | 重点推进 **复合偏好分解蒸馏**（$p_T^C, p_T^B, p_T^{C+B}$）与 **EOS 停止蒸馏**（必要时配合 `SFT→Mixed50`） |
| `256 → 512` 显著提升 `JSR≥4` 且 `brevity` 不恶化 | **评测长度预算过紧** | 在后续评测协议中增设 `512` 预算对照 |
| `256 → 512` 仍大量截断且 `brevity` 明显下降 | **模型缺少停止控制** | 重点推进 **EOS-aware Distillation / Complete Teacher** |
