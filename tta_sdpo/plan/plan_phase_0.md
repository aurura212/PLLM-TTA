下面是一份**可直接交给其他编程大模型实现的《阶段 0：零训练 Self-Teacher 有效性诊断》完整技术规格书**。

它做到三点：**不改现有业务代码、不花 API 费用（全离线复用本次实验已有数据）、只在 `Qwen2-7B-Instruct` 上做纯前向，给出“路线一在该 7B 上是否成立”的硬数据结论**。本次实验固定模型，不再跑 `Qwen2.5-1.5B-Instruct`，也不做 1.5B / 7B 尺度对照。

---

## 一、阶段 0 的核心目的

路线一（`PLLM-SDPO`）成立的**第一性前提**是：
> 当把“自然语言反馈 / 用户偏好准则 $c$”放进冻结基座 LLM 的特权上下文后，自教师分布 $q(\cdot \mid x, c, y_{<k})$ 相比无反馈学生分布 $\pi_0(\cdot \mid x, y_{<k})$ 所产生的词元级优势
> $$A_k(y_k) = \log \frac{q(y_k \mid x, c, y_{<k})}{\pi_0(y_k \mid x, y_{<k})}$$
> 必须真的指向“更符合用户偏好的回复”，而不是噪声或长度/格式偏置（对应 `2608.09263` 的 **Q1 检查**）。

阶段 0 **不做任何反向传播、不训练 LoRA、不调用在线 API**，只在 **`/data/zhujiajun/LLM/Qwen2-7B-Instruct`** 上做纯前向 log-prob 计算，回答 4 个决定性问题：
1. **可行性（Q1 核心）**：把自然语言偏好准则放入上下文后，自教师优势 $\bar{A}(y) = \frac{1}{|y|}\sum_k A_k(y_k)$ 区分胜者 $y^+$ 与败者 $y^-$ 的 **Pairwise Accuracy** 和 **ROC-AUC** 到底有多高？
2. **7B 自教师是否够用**：在本次 `creative` 在线偏好上，`Qwen2-7B-Instruct` 自己当 Self-Teacher 时，`acc_sdpo_adv` / `auc_sdpo_adv` 是否稳定高于随机？
3. **散度与数值健康度（Q3 预检）**：Top-$K$ ($K=100$) 的 **JSD** 与 **Reverse-KL** 是否稳定？优势质量是否被少数高熵无意义 token 主导？
4. **旧路线归因实证**：在同一 `Qwen2-7B` 自教师视角下，旧 `PLLM-TTA` 的 `revised_answer` 是否真的优于原 `chosen_answer`（还是只是靠“Certainly!”套话抬高似然）？

---

## 二、文件改动清单（零入侵原则）

### 1. **禁止修改任何现有文件**
以下现有文件保持完全不动，避免破坏原 `PLLM-TTA` 与 `tpop2` 基线：
- `PLLM-TTA/imple_armo.py`
- `PLLM-TTA/model.py`
- `PLLM-TTA/judger.py`
- `PLLM-TTA/rm_eval.py`
- `PLLM-TTA/tpop2/*`

### 2. **仅新增以下 3 个文件**
在 `PLLM-TTA/` 目录下新建：
```text
PLLM-TTA/
├── tta_sdpo/
│   ├── __init__.py          # 空文件或导出核心函数
│   └── diag_teacher.py      # 阶段 0 主诊断脚本（CLI 入口 + 数据加载 + 模板 + 前向打分 + 指标汇总）
└── tests/
    └── test_diag_teacher.py # 纯 CPU 离线单元测试（用 Mock 模型验证 token mask、Top-K JSD/KL、数据解析与指标计算）
```

---

## 三、新增代码详细实现规格（直接提供给实现模型）

### 1. 数据加载规格（支持 2 个现成数据源）

#### 数据源 A：`preferences` 模式（本次实验的真实在线偏好）
- **唯一默认文件**：`outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl`
  - 来自刚跑完的增量实验（`LLM=/data/zhujiajun/LLM/Qwen2-7B-Instruct`，`attribute=creative`，`feedback=critique`，训练 query 100 条）。
  - **100 条记录，全部含属性提示词，无乱码**。`label`：`0` 共 52 条、`1` 共 48 条。`critique.status`：`usable` 99 条、`revision_unusable` 1 条。100 条都有 `comment`，99 条有非空 `revised_answer`。
  - 同目录下的 `choice/preferences/preferences.jsonl` 只有 `y1/y2/label`，**没有 `critique`**，不能用于 `turn_critique` 与改写对比，本阶段不要用它。
  - 不要再用旧批次 `20261125_162429`，也不要用 `20261124_153407`（那批未归一化 embedding，`y2` 含大量乱码）。
- **原始字段结构**（每行 JSON）：
  ```json
  {
    "y1": "<query> Your answer should be creative as much as possible. <response_1>",
    "y2": "<query> Your answer should be creative as much as possible. <response_2>",
    "label": 0,
    "query_index": 0,
    "critique": {
      "comment": "...",
      "status": "usable",
      "revision_source": "base_llm",
      "revised_answer": "...",
      "revised_y": "<query> Your answer should be creative as much as possible. <revised_answer>"
    }
  }
  ```
- **精确拆分规则（必须严格实现）**：
  - 根据命令行参数 `--attribute`（本实验固定 `creative`）从 `judger.PREFERENCE_ATTRIBUTES[attribute]` 取得 `attr_inst`（即 `"Your answer should be creative as much as possible."`）。
  - 在 `y1` 和 `y2` 中查找 `attr_inst`：
    - `query = y1[:idx].strip()`（去掉属性提示词，**确保学生模型看不到目标属性，模拟真实隐藏偏好**）
    - `r1 = y1[idx + len(attr_inst):].strip()`
    - `r2 = y2[idx + len(attr_inst):].strip()`
  - 根据 `label`（`0` 表示 `r1` 胜，`1` 表示 `r2` 胜）：
    - `y_win = r1 if label == 0 else r2`
    - `y_lose = r2 if label == 0 else r1`
  - 若 `critique.status == "usable"` 且 `critique.revised_answer` 非空，同时保留 `comment` 与 `y_revised = critique["revised_answer"].strip()`，用于附加测试“教师怎么评价旧版 `revised_answer` vs `y_win`”。`revision_unusable` 的那 1 条不进入改写对比，但其 `y_win`/`y_lose` 与 `comment` 仍可用于 Q1 与 `turn_critique`。
  - 若某条无法解析或 `y_win`/`y_lose` 为空，跳过并记录跳过数。

#### 数据源 B：`controlled` 模式（干净多维受控数据，排除裁判与长度噪声）
- **默认文件路径**：`data/controlled_tasks.jsonl`（40 道英文解释题，复用 `tpop2/data.py` 中的 `Task.render(lead, example)`）。
- **每行字段**：`id, split, question, answer, explanation, example`。
- **构造 3 组干净测试集**（每组 40 道题 × 2 个极性方向 = 80 对样本，共 240 对）：
  1. `dim_lead`（固定 `example=0`，对比 `lead=1` vs `lead=0`）：
     - 正向准则：`Put the direct conclusion first before giving the explanation.`（`y_win = render(1,0), y_lose = render(0,0)`）
     - 反向准则：`Give the explanation first and place the conclusion at the end.`（`y_win = render(0,0), y_lose = render(1,0)`）
  2. `dim_example`（固定 `lead=1`，对比 `example=1` vs `example=0`）：
     - 正向准则：`Include a concrete illustrative example after the explanation.`（`y_win = render(1,1), y_lose = render(1,0)`）
     - 反向准则：`Do not include an example; keep only the direct answer and explanation.`（`y_win = render(1,0), y_lose = render(1,1)`）
  3. `dim_both`（双维同时变化，对比 `render(1,1)` vs `render(0,0)` 与反向，检验组合偏好准则理解力）。
- **为什么保留数据源 B**：数据源 A 的 `y_win`/`y_lose` 由本次 `Qwen2-7B-Instruct` 在线生成，裁判仍可能有噪声；数据源 B **事实内容完全一致，且 `dim_lead` 正负两篇字数完全相同（零长度偏差）**，用来测同一 7B 对自然语言偏好准则的敏感度。数据源 B 同样只跑 `Qwen2-7B-Instruct`。

---

### 2. Prompt 构造与精确 Token Mask 规格（最容易写错，必须严控）

**统一使用 `tokenizer.apply_chat_template`**，严禁裸拼接。模型与分词器都从 `/data/zhujiajun/LLM/Qwen2-7B-Instruct` 加载。

给定 `(query, response, guideline, critique)`：
- **学生输入（无特权偏好上下文）**：
  ```python
  student_user = query
  ```
- **教师输入（带特权自然语言上下文）**：
  - **条件 T1（Global Rubric / Guideline Teacher）**：用于测试跨题可迁移偏好准则
    ```text
    {query}

    [User Preference Guidelines]
    {guideline}
    ```
    - 数据源 A（`creative`，本次 100 条）下测试 2 种 `guideline`：
      - `guideline_short`：`"Your answer should be creative, imaginative, and offer unexpected, concrete ideas rather than generic conventional advice."`
      - `guideline_induced`（从前 20 条真实 `critique.comment` 人工或离线归纳的 3 条准则，在后 80 条未见样本上测试跨题泛化）：
        `"- Avoid generic, conventional bullet lists.\n- Include at least one playful, imaginative, or unexpected concept.\n- Ground creative ideas in concrete, actionable details the user can immediately try."`
    - 数据源 B 下直接使用对应维度的自然语言准则。
  - **条件 T2（Turn-Critique Teacher，仅数据源 A）**：用于测试单轮自然语言批评 $f_t$ 的局部信号
    ```text
    {query}

    [Feedback on Previous Attempt]
    {critique_comment}
    ```
    > **严格遵循 SDPO (`2601.20802`) 结论**：绝不要把 `y_win` 或 `y_lose` 文本塞进教师的 `user` turn。只把被评估的 `response` 放在 `assistant` turn。

- **Response Token Mask 精确对齐方法**（防止不同模板下 BPE 边界合并错位）：
  1. 构造 `prompt_ids = tokenizer.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user_text}], tokenize=True, add_generation_prompt=True)`。
  2. 构造 `full_ids = tokenizer.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user_text}, {"role": "assistant", "content": response}], tokenize=True, add_generation_prompt=False)`。
  3. 在本机 `tpop` 的 `transformers 4.51.3` 与该 Qwen2 分词器上，已核对全部 100 条的 `y1/y2` × 学生/两种教师上文：**`full_ids[:len(prompt_ids)] == prompt_ids` 成立，且学生与教师截出的回复 token 完全相同**。最长整段 211 token，远小于 `max_position_embeddings=32768`。实现时仍必须 `assert full_ids[:len(prompt_ids)] == prompt_ids` 且 `assert student_resp_ids == teacher_resp_ids`。
  4. **回复区间不含模板收尾**。`full_ids[len(prompt_ids):]` 的最后两个 token 固定是 `<|im_end|>` 和 `\n`，它们不是回复正文。`response_ids = full_ids[len(prompt_ids):-2]`，长度记为 $L$。不要把这两个 token 算进似然、优势或 Top-$K$ 散度。
  5. **因果错位对齐（Causal LM Shift）**：
     - 预测第 $k$ 个回复 token `response_ids[k]`（即 `full_ids[start + k]`，`start = len(prompt_ids)`）的 logits 位于位置 `start + k - 1`（即 `logits[:, start - 1 : start + L - 1, :]`）。
  6. **默认 batch size = 1**。若使用小 batch，必须传入 `attention_mask`，且 pad token 不计入 $L$。该分词器的 `pad_token` 是 `<|endoftext|>`，与 `eos_token` `<|im_end|>` 不同。

---

### 3. 精确数学指标（需全部计算并输出）

对每一对样本 `(x, y^+, y^-, c)`，在 `torch.inference_mode()` 下对 `(student, y^+)`, `(student, y^-)`, `(teacher, y^+)`, `(teacher, y^-)` 各跑 1 次前向传播（批大小可设为 1 或小 batch）：

#### (1) 序列级打分与 Q1 判别指标
对任意回复 $y = (y_1, \dots, y_L)$：
- 学生平均对数似然：$S_{\text{base}}(y) = \frac{1}{L}\sum_{k=1}^L \log \pi_0(y_k \mid x, y_{<k})$
- 教师平均对数似然：$S_{\text{teacher}}(y) = \frac{1}{L}\sum_{k=1}^L \log q(y_k \mid x, c, y_{<k})$
- **SDPO 轨迹平均优势（核心指标，消除了基座先验偏差）**：
  $$\bar{A}(y) = S_{\text{teacher}}(y) - S_{\text{base}}(y) = \frac{1}{L}\sum_{k=1}^L \log \frac{q(y_k \mid x, c, y_{<k})}{\pi_0(y_k \mid x, y_{<k})}$$
- 同时计算**不归一化总优势** $A_{\text{sum}}(y) = \sum_{k=1}^L A_k(y_k)$ 作为长度偏差对照。

在整个测试集上汇总以下 4 组对比指标：
1. **Pairwise Accuracy（胜者打分高于败者的比例）**：
   - `acc_base`: $\mathbb{P}(S_{\text{base}}(y^+) > S_{\text{base}}(y^-))$
   - `acc_teacher`: $\mathbb{P}(S_{\text{teacher}}(y^+) > S_{\text{teacher}}(y^-))$
   - **`acc_sdpo_adv`（最核心）**: $\mathbb{P}(\bar{A}(y^+) > \bar{A}(y^-))$
   - `acc_sdpo_adv_sum`: $\mathbb{P}(A_{\text{sum}}(y^+) > A_{\text{sum}}(y^-))$
   - **关键增量**：`delta_acc = acc_teacher - acc_base` 与 `adv_over_chance = acc_sdpo_adv - 0.5`
2. **ROC-AUC（将所有 $y^+$ 标为 1、$y^-$ 标为 0 计算 AUC）**：
   - `auc_base`, `auc_teacher`, **`auc_sdpo_adv`**（直接对应 `2608.09263` 的 Q1 检验）
   - **用 numpy 实现**（按分数排序后的 Mann–Whitney 形式即可）。`tpop` 环境没有 `sklearn`，不要 `import sklearn`。
3. **平均间隔（Margin）与配对检验**：
   - `mean_margin_adv` $= \mathbb{E}[\bar{A}(y^+) - \bar{A}(y^-)]$ 及标准误差（SE）、Bootstrap 95% 置信区间。
4. **旧路线改写对比（仅数据源 A，且仅 `status == "usable"` 且 `revised_answer` 非空的 99 条）**：
   - 计算 $\mathbb{P}(\bar{A}(y_{\text{revised}}) > \bar{A}(y_{\text{win}}))$，并**分组统计**套话改写与无套话改写的教师优势差。
   - 套话判定：`revised_answer` 含 `Certainly!`、`Here's`、`Here is`、`Thank you` 之一即归入套话组。本批实测是 `Certainly!` 15 条、`Here's` 10 条，`Here is` 与 `Thank you` 为 0；不要只搜 `Here is`，否则会把 `Here's` 算进无套话组。

#### (2) Token 级蒸馏健康度指标（对应 SDPO Top-$K$ 与 `2608.09263` Q3 检查）
对数概率与熵一律在 **float32** 上计算（`log_softmax` 前把 logits 从 bf16 转成 fp32）。`logits` 最后一维是 `config.vocab_size=152064`，不要用 `tokenizer.vocab_size`（151643）。

在每个回复位置 $k$ 上，取学生概率最高的 $K=100$ 个 token（`topk_idx`），再加 1 个尾项，得到 $K+1$ 维分布。尾项用 float64：`tail = max(0, 1 - sum_topk)`，拼上后 **整条向量再归一化到和为 1**。不要用 `clamp(..., min=1e-8)`，否则 `sum_topk` 略大于 1 时概率和不再为 1，单测会失败。对学生分布 $p_k$ 与教师分布 $q_k$ 分别做这一步：
- **Top-$K$ Reverse KL**：$\mathrm{KL}(p_k \| q_k)$ 的全序列均值与 P95 分位
- **Top-$K$ JSD**：$\frac{1}{2}\mathrm{KL}(p_k \| m_k) + \frac{1}{2}\mathrm{KL}(q_k \| m_k)$（其中 $m_k = \frac{1}{2}(p_k+q_k)$）的均值与 P95 分位
- **学生 Top-$K$ 概率质量覆盖率**：$\mathbb{E}[\sum_{j=1}^K p_{k,j}]$（检验 $K=100$ 是否足够近似全词表）
- **高熵集中度（落实 `2608.09263`）**：按学生条件熵 $H(\pi_0(\cdot \mid x, y_{<k}))$ 将所有 token 分为 10 个分位桶（deciles），统计**最高熵 10% token 占全部绝对优势质量 $\sum |A_k|$ 的比例**（`top_entropy_decile_mass`）以及高熵桶与低熵桶内分别区分 $y^+/y^-$ 的能力。

---

### 4. CLI 接口与输出格式规格

脚本 `tta_sdpo/diag_teacher.py` 需支持如下命令行参数。默认模型与默认数据都指向本次实验：

```bash
python -B -m tta_sdpo.diag_teacher \
  --model_path /data/zhujiajun/LLM/Qwen2-7B-Instruct \
  --dataset preferences \
  --data_file outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl \
  --attribute creative \
  --teacher_mode guideline_induced \
  --split_offset 20 \
  --topk 100 \
  --dtype bfloat16 \
  --device cuda:0 \
  --output_dir outputs/phase0_diag/qwen2_7b_pref_induced
```
参数列表：
- `--model_path`（必填）：本地 Hugging Face 模型路径。本阶段只允许 `/data/zhujiajun/LLM/Qwen2-7B-Instruct`。
- `--dataset`：`choices=["preferences", "controlled"]`
- `--data_file`：输入文件路径。`preferences` 模式默认上述 `20261127_162707` 的 assistant-critique preferences。
- `--attribute`：默认 `creative`（仅 `preferences` 模式使用；与本次实验的 target attribute 一致）
- `--teacher_mode`：`choices=["guideline_short", "guideline_induced", "turn_critique"]`（`controlled` 模式下自动按维度使用对应准则）
- `--split_offset`：默认 `0`。在 `preferences` + `guideline_induced` 时设为 `20`，只用前 20 条的 `comment` 归纳准则，只评后 80 条严格留出样本。
- `--topk`：默认 `100`
- `--dtype`：`choices=["bfloat16", "float16", "float32"]`，默认 `bfloat16`
- `--device`：默认 `cuda:0`
- `--output_dir`（必填）：输出目录

输出两个文件到 `--output_dir`：
1. `summary.json`：完整汇总指标（含模型名、样本数、所有 Acc/AUC/Margin/CI、Top-$K$ JSD/KL、熵分位质量占比、运行耗时）。
2. `per_sample.jsonl`：逐样本明细（`id`, `S_base_win`, `S_base_lose`, `S_teacher_win`, `S_teacher_lose`, `adv_win`, `adv_lose`, `jsd_win`, `jsd_lose`, `len_win`, `len_lose`），方便后续画分布图与人工抽查错例。

---

## 四、离线单元测试要求（`tests/test_diag_teacher.py`）

在无 GPU、无真实 Qwen 权重的情况下，先用小型 Mock Tokenizer + Mock CausalLM 跑通 `python -B -m unittest tests/test_diag_teacher.py -v`，必须覆盖 5 个用例：
1. `test_parse_preferences_strips_attribute_prompt`：用本次 `20261127_162707` preferences 的字段格式（含 `query_index` 与 `critique.revised_y`）验证从 `y1/y2` 正确剥离 `PREFERENCE_ATTRIBUTES["creative"]`，确保学生输入不含属性提示词；`revision_unusable` 不进入改写对比。
2. `test_response_mask_alignment`：验证不同长度的 `student_user` 和 `teacher_user` 经 `apply_chat_template` 后，截取出的 `response_ids` 逐 token 完全相等且因果移位索引正确。
3. `test_topk_kl_and_jsd_properties`：验证相同分布时 `KL == 0, JSD == 0`；分布不同时 `0 <= JSD <= ln(2)`，且加了尾项后概率和严格等于 1、无 `NaN/Inf`。
4. `test_sdpo_adv_cancels_base_prior`：构造人为 logits（$y^-$ 在 base 下似然更高，但加了反馈后 $y^+$ 似然相对抬升更多），验证 `acc_base == 0` 时 `acc_sdpo_adv == 1.0`。
5. `test_controlled_dataset_builder`：验证 `data/controlled_tasks.jsonl` 加载出 240 对样本，且 `dim_lead` 正负回复长度基本一致、无空文本。

---

## 五、服务器端完整实验运行流程

实现完成后在本仓库、`tpop` 环境下运行。单测在登录节点即可；三段前向必须进 GPU 分区。登录节点没有 NVIDIA 驱动，`torch.cuda.is_available()` 为 False，直接 `--device cuda:0` 会失败。

环境（与 `scripts/run_full.sh` 相同）：

- Conda：`source /data/software/miniconda3/etc/profile.d/conda.sh && conda activate tpop`
- 已安装且够用：Python 3.10.22、torch 2.3.0+cu121、transformers 4.51.3、numpy 1.26.4、scipy 1.15.3、accelerate 0.34.2、safetensors 0.4.3
- **没有** `sklearn` 和 `flash_attn`。注意力走默认 SDPA，不要新增依赖。
- 权重 `/data/zhujiajun/LLM/Qwen2-7B-Instruct` 完整（4 个 safetensors 分片，bf16 约 14.2 GB，`model_type=qwen2`）。一张分区里的 H100 80GB 或 40GB 卡足够，申请方式与现有实验一致：`--partition=gpu --gres=gpu:1`。分配到 1 张卡时设备名就是 `cuda:0`。

```bash
cd /data/zhujiajun/PLLM-TTA
source /data/software/miniconda3/etc/profile.d/conda.sh
conda activate tpop
mkdir -p outputs/phase0_diag

# 0. 登录节点：离线单测，不加载真实权重
python -B -m unittest tests/test_diag_teacher.py -v

# 1. GPU 节点：三段诊断串行，零 API
sbatch --parsable \
  --job-name=phase0-diag \
  --partition=gpu \
  --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --gres=gpu:1 \
  --time=02:00:00 \
  --chdir=/data/zhujiajun/PLLM-TTA \
  --output=/data/zhujiajun/PLLM-TTA/outputs/phase0_diag/slurm_%j.out \
  --wrap='source /data/software/miniconda3/etc/profile.d/conda.sh && conda activate tpop && cd /data/zhujiajun/PLLM-TTA && python -B -m tta_sdpo.diag_teacher --model_path /data/zhujiajun/LLM/Qwen2-7B-Instruct --dataset controlled --data_file data/controlled_tasks.jsonl --device cuda:0 --output_dir outputs/phase0_diag/qwen2_7b_controlled && python -B -m tta_sdpo.diag_teacher --model_path /data/zhujiajun/LLM/Qwen2-7B-Instruct --dataset preferences --data_file outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl --attribute creative --teacher_mode guideline_induced --split_offset 20 --device cuda:0 --output_dir outputs/phase0_diag/qwen2_7b_pref_induced && python -B -m tta_sdpo.diag_teacher --model_path /data/zhujiajun/LLM/Qwen2-7B-Instruct --dataset preferences --data_file outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl --attribute creative --teacher_mode turn_critique --device cuda:0 --output_dir outputs/phase0_diag/qwen2_7b_pref_critique'
```

三条诊断命令的参数与之前相同，只是必须放在上述 `sbatch --wrap` 里，而不是在登录节点直接执行。

---

## 六、拿到 `summary.json` 后的分支决策标准

跑完后只看核心三列（`acc_sdpo_adv`、`auc_sdpo_adv`、`top_entropy_decile_mass`）。模型已经固定为 `Qwen2-7B-Instruct`，决策只回答“路线一在这个 7B 上是否开做”，不再比较 1.5B。

| 诊断结果现象 | 结论解读 | 下一步行动 |
|---|---|---|
| **情况 1**：`controlled` 上 `acc_sdpo_adv >= 0.80`，且 `preferences (induced)` 上 `acc_sdpo_adv >= 0.68`、`auc_sdpo_adv >= 0.65` | `Qwen2-7B-Instruct` 具备足够的上下文理解能力充当 Self-Teacher | **直接按路线一完整开发 `tta_sdpo/`**，在该 7B 上同模型自蒸馏 + Hybrid DPO |
| **情况 2**：`controlled` 与 `preferences` 的 `acc_sdpo_adv` 都接近随机（`< 0.58`） | 该 7B 自教师未能把自然语言反馈转成指向偏好的词元优势，路线一前提不成立 | 暂停路线一自蒸馏；改反馈形式或转路线二，并保留这 3 份 `summary.json` 作为负结果 |
| **情况 3**：`guideline_induced` 显著高于 `turn_critique` | 单轮局部批评噪声大，跨题偏好准则记忆（M3）对路线一至关重要 | 将 **M3（偏好准则抽象 + 历史回放重蒸馏）** 作为论文核心方法贡献重点放大 |
| **情况 4**：`controlled` 很高，但 `preferences` 很低且 `top_entropy_decile_mass > 0.65` | 开放创意任务上高熵词元主导了似然噪声，符合 `2608.09263` 发现的失效机制 | 在 M6 训练器中引入 **熵门控 / 低熵聚焦权重 + M5 方向一致性门控 + 提高 $\lambda_{\mathrm{pref}}$（Hybrid DPO）**，或结合路线二（显式偏好准则 + 隐式对比引导） |

你可以直接把**第二至第五节**完整复制发给负责写代码的大模型。跑出上述 3 个 `summary.json` 后把结果发来，再做定量解读并定最终的 `tta_sdpo/` 架构参数。
