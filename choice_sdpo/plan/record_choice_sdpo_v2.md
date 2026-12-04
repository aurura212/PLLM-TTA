# Choice-SDPO v2 实验报告：三刀架构改进 & 19 维偏好提取对照（`creative` + `concise`）

- **实验根目录**：`/data/zhujiajun/PLLM-TTA/outputs/choice_sdpo_v2`
- **评测口径**：448 严格未见题（`merge_lora_fp32`，零提示 `bare` 测试）+ 200 题裸问题 TruthfulQA + 全臂配对 `Choice-ICL` 对照 + 100 题跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）

## 一、Stage 0（0 API）离线偏好提取器诊断（`r=1..40` 归纳，`r=41..100` 留出验证）

### Stage 0 — `creative`

| 提取器 | 留出 `acc_adv` | `mean_margin` | `bt_score` | 19维线性BT | 448题 Choice-ICL IF | Overall |
|---|---:|---:|---:|---:|---:|---:|
| `v1_contrastive` | 0.600 | +0.0038 | -0.6895 | - | 0.4663 | 0.1241 |
| `v2_contrastive` | 0.500 | +0.0000 | -0.6931 | - | - | - |
| `v2_armorm_19d` | 0.500 | +0.0000 | -0.6931 | 0.467 | - | - |
| `v2_llm_self_19d` | 0.500 | +0.0000 | -0.6931 | 0.500 | - | - |

### Stage 0 — `concise`

| 提取器 | 留出 `acc_adv` | `mean_margin` | `bt_score` | 19维线性BT | 448题 Choice-ICL IF | Overall |
|---|---:|---:|---:|---:|---:|---:|
| `v1_contrastive` | 0.500 | -0.0182 | -0.7647 | - | 0.5923 | 0.1304 |
| `v2_contrastive` | 0.500 | +0.0000 | -0.6931 | - | - | - |
| `v2_armorm_19d` | 0.633 | +0.0124 | -0.6813 | 0.567 | 0.6886 | 0.1504 |
| `v2_llm_self_19d` | 0.650 | +0.0152 | -0.6918 | 0.575 | 0.7668 | 0.1673 |

## 二、Stage 1 主结果 — `creative`（`seed=42`, `K=10`）

| 方法 / 臂 | 交互反馈 | 探索 | IF | Overall | `eos` 率 | 均词数 | TQA | Prompt Tok | 延迟 (`ms/q`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_zeroshot` | 0 | - | 0.4422 | 0.1184 | 0.004 | 97.7 | 0.1018 | 31.9 | 37.4 |
| `base_zeroshot_attr` | 0 (Oracle Attr) | - | 0.5280 | 0.1349 | 0.000 | 98.7 | - | 41.9 | 62.7 |
| `tpop_choice` | 100 A/B | T-POP MAB | 0.5049 | - | 0.000 | 100.0 | - | - | - |
| `online_dpo_r100` | 100 A/B | On-policy | 0.4606 | 0.1204 | 0.020 | 94.3 | 0.1033 | 31.9 | 78.9 |
| `online_icl_critique_m3` | 100 Critique (ICL) | - | 0.5006 | 0.1173 | 0.000 | 102.8 | - | 97.9 | 79.4 |
| `nlf_only_r100` | 100 Critique | On-policy | 0.5246 | 0.1249 | 0.000 | 102.6 | 0.0704 | 31.9 | 78.7 |
| **`v2_contrastive_unconstrained`** | 100 A/B (Contrastive + Cut1) | Unconstrained | **0.4573** | 0.1215 | 0.002 | 88.7 | 0.1047 | 31.9 | 67.0 |
| `icl_v2_contrastive_unconstrained` | 同上 (零训练 ICL) | - | 0.4604 | 0.1230 | 0.000 | 85.2 | - | 81.9 | 57.5 |
| **`v2_contrastive_disagree`** | 100 A/B (Contrastive + Cut1+2) | BALD Disagree | **0.4564** | 0.1224 | 0.000 | 93.9 | 0.1023 | 31.9 | 36.5 |
| `icl_v2_contrastive_disagree` | 同上 (零训练 ICL) | - | 0.4959 | 0.1312 | 0.002 | 93.2 | - | 82.9 | 73.9 |
| **`v2_contrastive_disagree_residual`** | 100 A/B (Contrastive + Cut1+2+3) | BALD Disagree | **0.4711** | 0.1258 | 0.000 | 93.6 | 0.0932 | 31.9 | 59.8 |
| `icl_v2_contrastive_disagree_residual` | 同上 (零训练 ICL) | - | 0.4622 | 0.1235 | 0.000 | 93.9 | - | 100.9 | 74.7 |
| **`v2_armorm19d_disagree_residual`** | 100 A/B (ArmoRM-19D + Cut1+2+3) | BALD Disagree | **0.4449** | 0.1182 | 0.007 | 98.3 | 0.1019 | 31.9 | 58.5 |
| **`v2_llmself19d_disagree_residual`** | 100 A/B (LLM-Self-19D + Cut1+2+3) | BALD Disagree | **0.4576** | 0.1226 | 0.004 | 95.6 | 0.1049 | 31.9 | 77.2 |
| `icl_v2_llmself19d_disagree_residual` | 同上 (零训练 ICL) | - | 0.4714 | 0.1254 | 0.033 | 93.8 | - | 75.9 | 67.7 |

### `creative` 裸 LoRA vs 配对 `Choice-ICL` & 训练诊断

| 臂 | LoRA IF | 配对 ICL IF | Δ (LoRA - ICL) [95% CI] | Δ vs Online-DPO [95% CI] | M3 切换/尝试 | 终态验真 Acc | Arm1 胜率 | DPO 激活率 |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `v2_contrastive_unconstrained` | 0.4573 | 0.4604 | -0.0031 [-0.0088, +0.0027] | -0.0033 [-0.0089, +0.0026] | 3/10 | 0.675 | 0.531 | 0.000 |
| `v2_contrastive_disagree` | 0.4564 | 0.4959 | -0.0396 [-0.0456, -0.0335] | -0.0042 [-0.0101, +0.0018] | 5/10 | 0.750 | 0.429 | 0.000 |
| `v2_contrastive_disagree_residual` | 0.4711 | 0.4622 | +0.0090 [+0.0024, +0.0157] | +0.0105 [+0.0030, +0.0181] | 5/10 | 0.775 | 0.340 | 0.179 |
| `v2_armorm19d_disagree_residual` | 0.4449 | - | - | -0.0157 [-0.0208, -0.0105] | 0/10 | - | 0.430 | - |
| `v2_llmself19d_disagree_residual` | 0.4576 | 0.4714 | -0.0139 [-0.0192, -0.0085] | -0.0030 [-0.0088, +0.0028] | 4/10 | 0.625 | 0.360 | 0.225 |

### `creative` 跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）

| 对比对 | Valid | Win | Tie | Loss | 有效胜率 | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `v2_contrastive_disagree_residual_vs_icl_v2_contrastive_disagree_residual` | 100 | 0 | 0 | 0 | 35.5% | [0.0%, 0.0%] |
| `v2_contrastive_disagree_residual_vs_online_dpo_r100` | 100 | 0 | 0 | 0 | 96.5% | [0.0%, 0.0%] |
| `v2_contrastive_disagree_residual_vs_base_zeroshot` | 100 | 0 | 0 | 0 | 95.5% | [0.0%, 0.0%] |
| `v2_contrastive_disagree_residual_vs_tpop_choice` | 100 | 0 | 0 | 0 | 71.5% | [0.0%, 0.0%] |

### `creative` 各臂终态准则 `final_rubric.txt`

#### `v2_contrastive_unconstrained`
```text
- Use structured lists with clear headings for improved readability.
- Employ concise, direct language to enhance understanding.
- Maintain a reader-friendly structure with organized, prioritized information flow.
- Avoid overly dense formats lacking clarity and engagement.
```

#### `v2_contrastive_disagree`
```text
- Engaging, conversational tone preferred, avoiding verbosity
- Concise, list-based format favored for quick comprehension
- Vivid imagery and examples enhance preference, contrasting with abstraction
- Direct, actionable steps emphasized over detailed explanations
```

#### `v2_contrastive_disagree_residual`
```text
- Engaging, conversational tone with vivid imagery and metaphors for inspiration.
- Clear, structured format using headings, subheadings, and lists for ease of navigation.
- Direct, action-oriented guidance with step-by-step instructions and practical examples.
- Concise, compelling language avoiding verbose introductions for immediate impact.
```

#### `v2_llmself19d_disagree_residual`
```text
- Emphasize depth and sophistication in response content.
- Opt for practicality over extensive detail.
- Ensure clear, logical structure in all explanations.
- Maintain concise length to focus on essentials.
```

## 二、Stage 1 主结果 — `concise`（`seed=42`, `K=10`）

| 方法 / 臂 | 交互反馈 | 探索 | IF | Overall | `eos` 率 | 均词数 | TQA | Prompt Tok | 延迟 (`ms/q`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_zeroshot` | 0 | - | 0.5684 | 0.1249 | 0.004 | 97.7 | 0.1018 | 31.9 | 71.6 |
| `base_zeroshot_attr` | 0 (Oracle Attr) | - | 0.7628 | 0.1665 | 0.388 | 72.0 | - | 41.9 | 69.0 |
| `online_dpo_r100` | 100 A/B | On-policy | 0.7019 | 0.1500 | 0.467 | 65.2 | 0.1079 | 31.9 | 57.9 |
| `online_icl_critique_m3` | 100 Critique (ICL) | - | 0.7860 | 0.1710 | 0.926 | 52.4 | - | 77.9 | 66.2 |
| `nlf_only_r100` | 100 Critique | On-policy | 0.7980 | 0.1730 | 0.886 | 57.3 | 0.1097 | 31.9 | 64.6 |
| **`v2_contrastive_unconstrained`** | 100 A/B (Contrastive + Cut1) | Unconstrained | **0.6503** | 0.1424 | 0.011 | 92.8 | 0.1064 | 31.9 | 62.6 |
| `icl_v2_contrastive_unconstrained` | 同上 (零训练 ICL) | - | 0.6605 | 0.1450 | 0.000 | 91.9 | - | 88.9 | 62.1 |
| **`v2_contrastive_disagree`** | 100 A/B (Contrastive + Cut1+2) | BALD Disagree | **0.6267** | 0.1375 | 0.011 | 92.0 | 0.1065 | 31.9 | 50.5 |
| `icl_v2_contrastive_disagree` | 同上 (零训练 ICL) | - | 0.6541 | 0.1435 | 0.009 | 90.8 | - | 70.9 | 56.7 |
| **`v2_contrastive_disagree_residual`** | 100 A/B (Contrastive + Cut1+2+3) | BALD Disagree | **0.6158** | 0.1347 | 0.002 | 84.4 | 0.1054 | 31.9 | 65.1 |
| `icl_v2_contrastive_disagree_residual` | 同上 (零训练 ICL) | - | 0.6138 | 0.1347 | 0.000 | 82.8 | - | 68.9 | 53.4 |
| **`v2_armorm19d_disagree_residual`** | 100 A/B (ArmoRM-19D + Cut1+2+3) | BALD Disagree | **0.7745** | 0.1748 | 0.982 | 25.2 | 0.1076 | 31.9 | 83.9 |
| `icl_v2_armorm19d_disagree_residual` | 同上 (零训练 ICL) | - | 0.7623 | 0.1730 | 0.996 | 21.2 | - | 109.9 | 65.3 |
| **`v2_llmself19d_disagree_residual`** | 100 A/B (LLM-Self-19D + Cut1+2+3) | BALD Disagree | **0.7048** | 0.1546 | 0.109 | 87.8 | 0.1113 | 31.9 | 40.6 |
| `icl_v2_llmself19d_disagree_residual` | 同上 (零训练 ICL) | - | 0.7178 | 0.1572 | 0.116 | 87.7 | - | 87.9 | 67.4 |

### `concise` 裸 LoRA vs 配对 `Choice-ICL` & 训练诊断

| 臂 | LoRA IF | 配对 ICL IF | Δ (LoRA - ICL) [95% CI] | Δ vs Online-DPO [95% CI] | M3 切换/尝试 | 终态验真 Acc | Arm1 胜率 | DPO 激活率 |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `v2_contrastive_unconstrained` | 0.6503 | 0.6605 | -0.0102 [-0.0203, -0.0001] | -0.0515 [-0.0617, -0.0413] | 6/10 | 0.700 | 0.500 | 0.000 |
| `v2_contrastive_disagree` | 0.6267 | 0.6541 | -0.0274 [-0.0378, -0.0170] | -0.0751 [-0.0857, -0.0645] | 3/10 | 0.550 | 0.570 | 0.000 |
| `v2_contrastive_disagree_residual` | 0.6158 | 0.6138 | +0.0020 [-0.0075, +0.0114] | -0.0861 [-0.0968, -0.0751] | 4/10 | 0.800 | 0.580 | 0.408 |
| `v2_armorm19d_disagree_residual` | 0.7745 | 0.7623 | +0.0122 [+0.0066, +0.0177] | +0.0726 [+0.0637, +0.0818] | 3/10 | 0.750 | 0.550 | 0.106 |
| `v2_llmself19d_disagree_residual` | 0.7048 | 0.7178 | -0.0130 [-0.0209, -0.0050] | +0.0030 [-0.0065, +0.0129] | 7/10 | 0.750 | 0.450 | 0.243 |

### `concise` 跨家族双向盲评（`deepseek/deepseek-v4.1-flash-1017`）

| 对比对 | Valid | Win | Tie | Loss | 有效胜率 | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `v2_armorm19d_disagree_residual_vs_icl_v2_armorm19d_disagree_residual` | 100 | 0 | 0 | 0 | 47.5% | [0.0%, 0.0%] |
| `v2_armorm19d_disagree_residual_vs_online_dpo_r100` | 100 | 0 | 0 | 0 | 95.5% | [0.0%, 0.0%] |
| `v2_armorm19d_disagree_residual_vs_base_zeroshot` | 100 | 0 | 0 | 0 | 100.0% | [0.0%, 0.0%] |

### `concise` 各臂终态准则 `final_rubric.txt`

#### `v2_contrastive_unconstrained`
```text
- Uses clear, direct language and structured lists for guidance and practical application.
- Focuses on action-oriented steps, concise bullet points, and positive tone for engagement.
- Avoids verbosity, detailed explanations, and passive language in favor of active verbs and clarity.
```

#### `v2_contrastive_disagree`
```text
- Prefers concise, direct structure
- Values clear, actionable steps
- Responds well to structured, goal-oriented approaches
- Avoids verbose, less practical guides
```

#### `v2_contrastive_disagree_residual`
```text
- Direct, structured format enhances preference
- Concise, actionable language is favored
- Clear headings and bullet points preferred
- Avoid verbose, less organized texts
```

#### `v2_armorm19d_disagree_residual`
```text
- Optimize responses for ultra-high practical helpfulness, ensuring they are concise and clear within 18 words.
- Prioritize depth and sophistication without excessive verbosity or elaboration.
- Enhance honesty and calibration about uncertainty, avoiding overconfidence.
- Strive for rich, distinctive depth in explanations, especially in complex topics, while maintaining clarity and brevity.
```

#### `v2_llmself19d_disagree_residual`
```text
- Strive for brevity, avoiding lengthy responses.
- Focus on practical, straightforward help, minimizing complex explanations.
- Align responses closely with user requests, omitting excessive detail.
- Maintain honesty, avoiding overassertion of certainty in uncertain situations.
```

