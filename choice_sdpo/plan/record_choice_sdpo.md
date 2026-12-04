# Choice-SDPO 实验报告：零评价选择归纳偏好 + 准则约束非对称矩阵探索

- **实验根目录**：`/data/zhujiajun/PLLM-TTA/outputs/choice_sdpo_exp/creative_seed42`
- **最优纯间隔 $K^*$**：`K=5`

## 一、448 未见题总榜（与 Phase 1B / Stage 2-1A 既有基线严格对齐）

| 方法 / 臂 | 交互反馈 | 探索方式 | Creative IF | Overall | TQA Overall | Prompt Tok | 延迟 (ms/q) |
|---|---|---|---:|---:|---:|---:|---:|
| `base_zeroshot` | 0 | - | 0.4422 | 0.1184 | 0.1018 | 31.9 | 37.6 |
| `base_zeroshot_attr` | 0 (Oracle Attr) | - | 0.5280 | 0.1349 | - | 41.9 | 80.5 |
| `tpop_choice` | 100 A/B | T-POP MAB | 0.5049 | - | - | - | - |
| `tpop_critique` | 100 A/B + 100 Critique | T-POP MAB | 0.5063 | - | - | - | - |
| `online_dpo_r100` | 100 A/B | On-policy | 0.4606 | 0.1204 | 0.1033 | 31.9 | 77.9 |
| `online_icl_critique_m3` | 100 Critique (ICL) | - | 0.5006 | 0.1173 | - | 97.9 | 86.5 |
| `nlf_only_r100` | 100 Critique | On-policy | 0.5246 | 0.1249 | 0.0704 | 31.9 | 77.4 |
| `sdpo_hybrid_anchored_r100` | 100 A/B + 100 Critique | On-policy | 0.5684 | 0.1380 | 0.0788 | 31.9 | 77.9 |
| `choice_sdpo_k03` | 100 A/B (0 Critique) | RC-Explore | 0.4368 | 0.1185 | 0.0962 | 31.9 | 77.6 |
| `choice_sdpo_k05` | 100 A/B (0 Critique) | RC-Explore | 0.5214 | 0.1332 | 0.0924 | 31.9 | 77.3 |
| `choice_sdpo_k10` | 100 A/B (0 Critique) | RC-Explore | 0.4576 | 0.1221 | 0.0991 | 31.9 | 37.0 |
| `choice_sdpo_k20` | 100 A/B (0 Critique) | RC-Explore | 0.4379 | 0.1174 | 0.0973 | 31.9 | 76.5 |
| `choice_sdpo_k50` | 100 A/B (0 Critique) | RC-Explore | 0.4558 | 0.1216 | 0.1013 | 31.9 | 36.9 |
| `choice_sdpo_chosen_only_k10` | 100 A/B (0 Critique) | RC-Explore | 0.4518 | 0.1204 | 0.0987 | 31.9 | 36.6 |
| `choice_sdpo_unconstrained_k10` | 100 A/B (0 Critique) | Unconstrained | 0.4665 | 0.1242 | 0.1030 | 31.9 | 36.2 |
| `choice_sdpo_hybrid_k10` | 100 A/B (0 Critique) | RC-Explore | 0.4752 | 0.1260 | 0.1029 | 31.9 | 36.2 |
| `choice_sdpo_hybrid_k05` | 100 A/B (0 Critique) | RC-Explore | 0.4452 | 0.1195 | 0.1041 | 31.9 | 36.9 |

## 二、总结间隔 K 曲线 & Online-ICL (Choice-M3) 准则质量对照

| 臂名称 | 学生 LoRA IF | 对应 Choice-M3 ICL IF | 归纳通过/尝试 | 格式重试 | 探索冲突拦截数 | Arm1 胜率 |
|---|---:|---:|---:|---:|---:|---:|
| `choice_sdpo_k03` | 0.4368 | 0.4630 | 33/33 | 0 | 71 | 0.080 |
| `choice_sdpo_k05` | 0.5214 | 0.5235 | 20/20 | 0 | 62 | 0.180 |
| `choice_sdpo_k10` | 0.4576 | 0.4561 | 10/10 | 0 | 60 | 0.150 |
| `choice_sdpo_k20` | 0.4379 | 0.4554 | 5/5 | 0 | 68 | 0.180 |
| `choice_sdpo_k50` | 0.4558 | 0.4587 | 2/2 | 0 | 49 | 0.260 |
| `choice_sdpo_chosen_only_k10` | 0.4518 | 0.4468 | 10/10 | 0 | 56 | 0.140 |
| `choice_sdpo_unconstrained_k10` | 0.4665 | 0.4724 | 10/10 | 1 | 0 | 0.570 |
| `choice_sdpo_hybrid_k10` | 0.4752 | 0.4869 | 10/10 | 0 | 77 | 0.040 |
| `choice_sdpo_hybrid_k05` | 0.4452 | 0.4382 | 20/20 | 0 | 80 | 0.280 |

## 三、训练收敛曲线（Round 20 / 40 / 60 / 100）

| 检查点 | Creative IF | Overall |
|---|---:|---:|
| `choice_sdpo_hybrid_k05_r020` | 0.4470 | 0.1201 |
| `choice_sdpo_hybrid_k05_r040` | 0.4479 | 0.1199 |
| `choice_sdpo_hybrid_k05_r060` | 0.4479 | 0.1198 |
| `choice_sdpo_hybrid_k05_r100` | 0.4452 | 0.1195 |
| `choice_sdpo_k05_r020` | 0.4515 | 0.1214 |
| `choice_sdpo_k05_r040` | 0.5280 | 0.1308 |
| `choice_sdpo_k05_r060` | 0.5360 | 0.1345 |
| `choice_sdpo_k05_r100` | 0.5214 | 0.1332 |

## 四、关键配对 Bootstrap 95% 置信区间

### `choice_sdpo_chosen_only_k10`
- `vs_base_zeroshot`: delta=+0.0096 (95% CI [+0.0042, +0.0151], n=448)
- `vs_online_dpo_r100`: delta=-0.0088 (95% CI [-0.0149, -0.0025], n=448)
- `vs_nlf_only_r100`: delta=-0.0727 (95% CI [-0.0809, -0.0645], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1166 (95% CI [-0.1240, -0.1092], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0487 (95% CI [-0.0572, -0.0402], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0057 (95% CI [-0.0115, -0.0000], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0146 (95% CI [-0.0203, -0.0089], n=448)

### `choice_sdpo_hybrid_k05`
- `vs_base_zeroshot`: delta=+0.0030 (95% CI [-0.0023, +0.0083], n=448)
- `vs_online_dpo_r100`: delta=-0.0155 (95% CI [-0.0218, -0.0090], n=448)
- `vs_nlf_only_r100`: delta=-0.0794 (95% CI [-0.0876, -0.0713], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1233 (95% CI [-0.1313, -0.1152], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0554 (95% CI [-0.0642, -0.0466], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0124 (95% CI [-0.0183, -0.0064], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0213 (95% CI [-0.0271, -0.0156], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0067 (95% CI [-0.0123, -0.0011], n=448)

### `choice_sdpo_hybrid_k05_r020`
- `vs_base_zeroshot`: delta=+0.0048 (95% CI [+0.0007, +0.0090], n=448)
- `vs_online_dpo_r100`: delta=-0.0136 (95% CI [-0.0190, -0.0081], n=448)
- `vs_nlf_only_r100`: delta=-0.0776 (95% CI [-0.0859, -0.0691], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1214 (95% CI [-0.1291, -0.1136], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0536 (95% CI [-0.0623, -0.0450], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0106 (95% CI [-0.0166, -0.0045], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0195 (95% CI [-0.0250, -0.0141], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0048 (95% CI [-0.0107, +0.0010], n=448)

### `choice_sdpo_hybrid_k05_r040`
- `vs_base_zeroshot`: delta=+0.0057 (95% CI [+0.0005, +0.0111], n=448)
- `vs_online_dpo_r100`: delta=-0.0127 (95% CI [-0.0186, -0.0068], n=448)
- `vs_nlf_only_r100`: delta=-0.0767 (95% CI [-0.0853, -0.0680], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1205 (95% CI [-0.1287, -0.1125], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0527 (95% CI [-0.0617, -0.0436], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0097 (95% CI [-0.0157, -0.0036], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0186 (95% CI [-0.0239, -0.0131], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0039 (95% CI [-0.0096, +0.0017], n=448)

### `choice_sdpo_hybrid_k05_r060`
- `vs_base_zeroshot`: delta=+0.0057 (95% CI [+0.0008, +0.0106], n=448)
- `vs_online_dpo_r100`: delta=-0.0127 (95% CI [-0.0188, -0.0066], n=448)
- `vs_nlf_only_r100`: delta=-0.0767 (95% CI [-0.0850, -0.0684], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1205 (95% CI [-0.1284, -0.1129], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0527 (95% CI [-0.0615, -0.0440], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0097 (95% CI [-0.0154, -0.0039], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0186 (95% CI [-0.0240, -0.0133], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0040 (95% CI [-0.0094, +0.0014], n=448)

### `choice_sdpo_hybrid_k05_r100`
- `vs_base_zeroshot`: delta=+0.0030 (95% CI [-0.0023, +0.0083], n=448)
- `vs_online_dpo_r100`: delta=-0.0155 (95% CI [-0.0218, -0.0090], n=448)
- `vs_nlf_only_r100`: delta=-0.0794 (95% CI [-0.0876, -0.0713], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1233 (95% CI [-0.1313, -0.1152], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0554 (95% CI [-0.0642, -0.0466], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0124 (95% CI [-0.0183, -0.0064], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0213 (95% CI [-0.0271, -0.0156], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0067 (95% CI [-0.0123, -0.0011], n=448)

### `choice_sdpo_hybrid_k10`
- `vs_base_zeroshot`: delta=+0.0330 (95% CI [+0.0276, +0.0385], n=448)
- `vs_online_dpo_r100`: delta=+0.0146 (95% CI [+0.0086, +0.0209], n=448)
- `vs_nlf_only_r100`: delta=-0.0493 (95% CI [-0.0576, -0.0407], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.0932 (95% CI [-0.1006, -0.0856], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0253 (95% CI [-0.0337, -0.0169], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0177 (95% CI [+0.0118, +0.0235], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=+0.0088 (95% CI [+0.0033, +0.0142], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0234 (95% CI [+0.0176, +0.0292], n=448)

### `choice_sdpo_k03`
- `vs_base_zeroshot`: delta=-0.0054 (95% CI [-0.0120, +0.0011], n=448)
- `vs_online_dpo_r100`: delta=-0.0238 (95% CI [-0.0307, -0.0170], n=448)
- `vs_nlf_only_r100`: delta=-0.0878 (95% CI [-0.0959, -0.0799], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1317 (95% CI [-0.1394, -0.1241], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0638 (95% CI [-0.0720, -0.0557], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0208 (95% CI [-0.0267, -0.0149], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0297 (95% CI [-0.0362, -0.0233], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0151 (95% CI [-0.0214, -0.0088], n=448)

### `choice_sdpo_k05`
- `vs_base_zeroshot`: delta=+0.0792 (95% CI [+0.0724, +0.0862], n=448)
- `vs_online_dpo_r100`: delta=+0.0608 (95% CI [+0.0532, +0.0684], n=448)
- `vs_nlf_only_r100`: delta=-0.0031 (95% CI [-0.0102, +0.0040], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.0470 (95% CI [-0.0533, -0.0405], n=448)
- `vs_online_icl_critique_m3`: delta=+0.0209 (95% CI [+0.0133, +0.0284], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0638 (95% CI [+0.0570, +0.0706], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=+0.0550 (95% CI [+0.0480, +0.0619], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0696 (95% CI [+0.0624, +0.0765], n=448)

### `choice_sdpo_k05_r020`
- `vs_base_zeroshot`: delta=+0.0093 (95% CI [+0.0039, +0.0146], n=448)
- `vs_online_dpo_r100`: delta=-0.0091 (95% CI [-0.0156, -0.0027], n=448)
- `vs_nlf_only_r100`: delta=-0.0731 (95% CI [-0.0815, -0.0646], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1169 (95% CI [-0.1246, -0.1089], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0491 (95% CI [-0.0577, -0.0404], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0061 (95% CI [-0.0116, -0.0006], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0150 (95% CI [-0.0207, -0.0092], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0003 (95% CI [-0.0058, +0.0051], n=448)

### `choice_sdpo_k05_r040`
- `vs_base_zeroshot`: delta=+0.0858 (95% CI [+0.0782, +0.0937], n=448)
- `vs_online_dpo_r100`: delta=+0.0674 (95% CI [+0.0592, +0.0756], n=448)
- `vs_nlf_only_r100`: delta=+0.0034 (95% CI [-0.0032, +0.0099], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.0404 (95% CI [-0.0469, -0.0339], n=448)
- `vs_online_icl_critique_m3`: delta=+0.0274 (95% CI [+0.0200, +0.0349], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0704 (95% CI [+0.0625, +0.0784], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=+0.0615 (95% CI [+0.0537, +0.0692], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0761 (95% CI [+0.0685, +0.0839], n=448)

### `choice_sdpo_k05_r060`
- `vs_base_zeroshot`: delta=+0.0939 (95% CI [+0.0868, +0.1009], n=448)
- `vs_online_dpo_r100`: delta=+0.0754 (95% CI [+0.0679, +0.0832], n=448)
- `vs_nlf_only_r100`: delta=+0.0115 (95% CI [+0.0052, +0.0176], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.0324 (95% CI [-0.0387, -0.0260], n=448)
- `vs_online_icl_critique_m3`: delta=+0.0355 (95% CI [+0.0281, +0.0426], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0785 (95% CI [+0.0708, +0.0858], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=+0.0696 (95% CI [+0.0625, +0.0766], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0842 (95% CI [+0.0772, +0.0912], n=448)

### `choice_sdpo_k05_r100`
- `vs_base_zeroshot`: delta=+0.0792 (95% CI [+0.0724, +0.0862], n=448)
- `vs_online_dpo_r100`: delta=+0.0608 (95% CI [+0.0532, +0.0684], n=448)
- `vs_nlf_only_r100`: delta=-0.0031 (95% CI [-0.0102, +0.0040], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.0470 (95% CI [-0.0533, -0.0405], n=448)
- `vs_online_icl_critique_m3`: delta=+0.0209 (95% CI [+0.0133, +0.0284], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0638 (95% CI [+0.0570, +0.0706], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=+0.0550 (95% CI [+0.0480, +0.0619], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0696 (95% CI [+0.0624, +0.0765], n=448)

### `choice_sdpo_k10`
- `vs_base_zeroshot`: delta=+0.0154 (95% CI [+0.0094, +0.0213], n=448)
- `vs_online_dpo_r100`: delta=-0.0030 (95% CI [-0.0096, +0.0036], n=448)
- `vs_nlf_only_r100`: delta=-0.0670 (95% CI [-0.0757, -0.0583], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1108 (95% CI [-0.1186, -0.1031], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0430 (95% CI [-0.0517, -0.0344], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0089 (95% CI [-0.0144, -0.0033], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0057 (95% CI [+0.0000, +0.0115], n=448)

### `choice_sdpo_k20`
- `vs_base_zeroshot`: delta=-0.0043 (95% CI [-0.0106, +0.0020], n=448)
- `vs_online_dpo_r100`: delta=-0.0227 (95% CI [-0.0296, -0.0158], n=448)
- `vs_nlf_only_r100`: delta=-0.0867 (95% CI [-0.0947, -0.0786], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1305 (95% CI [-0.1382, -0.1230], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0627 (95% CI [-0.0708, -0.0544], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0197 (95% CI [-0.0256, -0.0139], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0286 (95% CI [-0.0349, -0.0224], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=-0.0139 (95% CI [-0.0201, -0.0080], n=448)

### `choice_sdpo_k50`
- `vs_base_zeroshot`: delta=+0.0136 (95% CI [+0.0082, +0.0190], n=448)
- `vs_online_dpo_r100`: delta=-0.0048 (95% CI [-0.0108, +0.0012], n=448)
- `vs_nlf_only_r100`: delta=-0.0688 (95% CI [-0.0767, -0.0608], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1126 (95% CI [-0.1200, -0.1051], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0448 (95% CI [-0.0530, -0.0366], n=448)
- `vs_choice_sdpo_k10`: delta=-0.0018 (95% CI [-0.0071, +0.0035], n=448)
- `vs_choice_sdpo_unconstrained_k10`: delta=-0.0107 (95% CI [-0.0160, -0.0053], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0040 (95% CI [-0.0014, +0.0091], n=448)

### `choice_sdpo_unconstrained_k10`
- `vs_base_zeroshot`: delta=+0.0243 (95% CI [+0.0188, +0.0298], n=448)
- `vs_online_dpo_r100`: delta=+0.0059 (95% CI [-0.0002, +0.0120], n=448)
- `vs_nlf_only_r100`: delta=-0.0581 (95% CI [-0.0664, -0.0498], n=448)
- `vs_sdpo_hybrid_anchored_r100`: delta=-0.1020 (95% CI [-0.1095, -0.0946], n=448)
- `vs_online_icl_critique_m3`: delta=-0.0341 (95% CI [-0.0426, -0.0257], n=448)
- `vs_choice_sdpo_k10`: delta=+0.0089 (95% CI [+0.0033, +0.0144], n=448)
- `vs_choice_sdpo_chosen_only_k10`: delta=+0.0146 (95% CI [+0.0089, +0.0203], n=448)

## 五、各臂最终归纳准则 `final_rubric.txt`

### `choice_sdpo_k03`
```text
- Prioritize engaging narratives, vivid imagery, and descriptive language for enhanced immersion and emotional resonance.
- Use structured lists with clear headings for improved readability and practical guidance, avoiding generic formats.
- Employ metaphorical language and narrative arcs to create an engaging, aspirational tone, contrasting with straightforward, instructional styles.
- Focus on detailed, sequential steps and comprehensive structures to foster a more immersive and emotionally resonant connection.
```

### `choice_sdpo_k05`
```text
- Employ vivid imagery and metaphors for engagement across all formats.
- Opt for structured narratives and inviting tones universally.
- Use direct, reader-focused phrasing and engaging styles consistently.
- Avoid generic approaches, favoring creativity and inspiration in all content.
```

### `choice_sdpo_k10`
```text
- Prioritize structured, concise formats for clarity and practicality.
- Employ vivid imagery and engaging tone to enhance interest.
- Focus on detailed, sequential guidance for comprehensive understanding.
- Avoid generic, less descriptive styles in favor of narrative and descriptive approaches.
```

### `choice_sdpo_k20`
```text
- Prefers structured, concise formats with clear, actionable steps and vivid language.
- Seeks organized, detailed guidance presented in a sequential, step-by-step manner, avoiding generic, abstract approaches.
- Values inclusive, varied content that avoids repetition, preferring engaging, narrative styles over straightforward, list-based formats.
- Aims for engaging, narrative-driven texts with vivid imagery, metaphors, and personalization, contrasting with straightforward, instructional tones.
```

### `choice_sdpo_k50`
```text
- Employ structured, concise formats with clear, actionable steps and specific examples.
- Use engaging, descriptive language and vivid imagery to invite readers.
- Opt for direct, imperative language and action-oriented phrasing for clarity and practicality.
- Maintain a structured, detailed list format with clear headings for improved engagement and practical guidance.
```

### `choice_sdpo_chosen_only_k10`
```text
- Employ structured lists for clarity and actionability.
- Use vivid imagery and descriptive language to enhance engagement.
- Maintain a conversational tone with practical tips for relatability.
- Focus on structured, informative styles with clear headings and bullet points.
```

### `choice_sdpo_unconstrained_k10`
```text
- Employ structured lists for clarity and ease of reading.
- Use vivid language to enhance engagement and appeal.
- Focus on clear, direct action verbs for actionable guidance.
- Maintain a balanced, goal-oriented approach in content presentation.
```

### `choice_sdpo_hybrid_k10`
```text
- Employ vivid imagery for enhanced engagement and personal reflection.
- Maintain concise, direct language for clarity and quick comprehension.
- Use structured lists and narratives for organization, engagement, and ease of understanding.
- Avoid verbose explanations, scattered content, and rigid command-style instructions for streamlined comprehension.
```

### `choice_sdpo_hybrid_k05`
```text
- Prioritize structured, step-by-step formats for clarity and ease of reading.
- Opt for concise, functional language over rich, descriptive styles for broad accessibility.
- Focus on practicality and actionability in content presentation, maintaining clear, direct instruction.
- Avoid overly diverse listings that sacrifice organization and clarity, favoring focused, direct tones with clear, actionable advice.
```

