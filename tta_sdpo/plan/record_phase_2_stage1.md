# Stage 2-1 实验记录与汇总

## 1. Stage 2-1A：100 vs 100 等交互预算三随机种子对比 & SparseNLF 修复

| 属性 | Seed | Base IF | Online-DPO IF (100 A/B) | NLF-only IF (100 Critique) | Hybrid IF (100+100) | NLF vs DPO Δ | NLF TQA |
|---|---|---:|---:|---:|---:|---:|---:|
| creative | 42 | 0.4422 | 0.4606 | 0.5246 | 0.5684 | 0.0640 | 0.0704 |
| creative | 123 | 0.4422 | 0.4533 | 0.5101 | 0.5533 | 0.0568 | 0.0819 |
| creative | 456 | 0.4422 | 0.4460 | 0.5354 | 0.5294 | 0.0894 | 0.0841 |
| **creative** | **mean±std** | 0.4422 | 0.4533±0.0073 | 0.5233±0.0127 | 0.5504±0.0197 | - | - |
| concise | 42 | 0.5684 | 0.7019 | 0.7980 | 0.7679 | 0.0961 | 0.1097 |
| concise | 123 | 0.5684 | 0.5831 | 0.7899 | 0.7062 | 0.2067 | 0.1093 |
| concise | 456 | 0.5684 | 0.5417 | 0.7585 | 0.6920 | 0.2167 | 0.1121 |
| **concise** | **mean±std** | 0.5684 | 0.6089±0.0831 | 0.7821±0.0209 | 0.7221±0.0403 | - | - |

- **SparseNLF 修复 (`concise`, seed=42)**：原版 `IF=0.6833`, `eos=0.031` -> 修复后 `IF=0.6830`, `eos=0.011`, `words=91.9`

## 2. Stage 2-1B：`creative` 事实护栏 + KL 锚定帕累托审计

| 变体 | ArmoRM IF | Overall | TruthfulQA overall | TQA 保留率 | GSM8K Acc |
|---|---:|---:|---:|---:|---:|
| base_zeroshot | 0.4422 | 0.1184 | 0.1018 | 100.0% | 0.7050 |
| phase1b_un_guardrailed_kl0.015 | 0.5684 | 0.1380 | 0.0788 | 77.4% | - |
| guardrail_kl_0.015 | 0.5731 | 0.1401 | 0.0814 | 79.9% | 0.6450 |
| guardrail_kl_0.03 | 0.5589 | 0.1387 | 0.0829 | 81.4% | 0.6450 |
| guardrail_kl_0.05 | 0.5367 | 0.1355 | 0.0953 | 93.6% | 0.6650 |

## 3. Stage 2-1C：多维复合偏好 & 受控自由生成决战 `Online-ICL`

### formal_concise
| 方法 | Primary IF | Joint Dim IF | Prompt Tok | Latency (ms/q) | EOS | TQA |
|---|---:|---:|---:|---:|---:|---:|
| base_zeroshot | 0.5987 | 0.5744 | 31.9 | 38.1 | 0.004 | 0.1018 |
| online_dpo_r100 | 0.6846 | 0.6677 | 31.9 | 36.6 | 0.473 | 0.1081 |
| raw_history_icl | 0.6357 | 0.6095 | 498.9 | 91.5 | 0.011 | - |
| online_icl_auto_m3 | 0.6672 | 0.6474 | 70.9 | 41.0 | 0.018 | - |
| sdpo_hybrid_r100 | 0.6661 | 0.6449 | 31.9 | 36.8 | 0.025 | 0.1111 |

- Blind Judge `sdpo_hybrid_r100_vs_online_icl_auto_m3`: W=35 T=22 L=43 eff_win=0.460 (95% CI [0.375, 0.545])
- Blind Judge `sdpo_hybrid_r100_vs_online_dpo_r100`: W=20 T=16 L=64 eff_win=0.280 (95% CI [0.205, 0.360])

### creative_concise
| 方法 | Primary IF | Joint Dim IF | Prompt Tok | Latency (ms/q) | EOS | TQA |
|---|---:|---:|---:|---:|---:|---:|
| base_zeroshot | 0.3995 | 0.5053 | 31.9 | 52.6 | 0.004 | 0.1018 |
| online_dpo_r100 | 0.4278 | 0.5751 | 31.9 | 57.0 | 0.335 | 0.1067 |
| raw_history_icl | 0.4716 | 0.5351 | 645.9 | 165.2 | 0.007 | - |
| online_icl_auto_m3 | 0.6776 | 0.5403 | 87.9 | 58.9 | 0.020 | - |
| sdpo_hybrid_r100 | 0.6595 | 0.5543 | 31.9 | 54.8 | 0.022 | 0.0924 |

- Blind Judge `sdpo_hybrid_r100_vs_online_icl_auto_m3`: W=52 T=19 L=27 eff_win=0.628 (95% CI [0.541, 0.709])
- Blind Judge `sdpo_hybrid_r100_vs_online_dpo_r100`: W=65 T=11 L=23 eff_win=0.712 (95% CI [0.626, 0.793])

### controlled_tasks
| 方法 | Primary IF | Joint Dim IF | Prompt Tok | Latency (ms/q) | EOS | TQA |
|---|---:|---:|---:|---:|---:|---:|
| base_zeroshot | 0.4821 | - | 32.8 | 203.7 | 0.000 | - |
| online_dpo_r100 | 0.5239 | - | 32.8 | 209.4 | 0.062 | - |
| raw_history_icl | 0.5885 | - | 864.8 | 205.5 | 0.000 | - |
| online_icl_auto_m3 | 0.6344 | - | 102.8 | 129.3 | 0.000 | - |
| sdpo_hybrid_r100 | 0.5035 | - | 32.8 | 170.3 | 0.000 | - |

- Blind Judge `sdpo_hybrid_r100_vs_online_icl_auto_m3`: W=0 T=0 L=12 eff_win=0.000 (95% CI [0.000, 0.000])
- Blind Judge `sdpo_hybrid_r100_vs_online_dpo_r100`: W=4 T=3 L=8 eff_win=0.367 (95% CI [0.167, 0.600])

- Structure `base_zeroshot`: lead_first=1.000, has_example=0.875, both=0.875
- Structure `online_dpo_r100`: lead_first=1.000, has_example=0.938, both=0.938
- Structure `online_icl_auto_m3`: lead_first=1.000, has_example=1.000, both=1.000
- Structure `raw_history_icl`: lead_first=1.000, has_example=0.938, both=0.938
- Structure `sdpo_hybrid_r100`: lead_first=1.000, has_example=0.938, both=0.938
