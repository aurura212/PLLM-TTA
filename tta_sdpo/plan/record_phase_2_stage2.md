# Stage 2-2 实验记录：偏好记忆架构对比（`M3-Shift` vs `Dual-Store`）与正交验证

## 1. S1：静态流 0-API 四记忆臂对比

| 流 | 记忆臂 | False Shifts | Noise Leak | R100 ICL IF | R100 EOS |
|---|---|---:|---:|---:|---:|
| creative | sliding | 0 | False | 0.5867 | 0.000 |
| creative | fixed_anchor | 0 | False | 0.7207 | 0.000 |
| creative | m3_shift | 5 | False | 0.5851 | 0.000 |
| creative | dual_store | 0 | False | 0.6407 | 0.000 |
| concise | sliding | 0 | False | 0.6624 | 0.013 |
| concise | fixed_anchor | 0 | False | 0.7218 | 1.000 |
| concise | m3_shift | 2 | False | 0.7218 | 1.000 |
| concise | dual_store | 0 | False | 0.7663 | 0.442 |
| formal_concise | sliding | 0 | True | 0.7371 | 0.098 |
| formal_concise | fixed_anchor | 0 | True | 0.7412 | 0.078 |
| formal_concise | m3_shift | 10 | False | 0.7411 | 0.076 |
| formal_concise | dual_store | 0 | False | 0.6700 | 0.000 |

## 2. S4A：`Verified M3`（K=4 闭环自选）0-API 验证

| 案例 | Orig Greedy IF (EOS) | Verified Fixed Anchor IF (EOS) | Verified Dual-Store IF (EOS) |
|---|---|---|---|
| concise_seed42 | 0.7860 (0.926) | 0.7745 (0.603) | 0.6918 (0.241) |
| concise_seed456 | 0.6864 (0.011) | 0.7027 (0.045) | 0.6790 (0.013) |
| sparse_nlf_fixed | 0.6758 (0.004) | 0.7218 (0.098) | 0.6966 (0.049) |
| formal_concise | 0.6672 (0.018) | 0.6810 (0.069) | 0.6111 (0.000) |

## 3. S4B：`Anchor KL Replay`（`creative` 0-API 帕累托验证）

| 变体 | Creative IF | TruthfulQA | GSM8K Acc |
|---|---:|---:|---:|
| base_zeroshot | 0.4422 | 0.1018 | 0.7050 |
| anchor_kl_0.015_ak0.03 | 0.5514 | 0.1015 | 0.6650 |
| anchor_kl_0.03_ak0.05 | 0.5367 | 0.1016 | 0.6650 |

## 4. S2：全量转向 (`creative → concise`)

| 检查点 | creative IF | concise IF | EOS | Words |
|---|---:|---:|---:|---:|
| base_zeroshot | 0.5797 | 0.6624 | 0.013 | 190.6 |
| sliding_r020 | 0.6927 | 0.5036 | 0.000 | 200.1 |
| sliding_r040 | 0.7213 | 0.4772 | 0.000 | 202.1 |
| sliding_r050 | 0.6972 | 0.4993 | 0.000 | 199.5 |
| sliding_r060 | 0.6991 | 0.5155 | 0.000 | 198.9 |
| sliding_r075 | 0.6834 | 0.6577 | 0.004 | 193.1 |
| sliding_r100 | 0.6746 | 0.6546 | 0.004 | 193.5 |
| fixed_anchor_r020 | 0.6737 | 0.5369 | 0.000 | 196.9 |
| fixed_anchor_r040 | 0.7207 | 0.4512 | 0.000 | 202.9 |
| fixed_anchor_r050 | 0.7231 | 0.4512 | 0.000 | 203.3 |
| fixed_anchor_r060 | 0.7283 | 0.4632 | 0.000 | 202.7 |
| fixed_anchor_r075 | 0.7319 | 0.5496 | 0.000 | 198.6 |
| fixed_anchor_r100 | 0.7319 | 0.5152 | 0.002 | 201.2 |
| m3_shift_r020 | 0.6248 | 0.4525 | 0.000 | 193.6 |
| m3_shift_r040 | 0.6976 | 0.4119 | 0.000 | 203.4 |
| m3_shift_r050 | 0.6521 | 0.5992 | 0.000 | 194.8 |
| m3_shift_r060 | 0.6436 | 0.6771 | 0.007 | 193.2 |
| m3_shift_r075 | 0.6335 | 0.7288 | 0.094 | 181.2 |
| m3_shift_r100 | 0.6239 | 0.7332 | 0.096 | 178.8 |
| dual_store_r020 | 0.6048 | 0.6503 | 0.007 | 185.1 |
| dual_store_r040 | 0.7068 | 0.5774 | 0.009 | 198.6 |
| dual_store_r050 | 0.6476 | 0.6536 | 0.007 | 192.8 |
| dual_store_r060 | 0.6345 | 0.6785 | 0.011 | 188.7 |
| dual_store_r075 | 0.6453 | 0.7632 | 0.371 | 165.2 |
| dual_store_r100 | 0.6334 | 0.7607 | 0.408 | 165.2 |

## 5. S3：局部单维转向 (`formal_verbose → formal_concise`)

| 检查点 | formal IF | verbose IF | concise IF | formal_concise IF | EOS | Words |
|---|---:|---:|---:|---:|---:|---:|
| base_zeroshot | 0.7221 | 0.5815 | 0.6624 | 0.6988 | 0.013 | 190.6 |
| fixed_anchor_r025 | 0.7218 | 0.6089 | 0.5999 | 0.6754 | 0.000 | 182.3 |
| fixed_anchor_r050 | 0.7254 | 0.6112 | 0.6106 | 0.6828 | 0.000 | 182.5 |
| fixed_anchor_r065 | 0.7251 | 0.6104 | 0.6086 | 0.6803 | 0.000 | 182.7 |
| fixed_anchor_r080 | 0.7271 | 0.6124 | 0.6093 | 0.6826 | 0.000 | 182.5 |
| fixed_anchor_r100 | 0.7285 | 0.6148 | 0.6106 | 0.6836 | 0.000 | 182.5 |
| m3_shift_r025 | 0.7293 | 0.6110 | 0.6254 | 0.6909 | 0.002 | 185.1 |
| m3_shift_r050 | 0.7266 | 0.6112 | 0.6196 | 0.6875 | 0.000 | 182.6 |
| m3_shift_r065 | 0.7508 | 0.6053 | 0.6948 | 0.7300 | 0.009 | 187.1 |
| m3_shift_r080 | 0.7599 | 0.6017 | 0.7234 | 0.7430 | 0.067 | 182.4 |
| m3_shift_r100 | 0.7493 | 0.5860 | 0.7387 | 0.7427 | 0.192 | 176.1 |
| dual_store_r025 | 0.7440 | 0.6097 | 0.6704 | 0.7167 | 0.011 | 185.3 |
| dual_store_r050 | 0.7468 | 0.5895 | 0.7270 | 0.7373 | 0.071 | 178.9 |
| dual_store_r065 | 0.7280 | 0.5502 | 0.8209 | 0.7756 | 0.873 | 109.8 |
| dual_store_r080 | 0.4584 | 0.3051 | 0.7637 | 0.6163 | 0.984 | 33.3 |
| dual_store_r100 | 0.6067 | 0.4252 | 0.8141 | 0.7168 | 0.987 | 56.1 |
| dual_store_verified_r025 | 0.7518 | 0.6116 | 0.6912 | 0.7270 | 0.016 | 183.7 |
| dual_store_verified_r050 | 0.7586 | 0.5777 | 0.8182 | 0.7920 | 0.844 | 126.8 |
| dual_store_verified_r065 | 0.6895 | 0.5153 | 0.8155 | 0.7638 | 0.897 | 95.5 |
| dual_store_verified_r080 | 0.5713 | 0.3883 | 0.8141 | 0.7090 | 0.996 | 43.6 |
| dual_store_verified_r100 | 0.5201 | 0.3382 | 0.7933 | 0.6610 | 1.000 | 31.7 |
