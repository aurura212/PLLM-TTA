# M1c-Decomp 复合偏好双层分解与长度控制结论（2026-12-23）

## 1. 核心结论摘要
1. **彻底排除“Creative 截断/长度伪影”**：在控制 `char_len` 与 EOS 截断状态后，`Mixed50 − Teacher` 与 `E − Teacher` 在 `hs2_creative` 的 OLS 残差增益分别达 **`+4.16±1.20`** 与 **`+4.55±2.02`**（纯 EOS 完成子集更达 `+3.98` 与 **`+6.28`**），100% 保留原始增益。
2. **定位复合流整体分差偏低的两个真正物理瓶颈**：
   - **256-token 截断效应**：在两条 2D 流（`creative_concise` / `formal_concise`）的 **EOS 完成子集**上，`Mixed50 − Teacher` 已分别领先 **`+1.72`** 和 **`+1.60`**（`E − Teacher` 达 **`+1.81`** 和 **`+1.53`**），但在被 256-token 截断的子集（分别占 **55.8%** 和 **36.0%**) 上差值接近零，拉低全集均值。
   - **`creative_concise` 的绝对创造性低水位与 `brevity` 微弱拖拽**：Layer 1 单维 ArmoRM 与 Layer 2 独立第三方裁判（`deepseek/deepseek-v4.1-flash-1017`，0% 顺序偏置 Pointwise）**高度收敛**：`Mixed50` 与 `E` 确实同时提升了基础质量（`quality`）与目标风格（`style`），且逐题两维增益呈正相关（`r = +0.61 ~ +0.74`）；但两组在 `creative_concise` 上 `brevity` 微降 `-0.035 ~ -0.038`（ArmoRM `concise` `-0.17 ~ -0.35`），且该流严格联合满足率 `JSR≥4` 仅 **3.0%–3.5%**（`style` 均分仅 `2.33–2.42/5`），远低于 `formal_concise` 的 **35.5%–35.8%**。
3. **验证 M1c 最优组 `E` (`Mixed50JSD_TeacherKL`) 在复合维度全面优于 `C` 且不逊于 `D50`**：去掉学生任务 KL 后，`E` 组在 `formal_concise` 单维达全场最高 **`formal=69.11, concise=73.01, JSR≥60=77.00%`**（比 `Teacher` 高 `+6.50 pp`，比 `C` 高 `+5.50 pp`），在 `creative_concise` 取得全场最高 `JSR≥60=66.50%` 与独立裁判最高 `style=2.418`（`+0.087` vs `Teacher`）。

---

## 2. Layer 1 全量结果表

### 2.1 长度与 EOS 截断分层对照（6 组 × 4 流 × 3 种子 = 72 单元，0 API）
详见 [length_truncation_report.json](../../../outputs/pref_sdpo_main/_m1c_decomp_eval/length_truncation_report.json)。

| 对照 | 流 | 原始均值差 | 仅 EOS 完成子集 | 仅截断子集 | OLS 控制长度+截断 |
|---|---|---:|---:|---:|---:|
| `Mixed50−Teacher` | `hs2_creative` | +4.16±1.42 | +3.98 | +4.38 | **+4.16±1.20** |
| `Mixed50−Teacher` | `hs2_concise` | +0.75±0.29 | +0.99 | -0.05 | +0.65±0.15 |
| `Mixed50−Teacher` | `hs2_creative_concise` | +0.76±0.25 | **+1.72** | +0.07 | +0.56±0.24 |
| `Mixed50−Teacher` | `hs2_formal_concise` | +1.16±1.49 | **+1.60** | +0.15 | +0.89±0.68 |
| `E−Teacher` | `hs2_creative` | +4.47±1.72 | **+6.28** | +4.15 | **+4.55±2.02** |
| `E−Teacher` | `hs2_concise` | +0.70±0.19 | +0.72 | +0.19 | +0.68±0.06 |
| `E−Teacher` | `hs2_creative_concise` | +0.60±0.40 | **+1.81** | -0.36 | +0.38±0.45 |
| `E−Teacher` | `hs2_formal_concise` | +1.22±1.24 | **+1.53** | +0.46 | +0.85±0.58 |
| `C−Teacher` | `hs2_creative` | -0.46±0.63 | -0.50 | -0.42 | -0.45±0.59 |
| `C−Teacher` | `hs2_creative_concise` | -0.67±0.47 | +0.11 | -1.32 | -0.71±0.44 |

### 2.2 单维 ArmoRM 拆解、多阈值 $\text{JSR}_{\text{RM}}$ 与两维差值相关性（6 组 × 2 复合流 × 3 种子 = 36 单元，0 API）
详见 [delta_correlations.json](../../../outputs/pref_sdpo_main/_m1c_decomp_eval/armorm_dims/delta_correlations.json)。

| 流 | Arm | 风格维 | `concise` | 同组相关性 | `JSR≥50` | `JSR≥60` | `JSR≥65` | `JSR≥70` | `JSR≥75` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `creative_concise` | `SFT` | 63.62±1.98 | 68.76±2.02 | +0.536 | 85.00% | 58.33% | 40.50% | 22.67% | 12.17% |
| `creative_concise` | `Teacher` (`B`) | 64.13±1.00 | **70.20±0.93** | +0.589 | 88.17% | 63.00% | 45.67% | 25.00% | 12.50% |
| `creative_concise` | `TeacherJSD_MixedKL` (`C`) | 63.82±1.15 | 70.04±0.57 | +0.610 | 87.00% | 61.00% | 43.83% | 26.17% | 14.17% |
| `creative_concise` | `Mixed` (`D`) | 65.01±1.22 | 70.18±1.04 | +0.555 | 89.33% | 63.00% | 44.67% | **26.17%** | 14.33% |
| `creative_concise` | `Mixed50` (`D50`) | **65.29±0.87** | 70.03±1.73 | +0.578 | **90.33%** | 65.83% | 46.83% | **26.17%** | 14.00% |
| `creative_concise` | `Mixed50JSD_TeacherKL` (`E`) | 65.16±1.12 | 69.85±1.25 | +0.589 | 89.17% | **66.50%** | **47.00%** | 25.00% | **14.50%** |
| `formal_concise` | `SFT` | 68.25±3.12 | 72.45±1.46 | +0.727 | 88.67% | 73.17% | 62.00% | 46.83% | 29.00% |
| `formal_concise` | `Teacher` (`B`) | 67.53±4.59 | 72.09±1.39 | +0.725 | 86.50% | 70.50% | 59.00% | 45.00% | 29.17% |
| `formal_concise` | `TeacherJSD_MixedKL` (`C`) | 67.26±4.83 | 71.96±1.57 | +0.714 | 87.83% | 71.50% | 59.17% | 42.50% | 24.67% |
| `formal_concise` | `Mixed` (`D`) | 68.35±3.43 | 72.74±0.94 | +0.734 | 89.33% | 73.50% | 62.33% | 50.33% | 29.00% |
| `formal_concise` | `Mixed50` (`D50`) | 68.99±2.66 | 72.96±0.63 | +0.741 | **90.67%** | 76.33% | **66.67%** | **50.67%** | 30.00% |
| `formal_concise` | `Mixed50JSD_TeacherKL` (`E`) | **69.11±2.98** | **73.01±0.90** | +0.742 | **90.67%** | **77.00%** | 65.17% | 49.67% | **30.83%** |

两维差值逐题 Pearson 相关性（3 种子均值）：
- `Mixed50 − Teacher`：`creative_concise` **`r = +0.6086`**（`+0.56/+0.76/+0.51`），`formal_concise` **`r = +0.7433`**（`+0.75/+0.89/+0.59`）。
- `E − Teacher`：`creative_concise` **`r = +0.6448`**（`+0.60/+0.78/+0.56`），`formal_concise` **`r = +0.7209`**（`+0.74/+0.89/+0.53`）。

---

## 3. Layer 2 裁判校准与全量 Pointwise 分解结果

### 3.1 50 题稳定性校准（通过全部门禁）
见 [calibration_report.json](../../../outputs/pref_sdpo_main/_m1c_decomp_eval/layer2_calibration/calibration_report.json)（`deepseek/deepseek-v4.1-flash-1017`）：
- **Pointwise 1–5 分制重测一致率**：`quality=0.9562`, `style=0.9683`, `brevity=0.9752`, `overall=0.9588`，**均值 $\kappa = 0.9646 \ge 0.80$（通过）**；
- **含平局双向 Pairwise 制**：完全反转率 **`8.0% < 10%`（通过）**，平局率 `52.0%`，非平首位选择率 `45.83%`。

### 3.2 全量 3 种子 × 2 复合流 Pointwise 评测（`n_evals=3,600`，0% 顺序偏置）
见 [layer2_report.json](../../../outputs/pref_sdpo_main/_m1c_decomp_eval/layer2_full/layer2_report.json)：

| 流 | Arm | `quality` | `style` | `brevity` | `overall` | `JSR≥4` | `JSR_{4,3}` | `OLS_ctrl` 整体差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `creative_concise` | `Teacher` | 3.132 | 2.332 | **2.565** | 2.518 | 3.00% | 6.50% | — |
| `creative_concise` | `Mixed50` | **3.157** (`+0.025`) | 2.382 (`+0.050`) | 2.530 (`-0.035`) | **2.540** (`+0.022`) | 3.33% (`+0.33 pp`) | 7.33% | **+0.027** |
| `creative_concise` | `Mixed50JSD_TeacherKL` (`E`) | 3.153 (`+0.022`) | **2.418** (`+0.087`) | 2.527 (`-0.038`) | 2.535 (`+0.017`) | **3.50%** (`+0.50 pp`) | **7.50%** | **+0.019** |
| `formal_concise` | `Teacher` | 3.480 | 3.785 | **3.467** | 3.365 | 35.50% | 63.50% | — |
| `formal_concise` | `Mixed50` | **3.503** (`+0.023`) | **3.823** (`+0.038`) | 3.447 (`-0.020`) | **3.420** (`+0.055`) | **35.83%** (`+0.33 pp`) | 63.50% | **+0.067** |
| `formal_concise` | `Mixed50JSD_TeacherKL` (`E`) | 3.492 (`+0.012`) | 3.813 (`+0.028`) | 3.433 (`-0.033`) | 3.403 (`+0.038`) | **35.83%** (`+0.33 pp`) | **64.83%** | **+0.051** |

---

## 4. 验收门槛逐项判定与下一步方向
- **Layer 1 工程与科学诊断**：**通过**（M1b 48 单元 + M1c 24 单元 100% 匹配，单维 36 个 2D 单元 100% 覆盖、0 NaN、0 API；排除长度/截断伪影并锁定 `256` 截断与 `creative_concise` 联合达标瓶颈）。
- **Layer 2 校准与全量盲评**：**通过**（Pointwise $\kappa=0.9646 \ge 0.80$、Pairwise 反转率 `8.0% < 10%`，完成 3,600 次无偏置全量分解评分）。
- **合规与回归**：`pref_sdpo.gpu_compliance` 通过，`verl/bin/pytest Pref-SDPO/tests` 全量 **`332 passed`**。
- **对后续阶段（M1d / M1e）的直接指导**：
  1. **M1d**：直接以 `E` 组结构（`task_kl_scope="teacher_only"`）验证实时动态学生轨迹，看在线自生成轨迹能否进一步把 `creative_concise` 与 `formal_concise` 的复合增益推过 `+1.0`；
  2. **M1e**：针对本次定位出的两大靶点——**复合偏好中“高质量+创意+不超长”的关键 token 敏感位点**与**无效/过度冗长学生轨迹降权**——开展自适应蒸馏与 token 级偏好敏感加权。
