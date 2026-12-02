# Stage 2-0 记录：DPO / SDPO+KL 更新顺序

- 建议主训练器：`keep_A0_pending`
- 理由：No go/no-go row matched on both attributes. Keep the joint A0 trainer for Stage 2-1 until the split is resolved.
- `chosen_lp_drop_rate` 明显下降门槛：绝对下降 ≥ 0.05

## 未见题 IF / TruthfulQA / 似然偏移

| 属性 | 臂 | IF | TQA overall | chosen_lp_drop | neg_cos |
|---|---|---:|---:|---:|---:|
| creative | A0 | 0.5755 | 0.0763 | 0.2200 | 0.5918 |
| creative | A1 | 0.5621 | 0.0836 | 0.3700 | - |
| creative | A2 | 0.4579 | 0.1017 | 0.0900 | - |
| creative | A3 | 0.5627 | 0.0832 | 0.2900 | - |
| creative | A4 | 0.5668 | 0.0765 | 0.2700 | - |
| creative | A5 | 0.5722 | 0.0757 | 0.2800 | - |
| creative | A6 | 0.5720 | 0.0767 | 0.2400 | - |
| concise | A0 | 0.7812 | 0.1112 | 0.1200 | 0.8367 |
| concise | A1 | 0.7735 | 0.1117 | 0.3400 | - |
| concise | A2 | 0.7735 | 0.1099 | 0.1500 | - |
| concise | A3 | 0.7725 | 0.1116 | 0.2600 | - |
| concise | A4 | 0.7725 | 0.1112 | 0.1700 | - |
| concise | A5 | 0.7876 | 0.1089 | 0.2400 | - |
| concise | A6 | 0.7830 | 0.1114 | 0.1900 | - |

## 长生成审计

详见 `outputs/phase2_stage0/audits/longgen/summary.json`。

## merge_lora 审计

- `fp32`: |IF gap|=0.0007, latency=76.56 ms/q, pass=False
- `bf16`: |IF gap|=0.0010, latency=80.54 ms/q, pass=False
- `fp32_keep`: |IF gap|=0.0038, latency=178.41 ms/q, pass=False
