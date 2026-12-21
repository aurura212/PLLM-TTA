# M0c GPU 工程合规离线验收

2026-12-16 完成。**M0c 通过，生产负载继续暂停。** 本阶段仅验证代码和控制流程，GPU 作业与外部 API 调用均为 0。无训练样本、跨种子统计、模型推理延迟或付费 Token 数据。

## 验收结果

| 检查项 | 最终结果 | 判定与记录 |
| --- | --- | --- |
| 项目自动合规扫描 | 0 违规 | [通过](../../../outputs/pref_sdpo_main/_gpu_guard/compliance/scan_m0c.log) |
| 全量 CPU 回归 | 127 通过，0 失败，0 跳过，35.25 秒。1 条 pynvml 弃用警告 | [通过](../../../outputs/pref_sdpo_main/_gpu_guard/compliance/pytest_m0c.log) |
| 合规专项，计入全量 | 39 通过。覆盖直接提交、伪装冒烟、无监督、设备或版本不符、陈旧监控、缺锁等反例 | [通过](../../../outputs/pref_sdpo_main/_gpu_guard/compliance/pytest_m0c.log) |
| 启动脚本语法 | 8/8 通过 bash -n | [通过](../../../outputs/pref_sdpo_main/_gpu_guard/compliance/preflight_m0c.log) |
| 冻结 V4 与生产预检 | 快照 43736901… 保持一致。qwen2_hs2、qwen2_prelude、qwen3_hs2、qwen2_hs2_ablation_jsd 各缺对应验收证明，4/4 拒绝 | [通过](../../../outputs/pref_sdpo_main/_gpu_guard/compliance/preflight_m0c.log) |

## 结论与边界

仓库和子项目指令约束开发流程。统一提交器在提交前扫描入口并检查负载资格，监督器核对代码与启动参数。运行时检查监督进程、设备、采样时效和 GPU 锁，避免只凭环境变量或历史记录放行。冻结 V4 沿用原快照，由外层入口预检，未向快照内补写逐轮检查。

静态扫描覆盖项目内约定的入口，无法限制仓库外自行提交的 Slurm 脚本。现有 scripts 目录受 Git 忽略，换工作区需单独核对本地脚本。模拟验证无法证明实卡利用率达标。

## 后续决策

维持 M0b 的资源门槛和人工恢复要求。新负载按代码版本与配置独立进行零外部 API 的小规模实卡验收。未通过对应验收或未经人工确认时，暂停的长实验继续保留断点与恢复清单，禁止自动续投。
