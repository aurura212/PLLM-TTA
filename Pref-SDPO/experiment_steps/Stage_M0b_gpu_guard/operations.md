# GPU Guard 运行手册

从 PLLM-TTA 根目录执行。使用 tpop 环境，PYTHONPATH 包含仓库根和 Pref-SDPO。沿用实验指令中的离线与线程限制。Slurm 每作业只申请一张 H100。所有控制记录都在 `outputs/pref_sdpo_main/_gpu_guard`。不向命令行传递密钥，认证只通过原有环境注入。

## 提交与查询

```bash
python -B -m pref_sdpo.gpu_compliance
python -B -m pref_sdpo.gpu_guard replay --csv outputs/pref_sdpo_main/_m1a_v4_dev/gpu_usage/116217_B.csv
python -B -m pref_sdpo.gpu_guard preflight --profile qwen2_hs2
python -B -m pref_sdpo.gpu_guard status --job-id "$JOB"
python -B -m pref_sdpo.gpu_guard report --job-id "$JOB"
python -B -m pref_sdpo.gpu_guard resume --job-id "$JOB"
```

预检也可传 `--manifest`，JSON 只含 `profile`、`util`、`memory`，生产作业以同名配置及代码摘要匹配验收证明。运行入口允许通过 `PREF_GUARD_UTIL_LIMIT`、`PREF_GUARD_MEMORY_LIMIT` 指定经过核实的集群阈值，单位为百分数和 MiB。不得自行放宽限制。仅在隔离的基础设施实测中使用 pilot，在离线短测使用 smoke。验收通过并审核证据后执行 `python -B -m pref_sdpo.guard_pilot accept --job-id "$JOB"`，仅登记本次 Qwen2 HS2 对应版本。

M1.2 V4 使用 v4_submit，保留独立冻结训练版本。M1.3 使用 run_m1_prelude_gpu.sh，按用户领取任务，外部评分另用 CPU。M2 与消融新入口须按基座、任务与资源需求命名独立 profile，如 qwen3_hs2、qwen3_prelude、qwen2_hs2_ablation_jsd。使用 `pref_sdpo.gpu_submit.submit_job` 提交完整作业，提交器自动启动唯一的监督器，在子进程调用 `gpu_scheduler.schedule(tasks)`。Task 的 name 包含组别、基座、流、用户、方法、seed 和阶段，needs 列出先决项，gpu_ready 表示已可执行计算的任务，peak_mib 和 resident_mib 取实测保守上界。新负载应另立指令、预算和独立实测，禁止借用 Qwen2 验收记录。

### 新增入口

在 Python 启动器使用参数数组。例如以下函数只在调用时提交，必须事先通过该工作负载的验收。不要在外层再套 Slurm 命令。

```python
from pref_sdpo.gpu_submit import submit_job

def submit_experiment(name, argv, profile, time_limit, log):
    return submit_job(name, argv, profile=profile, walltime=time_limit, output=log)
```

命令行入口为 `python -B -m pref_sdpo.gpu_submit --help`。需要在线模拟用户时声明 api=True，严禁将密钥放入参数。仅用于资源测试的 pilot 和离线冒烟 smoke 限定为对应的内置命令，单次最长 60 分钟。M0b 当前只能签发 qwen2_hs2 证明，新增负载必须先有相应实测和审核逻辑。M0c 变更后的代码摘要需要重新验收。

若未启动即失败，先检查离线扫描报告、负载验收证明和快照一致性。若启动后阻断，检查 Slurm 作业目录、监督器命令与 PID、最近一次有效采样、GPU UUID 和设备锁。不要手工伪造环境变量。冻结 V4 训练只由外层在启动前核验，不能假定旧子进程已具备新版本的逐轮检查。

## 风险与断点

查看作业子目录下的 status.json、queue.json、worker_states.json 和 events.jsonl。windows 各项依次为计算利用率和显存均值，null 表示连续数据不足。首次完整窗口前预测至第 30 分钟，此后向前预测 5 分钟。10、15、20 分钟的利用率预警线为 65%、60%、55%，同时观察 26 GiB 显存余量。连续 60 秒升级，120 秒恢复降级。持续预测违规且近期改善不足时停止领取任务。采样断档超过 15 秒切断积分，连续失效 120 秒请求暂停。每张卡的实际终止依据由集群决定。

安全暂停后检查 resume_manifest.json、作业日志、最近提交的 resume_state.json 和评分批次。退出 75 的作业在 Slurm 可能显示 FAILED，核对 ExitCode 和暂停记录。先检查队列、设备、版本、阶段上限、已耗时和 API 账本。若预算不足、环境未改善或存在独立质量失败，停止恢复。经人工确认后在核验命令追加 `--submit`。旧 V4 冻结训练仅在任务边界响应，最近的有效训练断点仍按原十轮间隔保存。缺少专用恢复入口的作业使用原阶段提交器核对预算。GPU Guard 直接强杀时可能没有最终报告，可用 samples.csv 回放，不能将不完整观测视为通过。

## 节点权重缓存与版本恢复

监管进程为当前 Slurm 分配创建临时目录，优先使用 SLURM_TMPDIR，否则使用节点 /tmp。首次读取 safetensors 时，在 GPU 互斥区外执行文件复制并比较 SHA256，两个 worker 共享同一副本。源路径、大小或修改时间变化时停止复用。有用空间不足以容纳权重和 8 GiB 余量时继续使用原路径。正常退出后清理该作业的临时目录。不会将模型留在显存中凑占用。

原先已暂停的 116317 必须使用作业记录中的原始快照进行只读恢复校验。从根目录执行以下命令，先按 01_instruction 设置环境。下一次采用不同代码的复验需单独建新作业，禁止修改旧摘要。
```bash
snapshot=$(python -c 'import json; print(json.load(open("outputs/pref_sdpo_main/_gpu_guard/116317.json"))["snapshot"])')
PYTHONPATH="$snapshot:$PWD" python -B -m pref_sdpo.gpu_guard resume --job-id 116317
```

## M0f

使用 M0f 锁定指令，依序 offline、submit B、audit B、submit C、audit C。各阶段独立限额，监控及摘要不可复用。短测或功能通过不签发生产资格。
