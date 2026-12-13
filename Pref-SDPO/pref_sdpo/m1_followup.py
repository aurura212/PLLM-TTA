"""Slurm continuation for the M1.1 checkpoint, M1.2 and the M1.3 pilot."""

import argparse
from datetime import datetime
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from pref_sdpo.m1_gate import (
    BACKBONE, CACHE, JUDGE_MODEL, METHODS, OUT_ROOT, OUTPUTS, PILOT, SIM_MODEL,
    STREAMS, audit_helpsteer, audit_pilot_generation, read_json, read_jsonl, replay_feedback, seed42_stop_reasons,
)
from pref_sdpo.user_sim import UserSimulatorClient


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "Pref-SDPO/scripts"
LOGS = OUTPUTS / "_logs"
STAGE_LOG = Path("Pref-SDPO/experiment_steps/Stage_M1_qwen2_7b_main/02_log.md")
TERMINAL = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT",
})
RECOVERABLE = frozenset({"BOOT_FAIL", "NODE_FAIL", "PREEMPTED", "TIMEOUT"})
INTERLEAVED_RECOVERY = "m1_s42_interleaved_recovery"


def log(title: str, details: str):
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    entry = f"\n\n### {stamp} {title}\n\n{details.rstrip()}\n"
    with STAGE_LOG.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(entry)
    print(entry, flush=True)


def terminal_job(job_id: str):
    record = LOGS / f"m1_terminal_{job_id}.json"
    if record.exists():
        return tuple(read_json(record))
    for _ in range(5):
        job = subprocess.run(["scontrol", "show", "job", "-o", job_id], capture_output=True, text=True, timeout=15)
        fields = dict(re.findall(r"\b(JobState|ExitCode|RunTime)=([^\s]+)", job.stdout))
        if fields.get("JobState") in TERMINAL:
            result = fields["JobState"], fields["ExitCode"], fields["RunTime"]
            temporary = record.with_name(f"{record.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(result), encoding="utf-8")
            temporary.replace(record)
            return result
        if job.returncode:
            accounting = subprocess.run(
                ["sacct", "-X", "-nP", "-j", job_id, "--format=JobIDRaw,State,ExitCode,Elapsed"],
                capture_output=True, text=True, timeout=15,
            )
            for line in accounting.stdout.splitlines():
                jid, state, exit_code, elapsed = line.split("|")
                if jid == job_id and state.split()[0] in TERMINAL:
                    return state.split()[0], exit_code, elapsed
            break
        time.sleep(3)
    for path in LOGS.glob(f"m1_*_{job_id}.out"):
        raw = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\[M1-HS2\] seed=42 DONE |^\[M1-FOLLOWUP\] (?:hs2|pilot-gpu|repair-feedback|rerun-units|interleaved-recovery) DONE$", raw, re.MULTILINE):
            return "COMPLETE_LOG", "未知", "见作业日志"
    raise RuntimeError(f"Slurm 未确认作业 {job_id} 已结束")


def python_command(module: str, *args: str):
    return [sys.executable, "-B", "-m", f"pref_sdpo.{module}", *args]


def batch_wrap(command: list[str], *, api: bool, gpu: bool):
    setup = [
        "set -euo pipefail",
        f"export PYTHONPATH={shlex.quote(str(ROOT) + ':' + str(ROOT / 'Pref-SDPO'))}",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false",
    ]
    if gpu:
        setup.append("export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    else:
        setup.append("export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void")
    if api:
        setup += [
            "unset TPOP2_HTTPS_PROXY",
            'source scripts/env_api.sh',
            'proxy_token=$(tr -d "[:space:]" < scripts/.api_proxy_token)',
            'test -n "$proxy_token"',
            'export TPOP2_HTTPS_PROXY="http://tpop:${proxy_token}@172.16.177.9:18765"',
            f"export TPOP2_USER_MODEL={shlex.quote(SIM_MODEL)} TPOP2_JUDGE_MODEL={shlex.quote(JUDGE_MODEL)}",
            "export PREF_SDPO_REQUIRE_VALID_FEEDBACK=1",
            "export PREF_SDPO_ALIGN_REUSED_PROFILE=1",
        ]
    setup.append("exec " + shlex.join(command))
    return "bash -c " + shlex.quote("\n".join(setup))


def submit(root_job: str, name: str, command: list[str], *,
           gpu=False, api=False, dependency=None, walltime="00:30:00", cpus=2):
    ledger = LOGS / f"m1_followup_{root_job}.json"
    with ledger.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = read_json(ledger) if ledger.exists() else {}
        if name in jobs:
            return jobs[name]
        active = subprocess.check_output(
            ["squeue", "--me", "-h", "--name", name, "-o", "%i"], text=True, timeout=20,
        ).splitlines()
        if len(active) > 1:
            raise RuntimeError(f"存在多个同名 Slurm 作业 {name}")
        if active:
            job_id = active[0].strip()
        else:
            request = [
                "sbatch", "--parsable", f"--job-name={name}", f"--chdir={ROOT}",
                f"--output={ROOT / LOGS / (name + '_%j.out')}", "--open-mode=append",
                "--nodes=1", "--ntasks=1", f"--cpus-per-task={cpus}", f"--time={walltime}",
            ]
            if gpu:
                request += ["--partition=gpu", "--gres=gpu:nvidia_h100_80gb_hbm3:1"]
            else:
                request += ["--partition=cpu", "--mem=4G"]
            if dependency:
                request.append(f"--dependency=afterany:{dependency}")
            request.append("--wrap=" + batch_wrap(command, api=api, gpu=gpu))
            submit_env = os.environ.copy()
            submit_env.pop("CUDA_VISIBLE_DEVICES", None)
            submit_env.pop("NVIDIA_VISIBLE_DEVICES", None)
            job_id = subprocess.check_output(request, text=True, timeout=30, env=submit_env).strip().split(";", 1)[0]
        if not job_id.isdecimal():
            raise RuntimeError(f"Slurm 未返回 {name} 的有效作业 ID")
        jobs[name] = job_id
        temporary = ledger.with_suffix(".tmp")
        temporary.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
        temporary.replace(ledger)
    log("Slurm 作业登记", f"`{name}` 作业 `{job_id}`，依赖 `{dependency or '无'}`。输出 `outputs/pref_sdpo_main/_logs/{name}_{job_id}.out`。")
    return job_id


def run_unit(dataset: str, method: str, seed: int, *, user: str | None = None):
    run_dir = (OUT_ROOT / dataset / method / f"seed_{seed}").resolve()
    pref_dir = (OUT_ROOT / dataset / "pref_sdpo" / f"seed_{seed}").resolve()
    rounds = 40 if user else 100
    extra = []
    if user:
        run_dir = run_dir / "users" / user
        pref_dir = pref_dir / "users" / user
        extra += ["--user_id", user]
    if method in ("online_icl", "teacher_sft"):
        extra += ["--reuse_profile_from", str(pref_dir)]
    summary = run_dir / "train_summary.json"
    if not summary.exists() or read_json(summary)["rounds_completed"] != (0 if method == "base" else rounds):
        subprocess.run(python_command(
            "train_online", "--backbone", BACKBONE, "--dataset", dataset, "--method", method,
            "--memory_backend", "evidence_dual_store", "--seed", str(seed), "--max_rounds", str(rounds),
            "--save_every", "10", "--resume", "--sim_model", SIM_MODEL, "--cache_dir", str(CACHE),
            "--output_dir", str(run_dir), *extra,
        ), check=True)
    evaluation = "eval_gen_meta.json" if user else "eval_summary.json"
    if not (run_dir / evaluation).is_file() or not (run_dir / "eval_generations.jsonl").is_file():
        gen_only = ["--gen_only"] if user else []
        command = python_command("eval_main", "--run_dir", str(run_dir), *gen_only)
        if lock := os.environ.get("PREF_SDPO_GPU_LOCK"):
            command = ["flock", lock, *command]
            started = time.monotonic()
        subprocess.run(command, check=True)
        if lock:
            print(f"[M1 interleaved] {dataset}/{method} eval with GPU queue {time.monotonic() - started:.2f}s", flush=True)


def run_helpsteer(seed: int, streams: list[str]):
    def run_stream(dataset: str, _label: str):
        for method in METHODS:
            run_unit(dataset, method, seed)

    if len(streams) == 1:
        subprocess.run(["nvidia-smi", "-L"], check=True)
        run_stream(streams[0], "all_methods")
        return

    from pref_sdpo.m1_overlap import run_interleaved

    run_interleaved([(stream, "all_methods") for stream in streams], run_stream,
                    log_dir=LOGS, job_id=os.environ["SLURM_JOB_ID"])


def successful(status):
    return status[:2] == ("COMPLETED", "0:0") or status[0] == "COMPLETE_LOG"


def repair_feedback(root_job: str, dataset: str, cases: list[str]):
    simulator = UserSimulatorClient(api_mode="openai_compat", model=SIM_MODEL, cache_dir=CACHE,
                                   require_valid_feedback=True)
    changed = set()
    attribute = dataset.removeprefix("hs2_")
    for case in cases:
        method, rounds = case.split("=", 1)
        directory = OUT_ROOT / dataset / method / "seed_42"
        previous = {row["round"]: row for row in read_jsonl(directory / "interactions.jsonl")}
        for round_number in map(int, rounds.split(",")):
            current, used = replay_feedback(simulator, method, previous[round_number], attribute)
            if current != used:
                changed.add(method)
    log("M1.1 实网反馈单流复验", f"`{dataset}` 复验 {', '.join(cases)}。外部 API {simulator.external_api_calls} 次，"
        f"缓存命中 {simulator.cache_hits} 次。与原训练输入有差异的方法 {', '.join(sorted(changed)) or '无'}。")
    dependency = os.environ["SLURM_JOB_ID"]
    if changed:
        if "pref_sdpo" in changed:
            changed.update(("online_icl", "teacher_sft"))
        methods = [method for method in METHODS if method in changed]
        dependency = submit(root_job, f"m1_s42_feedback_rerun_{attribute}",
                            python_command("m1_followup", "rerun-units", root_job, dataset, *methods),
                            gpu=True, api=True, dependency=dependency, walltime="06:00:00", cpus=8)
    submit(root_job, "m1_gate_" + dependency, python_command("m1_followup", "gate", root_job, dependency),
           dependency=dependency, api=True)


def archive_unit(root_job: str, dataset: str, method: str):
    relative = Path(dataset) / method / "seed_42"
    directory = OUT_ROOT / relative
    archived = OUTPUTS / "_recovery" / root_job / relative
    if directory.exists() and not archived.exists():
        archived.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archived)
        log("M1.1 原实验产物留档", f"`{relative}` 保留在 `{archived}`，开始重跑该单元。")


def rerun_units(root_job: str, dataset: str, methods: list[str]):
    subprocess.run(["nvidia-smi", "-L"], check=True)
    for method in methods:
        archive_unit(root_job, dataset, method)
        run_unit(dataset, method, 42)


def interleaved_manifest(root_job: str) -> Path:
    return LOGS / f"m1_interleaved_{root_job}.json"


def arm_interleaved_recovery(root_job: str):
    plan_path = interleaved_manifest(root_job)
    if not plan_path.is_file():
        affected = read_json(LOGS / f"m1_oom_replacement_{root_job}.json")
        registered = read_json(LOGS / f"m1_followup_{root_job}.json")
        previous = registered["m1_s42_oom_replacement_creative_concise"]
        previous_log = LOGS / f"m1_s42_oom_replacement_creative_concise_{previous}.out"
        if terminal_job(previous)[0] != "CANCELLED" or "[GPU Guard]" not in previous_log.read_text(encoding="utf-8"):
            raise RuntimeError(f"作业 {previous} 无已确认的 GPU Guard 中断记录")
        audit = audit_helpsteer(42)
        source_units = {(dataset, method) for dataset, methods in affected.items() for method in methods}
        resume = ("hs2_creative_concise", "grasp_rtv")
        restart = ("hs2_formal_concise", "hyp_reflect")
        pending = [resume, restart, ("hs2_formal_concise", "grasp_rtv")]
        if (audit.issues or seed42_stop_reasons(audit.scores) or audit.missing != pending
                or source_units - set(audit.scores) != set(pending)):
            raise RuntimeError("现有产物与批准的三个 Seed-42 恢复单元不一致")
        directory = OUT_ROOT / resume[0] / resume[1] / "seed_42"
        checkpoint = read_json(directory / "checkpoints/resume_state.json")
        if (checkpoint["last_completed_round"] != 60 or not Path(checkpoint["ckpt_path"]).is_file()
                or not (directory / "checkpoints/optimizer_state.pt").is_file()):
            raise RuntimeError("Creative+Concise GRASP-RTV 的第 60 轮断点不完整")
        plan = {"previous_job": previous, "pending": pending, "restart": [restart]}
        temporary = plan_path.with_name(f"{plan_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        temporary.replace(plan_path)
        log("M1.1 单卡交错恢复方案", f"保留作业 `{previous}` 已完成的 Creative+Concise HypReflect。"
            "Creative+Concise GRASP-RTV 接续第 60 轮断点，旧断点未保存随机状态。"
            "Formal+Concise HypReflect 从头重跑，原 OOM 产物留档。Formal+Concise GRASP-RTV 在首个单元完成后接入。"
            "GPU 阶段错峰，模拟用户 API 等待时由另一单元推进，记录利用率和显存。")
    job = submit(root_job, INTERLEAVED_RECOVERY, python_command("m1_followup", "interleaved-recovery", root_job),
                 gpu=True, api=True, walltime="04:00:00", cpus=8)
    submit(root_job, "m1_gate_" + job, python_command("m1_followup", "gate", root_job, job), dependency=job, api=True)


def run_interleaved_recovery(root_job: str):
    from pref_sdpo.m1_overlap import run_interleaved

    job_id = os.environ["SLURM_JOB_ID"]
    plan = read_json(interleaved_manifest(root_job))
    restart = {tuple(unit) for unit in plan["restart"]}

    def run_one(dataset: str, method: str):
        if (dataset, method) in restart:
            archive_unit(root_job, dataset, method)
        print(f"[M1 interleaved] Starting {dataset}/{method}", flush=True)
        run_unit(dataset, method, 42)
        print(f"[M1 interleaved] Finished {dataset}/{method}", flush=True)

    run_interleaved([tuple(unit) for unit in plan["pending"]], run_one, log_dir=LOGS, job_id=job_id)


def oom_replacement(root_job, audit, registered, oom_jobs, stop_reasons):
    """Return the next affected stream, or confirm clean replacements for the failed run."""
    if oom_jobs != {root_job} or audit.issues or stop_reasons:
        return False, None
    manifest = LOGS / f"m1_oom_replacement_{root_job}.json"
    if manifest.exists():
        affected = read_json(manifest)
    elif audit.missing:
        affected = {}
        for dataset, method in audit.missing:
            affected.setdefault(dataset, []).append(method)
        temporary = manifest.with_name(f"{manifest.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(affected, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest)
    else:
        return False, None

    if job_id := registered.get(INTERLEAVED_RECOVERY):
        pending = {tuple(unit) for unit in read_json(interleaved_manifest(root_job))["pending"]}
        affected_units = {(dataset, method) for dataset, methods in affected.items() for method in methods}
        if (not pending or not pending <= affected_units or not affected_units <= set(audit.scores)
                or terminal_job(job_id)[:2] != ("COMPLETED", "0:0")):
            audit.issues.append(f"交错恢复作业 {job_id} 未通过终止状态或产物核查。")
            return False, None
        audit.diagnostics.append(f"交错恢复作业 `{job_id}` 已补齐 {len(pending)} 个单元，先前已验收的单元继续有效。")
        return True, None

    for dataset, methods in affected.items():
        name = "m1_s42_oom_replacement_" + dataset.removeprefix("hs2_")
        job_id = registered.get(name)
        if job_id is None:
            return False, (name, dataset, methods)
        if terminal_job(job_id)[:2] != ("COMPLETED", "0:0") or any((dataset, method) not in audit.scores for method in methods):
            audit.issues.append(f"原 OOM 的替换作业 {job_id} 未通过终止状态或产物核查。")
            return False, None
        audit.diagnostics.append(f"{dataset} 受原作业 OOM 影响的单元由单 worker 作业 `{job_id}` 补齐，Slurm 退出码 0:0。")
    return True, None


def process_seed42(root_job: str, latest_job: str):
    original = terminal_job(root_job)
    terminal = original if latest_job == root_job else terminal_job(latest_job)
    audit = audit_helpsteer(42)
    issues = seed42_stop_reasons(audit.scores)
    ledger = LOGS / f"m1_followup_{root_job}.json"
    registered = read_json(ledger) if ledger.exists() else {}
    if job_id := registered.get(INTERLEAVED_RECOVERY):
        from pref_sdpo.m1_overlap import summarize_gpu_samples

        samples_path = LOGS / f"m1_gpu_usage_{job_id}.csv"
        if samples_path.is_file():
            stats = summarize_gpu_samples(samples_path)
            minimum = stats["min_rolling_30min_pct"]
            windows = (f"{stats['rolling_windows']} 个 30 分钟窗口，最低平均利用率 {minimum:.2f}%"
                       if minimum is not None else "采样尚不足 30 分钟窗口")
            audit.diagnostics.append(
                f"交错恢复作业 `{job_id}` 设备采样 {stats['samples']} 条，"
                f"显存峰值 {stats['peak_memory_mib']}/{stats['total_memory_mib']} MiB，"
                f"{windows}。"
            )
    audited_jobs = {root_job, latest_job} | {
        jid for name, jid in registered.items() if name.startswith(("m1_hs2_s42_resume_", "m1_s42_"))
    }
    oom_jobs = {root_job} if original[0] == "OUT_OF_MEMORY" else set()
    if terminal[0] == "OUT_OF_MEMORY":
        oom_jobs.add(latest_job)
    for jid in sorted(audited_jobs, key=int):
        for path in LOGS.glob(f"m1_*_{jid}.out"):
            raw = path.read_text(encoding="utf-8", errors="replace")
            if re.search(r"CUDA out of memory|OutOfMemoryError|oom_kill|OUT_OF_MEMORY", raw, re.IGNORECASE):
                oom_jobs.add(jid)
            rate_limits = len(re.findall(r"RateLimitError|HTTP[^\n]*\b429\b|(?:error|status)\s+(?:code\s+)?429\b", raw, re.IGNORECASE))
            if rate_limits:
                issues.append(f"作业 {jid} 日志有 {rate_limits} 条限流失败。")
    replaced, next_stream = oom_replacement(root_job, audit, registered, oom_jobs, issues)
    if replaced:
        audit.diagnostics.append(f"首作业 `{root_job}` 的 OOM 及失败记录仍在原 Slurm 日志中，受影响的正式单元已通过替换验收。")
        oom_jobs.remove(root_job)
    issues.extend(f"作业 {jid} 发生 OOM。" for jid in sorted(oom_jobs, key=int))
    audit.issues.extend(issues)
    passed = len(audit.scores) == len(STREAMS) * len(METHODS) and not audit.missing and not audit.issues and successful(terminal)
    state = f"首作业 `{root_job}` {original[0]}（退出码 {original[1]}，用时 {original[2]}）。"
    if latest_job != root_job:
        state += f" 后续修复作业 `{latest_job}` {terminal[0]}（退出码 {terminal[1]}，用时 {terminal[2]}）。"
    log(f"M1.1 Seed-42 门禁{'通过' if passed else '未通过'}", state + "\n\n" + audit.report())

    if not passed:
        if audit.invalid_feedback:
            dataset = next(iter(audit.invalid_feedback))[0]
            cases = [method + "=" + ",".join(map(str, rounds))
                     for (stream, method), rounds in audit.invalid_feedback.items() if stream == dataset]
            repair = submit(root_job, "m1_s42_revalidate_" + dataset.removeprefix("hs2_"),
                            python_command("m1_followup", "repair-feedback", root_job, dataset, *cases), api=True)
            log("M1.1 缓存解析异常处理", f"复验作业 `{repair}` 仅针对 `{dataset}` 的异常轮次。")
            return
        if audit.profile_mismatches:
            dataset = audit.profile_mismatches[0]
            name = "m1_s42_profile_rerun_" + dataset.removeprefix("hs2_")
            recovery = submit(root_job, name, python_command("m1_followup", "rerun-units", root_job, dataset, "teacher_sft"),
                              gpu=True, api=True, walltime="03:00:00", cpus=8)
            if recovery == latest_job:
                raise RuntimeError(f"{dataset} Teacher-SFT 单流重跑后仍与源准则不对齐")
            submit(root_job, "m1_gate_" + recovery, python_command("m1_followup", "gate", root_job, recovery),
                   dependency=recovery, api=True)
            return
        if next_stream:
            name, dataset, methods = next_stream
            recovery = submit(root_job, name, python_command("m1_followup", "rerun-units", root_job, dataset, *methods),
                              gpu=True, api=True, walltime="04:00:00", cpus=8)
            submit(root_job, "m1_gate_" + recovery, python_command("m1_followup", "gate", root_job, recovery),
                   dependency=recovery, api=True)
            log("M1.1 OOM 单流恢复", f"`{dataset}` 的 {', '.join(methods)} 使用一张 H100 串行重跑并复用共享缓存。"
                "该流完成并通过核查后再补下一流。")
            return
        if audit.missing and not audit.issues and (original[0] in RECOVERABLE or terminal[0] in RECOVERABLE):
            dataset = audit.missing[0][0]
            name = "m1_hs2_s42_resume_" + dataset.removeprefix("hs2_")
            if latest_job != root_job and list(LOGS.glob(f"{name}_{latest_job}.out")):
                raise RuntimeError(f"{dataset} 单流续跑后仍不完整，需检查其断点及 Slurm 日志")
            recovery = submit(root_job, name, python_command("m1_followup", "hs2", root_job, "42", dataset),
                              gpu=True, api=True, walltime="08:00:00", cpus=8)
            submit(root_job, "m1_gate_" + recovery, python_command("m1_followup", "gate", root_job, recovery),
                   dependency=recovery, api=True)
            log("M1.1 单 seed 单流恢复", f"`{dataset}` 使用现有断点与共享缓存补齐。该流结束后重新评定。")
            return
        raise RuntimeError("Seed-42 止损触发。已记录编译、交互、缓存及分数证据")

    live_check = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / "m1_0_live_check.py"), "--sim_model", SIM_MODEL, "--judge_model", JUDGE_MODEL],
        capture_output=True, text=True, check=True, timeout=300,
    )
    report = json.loads(live_check.stdout)
    if not report["isolation_blocked_same_model"] or report["parse_failures"]:
        raise RuntimeError("M1.0 连通或角色隔离复验异常")
    log("M1.0 放行前复验", f"第一次 API {report['pass1_api_calls']}，缓存重放 API {report['pass2_api_calls']}，"
        f"缓存命中 {report['pass2_cache_hits']}，解析异常 {report['parse_failures']}。")

    seeds = (123, 456)
    for seed in seeds:
        job_id = submit(root_job, f"m1_hs2_s{seed}", python_command("m1_followup", "hs2", root_job, str(seed)),
                        gpu=True, api=True, walltime="08:00:00", cpus=8)
        submit(root_job, f"m1_hs2_verify_s{seed}", python_command("m1_followup", "verify-hs2", root_job, str(seed), job_id),
               dependency=job_id)
    pilot = submit(root_job, "m1_pre_pilot", python_command("m1_followup", "pilot-gpu", root_job),
                   gpu=True, api=True, walltime="02:00:00", cpus=8)
    submit(root_job, "m1_pre_pilot_score", python_command("m1_followup", "pilot-cpu", root_job, pilot),
           dependency=pilot, api=True, walltime="01:00:00", cpus=4)


def process_pilot(root_job: str, gpu_job: str):
    status = terminal_job(gpu_job)
    state, exit_code, elapsed = status
    if not successful(status):
        raise RuntimeError(f"PRELUDE 先导 GPU 作业 {gpu_job} {state}，退出码 {exit_code}，用时 {elapsed}")
    edited, empty = audit_pilot_generation()
    subprocess.run(python_command(
        "eval_main", "--run_dir", str(PILOT), "--score_only", "--device", "cpu", "--score_workers", "4",
        "--sim_model", SIM_MODEL, "--judge_model", JUDGE_MODEL, "--cache_dir", str(CACHE),
    ), check=True)
    summary = read_json(PILOT / "eval_summary.json")
    metrics = summary["metrics"]
    if (summary["num_eval"] != 40 or metrics["sim_model"] != SIM_MODEL or metrics["judge_model"] != JUDGE_MODEL
            or metrics["sim_parse_failures"] or metrics["judge_parse_failures"]
            or not isfinite(metrics["edit_cost"]) or not isfinite(metrics["pref_acc"])):
        raise RuntimeError("PRELUDE 先导 CPU 打分的格式、角色或样本数异常")
    log("M1.3 PRELUDE 单用户先导通过", f"wikipedia Seed-42 对齐 40 条留出生成。Edit-Diff 空抽取 {empty}/{edited}，"
        f"原文专名自动检查通过。CPU Edit Cost {metrics['edit_cost']:.2f}，Pref. Acc {metrics['pref_acc']:.2f}，"
        f"实际 API {metrics['external_api_calls']} 次，缓存命中 {metrics['cache_hits']} 次，解析异常 0 次。")
    for dataset in ("prelude_summ", "prelude_email"):
        for seed in (42, 123, 456):
            submit(root_job, f"m1_{dataset}_s{seed}", ["bash", str(SCRIPTS / "run_m1_prelude_gpu.sh"), dataset, str(seed)],
                   gpu=True, api=True, walltime="08:00:00", cpus=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("arm", "gate", "hs2", "verify-hs2", "pilot-gpu", "pilot-cpu", "repair-feedback",
                                           "rerun-units", "arm-interleaved", "interleaved-recovery"))
    parser.add_argument("root_job")
    parser.add_argument("details", nargs="*")
    args = parser.parse_args()
    if not args.root_job.isdecimal():
        parser.error("root_job 必须是 Slurm 作业 ID")
    os.chdir(ROOT)
    try:
        if args.action == "arm":
            submit(args.root_job, "m1_gate_" + args.root_job, python_command("m1_followup", "gate", args.root_job),
                   dependency=args.root_job, api=True)
        elif args.action == "arm-interleaved":
            arm_interleaved_recovery(args.root_job)
        elif args.action == "interleaved-recovery":
            run_interleaved_recovery(args.root_job)
        elif args.action == "gate":
            process_seed42(args.root_job, args.details[0] if args.details else args.root_job)
        elif args.action == "hs2":
            run_helpsteer(int(args.details[0]), args.details[1:] or list(STREAMS))
        elif args.action == "verify-hs2":
            seed, job_id = args.details
            status = terminal_job(job_id)
            state, exit_code, elapsed = status
            audit = audit_helpsteer(int(seed))
            log(f"M1.2 Seed-{seed} 核查", f"作业 `{job_id}` {state}（退出码 {exit_code}，用时 {elapsed}）。\n\n" + audit.report())
            if len(audit.scores) != len(STREAMS) * len(METHODS) or audit.missing or audit.issues or not successful(status):
                raise RuntimeError(f"Seed-{seed} 有缺失或异常单元")
        elif args.action == "pilot-gpu":
            subprocess.run(["nvidia-smi", "-L"], check=True)
            run_unit("prelude_summ", "pref_sdpo", 42, user="wikipedia")
        elif args.action == "pilot-cpu":
            process_pilot(args.root_job, args.details[0])
        elif args.action == "repair-feedback":
            repair_feedback(args.root_job, args.details[0], args.details[1:])
        else:
            rerun_units(args.root_job, args.details[0], args.details[1:])
    except (ValueError, LookupError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        log("M1 作业处理异常", f"`{args.action}`，来源作业 `{args.root_job}`。{exc}")
        raise
    print(f"[M1-FOLLOWUP] {args.action} DONE", flush=True)


if __name__ == "__main__":
    main()
