"""Offline GPU launch audit. Also invoked before every GPU submission."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys

# Low-level primitives inherit the caller's GPU slot. Review new ones individually.
INHERITED = {
    "pref_sdpo/compiler.py": {
        "_generate_candidates",
        "_probe_candidate",
        "_prepare_probe_pairs",
    },
    "pref_sdpo/train_online.py": {"_generate_one"},
    "pref_sdpo/eval_main.py": {
        "_run_one",
    },
    "pref_sdpo/memory.py": {"local_frozen_chat"},
    "pref_sdpo/bench_memory_m0.py": {"_generate_icl_responses"},
    "pref_sdpo/replay.py": {"resolve"},
}
REQUIRED = {
    "pref_sdpo/train_online.py": {"run", "_train"},
    "pref_sdpo/eval_main.py": {
        "_generate_batch",
        "run_verify_merge",
        "_generate_and_save",
        "evaluate_run",
        "run_bench_latency",
    },
    "pref_sdpo/templates.py": {"load_backbone"},
    "pref_sdpo/memory.py": {"_ensure_loaded"},
    "pref_sdpo/v4.py": {"run_training"},
    "pref_sdpo/v4_gpu.py": {"generate_jobs", "score_jobs", "evaluate_stream"},
    "pref_sdpo/batched_ops.py": {
        "warm_queries",
        "batched_forward_response_logits",
        "execute_batched_optimizer_step",
    },
    "pref_sdpo/resident_engine.py": {
        "_batch_generate_prompts",
        "_evaluate_resident_batch",
        "run_resident_queue",
    },
}
SLURM = re.compile(
    r"(?<![\w.-])(?:sbatch|srun|salloc)(?![\w.-])|--(?:gres[= ]gpu|gpus(?:[= -]|$))"
)
CUDA = re.compile(r"""[\x22']cuda(?::\d+)?[\x22']""")
LOW = {
    "from_pretrained",
    "load_backbone",
    "PersonalizationRMEvaluator",
    "generate",
    "backward",
    "cuda",
}
ACTORS = {"simulate_helpsteer_critique", "simulate_ab_choice", "simulate_prelude_edit"}


def _name(call):
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _strings(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _strings(node.left) + _strings(node.right)
    return ""


def _held_check(node, parents, aliases):
    # An unconditional preceding check in this block (or one enclosing it)
    # counts. A check in a sibling branch or nested function does not.
    child = node
    while child in parents:
        block = parents[child]
        if isinstance(child, ast.stmt):
            for field in ("body", "orelse", "finalbody"):
                statements = getattr(block, field, ())
                if not isinstance(statements, list) or child not in statements:
                    continue
                for stmt in statements[: statements.index(child)]:
                    if not isinstance(stmt, ast.Expr) or not isinstance(
                        stmt.value, ast.Call
                    ):
                        continue
                    call = stmt.value
                    if aliases.get(_name(call), _name(call)) != "require_gpu_guard":
                        continue
                    if call.args and _strings(call.args[0]).startswith("cpu"):
                        continue
                    if any(
                        k.arg == "locked"
                        and isinstance(k.value, ast.Constant)
                        and k.value.value is True
                        for k in call.keywords
                    ):
                        return True
        if isinstance(
            block, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            break
        child = block
    return False


def audit_python(file, source):
    issues = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"{file}:{exc.lineno} GPU-00 invalid Python"]
    parents = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
    aliases = {
        a.asname or a.name: a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
    guarded = set()
    calls = set()
    for node in ast.walk(tree):

        def flag(code, message):
            issues.append(f"{file}:{node.lineno} GPU-{code} {message}")

        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if file != "pref_sdpo/gpu_submit.py" and SLURM.search(_strings(node)):
            if not isinstance(parents.get(node), ast.Expr):
                flag("01", "route Slurm commands through gpu_submit")
        if not isinstance(node, ast.Call):
            continue
        path = []
        parent = parents.get(node)
        while parent and not isinstance(
            parent, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            path.append(parent)
            parent = parents.get(parent)
        func = parent.name if parent else "<module>"
        call = aliases.get(_name(node), _name(node))
        calls.add((func, call))
        if (
            isinstance(node.func, ast.Attribute)
            and _name(node)
            in {"run", "Popen", "call", "check_output", "check_call", "system"}
            and node.args
        ):
            expr = node.args[0]
            command = (
                " ".join(_strings(x) for x in expr.elts)
                if isinstance(expr, (ast.List, ast.Tuple))
                else _strings(expr)
            )
            if (
                "pref_sdpo.gpu_guard run" in command
                and file != "pref_sdpo/gpu_submit.py"
            ):
                flag(
                    "02", "use gpu_submit rather than starting the supervisor directly"
                )
            if "gpu_guard resume" in command and "--submit" in command:
                flag("09", "automatic resubmission")
        if call == "require_gpu_guard":
            guarded.add(func)
        if call in {"supervise", "_submit", "submit_cpu"} and file not in {
            "pref_sdpo/gpu_submit.py",
            "pref_sdpo/gpu_guard.py",
            "pref_sdpo/m1_followup.py",
        }:
            flag("02", "bypasses the public GPU submission API")
        if (
            call in {"empty", "zeros", "ones", "rand", "randn", "full"}
            and CUDA.search(ast.unparse(node))
            and any(
                isinstance(x, ast.Assign)
                and re.search(
                    r"dummy|padding|ballast|occupy|keepalive",
                    ast.unparse(x.targets[0]),
                    re.I,
                )
                for x in path
            )
        ):
            flag("10", "review possible artificial GPU allocation")
        if call in LOW or (
            call in {"to", "zeros", "ones", "empty", "rand", "randn", "tensor", "full"}
            and CUDA.search(ast.unparse(node))
        ):
            if func in INHERITED.get(file, set()):
                continue
            if not _held_check(node, parents, aliases):
                flag("03", "low-level CUDA operation requires a held-slot check")
        contexts = [
            _name(i.context_expr)
            for p in path
            if isinstance(p, ast.With)
            for i in p.items
            if isinstance(i.context_expr, ast.Call)
        ]
        if (
            call in ACTORS
            and ("GpuSlot" in contexts or file == "pref_sdpo/train_online.py")
            and "simulator_wait" not in contexts
        ):
            flag("04", "release the GPU slot for external feedback")
        if call.startswith("judge_") and (
            "GpuSlot" in contexts or file == "pref_sdpo/train_online.py"
        ):
            flag("07", "external judge belongs on CPU")
        if call == "resubmit" and (
            file != "pref_sdpo/gpu_guard.py"
            or not any(
                isinstance(p, ast.If) and ast.unparse(p.test) == "args.submit"
                for p in path
            )
        ):
            flag("09", "resource resume requires explicit confirmation")
    for name in REQUIRED.get(file, set()) - guarded:
        issues.append(f"{file} GPU-02 missing guard in {name}")
    if file == "pref_sdpo/train_online.py":
        for key, code in (("commit", "05"), ("draining", "06"), ("verify", "05")):
            if ("_train", key) not in calls:
                issues.append(f"{file} GPU-{code} missing {key}")
    if file == "pref_sdpo/gpu_submit.py":
        for key in (
            "preflight",
            "assert_compliant",
            "validate_launch",
            "launch_digest",
        ):
            if ("submit_job", key) not in calls:
                issues.append(f"{file} GPU-08 missing {key}")
        if not any(_strings(node) == "pref_sdpo.gpu_guard" for node in ast.walk(tree)):
            issues.append(f"{file} GPU-08 missing supervisor")
    return sorted(set(issues))


def audit_shell(file, source):
    issues = []
    text = source.replace(chr(92) + "\n", " ")
    protected = False
    for line, raw in enumerate(text.splitlines(), 1):
        raw = raw.strip()
        if raw.startswith("#") and not raw.startswith("#SBATCH"):
            continue
        if re.match(r'^(?::|test)\s+"?\$\{PREF_GUARD_DIR:\?', raw):
            protected = True
        if SLURM.search(raw) or raw.startswith("#SBATCH"):
            issues.append(f"{file}:{line} GPU-01 direct Slurm submission")
        if "pref_sdpo.gpu_guard run" in raw:
            issues.append(f"{file}:{line} GPU-02 use gpu_submit")
        if re.search(r"pref_sdpo\.(?:train_online|eval_main|v4|resident_engine)\b", raw) and not (
            "--score_only" in raw and re.search(r"--device(?:=|\s+)cpu\b", raw)
        ):
            if not protected and "pref_sdpo.gpu_submit" not in raw:
                issues.append(f"{file}:{line} GPU-02 unguarded experiment")
        if (
            ("pref_sdpo.train_online" in raw or "pref_sdpo.resident_engine" in raw)
            and "--resume" not in raw
            and not ("--method online_icl" in raw and "--reuse_profile_from" in raw)
        ):
            issues.append(f"{file}:{line} GPU-05 missing --resume")
        if "gpu_guard resume" in raw and "--submit" in raw:
            issues.append(f"{file}:{line} GPU-09 automatic resubmission")
    return issues


def scan(root):
    root = Path(root)
    issues = []
    for path in sorted(root.rglob("*")):
        file = path.relative_to(root)
        if file.parts[0] == "tests" or any(
            part in (".git", ".pytest_cache", "__pycache__", ".venv")
            for part in file.parts
        ):
            continue
        if (
            path.suffix not in (".sh", ".bash", ".sbatch", ".slurm", ".py")
            or not path.is_file()
        ):
            continue
        if file.as_posix() == "pref_sdpo/gpu_compliance.py":
            continue
        audit = audit_python if path.suffix == ".py" else audit_shell
        issues.extend(audit(file.as_posix(), path.read_text()))
    return issues


def assert_compliant():
    root = Path("Pref-SDPO")
    if not (root / "pref_sdpo/gpu_guard.py").is_file():
        raise RuntimeError("Run compliance from PLLM-TTA")
    issues = scan(root)
    for required in (*REQUIRED, "pref_sdpo/gpu_submit.py", "AGENTS.md", "../AGENTS.md"):
        if not (root / required).is_file():
            issues.append(f"{required} GPU-00 missing required project file")
    if issues:
        raise RuntimeError("GPU compliance failed\n" + "\n".join(issues))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        assert_compliant()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Pref-SDPO GPU compliance passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
