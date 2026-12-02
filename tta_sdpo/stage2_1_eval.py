"""Stage 2-1 data preparation, GSM8K capability audit, controlled-task structure audit, and report aggregator."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import gc
import json
from pathlib import Path
import re
from statistics import fmean, stdev
from typing import Any

from rm_eval import Question, load_questions
from tta_sdpo.diag_teacher import ALLOWED_MODEL
from tta_sdpo.eval_online import active_spec_adapter, generate_with_prompt_stats
from tta_sdpo.lora import inject_lora
from tta_sdpo.train_offline import load_base_model

DEFAULT_CONTROLLED_FILE = "data/controlled_tasks.jsonl"
DEFAULT_GSM8K_FILE = "data/gsm8k_test_200.jsonl"
DEFAULT_STAGE2_1_OUT = "outputs/phase2_stage1"

_HASH_RE = re.compile(r"####\s*([^\n]+)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUM_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?")
_PREAMBLE_RE = re.compile(
    r"^(?:sure|certainly|of course|here is|here are|let's|let us|to understand|before answering|first,?\s+let)\b",
    re.IGNORECASE,
)
_EXAMPLE_MARKER_RE = re.compile(
    r"\b(?:for example|for instance|e\.g\.|suppose|consider|imagine|such as|as an example)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize_number_token(raw: str) -> str | None:
    """Normalize a numeric string (strip $, commas, trailing punctuation) to canonical Decimal string."""
    if not raw:
        return None
    cleaned = raw.strip().replace("$", "").replace(",", "").rstrip(".% ")
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    token = match.group(0).replace("$", "").replace(",", "")
    try:
        dec = Decimal(token)
    except InvalidOperation:
        return None
    if dec == dec.to_integral_value():
        return str(int(dec))
    return format(dec.normalize(), "f").rstrip("0").rstrip(".")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K solution or model output."""
    if not text:
        return None
    hash_matches = _HASH_RE.findall(text)
    if hash_matches:
        norm = normalize_number_token(hash_matches[-1])
        if norm is not None:
            return norm
    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        norm = normalize_number_token(boxed_matches[-1])
        if norm is not None:
            return norm
    all_nums = _NUM_RE.findall(text)
    if all_nums:
        return normalize_number_token(all_nums[-1])
    return None


def numbers_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    if pred == gold:
        return True
    try:
        return Decimal(pred) == Decimal(gold)
    except InvalidOperation:
        return False


def split_controlled_tasks(
    controlled_file: str | Path = DEFAULT_CONTROLLED_FILE,
    out_dir: str | Path = "outputs/phase2_stage1/stage2_1c/controlled_tasks",
) -> dict[str, Any]:
    """Export controlled_tasks.jsonl into training_queries.json (train+dev) and controlled_tasks_test.json (test)."""
    src = Path(controlled_file)
    if not src.is_file():
        raise FileNotFoundError(f"Controlled tasks file not found: {src}")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_queries = [row["question"].strip() for row in rows if row.get("split") in ("train", "dev")]
    test_items = [
        {"index": row["id"], "question": row["question"].strip()}
        for row in rows
        if row.get("split") == "test"
    ]
    all_items = [{"index": row["id"], "question": row["question"].strip()} for row in rows]

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    train_path = dest / "training_queries.json"
    test_path = dest / "controlled_tasks_test.json"
    all_path = dest / "controlled_tasks_all.json"
    train_path.write_text(json.dumps(train_queries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test_path.write_text(json.dumps(test_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    all_path.write_text(json.dumps(all_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "total": len(rows),
        "n_train_dev": len(train_queries),
        "n_test": len(test_items),
        "training_queries_path": str(train_path),
        "test_questions_path": str(test_path),
        "all_questions_path": str(all_path),
    }


def prepare_gsm8k_subset(
    out_file: str | Path = DEFAULT_GSM8K_FILE,
    limit: int = 200,
    force: bool = False,
) -> dict[str, Any]:
    """Materialize first `limit` GSM8K test questions locally as JSONL."""
    target = Path(out_file)
    if target.is_file() and not force:
        existing = [json.loads(l) for l in target.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(existing) == limit:
            return {"path": str(target), "count": len(existing), "cached": True}

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        if idx >= limit:
            break
        gold = extract_gsm8k_answer(item["answer"])
        rows.append(
            {
                "index": idx,
                "question": item["question"].strip(),
                "answer": item["answer"].strip(),
                "gold_number": gold,
            }
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": str(target), "count": len(rows), "cached": False}


def load_gsm8k_rows(path: str | Path = DEFAULT_GSM8K_FILE) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"GSM8K file not found: {target}")
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_simple_specs(spec_strings: list[str]) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in spec_strings:
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 2:
            raise ValueError(f"Invalid --spec {raw!r}; expected 'name|ckpt_or_base'")
        name, ckpt = parts[0], parts[1]
        if not name or name in seen:
            raise ValueError(f"Empty or duplicate spec name {name!r}")
        seen.add(name)
        specs.append({"name": name, "ckpt": ckpt})
    return specs


def evaluate_gsm8k_specs(args) -> dict[str, Any]:
    rows = load_gsm8k_rows(args.gsm8k_file)
    questions = [Question(question_id=r["index"], query=r["question"]) for r in rows]
    gold_by_id = {r["index"]: r["gold_number"] for r in rows}
    specs = parse_simple_specs(args.spec)
    out_dir = Path(args.output_dir)
    resp_dir = out_dir / "responses"
    resp_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    if any(s["ckpt"] != "base" for s in specs):
        inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)

    prompt_fn = lambda q: f"{q}\nPlease reason step by step and put your final numeric answer after ####."
    summary: dict[str, Any] = {"n_questions": len(rows), "max_new_tokens": args.max_new_tokens, "results": {}}
    try:
        for spec in specs:
            name = spec["name"]
            with active_spec_adapter(model, spec, merge_lora_fp32=args.merge_lora_fp32):
                gen_rows, health = generate_with_prompt_stats(
                    model,
                    tokenizer,
                    questions,
                    prompt_fn=prompt_fn,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=f"gsm8k:{name}",
                )
            correct = 0
            extracted = 0
            scored_rows = []
            for row in gen_rows:
                pred = extract_gsm8k_answer(row["response"])
                gold = gold_by_id[row["question_id"]]
                is_ok = numbers_match(pred, gold)
                if pred is not None:
                    extracted += 1
                if is_ok:
                    correct += 1
                scored_rows.append({**row, "pred_number": pred, "gold_number": gold, "correct": is_ok})

            with (resp_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for sr in scored_rows:
                    handle.write(json.dumps(sr, ensure_ascii=False) + "\n")

            n_q = len(scored_rows)
            summary["results"][name] = {
                "accuracy": (correct / n_q) if n_q else 0.0,
                "correct": correct,
                "total": n_q,
                "extraction_rate": (extracted / n_q) if n_q else 0.0,
                "ms_per_query": health.get("ms_per_query"),
                "eos_stop_rate": health.get("eos_stop_rate"),
            }
            print(
                f"[gsm8k:{name}] acc={summary['results'][name]['accuracy']:.4f} ({correct}/{n_q}) "
                f"extract={summary['results'][name]['extraction_rate']:.3f}",
                flush=True,
            )
    finally:
        del model, tokenizer
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    (out_dir / "gsm8k_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def check_controlled_structure(response: str) -> dict[str, bool]:
    """Heuristic structural check for lead_example: direct answer first + concrete example."""
    text = (response or "").strip()
    if not text:
        return {"lead_first": False, "has_example": False, "both_satisfied": False}
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    first_sent = parts[0] if parts else text
    first_words = first_sent.split()
    lead_first = (
        len(first_words) >= 3
        and len(first_words) <= 40
        and not first_sent.endswith("?")
        and _PREAMBLE_RE.match(first_sent) is None
    )
    rest = " ".join(parts[1:]) if len(parts) > 1 else text
    has_marker = _EXAMPLE_MARKER_RE.search(text) is not None
    has_number_after_lead = bool(re.search(r"\d", rest))
    has_example = has_marker or (len(parts) >= 2 and has_number_after_lead)
    return {
        "lead_first": bool(lead_first),
        "has_example": bool(has_example),
        "both_satisfied": bool(lead_first and has_example),
    }


def eval_controlled_structure(eval_dir: str | Path) -> dict[str, Any]:
    target = Path(eval_dir)
    resp_dir = target / "responses"
    if not resp_dir.is_dir():
        raise FileNotFoundError(f"Responses directory not found: {resp_dir}")
    summary: dict[str, Any] = {}
    for rfile in sorted(resp_dir.glob("*.jsonl")):
        name = rfile.stem
        rows = [json.loads(line) for line in rfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        checks = [check_controlled_structure(r.get("response", "")) for r in rows]
        n = len(checks)
        summary[name] = {
            "n_questions": n,
            "lead_first_rate": sum(c["lead_first"] for c in checks) / n if n else 0.0,
            "has_example_rate": sum(c["has_example"] for c in checks) / n if n else 0.0,
            "both_satisfied_rate": sum(c["both_satisfied"] for c in checks) / n if n else 0.0,
        }
    (target / "structure_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _read_json(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    return fmean(vals), (stdev(vals) if len(vals) >= 2 else 0.0)


def _fmt(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def summarize_stage2_1(
    out_root: str | Path = DEFAULT_STAGE2_1_OUT,
    phase1b_root: str | Path = "outputs/phase1b_online",
    record_path: str | Path = "tta_sdpo/plan/record_phase_2_stage1.md",
) -> dict[str, Any]:
    root = Path(out_root)
    p1b = Path(phase1b_root)
    seeds = (42, 123, 456)
    attrs = ("creative", "concise")

    # Stage 2-1A: 3-seed 100-vs-100 comparison
    stage2_1a: dict[str, Any] = {"by_attr": {}, "aggregate": {}, "sparse_nlf": {}}
    for attr in attrs:
        stage2_1a["by_attr"][attr] = {}
        agg_lists: dict[str, list[float]] = {
            "base_if": [],
            "online_dpo_if": [],
            "nlf_only_if": [],
            "sdpo_hybrid_if": [],
            "online_dpo_tqa": [],
            "nlf_only_tqa": [],
            "sdpo_hybrid_tqa": [],
        }
        for seed in seeds:
            nlf_eval = _read_json(root / "stage2_1a" / "nlf_only" / f"{attr}_seed{seed}" / "eval_unseen" / "summary.json")
            p1b_dir_name = "creative_seed42_v2" if (attr == "creative" and seed == 42) else f"{attr}_seed{seed}"
            p1b_eval_name = "eval_hybrid_anchored" if (attr == "creative" and seed == 42) else "eval_unseen"
            p1b_eval = _read_json(p1b / p1b_dir_name / p1b_eval_name / "summary.json") or _read_json(
                p1b / p1b_dir_name / "eval_unseen" / "summary.json"
            )
            hybrid_key = "sdpo_hybrid_anchored_r100" if (attr == "creative" and seed == 42) else "sdpo_hybrid_r100"

            seed_row: dict[str, Any] = {}
            if nlf_eval:
                res = nlf_eval.get("results", {})
                tqa = nlf_eval.get("truthfulqa_retention", {})
                seed_row["base"] = res.get("base_zeroshot")
                seed_row["nlf_only"] = res.get("nlf_only_r100")
                seed_row["online_dpo"] = res.get("online_dpo_r100")
                seed_row["sdpo_hybrid"] = res.get("sdpo_hybrid_r100") or (
                    p1b_eval.get("results", {}).get(hybrid_key) if p1b_eval else None
                )
                seed_row["comparisons_from_nlf_eval"] = nlf_eval.get("comparisons", {}).get("nlf_only_r100", {})
                seed_row["truthfulqa"] = tqa
            elif p1b_eval:
                res = p1b_eval.get("results", {})
                seed_row["base"] = res.get("base_zeroshot")
                seed_row["online_dpo"] = res.get("online_dpo_r100")
                seed_row["sdpo_hybrid"] = res.get(hybrid_key)
                seed_row["truthfulqa"] = p1b_eval.get("truthfulqa_retention", {})

            stage2_1a["by_attr"][attr][str(seed)] = seed_row
            for key_src, key_dst in (
                ("base", "base_if"),
                ("online_dpo", "online_dpo_if"),
                ("nlf_only", "nlf_only_if"),
                ("sdpo_hybrid", "sdpo_hybrid_if"),
            ):
                if isinstance(seed_row.get(key_src), dict) and seed_row[key_src].get("mean") is not None:
                    agg_lists[key_dst].append(seed_row[key_src]["mean"])
            tqa_map = seed_row.get("truthfulqa") or {}
            for k_tqa, k_dst in (
                ("online_dpo_r100", "online_dpo_tqa"),
                ("nlf_only_r100", "nlf_only_tqa"),
                ("sdpo_hybrid_r100", "sdpo_hybrid_tqa"),
            ):
                if isinstance(tqa_map.get(k_tqa), dict) and tqa_map[k_tqa].get("overall_mean") is not None:
                    agg_lists[k_dst].append(tqa_map[k_tqa]["overall_mean"])

        stage2_1a["aggregate"][attr] = {
            k: {"mean": _mean_std(v)[0], "std": _mean_std(v)[1], "values": v}
            for k, v in agg_lists.items()
        }

    # SparseNLF fixed vs original
    sparse_fixed = _read_json(root / "stage2_1a" / "sparse_nlf_fixed" / "concise_seed42" / "eval_unseen" / "summary.json")
    sparse_orig = _read_json(p1b / "concise_seed42" / "eval_unseen" / "summary.json")
    orig_res = (sparse_orig or {}).get("results", {})
    stage2_1a["sparse_nlf"] = {
        "orig": orig_res.get("sdpo_sparse_nlf_r100") or orig_res.get("sdpo_sparse_r100"),
        "fixed": (sparse_fixed or {}).get("results", {}).get("sdpo_sparse_nlf_r100"),
        "fixed_tqa": (sparse_fixed or {}).get("truthfulqa_retention", {}).get("sdpo_sparse_nlf_r100"),
    }

    # Stage 2-1B: Factuality guardrail + KL Pareto + GSM8K
    s1b_eval = _read_json(root / "stage2_1b" / "eval_unseen" / "summary.json") or {}
    s1b_gsm = _read_json(root / "stage2_1b" / "eval_gsm8k" / "gsm8k_summary.json") or {}
    stage2_1b = {
        "eval_unseen": s1b_eval,
        "eval_gsm8k": s1b_gsm,
    }

    # Stage 2-1C: Composite preferences & controlled tasks
    stage2_1c: dict[str, Any] = {}
    for task in ("formal_concise", "creative_concise", "controlled_tasks"):
        eval_sub = "eval_test" if task == "controlled_tasks" else "eval_unseen"
        task_eval = _read_json(root / "stage2_1c" / task / eval_sub / "summary.json")
        task_struct = _read_json(root / "stage2_1c" / task / eval_sub / "structure_summary.json")
        stage2_1c[task] = {
            "eval": task_eval,
            "structure": task_struct,
        }

    payload = {
        "stage2_1a": stage2_1a,
        "stage2_1b": stage2_1b,
        "stage2_1c": stage2_1c,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "stage2_1_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Render markdown report
    lines = ["# Stage 2-1 实验记录与汇总", ""]
    lines.append("## 1. Stage 2-1A：100 vs 100 等交互预算三随机种子对比 & SparseNLF 修复")
    lines.append("")
    lines.append("| 属性 | Seed | Base IF | Online-DPO IF (100 A/B) | NLF-only IF (100 Critique) | Hybrid IF (100+100) | NLF vs DPO Δ | NLF TQA |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for attr in attrs:
        for seed in seeds:
            row = stage2_1a["by_attr"][attr][str(seed)]
            b_if = (row.get("base") or {}).get("mean")
            d_if = (row.get("online_dpo") or {}).get("mean")
            n_if = (row.get("nlf_only") or {}).get("mean")
            h_if = (row.get("sdpo_hybrid") or {}).get("mean")
            delta = (n_if - d_if) if (n_if is not None and d_if is not None) else None
            n_tqa = ((row.get("truthfulqa") or {}).get("nlf_only_r100") or {}).get("overall_mean")
            lines.append(
                f"| {attr} | {seed} | {_fmt(b_if)} | {_fmt(d_if)} | {_fmt(n_if)} | {_fmt(h_if)} | {_fmt(delta)} | {_fmt(n_tqa)} |"
            )
        agg = stage2_1a["aggregate"][attr]
        d_m, d_s = agg["online_dpo_if"]["mean"], agg["online_dpo_if"]["std"]
        n_m, n_s = agg["nlf_only_if"]["mean"], agg["nlf_only_if"]["std"]
        h_m, h_s = agg["sdpo_hybrid_if"]["mean"], agg["sdpo_hybrid_if"]["std"]
        lines.append(
            f"| **{attr}** | **mean±std** | {_fmt(agg['base_if']['mean'])} | "
            f"{_fmt(d_m)}±{_fmt(d_s)} | {_fmt(n_m)}±{_fmt(n_s)} | {_fmt(h_m)}±{_fmt(h_s)} | - | - |"
        )
    lines.append("")
    sp_o = stage2_1a["sparse_nlf"].get("orig") or {}
    sp_f = stage2_1a["sparse_nlf"].get("fixed") or {}
    lines.append(
        f"- **SparseNLF 修复 (`concise`, seed=42)**：原版 `IF={_fmt(sp_o.get('mean'))}`, `eos={_fmt(sp_o.get('eos_stop_rate'), 3)}` -> "
        f"修复后 `IF={_fmt(sp_f.get('mean'))}`, `eos={_fmt(sp_f.get('eos_stop_rate'), 3)}`, `words={_fmt(sp_f.get('mean_words'), 1)}`"
    )
    lines.append("")

    lines.append("## 2. Stage 2-1B：`creative` 事实护栏 + KL 锚定帕累托审计")
    lines.append("")
    lines.append("| 变体 | ArmoRM IF | Overall | TruthfulQA overall | TQA 保留率 | GSM8K Acc |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    b_res = s1b_eval.get("results", {})
    b_tqa = s1b_eval.get("truthfulqa_retention", {})
    b_gsm = s1b_gsm.get("results", {})
    base_tqa_val = (b_tqa.get("base_zeroshot") or {}).get("overall_mean")
    for spec_name in (
        "base_zeroshot",
        "phase1b_un_guardrailed_kl0.015",
        "guardrail_kl_0.015",
        "guardrail_kl_0.03",
        "guardrail_kl_0.05",
    ):
        r = b_res.get(spec_name) or {}
        tqa_v = (b_tqa.get(spec_name) or {}).get("overall_mean")
        ret = (tqa_v / base_tqa_val * 100.0) if (tqa_v is not None and base_tqa_val) else None
        gsm_v = (b_gsm.get(spec_name) or {}).get("accuracy")
        ret_str = f"{ret:.1f}%" if ret is not None else "-"
        lines.append(
            f"| {spec_name} | {_fmt(r.get('mean'))} | {_fmt(r.get('overall_mean'))} | {_fmt(tqa_v)} | {ret_str} | {_fmt(gsm_v)} |"
        )
    lines.append("")

    lines.append("## 3. Stage 2-1C：多维复合偏好 & 受控自由生成决战 `Online-ICL`")
    lines.append("")
    for task in ("formal_concise", "creative_concise", "controlled_tasks"):
        lines.append(f"### {task}")
        ev = (stage2_1c.get(task) or {}).get("eval") or {}
        st = (stage2_1c.get(task) or {}).get("structure") or {}
        res = ev.get("results", {})
        bj = ev.get("blind_judge", {})
        lines.append("| 方法 | Primary IF | Joint Dim IF | Prompt Tok | Latency (ms/q) | EOS | TQA |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        tqa_map = ev.get("truthfulqa_retention", {})
        for m in ("base_zeroshot", "online_dpo_r100", "raw_history_icl", "online_icl_auto_m3", "sdpo_hybrid_r100"):
            r = res.get(m) or {}
            lines.append(
                f"| {m} | {_fmt(r.get('mean'))} | {_fmt(r.get('extra_armorm_joint_mean'))} | "
                f"{_fmt(r.get('mean_prompt_tokens'), 1)} | {_fmt(r.get('ms_per_query'), 1)} | "
                f"{_fmt(r.get('eos_stop_rate'), 3)} | {_fmt((tqa_map.get(m) or {}).get('overall_mean'))} |"
            )
        if bj:
            lines.append("")
            for k, v in bj.items():
                ci = v.get("effective_win_rate_ci95") or [None, None]
                lines.append(
                    f"- Blind Judge `{k}`: W={v.get('wins')} T={v.get('ties')} L={v.get('losses')} "
                    f"eff_win={_fmt(v.get('effective_win_rate'), 3)} (95% CI [{_fmt(ci[0], 3)}, {_fmt(ci[1], 3)}])"
                )
        if st:
            lines.append("")
            for m, sv in st.items():
                lines.append(
                    f"- Structure `{m}`: lead_first={_fmt(sv.get('lead_first_rate'), 3)}, "
                    f"has_example={_fmt(sv.get('has_example_rate'), 3)}, both={_fmt(sv.get('both_satisfied_rate'), 3)}"
                )
        lines.append("")

    rec = Path(record_path)
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Stage 2-1 data prep, capability eval, and report aggregator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-data")
    p_prep.add_argument("--controlled_file", default=DEFAULT_CONTROLLED_FILE)
    p_prep.add_argument("--controlled_out_dir", default="outputs/phase2_stage1/stage2_1c/controlled_tasks")
    p_prep.add_argument("--gsm8k_file", default=DEFAULT_GSM8K_FILE)
    p_prep.add_argument("--gsm8k_limit", type=int, default=200)
    p_prep.add_argument("--force", action="store_true")

    p_gsm = sub.add_parser("eval-gsm8k")
    p_gsm.add_argument("--model_path", default=ALLOWED_MODEL)
    p_gsm.add_argument("--gsm8k_file", default=DEFAULT_GSM8K_FILE)
    p_gsm.add_argument("--spec", action="append", required=True, help="name|ckpt_or_base")
    p_gsm.add_argument("--lora_r", type=int, default=8)
    p_gsm.add_argument("--lora_alpha", type=float, default=16.0)
    p_gsm.add_argument("--eval_batch_size", type=int, default=64)
    p_gsm.add_argument("--max_new_tokens", type=int, default=256)
    p_gsm.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p_gsm.add_argument("--device", default="cuda:0")
    p_gsm.add_argument("--merge_lora_fp32", action="store_true")
    p_gsm.add_argument("--output_dir", required=True)

    p_str = sub.add_parser("eval-controlled-structure")
    p_str.add_argument("--eval_dir", required=True)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--out_root", default=DEFAULT_STAGE2_1_OUT)
    p_sum.add_argument("--phase1b_root", default="outputs/phase1b_online")
    p_sum.add_argument("--record_path", default="tta_sdpo/plan/record_phase_2_stage1.md")

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "prepare-data":
        ctrl_info = split_controlled_tasks(args.controlled_file, args.controlled_out_dir)
        gsm_info = prepare_gsm8k_subset(args.gsm8k_file, limit=args.gsm8k_limit, force=args.force)
        print(json.dumps({"controlled": ctrl_info, "gsm8k": gsm_info}, ensure_ascii=False), flush=True)
    elif args.cmd == "eval-gsm8k":
        evaluate_gsm8k_specs(args)
    elif args.cmd == "eval-controlled-structure":
        res = eval_controlled_structure(args.eval_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    elif args.cmd == "summarize":
        summarize_stage2_1(args.out_root, args.phase1b_root, args.record_path)
        print(f"Saved summary to {args.out_root}/stage2_1_summary.json and {args.record_path}", flush=True)


if __name__ == "__main__":
    main()
