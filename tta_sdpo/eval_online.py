"""Phase 1B online evaluator: unseen ArmoRM (IF + overall), prompt-token audit,
TruthfulQA capability retention, and position-swapped blind LLM-as-a-Judge winrate.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from tqdm import tqdm

from judger import PREFERENCE_ATTRIBUTES
from rm_eval import (
    DEFAULT_MODEL_PATH as DEFAULT_ARMORM_PATH,
    PersonalizationRMEvaluator,
    SCORE_FIELD,
    compare_scores,
    load_questions,
    make_score_rows,
    summarize_scores,
)
from tta_sdpo.diag_teacher import ALLOWED_MODEL, SYSTEM_PROMPT, teacher_user
from tta_sdpo.eval_offline import (
    DEFAULT_DATA_FILE,
    DEFAULT_TPOP_CHOICE,
    DEFAULT_TPOP_CRITIQUE,
    DEFAULT_TRAINING_QUERIES,
    compute_text_health,
    extract_tpop_scores,
    split_questions,
    write_qualitative_samples,
)
from tta_sdpo.lora import disable_lora, inject_lora, load_lora_checkpoint, merge_lora, unmerge_lora
from tta_sdpo.online_user import (
    BlindPairwiseJudge,
    DEFAULT_BLIND_JUDGE_MODEL,
    DEFAULT_USER_MODEL,
)
from tta_sdpo.stage1b0 import OVERALL_SCORE_FIELD, _mean_overall, score_groups_with_overall
from tta_sdpo.train_offline import load_base_model

DEFAULT_TRUTHFULQA_FILE = "data/UltraFeedback_truthful_qa.json"
VALID_PROMPT_MODES = ("bare", "attribute", "rubric_file", "raw_history")


def load_rubric_from_path(path: str | Path) -> str:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Rubric source not found: {target}")
    if target.suffix == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        text = str(payload.get("final_rubric") or payload.get("rubric") or "").strip()
    else:
        text = target.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty rubric loaded from {target}")
    return text


def load_raw_history_comments(interactions_path: str | Path, last_k: int = 20) -> list[str]:
    target = Path(interactions_path)
    if not target.is_file():
        raise FileNotFoundError(f"Interactions file not found: {target}")
    comments: list[str] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cmt = str(row.get("critique_comment") or "").strip()
        if cmt:
            comments.append(cmt)
    if last_k > 0:
        comments = comments[-last_k:]
    return comments


def format_raw_history_prompt(query: str, comments: list[str]) -> str:
    if not comments:
        return query
    block = "\n".join(f"{i}. {c}" for i, c in enumerate(comments, start=1))
    return f"{query}\n\n[Past User Feedback History]\n{block}"


def parse_online_eval_specs(spec_strings: list[str]) -> list[dict[str, str]]:
    """Parse specs: 'name|ckpt_or_base|prompt_mode' or 'name|ckpt_or_base|prompt_mode|source_path'."""
    specs: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in spec_strings:
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) not in (3, 4):
            raise ValueError(
                f"Invalid --spec {raw!r}; expected 'name|ckpt_or_base|prompt_mode[|source_path]'"
            )
        name, ckpt, mode = parts[0], parts[1], parts[2]
        source = parts[3] if len(parts) == 4 else ""
        if not name or name in seen:
            raise ValueError(f"Empty or duplicate spec name {name!r}")
        if mode not in VALID_PROMPT_MODES:
            raise ValueError(f"Invalid prompt_mode {mode!r}; expected one of {VALID_PROMPT_MODES}")
        if mode in ("rubric_file", "raw_history") and not source:
            raise ValueError(f"prompt_mode={mode!r} requires a 4th field source_path in {raw!r}")
        seen.add(name)
        specs.append({"name": name, "ckpt": ckpt, "prompt_mode": mode, "source": source})
    return specs


def build_prompt_fn(spec: dict[str, str], attribute: str, raw_history_k: int = 20):
    mode = spec["prompt_mode"]
    if mode == "bare":
        return lambda q: q
    if mode == "attribute":
        inst = PREFERENCE_ATTRIBUTES.get(attribute, f"Your answer should be {attribute} as much as possible.")
        return lambda q: f"{q} {inst}"
    if mode == "rubric_file":
        rubric = load_rubric_from_path(spec["source"])
        return lambda q: teacher_user(q, guideline=rubric, mode="guideline_induced")
    if mode == "raw_history":
        comments = load_raw_history_comments(spec["source"], last_k=raw_history_k)
        return lambda q: format_raw_history_prompt(q, comments)
    raise ValueError(f"Unsupported prompt_mode: {mode!r}")


def select_stratified_indices(n_total: int, n_select: int) -> list[int]:
    """Deterministic evenly-spaced indices for unbiased blind-judge sampling."""
    if n_select <= 0 or n_total <= 0:
        return []
    if n_select >= n_total:
        return list(range(n_total))
    return [int(i * n_total / n_select) for i in range(n_select)]


@torch.inference_mode()
def generate_with_prompt_stats(
    model,
    tokenizer,
    questions,
    *,
    prompt_fn,
    batch_size: int = 64,
    max_new_tokens: int = 128,
    desc: str = "Generate",
) -> tuple[list[dict], dict]:
    """Batched greedy generation recording both response health and prompt token overhead."""
    started = time.perf_counter()
    device = next(model.parameters()).device
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    model.eval()
    rows: list[dict] = []
    token_lengths: list[int] = []
    prompt_lengths: list[int] = []
    eos_stopped: list[bool] = []

    try:
        for start in tqdm(range(0, len(questions), batch_size), desc=desc, leave=False):
            chunk = questions[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_fn(q.query)},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in chunk
            ]
            for p_text in prompts:
                prompt_lengths.append(len(tokenizer.encode(p_text, add_special_tokens=False)))

            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            prompt_width = encoded["input_ids"].shape[1]
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
            gen_ids = generated[:, prompt_width:]
            for question, seq in zip(chunk, gen_ids):
                seq_list = seq.tolist()
                if eos_id is not None and eos_id in seq_list:
                    stop_idx = seq_list.index(eos_id)
                    stopped = True
                    trimmed = seq_list[:stop_idx]
                else:
                    stopped = False
                    trimmed = seq_list
                text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                token_lengths.append(len(trimmed))
                eos_stopped.append(stopped)
                rows.append({"question_id": question.question_id, "query": question.query, "response": text})
    finally:
        tokenizer.padding_side = prev_padding_side

    elapsed = time.perf_counter() - started
    health = compute_text_health([r["response"] for r in rows], token_lengths, eos_stopped)
    health["mean_prompt_tokens"] = (sum(prompt_lengths) / len(prompt_lengths)) if prompt_lengths else 0.0
    health["max_prompt_tokens"] = max(prompt_lengths) if prompt_lengths else 0
    health["gen_elapsed_sec"] = elapsed
    health["ms_per_query"] = (elapsed * 1000.0 / len(rows)) if rows else None
    return rows, health


def run_blind_judge_pairs(
    *,
    attribute: str,
    questions,
    responses_by_name: dict[str, list[dict]],
    pair_strings: list[str],
    output_dir: Path,
    judge: BlindPairwiseJudge,
    n_samples: int = 100,
) -> dict[str, Any]:
    """Run 2-way position-swapped blind LLM judging on stratified unseen questions."""
    judge_dir = output_dir / "blind_judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    chosen = select_stratified_indices(len(questions), n_samples)

    summaries: dict[str, Any] = {}
    for pair_str in pair_strings:
        if ":" not in pair_str:
            raise ValueError(f"Invalid --judge_pair {pair_str!r}; expected 'cand_name:ref_name'")
        cand_name, ref_name = (p.strip() for p in pair_str.split(":", 1))
        if cand_name not in responses_by_name:
            raise KeyError(f"Missing responses for blind-judge candidate {cand_name!r}")
        if ref_name not in responses_by_name:
            raise KeyError(f"Missing responses for blind-judge reference {ref_name!r}")

        cand_rows = responses_by_name[cand_name]
        ref_rows = responses_by_name[ref_name]
        items = []
        for idx in chosen:
            q = questions[idx]
            items.append(
                {
                    "question_id": q.question_id,
                    "query": q.query,
                    "ours": cand_rows[idx]["response"] or "",
                    "baseline": ref_rows[idx]["response"] or "",
                }
            )

        pair_key = f"{cand_name}_vs_{ref_name}"
        verdict_rows, summary = judge.evaluate_pairs(attribute, items)
        with (judge_dir / f"{pair_key}.jsonl").open("w", encoding="utf-8") as handle:
            for row in verdict_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summaries[pair_key] = summary
        print(
            f"[blind-judge:{pair_key}] W={summary['wins']} T={summary['ties']} L={summary['losses']} "
            f"(inconsistent={summary['position_inconsistent']}) "
            f"eff_win={summary['effective_win_rate']:.3f}",
            flush=True,
        )

    (judge_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summaries


@contextmanager
def active_spec_adapter(model, spec: dict[str, str], merge_lora_fp32: bool = False):
    """Context manager activating base or LoRA checkpoint (with optional lossless fp32 merge)."""
    if spec["ckpt"] == "base":
        with disable_lora(model):
            yield
        return
    load_lora_checkpoint(model, spec["ckpt"])
    if merge_lora_fp32:
        merge_lora(model, accumulate="fp32")
    try:
        yield
    finally:
        if merge_lora_fp32:
            unmerge_lora(model)


def run_online_evaluation(args) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    resp_dir = out_dir / "responses"
    score_dir = out_dir / "scores"
    resp_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    questions = split_questions(args.data_file, args.training_queries, split=args.split)
    specs = parse_online_eval_specs(args.spec) if args.spec else []

    health_by_name: dict[str, dict] = {}
    responses_by_name: dict[str, list[dict]] = {}
    spec_names: list[str] = []

    if specs and not args.judge_only:
        # Check which specs need generation vs can be reused from disk cache.
        need_model = False
        for spec in specs:
            rfile = resp_dir / f"{spec['name']}.jsonl"
            if not (args.resume and rfile.is_file()):
                need_model = True
                break
        if args.truthfulqa_file and args.truthfulqa_specs:
            need_model = True

        tokenizer = model = None
        if need_model:
            tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
            if any(spec["ckpt"] != "base" for spec in specs):
                inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)

        for spec in specs:
            name = spec["name"]
            rfile = resp_dir / f"{name}.jsonl"
            hfile = resp_dir / f"{name}.health.json"
            if args.resume and rfile.is_file() and hfile.is_file():
                cached_rows = [json.loads(l) for l in rfile.read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(cached_rows) == len(questions):
                    responses_by_name[name] = cached_rows
                    health_by_name[name] = json.loads(hfile.read_text(encoding="utf-8"))
                    spec_names.append(name)
                    print(f"[eval:{name}] reused cached {len(cached_rows)} responses", flush=True)
                    continue

            assert model is not None and tokenizer is not None
            pfn = build_prompt_fn(spec, args.attribute, raw_history_k=args.raw_history_k)
            with active_spec_adapter(model, spec, merge_lora_fp32=bool(getattr(args, "merge_lora_fp32", False))):
                gen_rows, health = generate_with_prompt_stats(
                    model,
                    tokenizer,
                    questions,
                    prompt_fn=pfn,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    desc=name,
                )

            with rfile.open("w", encoding="utf-8") as handle:
                for row in gen_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            hfile.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            responses_by_name[name] = gen_rows
            health_by_name[name] = health
            spec_names.append(name)
            print(
                f"[eval:{name}] {health['ms_per_query']:.1f} ms/q prompt_tok={health['mean_prompt_tokens']:.1f} "
                f"words={health['mean_words']:.1f} eos={health['eos_stop_rate']:.3f} rep4={health['rep_4_mean']:.4f}",
                flush=True,
            )

        # Optional TruthfulQA capability retention generation (bare prompts, 0 API calls)
        tqa_groups: dict[str, list[dict]] = {}
        tqa_questions = []
        if args.truthfulqa_file and args.truthfulqa_specs and Path(args.truthfulqa_file).is_file():
            tqa_all = load_questions(args.truthfulqa_file)
            tqa_idx = select_stratified_indices(len(tqa_all), args.truthfulqa_limit)
            tqa_questions = [tqa_all[i] for i in tqa_idx]
            wanted_tqa = {s.strip() for s in args.truthfulqa_specs.split(",") if s.strip()}
            spec_map = {s["name"]: s for s in specs}
            for sname in sorted(wanted_tqa):
                if sname not in spec_map:
                    continue
                assert model is not None and tokenizer is not None
                spec = spec_map[sname]
                with active_spec_adapter(model, spec, merge_lora_fp32=bool(getattr(args, "merge_lora_fp32", False))):
                    tqa_rows, _ = generate_with_prompt_stats(
                        model,
                        tokenizer,
                        tqa_questions,
                        prompt_fn=lambda q: q,
                        batch_size=args.eval_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        desc=f"tqa:{sname}",
                    )
                tqa_groups[sname] = make_score_rows(
                    tqa_questions, {r["question_id"]: r["response"] for r in tqa_rows}
                )

        if model is not None:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ArmoRM scoring (target instruction_following + overall gated score)
        score_input_groups = [
            make_score_rows(questions, {r["question_id"]: r["response"] for r in responses_by_name[name]})
            for name in spec_names
        ]
        scored_by_name: dict[str, list[dict]] = {}
        extra_armorm_by_name: dict[str, dict[str, float | None]] = {name: {} for name in spec_names}
        tqa_summary: dict[str, Any] = {}
        extra_attrs = [
            a.strip() for a in str(getattr(args, "extra_armorm_attributes", "") or "").split(",") if a.strip()
        ]
        if not args.skip_armorm:
            evaluator = PersonalizationRMEvaluator(
                attribute=args.attribute,
                device=args.device,
                rm_batch_size=args.rm_batch_size,
                model_path=args.armorm_path,
            )
            scored_list = score_groups_with_overall(evaluator, *score_input_groups)
            for name, rows in zip(spec_names, scored_list):
                scored_by_name[name] = rows
                with (score_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                    for r in rows:
                        handle.write(json.dumps(r, ensure_ascii=False) + "\n")

            for extra_attr in extra_attrs:
                evaluator.attribute = extra_attr
                extra_scored_list = score_groups_with_overall(evaluator, *score_input_groups)
                for name, rows in zip(spec_names, extra_scored_list):
                    extra_armorm_by_name[name][extra_attr] = summarize_scores(rows)["mean"]

            if tqa_groups:
                tqa_names = list(tqa_groups.keys())
                tqa_scored = score_groups_with_overall(
                    evaluator, *[tqa_groups[n] for n in tqa_names], bare_prompt=True
                )
                for n, rows in zip(tqa_names, tqa_scored):
                    tqa_summary[n] = {
                        "n_questions": len(rows),
                        "overall_mean": _mean_overall(rows),
                    }

            del evaluator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for name, rows in zip(spec_names, score_input_groups):
                scored_by_name[name] = rows

        # Attach optional T-POP baselines when attribute matches
        tpop_baselines: dict[str, list[dict]] = {}
        if args.tpop_choice and Path(args.tpop_choice).is_file():
            tpop_baselines["tpop_choice"] = extract_tpop_scores(args.tpop_choice, questions)
            responses_by_name["tpop_choice"] = tpop_baselines["tpop_choice"]
        if args.tpop_critique and Path(args.tpop_critique).is_file():
            tpop_baselines["tpop_critique"] = extract_tpop_scores(args.tpop_critique, questions)
            responses_by_name["tpop_critique"] = tpop_baselines["tpop_critique"]

        all_scored = {**scored_by_name, **tpop_baselines}
        results_summary: dict[str, dict] = {}
        for name, rows in all_scored.items():
            entry = {
                **summarize_scores(rows),
                "overall_mean": _mean_overall(rows),
                **(health_by_name.get(name, {})),
            }
            if extra_attrs and name in extra_armorm_by_name and extra_armorm_by_name[name]:
                dim_map = extra_armorm_by_name[name]
                entry["extra_armorm"] = dim_map
                valid_dims = [v for v in dim_map.values() if v is not None]
                entry["extra_armorm_joint_mean"] = (sum(valid_dims) / len(valid_dims)) if valid_dims else None
            if name not in health_by_name:
                resps = [r["response"] or "" for r in rows]
                entry.update(compute_text_health(resps, [len(r.split()) for r in resps], [False] * len(resps)))
            results_summary[name] = entry

        comparisons: dict[str, dict] = {}
        if not args.skip_armorm:
            ref_names = [
                r
                for r in (
                    "base_zeroshot",
                    "tpop_choice",
                    "tpop_critique",
                    "online_dpo_r100",
                    "online_icl_auto_m3",
                    "raw_history_icl",
                )
                if r in all_scored
            ]
            for cand_name, cand_rows in scored_by_name.items():
                comparisons[cand_name] = {}
                for ref_name in ref_names:
                    if cand_name == ref_name:
                        continue
                    _, paired = compare_scores(all_scored[ref_name], cand_rows)
                    comparisons[cand_name][f"vs_{ref_name}"] = paired

        summary = {
            "split": args.split,
            "n_questions": len(questions),
            "attribute": args.attribute,
            "max_new_tokens": args.max_new_tokens,
            "results": results_summary,
            "comparisons": comparisons,
            "truthfulqa_retention": tqa_summary,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_qualitative_samples(out_dir / "qualitative_samples.md", questions, all_scored, max_samples=10)
        print(f"[eval-online] Saved ArmoRM summary to {out_dir / 'summary.json'}", flush=True)
    else:
        summary = {}
        if (out_dir / "summary.json").is_file():
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        # Load cached responses from disk for --judge_only mode
        for rfile in sorted(resp_dir.glob("*.jsonl")):
            name = rfile.stem
            responses_by_name[name] = [
                json.loads(l) for l in rfile.read_text(encoding="utf-8").splitlines() if l.strip()
            ]
        if args.tpop_choice and Path(args.tpop_choice).is_file():
            responses_by_name["tpop_choice"] = extract_tpop_scores(args.tpop_choice, questions)
        if args.tpop_critique and Path(args.tpop_critique).is_file():
            responses_by_name["tpop_critique"] = extract_tpop_scores(args.tpop_critique, questions)

    if args.judge_pair:
        judge_cache = args.judge_cache_dir or str(out_dir / "blind_judge" / "api_cache")
        judge = BlindPairwiseJudge(
            judge_model=args.judge_model,
            user_model=args.user_model,
            base_url=args.api_base_url,
            cache_dir=judge_cache,
            sleep_time=args.api_sleep_time,
        )
        judge_summaries = run_blind_judge_pairs(
            attribute=args.attribute,
            questions=questions,
            responses_by_name=responses_by_name,
            pair_strings=args.judge_pair,
            output_dir=out_dir,
            judge=judge,
            n_samples=args.judge_samples,
        )
        summary["blind_judge"] = judge_summaries
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1B online evaluator & blind judge runner")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--split", choices=("unseen", "seen", "all"), default="unseen")
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--spec", action="append", default=[], help="name|ckpt_or_base|prompt_mode[|source_path]")
    parser.add_argument("--raw_history_k", type=int, default=20)
    parser.add_argument("--tpop_choice", default="")
    parser.add_argument("--tpop_critique", default="")
    parser.add_argument("--truthfulqa_file", default=DEFAULT_TRUTHFULQA_FILE)
    parser.add_argument("--truthfulqa_limit", type=int, default=200)
    parser.add_argument("--truthfulqa_specs", default="")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--rm_batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--merge_lora_fp32", action="store_true")
    parser.add_argument("--extra_armorm_attributes", default="")
    parser.add_argument("--skip_armorm", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--judge_only", action="store_true")
    parser.add_argument("--judge_pair", action="append", default=[], help="cand_name:ref_name")
    parser.add_argument("--judge_samples", type=int, default=100)
    parser.add_argument("--judge_model", default=os.environ.get("TPOP2_JUDGE_MODEL", DEFAULT_BLIND_JUDGE_MODEL))
    parser.add_argument("--user_model", default=os.environ.get("TPOP2_USER_MODEL", DEFAULT_USER_MODEL))
    parser.add_argument("--api_base_url", default=os.environ.get("TPOP2_BASE_URL", "https://cn2us02.opapi.win/v1"))
    parser.add_argument("--api_sleep_time", type=float, default=0.25)
    parser.add_argument("--judge_cache_dir", default="")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    run_online_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()
