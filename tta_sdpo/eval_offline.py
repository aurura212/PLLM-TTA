"""Phase 1A evaluator: batched greedy generation, ArmoRM scoring, T-POP extraction, and anti-collapse stats."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import time
from pathlib import Path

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
from tta_sdpo.diag_teacher import ALLOWED_MODEL, GUIDELINE_INDUCED, SYSTEM_PROMPT, teacher_user
from tta_sdpo.lora import disable_lora, inject_lora, load_lora_checkpoint
from tta_sdpo.train_offline import load_base_model

DEFAULT_DATA_FILE = "data/personal_preference_eval_preference_data.json"
DEFAULT_TRAINING_QUERIES = "outputs/tpop-increment/20261127_162707/assistant-critique/training_queries.json"
DEFAULT_TPOP_CHOICE = "outputs/tpop-increment/20261127_162707/choice/scores.jsonl"
DEFAULT_TPOP_CRITIQUE = "outputs/tpop-increment/20261127_162707/assistant-critique/scores.jsonl"


def split_questions(data_file: str | Path, training_queries_file: str | Path, split: str = "unseen"):
    """Split all 548 questions into strict 100 seen and 448 unseen subsets."""
    questions = load_questions(data_file)
    train_queries = json.loads(Path(training_queries_file).read_text(encoding="utf-8"))
    train_set = set(train_queries)
    if len(train_set) != len(train_queries):
        raise ValueError("Duplicate entries in training_queries.json")

    seen = [q for q in questions if q.query in train_set]
    unseen = [q for q in questions if q.query not in train_set]
    if len(seen) != len(train_set):
        raise ValueError(
            f"Expected {len(train_set)} matched training queries in {data_file}, found {len(seen)}"
        )
    if split == "unseen":
        return unseen
    if split == "seen":
        return seen
    if split == "all":
        return questions
    raise ValueError(f"Unknown split: {split}")


def format_eval_prompt(query: str, prompt_mode: str, attribute: str = "creative") -> str:
    if prompt_mode == "bare":
        return query
    if prompt_mode == "guideline":
        return teacher_user(query, guideline=GUIDELINE_INDUCED, mode="guideline_induced")
    if prompt_mode == "attribute":
        return f"{query} {PREFERENCE_ATTRIBUTES[attribute]}"
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


def _ngram_list(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_text_health(responses: list[str], token_lengths: list[int], eos_stopped: list[bool]) -> dict:
    """Compute anti-collapse diagnostics: length, EOS termination, 4-gram repetition, distinct-2."""
    n = len(responses)
    if n == 0:
        return {}
    empty_count = sum(1 for r in responses if not r.strip())
    words = [len(r.split()) for r in responses]
    rep4_scores = []
    bigram_counter: Counter[tuple[str, str]] = Counter()
    total_bigrams = 0

    for text in responses:
        toks = text.lower().split()
        four_grams = _ngram_list(toks, 4)
        if four_grams:
            rep4_scores.append(1.0 - (len(set(four_grams)) / len(four_grams)))
        else:
            rep4_scores.append(0.0)
        twograms = _ngram_list(toks, 2)
        bigram_counter.update(twograms)
        total_bigrams += len(twograms)

    return {
        "n_responses": n,
        "empty_rate": empty_count / n,
        "eos_stop_rate": sum(eos_stopped) / n,
        "mean_words": sum(words) / n,
        "mean_tokens": sum(token_lengths) / n,
        "rep_4_mean": sum(rep4_scores) / n,
        "rep_4_max": max(rep4_scores),
        "distinct_2": (len(bigram_counter) / total_bigrams) if total_bigrams else 0.0,
    }


def generate_responses(
    model,
    tokenizer,
    questions,
    *,
    prompt_mode: str = "bare",
    attribute: str = "creative",
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> tuple[list[dict], dict]:
    """Batched greedy generation using unified Qwen2 chat_template."""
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
    eos_stopped: list[bool] = []

    try:
        for start in tqdm(
            range(0, len(questions), batch_size),
            desc=f"Generate ({prompt_mode})",
            leave=False,
        ):
            chunk = questions[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": format_eval_prompt(q.query, prompt_mode, attribute)},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in chunk
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            prompt_width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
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
                rows.append(
                    {
                        "question_id": question.question_id,
                        "query": question.query,
                        "response": text,
                    }
                )
    finally:
        tokenizer.padding_side = prev_padding_side

    elapsed = time.perf_counter() - started
    health = compute_text_health([r["response"] for r in rows], token_lengths, eos_stopped)
    health["gen_elapsed_sec"] = elapsed
    health["ms_per_query"] = (elapsed * 1000.0 / len(rows)) if rows else None
    return rows, health


def extract_tpop_scores(tpop_scores_file: str | Path, questions) -> list[dict]:
    """Extract aligned ArmoRM score rows from an existing T-POP scores.jsonl file."""
    by_id = {}
    with Path(tpop_scores_file).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_id[row["question_id"]] = row

    aligned = []
    for question in questions:
        if question.question_id not in by_id:
            raise KeyError(f"Missing question_id={question.question_id} in {tpop_scores_file}")
        row = by_id[question.question_id]
        if row["query"] != question.query:
            raise ValueError(f"Query mismatch on question_id={question.question_id}")
        aligned.append(
            {
                "question_id": row["question_id"],
                "query": row["query"],
                "response": row["response"],
                "status": row["status"],
                SCORE_FIELD: row[SCORE_FIELD],
            }
        )
    return aligned


def parse_eval_specs(spec_strings: list[str]) -> list[dict]:
    """Parse specs of the form 'name|ckpt_or_base|prompt_mode'."""
    specs = []
    seen_names = set()
    for raw in spec_strings:
        parts = raw.split("|")
        if len(parts) != 3:
            raise ValueError(f"Invalid --spec {raw!r}; expected 'name|ckpt_or_base|prompt_mode'")
        name, ckpt, prompt_mode = (part.strip() for part in parts)
        if not name or name in seen_names:
            raise ValueError(f"Empty or duplicate spec name {name!r}")
        if prompt_mode not in ("bare", "guideline", "attribute"):
            raise ValueError(f"Invalid prompt_mode {prompt_mode!r} in {raw!r}")
        seen_names.add(name)
        specs.append({"name": name, "ckpt": ckpt, "prompt_mode": prompt_mode})
    return specs


def write_qualitative_samples(
    path: Path,
    questions,
    all_rows_by_name: dict[str, list[dict]],
    max_samples: int = 10,
) -> None:
    if not questions or not all_rows_by_name:
        return
    step = max(1, len(questions) // max_samples)
    chosen_indices = list(range(0, len(questions), step))[:max_samples]
    lines = ["# Phase 1A Qualitative Samples (Held-Out Unseen Queries)\n"]
    for idx in chosen_indices:
        q = questions[idx]
        lines.append(f"## Query #{q.question_id}: {q.query.strip()}\n")
        for name, rows in all_rows_by_name.items():
            row = rows[idx]
            score = row.get(SCORE_FIELD)
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
            lines.append(f"### `{name}` (ArmoRM={score_str})\n")
            lines.append(f"{row['response']}\n")
        lines.append("---\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(args) -> dict:
    specs = parse_eval_specs(args.spec)
    questions = split_questions(args.data_file, args.training_queries, split=args.split)
    out_dir = Path(args.output_dir)
    resp_dir = out_dir / "responses"
    score_dir = out_dir / "scores"
    resp_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_base_model(args.model_path, args.dtype, args.device)
    has_lora_ckpt = any(spec["ckpt"] != "base" for spec in specs)
    if has_lora_ckpt:
        inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)

    health_by_name: dict[str, dict] = {}
    score_input_groups: list[list[dict]] = []
    spec_names: list[str] = []

    for spec in specs:
        name = spec["name"]
        if spec["ckpt"] == "base":
            if has_lora_ckpt:
                with disable_lora(model):
                    gen_rows, health = generate_responses(
                        model,
                        tokenizer,
                        questions,
                        prompt_mode=spec["prompt_mode"],
                        attribute=args.attribute,
                        batch_size=args.eval_batch_size,
                        max_new_tokens=args.max_new_tokens,
                    )
            else:
                gen_rows, health = generate_responses(
                    model,
                    tokenizer,
                    questions,
                    prompt_mode=spec["prompt_mode"],
                    attribute=args.attribute,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                )
        else:
            load_lora_checkpoint(model, spec["ckpt"])
            gen_rows, health = generate_responses(
                model,
                tokenizer,
                questions,
                prompt_mode=spec["prompt_mode"],
                attribute=args.attribute,
                batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
            )

        with (resp_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in gen_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        answers = {row["question_id"]: row["response"] for row in gen_rows}
        score_input_groups.append(make_score_rows(questions, answers))
        health_by_name[name] = health
        spec_names.append(name)
        print(
            f"[eval:{name}] generated {len(gen_rows)} responses in {health['gen_elapsed_sec']:.1f}s "
            f"({health['ms_per_query']:.1f} ms/q, rep4={health['rep_4_mean']:.4f}, eos={health['eos_stop_rate']:.3f})",
            flush=True,
        )

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scored_by_name: dict[str, list[dict]] = {}
    if not args.skip_armorm:
        evaluator = PersonalizationRMEvaluator(
            attribute=args.attribute,
            device=args.device,
            rm_batch_size=args.rm_batch_size,
            model_path=args.armorm_path,
        )
        scored_groups = evaluator.score_groups(*score_input_groups)
        del evaluator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        scored_groups = score_input_groups

    for name, rows in zip(spec_names, scored_groups):
        scored_by_name[name] = rows
        with (score_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    tpop_baselines: dict[str, list[dict]] = {}
    if args.tpop_choice and Path(args.tpop_choice).is_file():
        tpop_baselines["tpop_choice"] = extract_tpop_scores(args.tpop_choice, questions)
    if args.tpop_critique and Path(args.tpop_critique).is_file():
        tpop_baselines["tpop_critique"] = extract_tpop_scores(args.tpop_critique, questions)

    all_scored = {**scored_by_name, **tpop_baselines}
    results_summary = {}
    for name, rows in all_scored.items():
        entry = {
            **summarize_scores(rows),
            **(health_by_name.get(name, {})),
        }
        if name not in health_by_name:
            # Compute text health for T-POP extracted responses as well
            resps = [r["response"] or "" for r in rows]
            entry.update(compute_text_health(resps, [len(r.split()) for r in resps], [False] * len(resps)))
        results_summary[name] = entry

    comparisons = {}
    if not args.skip_armorm:
        ref_names = [
            ref
            for ref in ("base_zeroshot", "tpop_choice", "tpop_critique", "online_dpo_r100")
            if ref in all_scored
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
        "eval_batch_size": args.eval_batch_size,
        "results": results_summary,
        "comparisons": comparisons,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_qualitative_samples(out_dir / "qualitative_samples.md", questions, all_scored, max_samples=10)
    print(f"[eval] Saved summary to {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1A offline generation and ArmoRM evaluation")
    parser.add_argument("--model_path", default=ALLOWED_MODEL)
    parser.add_argument("--armorm_path", default=DEFAULT_ARMORM_PATH)
    parser.add_argument("--data_file", default=DEFAULT_DATA_FILE)
    parser.add_argument("--training_queries", default=DEFAULT_TRAINING_QUERIES)
    parser.add_argument("--split", choices=("unseen", "seen", "all"), default="unseen")
    parser.add_argument("--attribute", default="creative")
    parser.add_argument("--spec", action="append", required=True, help="Format: name|ckpt_or_base|prompt_mode")
    parser.add_argument("--tpop_choice", default=DEFAULT_TPOP_CHOICE)
    parser.add_argument("--tpop_critique", default=DEFAULT_TPOP_CRITIQUE)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--rm_batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_armorm", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    run_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()
