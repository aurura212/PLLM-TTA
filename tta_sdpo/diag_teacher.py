"""Frozen self-teacher check: forward log-probs only, no training and no API calls.

The student sees the bare question. The teacher sees the same question plus a
natural-language preference. Both score the same assistant tokens, and the
per-token advantage is the teacher's log-probability minus the student's.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ALLOWED_MODEL = "/data/zhujiajun/LLM/Qwen2-7B-Instruct"
DEFAULT_PREFERENCES = (
    "outputs/tpop-increment/20261127_162707/assistant-critique/preferences/preferences.jsonl"
)
DEFAULT_CONTROLLED = "data/controlled_tasks.jsonl"
SYSTEM_PROMPT = "You are a helpful assistant."
GUIDELINE_SHORT = (
    "Your answer should be creative, imaginative, and offer unexpected, "
    "concrete ideas rather than generic conventional advice."
)
GUIDELINE_INDUCED = (
    "- Avoid generic, conventional bullet lists.\n"
    "- Include at least one playful, imaginative, or unexpected concept.\n"
    "- Ground creative ideas in concrete, actionable details the user can immediately try."
)
BOILERPLATE_MARKERS = ("Certainly!", "Here's", "Here is", "Thank you")

# Each controlled polarity is one guideline and one ordered pair of renderings.
# dim_both combines the two axes so the teacher has to follow both at once.
CONTROLLED_AXES = (
    {
        "group": "dim_lead",
        "polarity": "pos",
        "win": (1, 0),
        "lose": (0, 0),
        "guideline": "Put the direct conclusion first before giving the explanation.",
    },
    {
        "group": "dim_lead",
        "polarity": "neg",
        "win": (0, 0),
        "lose": (1, 0),
        "guideline": "Give the explanation first and place the conclusion at the end.",
    },
    {
        "group": "dim_example",
        "polarity": "pos",
        "win": (1, 1),
        "lose": (1, 0),
        "guideline": "Include a concrete illustrative example after the explanation.",
    },
    {
        "group": "dim_example",
        "polarity": "neg",
        "win": (1, 0),
        "lose": (1, 1),
        "guideline": "Do not include an example; keep only the direct answer and explanation.",
    },
    {
        "group": "dim_both",
        "polarity": "pos",
        "win": (1, 1),
        "lose": (0, 0),
        "guideline": (
            "Put the direct conclusion first before giving the explanation. "
            "Include a concrete illustrative example after the explanation."
        ),
    },
    {
        "group": "dim_both",
        "polarity": "neg",
        "win": (0, 0),
        "lose": (1, 1),
        "guideline": (
            "Give the explanation first and place the conclusion at the end. "
            "Do not include an example; keep only the direct answer and explanation."
        ),
    },
)


def as_id_list(value):
    """Normalize apply_chat_template output to a flat list of token ids."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token) for token in value]


def teacher_user(query, guideline=None, comment=None, mode="guideline_induced"):
    """Put the preference only in the teacher user turn, never the answer text."""
    if mode == "turn_critique":
        return f"{query}\n\n[Feedback on Previous Attempt]\n{comment}"
    return f"{query}\n\n[User Preference Guidelines]\n{guideline}"


def align_response(tokenizer, user_text, response, include_eos=False):
    """Return prompt ids, the scored response ids, and the causal-LM logit span.

    The chat template closes the assistant turn with <|im_end|> and a newline.
    When include_eos=False (Phase 0/1A default), both tokens are dropped.
    When include_eos=True (Phase 1B), <|im_end|> is retained so length/concise
    preferences receive direct EOS supervision while the trailing newline is
    still dropped. Token k sits at full_ids[start + k] and is predicted by
    logits[start + k - 1].
    """
    base = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    prompt_ids = as_id_list(
        tokenizer.apply_chat_template(base, tokenize=True, add_generation_prompt=True)
    )
    full_ids = as_id_list(
        tokenizer.apply_chat_template(
            base + [{"role": "assistant", "content": response}],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise AssertionError("chat template prefix drifted; response mask would be misaligned")
    if len(full_ids) < len(prompt_ids) + 3:
        raise AssertionError("assistant turn is too short to separate the answer from the ending")
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        end_token = tokenizer.convert_ids_to_tokens(full_ids[-2])
        newline = tokenizer.decode([full_ids[-1]])
        if end_token != "<|im_end|>" or newline != "\n":
            raise AssertionError(
                f"expected assistant ending <|im_end|> + newline, got {end_token!r} and {newline!r}"
            )
    start = len(prompt_ids)
    response_ids = full_ids[start:-1] if include_eos else full_ids[start:-2]
    if not response_ids:
        raise AssertionError("response tokenization is empty")
    return {
        "prompt_ids": prompt_ids,
        "full_ids": full_ids,
        "response_ids": response_ids,
        "start": start,
        "logit_start": start - 1,
        "logit_end": start - 1 + len(response_ids),
    }


def is_boilerplate(text):
    return any(marker in text for marker in BOILERPLATE_MARKERS)


def preference_guideline(mode):
    if mode == "guideline_short":
        return GUIDELINE_SHORT
    if mode == "guideline_induced":
        return GUIDELINE_INDUCED
    if mode == "turn_critique":
        return None
    raise ValueError(f"unknown teacher mode: {mode}")


def load_preferences(path, attribute="creative", split_offset=0, teacher_mode="guideline_induced"):
    """Split y1/y2 on the attribute sentence so the student never sees it."""
    from judger import PREFERENCE_ATTRIBUTES

    instruction = PREFERENCE_ATTRIBUTES[attribute]
    guideline = preference_guideline(teacher_mode)
    samples = []
    skipped = 0
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            parsed = _parse_preference_record(record, instruction, guideline, line_number)
            if parsed is None:
                skipped += 1
                continue
            samples.append(parsed)
    if split_offset:
        samples = samples[split_offset:]
    return samples, skipped


def _parse_preference_record(record, instruction, guideline, line_number):
    y1 = record.get("y1") or ""
    y2 = record.get("y2") or ""
    first = y1.find(instruction)
    second = y2.find(instruction)
    if first < 0 or second < 0:
        return None
    query = y1[:first].strip()
    response_1 = y1[first + len(instruction):].strip()
    response_2 = y2[second + len(instruction):].strip()
    if not query or not response_1 or not response_2:
        return None
    label = record.get("label")
    if label not in (0, 1):
        return None
    winner, loser = (response_1, response_2) if label == 0 else (response_2, response_1)
    critique = record.get("critique") or {}
    comment = (critique.get("comment") or "").strip()
    revised = (critique.get("revised_answer") or "").strip()
    usable = critique.get("status") == "usable" and bool(revised)
    return {
        "id": record.get("query_index", line_number - 1),
        "group": "preferences",
        "query": query,
        "y_win": winner,
        "y_lose": loser,
        "guideline": guideline,
        "comment": comment,
        "y_revised": revised if usable else None,
        "boilerplate": is_boilerplate(revised) if usable else None,
    }


def load_controlled(path):
    """Build 240 label-clean pairs: 3 axes, 40 tasks, both guideline directions."""
    from tpop2.data import load_tasks

    samples = []
    for task in load_tasks(path):
        for axis in CONTROLLED_AXES:
            win = task.render(*axis["win"])
            lose = task.render(*axis["lose"])
            if not win.strip() or not lose.strip():
                raise ValueError(f"empty rendering for {task.id} {axis['group']}")
            samples.append({
                "id": f"{task.id}:{axis['group']}:{axis['polarity']}",
                "group": axis["group"],
                "query": task.question.strip(),
                "y_win": win,
                "y_lose": lose,
                "guideline": axis["guideline"],
                "comment": None,
                "y_revised": None,
                "boilerplate": None,
            })
    return samples, 0


def build_topk_distribution(top_probs):
    """Append the leftover mass as one tail bin, then renormalize each row to 1.

    top_probs has shape [positions, K] and holds the raw probability of the
    student's K most likely tokens. A tiny numerical overshoot is absorbed by
    renormalizing instead of clamping the tail up to 1e-8.
    """
    chosen = np.asarray(top_probs, dtype=np.float64)
    if chosen.ndim == 1:
        chosen = chosen[None, :]
    total = chosen.sum(axis=-1, keepdims=True)
    tail = np.maximum(0.0, 1.0 - total)
    combined = np.concatenate([chosen, tail], axis=-1)
    combined /= combined.sum(axis=-1, keepdims=True)
    return combined


def kl_divergence(left, right):
    """Row-wise KL(left || right). Zero-mass bins are skipped so identical rows give 0."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    log_ratio = np.zeros_like(left)
    positive = left > 0
    log_ratio[positive] = left[positive] * (
        np.log(left[positive]) - np.log(np.maximum(right[positive], 1e-12))
    )
    return log_ratio.sum(axis=-1)


def jensen_shannon(left, right):
    midpoint = 0.5 * (np.asarray(left, dtype=np.float64) + np.asarray(right, dtype=np.float64))
    return 0.5 * kl_divergence(left, midpoint) + 0.5 * kl_divergence(right, midpoint)


def pairwise_accuracy(preferred, other):
    preferred = np.asarray(preferred, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if len(preferred) == 0:
        return float("nan")
    return float(np.mean(preferred > other))


def roc_auc(positive, negative):
    """Mann-Whitney AUC with average ranks for ties. No sklearn dependency."""
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    n_pos = len(positive)
    n_neg = len(negative)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    scores = np.concatenate([positive, negative])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start
        while stop + 1 < len(scores) and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1
        start = stop + 1
    positive_ranks = float(ranks[:n_pos].sum())
    return (positive_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_mean_ci(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"mean": None, "se": None, "ci95": [None, None]}
    se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(values.mean()), "se": se, "ci95": [float(low), float(high)]}


def sequence_logprob(logits, targets):
    """Mean log-probability of targets under logits of shape [length, vocab]."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    index = torch.as_tensor(targets, device=log_probs.device)
    chosen = log_probs[torch.arange(index.shape[0], device=log_probs.device), index]
    return float(chosen.mean())


def classification_metrics(base_win, base_lose, teacher_win, teacher_lose):
    """Turn four sequence scores into the Q1 accuracies and AUCs."""
    base_win = np.asarray(base_win, dtype=np.float64)
    base_lose = np.asarray(base_lose, dtype=np.float64)
    teacher_win = np.asarray(teacher_win, dtype=np.float64)
    teacher_lose = np.asarray(teacher_lose, dtype=np.float64)
    adv_win = teacher_win - base_win
    adv_lose = teacher_lose - base_lose
    return {
        "acc_base": pairwise_accuracy(base_win, base_lose),
        "acc_teacher": pairwise_accuracy(teacher_win, teacher_lose),
        "acc_sdpo_adv": pairwise_accuracy(adv_win, adv_lose),
        "auc_base": roc_auc(base_win, base_lose),
        "auc_teacher": roc_auc(teacher_win, teacher_lose),
        "auc_sdpo_adv": roc_auc(adv_win, adv_lose),
        "adv_win": adv_win,
        "adv_lose": adv_lose,
    }


def _entropy_bucket_report(entropy, advantage, from_win, pair_ids):
    entropy = np.asarray(entropy, dtype=np.float64)
    advantage = np.asarray(advantage, dtype=np.float64)
    from_win = np.asarray(from_win, dtype=bool)
    pair_ids = np.asarray(pair_ids)
    absolute = np.abs(advantage)
    total = float(absolute.sum())
    if len(entropy) == 0 or total == 0:
        return {
            "top_entropy_decile_mass": None,
            "high_entropy_decile_pair_acc": None,
            "low_entropy_decile_pair_acc": None,
            "high_entropy_decile_token_auc": None,
            "low_entropy_decile_token_auc": None,
        }
    order = np.argsort(entropy, kind="mergesort")
    decile = np.empty(len(entropy), dtype=np.int64)
    decile[order] = np.minimum(np.arange(len(entropy)) * 10 // len(entropy), 9)

    def pair_acc(bucket):
        chosen = decile == bucket
        wins = losses = 0
        for pair in np.unique(pair_ids[chosen]):
            in_pair = chosen & (pair_ids == pair)
            win_values = advantage[in_pair & from_win]
            lose_values = advantage[in_pair & ~from_win]
            if len(win_values) == 0 or len(lose_values) == 0:
                continue
            wins += float(win_values.mean() > lose_values.mean())
            losses += 1
        return float(wins / losses) if losses else None

    def token_auc(bucket):
        chosen = decile == bucket
        return roc_auc(advantage[chosen & from_win], advantage[chosen & ~from_win])

    return {
        "top_entropy_decile_mass": float(absolute[decile == 9].sum() / total),
        "high_entropy_decile_pair_acc": pair_acc(9),
        "low_entropy_decile_pair_acc": pair_acc(0),
        "high_entropy_decile_token_auc": token_auc(9),
        "low_entropy_decile_token_auc": token_auc(0),
    }


def summarize_rows(rows, token_table, revision_rows):
    """Aggregate pair scores, token divergences, and the optional rewrite check."""
    base_win = np.array([row["S_base_win"] for row in rows], dtype=np.float64)
    base_lose = np.array([row["S_base_lose"] for row in rows], dtype=np.float64)
    teacher_win = np.array([row["S_teacher_win"] for row in rows], dtype=np.float64)
    teacher_lose = np.array([row["S_teacher_lose"] for row in rows], dtype=np.float64)
    lengths_win = np.array([row["len_win"] for row in rows], dtype=np.float64)
    lengths_lose = np.array([row["len_lose"] for row in rows], dtype=np.float64)
    metrics = classification_metrics(base_win, base_lose, teacher_win, teacher_lose)
    adv_sum_win = metrics["adv_win"] * lengths_win
    adv_sum_lose = metrics["adv_lose"] * lengths_lose
    margin = bootstrap_mean_ci(metrics["adv_win"] - metrics["adv_lose"])
    kl = np.concatenate([token_table["kl_win"], token_table["kl_lose"]]) if rows else np.array([])
    jsd = np.concatenate([token_table["jsd_win"], token_table["jsd_lose"]]) if rows else np.array([])
    coverage = token_table["coverage"]
    entropy_report = _entropy_bucket_report(
        token_table["entropy"], token_table["advantage"], token_table["from_win"], token_table["pair_ids"],
    )
    summary = {
        "n_samples": len(rows),
        "acc_base": metrics["acc_base"],
        "acc_teacher": metrics["acc_teacher"],
        "acc_sdpo_adv": metrics["acc_sdpo_adv"],
        "acc_sdpo_adv_sum": pairwise_accuracy(adv_sum_win, adv_sum_lose),
        "delta_acc": metrics["acc_teacher"] - metrics["acc_base"],
        "adv_over_chance": metrics["acc_sdpo_adv"] - 0.5,
        "tie_rate_adv": float(np.mean(metrics["adv_win"] == metrics["adv_lose"])),
        "auc_base": metrics["auc_base"],
        "auc_teacher": metrics["auc_teacher"],
        "auc_sdpo_adv": metrics["auc_sdpo_adv"],
        "mean_margin_adv": margin["mean"],
        "se_margin_adv": margin["se"],
        "ci95_margin_adv": margin["ci95"],
        "kl_reverse_mean": float(kl.mean()) if len(kl) else None,
        "kl_reverse_p95": float(np.quantile(kl, 0.95)) if len(kl) else None,
        "jsd_mean": float(jsd.mean()) if len(jsd) else None,
        "jsd_p95": float(np.quantile(jsd, 0.95)) if len(jsd) else None,
        "topk_mass_mean": float(np.mean(coverage)) if len(coverage) else None,
        **entropy_report,
    }
    if revision_rows:
        summary["revision"] = _revision_report(revision_rows)
    groups = sorted({row["group"] for row in rows if row.get("group")})
    if len(groups) > 1:
        summary["groups"] = {
            group: summarize_rows(
                [row for row in rows if row["group"] == group],
                _filter_tokens(token_table, [row["id"] for row in rows if row["group"] == group]),
                [],
            )
            for group in groups
        }
    return summary


def _filter_tokens(token_table, ids):
    wanted = set(ids)
    keep = np.array([pair_id in wanted for pair_id in token_table["pair_ids"]])
    # Row keys are "{pair_id}:win" / "{pair_id}:lose". Pair ids themselves contain colons.
    win_keys = {f"{pair_id}:win" for pair_id in wanted}
    lose_keys = {f"{pair_id}:lose" for pair_id in wanted}
    win_rows = [row_id for row_id in token_table["win_row_ids"] if row_id in win_keys]
    lose_rows = [row_id for row_id in token_table["lose_row_ids"] if row_id in lose_keys]
    return {
        "kl_win": _concat_named(token_table["kl_by_id"], win_rows),
        "kl_lose": _concat_named(token_table["kl_by_id"], lose_rows),
        "jsd_win": _concat_named(token_table["jsd_by_id"], win_rows),
        "jsd_lose": _concat_named(token_table["jsd_by_id"], lose_rows),
        "coverage": token_table["coverage"][keep] if len(token_table["coverage"]) else token_table["coverage"],
        "entropy": token_table["entropy"][keep] if len(token_table["entropy"]) else token_table["entropy"],
        "advantage": token_table["advantage"][keep] if len(token_table["advantage"]) else token_table["advantage"],
        "from_win": token_table["from_win"][keep] if len(token_table["from_win"]) else token_table["from_win"],
        "pair_ids": token_table["pair_ids"][keep] if len(token_table["pair_ids"]) else token_table["pair_ids"],
        "win_row_ids": win_rows,
        "lose_row_ids": lose_rows,
        "kl_by_id": token_table["kl_by_id"],
        "jsd_by_id": token_table["jsd_by_id"],
    }


def _concat_named(parts, ids):
    if not ids:
        return np.array([], dtype=np.float64)
    return np.concatenate([parts[row_id] for row_id in ids])


def _revision_report(rows):
    margin = np.array([row["adv_revised"] - row["adv_win"] for row in rows], dtype=np.float64)
    revised = np.array([row["adv_revised"] for row in rows], dtype=np.float64)
    winner = np.array([row["adv_win"] for row in rows], dtype=np.float64)

    def block(subset):
        if not subset:
            return {"n": 0, "acc_adv_revised_gt_win": None, "mean_margin": None}
        values = np.array([row["adv_revised"] - row["adv_win"] for row in subset])
        return {
            "n": len(subset),
            "acc_adv_revised_gt_win": pairwise_accuracy(
                [row["adv_revised"] for row in subset], [row["adv_win"] for row in subset],
            ),
            "mean_margin": float(values.mean()),
        }

    return {
        "n": len(rows),
        "acc_adv_revised_gt_win": pairwise_accuracy(revised, winner),
        "mean_margin_revised_minus_win": float(margin.mean()),
        "boilerplate": block([row for row in rows if row["boilerplate"]]),
        "plain": block([row for row in rows if not row["boilerplate"]]),
    }


def _empty_token_table():
    return {
        "kl_win": np.array([], dtype=np.float64),
        "kl_lose": np.array([], dtype=np.float64),
        "jsd_win": np.array([], dtype=np.float64),
        "jsd_lose": np.array([], dtype=np.float64),
        "coverage": np.array([], dtype=np.float64),
        "entropy": np.array([], dtype=np.float64),
        "advantage": np.array([], dtype=np.float64),
        "from_win": np.array([], dtype=bool),
        "pair_ids": np.array([], dtype=object),
        "win_row_ids": [],
        "lose_row_ids": [],
        "kl_by_id": {},
        "jsd_by_id": {},
    }


def _append_tokens(table, pair_id, role, entropy, advantage, kl, jsd, coverage):
    key = f"{pair_id}:{role}"
    table["kl_by_id"][key] = np.asarray(kl, dtype=np.float64)
    table["jsd_by_id"][key] = np.asarray(jsd, dtype=np.float64)
    if role == "win":
        table["win_row_ids"].append(key)
        table["kl_win"] = np.concatenate([table["kl_win"], kl])
        table["jsd_win"] = np.concatenate([table["jsd_win"], jsd])
    else:
        table["lose_row_ids"].append(key)
        table["kl_lose"] = np.concatenate([table["kl_lose"], kl])
        table["jsd_lose"] = np.concatenate([table["jsd_lose"], jsd])
    count = len(advantage)
    table["coverage"] = np.concatenate([table["coverage"], coverage])
    table["entropy"] = np.concatenate([table["entropy"], entropy])
    table["advantage"] = np.concatenate([table["advantage"], advantage])
    table["from_win"] = np.concatenate([table["from_win"], np.full(count, role == "win", dtype=bool)])
    table["pair_ids"] = np.concatenate([table["pair_ids"], np.full(count, pair_id, dtype=object)])


def forward_response(model, tokenizer, user_text, response, student_index=None, topk=100):
    """One teacher or student forward. Student calls also return entropy and top-K."""
    aligned = align_response(tokenizer, user_text, response)
    device = next(model.parameters()).device
    batch = torch.tensor([aligned["full_ids"]], dtype=torch.long, device=device)
    with torch.inference_mode():
        hidden = model(input_ids=batch, use_cache=False).logits
        logits = hidden[0, aligned["logit_start"]:aligned["logit_end"]].float()
        del hidden
        log_probs = torch.log_softmax(logits, dim=-1)
        target = torch.tensor(aligned["response_ids"], dtype=torch.long, device=log_probs.device)
        token_logp = log_probs.gather(1, target[:, None]).squeeze(1)
        probs = log_probs.exp()
        if student_index is None:
            entropy = -(probs * log_probs).sum(dim=-1)
            k = min(topk, probs.shape[-1])
            top_probs, top_index = torch.topk(probs, k=k, dim=-1)
            extra = {
                "entropy": entropy.double().cpu().numpy(),
                "top_probs": top_probs.double().cpu().numpy(),
                "top_index": top_index.cpu().numpy(),
            }
        else:
            index = torch.as_tensor(student_index, device=probs.device)
            extra = {"top_probs": probs.gather(1, index).double().cpu().numpy()}
    return {
        "mean_lp": float(token_logp.mean()),
        "token_logp": token_logp.double().cpu().numpy(),
        "response_ids": aligned["response_ids"],
        "length": len(aligned["response_ids"]),
        **extra,
    }


def _distribution_pair(student, teacher):
    student_dist = build_topk_distribution(student["top_probs"])
    teacher_dist = build_topk_distribution(teacher["top_probs"])
    return {
        "kl": kl_divergence(student_dist, teacher_dist),
        "jsd": jensen_shannon(student_dist, teacher_dist),
        "coverage": student["top_probs"].sum(axis=-1),
        "advantage": teacher["token_logp"] - student["token_logp"],
        "entropy": student["entropy"],
    }


def score_samples(model, tokenizer, samples, teacher_mode, topk):
    rows = []
    revisions = []
    table = _empty_token_table()
    for number, sample in enumerate(samples, start=1):
        mode = "guideline_induced" if teacher_mode == "per_dimension" else teacher_mode
        student = sample["query"]
        teacher = teacher_user(sample["query"], sample.get("guideline"), sample.get("comment"), mode)
        scored = {}
        for role, response in (("win", sample["y_win"]), ("lose", sample["y_lose"])):
            student_out = forward_response(model, tokenizer, student, response, topk=topk)
            teacher_out = forward_response(
                model, tokenizer, teacher, response, student_index=student_out["top_index"], topk=topk,
            )
            if student_out["response_ids"] != teacher_out["response_ids"]:
                raise AssertionError(f"student and teacher response ids differ for {sample['id']} {role}")
            scored[role] = (student_out, teacher_out, _distribution_pair(student_out, teacher_out))
            _append_tokens(
                table, sample["id"], role,
                scored[role][2]["entropy"], scored[role][2]["advantage"],
                scored[role][2]["kl"], scored[role][2]["jsd"], scored[role][2]["coverage"],
            )
        row = {
            "id": sample["id"],
            "group": sample.get("group"),
            "S_base_win": scored["win"][0]["mean_lp"],
            "S_base_lose": scored["lose"][0]["mean_lp"],
            "S_teacher_win": scored["win"][1]["mean_lp"],
            "S_teacher_lose": scored["lose"][1]["mean_lp"],
            "len_win": scored["win"][0]["length"],
            "len_lose": scored["lose"][0]["length"],
            "jsd_win": float(scored["win"][2]["jsd"].mean()),
            "jsd_lose": float(scored["lose"][2]["jsd"].mean()),
        }
        row["adv_win"] = row["S_teacher_win"] - row["S_base_win"]
        row["adv_lose"] = row["S_teacher_lose"] - row["S_base_lose"]
        rows.append(row)
        if sample.get("y_revised"):
            revisions.append(_score_revision(model, tokenizer, sample, student, teacher, topk, row))
        print(
            f"[{number}/{len(samples)}] {sample['id']} "
            f"adv_win={row['adv_win']:.4f} adv_lose={row['adv_lose']:.4f}",
            flush=True,
        )
    return rows, table, revisions


def _score_revision(model, tokenizer, sample, student, teacher, topk, row):
    student_out = forward_response(model, tokenizer, student, sample["y_revised"], topk=topk)
    teacher_out = forward_response(
        model, tokenizer, teacher, sample["y_revised"], student_index=student_out["top_index"], topk=topk,
    )
    if student_out["response_ids"] != teacher_out["response_ids"]:
        raise AssertionError(f"revised response ids differ for {sample['id']}")
    return {
        "id": sample["id"],
        "adv_win": row["adv_win"],
        "adv_revised": teacher_out["mean_lp"] - student_out["mean_lp"],
        "boilerplate": bool(sample["boilerplate"]),
    }


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_outputs(output_dir, summary, rows):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(
        json.dumps(to_builtin(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    fields = (
        "id", "S_base_win", "S_base_lose", "S_teacher_win", "S_teacher_lose",
        "adv_win", "adv_lose", "jsd_win", "jsd_lose", "len_win", "len_lose",
    )
    with (destination / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({field: to_builtin(row[field]) for field in fields}, ensure_ascii=False) + "\n")


def load_model(model_path, dtype_name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved = str(Path(model_path).resolve())
    if resolved != str(Path(ALLOWED_MODEL).resolve()):
        raise SystemExit(f"phase 0 only scores {ALLOWED_MODEL}")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        torch_dtype=dtype,
        device_map={"": device},
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.eval()
    return tokenizer, model


def run_diagnostic(args):
    started = time.perf_counter()
    if args.dataset == "preferences":
        samples, skipped = load_preferences(
            args.data_file, args.attribute, args.split_offset, args.teacher_mode,
        )
        mode = args.teacher_mode
    else:
        samples, skipped = load_controlled(args.data_file)
        mode = "per_dimension"
    if not samples:
        raise SystemExit("no samples left after parsing")
    tokenizer, model = load_model(args.model_path, args.dtype, args.device)
    rows, table, revisions = score_samples(model, tokenizer, samples, mode, args.topk)
    summary = summarize_rows(rows, table, revisions)
    summary.update({
        "model_path": str(Path(args.model_path).resolve()),
        "dataset": args.dataset,
        "data_file": str(args.data_file),
        "attribute": args.attribute if args.dataset == "preferences" else None,
        "teacher_mode": mode,
        "split_offset": args.split_offset if args.dataset == "preferences" else 0,
        "topk": args.topk,
        "dtype": args.dtype,
        "device": args.device,
        "n_skipped": skipped,
        "elapsed_sec": time.perf_counter() - started,
    })
    write_outputs(args.output_dir, summary, rows)
    print(json.dumps({
        "output_dir": args.output_dir,
        "n_samples": summary["n_samples"],
        "acc_sdpo_adv": summary["acc_sdpo_adv"],
        "auc_sdpo_adv": summary["auc_sdpo_adv"],
        "top_entropy_decile_mass": summary["top_entropy_decile_mass"],
        "elapsed_sec": summary["elapsed_sec"],
    }, ensure_ascii=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase-0 frozen self-teacher diagnostic")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset", choices=("preferences", "controlled"), default="preferences")
    parser.add_argument("--data_file", default=None)
    parser.add_argument("--attribute", default="creative")
    parser.add_argument(
        "--teacher_mode",
        choices=("guideline_short", "guideline_induced", "turn_critique"),
        default="guideline_induced",
    )
    parser.add_argument("--split_offset", type=int, default=0)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args(argv)
    if args.data_file is None:
        args.data_file = DEFAULT_PREFERENCES if args.dataset == "preferences" else DEFAULT_CONTROLLED
    if args.topk < 1:
        parser.error("--topk must be positive")
    return args


def main(argv=None):
    run_diagnostic(parse_args(argv))


if __name__ == "__main__":
    main()
