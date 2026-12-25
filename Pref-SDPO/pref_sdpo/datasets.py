"""Unified offline dataset loaders (PRELUDE, HelpSteer2, UltraFeedback) with zero-overlap assertions."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Sequence

PRELUDE_DATASETS = ("prelude_summ", "prelude_email")
HELPSTEER2_DATASETS = (
    "hs2_creative",
    "hs2_concise",
    "hs2_creative_concise",
    "hs2_formal_concise",
    "hs2_formal_verbose",
)

HELPSTEER2_PREFERENCES: dict[str, str] = {
    "creative": "Your answer should be creative as much as possible.",
    "concise": "Your answer should be concise as much as possible.",
    "formal": "Your answer should be formal as much as possible.",
    "formal_concise": (
        "Your answer should be both formal and concise as much as possible: use a polished, "
        "professional, objective tone while keeping the response brief, direct, and tightly bounded."
    ),
    "formal_verbose": (
        "Your answer should be both formal and verbose as much as possible: use a polished, "
        "professional, objective tone while providing thorough, comprehensive, and detailed explanations."
    ),
    "creative_concise": (
        "Your answer should be both creative and concise as much as possible: use imaginative phrasing, "
        "vivid metaphors, or original framing while keeping the response brief, focused, and tightly bounded."
    ),
}


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def normalized_edit_cost(original_text: str, edited_text: str) -> float:
    """Compute word-level Levenshtein edit distance normalized by max length * 100.0."""
    orig = str(original_text or "").strip()
    edit = str(edited_text or "").strip()
    if orig == edit:
        return 0.0
    a = orig.split()
    b = edit.split()
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return 100.0

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    dist = prev[m]
    return float(100.0 * dist / max(n, m, 1))


def format_prelude_prompt(task_kind: str, article: str) -> str:
    """Official zero-preference task prompt from gao-g/prelude."""
    clean = str(article or "").strip()
    if task_kind == "summarization":
        return f"Article:\n{clean}\nPlease summarize the above article."
    if task_kind == "email":
        return f"Notes:\n{clean}\nPlease write a short email based on your above notes."
    raise ValueError(f"Unknown PRELUDE task_kind={task_kind!r}")


def _assert_zero_overlap(
    train_items: Sequence[dict[str, Any]],
    test_items: Sequence[dict[str, Any]],
    *,
    id_key: str,
    text_key: str,
    context: str,
) -> None:
    train_ids = {item[id_key] for item in train_items}
    test_ids = {item[id_key] for item in test_items}
    id_overlap = train_ids & test_ids
    if id_overlap:
        raise AssertionError(f"[{context}] Train/Test ID overlap detected: {sorted(id_overlap)[:5]}")

    train_texts = {_norm_text(item[text_key]) for item in train_items}
    test_texts = {_norm_text(item[text_key]) for item in test_items}
    text_overlap = train_texts & test_texts
    if text_overlap:
        raise AssertionError(f"[{context}] Train/Test text overlap detected ({len(text_overlap)} items)")


def load_prelude_split(
    dataset_name: str,
    seed: int,
    *,
    user_id: str | None = None,
    data_root: str | Path = "data/prelude",
    fixed_test_seed: int | None = 0,
) -> dict[str, Any]:
    """Load strictly disjoint per-user train/test splits for PRELUDE Summarization or Email Writing.

    When fixed_test_seed is not None (default 0), every user's held-out test set is fixed across
    all training seeds, and only the online training subset and interaction order vary with `seed`.
    """
    root = Path(data_root)
    if dataset_name == "prelude_summ":
        pool_path = root / "summarization_pool.jsonl"
        task_kind = "summarization"
        n_train, n_test = 40, 40
    elif dataset_name == "prelude_email":
        pool_path = root / "email_writing_pool.jsonl"
        task_kind = "email"
        n_train, n_test = 50, 50
    else:
        raise ValueError(f"Unknown PRELUDE dataset={dataset_name!r}")

    if not pool_path.is_file():
        raise FileNotFoundError(f"PRELUDE pool not found: {pool_path}")

    with pool_path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    by_user: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        doc_type = str(row["doc_type"])
        by_user.setdefault(doc_type, []).append(row)

    selected_users = [user_id] if user_id is not None else sorted(by_user.keys())
    users_payload: dict[str, dict[str, Any]] = {}
    all_train: list[dict[str, Any]] = []
    all_test: list[dict[str, Any]] = []

    for u in selected_users:
        if u not in by_user:
            raise KeyError(f"User {u!r} not found in {pool_path}; available={sorted(by_user)}")
        # Deduplicate by normalized article text per user so train/test splits have zero text overlap
        seen_texts: set[str] = set()
        items: list[dict[str, Any]] = []
        for raw in by_user[u]:
            nt = _norm_text(raw["article"])
            if nt not in seen_texts:
                seen_texts.add(nt)
                items.append(raw)
        if len(items) < n_train + n_test:
            raise ValueError(f"User {u!r} has only {len(items)} items, need {n_train + n_test}")

        def _fmt(raw: dict[str, Any], idx: int) -> dict[str, Any]:
            return {
                "id": str(raw["id"]),
                "user_id": u,
                "task_kind": task_kind,
                "article": str(raw["article"]),
                "prompt": format_prelude_prompt(task_kind, str(raw["article"])),
                "user_pref": str(raw["user_pref"]),
                "order_idx": idx,
            }

        if fixed_test_seed is not None:
            test_rng = random.Random(f"test:{int(fixed_test_seed)}:{u}")
            pool = list(items)
            test_rng.shuffle(pool)
            test_raw = pool[:n_test]
            train_pool = pool[n_test:]
            train_rng = random.Random(f"train:{int(seed)}:{u}")
            train_rng.shuffle(train_pool)
            train_raw = train_pool[:n_train]
        else:
            rng = random.Random(f"{int(seed)}:{u}")
            pool = list(items)
            rng.shuffle(pool)
            train_raw = pool[:n_train]
            test_raw = pool[n_train : n_train + n_test]

        train_u = [_fmt(r, i) for i, r in enumerate(train_raw)]
        test_u = [_fmt(r, i) for i, r in enumerate(test_raw)]
        _assert_zero_overlap(train_u, test_u, id_key="id", text_key="article", context=f"{dataset_name}:{u}")
        users_payload[u] = {
            "user_id": u,
            "user_pref": train_u[0]["user_pref"],
            "train": train_u,
            "test": test_u,
        }
        all_train.extend(train_u)
        all_test.extend(test_u)

    _assert_zero_overlap(all_train, all_test, id_key="id", text_key="article", context=f"{dataset_name}:all")
    return {
        "dataset": dataset_name,
        "task_kind": task_kind,
        "seed": int(seed),
        "users": users_payload,
        "user_ids": selected_users,
        "train": all_train,
        "test": all_test,
    }


def load_helpsteer2_split(
    dataset_name: str,
    seed: int,
    *,
    num_train: int = 100,
    data_root: str | Path = "data/helpsteer2",
) -> dict[str, Any]:
    """Load seed-sampled HelpSteer2 train queries (from 8,669) and fixed 447 unseen val queries."""
    if dataset_name not in HELPSTEER2_DATASETS:
        raise ValueError(f"Unknown HelpSteer2 dataset={dataset_name!r}; expected {HELPSTEER2_DATASETS}")
    attribute = dataset_name[len("hs2_") :]
    root = Path(data_root)
    train_path = root / "helpsteer2_train_queries.json"
    val_path = root / "helpsteer2_val_queries.json"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"Missing HelpSteer2 split files under {root}")

    train_pool = json.loads(train_path.read_text(encoding="utf-8"))
    val_pool = json.loads(val_path.read_text(encoding="utf-8"))
    val_items = [
        {
            "id": f"val:{int(row['index'])}",
            "raw_index": int(row["index"]),
            "query": str(row["question"]).strip(),
            "attribute": attribute,
        }
        for row in val_pool
    ]
    val_text_set = {_norm_text(x["query"]) for x in val_items}
    seen_train_texts: set[str] = set()
    clean_train_pool: list[dict[str, Any]] = []
    for row in train_pool:
        q_str = str(row["question"]).strip()
        nt = _norm_text(q_str)
        if nt in val_text_set or nt in seen_train_texts:
            continue
        seen_train_texts.add(nt)
        clean_train_pool.append(row)

    if num_train > len(clean_train_pool):
        raise ValueError(f"Requested num_train={num_train}, only {len(clean_train_pool)} available")

    rng = random.Random(int(seed))
    chosen_indices = rng.sample(range(len(clean_train_pool)), int(num_train))
    train_items = [
        {
            "id": f"train:{int(clean_train_pool[i]['index'])}",
            "raw_index": int(clean_train_pool[i]["index"]),
            "query": str(clean_train_pool[i]["question"]).strip(),
            "attribute": attribute,
        }
        for i in chosen_indices
    ]
    _assert_zero_overlap(train_items, val_items, id_key="id", text_key="query", context=f"{dataset_name}:seed{seed}")
    return {
        "dataset": dataset_name,
        "attribute": attribute,
        "preference_desc": HELPSTEER2_PREFERENCES[attribute],
        "seed": int(seed),
        "train": train_items,
        "test": val_items,
    }


def load_anchor_pool(
    path: str | Path = "data/UltraFeedback_ultrachat.json",
    *,
    exclude_queries: Iterable[str] = (),
) -> list[str]:
    """Load Anchor-KL general queries, excluding any query present in train/eval sets."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Anchor pool not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    excluded = {_norm_text(q) for q in exclude_queries}
    queries: list[str] = []
    for row in raw:
        q = str(row.get("question") if isinstance(row, dict) else row).strip()
        if q and _norm_text(q) not in excluded:
            queries.append(q)
    return queries
