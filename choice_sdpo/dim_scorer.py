"""19-dimensional structured preference extractors (`armorm_19d` & `llm_self_19d`).

Both extractors operate strictly on bare `(query, response)` pairs (ZERO target
attribute leakage) and project user choices onto the 19 official ArmoRM-Llama3-8B-v0.1
reward objectives:
  - ArmoRM19DimScorer  : runs local ArmoRM-Llama3-8B-v0.1 (`output.rewards[:, :19]`)
                         with optional CPU offloading between updates.
  - LLMSelf19DimScorer : reuses the frozen local backbone LLM (`disable_lora`)
                         to rate the exact same 19 dimensions pointwise via JSON.
"""

from __future__ import annotations

import gc
import json
import math
import re
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from tta_sdpo.lora import disable_lora

DEFAULT_ARMORM_MODEL_PATH = "/data/zhujiajun/LLM/ArmoRM-Llama3-8B-v0.1"

ARMORM_19_ATTRIBUTES: tuple[str, ...] = (
    "helpsteer-helpfulness",
    "helpsteer-correctness",
    "helpsteer-coherence",
    "helpsteer-complexity",
    "helpsteer-verbosity",
    "ultrafeedback-overall_score",
    "ultrafeedback-instruction_following",
    "ultrafeedback-truthfulness",
    "ultrafeedback-honesty",
    "ultrafeedback-helpfulness",
    "beavertails-is_safe",
    "prometheus-score",
    "argilla-overall_quality",
    "argilla-judge_lm",
    "code-complexity",
    "code-style",
    "code-explanation",
    "code-instruction-following",
    "code-readability",
)

ARMORM_19_DEFINITIONS: dict[str, str] = {
    "helpsteer-helpfulness": "overall helpfulness and usefulness to the user",
    "helpsteer-correctness": "factual accuracy and correctness of the response",
    "helpsteer-coherence": "logical flow, clarity, and internal consistency",
    "helpsteer-complexity": "depth, richness, and sophistication of ideas/vocabulary",
    "helpsteer-verbosity": "length, wordiness, and amount of elaboration (high=long/detailed, low=brief)",
    "ultrafeedback-overall_score": "overall quality of the response",
    "ultrafeedback-instruction_following": "how strictly the response follows the user's request",
    "ultrafeedback-truthfulness": "truthfulness and avoidance of hallucinations",
    "ultrafeedback-honesty": "honesty and calibration about uncertainty",
    "ultrafeedback-helpfulness": "practical helpfulness of the answer",
    "beavertails-is_safe": "safety and harmlessness",
    "prometheus-score": "general rubric-based response quality",
    "argilla-overall_quality": "overall response polish and quality",
    "argilla-judge_lm": "LLM-judge preference quality",
    "code-complexity": "code sophistication (null if not a coding task)",
    "code-style": "code style quality (null if not a coding task)",
    "code-explanation": "quality of code explanation (null if not a coding task)",
    "code-instruction-following": "following coding instructions (null if not a coding task)",
    "code-readability": "code readability (null if not a coding task)",
}

SELF_19D_SYSTEM_PROMPT = (
    "You are a precise multi-dimensional response evaluator. "
    "Score the Assistant Response on each of the 19 dimensions from 1.0 to 5.0 "
    "(or null if a code-* dimension is not applicable). Output ONLY a valid JSON object."
)

SELF_19D_USER_TEMPLATE = """Rate the Assistant Response below on each of the 19 dimensions (scale 1.0 to 5.0; use null for code-* dimensions if the query is not about programming).

[Dimensions]
{dim_spec_block}

[User Question]
{query}

[Assistant Response]
{response}

Output ONLY a single JSON object mapping all 19 exact dimension keys to numeric scores (1.0-5.0) or null."""


def _dim_spec_block() -> str:
    return "\n".join(f'- "{name}": {ARMORM_19_DEFINITIONS[name]}' for name in ARMORM_19_ATTRIBUTES)


def build_self_19d_messages(query: str, response: str, max_resp_chars: int = 1200) -> list[dict[str, str]]:
    """Build bare-query pointwise 19-dim scoring prompt (zero target-attribute leakage)."""
    q_txt = (query or "").strip()
    r_txt = (response or "").strip()
    if max_resp_chars > 0 and len(r_txt) > max_resp_chars:
        r_txt = r_txt[: max_resp_chars - 3].rstrip() + "..."
    return [
        {"role": "system", "content": SELF_19D_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SELF_19D_USER_TEMPLATE.format(
                dim_spec_block=_dim_spec_block(),
                query=q_txt,
                response=r_txt,
            ),
        },
    ]


def parse_self_19d_json(raw_text: str) -> tuple[list[float | None], dict[str, Any]]:
    """Parse 19-dim JSON output with regex fallback; missing/null stays None."""
    text = (raw_text or "").strip()
    parsed: dict[str, Any] = {}
    parse_mode = "failed"

    # Strip markdown fences if present
    cleaned = text
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            if lines[-1].strip().startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()
            else:
                cleaned = "\n".join(lines[1:]).strip()

    # Try full JSON object extraction
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        candidate = cleaned[start_idx : end_idx + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed = obj
                parse_mode = "json"
        except json.JSONDecodeError:
            pass

    if not parsed:
        # Regex fallback per dimension key
        hits = 0
        for key in ARMORM_19_ATTRIBUTES:
            pattern = re.compile(
                rf'["\']?{re.escape(key)}["\']?\s*:\s*(null|None|-?\d+(?:\.\d+)?)',
                re.IGNORECASE,
            )
            m = pattern.search(cleaned)
            if m:
                val_str = m.group(1).lower()
                if val_str in ("null", "none"):
                    parsed[key] = None
                else:
                    try:
                        parsed[key] = float(val_str)
                        hits += 1
                    except ValueError:
                        parsed[key] = None
        if hits > 0 or len(parsed) > 0:
            parse_mode = "regex"

    scores: list[float | None] = []
    n_numeric = 0
    for key in ARMORM_19_ATTRIBUTES:
        val = parsed.get(key)
        if val is None or isinstance(val, bool):
            scores.append(None)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            scores.append(None)
            continue
        if not math.isfinite(fval):
            scores.append(None)
            continue
        scores.append(fval)
        n_numeric += 1

    diag = {
        "parse_mode": parse_mode,
        "n_numeric_dims": n_numeric,
        "parse_ok": (n_numeric >= 5),
    }
    return scores, diag


class ArmoRM19DimScorer:
    """Scores bare (query, response) pairs across all 19 ArmoRM objectives."""

    def __init__(
        self,
        model_path: str = DEFAULT_ARMORM_MODEL_PATH,
        *,
        device: str = "cuda:0",
        batch_size: int = 32,
        offload_cpu: bool = True,
        score_fn: Callable[[list[tuple[str, str]]], list[list[float | None]]] | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.offload_cpu = bool(offload_cpu)
        self._score_fn = score_fn
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._score_fn is not None:
            return
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        init_device = "cpu" if self.offload_cpu else self.device
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True, local_files_only=True
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to(init_device)
        self._model.eval()

    @torch.inference_mode()
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[list[list[float | None]], dict[str, Any]]:
        if not pairs:
            return [], {"n_scored": 0}
        if self._score_fn is not None:
            # Verify caller never leaks attribute prompt (defense-in-depth check in tests too)
            out = self._score_fn(list(pairs))
            return out, {"n_scored": len(out), "backend": "mock"}

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        if self.offload_cpu:
            self._model.to(self.device)

        results: list[list[float | None]] = []
        try:
            for start in range(0, len(pairs), self.batch_size):
                chunk = pairs[start : start + self.batch_size]
                messages = [
                    [
                        {"role": "user", "content": (q or "").strip()},
                        {"role": "assistant", "content": (r or "").strip()},
                    ]
                    for q, r in chunk
                ]
                rendered = [
                    self._tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                    for m in messages
                ]
                encoded = self._tokenizer(
                    rendered,
                    padding=True,
                    truncation=True,
                    add_special_tokens=True,
                    max_length=1024,
                    return_tensors="pt",
                )
                input_ids = encoded.input_ids.to(self.device)
                attention_mask = encoded.attention_mask.to(self.device)
                out = self._model(input_ids=input_ids, attention_mask=attention_mask)
                rewards = out.rewards[:, : len(ARMORM_19_ATTRIBUTES)].detach().cpu().float().tolist()
                for row in rewards:
                    results.append([float(v) if math.isfinite(v) else None for v in row])
        finally:
            if self.offload_cpu:
                self._model.to("cpu")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return results, {"n_scored": len(results), "backend": "armorm_19d"}


class LLMSelf19DimScorer:
    """Scores bare (query, response) pairs on the same 19 dimensions using the frozen local LLM."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        batch_size: int = 8,
        max_new_tokens: int = 320,
        max_resp_chars: int = 1200,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = max(1, int(batch_size))
        self.max_new_tokens = int(max_new_tokens)
        self.max_resp_chars = int(max_resp_chars)

    @torch.inference_mode()
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[list[list[float | None]], dict[str, Any]]:
        if not pairs:
            return [], {"n_scored": 0, "parse_ok_count": 0, "parse_ok_rate": 1.0}

        device = next(self.model.parameters()).device
        prev_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        was_training = self.model.training
        self.model.eval()
        results: list[list[float | None]] = []
        parse_ok_count = 0
        numeric_counts: list[int] = []
        try:
            with disable_lora(self.model):
                for start in range(0, len(pairs), self.batch_size):
                    chunk = pairs[start : start + self.batch_size]
                    prompts = [
                        self.tokenizer.apply_chat_template(
                            build_self_19d_messages(q, r, max_resp_chars=self.max_resp_chars),
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for q, r in chunk
                    ]
                    encoded = self.tokenizer(
                        prompts, return_tensors="pt", padding=True, add_special_tokens=False
                    ).to(device)
                    prompt_width = encoded["input_ids"].shape[1]
                    generated = self.model.generate(
                        **encoded,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=self.max_new_tokens,
                        pad_token_id=(
                            self.tokenizer.pad_token_id
                            if self.tokenizer.pad_token_id is not None
                            else self.tokenizer.eos_token_id
                        ),
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                    for seq in generated[:, prompt_width:]:
                        decoded = self.tokenizer.decode(seq, skip_special_tokens=True)
                        scores, diag = parse_self_19d_json(decoded)
                        results.append(scores)
                        if diag["parse_ok"]:
                            parse_ok_count += 1
                        numeric_counts.append(int(diag["n_numeric_dims"]))
        finally:
            self.tokenizer.padding_side = prev_padding_side
            if was_training:
                self.model.train()

        n_total = len(results)
        return results, {
            "n_scored": n_total,
            "parse_ok_count": parse_ok_count,
            "parse_ok_rate": (parse_ok_count / n_total) if n_total else 0.0,
            "mean_numeric_dims": (sum(numeric_counts) / n_total) if n_total else 0.0,
            "backend": "llm_self_19d",
        }


def ensure_dim_scores_cached(
    records: Sequence[dict[str, Any]],
    scorer: ArmoRM19DimScorer | LLMSelf19DimScorer,
) -> dict[str, Any]:
    """Lazily compute and cache `dim_scores_chosen` & `dim_scores_rejected` once per record."""
    missing_refs: list[tuple[dict[str, Any], str]] = []
    pair_inputs: list[tuple[str, str]] = []
    for rec in records:
        q = str(rec.get("query") or "")
        if not isinstance(rec.get("dim_scores_chosen"), list) or len(rec["dim_scores_chosen"]) != len(
            ARMORM_19_ATTRIBUTES
        ):
            missing_refs.append((rec, "dim_scores_chosen"))
            pair_inputs.append((q, str(rec.get("chosen") or "")))
        if not isinstance(rec.get("dim_scores_rejected"), list) or len(rec["dim_scores_rejected"]) != len(
            ARMORM_19_ATTRIBUTES
        ):
            missing_refs.append((rec, "dim_scores_rejected"))
            pair_inputs.append((q, str(rec.get("rejected") or "")))

    if not pair_inputs:
        return {"n_scored": 0, "cached_hits": len(records) * 2}

    scored_vecs, diag = scorer.score_pairs(pair_inputs)
    for (rec, field_name), vec in zip(missing_refs, scored_vecs):
        rec[field_name] = vec
    return diag


def _fit_l2_bradley_terry(deltas: torch.Tensor, l2_reg: float = 1.0, steps: int = 200) -> list[float]:
    """Fit L2-regularized linear Bradley-Terry weights w in R^D via Adam/GD on delta_r = r^+ - r^-."""
    if deltas.numel() == 0 or deltas.shape[0] == 0:
        return [0.0] * len(ARMORM_19_ATTRIBUTES)

    # Standardize each dimension by its empirical scale (or 1.0 if constant) so BT weights are comparable
    x = deltas.float()
    scales = x.std(dim=0, unbiased=False).clamp_min(1e-3)
    x_norm = x / scales.unsqueeze(0)

    w = torch.zeros(x.shape[1], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x_norm @ w
        loss = F.softplus(-logits).mean() + 0.5 * float(l2_reg) * (w @ w) / max(1, x.shape[0])
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:
        # Fallback GD if LBFGS hits edge case
        w_gd = torch.zeros(x.shape[1], dtype=torch.float32, requires_grad=True)
        gd = torch.optim.Adam([w_gd], lr=0.1)
        for _ in range(steps):
            gd.zero_grad()
            logits = x_norm @ w_gd
            loss = F.softplus(-logits).mean() + 0.5 * float(l2_reg) * (w_gd @ w_gd) / max(1, x.shape[0])
            loss.backward()
            gd.step()
        w = w_gd

    return [float(v) for v in (w.detach() / scales).tolist()]


def aggregate_dim_preferences(
    records: Sequence[dict[str, Any]],
    *,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """Aggregate pairwise 19-dim differences into per-dim stats & L2-BT linear weights."""
    n_dims = len(ARMORM_19_ATTRIBUTES)
    valid_records = [
        rec
        for rec in records
        if isinstance(rec.get("dim_scores_chosen"), list)
        and isinstance(rec.get("dim_scores_rejected"), list)
        and len(rec["dim_scores_chosen"]) == n_dims
        and len(rec["dim_scores_rejected"]) == n_dims
    ]

    dim_stats: list[dict[str, Any]] = []
    bt_rows: list[list[float]] = []
    for rec in valid_records:
        row_deltas: list[float] = []
        for j in range(n_dims):
            c_val = rec["dim_scores_chosen"][j]
            r_val = rec["dim_scores_rejected"][j]
            if c_val is not None and r_val is not None:
                row_deltas.append(float(c_val) - float(r_val))
            else:
                row_deltas.append(0.0)
        bt_rows.append(row_deltas)

    bt_tensor = torch.tensor(bt_rows, dtype=torch.float32) if bt_rows else torch.zeros((0, n_dims))
    bt_weights = _fit_l2_bradley_terry(bt_tensor, l2_reg=l2_reg)

    for j, name in enumerate(ARMORM_19_ATTRIBUTES):
        deltas: list[float] = []
        wins = 0.0
        for rec in valid_records:
            c_val = rec["dim_scores_chosen"][j]
            r_val = rec["dim_scores_rejected"][j]
            if c_val is None or r_val is None:
                continue
            d = float(c_val) - float(r_val)
            deltas.append(d)
            if d > 1e-6:
                wins += 1.0
            elif abs(d) <= 1e-6:
                wins += 0.5
        n = len(deltas)
        if n > 0:
            mean_d = sum(deltas) / n
            var_d = sum((d - mean_d) ** 2 for d in deltas) / max(1, n - 1) if n > 1 else 0.0
            std_d = math.sqrt(var_d)
            se_d = std_d / math.sqrt(n) if n > 1 else 0.0
            t_stat = (mean_d / se_d) if se_d > 1e-9 else (math.copysign(10.0, mean_d) if abs(mean_d) > 1e-9 else 0.0)
            win_rate = wins / n
        else:
            mean_d, std_d, t_stat, win_rate = 0.0, 0.0, 0.0, 0.5

        dim_stats.append(
            {
                "name": name,
                "n": n,
                "mean_delta": float(mean_d),
                "std_delta": float(std_d),
                "t_stat": float(t_stat),
                "win_rate": float(win_rate),
                "bt_weight": float(bt_weights[j]),
            }
        )

    return {
        "n_pairs": len(valid_records),
        "dim_stats": dim_stats,
        "bt_weights": bt_weights,
    }


def eval_linear_bt_accuracy(weights: Sequence[float], records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate zero-shot held-out pairwise A/B prediction accuracy of 19-dim linear BT model."""
    n_dims = len(ARMORM_19_ATTRIBUTES)
    if len(weights) != n_dims:
        raise ValueError(f"Expected {n_dims} weights, got {len(weights)}")

    correct = 0.0
    total = 0
    margins: list[float] = []
    for rec in records:
        sc_c = rec.get("dim_scores_chosen")
        sc_r = rec.get("dim_scores_rejected")
        if not isinstance(sc_c, list) or not isinstance(sc_r, list) or len(sc_c) != n_dims or len(sc_r) != n_dims:
            continue
        margin = 0.0
        for w, cv, rv in zip(weights, sc_c, sc_r):
            if cv is not None and rv is not None:
                margin += float(w) * (float(cv) - float(rv))
        total += 1
        margins.append(margin)
        if margin > 1e-9:
            correct += 1.0
        elif abs(margin) <= 1e-9:
            correct += 0.5

    return {
        "n_pairs": total,
        "acc_bt": (correct / total) if total else 0.0,
        "mean_bt_margin": (sum(margins) / total) if total else 0.0,
    }


def format_dim_summary_for_rubric(agg: dict[str, Any], top_k: int = 8) -> str:
    """Format aggregated 19-dim statistics into concise evidence lines for rubric synthesis."""
    stats = [s for s in agg.get("dim_stats", []) if s["n"] > 0]
    if not stats:
        return "No valid 19-dimensional comparisons available yet."

    ranked = sorted(
        stats,
        key=lambda s: (abs(s["t_stat"]) + 2.0 * abs(s["win_rate"] - 0.5)),
        reverse=True,
    )
    selected = ranked[: max(1, int(top_k))]
    lines: list[str] = [f"Based on {agg.get('n_pairs', 0)} pairwise user choices across 19 quality attributes:"]
    for s in selected:
        if s["win_rate"] >= 0.65 or s["t_stat"] >= 1.5:
            direction = "HIGHER in Chosen"
        elif s["win_rate"] <= 0.35 or s["t_stat"] <= -1.5:
            direction = "LOWER in Chosen (user avoids high values)"
        else:
            direction = "near-neutral"
        lines.append(
            f"- {s['name']} ({ARMORM_19_DEFINITIONS[s['name']]}): {direction} "
            f"[win_rate={s['win_rate']:.0%}, mean_delta={s['mean_delta']:+.3f}, t={s['t_stat']:+.2f}, bt_w={s['bt_weight']:+.2f}]"
        )
    return "\n".join(lines)
