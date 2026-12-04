"""Exploration strategies for Choice-SDPO:
  - rc_explore       : v1 Asymmetric Rubric-Weighted Matrix Explorer (RC-Explore)
  - unconstrained    : standard on-policy distinct pair sampling
  - disagree_explore : v2 BALD / Query-by-Committee Hypothesis-Disambiguating Explorer
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch

from tta_sdpo.diag_teacher import align_response, teacher_user
from tta_sdpo.lora import disable_lora
from tta_sdpo.losses import sequence_mean_logprob
from tta_sdpo.stage1b0 import sample_rollouts

EXPLORATION_MODES = ("rc_explore", "unconstrained", "disagree_explore")

RUBRIC_EXPLORE_SUFFIX = (
    "\n\nExplore a fresh, distinct angle or framing while strictly obeying every preference rule above."
)


def build_orthogonal_projector(hidden_size: int, proj_dim: int = 256, seed: int = 42) -> torch.Tensor:
    """Deterministically construct a column-orthonormal projection matrix [H, d] on CPU."""
    if hidden_size < 1 or proj_dim < 1:
        raise ValueError(f"Invalid projector shape: hidden_size={hidden_size}, proj_dim={proj_dim}")
    d = min(int(proj_dim), int(hidden_size))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn(int(hidden_size), d, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat, mode="reduced")
    signs = torch.where(torch.diag(r) >= 0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).contiguous()


def sherman_morrison_update(
    v_inv: torch.Tensor,
    delta: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Exact rank-1 inverse update: (V + weight * delta @ delta^T)^{-1} in float64."""
    w = float(weight)
    if w <= 0.0:
        return v_inv
    vec = delta.detach().to(device="cpu", dtype=torch.float64).view(-1)
    if float(torch.linalg.vector_norm(vec)) < 1e-12:
        return v_inv
    base = v_inv.detach().to(device="cpu", dtype=torch.float64)
    u = base @ vec
    denom = 1.0 + w * float(vec @ u)
    if denom <= 1e-12:
        return base
    updated = base - (w / denom) * torch.outer(u, u)
    return 0.5 * (updated + updated.T)


def _sigmoid(x: float) -> float:
    clamped = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _binary_entropy(p: float) -> float:
    q = min(1.0 - 1e-9, max(1e-9, float(p)))
    return -q * math.log(q) - (1.0 - q) * math.log(1.0 - q)


@dataclass
class RubricConstrainedExplorer:
    """Maintains precision matrix V_t^{-1} and selects rubric-compliant novel Arm 2 rollouts."""

    proj_dim: int = 256
    lambda_reg: float = 1.0
    gamma_ok: float = 1.0
    gamma_bad: float = 5.0
    gate_kappa: float = 10.0
    feasible_margin: float = 0.05
    rubric_floor: float = 0.0
    n_candidates: int = 4
    arm1_temp: float = 0.7
    arm1_top_p: float = 0.9
    guided_temp: float = 0.9
    onpolicy_temp: float = 0.95
    exp_top_p: float = 0.95
    include_eos: bool = True
    seed: int = 42

    v_inv: torch.Tensor | None = None
    proj_matrix: torch.Tensor | None = None
    updates_ok: int = 0
    updates_bad: int = 0

    def ensure_initialized(self, hidden_size: int) -> None:
        if hidden_size < 1:
            raise ValueError(f"Invalid hidden_size={hidden_size}")
        if self.proj_matrix is not None and self.proj_matrix.shape[0] == hidden_size and self.v_inv is not None:
            return
        self.proj_matrix = build_orthogonal_projector(hidden_size, self.proj_dim, seed=self.seed)
        d = int(self.proj_matrix.shape[1])
        self.v_inv = (1.0 / max(1e-6, float(self.lambda_reg))) * torch.eye(d, dtype=torch.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "explorer_type": "rc_explore",
            "proj_dim": int(self.proj_dim),
            "lambda_reg": float(self.lambda_reg),
            "gamma_ok": float(self.gamma_ok),
            "gamma_bad": float(self.gamma_bad),
            "gate_kappa": float(self.gate_kappa),
            "feasible_margin": float(self.feasible_margin),
            "rubric_floor": float(self.rubric_floor),
            "n_candidates": int(self.n_candidates),
            "arm1_temp": float(self.arm1_temp),
            "arm1_top_p": float(self.arm1_top_p),
            "guided_temp": float(self.guided_temp),
            "onpolicy_temp": float(self.onpolicy_temp),
            "exp_top_p": float(self.exp_top_p),
            "include_eos": bool(self.include_eos),
            "seed": int(self.seed),
            "updates_ok": int(self.updates_ok),
            "updates_bad": int(self.updates_bad),
            "v_inv": self.v_inv.cpu() if self.v_inv is not None else None,
            "proj_matrix": self.proj_matrix.cpu() if self.proj_matrix is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RubricConstrainedExplorer":
        obj = cls(
            proj_dim=int(payload.get("proj_dim", 256)),
            lambda_reg=float(payload.get("lambda_reg", 1.0)),
            gamma_ok=float(payload.get("gamma_ok", 1.0)),
            gamma_bad=float(payload.get("gamma_bad", 5.0)),
            gate_kappa=float(payload.get("gate_kappa", 10.0)),
            feasible_margin=float(payload.get("feasible_margin", 0.05)),
            rubric_floor=float(payload.get("rubric_floor", 0.0)),
            n_candidates=int(payload.get("n_candidates", 4)),
            arm1_temp=float(payload.get("arm1_temp", 0.7)),
            arm1_top_p=float(payload.get("arm1_top_p", 0.9)),
            guided_temp=float(payload.get("guided_temp", 0.9)),
            onpolicy_temp=float(payload.get("onpolicy_temp", 0.95)),
            exp_top_p=float(payload.get("exp_top_p", 0.95)),
            include_eos=bool(payload.get("include_eos", True)),
            seed=int(payload.get("seed", 42)),
            updates_ok=int(payload.get("updates_ok", 0)),
            updates_bad=int(payload.get("updates_bad", 0)),
        )
        v_inv = payload.get("v_inv")
        proj = payload.get("proj_matrix")
        if isinstance(v_inv, torch.Tensor):
            obj.v_inv = v_inv.detach().to(device="cpu", dtype=torch.float64)
        if isinstance(proj, torch.Tensor):
            obj.proj_matrix = proj.detach().to(device="cpu", dtype=torch.float32)
        return obj

    def _forward_with_state(self, model, input_ids: torch.Tensor):
        try:
            out = model(input_ids=input_ids, use_cache=False, output_hidden_states=True)
        except TypeError:
            out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0]
        hidden_states = getattr(out, "hidden_states", None)
        if hidden_states:
            state_seq = hidden_states[-1][0]
        else:
            state_seq = logits
        return logits, state_seq

    def _project_embedding(self, state_seq: torch.Tensor, start: int, resp_len: int) -> torch.Tensor:
        span = state_seq[start : start + resp_len]
        if span.shape[0] == 0:
            span = state_seq[-1:]
        pooled = span.detach().float().mean(dim=0).cpu()
        self.ensure_initialized(int(pooled.shape[0]))
        assert self.proj_matrix is not None
        proj = pooled @ self.proj_matrix
        norm = torch.linalg.vector_norm(proj)
        if float(norm) > 1e-12:
            proj = proj / norm
        return proj.to(dtype=torch.float64)

    def mahalanobis_novelty(self, phi_cand: torch.Tensor, phi_ref: torch.Tensor) -> float:
        if self.v_inv is None:
            raise RuntimeError("Explorer precision matrix is not initialized")
        delta = (phi_cand - phi_ref).to(device="cpu", dtype=torch.float64).view(-1)
        val = float(delta @ (self.v_inv @ delta))
        return math.sqrt(max(0.0, val))

    @torch.no_grad()
    def score_and_embed_candidates(
        self,
        model,
        tokenizer,
        query: str,
        rubric: str,
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Score candidates with frozen base log-likelihood ratio s_rubric and extract phi(c)."""
        device = next(model.parameters()).device
        has_rubric = bool(rubric and rubric.strip())
        t_user = teacher_user(query, guideline=rubric, mode="guideline_induced") if has_rubric else ""
        was_training = model.training
        model.eval()
        results: list[dict[str, Any]] = []
        try:
            with disable_lora(model):
                for item in candidates:
                    text = (item.get("text") or "").strip()
                    if not text:
                        continue
                    try:
                        stu_aligned = align_response(tokenizer, query, text, include_eos=self.include_eos)
                    except AssertionError:
                        continue
                    stu_ids = torch.tensor([stu_aligned["full_ids"]], dtype=torch.long, device=device)
                    stu_logits, stu_state = self._forward_with_state(model, stu_ids)
                    lp_base = float(
                        sequence_mean_logprob(
                            stu_logits[stu_aligned["logit_start"] : stu_aligned["logit_end"]],
                            stu_aligned["response_ids"],
                        )
                    )
                    phi = self._project_embedding(
                        stu_state, stu_aligned["start"], len(stu_aligned["response_ids"])
                    )
                    s_rubric = 0.0
                    if has_rubric:
                        try:
                            tea_aligned = align_response(tokenizer, t_user, text, include_eos=self.include_eos)
                            tea_ids = torch.tensor([tea_aligned["full_ids"]], dtype=torch.long, device=device)
                            tea_logits, _ = self._forward_with_state(model, tea_ids)
                            lp_tea = float(
                                sequence_mean_logprob(
                                    tea_logits[tea_aligned["logit_start"] : tea_aligned["logit_end"]],
                                    tea_aligned["response_ids"],
                                )
                            )
                            s_rubric = lp_tea - lp_base
                        except AssertionError:
                            s_rubric = 0.0
                    results.append(
                        {
                            "text": text,
                            "source": item.get("source", "unknown"),
                            "phi": phi,
                            "s_rubric": float(s_rubric),
                            "lp_base": float(lp_base),
                        }
                    )
        finally:
            if was_training:
                model.train()
        return results

    def select_exploration_arm(
        self,
        arm1_info: dict[str, Any],
        cand_infos: list[dict[str, Any]],
        *,
        has_rubric: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Apply asymmetric damping on violating candidates and pick weighted novel Arm 2."""
        self.ensure_initialized(int(arm1_info["phi"].shape[0]))
        distinct = [c for c in cand_infos if c["text"] != arm1_info["text"]]
        if not distinct:
            distinct = list(cand_infos)
        if not distinct:
            raise ValueError("Cannot select exploration arm from empty candidate list")

        violating: list[dict[str, Any]] = []
        feasible: list[dict[str, Any]] = []
        fallback_used = False

        if has_rubric:
            for c in distinct:
                if c["s_rubric"] < self.rubric_floor:
                    violating.append(c)
                    delta_bad = c["phi"] - arm1_info["phi"]
                    assert self.v_inv is not None
                    self.v_inv = sherman_morrison_update(self.v_inv, delta_bad, self.gamma_bad)
                    self.updates_bad += 1

            threshold = max(float(self.rubric_floor), float(arm1_info["s_rubric"]) - float(self.feasible_margin))
            feasible = [c for c in distinct if c["s_rubric"] >= threshold]
            if not feasible:
                fallback_used = True
                best = max(distinct, key=lambda c: c["s_rubric"])
                best_novelty = self.mahalanobis_novelty(best["phi"], arm1_info["phi"])
                best_w_pref = _sigmoid(self.gate_kappa * best["s_rubric"])
            else:
                for c in feasible:
                    c["novelty"] = self.mahalanobis_novelty(c["phi"], arm1_info["phi"])
                    c["w_pref"] = _sigmoid(self.gate_kappa * c["s_rubric"])
                    c["explore_score"] = c["w_pref"] * c["novelty"]
                best = max(feasible, key=lambda c: c["explore_score"])
                best_novelty = float(best["novelty"])
                best_w_pref = float(best["w_pref"])
        else:
            feasible = list(distinct)
            for c in feasible:
                c["novelty"] = self.mahalanobis_novelty(c["phi"], arm1_info["phi"])
                c["w_pref"] = 1.0
                c["explore_score"] = c["novelty"]
            best = max(feasible, key=lambda c: c["explore_score"])
            best_novelty = float(best["novelty"])
            best_w_pref = 1.0

        assert self.v_inv is not None
        self.v_inv = sherman_morrison_update(self.v_inv, best["phi"] - arm1_info["phi"], self.gamma_ok)
        self.updates_ok += 1

        filtered_out = [c for c in distinct if c not in feasible]
        filtered_mean = (
            sum(c["s_rubric"] for c in filtered_out) / len(filtered_out) if filtered_out else None
        )
        telemetry = {
            "n_candidates": len(distinct),
            "n_feasible": len(feasible),
            "n_filtered_conflict": len(filtered_out),
            "n_violating_damped": len(violating),
            "fallback_used": fallback_used,
            "s_rubric_arm1": float(arm1_info["s_rubric"]),
            "s_rubric_arm2": float(best["s_rubric"]),
            "s_rubric_filtered_mean": float(filtered_mean) if filtered_mean is not None else None,
            "w_pref_arm2": float(best_w_pref),
            "novelty_arm2": float(best_novelty),
            "r2_source": str(best.get("source", "unknown")),
            "v_updates_ok": int(self.updates_ok),
            "v_updates_bad": int(self.updates_bad),
        }
        return best, telemetry

    def generate_dual_arms(
        self,
        model,
        tokenizer,
        query: str,
        current_rubric: str,
        *,
        max_new_tokens: int = 128,
        committee: Sequence[dict[str, Any]] = (),
    ) -> tuple[str, str, dict[str, Any]]:
        """Generate Arm 1 (exploitation) and Arm 2 (rubric-constrained matrix exploration)."""
        r1 = sample_rollouts(
            model,
            tokenizer,
            query,
            num_return_sequences=1,
            temperature=self.arm1_temp,
            top_p=self.arm1_top_p,
            max_new_tokens=max_new_tokens,
            use_base=False,
        )[0].strip()

        has_rubric = bool(current_rubric and current_rubric.strip())
        raw_candidates: list[dict[str, str]] = []
        if has_rubric:
            n_guided = max(1, int(self.n_candidates) // 2)
            n_onpolicy = max(1, int(self.n_candidates) - n_guided)
            explore_prompt = (
                teacher_user(query, guideline=current_rubric, mode="guideline_induced")
                + RUBRIC_EXPLORE_SUFFIX
            )
            guided_texts = sample_rollouts(
                model,
                tokenizer,
                explore_prompt,
                num_return_sequences=n_guided,
                temperature=self.guided_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=True,
            )
            for txt in guided_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "rubric_guided"})

            onpol_texts = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=n_onpolicy,
                temperature=self.onpolicy_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            for txt in onpol_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "onpolicy"})
        else:
            cold_texts = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=max(2, int(self.n_candidates)),
                temperature=self.guided_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            for txt in cold_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "cold_start"})

        deduped: list[dict[str, str]] = []
        seen_texts = {r1} if r1 else set()
        for item in raw_candidates:
            if item["text"] not in seen_texts:
                seen_texts.add(item["text"])
                deduped.append(item)

        if not deduped:
            alt = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=1,
                temperature=1.05,
                top_p=0.98,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )[0].strip()
            if alt:
                deduped.append({"text": alt, "source": "onpolicy_retry"})

        if not r1 and deduped:
            r1 = deduped[0]["text"]
        if not deduped and r1:
            return r1, r1, {
                "n_candidates": 0,
                "n_feasible": 0,
                "n_filtered_conflict": 0,
                "n_violating_damped": 0,
                "fallback_used": True,
                "s_rubric_arm1": 0.0,
                "s_rubric_arm2": 0.0,
                "s_rubric_filtered_mean": None,
                "w_pref_arm2": 1.0,
                "novelty_arm2": 0.0,
                "r2_source": "degenerate_fallback",
                "v_updates_ok": int(self.updates_ok),
                "v_updates_bad": int(self.updates_bad),
            }

        scored = self.score_and_embed_candidates(
            model,
            tokenizer,
            query,
            current_rubric,
            [{"text": r1, "source": "arm1"}] + deduped,
        )
        if len(scored) < 2:
            r2 = deduped[0]["text"]
            return r1, r2, {
                "n_candidates": len(deduped),
                "n_feasible": len(deduped),
                "n_filtered_conflict": 0,
                "n_violating_damped": 0,
                "fallback_used": True,
                "s_rubric_arm1": 0.0,
                "s_rubric_arm2": 0.0,
                "s_rubric_filtered_mean": None,
                "w_pref_arm2": 1.0,
                "novelty_arm2": 0.0,
                "r2_source": deduped[0]["source"],
                "v_updates_ok": int(self.updates_ok),
                "v_updates_bad": int(self.updates_bad),
            }

        arm1_info = scored[0]
        cand_infos = scored[1:]
        best, telemetry = self.select_exploration_arm(arm1_info, cand_infos, has_rubric=has_rubric)
        return arm1_info["text"], best["text"], telemetry


@dataclass
class DisagreementExplorer:
    """Cut 2: BALD / Query-by-Committee hypothesis-disambiguating explorer (zero confirmation bias).

    No `rubric_floor` conflict filtering and no `gamma_bad` damping.
    """

    proj_dim: int = 256
    lambda_reg: float = 1.0
    gamma_ok: float = 1.0
    verify_gamma: float = 5.0
    novelty_tie_weight: float = 0.1
    n_candidates: int = 4
    arm1_temp: float = 0.7
    arm1_top_p: float = 0.9
    guided_temp: float = 0.85
    onpolicy_temp: float = 0.95
    exp_top_p: float = 0.95
    include_eos: bool = True
    seed: int = 42

    v_inv: torch.Tensor | None = None
    proj_matrix: torch.Tensor | None = None
    updates_ok: int = 0

    def ensure_initialized(self, hidden_size: int) -> None:
        if hidden_size < 1:
            raise ValueError(f"Invalid hidden_size={hidden_size}")
        if self.proj_matrix is not None and self.proj_matrix.shape[0] == hidden_size and self.v_inv is not None:
            return
        self.proj_matrix = build_orthogonal_projector(hidden_size, self.proj_dim, seed=self.seed)
        d = int(self.proj_matrix.shape[1])
        self.v_inv = (1.0 / max(1e-6, float(self.lambda_reg))) * torch.eye(d, dtype=torch.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "explorer_type": "disagree_explore",
            "proj_dim": int(self.proj_dim),
            "lambda_reg": float(self.lambda_reg),
            "gamma_ok": float(self.gamma_ok),
            "verify_gamma": float(self.verify_gamma),
            "novelty_tie_weight": float(self.novelty_tie_weight),
            "n_candidates": int(self.n_candidates),
            "arm1_temp": float(self.arm1_temp),
            "arm1_top_p": float(self.arm1_top_p),
            "guided_temp": float(self.guided_temp),
            "onpolicy_temp": float(self.onpolicy_temp),
            "exp_top_p": float(self.exp_top_p),
            "include_eos": bool(self.include_eos),
            "seed": int(self.seed),
            "updates_ok": int(self.updates_ok),
            "v_inv": self.v_inv.cpu() if self.v_inv is not None else None,
            "proj_matrix": self.proj_matrix.cpu() if self.proj_matrix is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DisagreementExplorer":
        obj = cls(
            proj_dim=int(payload.get("proj_dim", 256)),
            lambda_reg=float(payload.get("lambda_reg", 1.0)),
            gamma_ok=float(payload.get("gamma_ok", 1.0)),
            verify_gamma=float(payload.get("verify_gamma", 5.0)),
            novelty_tie_weight=float(payload.get("novelty_tie_weight", 0.1)),
            n_candidates=int(payload.get("n_candidates", 4)),
            arm1_temp=float(payload.get("arm1_temp", 0.7)),
            arm1_top_p=float(payload.get("arm1_top_p", 0.9)),
            guided_temp=float(payload.get("guided_temp", 0.85)),
            onpolicy_temp=float(payload.get("onpolicy_temp", 0.95)),
            exp_top_p=float(payload.get("exp_top_p", 0.95)),
            include_eos=bool(payload.get("include_eos", True)),
            seed=int(payload.get("seed", 42)),
            updates_ok=int(payload.get("updates_ok", 0)),
        )
        v_inv = payload.get("v_inv")
        proj = payload.get("proj_matrix")
        if isinstance(v_inv, torch.Tensor):
            obj.v_inv = v_inv.detach().to(device="cpu", dtype=torch.float64)
        if isinstance(proj, torch.Tensor):
            obj.proj_matrix = proj.detach().to(device="cpu", dtype=torch.float32)
        return obj

    def _forward_with_state(self, model, input_ids: torch.Tensor):
        try:
            out = model(input_ids=input_ids, use_cache=False, output_hidden_states=True)
        except TypeError:
            out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0]
        hidden_states = getattr(out, "hidden_states", None)
        state_seq = hidden_states[-1][0] if hidden_states else logits
        return logits, state_seq

    def _project_embedding(self, state_seq: torch.Tensor, start: int, resp_len: int) -> torch.Tensor:
        span = state_seq[start : start + resp_len]
        if span.shape[0] == 0:
            span = state_seq[-1:]
        pooled = span.detach().float().mean(dim=0).cpu()
        self.ensure_initialized(int(pooled.shape[0]))
        assert self.proj_matrix is not None
        proj = pooled @ self.proj_matrix
        norm = torch.linalg.vector_norm(proj)
        if float(norm) > 1e-12:
            proj = proj / norm
        return proj.to(dtype=torch.float64)

    def mahalanobis_novelty(self, phi_cand: torch.Tensor, phi_ref: torch.Tensor) -> float:
        if self.v_inv is None:
            raise RuntimeError("Explorer precision matrix is not initialized")
        delta = (phi_cand - phi_ref).to(device="cpu", dtype=torch.float64).view(-1)
        val = float(delta @ (self.v_inv @ delta))
        return math.sqrt(max(0.0, val))

    @torch.no_grad()
    def score_and_embed_candidates(
        self,
        model,
        tokenizer,
        query: str,
        committee: Sequence[dict[str, Any]],
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Score candidates under frozen base and every committee hypothesis rubric."""
        device = next(model.parameters()).device
        rubric_list = [str(c.get("rubric") or "").strip() for c in committee if str(c.get("rubric") or "").strip()]
        t_users = [
            teacher_user(query, guideline=rb, mode="guideline_induced") for rb in rubric_list
        ]

        was_training = model.training
        model.eval()
        results: list[dict[str, Any]] = []
        try:
            with disable_lora(model):
                for item in candidates:
                    text = (item.get("text") or "").strip()
                    if not text:
                        continue
                    try:
                        stu_aligned = align_response(tokenizer, query, text, include_eos=self.include_eos)
                    except AssertionError:
                        continue
                    stu_ids = torch.tensor([stu_aligned["full_ids"]], dtype=torch.long, device=device)
                    stu_logits, stu_state = self._forward_with_state(model, stu_ids)
                    lp_base = float(
                        sequence_mean_logprob(
                            stu_logits[stu_aligned["logit_start"] : stu_aligned["logit_end"]],
                            stu_aligned["response_ids"],
                        )
                    )
                    phi = self._project_embedding(
                        stu_state, stu_aligned["start"], len(stu_aligned["response_ids"])
                    )
                    s_rubrics: list[float] = []
                    for tu in t_users:
                        try:
                            tea_aligned = align_response(tokenizer, tu, text, include_eos=self.include_eos)
                            tea_ids = torch.tensor([tea_aligned["full_ids"]], dtype=torch.long, device=device)
                            tea_logits, _ = self._forward_with_state(model, tea_ids)
                            lp_tea = float(
                                sequence_mean_logprob(
                                    tea_logits[tea_aligned["logit_start"] : tea_aligned["logit_end"]],
                                    tea_aligned["response_ids"],
                                )
                            )
                            s_rubrics.append(lp_tea - lp_base)
                        except AssertionError:
                            s_rubrics.append(0.0)
                    results.append(
                        {
                            "text": text,
                            "source": item.get("source", "unknown"),
                            "phi": phi,
                            "s_rubrics": s_rubrics,
                            "s_rubric": s_rubrics[0] if s_rubrics else 0.0,
                            "lp_base": float(lp_base),
                        }
                    )
        finally:
            if was_training:
                model.train()
        return results

    def select_exploration_arm(
        self,
        arm1_info: dict[str, Any],
        cand_infos: list[dict[str, Any]],
        *,
        committee: Sequence[dict[str, Any]] = (),
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Select Arm 2 by BALD disagreement (|H|>=2), boundary uncertainty (|H|==1), or novelty (|H|==0)."""
        self.ensure_initialized(int(arm1_info["phi"].shape[0]))
        distinct = [c for c in cand_infos if c["text"] != arm1_info["text"]]
        if not distinct:
            distinct = list(cand_infos)
        if not distinct:
            raise ValueError("Cannot select exploration arm from empty candidate list")

        n_comm = len(committee)
        weights = [max(0.0, float(m.get("weight", 1.0))) for m in committee]
        w_sum = sum(weights)
        norm_weights = ([w / w_sum for w in weights] if w_sum > 0 else [1.0 / n_comm] * n_comm) if n_comm > 0 else []

        if n_comm >= 2:
            regime = "disagreement"
        elif n_comm == 1:
            regime = "boundary"
        else:
            regime = "cold_start"

        arm1_rubrics = arm1_info.get("s_rubrics") or ([arm1_info.get("s_rubric", 0.0)] if n_comm > 0 else [])

        for c in distinct:
            nov = self.mahalanobis_novelty(c["phi"], arm1_info["phi"])
            c["novelty"] = nov
            cand_rubrics = c.get("s_rubrics") or ([c.get("s_rubric", 0.0)] if n_comm > 0 else [])

            if regime == "disagreement":
                p_list = [
                    _sigmoid(self.verify_gamma * (float(cand_rubrics[m]) - float(arm1_rubrics[m])))
                    for m in range(min(n_comm, len(cand_rubrics), len(arm1_rubrics)))
                ]
                if len(p_list) >= 2:
                    used_w = norm_weights[: len(p_list)]
                    used_w_sum = sum(used_w) or 1.0
                    used_w = [w / used_w_sum for w in used_w]
                    p_bar = sum(w * p for w, p in zip(used_w, p_list))
                    bald = max(0.0, _binary_entropy(p_bar) - sum(w * _binary_entropy(p) for w, p in zip(used_w, p_list)))
                    c["bald"] = float(bald)
                    c["p_committee"] = float(p_bar)
                    c["explore_score"] = (bald + 1e-6) * (1.0 + float(self.novelty_tie_weight) * nov)
                else:
                    c["bald"] = 0.0
                    c["p_committee"] = 0.5
                    c["explore_score"] = nov
            elif regime == "boundary":
                p1 = _sigmoid(self.verify_gamma * (float(cand_rubrics[0]) - float(arm1_rubrics[0])))
                boundary_u = max(1e-3, 1.0 - 2.0 * abs(p1 - 0.5))
                c["bald"] = 0.0
                c["p_committee"] = float(p1)
                c["explore_score"] = boundary_u * max(1e-3, nov)
            else:
                c["bald"] = 0.0
                c["p_committee"] = 0.5
                c["explore_score"] = nov

        best = max(distinct, key=lambda c: c["explore_score"])
        assert self.v_inv is not None
        self.v_inv = sherman_morrison_update(self.v_inv, best["phi"] - arm1_info["phi"], self.gamma_ok)
        self.updates_ok += 1

        telemetry = {
            "explore_regime": regime,
            "committee_size": int(n_comm),
            "n_candidates": len(distinct),
            "n_feasible": len(distinct),
            "n_filtered_conflict": 0,
            "n_violating_damped": 0,
            "fallback_used": False,
            "s_rubric_arm1": float(arm1_rubrics[0]) if arm1_rubrics else 0.0,
            "s_rubric_arm2": float((best.get("s_rubrics") or [best.get("s_rubric", 0.0)])[0]) if n_comm > 0 else 0.0,
            "s_rubric_filtered_mean": None,
            "w_pref_arm2": 1.0,
            "bald_arm2": float(best.get("bald", 0.0)),
            "p_committee_arm2": float(best.get("p_committee", 0.5)),
            "novelty_arm2": float(best.get("novelty", 0.0)),
            "r2_source": str(best.get("source", "unknown")),
            "v_updates_ok": int(self.updates_ok),
            "v_updates_bad": 0,
        }
        return best, telemetry

    def generate_dual_arms(
        self,
        model,
        tokenizer,
        query: str,
        current_rubric: str,
        *,
        max_new_tokens: int = 128,
        committee: Sequence[dict[str, Any]] = (),
    ) -> tuple[str, str, dict[str, Any]]:
        """Generate Arm 1 (current LoRA) and unbiased Arm 2 via BALD / boundary / novelty."""
        r1 = sample_rollouts(
            model,
            tokenizer,
            query,
            num_return_sequences=1,
            temperature=self.arm1_temp,
            top_p=self.arm1_top_p,
            max_new_tokens=max_new_tokens,
            use_base=False,
        )[0].strip()

        active_committee = [dict(c) for c in committee if str(c.get("rubric") or "").strip()]
        if not active_committee and current_rubric and current_rubric.strip():
            active_committee = [{"rubric": current_rubric.strip(), "weight": 1.0}]

        n_total = max(2, int(self.n_candidates))
        raw_candidates: list[dict[str, str]] = []

        if len(active_committee) >= 2:
            for idx, member in enumerate(active_committee[:2]):
                tu = teacher_user(query, guideline=member["rubric"], mode="guideline_induced")
                txt = sample_rollouts(
                    model,
                    tokenizer,
                    tu,
                    num_return_sequences=1,
                    temperature=self.guided_temp,
                    top_p=self.exp_top_p,
                    max_new_tokens=max_new_tokens,
                    use_base=True,
                )[0].strip()
                if txt:
                    raw_candidates.append({"text": txt, "source": f"rubric_guided_{idx}"})
            n_onpolicy = max(1, n_total - len(raw_candidates))
            onpol_texts = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=n_onpolicy,
                temperature=self.onpolicy_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            for txt in onpol_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "onpolicy"})
        elif len(active_committee) == 1:
            tu = teacher_user(query, guideline=active_committee[0]["rubric"], mode="guideline_induced")
            guided_txt = sample_rollouts(
                model,
                tokenizer,
                tu,
                num_return_sequences=1,
                temperature=self.guided_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=True,
            )[0].strip()
            if guided_txt:
                raw_candidates.append({"text": guided_txt, "source": "rubric_guided_0"})
            onpol_texts = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=max(1, n_total - 1),
                temperature=self.onpolicy_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            for txt in onpol_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "onpolicy"})
        else:
            cold_texts = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=n_total,
                temperature=self.onpolicy_temp,
                top_p=self.exp_top_p,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )
            for txt in cold_texts:
                if txt and txt.strip():
                    raw_candidates.append({"text": txt.strip(), "source": "cold_start"})

        deduped: list[dict[str, str]] = []
        seen_texts = {r1} if r1 else set()
        for item in raw_candidates:
            if item["text"] not in seen_texts:
                seen_texts.add(item["text"])
                deduped.append(item)

        if not deduped:
            alt = sample_rollouts(
                model,
                tokenizer,
                query,
                num_return_sequences=1,
                temperature=1.05,
                top_p=0.98,
                max_new_tokens=max_new_tokens,
                use_base=False,
            )[0].strip()
            if alt:
                deduped.append({"text": alt, "source": "onpolicy_retry"})

        if not r1 and deduped:
            r1 = deduped[0]["text"]
        if not deduped and r1:
            return r1, r1, {
                "explore_regime": "degenerate_fallback",
                "committee_size": len(active_committee),
                "n_candidates": 0,
                "n_feasible": 0,
                "n_filtered_conflict": 0,
                "n_violating_damped": 0,
                "fallback_used": True,
                "s_rubric_arm1": 0.0,
                "s_rubric_arm2": 0.0,
                "s_rubric_filtered_mean": None,
                "w_pref_arm2": 1.0,
                "bald_arm2": 0.0,
                "p_committee_arm2": 0.5,
                "novelty_arm2": 0.0,
                "r2_source": "degenerate_fallback",
                "v_updates_ok": int(self.updates_ok),
                "v_updates_bad": 0,
            }

        scored = self.score_and_embed_candidates(
            model,
            tokenizer,
            query,
            active_committee,
            [{"text": r1, "source": "arm1"}] + deduped,
        )
        if len(scored) < 2:
            r2 = deduped[0]["text"]
            return r1, r2, {
                "explore_regime": "fallback_short",
                "committee_size": len(active_committee),
                "n_candidates": len(deduped),
                "n_feasible": len(deduped),
                "n_filtered_conflict": 0,
                "n_violating_damped": 0,
                "fallback_used": True,
                "s_rubric_arm1": 0.0,
                "s_rubric_arm2": 0.0,
                "s_rubric_filtered_mean": None,
                "w_pref_arm2": 1.0,
                "bald_arm2": 0.0,
                "p_committee_arm2": 0.5,
                "novelty_arm2": 0.0,
                "r2_source": deduped[0]["source"],
                "v_updates_ok": int(self.updates_ok),
                "v_updates_bad": 0,
            }

        arm1_info = scored[0]
        cand_infos = scored[1:]
        best, telemetry = self.select_exploration_arm(
            arm1_info, cand_infos, committee=active_committee
        )
        return arm1_info["text"], best["text"], telemetry
