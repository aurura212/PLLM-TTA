"""Pref-SDPO: Distillability-Compiled Topic-Agnostic Preference Self-Distillation."""

from __future__ import annotations

__version__ = "0.1.0"

from pref_sdpo.templates import BACKBONE_REGISTRY, align_response, infer_model_family, load_backbone

__all__ = [
    "__version__",
    "BACKBONE_REGISTRY",
    "align_response",
    "infer_model_family",
    "load_backbone",
]
