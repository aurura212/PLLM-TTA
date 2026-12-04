"""Isolated Choice-SDPO package: zero-critique preference rubric induction and
asymmetric rubric-weighted matrix exploration.
"""

from __future__ import annotations

from choice_sdpo.explorer import (
    EXPLORATION_MODES,
    RubricConstrainedExplorer,
    build_orthogonal_projector,
    sherman_morrison_update,
)
from choice_sdpo.rubric import (
    CHOICE_INDUCTION_MODES,
    ChoiceRubricMemory,
    build_choice_m3_messages,
    build_choice_note_messages,
    build_interval_update_rounds,
    consolidate_rubric_output,
    extract_choice_style_notes_batch,
    generate_choice_rubric_update,
)

__all__ = [
    "CHOICE_INDUCTION_MODES",
    "ChoiceRubricMemory",
    "EXPLORATION_MODES",
    "RubricConstrainedExplorer",
    "build_choice_m3_messages",
    "build_choice_note_messages",
    "build_interval_update_rounds",
    "build_orthogonal_projector",
    "consolidate_rubric_output",
    "extract_choice_style_notes_batch",
    "generate_choice_rubric_update",
    "sherman_morrison_update",
]
