"""Choose the next teaching move from the diagnosis and the student profile (owner: Laura).

Rule-based on purpose: transparent, easy to explain in the report, and easy to ablate.
Escalation ladder (scaffolding): each consecutive miss on a concept moves one rung up,
starting from the student's preferred help level (minimum effective help).
"""
from __future__ import annotations

from typing import Optional

from .profile import StudentProfile

LADDER = ["socratic_question", "hint_1", "hint_2", "explanation"]  # help levels 0..3
MAX_LEVEL = len(LADDER) - 1


def choose_move(correct: bool, concept_id: str, profile: Optional[StudentProfile],
                diagnosis_confident: bool = True) -> "tuple[str, int]":
    """Return (move_name, help_level). help_level is -1 for moves that are not help (e.g. a correct answer)."""
    if correct:
        return "check_understanding", -1
    if profile is None:  # no profile: fixed first rung
        return LADDER[0], 0
    c = profile.concepts.get(concept_id)
    misses = c.consecutive_misses if c else 1
    if misses <= 1 and not diagnosis_confident:
        return "diagnostic_question", 0
    level = min(profile.preferred_help_level() + max(misses - 1, 0), MAX_LEVEL)
    return LADDER[level], level


def choose_pedagogy_move(correct: bool, concept_id: str, profile: Optional[StudentProfile],
                         diagnosis_confident: bool = True, *, question_misses: int = 1,
                         explanation_requested: bool = False) -> "tuple[str, int]":
    """Optional question-local scaffolding; keep legacy policy for reported experiments.

    question_misses includes the current incorrect attempt. A full explanation is
    allowed on request or after three unsuccessful lower-level interventions.
    """
    if explanation_requested:
        return "explanation", MAX_LEVEL
    if correct:
        return "check_understanding", -1
    if question_misses <= 1 and not diagnosis_confident:
        return "diagnostic_question", 0
    preferred = profile.preferred_help_level() if profile else 0
    # A new question starts with at most a small hint; subsequent misses escalate.
    if question_misses >= 4:
        return "explanation", MAX_LEVEL
    level = min(min(preferred, 1) + max(question_misses - 1, 0), min(question_misses, 2))
    return LADDER[level], level
