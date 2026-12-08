"""Simulated students with planted traits, so we can check whether the profile recovers them.

Correctness is drawn from the persona (so we know the ground truth); no LLM is needed for the
profile-recovery experiment. An LLM can optionally voice the student for a dialogue demo.

Planted traits:
  weak_lessons     lessons the student usually gets wrong
  effective_level  the lowest help level after which the student's retry tends to succeed
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from . import prompts
from .data import Question
from .llm import ChatLLM


@dataclass
class Persona:
    name: str
    weak_lessons: Set[str]
    effective_level: int = 1
    p_correct_strong: float = 0.85
    p_correct_weak: float = 0.25
    p_retry_helped: float = 0.8    # retry success when help_level >= effective_level
    p_retry_unhelped: float = 0.2  # retry success when help was below what this student needs
    description: str = ""


@dataclass
class SimulatedStudent:
    persona: Persona
    seed: int = 0
    llm: Optional[ChatLLM] = None
    rng: random.Random = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def _wrong(self, q: Question) -> str:
        return self.rng.choice(q.distractors)

    def answer(self, q: Question) -> str:
        p = self.persona.p_correct_weak if q.lesson_id in self.persona.weak_lessons else self.persona.p_correct_strong
        return q.answer if self.rng.random() < p else self._wrong(q)

    def retry(self, q: Question, help_level: int) -> str:
        p = self.persona.p_retry_helped if help_level >= self.persona.effective_level else self.persona.p_retry_unhelped
        return q.answer if self.rng.random() < p else self._wrong(q)

    def say(self, tutor_message: str) -> str:
        """Optional free-text reply for demos."""
        if self.llm is None:
            return "I'm not sure."
        return self.llm.chat([
            {"role": "system", "content": prompts.STUDENT_SYSTEM.format(persona=self.persona.description)},
            {"role": "user", "content": tutor_message},
        ], max_new_tokens=80, temperature=0.7)


def make_personas(lesson_ids: List[str], n: int = 5, n_weak: int = 2, seed: int = 0) -> List[Persona]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        weak = set(rng.sample(lesson_ids, n_weak))
        out.append(Persona(f"student_{i}", weak, effective_level=rng.randint(0, 3),
                           description=f"You find these topics hard: {', '.join(sorted(weak))}."))
    return out


def recovery_scores(planted: Set[str], predicted: List[str]) -> Dict[str, float]:
    hit = len(planted & set(predicted))
    return {"precision": hit / max(len(predicted), 1), "recall": hit / max(len(planted), 1)}


def make_behavioral_personas(lesson_ids: List[str], n_weak: int = 2,
                             seed: int = 0, replicates: int = 5) -> List[Persona]:
    """Additional controlled probability profiles; original personas are untouched."""
    rng = random.Random(seed)
    specs = [
        ("fast_learner", 0, .85, .30, .95, .15),
        ("frequent_guesser", 1, .45, .35, .55, .35),
        ("persistent_misconception", 2, .85, .10, .60, .05),
        ("prerequisite_gap", 3, .75, .15, .85, .05),
        ("independent_learner", 0, .97, .70, .95, .20),
    ]
    return [Persona(f"{name}_{i}", set(rng.sample(sorted(lesson_ids), n_weak)),
                    level, strong, weak, helped, unhelped, name.replace('_', ' '))
            for name, level, strong, weak, helped, unhelped in specs for i in range(replicates)]
