"""Student profile: what the student knows, and which kind of help works for them.

Deliberately simple (JSON, counts), no knowledge-tracing model. Two parts:
  concepts:   per concept (TQA lesson) attempts, correct, consecutive misses, recent misconceptions
  help_stats: per help level, how often the student got the retry right after that help.
              This is the "minimum effective level of help" idea from the plan.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ConceptStats:
    name: str
    attempts: int = 0
    correct: int = 0
    consecutive_misses: int = 0
    misconceptions: List[str] = field(default_factory=list)

    def mastery(self) -> float:
        """Laplace-smoothed accuracy; 0.5 with no evidence."""
        return (self.correct + 1) / (self.attempts + 2)


@dataclass
class HelpStats:
    used: int = 0
    succeeded: int = 0

    def rate(self) -> float:
        return self.succeeded / self.used if self.used else 0.0


@dataclass
class StudentProfile:
    student_id: str
    concepts: Dict[str, ConceptStats] = field(default_factory=dict)
    help_stats: Dict[int, HelpStats] = field(default_factory=dict)
    max_misconceptions: int = 3

    # ---- updates -------------------------------------------------------------------------
    def record_attempt(self, concept_id: str, concept_name: str, correct: bool,
                       misconception: Optional[str] = None) -> ConceptStats:
        c = self.concepts.setdefault(concept_id, ConceptStats(concept_name))
        c.attempts += 1
        if correct:
            c.correct += 1
            c.consecutive_misses = 0
        else:
            c.consecutive_misses += 1
            if misconception:
                c.misconceptions = (c.misconceptions + [misconception])[-self.max_misconceptions:]
        return c

    def record_retry(self, concept_id: str, correct: bool) -> None:
        """A retry after help moves the escalation state but not mastery (only first attempts count)."""
        c = self.concepts[concept_id]
        c.consecutive_misses = 0 if correct else c.consecutive_misses + 1

    def record_help_outcome(self, help_level: int, succeeded: bool) -> None:
        h = self.help_stats.setdefault(help_level, HelpStats())
        h.used += 1
        h.succeeded += int(succeeded)

    # ---- queries -------------------------------------------------------------------------
    def mastery(self, concept_id: str) -> float:
        c = self.concepts.get(concept_id)
        return c.mastery() if c else 0.5

    def weakest(self, n: int = 3, min_attempts: int = 1) -> List[str]:
        seen = [(cid, c) for cid, c in self.concepts.items() if c.attempts >= min_attempts]
        return [cid for cid, _ in sorted(seen, key=lambda x: x[1].mastery())[:n]]

    def strongest(self, n: int = 3, min_attempts: int = 1) -> List[str]:
        seen = [(cid, c) for cid, c in self.concepts.items() if c.attempts >= min_attempts]
        return [cid for cid, _ in sorted(seen, key=lambda x: -x[1].mastery())[:n]]

    def preferred_help_level(self, min_uses: int = 3, threshold: float = 0.5) -> int:
        """Lowest help level that has worked for this student; 0 until there is evidence."""
        for level in sorted(self.help_stats):
            h = self.help_stats[level]
            if h.used >= min_uses and h.rate() >= threshold:
                return level
        return 0

    def summary(self, concept_id: Optional[str] = None) -> str:
        """Short text for the tutor prompt."""
        lines = []
        if concept_id and concept_id in self.concepts:
            c = self.concepts[concept_id]
            lines.append(f"On '{c.name}': {c.correct}/{c.attempts} correct, {c.consecutive_misses} misses in a row.")
            if c.misconceptions:
                lines.append("Earlier misconceptions here: " + "; ".join(c.misconceptions))
        weak = [self.concepts[w].name for w in self.weakest(3) if w != concept_id]
        if weak:
            lines.append("Weakest topics so far: " + ", ".join(weak) + ".")
        strong = [self.concepts[s].name for s in self.strongest(3) if self.concepts[s].mastery() > 0.6]
        if strong:
            lines.append("Strong topics: " + ", ".join(strong) + ".")
        lines.append(f"Usually needs help level {self.preferred_help_level()} (0 = a question is enough, 3 = full explanation).")
        return "\n".join(lines)

    # ---- persistence ---------------------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path: Path) -> "StudentProfile":
        with open(path) as f:
            d = json.load(f)
        p = cls(d["student_id"], max_misconceptions=d.get("max_misconceptions", 3))
        p.concepts = {k: ConceptStats(**v) for k, v in d["concepts"].items()}
        p.help_stats = {int(k): HelpStats(**v) for k, v in d["help_stats"].items()}
        return p
