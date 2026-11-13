"""Deterministic JSON student evidence; independent accuracy is not retry accuracy."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ConceptStats:
    name: str
    # These original fields retain their meaning for old JSON profiles.
    attempts: int = 0
    correct: int = 0
    consecutive_misses: int = 0
    misconceptions: List[str] = field(default_factory=list)
    assisted_attempts: int = 0
    assisted_correct: int = 0
    evidence: List[dict] = field(default_factory=list)
    misconception_evidence: List[dict] = field(default_factory=list)

    def mastery(self) -> float:
        """Legacy numeric API: Laplace-smoothed *independent* accuracy."""
        return (self.correct + 1) / (self.attempts + 2)

    def assessment(self) -> dict:
        """Count-based uncertainty labels, not a calibrated confidence estimate."""
        return {
            "status": "assessed" if self.attempts else "unassessed",
            "mastery": self.mastery() if self.attempts else None,
            "independent_observations": self.attempts,
            "assisted_observations": self.assisted_attempts,
            "uncertainty": "unassessed" if not self.attempts else (
                "high" if self.attempts < 3 else "limited_evidence"),
        }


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
    objectives: List[str] = field(default_factory=list)
    prerequisites: Dict[str, List[str]] = field(default_factory=dict)
    interventions: List[dict] = field(default_factory=list)
    sequence: int = 0
    schema_version: int = 2

    def _id(self, kind: str) -> str:
        self.sequence += 1
        return f"{self.student_id}:{kind}:{self.sequence}"

    def _observe(self, concept_id, concept_name, correct, misconception, assisted,
                 attempt_id, question_id, student_letter, source_ids, quote, intervention_id):
        if attempt_id and any(attempt_id == e["attempt_id"] for c in self.concepts.values() for e in c.evidence):
            raise ValueError(f"attempt_id already recorded: {attempt_id}")
        intervention = None
        if intervention_id is not None:
            intervention = next((i for i in self.interventions if i["intervention_id"] == intervention_id), None)
            if intervention is None or intervention["concept_id"] != concept_id:
                raise ValueError("retry intervention is missing or belongs to another concept/student")
            if question_id and intervention.get("question_id") != question_id:
                raise ValueError("retry question does not match its intervention")
        event_id = self._id("attempt")
        while attempt_id is None and any(event_id == e["attempt_id"]
                                         for c in self.concepts.values() for e in c.evidence):
            event_id = self._id("attempt")
        attempt_id = attempt_id or event_id
        c = self.concepts.setdefault(concept_id, ConceptStats(concept_name))
        if assisted:
            c.assisted_attempts += 1
            c.assisted_correct += int(correct)
        else:
            c.attempts += 1
            c.correct += int(correct)
        c.consecutive_misses = 0 if correct else c.consecutive_misses + 1
        evidence = {"event_id": event_id, "attempt_id": attempt_id, "question_id": question_id,
                    "student_letter": student_letter, "correct": bool(correct),
                    "assisted": assisted, "intervention_id": intervention_id,
                    "source_ids": list(source_ids or [])}
        c.evidence.append(evidence)
        if not correct and misconception:
            c.misconceptions = (c.misconceptions + [misconception])[-self.max_misconceptions:]
            c.misconception_evidence.append({"claim": misconception, "status": "suspected",
                                             "attempt_id": attempt_id, "quote": quote or "",
                                             "source_ids": list(source_ids or [])})
        if intervention is not None:
            intervention["outcomes"].append({"attempt_id": attempt_id, "correct": bool(correct)})
            if intervention["help_level"] >= 0:
                self.record_help_outcome(intervention["help_level"], correct)
        return c

    def record_attempt(self, concept_id: str, concept_name: str, correct: bool,
                       misconception: Optional[str] = None, *, attempt_id=None,
                       question_id=None, student_letter=None, source_ids=None, quote=None) -> ConceptStats:
        """One independent first attempt. Explicit duplicate IDs are rejected."""
        return self._observe(concept_id, concept_name, correct, misconception, False,
                             attempt_id, question_id, student_letter, source_ids, quote, None)

    def record_retry(self, concept_id: str, correct: bool, *, intervention_id=None,
                     attempt_id=None, question_id=None, student_letter=None,
                     source_ids=None, misconception=None, quote=None) -> None:
        """Assisted observation; legacy unlinked retries are still supported."""
        if concept_id not in self.concepts:
            raise ValueError("record an initial attempt before a retry")
        self._observe(concept_id, self.concepts[concept_id].name, correct, misconception, True,
                      attempt_id, question_id, student_letter, source_ids, quote, intervention_id)

    def record_intervention(self, concept_id: str, move: str, help_level: int,
                            response: str, *, question_id=None, source_ids=None,
                            target_concept=None) -> str:
        iid = self._id("intervention")
        self.interventions.append({"intervention_id": iid, "concept_id": concept_id,
                                   "question_id": question_id, "move": move,
                                   "target_concept": target_concept or concept_id,
                                   "help_level": help_level, "response": response,
                                   "source_ids": list(source_ids or []), "outcomes": []})
        return iid

    def record_help_outcome(self, help_level: int, succeeded: bool) -> None:
        """Legacy simulation API; linked retries record this automatically."""
        h = self.help_stats.setdefault(help_level, HelpStats())
        h.used += 1
        h.succeeded += int(succeeded)

    def mastery(self, concept_id: str) -> float:
        c = self.concepts.get(concept_id)
        return c.mastery() if c else 0.5

    def assessment(self, concept_id: str) -> dict:
        return self.concepts.get(concept_id, ConceptStats(concept_id)).assessment()

    def weakest(self, n: int = 3, min_attempts: int = 1) -> List[str]:
        seen = [(cid, c) for cid, c in self.concepts.items() if c.attempts >= min_attempts]
        return [cid for cid, _ in sorted(seen, key=lambda x: (x[1].mastery(), x[0]))[:n]]

    def strongest(self, n: int = 3, min_attempts: int = 1) -> List[str]:
        seen = [(cid, c) for cid, c in self.concepts.items() if c.attempts >= min_attempts]
        return [cid for cid, _ in sorted(seen, key=lambda x: (-x[1].mastery(), x[0]))[:n]]

    def preferred_help_level(self, min_uses: int = 3, threshold: float = 0.5) -> int:
        for level in sorted(self.help_stats):
            h = self.help_stats[level]
            if h.used >= min_uses and h.rate() >= threshold:
                return level
        return 0

    def summary(self, concept_id: Optional[str] = None) -> str:
        lines = []
        if concept_id:
            c = self.concepts.get(concept_id)
            a = self.assessment(concept_id)
            lines.append(f"Concept {concept_id}: {a['status']}; independent observations="
                         f"{a['independent_observations']}; uncertainty={a['uncertainty']}.")
            if c:
                lines.append(f"On '{c.name}': {c.correct}/{c.attempts} independently correct; "
                             f"{c.assisted_correct}/{c.assisted_attempts} assisted correct; "
                             f"{c.consecutive_misses} misses in a row.")
                if c.misconceptions:
                    lines.append("Suspected misconceptions (not verified): " + "; ".join(c.misconceptions))
            for pre in self.prerequisites.get(concept_id, []):
                lines.append(f"Prerequisite {pre}: {json.dumps(self.assessment(pre), sort_keys=True)}")
        if self.objectives:
            lines.append("Current objectives: " + "; ".join(self.objectives))
        weak = [self.concepts[w].name for w in self.weakest() if w != concept_id]
        if weak:
            lines.append("Weakest assessed topics: " + ", ".join(weak))
        lines.append(f"Lowest observed effective help level: {self.preferred_help_level()} "
                     "(default 0 when evidence is insufficient).")
        recent = [i for i in self.interventions if not concept_id or i["concept_id"] == concept_id][-3:]
        if recent:
            lines.append("Recent assistance: " + json.dumps(recent, sort_keys=True))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StudentProfile":
        d = copy.deepcopy(data)
        if d.get("schema_version", 1) not in (1, 2):
            raise ValueError("unsupported student profile schema_version")
        p = cls(d["student_id"], max_misconceptions=d.get("max_misconceptions", 3),
                objectives=d.get("objectives", []), prerequisites=d.get("prerequisites", {}),
                interventions=d.get("interventions", []), sequence=d.get("sequence", 0))
        p.concepts = {k: ConceptStats(**v) for k, v in d.get("concepts", {}).items()}
        p.help_stats = {int(k): HelpStats(**v) for k, v in d.get("help_stats", {}).items()}
        return p

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "StudentProfile":
        return cls.from_dict(json.loads(Path(path).read_text()))
