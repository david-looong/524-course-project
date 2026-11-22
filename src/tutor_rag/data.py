"""Load TQA lessons and text-only questions.

TQA layout (verified against the released JSON):
  each split file is a list of lessons
  lesson: globalID ("L_0002"), lessonName, topics, adjunctTopics, questions
  topics: {topic_id: {topicName, content: {text, figures}}}
  adjunctTopics: Introduction, Lesson Summary, Vocabulary ({term: definition}), Recall, ...
  questions.nonDiagramQuestions: {qid: {beingAsked, answerChoices, correctAnswer, questionSubType}}

Questions are linked to a lesson, not to a topic section, so "gold" is lesson-level.
We keep Multiple Choice and True or False and drop Matching.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from . import config

KEEP_SUBTYPES = {"Multiple Choice": "mc", "True or False": "tf"}


@dataclass
class Topic:
    topic_id: str
    lesson_id: str
    name: str
    text: str


@dataclass
class Lesson:
    lesson_id: str
    name: str
    split: str
    topics: List[Topic]
    vocabulary: Dict[str, str] = field(default_factory=dict)
    adjunct: Dict[str, str] = field(default_factory=dict)  # Introduction, Lesson Summary, ...


@dataclass
class Question:
    qid: str
    lesson_id: str
    lesson_name: str
    split: str
    kind: str  # "mc" or "tf"
    stem: str
    choices: Dict[str, str]  # letter -> text, e.g. {"a": "solid Earth.", ...}
    answer: str  # correct letter

    @property
    def letters(self) -> List[str]:
        return sorted(self.choices)

    @property
    def distractors(self) -> List[str]:
        return [c for c in self.letters if c != self.answer]

    def format_choices(self) -> str:
        return "\n".join(f"{c.upper()}. {self.choices[c]}" for c in self.letters)

    def answer_text(self) -> str:
        return self.choices[self.answer]


def _clean(s: Optional[str]) -> str:
    return " ".join((s or "").split())


def _lesson_from_json(raw: dict, split: str) -> Lesson:
    lid = raw["globalID"]
    topics = []
    for tid, t in sorted(raw.get("topics", {}).items()):
        text = _clean(t.get("content", {}).get("text"))
        if text:
            topics.append(Topic(tid, lid, _clean(t.get("topicName")), text))
    adj_raw = raw.get("adjunctTopics", {}) or {}
    vocab = {k: _clean(v) for k, v in (adj_raw.get("Vocabulary") or {}).items()}
    adjunct = {}
    for name, v in adj_raw.items():
        if name == "Vocabulary" or not isinstance(v, dict):
            continue
        text = _clean(v.get("content", {}).get("text"))
        if text:
            adjunct[name] = text
    return Lesson(lid, _clean(raw.get("lessonName")), split, topics, vocab, adjunct)


def _questions_from_json(raw: dict, split: str) -> List[Question]:
    out = []
    lid, lname = raw["globalID"], _clean(raw.get("lessonName"))
    for qid, q in sorted(raw.get("questions", {}).get("nonDiagramQuestions", {}).items()):
        kind = KEEP_SUBTYPES.get(q.get("questionSubType"))
        if kind is None:
            continue
        choices = {k: _clean(v.get("processedText")) for k, v in q.get("answerChoices", {}).items()}
        answer = _clean((q.get("correctAnswer") or {}).get("processedText")).lower()
        if answer not in choices:  # a handful of broken answer keys in the release
            continue
        stem = _clean(q.get("beingAsked", {}).get("processedText"))
        out.append(Question(qid, lid, lname, split, kind, stem, choices, answer))
    return out


def _read_split(split: str, tqa_dir: Path) -> list:
    path = tqa_dir / config.TQA_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_tqa.py")
    with open(path) as f:
        return json.load(f)


def load_tqa(
    splits: Sequence[str] = ("train", "val", "test"), tqa_dir: Path = config.TQA_DIR
) -> "tuple[List[Lesson], List[Question]]":
    """Return (lessons, questions). Index lessons from all splits so retrieval is non-trivial."""
    lessons, questions = [], []
    for split in splits:
        for raw in _read_split(split, tqa_dir):
            lessons.append(_lesson_from_json(raw, split))
            questions.extend(_questions_from_json(raw, split))
    return lessons, questions


def sample_questions(
    questions: Iterable[Question],
    n: int,
    split: str = "test",
    kinds: Sequence[str] = ("mc", "tf"),
    seed: int = config.SEED,
) -> List[Question]:
    pool = [q for q in questions if q.split == split and q.kind in kinds]
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(n, len(pool))), key=lambda q: q.qid)


def save_sample(qs: List[Question], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(q) for q in qs], f, indent=1)


def load_sample(path: Path, limit: Optional[int] = None, seed: int = config.SEED) -> List[Question]:
    """Load a fixed sample. With `limit`, take a seeded random subset (the same one on every run).

    Samples are stored sorted by qid, and qids follow lesson order, so slicing the first N
    would return only a handful of lessons.
    """
    with open(path) as f:
        qs = [Question(**d) for d in json.load(f)]
    if limit is not None and limit < len(qs):
        qs = sorted(random.Random(seed).sample(qs, limit), key=lambda q: q.qid)
    return qs
