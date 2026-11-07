"""Chunking strategies (owner: Claudia).

Two strategies to compare by retrieval recall@k:
  - topic:  one chunk per TQA topic section (structure-aware, the default)
  - window: fixed-size word windows with overlap over each lesson's text (baseline)

Add new strategies here and register them in STRATEGIES.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .data import Lesson

# Adjunct sections that are safe to index. "Recall", "Think Critically" and
# "Apply Concepts" are end-of-lesson questions, so they are left out.
SAFE_ADJUNCT = ("Introduction", "Lesson Summary")


@dataclass
class Chunk:
    chunk_id: str
    lesson_id: str
    topic_id: Optional[str]
    title: str
    text: str

    def as_passage(self) -> str:
        return f"{self.title}\n{self.text}"


def topic_chunks(lessons: List[Lesson], include_adjunct: bool = False) -> List[Chunk]:
    chunks = []
    for L in lessons:
        for t in L.topics:
            chunks.append(Chunk(f"{L.lesson_id}/{t.topic_id}", L.lesson_id, t.topic_id,
                                f"{L.name} - {t.name}", t.text))
        if include_adjunct:
            for name in SAFE_ADJUNCT:
                if name in L.adjunct:
                    chunks.append(Chunk(f"{L.lesson_id}/{name}", L.lesson_id, None,
                                        f"{L.name} - {name}", L.adjunct[name]))
            defs = [f"{k}: {v}" for k, v in L.vocabulary.items() if v]
            if defs:
                chunks.append(Chunk(f"{L.lesson_id}/vocab", L.lesson_id, None,
                                    f"{L.name} - Vocabulary", " ".join(defs)))
    return chunks


def window_chunks(lessons: List[Lesson], size: int = 128, stride: int = 96) -> List[Chunk]:
    """Fixed windows of `size` words, moving `stride` words each step (overlap = size - stride)."""
    chunks = []
    for L in lessons:
        words = " ".join(t.text for t in L.topics).split()
        start, i = 0, 0
        while start < len(words):
            piece = words[start:start + size]
            chunks.append(Chunk(f"{L.lesson_id}/w{i}", L.lesson_id, None, L.name, " ".join(piece)))
            if start + size >= len(words):
                break
            start += stride
            i += 1
    return chunks


STRATEGIES: Dict[str, Callable[[List[Lesson]], List[Chunk]]] = {
    "topic": topic_chunks,
    "topic+adjunct": lambda ls: topic_chunks(ls, include_adjunct=True),
    "window": window_chunks,
}


def build_chunks(lessons: List[Lesson], strategy: str = "topic") -> List[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](lessons)
