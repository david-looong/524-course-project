"""Evaluation metrics (owner: Casey). Pure Python/NumPy so they run anywhere."""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence

from .retrieval import Hit


def lesson_recall_at_k(hits: List[Hit], gold_lesson: str, k: int) -> float:
    """1 if any of the top-k chunks comes from the question's gold lesson (TQA gold is lesson-level)."""
    return float(any(h.chunk.lesson_id == gold_lesson for h in hits[:k]))


def lesson_reciprocal_rank(hits: List[Hit], gold_lesson: str) -> float:
    for i, h in enumerate(hits):
        if h.chunk.lesson_id == gold_lesson:
            return 1.0 / (i + 1)
    return 0.0


def accuracy(preds: Sequence[str], golds: Sequence[str]) -> float:
    return sum(p == g for p, g in zip(preds, golds)) / max(len(golds), 1)


def bootstrap_ci(values: Sequence[float], stat: Callable[[Sequence[float]], float] = None,
                 n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap CI. Report these instead of bare numbers on ~300-500 questions."""
    stat = stat or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    vals = list(values)
    boots = sorted(stat([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n_boot))
    return {"mean": stat(vals), "lo": boots[int(alpha / 2 * n_boot)], "hi": boots[int((1 - alpha / 2) * n_boot) - 1]}


def paired_bootstrap_p(a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = 0) -> float:
    """One-sided p-value that mean(a) > mean(b) on the same items (e.g. RAG vs. no-RAG correctness)."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    obs = sum(d) / n
    centered = [x - obs for x in d]
    count = sum(sum(centered[rng.randrange(n)] for _ in range(n)) / n >= obs for _ in range(n_boot))
    return (count + 1) / (n_boot + 1)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Agreement between the LLM judge and hand labels on the same items."""
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(l) / n) * (list(b).count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
