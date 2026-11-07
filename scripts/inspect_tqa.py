"""Corpus and question statistics for the data section of the report, plus trivial baselines.

    python scripts/inspect_tqa.py
"""
import collections
import statistics

import _common  # noqa: F401
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_tqa


def main():
    lessons, questions = load_tqa()
    for strat in ("topic", "topic+adjunct", "window"):
        chunks = build_chunks(lessons, strat)
        words = [len(c.text.split()) for c in chunks]
        print(f"chunks[{strat}]: {len(chunks)}  median words {statistics.median(words):.0f}  max {max(words)}")
    print(f"lessons: {len(lessons)}  " + str(collections.Counter(L.split for L in lessons)))
    print("questions by split/kind:", dict(collections.Counter((q.split, q.kind) for q in questions)))
    for split in ("val", "test"):
        for kind in ("mc", "tf"):
            qs = [q for q in questions if q.split == split and q.kind == kind]
            dist = collections.Counter(q.answer for q in qs)
            top, n = dist.most_common(1)[0]
            print(f"{split}/{kind}: n={len(qs)} answer dist {dict(sorted(dist.items()))} "
                  f"majority-letter baseline ('{top}') = {n / len(qs):.3f}")


if __name__ == "__main__":
    main()
