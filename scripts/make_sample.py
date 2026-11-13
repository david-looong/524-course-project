"""Generate evaluation samples locally; use --out to update a versioned reference.

    python scripts/make_sample.py --n 500 --split test
"""
import argparse
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.data import load_tqa, sample_questions, save_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _, questions = load_tqa()
    qs = sample_questions(questions, args.n, split=args.split, seed=args.seed)
    out = args.out or config.DATA_DIR / "samples" / f"{args.split}_{args.n}.json"
    save_sample(qs, out)
    print(f"{len(qs)} questions ({sum(q.kind == 'mc' for q in qs)} mc, {sum(q.kind == 'tf' for q in qs)} tf) -> {out}")


if __name__ == "__main__":
    main()
