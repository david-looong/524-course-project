"""Experiment 3: LLM-as-judge on tutor responses, plus a hand-labeling sheet and judge-human agreement.

    python scripts/run_judge.py scratch/results/tutor/rag_bm25.jsonl                  # judge (default: Claude API)
    python scripts/run_judge.py scratch/results/tutor/rag_bm25.jsonl --backend hf --model /path/to/local/judge
    python scripts/run_judge.py scratch/results/tutor/rag_bm25.jsonl --export-hand-labels 50
    python scripts/run_judge.py scratch/results/tutor/rag_bm25.jsonl --agreement scratch/results/judge/hand_labels.csv
"""
import argparse
import csv
import random
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.judge import DIMENSIONS, judge_turns
from tutor_rag.llm import build_llm
from tutor_rag.metrics import bootstrap_ci, cohen_kappa
from tutor_rag.retrieval import BM25Retriever
from tutor_rag.tutor import TurnResult


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("turns", type=Path, help="jsonl from run_tutor_eval.py")
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--backend", default="anthropic", choices=["anthropic", "hf", "scripted"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--export-hand-labels", type=int, default=0, metavar="N")
    ap.add_argument("--agreement", type=Path, default=None, help="filled-in hand label CSV")
    args = ap.parse_args()

    out_dir = config.RESULTS_DIR / "judge"
    rows = _common.read_jsonl(args.turns)
    questions = {q.qid: q for q in load_sample(args.sample)}

    if args.export_hand_labels:
        rng = random.Random(config.SEED)
        pick = rng.sample(rows, min(args.export_hand_labels, len(rows)))
        path = out_dir / f"hand_labels_{args.turns.stem}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "condition", "question", "correct", "student", "move", "response", *DIMENSIONS])
            for r in pick:
                q = questions[r["qid"]]
                w.writerow([r["qid"], r["condition"], q.stem, q.answer_text(), q.choices[r["student_letter"]],
                            r["move"], r["response"], *[""] * len(DIMENSIONS)])
        print(f"fill in yes/partly/no for each dimension -> {path}")
        return

    judged_path = out_dir / f"{args.turns.stem}_judged.jsonl"
    if args.agreement:
        judged = {r["qid"]: r for r in _common.read_jsonl(judged_path)}
        with open(args.agreement) as f:
            hand = [r for r in csv.DictReader(f) if r["qid"] in judged]
        result = {"n": len(hand)}
        for dim in DIMENSIONS:
            pairs = [(h[dim].strip().lower(), judged[h["qid"]][dim]) for h in hand if h[dim].strip()]
            if pairs:
                a, b = zip(*pairs)
                result[dim] = {"agreement": sum(x == y for x, y in pairs) / len(pairs), "kappa": cohen_kappa(a, b)}
        _common.write_json(result, out_dir / f"{args.turns.stem}_agreement.json")
        return

    lessons, _ = load_tqa()
    turns = [TurnResult(**{k: v for k, v in r.items() if k in TurnResult.__dataclass_fields__}) for r in rows]
    judge = build_llm(args.backend, **({"model" if args.backend == "anthropic" else "model_id": args.model}
                                       if args.model else {}))
    judged = judge_turns(judge, turns, questions, BM25Retriever(build_chunks(lessons, "topic")))
    _common.write_jsonl(judged, judged_path)
    summary = {"turns": str(args.turns), "judge": judge.name, "n": len(judged)}
    for dim in DIMENSIONS:
        vals = [r[dim + "_score"] for r in judged if r[dim + "_score"] is not None]
        summary[dim] = bootstrap_ci(vals) if vals else None
    _common.write_json(summary, out_dir / f"{args.turns.stem}_judged_summary.json")


if __name__ == "__main__":
    main()
