"""Experiment 2: tutor turns on simulated student errors (a TQA distractor is the student's answer).

Writes one record per turn (diagnosis, move, response) and the automatic concept-grounding score.
Responses are scored afterwards by scripts/run_judge.py.

    python scripts/run_tutor_eval.py --condition no_retrieval
    python scripts/run_tutor_eval.py --condition rag --retriever bm25
    python scripts/run_tutor_eval.py --condition rag_profile --retriever bm25
    python scripts/run_tutor_eval.py --condition rag --backend scripted --limit 10   # CPU dry run
"""
import argparse
import collections
import random
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.judge import concept_grounding
from tutor_rag.llm import build_llm
from tutor_rag.metrics import bootstrap_ci
from tutor_rag.profile import StudentProfile
from tutor_rag.retrieval import BM25Retriever, build_retriever
from tutor_rag.tutor import CONDITIONS, Tutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="rag", choices=CONDITIONS)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid", "oracle"])
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--chunking", default="topic")
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--backend", default="hf", choices=["hf", "anthropic", "scripted"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=200, help="tutor turns are slower than QA; 200 is plenty")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--pedagogy", action="store_true", help="Use optional refined prompts and question-local policy")
    args = ap.parse_args()

    lessons, _ = load_tqa()
    chunks = build_chunks(lessons, args.chunking)
    qs = sorted(load_sample(args.sample, limit=args.limit), key=lambda q: (q.lesson_id, q.qid))
    rng = random.Random(args.seed)
    items = [(q, rng.choice(q.distractors)) for q in qs]  # same wrong answers for every condition

    retriever = build_retriever(args.retriever, chunks) if args.condition != "no_retrieval" else None
    llm_kw = {"load_in_4bit": args.load_in_4bit, "batch_size": args.batch_size} if args.backend == "hf" else {}
    tutor = Tutor(build_llm(args.backend, **llm_kw), retriever, args.k, args.condition, pedagogy=args.pedagogy)
    # One synthetic student; questions are ordered by lesson so the profile builds up within a lesson.
    profile = StudentProfile("distractor_student") if args.condition == "rag_profile" else None
    turns = tutor.step_batch(items, profile)

    grounding = concept_grounding(turns, {q.qid: q for q in qs}, BM25Retriever(chunks))
    rows = [dict(t.to_dict(), concept_grounding=g) for t, g in zip(turns, grounding)]
    summary = {
        "condition": args.condition, "retriever": args.retriever if retriever else None, "k": args.k,
        "n": len(rows), "diagnosis_parsed": sum(bool(t.diagnosis) for t in turns) / len(turns),
        "concept_grounding@3": bootstrap_ci(grounding),
        "moves": dict(collections.Counter(t.move for t in turns)),
    }
    summary["pedagogy"] = args.pedagogy
    tag = ("pedagogy_" if args.pedagogy else "") + args.condition + (f"_{args.retriever}" if retriever else "")
    _common.write_jsonl(rows, config.RESULTS_DIR / "tutor" / f"{tag}.jsonl")
    if profile:
        profile.save(config.RESULTS_DIR / "tutor" / f"{tag}_profile.json")
    _common.write_json(summary, config.RESULTS_DIR / "tutor" / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
