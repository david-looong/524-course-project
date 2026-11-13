"""Experiment 1a: retrieval recall@k and MRR at the lesson level. BM25 runs on CPU in seconds.

    python scripts/run_retrieval_eval.py --retriever bm25 --chunking topic
    python scripts/run_retrieval_eval.py --retriever dense --chunking window
"""
import argparse
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.metrics import bootstrap_ci, lesson_recall_at_k, lesson_reciprocal_rank
from tutor_rag.retrieval import build_retriever, question_to_query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--chunking", default="topic")
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--embed-model", default=None, help="local snapshot path in offline mode")
    ap.add_argument("--prefix-model", default=config.EMBED_PREFIX_MODEL,
                    help="model identity used for embedding query/passage prefixes")
    ap.add_argument("--no-choices", action="store_true", help="query with the stem only")
    args = ap.parse_args()

    lessons, _ = load_tqa()
    chunks = build_chunks(lessons, args.chunking)
    kw = {"model_name": args.embed_model, "prefix_model": args.prefix_model} if args.retriever in ("dense", "hybrid") else {}
    retriever = build_retriever(args.retriever, chunks, **kw)
    qs = load_sample(args.sample)
    kmax = max(config.K_VALUES)
    hits = [retriever.retrieve(question_to_query(q, not args.no_choices), kmax, q) for q in qs]

    summary = {"retriever": args.retriever, "chunking": args.chunking, "n_chunks": len(chunks),
               "n_questions": len(qs), "query_choices": not args.no_choices}
    if args.retriever != "bm25":
        summary["embed_model"] = args.embed_model or config.LOCAL_EMBED_PATH or config.EMBED_MODEL
        summary["prefix_model"] = args.prefix_model
    for k in config.K_VALUES:
        summary[f"recall@{k}"] = bootstrap_ci([lesson_recall_at_k(h, q.lesson_id, k) for h, q in zip(hits, qs)])
    summary["mrr"] = sum(lesson_reciprocal_rank(h, q.lesson_id) for h, q in zip(hits, qs)) / len(qs)

    tag = f"{args.retriever}_{args.chunking}" + ("_stem" if args.no_choices else "")
    _common.write_jsonl([{"qid": q.qid, "gold_lesson": q.lesson_id, "retrieved": [x.chunk.chunk_id for x in h]}
                         for q, h in zip(qs, hits)], config.RESULTS_DIR / "retrieval" / f"{tag}.jsonl")
    _common.write_json(summary, config.RESULTS_DIR / "retrieval" / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
