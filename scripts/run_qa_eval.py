"""Experiment 1b: answer accuracy under each retrieval condition (GPU; run on Colab).

    python scripts/run_qa_eval.py --retriever none
    python scripts/run_qa_eval.py --retriever bm25 --k 3
    python scripts/run_qa_eval.py --retriever oracle --k 3
    python scripts/run_qa_eval.py --retriever bm25 --backend scripted --limit 20   # CPU dry run
"""
import argparse
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.llm import build_llm
from tutor_rag.metrics import bootstrap_ci
from tutor_rag.qa import run_qa
from tutor_rag.retrieval import build_retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="bm25", choices=["none", "bm25", "dense", "hybrid", "oracle"])
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--chunking", default="topic")
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--backend", default="hf", choices=["hf", "anthropic", "scripted"])
    ap.add_argument("--model", default=None, help="override model id")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    qs = load_sample(args.sample, limit=args.limit)
    lessons, _ = load_tqa()
    retriever = build_retriever(args.retriever, build_chunks(lessons, args.chunking))
    llm_kw = {}
    if args.backend == "hf":
        llm_kw = {"load_in_4bit": args.load_in_4bit, "batch_size": args.batch_size}
    if args.model:
        llm_kw["model_id" if args.backend == "hf" else "model"] = args.model
    llm = build_llm(args.backend, **llm_kw)

    k = 0 if args.retriever == "none" else args.k
    records = run_qa(llm, qs, retriever, k)
    summary = {"retriever": args.retriever, "k": k, "chunking": args.chunking, "model": llm.name,
               "n": len(records), "accuracy": bootstrap_ci([float(r["correct"]) for r in records]),
               "unparsed": sum(r["pred"] is None for r in records)}
    for kind in ("mc", "tf"):
        sub = [float(r["correct"]) for r in records if r["kind"] == kind]
        if sub:
            summary[f"accuracy_{kind}"] = sum(sub) / len(sub)
    if k:
        hit = [r for r in records if r["gold_lesson_retrieved"]]
        miss = [r for r in records if not r["gold_lesson_retrieved"]]
        summary["accuracy_when_gold_retrieved"] = sum(r["correct"] for r in hit) / max(len(hit), 1)
        summary["accuracy_when_gold_missed"] = sum(r["correct"] for r in miss) / max(len(miss), 1)

    tag = f"{args.retriever}_k{k}_{args.chunking}_{llm.name.split('/')[-1]}"
    _common.write_jsonl(records, config.RESULTS_DIR / "qa" / f"{tag}.jsonl")
    _common.write_json(summary, config.RESULTS_DIR / "qa" / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
