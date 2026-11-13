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
    ap.add_argument("--model", default=None, help="explicit local model path in offline mode")
    ap.add_argument("--adapter-path", default=config.LORA_ADAPTER_PATH, help="local LoRA directory")
    ap.add_argument("--policy-mode", choices=config.POLICY_MODES, default="rule")
    ap.add_argument("--evaluation-condition", choices=tuple(config.EVALUATION_CONDITIONS), default=None,
                    help="future 2x2 factors; fixes RAG on and overrides --condition")
    ap.add_argument("--limit", type=int, default=200, help="tutor turns are slower than QA; 200 is plenty")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    factors = config.EVALUATION_CONDITIONS.get(args.evaluation_condition)
    adapter = args.adapter_path
    if factors:
        args.condition = "rag"
        adapter = adapter if factors["use_adapter"] else None
        if factors["use_adapter"] and not adapter:
            ap.error("fine-tuned condition requires --adapter-path (local LoRA snapshot)")
    if adapter and args.backend != "hf":
        ap.error("LoRA adapters require --backend hf")
    if factors and factors["use_adapter"] and args.backend != "hf":
        ap.error("fine-tuned conditions require --backend hf")

    lessons, _ = load_tqa()
    chunks = build_chunks(lessons, args.chunking)
    qs = sorted(load_sample(args.sample)[: args.limit], key=lambda q: (q.lesson_id, q.qid))
    rng = random.Random(args.seed)
    items = [(q, rng.choice(q.distractors)) for q in qs]  # same wrong answers for every condition

    retriever = build_retriever(args.retriever, chunks) if args.condition != "no_retrieval" else None
    llm_kw = {"load_in_4bit": args.load_in_4bit, "batch_size": args.batch_size,
              "adapter_path": adapter} if args.backend == "hf" else {}
    if args.model:
        llm_kw["model" if args.backend == "anthropic" else "model_id"] = args.model
    tutor = Tutor(build_llm(args.backend, **llm_kw), retriever, args.k, args.condition,
                  policy_mode=args.policy_mode, use_profile=factors["use_profile"] if factors else None)
    # One synthetic student; questions are ordered by lesson so the profile builds up within a lesson.
    profile = StudentProfile("distractor_student") if tutor.use_profile else None
    turns = tutor.step_batch(items, profile)

    grounding = concept_grounding(turns, {q.qid: q for q in qs}, BM25Retriever(chunks))
    rows = [dict(t.to_dict(), concept_grounding=g, evaluation_condition=args.evaluation_condition,
                 model=tutor.llm.name) for t, g in zip(turns, grounding)]
    summary = {
        "condition": args.condition, "retriever": args.retriever if retriever else None, "k": args.k,
        "n": len(rows), "diagnosis_parsed": sum(bool(t.diagnosis) for t in turns) / len(turns),
        "concept_grounding@3": bootstrap_ci(grounding),
        "moves": dict(collections.Counter(t.move for t in turns)),
        "policy_mode": args.policy_mode, "evaluation_condition": args.evaluation_condition,
        "model": tutor.llm.name, "adapter_path": adapter, "use_profile": tutor.use_profile,
        "fallbacks": sum(t.fallback_used for t in turns),
    }
    tag = (args.evaluation_condition or args.condition) + (f"_{args.retriever}" if retriever else "")
    if args.policy_mode != "rule" or adapter:
        tag += "_" + args.policy_mode + ("_adapter" if adapter else "")
    _common.write_jsonl(rows, config.RESULTS_DIR / "tutor" / f"{tag}.jsonl")
    if profile:
        profile.save(config.RESULTS_DIR / "tutor" / f"{tag}_profile.json")
    _common.write_json(summary, config.RESULTS_DIR / "tutor" / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
