"""Generate a fixed, balanced 30-item MANUAL pedagogy review from val_300.json.

    python scripts/review_pedagogy.py --dry-run
    python scripts/review_pedagogy.py --backend scripted --limit 3 --run-tag cpu_smoke
    python scripts/review_pedagogy.py --backend hf --run-tag v1 --batch-size 1

Uses 12 initial incorrect, 10 staged repeated incorrect and 8 initial
correct cases, balanced across MC and T/F. Staged turns assume prior help
history for policy testing; they are NOT transcripts of genuine conversation.
The final test_500.json sample is never used by default.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import Question, load_sample, load_tqa
from tutor_rag.llm import build_llm
from tutor_rag.policy import LADDER
from tutor_rag.profile import StudentProfile
from tutor_rag.retrieval import NoRetriever, build_retriever, format_context
from tutor_rag.tutor import Tutor


@dataclass(frozen=True)
class ReviewCase:
    q: Question
    scenario: str
    shown_moves: Tuple[str, ...]
    student_letter: str


def select_cases(sample: List[Question], seed: int = config.SEED) -> List[ReviewCase]:
    """Build reproducible 6/5/4 MC+TF quotas for the 12/10/8 design."""
    rng = random.Random(seed)
    groups = {}
    for kind in ("mc", "tf"):
        pool = sorted((q for q in sample if q.kind == kind and q.distractors), key=lambda q: q.qid)
        if len(pool) < 15:
            raise ValueError(f"Need >=15 {kind} questions with distractors; got {len(pool)}")
        groups[kind] = rng.sample(pool, 15)

    cases = []
    for kind in ("mc", "tf"):
        selected = groups[kind]
        for q in selected[:6]:
            cases.append(ReviewCase(q, "initial_wrong", (), rng.choice(q.distractors)))
        for j, q in enumerate(selected[6:11]):
            # Across 10 total, produce 4 hint_1, 3 hint_2, 3 explanation cases.
            stage = ["hint_1", "hint_2", "explanation", "hint_1", "hint_2"][j] if kind == "mc" else \
                    ["explanation", "hint_1", "explanation", "hint_2", "hint_1"][j]
            history = {
                "hint_1": ("socratic_question",),
                "hint_2": ("socratic_question", "hint_1"),
                "explanation": ("socratic_question", "hint_1", "hint_2"),
            }[stage]
            cases.append(ReviewCase(q, f"repeat_{stage}", history, rng.choice(q.distractors)))
        for q in selected[11:15]:
            cases.append(ReviewCase(q, "correct_check", (), q.answer))
    return cases


REVIEW_FIELDS = [
    "case_id", "scenario", "qid", "lesson_id", "lesson_name", "kind",
    "question", "choices", "answer_key", "student_choice", "prior_moves",
    "assigned_move", "help_level", "possible_diagnosis", "tutor_response", "retrieved_passages",
    "science_accuracy", "diagnosis_caution", "move_followed", "answer_hiding",
    "actionable", "age_appropriate", "overall", "reviewer_notes",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=config.SAMPLES_DIR / "val_300.json")
    ap.add_argument("--backend", default="hf", choices=["hf", "scripted", "anthropic"])
    ap.add_argument("--retriever", default="bm25", choices=["none", "bm25", "dense", "hybrid", "oracle"],
                    help="use none ONLY for scripted CPU smoke tests; use bm25 for real review")
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--run-tag", default="v1", help="unique tag so earlier results are not overwritten")
    ap.add_argument("--dry-run", action="store_true", help="preview cases; no model or TQA download required")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not (1 <= args.limit <= 30):
        ap.error("--limit must be between 1 and 30")
    if not args.run_tag.replace("-", "").replace("_", "").isalnum():
        ap.error("--run-tag must contain only letters, numbers, '-' or '_'")

    cases = select_cases(load_sample(args.sample), args.seed)[:args.limit]
    print(f"Selected {len(cases)} validation cases with seed {args.seed}:")
    for i, case in enumerate(cases, 1):
        print(f" {i:02d} {case.q.kind:2} {case.scenario:19} {case.q.qid} "
              f"prior={list(case.shown_moves)}")
    if args.dry_run:
        return

    out_dir = config.RESULTS_DIR / "pedagogy_review"
    base = f"{args.run_tag}_{args.backend}_{args.retriever}_{args.seed}"
    csv_path = out_dir / f"{base}_hand_review.csv"
    jsonl_path = out_dir / f"{base}_turns.jsonl"
    if (csv_path.exists() or jsonl_path.exists()) and not args.overwrite:
        ap.error(f"Run '{base}' already exists. Choose another --run-tag or pass --overwrite")

    if args.retriever == "none":
        retriever = NoRetriever()  # cheap file-writing smoke test only
    else:
        lessons, _ = load_tqa()
        chunks = build_chunks(lessons, "topic")
        retriever = build_retriever(args.retriever, chunks)
    model_kw = {"load_in_4bit": args.load_in_4bit, "batch_size": args.batch_size} \
        if args.backend == "hf" else {}
    tutor = Tutor(build_llm(args.backend, **model_kw), retriever, args.k, "rag_profile")
    rows = []
    traces = []
    for idx, case in enumerate(cases, 1):
        q = case.q
        profile = StudentProfile(f"review-{idx:02d}")
        is_retry = bool(case.shown_moves)
        if is_retry:
            profile.record_attempt(q.lesson_id, q.lesson_name, False)
        turn = tutor.step_batch([(q, case.student_letter)], profile,
                                is_retry=is_retry, shown_moves=case.shown_moves)[0]
        hits = retriever.retrieve(tutor._query(q, case.student_letter), args.k, q)
        excerpt = format_context(hits)
        row = {
            "case_id": idx, "scenario": case.scenario, "qid": q.qid,
            "lesson_id": q.lesson_id, "lesson_name": q.lesson_name,
            "kind": q.kind, "question": q.stem, "choices": q.format_choices(),
            "answer_key": f"{q.answer.upper()}. {q.answer_text()}",
            "student_choice": f"{case.student_letter.upper()}. {q.choices[case.student_letter]}",
            "prior_moves": ", ".join(case.shown_moves),
            "assigned_move": turn.move, "help_level": turn.help_level,
            "possible_diagnosis": json.dumps(turn.diagnosis, ensure_ascii=False),
            "tutor_response": turn.response, "retrieved_passages": excerpt,
            "science_accuracy": "", "diagnosis_caution": "", "move_followed": "",
            "answer_hiding": "", "actionable": "", "age_appropriate": "",
            "overall": "", "reviewer_notes": "",
        }
        rows.append(row)
        traces.append(dict(case_id=idx, scenario=case.scenario,
                           shown_moves=list(case.shown_moves), question=q.__dict__,
                           turn=turn.to_dict(), context=excerpt))
        print(f"[{idx:02d}/{len(cases)}] {case.scenario}: {turn.move} :: {turn.response[:90]!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    _common.write_jsonl(traces, jsonl_path)
    _common.write_json({
        "sample": str(args.sample), "backend": args.backend, "retriever": args.retriever,
        "seed": args.seed, "k": args.k, "n": len(traces),
        "scenario_counts": dict(collections.Counter(case.scenario for case in cases)),
        "assigned_moves": dict(collections.Counter(t["turn"]["move"] for t in traces)),
        "limitations": "Staged repeats use assumed prior moves; not real dialogues. "
                       "Scripted backend is only an integration test, not tutoring quality evidence.",
    }, out_dir / f"{base}_summary.json")
    print(f"\nFill Pass / Partial / Fail for the six rubric dimensions: {csv_path}")
    print("Set overall and reviewer_notes for each item; preserve this file for our review.")


if __name__ == "__main__":
    main()
