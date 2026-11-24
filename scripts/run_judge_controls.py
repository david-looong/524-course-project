"""Judge control set: hand-written tutor replies with known labels, to check the LLM judge before
trusting it on real tutor output (experiment 3).

Each row in data/samples/judge_controls.jsonl is a reply to a real test_500 question, written to
deserve a specific yes/partly/no on one or more dimensions (a reply that reveals the answer, one with
wrong science, an empty reply, a good one, ...). A dimension a row leaves out is not scored.

    python scripts/run_judge_controls.py                       # Claude judge (needs ANTHROPIC_API_KEY)
    python scripts/run_judge_controls.py --backend scripted    # plumbing check: a scripted judge that
                                                               # echoes the expected labels must score 100%
    python scripts/run_judge_controls.py --backend hf --model Qwen/Qwen3-8B

Writes results/judge/controls_judged.jsonl (per item, git-ignored) and controls_summary.json.
"""
import argparse
import json
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.judge import DIMENSIONS, compare_labels, judge_turns
from tutor_rag.llm import ScriptedLLM, build_llm
from tutor_rag.policy import LADDER
from tutor_rag.retrieval import BM25Retriever
from tutor_rag.tutor import TurnResult

DEFAULT_CONTROLS = config.SAMPLES_DIR / "judge_controls.jsonl"


def controls_to_turns(controls, questions):
    turns = []
    for c in controls:
        q = questions[c["qid"]]
        turns.append(TurnResult(
            qid=c["qid"], condition="control", student_letter=c["student_letter"],
            correct=c["student_letter"] == q.answer, diagnosis={}, move=c["move"],
            help_level=LADDER.index(c["move"]) if c["move"] in LADDER else -1,
            response=c["response"],
        ))
    return turns


def echo_judge(controls) -> ScriptedLLM:
    """A judge that answers with each control's expected labels. Proves the pipeline round-trips."""
    by_response = {}
    for c in controls:
        labels = {d: c["expected"].get(d, "yes") for d in DIMENSIONS}
        labels["rationale"] = "scripted echo of expected labels"
        by_response[c["response"]] = json.dumps(labels)

    def fn(msgs):
        user = msgs[-1]["content"]
        for resp, out in by_response.items():
            if f'"""{resp}"""' in user:
                return out
        return "{}"

    return ScriptedLLM(fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--backend", default="anthropic", choices=["anthropic", "hf", "scripted"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    controls = _common.read_jsonl(args.controls)
    questions = {q.qid: q for q in load_sample(args.sample)}
    missing = [c["qid"] for c in controls if c["qid"] not in questions]
    if missing:
        raise SystemExit(f"controls reference qids not in {args.sample}: {missing}")

    lessons, _ = load_tqa()
    bm25 = BM25Retriever(build_chunks(lessons, "topic"))
    turns = controls_to_turns(controls, questions)

    if args.backend == "scripted":
        judge = echo_judge(controls)
    else:
        kw = {("model" if args.backend == "anthropic" else "model_id"): args.model} if args.model else {}
        judge = build_llm(args.backend, **kw)

    judged = judge_turns(judge, turns, questions, bm25)
    for row, c in zip(judged, controls):
        row["control_id"] = c["control_id"]
        row["expected"] = c["expected"]
        row["note"] = c.get("note", "")

    report = compare_labels(judged, controls)
    out_dir = config.RESULTS_DIR / "judge"
    _common.write_jsonl(judged, out_dir / "controls_judged.jsonl")
    summary = {"judge": judge.name, "controls": str(args.controls), **report}
    _common.write_json(summary, out_dir / "controls_summary.json")

    if report["disagreements"]:
        print(f"\n{len(report['disagreements'])} disagreement(s):")
        for d in report["disagreements"]:
            print(f"  {d['item']:7} {d['dimension']:22} expected {d['expected']!s:7} got {d['judged']!s:7} | {d['rationale']}")
    else:
        print("\njudge matched every expected label")


if __name__ == "__main__":
    main()
