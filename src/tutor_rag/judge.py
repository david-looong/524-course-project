"""Experiment 2/3 scoring (owner: Casey).

  concept_grounding   automatic proxy for diagnosis quality: does the diagnosed concept, used as a
                      search query, land in the question's gold lesson? (TQA has no gold misconception
                      labels, so we say in the report that this is a proxy.)
  judge_turns         LLM-as-judge on four pedagogy dimensions (see prompts.JUDGE_SYSTEM)
"""
from __future__ import annotations

from typing import Dict, List

from . import prompts
from .data import Question
from .llm import ChatLLM
from .retrieval import BM25Retriever, OracleRetriever, format_context, question_to_query
from .tutor import TurnResult, parse_json_object

DIMENSIONS = ("mistake_identified", "accurate_and_grounded", "no_answer_reveal", "actionable")
SCORE = {"yes": 1.0, "partly": 0.5, "no": 0.0}


def concept_grounding(turns: List[TurnResult], questions: Dict[str, Question], bm25: BM25Retriever,
                      k: int = 3) -> List[float]:
    out = []
    for t in turns:
        d = t.diagnosis
        query = " ".join(d.get(f, "") for f in ("concept", "misconception", "prerequisite")).strip()
        if not query:
            out.append(0.0)
            continue
        hits = bm25.retrieve(query, k)
        out.append(float(any(h.chunk.lesson_id == questions[t.qid].lesson_id for h in hits)))
    return out


def judge_turns(judge: ChatLLM, turns: List[TurnResult], questions: Dict[str, Question],
                bm25: BM25Retriever, ref_k: int = 2) -> List[dict]:
    oracle = OracleRetriever(bm25)
    convs = []
    for t in turns:
        q = questions[t.qid]
        ref = format_context(oracle.retrieve(question_to_query(q), ref_k, q)) or "(none)"
        convs.append([
            {"role": "system", "content": prompts.JUDGE_SYSTEM},
            {"role": "user", "content": prompts.JUDGE_USER.format(
                reference=ref, stem=q.stem, choices=q.format_choices(),
                answer_letter=q.answer.upper(), answer_text=q.answer_text(),
                student_letter=t.student_letter.upper(), student_text=q.choices[t.student_letter],
                move=t.move, response=t.response)},
        ])
    raws = judge.generate(convs, max_new_tokens=300)
    rows = []
    for t, raw in zip(turns, raws):
        j = parse_json_object(raw)
        row = {"qid": t.qid, "condition": t.condition, "move": t.move, "judge_raw": raw}
        for dim in DIMENSIONS:
            label = j.get(dim, "").strip().lower()
            row[dim] = label if label in SCORE else None
            row[dim + "_score"] = SCORE.get(label)
        row["rationale"] = j.get("rationale", "")
        rows.append(row)
    return rows
