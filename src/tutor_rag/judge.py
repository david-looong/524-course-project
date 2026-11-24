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


def compare_labels(judged: List[dict], expected: List[dict]) -> dict:
    """Judge rows vs. reference labels on the same items, in the same order.

    Used for the judge control set (hand-written replies with known labels) and reusable for the
    50-item hand-label sheet. `expected` rows hold a subset of DIMENSIONS; dimensions a row omits are
    not scored for that item. Returns per-dimension agreement and kappa plus every disagreement.
    """
    from .metrics import cohen_kappa

    if len(judged) != len(expected):
        raise ValueError(f"{len(judged)} judged rows vs {len(expected)} expected rows")
    out: dict = {"n_items": len(judged), "dimensions": {}, "disagreements": []}
    for dim in DIMENSIONS:
        pairs = []
        for i, (j, e) in enumerate(zip(judged, expected)):
            want = (e.get("expected") or e).get(dim)  # nested (control file) or flat labels
            if want in (None, ""):
                continue
            got = j.get(dim)
            pairs.append((want, got))
            if want != got:
                out["disagreements"].append({
                    "item": e.get("control_id", e.get("qid", i)), "dimension": dim,
                    "expected": want, "judged": got, "rationale": j.get("rationale", ""),
                })
        if not pairs:
            continue
        a, b = zip(*pairs)
        agree = sum(x == y for x, y in pairs) / len(pairs)
        kappa = cohen_kappa(a, [y or "none" for y in b]) if len(set(a)) > 1 else None
        out["dimensions"][dim] = {"n": len(pairs), "agreement": agree, "kappa": kappa}
    scored = [d["agreement"] for d in out["dimensions"].values()]
    out["mean_agreement"] = sum(scored) / len(scored) if scored else None
    return out
