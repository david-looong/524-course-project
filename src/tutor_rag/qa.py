"""Experiment 1: answer TQA questions with or without retrieved context."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from . import prompts
from .data import Question
from .llm import ChatLLM
from .retrieval import Hit, Retriever, format_context, question_to_query


def build_qa_messages(q: Question, hits: List[Hit]) -> List[Dict[str, str]]:
    if hits:
        user = prompts.QA_USER_WITH_CONTEXT.format(context=format_context(hits), stem=q.stem,
                                                   choices=q.format_choices())
    else:
        user = prompts.QA_USER_NO_CONTEXT.format(stem=q.stem, choices=q.format_choices())
    return [{"role": "system", "content": prompts.QA_SYSTEM}, {"role": "user", "content": user}]


def parse_letter(text: str, q: Question) -> Optional[str]:
    """First standalone option letter in the reply; falls back to matching option text or true/false."""
    valid = "".join(q.letters)
    m = re.search(rf"\b([{valid}])\b", text.strip().lower()[:40])
    if m:
        return m.group(1)
    low = text.lower()
    for c in q.letters:
        if q.choices[c].lower() and q.choices[c].lower() in low:
            return c
    return None


def run_qa(llm: ChatLLM, questions: List[Question], retriever: Retriever, k: int) -> List[dict]:
    hits_per_q = [retriever.retrieve(question_to_query(q), k, q) if k > 0 else [] for q in questions]
    replies = llm.generate([build_qa_messages(q, h) for q, h in zip(questions, hits_per_q)], max_new_tokens=8)
    records = []
    for q, hits, reply in zip(questions, hits_per_q, replies):
        pred = parse_letter(reply, q)
        records.append({
            "qid": q.qid, "kind": q.kind, "lesson_id": q.lesson_id, "gold": q.answer, "pred": pred,
            "correct": pred == q.answer, "raw": reply,
            "retrieved": [h.chunk.chunk_id for h in hits],
            "gold_lesson_retrieved": any(h.chunk.lesson_id == q.lesson_id for h in hits),
        })
    return records
