"""The tutor loop: diagnose -> update profile -> choose move -> respond.

Diagnosis and response are separate LLM calls so each can be evaluated and debugged on its own.
Conditions for experiment 2/3:
  no_retrieval   no passages, no profile
  rag            retrieved passages, no profile
  rag_profile    retrieved passages + student profile (and profile-driven move choice)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import prompts
from .data import Question
from .llm import ChatLLM
from .policy import choose_move, choose_pedagogy_move
from .profile import StudentProfile
from .retrieval import Hit, NoRetriever, Retriever, format_context

CONDITIONS = ("no_retrieval", "rag", "rag_profile")


@dataclass
class TurnResult:
    qid: str
    condition: str
    student_letter: str
    correct: bool
    diagnosis: Dict[str, str]
    move: str
    help_level: int
    response: str
    retrieved: List[str] = field(default_factory=list)
    gold_lesson_retrieved: bool = False
    raw_diagnosis: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_json_object(text: str) -> Dict[str, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return {k: str(v) for k, v in obj.items()} if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


class Tutor:
    def __init__(self, llm: ChatLLM, retriever: Optional[Retriever] = None, k: int = 3,
                 condition: str = "rag_profile", pedagogy: bool = False):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        self.llm, self.k, self.condition = llm, k, condition
        self.retriever = retriever if (retriever and condition != "no_retrieval") else NoRetriever()
        self.use_profile = condition == "rag_profile"
        self.pedagogy = pedagogy

    def _query(self, q: Question, student_letter: str) -> str:
        return f"{q.stem} {q.choices[student_letter]} {q.answer_text()}"

    def _fields(self, q: Question, student_letter: str, hits: List[Hit], profile_text: str) -> dict:
        return dict(
            context_block=prompts.CONTEXT_BLOCK.format(context=format_context(hits)) if hits else "",
            profile_block=prompts.PROFILE_BLOCK.format(profile=profile_text) if profile_text else "",
            stem=q.stem, choices=q.format_choices(),
            answer_letter=q.answer.upper(), answer_text=q.answer_text(),
            student_letter=student_letter.upper(), student_text=q.choices[student_letter],
        )

    def step_batch(self, items: List["tuple[Question, str]"], profile: Optional[StudentProfile] = None) -> List[TurnResult]:
        """Run one tutor turn for each (question, student_letter).

        With a profile, items are processed in order so each turn sees the updates from earlier ones.
        Without one, the two LLM calls are batched across all items.
        """
        if self.use_profile and profile is not None:
            out = []
            for item in items:
                out.extend(self._run([item], profile))
            return out
        return self._run(items, None)

    def step_pedagogy(self, q: Question, student_letter: str, profile: Optional[StudentProfile] = None,
                      *, question_misses: int = 1, retry: bool = False,
                      explanation_requested: bool = False) -> TurnResult:
        """Interactive turn with explicit question-local state (optional mode)."""
        if not self.pedagogy:
            raise ValueError("Enable pedagogy=True first")
        return self._run([(q, student_letter)], profile if self.use_profile else None,
                         question_misses, retry, explanation_requested)[0]

    def explain_pedagogy(self, q: Question, student_letter: Optional[str] = None,
                         profile: Optional[StudentProfile] = None) -> str:
        """Answer an explicit explanation request without recording a fabricated attempt."""
        if not self.pedagogy:
            raise ValueError("Enable pedagogy=True first")
        hits = self.retriever.retrieve(q.stem + " " + q.answer_text(), self.k, q)
        fields = self._fields(q, student_letter or q.answer, hits,
                              profile.summary(q.lesson_id) if profile and self.use_profile else "")
        if student_letter is None:
            fields.update(student_letter="(none)", student_text="No answer submitted; student requested an explanation.")
        return self.llm.chat([
            {"role": "system", "content": prompts.PEDAGOGY_RESPONSE_SYSTEM},
            {"role": "user", "content": prompts.RESPONSE_USER.format(
                diagnosis="(not assessed for this request)",
                move_instruction=prompts.PEDAGOGY_MOVE_INSTRUCTIONS["explanation"], **fields)},
        ], max_new_tokens=220, temperature=0.0)

    def _run(self, items, profile: Optional[StudentProfile], question_misses: int = 1,
             retry: bool = False, explanation_requested: bool = False) -> List[TurnResult]:
        hits = [self.retriever.retrieve(self._query(q, s), self.k, q) for q, s in items]
        ptexts = [profile.summary(q.lesson_id) if profile else "" for q, _ in items]
        fields = [self._fields(q, s, h, p) for (q, s), h, p in zip(items, hits, ptexts)]

        # 1. Diagnosis
        diag_raw = self.llm.generate([[
            {"role": "system", "content": prompts.PEDAGOGY_DIAGNOSIS_SYSTEM if self.pedagogy else prompts.DIAGNOSIS_SYSTEM},
            {"role": "user", "content": prompts.DIAGNOSIS_USER.format(**f)},
        ] for f in fields], max_new_tokens=200)
        diags = [parse_json_object(d) for d in diag_raw]

        # 2-3. Update profile, choose move
        moves = []
        for (q, s), d in zip(items, diags):
            correct = s == q.answer
            if profile is not None:
                if self.pedagogy and retry:
                    profile.record_retry(q.lesson_id, correct)
                else:
                    profile.record_attempt(q.lesson_id, q.lesson_name, correct, d.get("misconception"))
            if self.pedagogy:
                moves.append(choose_pedagogy_move(correct, q.lesson_id, profile,
                    diagnosis_confident=bool(d.get("concept") and d.get("misconception")),
                    question_misses=question_misses, explanation_requested=explanation_requested))
            else:
                moves.append(choose_move(correct, q.lesson_id, profile, diagnosis_confident=bool(d)))

        # 4. Response
        resp = self.llm.generate([[
            {"role": "system", "content": prompts.PEDAGOGY_RESPONSE_SYSTEM if self.pedagogy else prompts.RESPONSE_SYSTEM},
            {"role": "user", "content": prompts.RESPONSE_USER.format(
                diagnosis=json.dumps(d) if d else "(none)",
                move_instruction=(prompts.PEDAGOGY_MOVE_INSTRUCTIONS if self.pedagogy else prompts.MOVE_INSTRUCTIONS)[m], **f)},
        ] for f, d, (m, _) in zip(fields, diags, moves)], max_new_tokens=220, temperature=0.0)

        return [TurnResult(
            qid=q.qid, condition=self.condition, student_letter=s, correct=(s == q.answer),
            diagnosis=d, move=m, help_level=lvl, response=r,
            retrieved=[x.chunk.chunk_id for x in h],
            gold_lesson_retrieved=any(x.chunk.lesson_id == q.lesson_id for x in h),
            raw_diagnosis=dr,
        ) for (q, s), h, d, dr, (m, lvl), r in zip(items, hits, diags, diag_raw, moves, resp)]
