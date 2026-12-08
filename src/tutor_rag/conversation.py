"""Minimal text-capable interactive tutoring (not used by single-turn research runs).

Free-text student reasoning is *formative evidence*, not a new multiple-choice
attempt. Only a letter answer modifies initial-attempt mastery or help outcome.
Do not interpret the LLM's understanding assessment as a validated learning score.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import prompts
from .data import Question
from .policy import LADDER, choose_move
from .profile import StudentProfile
from .retrieval import format_context
from .tutor import Tutor, TurnResult, parse_json_object


@dataclass
class ConversationReply:
    text: str
    move: str
    completed: bool = False
    assessment: Dict[str, str] = field(default_factory=dict)
    turn: Optional[TurnResult] = None


class TutorConversation:
    """One question, one profile, with explicit mastery/retry boundaries."""

    def __init__(self, tutor: Tutor, question: Question, profile: StudentProfile):
        if not tutor.use_profile:
            raise ValueError("interactive conversation currently requires rag_profile")
        self.tutor = tutor
        self.q = question
        self.profile = profile
        self.last_letter: Optional[str] = None
        self.shown_moves: List[str] = []
        self.transcript: List[str] = []
        self.last_response = ""
        self.last_move = ""
        self.last_help_level: Optional[int] = None
        self.finished = False

    def submit(self, message: str) -> ConversationReply:
        if self.finished:
            return ConversationReply("This question is complete; move on to another question.", "complete", True)
        message = message.strip()
        if not message:
            return ConversationReply("Please enter an answer or explain your reasoning.", "input_required")
        match = re.fullmatch(r"([a-zA-Z])\s*[.)]?", message)
        letter = match.group(1).lower() if match else None
        if letter not in self.q.choices:
            letter = None

        if self.last_letter is None:
            if letter is None:
                return ConversationReply("Start by selecting one of the listed answer letters.", "input_required")
            return self._letter(letter)

        # For a check-understanding prompt, a single letter cannot substitute
        # for the student's reasoning, even if it happens to be correct.
        if letter and self.last_move not in ("check_understanding", "explanation"):
            return self._letter(letter)
        if letter:
            return ConversationReply("Could you explain your reasoning in a sentence instead of just a letter?",
                                     "explain_reasoning")
        return self._reasoning(message)

    def _remember(self, student: str, response: str, move: str) -> None:
        self.transcript.extend([f"Student: {student}", f"Tutor: {response}"])
        self.transcript = self.transcript[-12:]
        self.last_move = move
        self.last_response = response
        if move in (*LADDER, "diagnostic_question", "check_understanding"):
            self.shown_moves.append(move)

    def _letter(self, letter: str) -> ConversationReply:
        is_retry = self.last_letter is not None
        previous_help_level = self.last_help_level
        turn = self.tutor.step_batch([(self.q, letter)], self.profile,
                                     is_retry=is_retry, shown_moves=self.shown_moves)[0]
        if is_retry and previous_help_level is not None:
            self.profile.record_help_outcome(previous_help_level, turn.correct)
        self.last_letter = letter
        # A diagnostic question does not count as a remediation help outcome.
        self.last_help_level = turn.help_level if turn.move in LADDER else None
        self._remember(letter.upper(), turn.response, turn.move)
        return ConversationReply(turn.response, turn.move, assessment=turn.diagnosis, turn=turn)

    def _reasoning(self, message: str) -> ConversationReply:
        # The assessment is separate from tutoring feedback. It does not
        # change correctness counters, and only three statuses are accepted.
        hits = self.tutor.retriever.retrieve(self.tutor._query(self.q, self.last_letter),
                                             self.tutor.k, self.q)
        context = format_context(hits) if hits else "(no relevant passage provided)"
        assessment_msg = prompts.FOLLOWUP_ASSESS_USER.format(
            context=context, stem=self.q.stem, choices=self.q.format_choices(),
            answer_letter=self.q.answer.upper(), answer_text=self.q.answer_text(),
            previous_tutor=self.last_response,
            transcript="\n".join(self.transcript[-6:]),
            message=message,
        )
        raw = self.tutor.llm.chat([
            {"role": "system", "content": prompts.FOLLOWUP_ASSESS_SYSTEM},
            {"role": "user", "content": assessment_msg},
        ], max_new_tokens=180)
        assessment = parse_json_object(raw)
        status = assessment.get("status", "uncertain").lower().strip()
        if status not in ("understood", "needs_help", "uncertain"):
            status = "uncertain"

        if status == "understood":
            if self.last_move in ("check_understanding", "explanation"):
                move = "complete"
                completed = True
                move_instruction = (
                    "The explanation demonstrates the core scientific idea. "
                    "Briefly confirm which reasoning step is sound. End the exchange; "
                    "do not ask a new question or repeat the answer letter."
                )
            else:
                move = "attempt_again"
                completed = False
                move_instruction = (
                    "The student's written reasoning demonstrates the relevant idea. "
                    "Acknowledge a concrete point, then invite them to choose an answer letter. "
                    "Do not identify or paraphrase the correct option."
                )
        else:
            move, _ = choose_move(
                False, self.q.lesson_id, self.profile,
                diagnosis_confident=(status == "needs_help"),
                shown_moves=self.shown_moves,
            )
            completed = False
            move_instruction = prompts.MOVE_INSTRUCTIONS[move]

        response_user = prompts.FOLLOWUP_RESPONSE_USER.format(
            context=context, stem=self.q.stem, choices=self.q.format_choices(),
            answer_letter=self.q.answer.upper(), answer_text=self.q.answer_text(),
            previous_tutor=self.last_response, message=message,
            assessment=json.dumps(assessment), move_instruction=move_instruction,
        )
        response = self.tutor.llm.chat([
            {"role": "system", "content": prompts.RESPONSE_SYSTEM},
            {"role": "user", "content": response_user},
        ], max_new_tokens=220, temperature=0.0)
        self.finished = completed
        self.last_help_level = LADDER.index(move) if move in LADDER else None
        self._remember(message, response, move)
        return ConversationReply(response, move, completed, assessment)
