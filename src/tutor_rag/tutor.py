"""Tutor orchestration and replayable, post-attempt response inputs.

Live path: retrieve -> diagnose -> record attempt -> snapshot -> select/respond.
Frozen replay never updates a profile or runs retrieval/diagnosis.
"""
from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import config, prompts
from .chunking import Chunk
from .data import Question
from .llm import ChatLLM
from .policy import LADDER, choose_move
from .profile import StudentProfile
from .retrieval import Hit, NoRetriever, Retriever

CONDITIONS = ("no_retrieval", "rag", "rag_profile")
LOG = logging.getLogger(__name__)


@dataclass
class TurnResult:
    qid: str
    condition: str
    student_letter: str
    correct: Optional[bool]
    diagnosis: Dict[str, str]
    move: str
    help_level: int
    response: str
    retrieved: List[str] = field(default_factory=list)
    gold_lesson_retrieved: bool = False
    raw_diagnosis: str = ""
    target_concept: str = ""
    source_ids: List[str] = field(default_factory=list)
    policy_mode: str = "rule"
    raw_pedagogy: str = ""
    parse_error: Optional[str] = None
    fallback_used: bool = False
    intervention_id: Optional[str] = None
    scenario_id: str = ""
    profile_snapshot: Optional[dict] = None
    profile_timing: str = "post_attempt"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrozenScenario:
    """JSON-serializable response inputs; profile_snapshot includes current attempt.

    The gold key stays available for tutoring/scoring, never query construction.
    Copy on construction and on replay prevents state leaking across conditions.
    """
    scenario_id: str
    question: Question
    student_letter: str
    hits: List[Hit] = field(default_factory=list)
    diagnosis: Dict[str, str] = field(default_factory=dict)
    history: List[dict] = field(default_factory=list)
    profile_snapshot: Optional[dict] = None
    target_concept: str = ""
    raw_diagnosis: str = ""
    profile_timing: str = "post_attempt"
    student_message: Optional[str] = None
    objective: Optional[str] = None
    reference_answer: Optional[str] = None
    known_correct: Optional[bool] = None

    def __post_init__(self):
        if self.known_correct is not None and type(self.known_correct) is not bool:
            raise ValueError("known_correct must be bool or null")
        if self.question.kind == "open":
            if self.student_letter != "" or self.question.choices or self.question.answer:
                raise ValueError("open questions use empty choices/answer/student_letter")
            if not isinstance(self.student_message, str) or not self.student_message.strip():
                raise ValueError("open questions require student_message")
        elif self.student_letter not in self.question.choices:
            raise ValueError("student_letter must be one of the question choices")
        if self.profile_timing != "post_attempt":
            raise ValueError("frozen profiles must use post_attempt timing")
        for msg in self.history:
            if (set(msg) != {"role", "content"} or msg["role"] not in {"user", "assistant"}
                    or not isinstance(msg["content"], str)):
                raise ValueError("history must contain only user/assistant text messages")
        for name in ("question", "hits", "diagnosis", "history", "profile_snapshot"):
            setattr(self, name, copy.deepcopy(getattr(self, name)))
        self.target_concept = self.target_concept or self.question.lesson_id

    def correctness(self):
        return self.known_correct if self.question.kind == "open" else self.student_letter == self.question.answer

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FrozenScenario":
        d = copy.deepcopy(data)
        d["question"] = Question(**d["question"])
        d["hits"] = [Hit(Chunk(**h["chunk"]), h["score"]) for h in d.get("hits", [])]
        return cls(**d)


def parse_json_object(text: str) -> Dict[str, str]:
    """Legacy permissive diagnosis/judge parser; pedagogy has a strict parser below."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return {k: str(v) for k, v in obj.items()} if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_pedagogical_output(text: str, concept_ids, source_ids) -> dict:
    """Reject unknown moves/concepts/sources; do not coerce invalid field types."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("pedagogical output must be a JSON object only") from exc
    if not isinstance(obj, dict):
        raise ValueError("pedagogical output must be an object")
    if not isinstance(obj.get("move"), str) or obj["move"] not in prompts.MOVE_INSTRUCTIONS:
        raise ValueError("unknown or missing move")
    if not isinstance(obj.get("target_concept"), str) or obj["target_concept"] not in concept_ids:
        raise ValueError("target_concept must be one of the supplied concept IDs")
    if not isinstance(obj.get("response"), str) or not obj["response"].strip():
        raise ValueError("response must be nonempty text")
    refs = obj.get("source_ids")
    if (not isinstance(refs, list) or any(not isinstance(s, str) for s in refs)
            or not set(refs).issubset(source_ids) or len(refs) != len(set(refs))):
        raise ValueError("source_ids must be a unique list of supplied source IDs (or [])")
    return {k: obj[k] for k in ("move", "target_concept", "response", "source_ids")}


def _help_level(move):
    return LADDER.index(move) if move in LADDER else (-1 if move == "check_understanding" else 0)


class Tutor:
    def __init__(self, llm: ChatLLM, retriever: Optional[Retriever] = None, k: int = 3,
                 condition: str = "rag_profile", *, policy_mode: str = "rule",
                 use_profile: Optional[bool] = None):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if policy_mode not in config.POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {config.POLICY_MODES}")
        self.llm, self.k, self.condition = llm, k, condition
        self.retriever = retriever if (retriever and condition != "no_retrieval") else NoRetriever()
        self.use_profile = condition == "rag_profile" if use_profile is None else use_profile
        self.policy_mode = policy_mode

    def _query(self, q: Question, student_letter: str, student_message=None) -> str:
        # Deliberately no answer_text(), answer key, or gold-selected choice.
        attempt = student_message if q.kind == "open" else q.choices[student_letter]
        return f"{q.stem} Student attempt: {attempt}"

    def _fields(self, scenario, profile):
        return prompts.scenario_fields(scenario, profile)

    def _rule_move(self, scenario, profile):
        if scenario.correctness() is None:
            return "diagnostic_question", 0
        return choose_move(scenario.correctness(), scenario.target_concept, profile,
                           diagnosis_confident=bool(scenario.diagnosis))

    def freeze(self, q: Question, student_letter: str, profile: Optional[StudentProfile] = None,
               *, scenario_id: Optional[str] = None, target_concept: Optional[str] = None,
               history=None, is_retry: bool = False, intervention_id=None, attempt_id=None,
               hits=None, diagnosis=None, objective=None, student_message=None,
               reference_answer=None, known_correct=None) -> FrozenScenario:
        """Prepare one live turn. Diagnosis is profile-free; response sees post-attempt evidence.

        Supply hits/diagnosis to skip those calls. For immutable evaluation use
        respond_frozen instead: this method updates an enabled live profile.
        """
        profile = profile if self.use_profile else None
        if q.kind == "open" and profile is not None and known_correct is None:
            raise ValueError("unknown correctness cannot update mastery; supply reviewed known_correct "
                             "or replay a FrozenScenario with existing evidence")
        if intervention_id is not None and not is_retry:
            raise ValueError("intervention_id requires is_retry=True")
        if is_retry and profile is not None and intervention_id is None:
            raise ValueError("live assisted retry requires its preceding intervention_id")
        scenario = FrozenScenario(scenario_id or attempt_id or q.qid, q, student_letter,
                                  hits=list(hits) if hits is not None else self.retriever.retrieve(
                                      self._query(q, student_letter, student_message), self.k, q),
                                  history=history or [], target_concept=target_concept or q.lesson_id,
                                  objective=objective, student_message=student_message,
                                  reference_answer=reference_answer, known_correct=known_correct)
        if diagnosis is None:
            # Keep diagnosis reusable between profile/no-profile conditions.
            prior = self._fields(scenario, None)
            messages = [{"role": "system", "content": prompts.DIAGNOSIS_SYSTEM}, *scenario.history,
                        {"role": "user", "content": prompts.DIAGNOSIS_USER.format(**prior)}]
            scenario.raw_diagnosis = self.llm.chat(messages, max_new_tokens=200)
            scenario.diagnosis = parse_json_object(scenario.raw_diagnosis)
        else:
            scenario.diagnosis = copy.deepcopy(diagnosis)
        if profile is not None:
            d = scenario.diagnosis
            kw = dict(attempt_id=attempt_id, question_id=q.qid, student_letter=student_letter,
                      source_ids=[h.chunk.chunk_id for h in scenario.hits], quote=d.get("evidence"),
                      misconception=d.get("misconception"))
            if is_retry:
                profile.record_retry(scenario.target_concept, scenario.correctness(),
                                     intervention_id=intervention_id, **kw)
            else:
                profile.record_attempt(scenario.target_concept, q.lesson_name, scenario.correctness(), **kw)
            scenario.profile_snapshot = profile.to_dict()
        return scenario

    def respond_frozen(self, scenario: FrozenScenario) -> TurnResult:
        """Replay a snapshot without retrieval, diagnosis, or profile mutation."""
        scenario = copy.deepcopy(scenario)
        if self.condition == "no_retrieval":
            scenario.hits = []
        return self._respond_batch([scenario])[0]

    def _respond_batch(self, scenarios) -> List[TurnResult]:
        prepared, conversations = [], []
        for scenario in scenarios:
            profile = (StudentProfile.from_dict(scenario.profile_snapshot)
                       if self.use_profile and scenario.profile_snapshot is not None else None)
            f = self._fields(scenario, profile)
            concepts, sources = prompts.pedagogy_ids(scenario, self.use_profile)
            move, level = (None, None)
            if self.policy_mode == "rule":
                move, level = self._rule_move(scenario, profile)
                user = prompts.RESPONSE_USER.format(diagnosis=json.dumps(scenario.diagnosis),
                                                    move_instruction=prompts.MOVE_INSTRUCTIONS[move], **f)
                system = prompts.RESPONSE_SYSTEM
                conversations.append([{"role": "system", "content": system}, *scenario.history,
                                      {"role": "user", "content": user}])
            else:
                conversations.append(prompts.build_pedagogy_messages(scenario, self.use_profile))
            prepared.append((profile, f, concepts, sources, move, level))
        replies = self.llm.generate(conversations, max_new_tokens=320, temperature=0.0)
        if len(replies) != len(scenarios):
            raise ValueError("model returned a different number of responses than inputs")
        turns = []
        for scenario, raw, (profile, f, concepts, sources, move, level) in zip(scenarios, replies, prepared):
            error, fallback = None, False
            target, refs, response = scenario.target_concept, [], raw
            if self.policy_mode == "model":
                try:
                    obj = parse_pedagogical_output(raw, concepts, sources)
                    move, target, refs, response = (obj[k] for k in ("move", "target_concept", "source_ids", "response"))
                    level = _help_level(move)
                except ValueError as exc:
                    error, fallback = str(exc), True
                    LOG.warning("Pedagogy fallback for %s: %s", scenario.scenario_id, error)
                    move, level = self._rule_move(scenario, profile)
                    user = prompts.RESPONSE_USER.format(diagnosis=json.dumps(scenario.diagnosis),
                                                        move_instruction=prompts.MOVE_INSTRUCTIONS[move], **f)
                    response = self.llm.chat([{"role": "system", "content": prompts.RESPONSE_SYSTEM},
                                              *scenario.history, {"role": "user", "content": user}],
                                             max_new_tokens=220, temperature=0.0)
            turns.append(TurnResult(
                qid=scenario.question.qid, condition=self.condition, student_letter=scenario.student_letter,
                correct=scenario.correctness(), diagnosis=scenario.diagnosis,
                move=move, help_level=level, response=response, retrieved=sources,
                gold_lesson_retrieved=any(h.chunk.lesson_id == scenario.question.lesson_id for h in scenario.hits),
                raw_diagnosis=scenario.raw_diagnosis, target_concept=target, source_ids=refs,
                policy_mode=self.policy_mode, raw_pedagogy=raw if self.policy_mode == "model" else "",
                parse_error=error, fallback_used=fallback, scenario_id=scenario.scenario_id,
                profile_snapshot=profile.to_dict() if profile else None))
        return turns

    def step(self, q, student_letter, profile=None, **kw) -> TurnResult:
        scenario = self.freeze(q, student_letter, profile, **kw)
        turn = self.respond_frozen(scenario)
        if self.use_profile and profile is not None:
            turn.intervention_id = profile.record_intervention(
                # Link retry outcomes to the attempted concept even if the move targets a prerequisite.
                scenario.target_concept, turn.move, turn.help_level, turn.response,
                question_id=q.qid, source_ids=turn.source_ids, target_concept=turn.target_concept)
        return turn

    def step_batch(self, items, profile: Optional[StudentProfile] = None) -> List[TurnResult]:
        if self.use_profile and profile is not None:
            return [self.step(q, s, profile) for q, s in items]
        # Preserve batched diagnosis and response for profile-free baseline runs.
        scenarios = [self.freeze(q, s, diagnosis={}) for q, s in items]
        convs = [[{"role": "system", "content": prompts.DIAGNOSIS_SYSTEM},
                  {"role": "user", "content": prompts.DIAGNOSIS_USER.format(**self._fields(s, None))}]
                 for s in scenarios]
        raws = self.llm.generate(convs, max_new_tokens=200)
        if len(raws) != len(scenarios):
            raise ValueError("model returned a different number of diagnoses than inputs")
        for scenario, raw in zip(scenarios, raws):
            scenario.raw_diagnosis, scenario.diagnosis = raw, parse_json_object(raw)
        return self._respond_batch(scenarios)
