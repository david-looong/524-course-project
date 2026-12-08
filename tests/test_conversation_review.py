"""Stage 1-3 checks without TQA download or GPU."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from tutor_rag.conversation import TutorConversation
from tutor_rag.data import Question, load_sample
from tutor_rag.llm import ScriptedLLM
from tutor_rag.policy import choose_move
from tutor_rag.profile import StudentProfile
from tutor_rag.tutor import Tutor
from review_pedagogy import select_cases


def q():
    return Question("q-1", "L-1", "plant cells", "val", "mc", "Which part makes food?",
                    {"a": "cell wall", "b": "chloroplast", "c": "nucleus"}, "b")


def scripted(messages):
    prompt = messages[-1]["content"]
    if "Assess the student's WRITTEN reasoning" in prompt:
        if "sunlight" in prompt.split("Student's new written explanation:")[-1].lower():
            return '{"status":"understood","feedback_basis":"sunlight"}'
        return '{"status":"needs_help","feedback_basis":"missing concept"}'
    if "Diagnose the student response" in prompt:
        return json.dumps({"concept": "photosynthesis", "misconception": "may confuse plant organelles",
                           "prerequisite": "", "evidence": ""})
    return "Please explain how energy from sunlight is captured."


def test_question_scoped_hints_precede_explanation():
    p = StudentProfile("s")
    for _ in range(3):
        p.record_help_outcome(3, True)
    p.record_attempt("L-1", "plant cells", False)
    assert choose_move(False, "L-1", p, shown_moves=()) == ("hint_1", 1)
    assert choose_move(False, "L-1", p, shown_moves=("hint_1",)) == ("hint_2", 2)
    assert choose_move(False, "L-1", p, shown_moves=("hint_1", "hint_2")) == ("explanation", 3)
    assert choose_move(False, "L-1", p, shown_moves=("hint_2",)) == ("hint_1", 1)


def test_written_followup_does_not_count_as_another_initial_attempt():
    p = StudentProfile("s")
    conversation = TutorConversation(Tutor(ScriptedLLM(scripted), condition="rag_profile"), q(), p)
    reply = conversation.submit("a")
    assert reply.move == "socratic_question"
    reply = conversation.submit("I think it's the wall because walls are firm")
    assert reply.move == "hint_1"
    assert p.concepts["L-1"].attempts == 1
    reply = conversation.submit("a")
    assert reply.move == "hint_2"
    reply = conversation.submit("a")
    assert reply.move == "explanation"
    assert p.concepts["L-1"].attempts == 1


def test_correct_letter_requires_explanation_and_can_complete():
    p = StudentProfile("s")
    conversation = TutorConversation(Tutor(ScriptedLLM(scripted), condition="rag_profile"), q(), p)
    reply = conversation.submit("b")
    assert reply.move == "check_understanding" and not reply.completed
    assert conversation.submit("b").move == "explain_reasoning"
    reply = conversation.submit("Chloroplasts capture sunlight for photosynthesis.")
    assert reply.move == "complete" and reply.completed and conversation.finished
    assert p.concepts["L-1"].attempts == 1
    assert p.concepts["L-1"].correct == 1


def test_fixed_30_case_review_sample():
    path = Path(__file__).resolve().parents[1] / "data/samples/val_300.json"
    items = select_cases(load_sample(path), 524)
    assert items == select_cases(load_sample(path), 524)
    assert len(items) == 30
    assert len({c.q.qid for c in items}) == 30
    assert Counter(c.q.kind for c in items) == {"mc": 15, "tf": 15}
    assert Counter(c.scenario.split("_")[0] for c in items) == {
        "initial": 12, "repeat": 10, "correct": 8,
    }
    assert Counter(c.scenario for c in items)["repeat_explanation"] == 3
    assert all(("hint_1" in c.shown_moves and "hint_2" in c.shown_moves)
               for c in items if c.scenario == "repeat_explanation")
