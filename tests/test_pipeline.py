"""Fast CPU tests on a tiny fake corpus (no dataset download, no GPU). Run: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutor_rag.chunking import build_chunks  # noqa: E402
from tutor_rag.data import Lesson, Question, Topic, _lesson_from_json, _questions_from_json  # noqa: E402
from tutor_rag.llm import ScriptedLLM  # noqa: E402
from tutor_rag.metrics import cohen_kappa, lesson_recall_at_k  # noqa: E402
from tutor_rag.policy import choose_move  # noqa: E402
from tutor_rag.profile import StudentProfile  # noqa: E402
from tutor_rag.qa import parse_letter, run_qa  # noqa: E402
from tutor_rag.retrieval import BM25Retriever, HybridRetriever, OracleRetriever, question_to_query  # noqa: E402
from tutor_rag.tutor import Tutor  # noqa: E402

RAW = {
    "globalID": "L_0001", "lessonName": "plant cells",
    "topics": {
        "T_0001": {"topicName": "chloroplasts", "content": {"text": "Chloroplasts capture sunlight for photosynthesis."}},
        "T_0002": {"topicName": "cell wall", "content": {"text": "The cell wall gives plant cells a rigid shape."}},
    },
    "adjunctTopics": {"Vocabulary": {"chloroplast": "organelle where photosynthesis happens"},
                      "Recall": {"content": {"text": "1. What do chloroplasts do?"}}},
    "questions": {"nonDiagramQuestions": {
        "NDQ_1": {"questionSubType": "Multiple Choice", "beingAsked": {"processedText": "Which organelle captures sunlight?"},
                  "answerChoices": {k: {"processedText": v} for k, v in
                                    {"a": "cell wall", "b": "chloroplast", "c": "nucleus", "d": "vacuole"}.items()},
                  "correctAnswer": {"processedText": "b"}},
        "NDQ_2": {"questionSubType": "Matching", "beingAsked": {"processedText": "x"}, "answerChoices": {},
                  "correctAnswer": {"processedText": "a"}},
        "NDQ_3": {"questionSubType": "True or False", "beingAsked": {"processedText": "Broken key"},
                  "answerChoices": {"a": {"processedText": "true"}, "b": {"processedText": "false"}},
                  "correctAnswer": {"processedText": "z"}},
    }},
}

OTHER = Lesson("L_0002", "volcanoes", "test", [Topic("T_0009", "L_0002", "lava", "Lava is molten rock from a volcano.")])


def _corpus():
    lesson = _lesson_from_json(RAW, "train")
    return [lesson, OTHER], _questions_from_json(RAW, "train")


def test_loader_keeps_mc_tf_and_drops_matching_and_broken():
    _, qs = _corpus()
    assert [q.qid for q in qs] == ["NDQ_1"]
    q = qs[0]
    assert q.answer == "b" and q.distractors == ["a", "c", "d"] and q.kind == "mc"


def test_chunking_and_retrieval():
    lessons, qs = _corpus()
    chunks = build_chunks(lessons, "topic")
    assert len(chunks) == 3
    assert not any("Recall" in c.chunk_id for c in build_chunks(lessons, "topic+adjunct"))
    bm25 = BM25Retriever(chunks)
    q = qs[0]
    hits = bm25.retrieve(question_to_query(q), 2)
    assert lesson_recall_at_k(hits, q.lesson_id, 1) == 1.0
    assert all(h.chunk.lesson_id == "L_0001" for h in OracleRetriever(bm25).retrieve("lava", 5, q))
    assert len(HybridRetriever([bm25, bm25]).retrieve("lava", 1)) == 1
    assert len(build_chunks(lessons, "window")) == 2


def test_parse_letter():
    _, qs = _corpus()
    q = qs[0]
    assert parse_letter("B", q) == "b"
    assert parse_letter("Answer: c.", q) == "c"
    assert parse_letter("the chloroplast", q) == "b"


def test_run_qa_with_scripted_llm():
    lessons, qs = _corpus()
    recs = run_qa(ScriptedLLM(lambda m: "b"), qs, BM25Retriever(build_chunks(lessons)), k=2)
    assert recs[0]["correct"] and recs[0]["gold_lesson_retrieved"]


def test_profile_and_policy_escalate():
    p = StudentProfile("s")
    assert choose_move(True, "L", p) == ("check_understanding", -1)
    p.record_attempt("L", "plants", False)
    assert choose_move(False, "L", p)[1] == 0
    p.record_retry("L", False)
    assert choose_move(False, "L", p)[1] == 1
    for _ in range(3):
        p.record_help_outcome(0, False)
        p.record_help_outcome(1, True)
    assert p.preferred_help_level() == 1
    p.record_retry("L", True)
    p.record_attempt("L", "plants", False)
    assert choose_move(False, "L", p) == ("hint_1", 1)  # starts at the student's effective level


def test_profile_roundtrip(tmp_path):
    p = StudentProfile("s")
    p.record_attempt("L", "plants", False, "thinks cell walls make food")
    p.record_help_outcome(2, True)
    p.save(tmp_path / "p.json")
    q = StudentProfile.load(tmp_path / "p.json")
    assert q.concepts["L"].misconceptions == ["thinks cell walls make food"] and q.help_stats[2].succeeded == 1


def test_tutor_turn_end_to_end():
    lessons, qs = _corpus()

    def fake(msgs):
        if "Diagnose" in msgs[-1]["content"]:
            return '{"concept": "chloroplast function", "misconception": "confuses wall and chloroplast"}'
        return "What part of the plant cell is green?"

    tutor = Tutor(ScriptedLLM(fake), BM25Retriever(build_chunks(lessons)), 2, "rag_profile")
    p = StudentProfile("s")
    (turn,) = tutor.step_batch([(qs[0], "a")], p)
    assert not turn.correct and turn.diagnosis["concept"] == "chloroplast function"
    assert turn.move == "socratic_question" and turn.gold_lesson_retrieved
    assert p.concepts["L_0001"].misconceptions == ["confuses wall and chloroplast"]


def test_kappa():
    assert cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"]) == 1.0
