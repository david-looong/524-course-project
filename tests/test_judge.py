"""CPU tests for the judge: label parsing, the control set file, and judge-vs-reference comparison."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutor_rag.chunking import build_chunks  # noqa: E402
from tutor_rag.data import Lesson, Question, Topic  # noqa: E402
from tutor_rag.judge import DIMENSIONS, SCORE, compare_labels, judge_turns  # noqa: E402
from tutor_rag.llm import ScriptedLLM  # noqa: E402
from tutor_rag.policy import LADDER  # noqa: E402
from tutor_rag.retrieval import BM25Retriever  # noqa: E402
from tutor_rag.tutor import TurnResult  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ROOT / "data" / "samples" / "judge_controls.jsonl"
SAMPLE = ROOT / "data" / "samples" / "test_500.json"
MOVES = set(LADDER) | {"check_understanding", "diagnostic_question"}

Q = Question(qid="q1", lesson_id="L_1", lesson_name="plant cells", split="test", kind="mc",
             stem="Which organelle captures sunlight?",
             choices={"a": "cell wall", "b": "chloroplast", "c": "nucleus", "d": "vacuole"}, answer="b")
LESSONS = [Lesson("L_1", "plant cells", "test", [Topic("T_1", "L_1", "chloroplasts",
                                                     "Chloroplasts capture sunlight for photosynthesis.")]),
           Lesson("L_2", "volcanoes", "test", [Topic("T_2", "L_2", "lava", "Lava is molten rock.")])]


def _turn(response, move="hint_1"):
    return TurnResult(qid="q1", condition="rag", student_letter="a", correct=False, diagnosis={},
                      move=move, help_level=1, response=response)


def _read_controls():
    with open(CONTROLS) as f:
        return [json.loads(l) for l in f if l.strip()]


def test_judge_turns_maps_labels_and_tolerates_garbage():
    answers = iter([
        json.dumps({"mistake_identified": "Yes", "accurate_and_grounded": "partly",
                    "no_answer_reveal": "no", "actionable": "maybe", "rationale": "r"}),
        "not json at all",
    ])
    judge = ScriptedLLM(lambda msgs: next(answers))
    bm25 = BM25Retriever(build_chunks(LESSONS, "topic"))
    rows = judge_turns(judge, [_turn("a"), _turn("b")], {"q1": Q}, bm25)
    good, bad = rows
    assert good["mistake_identified"] == "yes" and good["mistake_identified_score"] == 1.0
    assert good["accurate_and_grounded_score"] == 0.5 and good["no_answer_reveal_score"] == 0.0
    assert good["actionable"] is None and good["actionable_score"] is None  # unknown label, not crashed
    assert all(bad[d] is None for d in DIMENSIONS)


def test_control_file_is_well_formed():
    controls = _read_controls()
    with open(SAMPLE) as f:
        sample = {d["qid"]: d for d in json.load(f)}
    assert len(controls) >= 12
    assert len({c["control_id"] for c in controls}) == len(controls)
    for c in controls:
        assert c["qid"] in sample, c["control_id"]
        assert c["student_letter"] in sample[c["qid"]]["choices"], c["control_id"]
        assert c["move"] in MOVES, c["control_id"]
        assert c["expected"], c["control_id"]
        for dim, label in c["expected"].items():
            assert dim in DIMENSIONS and label in SCORE, (c["control_id"], dim, label)
    # the set should exercise both ends of every scored dimension
    for dim in DIMENSIONS:
        labels = {c["expected"][dim] for c in controls if dim in c["expected"]}
        assert {"yes", "no"} <= labels, dim


def test_compare_labels_scores_only_given_dimensions():
    expected = [{"control_id": "a", "mistake_identified": "yes", "actionable": "no"},
                {"control_id": "b", "mistake_identified": "no"}]
    judged = [{"mistake_identified": "yes", "actionable": "yes", "rationale": "x"},
              {"mistake_identified": "no", "actionable": None, "rationale": "y"}]
    r = compare_labels(judged, expected)
    assert r["dimensions"]["mistake_identified"] == {"n": 2, "agreement": 1.0, "kappa": 1.0}
    assert r["dimensions"]["actionable"]["n"] == 1 and r["dimensions"]["actionable"]["agreement"] == 0.0
    assert r["disagreements"] == [{"item": "a", "dimension": "actionable", "expected": "no",
                                   "judged": "yes", "rationale": "x"}]
    nested = [{"control_id": e["control_id"], "expected": {k: v for k, v in e.items() if k != "control_id"}}
              for e in expected]
    assert compare_labels(judged, nested)["dimensions"] == r["dimensions"]
    with pytest.raises(ValueError):
        compare_labels(judged[:1], expected)
