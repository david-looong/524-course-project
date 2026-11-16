"""Dependency-free offline tests. Run with python -B -m unittest discover -s tests -p test_foundations.py.

No model/data imports are required. All sockets are blocked, and model loaders are
fakes; miniature snapshot files below are fixtures, never usable model weights.
"""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutor_rag import config, prompts
from tutor_rag.chunking import Chunk
from tutor_rag.data import Question
from tutor_rag.llm import AnthropicChatLLM, HFChatLLM, ScriptedLLM
from tutor_rag.profile import StudentProfile
from tutor_rag.retrieval import DenseRetriever, Hit
from tutor_rag.tutor import FrozenScenario, Tutor, parse_pedagogical_output


def question():
    return Question("q1", "concept", "Local fixture", "test", "mc", "Which idea fits?",
                    {"a": "student choice", "b": "gold-only phrase"}, "b")


def hit():
    return Hit(Chunk("source1", "concept", "topic", "Local text", "Fixture evidence."), 1.0)


def structured(move="hint_1", target="concept", refs=None):
    return json.dumps({"move": move, "target_concept": target, "response": "Reconsider the evidence.",
                       "source_ids": ["source1"] if refs is None else refs})


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sockets = patch.object(socket, "socket", side_effect=AssertionError("network forbidden"))
        cls.connections = patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden"))
        cls.sockets.start()
        cls.connections.start()

    @classmethod
    def tearDownClass(cls):
        cls.connections.stop()
        cls.sockets.stop()


class ResourceTests(OfflineTests):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name).resolve()

    def snapshot(self, embedding=False):
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (self.path / name).write_text("{}")
        (self.path / "model.safetensors").write_bytes(b"fixture")
        if embedding:
            (self.path / "1_Pooling").mkdir()
            (self.path / "1_Pooling/config.json").write_text("{}")
            (self.path / "modules.json").write_text(json.dumps([
                {"path": "", "type": "sentence_transformers.models.Transformer"},
                {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]))

    def test_missing_remote_ids_fail_before_library_import(self):
        for action in (lambda: HFChatLLM("missing/remote-model", offline=True),
                       lambda: DenseRetriever([], "missing/embedding", offline=True)):
            with self.assertRaisesRegex(FileNotFoundError, "Manually provision"):
                action()
        with self.assertRaisesRegex(ValueError, "disabled"):
            AnthropicChatLLM(offline=True)

    def test_loaders_receive_local_only_and_optional_adapter(self):
        self.snapshot()
        adapter = self.path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
        calls = []
        base = SimpleNamespace(eval=lambda: base)
        tok = SimpleNamespace(pad_token="pad", eos_token="eos")

        def load(kind, result):
            def f(*args, **kw):
                calls.append((kind, args, kw))
                return result
            return SimpleNamespace(from_pretrained=f)

        modules = {"torch": SimpleNamespace(float16="fp16", float32="fp32"),
                   "transformers": SimpleNamespace(AutoTokenizer=load("tokenizer", tok),
                                                    AutoModelForCausalLM=load("model", base)),
                   "peft": SimpleNamespace(PeftModel=load("adapter", base))}
        with patch.dict(sys.modules, modules):
            plain = HFChatLLM(str(self.path), offline=True)
            tuned = HFChatLLM(str(self.path), offline=True, adapter_path=str(adapter))
        self.assertIsNone(plain.adapter_path)
        self.assertEqual(tuned.adapter_path, str(adapter))
        self.assertEqual([c[0] for c in calls].count("adapter"), 1)
        for kind, args, kw in calls:
            self.assertTrue(kw["local_files_only"])
            if kind != "adapter":
                self.assertFalse(kw["trust_remote_code"])


class ProfileTests(OfflineTests):
    def test_legacy_roundtrip_and_new_metadata(self):
        old = {"student_id": "s", "concepts": {"concept": {"name": "Topic", "attempts": 2,
               "correct": 1, "consecutive_misses": 1, "misconceptions": ["suspected idea"]}},
               "help_stats": {"1": {"used": 3, "succeeded": 2}}, "max_misconceptions": 3}
        p = StudentProfile.from_dict(old)
        self.assertEqual(p.mastery("concept"), 0.5)
        self.assertEqual(p.preferred_help_level(), 1)
        p.objectives = ["Explain a cause"]
        p.prerequisites = {"concept": ["prerequisite"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            p.save(path)
            restored = StudentProfile.load(path)
        self.assertEqual(restored.to_dict(), p.to_dict())
        self.assertEqual(old["concepts"]["concept"]["attempts"], 2)

    def test_assisted_outcome_link_and_mastery_evidence(self):
        p = StudentProfile("s")
        p.record_attempt("concept", "Topic", False, "possible error", attempt_id="first",
                         question_id="q1", source_ids=["source1"], quote="Fixture evidence")
        iid = p.record_intervention("concept", "hint_1", 1, "Hint", question_id="q1")
        p.record_retry("concept", True, intervention_id=iid, attempt_id="retry", question_id="q1")
        c = p.concepts["concept"]
        self.assertEqual((c.attempts, c.correct, c.assisted_attempts, c.assisted_correct), (1, 0, 1, 1))
        self.assertEqual(c.mastery(), 1 / 3)
        self.assertEqual(c.misconception_evidence[0]["attempt_id"], "first")
        self.assertEqual(p.interventions[0]["outcomes"], [{"attempt_id": "retry", "correct": True}])
        self.assertEqual(p.help_stats[1].succeeded, 1)
        before = p.to_dict()
        with self.assertRaisesRegex(ValueError, "already recorded"):
            p.record_retry("concept", True, attempt_id="retry")
        with self.assertRaisesRegex(ValueError, "another concept/student"):
            p.record_retry("concept", False, intervention_id="other-student:intervention:2")
        self.assertEqual(before, p.to_dict())


class TutorTests(OfflineTests):
    def scenario(self, profile=None):
        return FrozenScenario("case1", question(), "a", [hit()], {"concept": "topic"},
                              [{"role": "user", "content": "I am unsure."}],
                              profile.to_dict() if profile else None)

    def test_structured_validation_all_moves(self):
        for move in prompts.MOVE_INSTRUCTIONS:
            obj = parse_pedagogical_output(structured(move), ["concept"], ["source1"])
            self.assertEqual(obj["move"], move)
        for raw in ("not json", "[]", structured("invalid"), structured(target="invented"),
                    structured(refs=["invented"]), structured(refs=["source1", "source1"]),
                    '{"move": [], "response": "x"}', structured().replace('"hint_1"', 'null'),
                    structured().replace('"Reconsider the evidence."', 'false')):
            with self.assertRaises(ValueError):
                parse_pedagogical_output(raw, ["concept"], ["source1"])

    def test_model_bypasses_rule_and_rule_baseline_works(self):
        scenario = self.scenario()
        with patch("tutor_rag.tutor.choose_move", side_effect=AssertionError("rule should not run")):
            model = Tutor(ScriptedLLM(lambda _: structured("explanation")), policy_mode="model")
            result = model.respond_frozen(scenario)
        self.assertEqual(result.move, "explanation")
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.source_ids, ["source1"])
        rule = Tutor(ScriptedLLM(lambda _: "A guiding question."), policy_mode="rule")
        self.assertEqual(rule.respond_frozen(scenario).move, "socratic_question")

    def test_no_profile_removes_prompt_policy_and_fallback_access(self):
        p = StudentProfile("secret-student", objectives=["SECRET OBJECTIVE"])
        for _ in range(4):
            p.record_attempt("concept", "SECRET TOPIC", False, "SECRET MISCONCEPTION")
        scenario = self.scenario(p)
        before = p.to_dict()
        for mode in ("rule", "model"):
            seen = []
            def fake(messages):
                seen.append(messages)
                return "malformed" if mode == "model" and len(seen) == 1 else "A question."
            tutor = Tutor(ScriptedLLM(fake), condition="rag_profile", use_profile=False, policy_mode=mode)
            with self.assertLogs("tutor_rag.tutor", level="WARNING") if mode == "model" else nullcontext():
                result = tutor.respond_frozen(scenario)
            self.assertEqual(result.move, "socratic_question")
            self.assertIsNone(result.profile_snapshot)
            self.assertNotIn("SECRET", json.dumps(seen))
            self.assertNotIn("secret-student", json.dumps(seen))
            if mode == "model":
                self.assertTrue(result.fallback_used)
                self.assertIsNotNone(result.parse_error)
            # Live no-profile path also ignores and does not update the passed object.
            tutor.freeze(question(), "a", p, hits=[], diagnosis={})
            self.assertEqual(p.to_dict(), before)

    def test_frozen_json_roundtrip_identical_four_condition_inputs(self):
        p = StudentProfile("s")
        p.record_attempt("concept", "Topic", False)
        original = self.scenario(p)
        frozen = FrozenScenario.from_dict(json.loads(json.dumps(original.to_dict())))
        before = frozen.to_dict()
        seen = {}
        for condition, factors in config.EVALUATION_CONDITIONS.items():
            def fake(messages):
                seen[condition] = copy.deepcopy(messages)
                return structured()
            retriever = SimpleNamespace(retrieve=lambda *a: self.fail("frozen replay retrieved content"))
            tutor = Tutor(ScriptedLLM(fake), retriever, policy_mode="model", condition="rag",
                          use_profile=factors["use_profile"])
            result = tutor.respond_frozen(frozen)
            self.assertEqual(result.retrieved, ["source1"])
            self.assertEqual(frozen.to_dict(), before)
        self.assertEqual(seen["base_no_profile"], seen["finetuned_no_profile"])
        self.assertEqual(seen["base_profile"], seen["finetuned_profile"])
        self.assertIn("Fixture evidence.", str(seen["base_no_profile"]))
        self.assertEqual(p.concepts["concept"].attempts, 1)
        # Constructor copies nested inputs, too.
        p.record_attempt("concept", "Topic", False)
        self.assertEqual(original.profile_snapshot["concepts"]["concept"]["attempts"], 1)


if __name__ == "__main__":
    unittest.main()
