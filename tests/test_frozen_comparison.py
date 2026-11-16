"""Mock-only frozen comparison checks; no model weights or inference."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_tutor_eval as evaluation
from tutor_rag import prompts
from tutor_rag.llm import ChatLLM
from tutor_rag.pedagogy_data import read_jsonl, validate_record, write_jsonl


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "results"
        self.records = read_jsonl(ROOT / "tests/fixtures/pedagogy/evaluation.jsonl")
        self.scenarios = [(r, validate_record(r)) for r in self.records]
        self.before = [s.to_dict() for _, s in self.scenarios]
        self.metadata = {"model": "/local/base", "adapter": "/local/adapter", "scenarios": 2,
                         "base_revision": "unit-test", "generation": {"temperature": 0.0, "seed": 524}}
        guard = patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def run_pair(self):
        records, factory_calls = self.records, []

        class Model(ChatLLM):
            name, device = "mock model", "mps"

            def __init__(self, adapter):
                self.adapter, self.index = adapter, 0

            def generate(self, conversations, **settings):
                if conversations[0][0]["content"] == prompts.PEDAGOGY_SYSTEM:
                    scenario = records[self.index]["scenario"]
                    obj = {"move": "hint_1", "target_concept": scenario["target_concept"],
                           "response": "Which evidence would help?", "source_ids": []}
                    if self.adapter:
                        obj["move"] = "invented"
                    raw = "not json" if self.adapter and self.index == 0 else json.dumps(obj)
                    self.index += 1
                else:
                    raw = "Rule-selected fallback response."
                self.last_raw_outputs = ["<think>unfiltered debug trace</think>" + raw]
                return [raw]

        def factory(backend, **kwargs):
            factory_calls.append((backend, kwargs))
            return Model(kwargs["adapter_path"] is not None)

        with patch.object(evaluation, "build_llm", side_effect=factory), \
             patch.dict(sys.modules, {"torch": SimpleNamespace(manual_seed=lambda seed: None)}), \
             patch.dict(os.environ, {"TUTOR_ADAPTER_PATH": "/must/not/leak"}), \
             contextlib.redirect_stdout(io.StringIO()), self.assertLogs("tutor_rag.tutor", level="WARNING"):
            for condition in ("base", "adapter"):
                args = SimpleNamespace(backend="hf", load_in_4bit=False, seed=524,
                                       output_dir=self.output, comparison_condition=condition)
                evaluation.run_frozen_comparison(args, self.metadata, self.scenarios)
        return factory_calls

    def test_paired_prompts_structured_flags_fallbacks_and_report(self):
        calls = self.run_pair()
        self.assertIsNone(calls[0][1]["adapter_path"])
        self.assertEqual(calls[1][1]["adapter_path"], "/local/adapter")
        self.assertTrue(all(kwargs["offline"] and kwargs["batch_size"] == 1 for _, kwargs in calls))
        base = read_jsonl(self.output / "base.jsonl")
        adapter = read_jsonl(self.output / "adapter.jsonl")
        self.assertTrue(all(r["json_parsed"] and r["strategy_label_valid"] for r in base))
        self.assertFalse(adapter[0]["json_parsed"])
        self.assertTrue(adapter[1]["json_parsed"])
        self.assertFalse(adapter[1]["strategy_label_valid"])
        self.assertTrue(all(r["fallback_used"] and not r["structured_output_valid"] for r in adapter))
        self.assertEqual(adapter[0]["response"], "Rule-selected fallback response.")
        self.assertEqual(len(adapter[0]["generation_calls"]), 2)
        self.assertIn("<think>", adapter[0]["generation_calls"][0]["raw_outputs"][0])
        for a, b in zip(base, adapter):
            self.assertEqual(a["prompt_sha256"], b["prompt_sha256"])
            self.assertEqual(a["scenario_sha256"], b["scenario_sha256"])
            self.assertEqual(a["generation_calls"][0]["settings"], b["generation_calls"][0]["settings"])
        self.assertEqual(self.before, [s.to_dict() for _, s in self.scenarios])
        evaluation.comparison_report(self.output / "base.jsonl", self.output / "adapter.jsonl", self.output)
        report = (self.output / "comparison.md").read_text()
        self.assertIn("| Field | Base | Development adapter |", report)
        self.assertIn("Raw primary output", report)
        self.assertIn("Rule-selected fallback response.", report)
        self.assertIn("do not establish pedagogical improvement", report)

    def test_report_rejects_different_inputs_and_settings(self):
        self.run_pair()
        original = read_jsonl(self.output / "adapter.jsonl")
        for field in ("scenario_sha256", "prompt_sha256", "device", "comparison_metadata"):
            changed = copy.deepcopy(original)
            changed[0][field] = "different"
            write_jsonl(changed, self.output / "changed.jsonl")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "comparison mismatch"):
                evaluation.comparison_report(self.output / "base.jsonl", self.output / "changed.jsonl", self.output)
        self.assertFalse((self.output / "comparison.md").exists())

    def test_preflight_cli_never_constructs_a_model(self):
        with patch.object(evaluation, "comparison_preflight", return_value=(self.metadata, self.scenarios)), \
             patch.object(evaluation, "build_llm", side_effect=AssertionError("must not load weights")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            evaluation.main(["--frozen-scenarios", "unused.jsonl", "--comparison-condition", "base", "--preflight"])
        self.assertEqual(json.loads(output.getvalue())["scenarios"], 2)


if __name__ == "__main__":
    unittest.main()
