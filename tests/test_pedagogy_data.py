"""Offline data/conversion tests; fake tokenizer checks are NOT Qwen3 validation."""
import copy
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_rag.mathdial import map_strategy
from tutor_rag.pedagogy_data import ValidationError, assign_grouped_splits, read_jsonl, validate_record
from tutor_rag.sft_format import format_example, tokenize_assistant_target
from tutor_rag.tutor import FrozenScenario

FIXTURES = Path(__file__).parent / "fixtures/pedagogy"


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.socket_guard = patch.object(socket, "socket", side_effect=AssertionError("network forbidden"))
        self.connection_guard = patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden"))
        self.socket_guard.start()
        self.connection_guard.start()
        self.addCleanup(self.socket_guard.stop)
        self.addCleanup(self.connection_guard.stop)
        self.sft = read_jsonl(FIXTURES / "custom_sft.jsonl")
        self.evaluation = read_jsonl(FIXTURES / "evaluation.jsonl")


class ConverterTests(OfflineTests):
    def test_mapping_is_conservative(self):
        self.assertEqual(map_strategy("telling")["mapped"], "explanation")
        for label in ("probing", "focus", "generic", "unknown", None):
            self.assertIsNone(map_strategy(label)["mapped"])
        mapped = map_strategy("probing", {"move": "diagnostic_question", "rationale": "Reviewed this utterance."})
        self.assertEqual(mapped["status"], "reviewed")
        with self.assertRaises(ValidationError):
            map_strategy("focus", {"move": "invented", "rationale": "x"})


class ValidationTests(OfflineTests):

    def test_missing_fields_and_provenance(self):
        for field in ("example_id", "episode_id", "family_id", "scenario", "timeline", "target", "provenance"):
            r = copy.deepcopy(self.sft[0]); del r[field]
            with self.subTest(field=field), self.assertRaises(ValidationError):
                validate_record(r)
        for field in ("author", "original_id", "annotation_source", "license", "schema_verified"):
            r = copy.deepcopy(self.sft[0]); del r["provenance"][field]
            with self.subTest(field=field), self.assertRaises(ValidationError):
                validate_record(r)
        r = copy.deepcopy(self.sft[0]); r["provenance"]["license"]["url"] = "not a URL"
        with self.assertRaisesRegex(ValidationError, "license"):
            validate_record(r)

    def test_grouped_split_assignment_is_stable_and_keeps_pairs(self):
        result = assign_grouped_splits(self.sft, seed=524)
        reversed_result = assign_grouped_splits(list(reversed(self.sft)), seed=524)
        self.assertEqual({r["example_id"]: r["split"] for r in result},
                         {r["example_id"]: r["split"] for r in reversed_result})
        self.assertEqual(len({r["split"] for r in result}), 1)
        self.assertEqual([r["split"] for r in self.sft], ["train", "train"])
        self.assertEqual(result[0]["provenance"]["original_split"], "train")
        with self.assertRaisesRegex(ValidationError, "evaluation"):
            assign_grouped_splits(self.evaluation)
        original_test = copy.deepcopy(self.sft[0])
        original_test["provenance"]["original_split"] = "test"
        with self.assertRaisesRegex(ValidationError, "original held-out"):
            assign_grouped_splits([original_test])

    def test_evaluation_schema_replays_and_rejects_training(self):
        scenario = validate_record(self.evaluation[0])
        self.assertIsInstance(scenario, FrozenScenario)
        with self.assertRaisesRegex(ValidationError, "evaluation scenario"):
            format_example(self.evaluation[0], allow_fixtures=True)
        r = copy.deepcopy(self.evaluation[0]); r["acceptable_moves"] = ["invented"]
        with self.assertRaisesRegex(ValidationError, "acceptable_moves"):
            validate_record(r)
        r = copy.deepcopy(self.evaluation[0]); r["split"] = "train"
        with self.assertRaisesRegex(ValidationError, "evaluation scenarios"):
            validate_record(r)


class FakeTokenizer:
    """Character tokens + explicit fake thinking stub; no HF/tokenizer dependencies."""
    is_fast = True
    chat_template = "fake-test-template"
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=False):
        assert not tokenize and enable_thinking is False
        result = ""
        for i, m in enumerate(messages):
            result += f"<{m['role']}>\n"
            if i == len(messages) - 1 and m['role'] == 'assistant':
                result += "<think>\n\n</think>\n\n"
            result += m['content'] + self.eos_token + '\n'
        if add_generation_prompt:
            result += "<assistant>\n<think>\n\n</think>\n\n"
        return result

    def __call__(self, value, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": list(map(ord, value)), "offset_mapping": [(i, i + 1) for i in range(len(value))]}

    def decode(self, ids, **kw):
        return ''.join(map(chr, ids))


class FormattingTests(OfflineTests):

    def test_mask_only_supervises_final_target_and_end_marker(self):
        r = copy.deepcopy(self.sft[0])
        r["scenario"]["history"] = [{"role": "user", "content": "Prior student message"},
                                     {"role": "assistant", "content": "Prior assistant reply remains masked"}]
        r["timeline"]["observed_through"]["history"] = [16, 17]
        formatted = format_example(r, allow_fixtures=True)
        tokenizer = FakeTokenizer()
        masked = tokenize_assistant_target(formatted, tokenizer)
        start, end = masked["target_character_span"]
        self.assertTrue(all(i == -100 for i in masked["labels"][:start]))
        selected = [i for i in masked["labels"] if i != -100]
        self.assertEqual(tokenizer.decode(selected), formatted["target_text"] + tokenizer.eos_token)
        self.assertTrue(all(i == -100 for i in masked["labels"][end:]))
        json_only = tokenize_assistant_target(formatted, tokenizer, include_eos=False)
        self.assertEqual(tokenizer.decode([i for i in json_only["labels"] if i != -100]), formatted["target_text"])
        with self.assertRaisesRegex(ValidationError, "max_length"):
            tokenize_assistant_target(formatted, tokenizer, max_length=1)

    def test_template_drift_and_boundary_tokens_fail_closed(self):
        formatted = format_example(self.sft[0], allow_fixtures=True)
        class Drift(FakeTokenizer):
            def apply_chat_template(self, *args, **kw):
                result = super().apply_chat_template(*args, **kw)
                return result + 'drift' if kw['add_generation_prompt'] else result
        with self.assertRaisesRegex(ValidationError, "template drift"):
            tokenize_assistant_target(formatted, Drift())
        class Boundary(FakeTokenizer):
            def __call__(self, value, **kw):
                result = super().__call__(value, **kw)
                start = value.index(formatted['target_text'])
                result['offset_mapping'][start] = (start - 1, start + 1)
                return result
        with self.assertRaisesRegex(ValidationError, "boundary"):
            tokenize_assistant_target(formatted, Boundary())


if __name__ == '__main__':
    unittest.main()
