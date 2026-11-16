"""Offline trainer contracts. Dummy snapshots/tokenizers never load model weights."""
import copy
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_rag import config, training
from tutor_rag.llm import HFChatLLM
from tutor_rag.pedagogy_data import read_jsonl, write_jsonl
from test_pedagogy_data import FakeTokenizer


class Tokenizer(FakeTokenizer):
    pad_token_id = 0

    def __len__(self):
        return 256


class TrainingTests(unittest.TestCase):
    def setUp(self):
        for name in ("connect", "connect_ex"):
            guard = patch.object(socket.socket, name, side_effect=AssertionError("network forbidden"))
            guard.start()
            self.addCleanup(guard.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.settings = training.TrainingConfig(
            self.root / "train.jsonl", self.root / "validation.jsonl",
            model_dir=self.root / "model", tokenizer_dir=self.root / "tokenizer",
            output_dir=self.root / "run", model_revision="unit-test-revision",
            tokenizer_revision="unit-test-revision", max_length=20000)
        # In-memory test doubles for approved canonical records, never real training data.
        row = read_jsonl(Path(__file__).parent / "fixtures/pedagogy/custom_sft.jsonl")[0]
        row["provenance"].update(synthetic=False, dataset="Unit test", dataset_revision="unit-test")
        row["provenance"]["license"] = {"name": "Unit test license", "url": "https://example.org/license"}
        row.update(review_status="approved", profile_basis="recorded_evidence")
        self.train_row, self.val_row = row, copy.deepcopy(row)
        val = self.val_row
        val.update(example_id="unit:validation", episode_id="unit:val-episode",
                   family_id="unit:val-family", counterfactual_id=None, split="validation")
        val["provenance"]["original_id"] = "unit:val-original"
        val["scenario"]["scenario_id"] = val["example_id"]
        val["scenario"]["question"].update(qid="unit:val-question", stem="An isolated validation question?")
        for hit in val["scenario"]["hits"]:
            hit["chunk"]["lesson_id"] = "unit:val-lesson"
            hit["chunk"]["chunk_id"] += ":validation"
        val["target"]["source_ids"] = [h["chunk"]["chunk_id"] for h in val["scenario"]["hits"]]
        val["target"]["response"] = "Which separate observation would clarify the validation question?"
        self.write_data()
        for directory in (self.settings.model_dir, self.settings.tokenizer_dir):
            directory.mkdir()
            (directory / "config.json").write_text('{"vocab_size":256}')
            (directory / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer","chat_template":"unit-test"}')
            (directory / "tokenizer.json").write_text('{}')
        (self.settings.model_dir / "model.safetensors").write_bytes(b"dummy; never loaded")

    def write_data(self):
        write_jsonl([self.train_row], self.settings.train_file)
        write_jsonl([self.val_row], self.settings.validation_file)

    def preflight(self):
        environment = {"python": "unit-test", "libraries": {}, "device": "cuda", "cuda": {"available": True, "bf16": False}}
        with patch.object(training, "environment_report", return_value=(environment, [])), \
             patch.object(training, "load_local_tokenizer", return_value=Tokenizer()):
            return training.preflight(self.settings)

    def test_configuration_and_checkpoint_output(self):
        for field, value in (("rank", 0), ("dropout", 1), ("learning_rate", float("nan")),
                             ("epochs", -1), ("gradient_accumulation", 0), ("max_steps", 0)):
            settings = copy.deepcopy(self.settings)
            setattr(settings, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                settings.validate()
        settings = copy.deepcopy(self.settings)
        settings.output_dir = self.root
        with self.assertRaisesRegex(ValueError, "isolated"):
            settings.validate()
        args = training.training_arguments(self.settings.validate(), "fp16")
        self.assertEqual(Path(args["output_dir"]), self.root / "run/checkpoints")
        self.assertEqual(args["save_strategy"], "steps")
        self.assertEqual(args["eval_strategy"], "steps")
        self.assertFalse(args["remove_unused_columns"])
        self.assertEqual(args["label_smoothing_factor"], 0)
        self.assertEqual(args["report_to"], [])

    def test_eligibility_rejects_unapproved_synthetic_and_missing_provenance(self):
        mutations = [lambda r: r.update(review_status="needs_review"),
                     lambda r: r["provenance"].update(synthetic=True),
                     lambda r: r["provenance"]["license"].update(name=None),
                     lambda r: r["provenance"]["license"].update(url=None),
                     lambda r: r["provenance"].update(dataset_revision=None),
                     lambda r: r["provenance"].update(original_split="test"),
                     lambda r: r["provenance"]["label_mapping"].update(status="mapped"),
                     lambda r: r["provenance"].update(dataset="MathDial")]
        for mutate in mutations:
            row = copy.deepcopy(self.train_row)
            mutate(row)
            with self.assertRaises(ValueError):
                training.eligible_record(row, "train")
        with self.assertRaises(ValueError):
            training.eligible_record(self.train_row, "validation")

    def test_dataset_isolation_and_empty_exports(self):
        self.val_row["family_id"] = self.train_row["family_id"]
        self.write_data()
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("group overlap", " ".join(report["blockers"]))
        self.settings.train_file.write_text("")
        self.settings.validation_file.write_text("")
        report, _, _ = self.preflight()
        self.assertEqual(report["data"]["train"]["eligible"], 0)
        self.assertEqual(report["data"]["validation"]["eligible"], 0)
        self.assertFalse(report["real_tokenizer_masks_verified"])
        self.assertEqual(report["mask_verification_status"], "not_run_no_eligible_examples")
        self.assertNotIn("real-tokenizer assistant masks are not verified", " ".join(report["blockers"]))
        self.assertIn("train export is empty", " ".join(report["blockers"]))
        with patch.object(training, "preflight", return_value=(report, None, {})):
            with self.assertRaisesRegex(ValueError, "Training blocked"):
                training.train(self.settings)
        self.assertFalse(self.settings.output_dir.exists())

    def test_revisions_resolve_from_local_snapshot_and_matching_tokenizer(self):
        revision = "a" * 40
        (self.settings.model_dir / "REVISION.txt").write_text(revision + "\n")
        self.settings.model_revision = self.settings.tokenizer_revision = ""
        report, _, _ = self.preflight()
        self.assertTrue(report["ready_for_training"], report["blockers"])
        self.assertEqual(report["configuration"]["model_revision"], revision)
        self.assertEqual(report["configuration"]["tokenizer_revision"], revision)
        self.assertEqual(report["revision_sources"]["tokenizer"], "byte-matching base tokenizer")
        self.assertTrue(report["model_files_present"])
        self.assertTrue(report["tokenizer_matches_base"])

        # A different tokenizer identity cannot borrow an unrecorded revision.
        self.settings.tokenizer_revision = ""
        self.settings.tokenizer_id = "another/tokenizer"
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("set --tokenizer-revision", " ".join(report["blockers"]))

    def test_invalid_or_conflicting_revision_stays_blocked(self):
        revision_file = self.settings.model_dir / "REVISION.txt"
        revision_file.write_text("main\n")
        self.settings.model_revision = self.settings.tokenizer_revision = ""
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("exact 40-character", " ".join(report["blockers"]))
        revision_file.write_text("a" * 40)
        self.settings.model_revision = "b" * 40
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("disagrees with", " ".join(report["blockers"]))

    def test_environment_reports_validated_transformers_range(self):
        versions = {"torch": "2.15.0", "transformers": "5.23.0", "accelerate": "1.15.0",
                    "peft": "0.21.3", "jinja2": "3.1.6", "tokenizers": "0.23.3", "safetensors": "0.8.0"}
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0))
        with patch.object(training.importlib.metadata, "version", side_effect=lambda name: versions[name]), \
             patch.dict(sys.modules, {"torch": fake_torch}):
            report, blockers = training.environment_report()
            self.assertIn("transformers 5.23.0 is unsupported", " ".join(blockers))
            versions["transformers"] = "4.57.0"
            _, blockers = training.environment_report()
            self.assertNotIn("transformers", " ".join(blockers))

    def test_device_priority_precision_and_cuda_only_qlora(self):
        versions = {"torch": "2.15.0", "transformers": "4.57.6", "accelerate": "1.15.0",
                    "peft": "0.21.3", "jinja2": "3.1.6", "tokenizers": "0.22.2",
                    "safetensors": "0.8.0", "bitsandbytes": "0.49.0"}
        for cuda, mps, expected in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: int(cuda),
                                     is_bf16_supported=lambda: False),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
            with self.subTest(device=expected), \
                 patch.object(training.importlib.metadata, "version", side_effect=lambda name: versions[name]), \
                 patch.object(training.sys, "version_info", (3, 11, 0)), \
                 patch.dict(sys.modules, {"torch": torch}), \
                 patch.object(training, "load_local_tokenizer", return_value=Tokenizer()):
                self.assertEqual(config.select_device(torch), expected)
                report, _, _ = training.preflight(self.settings)
                self.assertTrue(report["ready_for_training"], report["blockers"])
                precision = "fp16" if cuda else "fp32"
                self.assertEqual(report["resolved_device"], expected)
                self.assertEqual(report["resolved_precision"], precision)
                args = training.training_arguments(self.settings, precision, expected)
                self.assertEqual(args["use_cpu"], expected == "cpu")
                self.assertEqual(args["full_determinism"], expected != "mps")
                _, blockers = training.environment_report(qlora=True)
                self.assertEqual(any("QLoRA requires CUDA" in b for b in blockers), not cuda)

    def test_development_accepts_unreviewed_data_but_keeps_isolation(self):
        for row in (self.train_row, self.val_row):
            row.update(development_only=True, review_status="needs_review")
            row["provenance"]["license"] = {"name": None, "url": None}
            row["provenance"]["label_mapping"]["status"] = "mapped"
        self.write_data()
        self.settings.development = True
        report, _, _ = self.preflight()
        self.assertTrue(report["ready_for_training"], report["blockers"])
        self.assertTrue(report["development_only"])
        self.assertFalse(report["experiment_ready"])
        self.assertEqual(self.settings.max_steps, 5)
        self.settings.development = False
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("development-only data", " ".join(report["blockers"]))
        self.settings.development = True
        self.val_row["family_id"] = self.train_row["family_id"]
        self.write_data()
        report, _, _ = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertIn("group overlap", " ".join(report["blockers"]))

    def test_development_export_preserves_source_and_approval_state(self):
        from tutor_rag.mathdial_review import candidate_hash
        candidates = []
        for split, row in (("train", self.train_row), ("validation", self.val_row)):
            row = copy.deepcopy(row)
            row["provenance"]["source_record_sha256"] = "unit-test"
            candidate = {"example_id": row["example_id"], "record": row,
                         "teacher_response": row["target"]["response"], "original_label": "telling",
                         "assigned_split": split, "block_reasons": [],
                         "proposal": {"move": "explanation", "rationale": "Unit-test heuristic"}}
            candidate["candidate_sha256"] = candidate_hash(candidate)
            candidates.append(candidate)
        blocked = copy.deepcopy(candidates[0])
        blocked["block_reasons"] = ["publisher_test_problem_id_overlap"]
        source = self.root / "candidates.jsonl"
        write_jsonl([blocked] + candidates, source)
        original = source.read_bytes()
        out = self.root / "dev-export"
        with patch.object(config, "SCRATCH_DIR", self.root):
            manifest = training.prepare_development_data(source, out, 1, 1)
            self.assertEqual(manifest["counts"], {"train": 1, "validation": 1})
            with self.assertRaisesRegex(ValueError, "already exists"):
                training.prepare_development_data(source, out, 1, 1)
        exported = read_jsonl(out / "train.jsonl")[0]
        self.assertEqual(source.read_bytes(), original)
        self.assertTrue(exported["development_only"])
        self.assertEqual(exported["review_status"], "needs_review")
        self.assertEqual(exported["provenance"]["label_mapping"]["status"], "mapped")
        self.assertNotIn("manual_review", exported["provenance"])
        with self.assertRaises(ValueError):
            training.eligible_record(exported, "train")

    def test_collator_keeps_masks_and_padding_and_rejects_invalid_spans(self):
        features = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                    {"input_ids": [4, 5], "labels": [-100, 5]}]
        original = copy.deepcopy(features)
        fake_torch = SimpleNamespace(long="int64", tensor=lambda values, dtype: values)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            for side in ("left", "right"):
                batch = training.MaskedCollator(0, 3, side)(features)
                self.assertEqual([v for v in batch["labels"][1] if v != -100], [5])
                for labels, attention in zip(batch["labels"], batch["attention_mask"]):
                    self.assertTrue(all(v == -100 for v, a in zip(labels, attention) if a == 0))
            for invalid in ([{"input_ids": [1], "labels": [-100]}],
                            [{"input_ids": [1], "labels": [2]}]):
                with self.assertRaises(ValueError):
                    training.MaskedCollator(0, 3)(invalid)
            with self.assertRaises(ValueError):
                training.MaskedCollator(0, 1)(features)
        self.assertEqual(features, original)

    def test_preflight_without_weights_reports_counts_lengths_and_steps(self):
        # Move the dummy file aside; preflight must still inspect all tokenizer masks.
        weight = self.settings.model_dir / "model.safetensors"
        weight.rename(weight.with_suffix(".not-weights"))
        self.settings.gradient_accumulation = 2
        report, _, encoded = self.preflight()
        self.assertFalse(report["ready_for_training"])
        self.assertTrue(report["real_tokenizer_masks_verified"])
        self.assertEqual(report["data"]["train"]["eligible"], 1)
        self.assertEqual(report["data"]["validation"]["strategies"], {"socratic_question": 1})
        self.assertEqual(report["data"]["train"]["profile_present"], 1)
        self.assertEqual(report["effective_batch_size"], 2)
        self.assertEqual(report["estimated_optimizer_steps"], 1)
        self.assertEqual(report["token_lengths"]["train"]["n"], 1)
        self.assertEqual(set(encoded["train"][0]), {"input_ids", "attention_mask", "labels",
                         "target_token_count", "target_character_span", "enable_thinking"})
        self.assertFalse(self.settings.output_dir.exists())

    def test_mask_verification_and_output_reuse_fail_closed(self):
        self.settings.max_length = 1
        report, _, _ = self.preflight()
        self.assertFalse(report["real_tokenizer_masks_verified"])
        self.assertIn("max_length", " ".join(report["blockers"]))
        self.settings.output_dir.mkdir()
        report, _, _ = self.preflight()
        self.assertIn("output directory already exists", " ".join(report["blockers"]))
        with patch.object(training, "load_local_tokenizer", side_effect=ImportError("missing tokenizer")), \
             patch.object(training, "environment_report", return_value=({"device": "cpu", "cuda": {"bf16": False}}, [])):
            report, _, _ = training.preflight(self.settings)
        self.assertFalse(report["ready_for_training"])
        self.assertIn("missing tokenizer", " ".join(report["blockers"]))

    def test_profile_absent_records_remain_absent(self):
        for row in (self.train_row, self.val_row):
            row["profile_basis"] = "unknown"
            row["scenario"]["profile_snapshot"] = None
            row["timeline"]["observed_through"]["profile"] = None
        self.write_data()
        report, _, _ = self.preflight()
        self.assertTrue(report["ready_for_training"], report["blockers"])
        self.assertEqual(report["data"]["train"]["profile_present"], 0)
        self.assertEqual(report["data"]["train"]["profile_absent"], 1)

    def test_adapter_base_compatibility_before_peft_import(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        (adapter / "adapter_model.safetensors").write_bytes(b"unit test")
        (adapter / "training_provenance.json").write_text(json.dumps({
            "model_config_sha256": training.file_sha256(self.settings.model_dir / "config.json"),
            "base_tokenizer_sha256": {"tokenizer.json": training.file_sha256(self.settings.model_dir / "tokenizer.json")}}))
        config.validate_adapter_base(adapter, self.settings.model_dir)
        (self.settings.model_dir / "tokenizer.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "tokenizer/base mismatch"):
            training.tokenizer_compatibility(self.settings.model_dir, self.settings.tokenizer_dir)
        with self.assertRaisesRegex(ValueError, "Adapter/base mismatch"):
            HFChatLLM(str(self.settings.model_dir), adapter_path=str(adapter), offline=True)

    def test_mock_training_preserves_encoded_data_and_saves_adapter_provenance(self):
        report, tokenizer, encoded = self.preflight()
        self.assertTrue(report["ready_for_training"], report["blockers"])
        original = copy.deepcopy(encoded)
        observed = {}

        class Model:
            config = SimpleNamespace(use_cache=True)
            supports_gradient_checkpointing = True

            def enable_input_require_grads(self):
                observed["input_grads"] = True

            def save_pretrained(self, directory, **kwargs):
                path = Path(directory)
                path.mkdir()
                (path / "adapter_config.json").write_text('{"peft_type":"LORA"}')
                (path / "adapter_model.safetensors").write_bytes(b"dummy adapter; never loaded")

        model = Model()

        def load_model(path, **kwargs):
            observed["loader"] = kwargs
            return model

        class Lora:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

            def to_dict(self):
                return dict(vars(self))

        class Arguments:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def to_dict(self):
                return self.kwargs

        class Trainer:
            def __init__(self, **kwargs):
                observed["trainer"] = kwargs
                self.state = SimpleNamespace(log_history=[{"loss": 1.0}, {"eval_loss": 1.1}])
                self.path = Path(kwargs["args"].kwargs["output_dir"])
                self.path.mkdir(parents=True)
                observed["batch"] = kwargs["data_collator"](kwargs["train_dataset"])

            def train(self):
                return SimpleNamespace(metrics={"train_loss": 1.0})

            def evaluate(self):
                return {"eval_loss": 1.1}

            def save_metrics(self, *args):
                pass

            def save_state(self):
                (self.path / "trainer_state.json").write_text('{}')

        def save_tokenizer(directory):
            (Path(directory) / "tokenizer.json").write_text('{}')

        tokenizer.save_pretrained = save_tokenizer
        modules = {"torch": SimpleNamespace(float16="fp16", bfloat16="bf16", float32="fp32", long="int64",
                                             tensor=lambda value, dtype: value),
                   "transformers": SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
                       Trainer=Trainer, TrainingArguments=Arguments, set_seed=lambda seed: None),
                   "peft": SimpleNamespace(LoraConfig=Lora, get_peft_model=lambda base, cfg: base,
                                             prepare_model_for_kbit_training=lambda *a, **k: model)}
        with patch.object(training, "preflight", return_value=(report, tokenizer, encoded)), \
             patch.dict(sys.modules, modules):
            manifest = training.train(self.settings)
        self.assertEqual(manifest["status"], "complete")
        self.assertTrue(observed["loader"]["local_files_only"])
        self.assertFalse(observed["loader"]["trust_remote_code"])
        self.assertEqual(encoded, original)
        self.assertEqual(observed["batch"]["labels"][0], encoded["train"][0]["labels"])
        self.assertEqual(observed["trainer"]["eval_dataset"], encoded["validation"])
        self.assertFalse(model.config.use_cache)
        for name in ("manifest.json", "configuration.json", "adapter_configuration.json", "trainer_arguments.json",
                     "metrics.json", "loss_history.json", "checkpoints/trainer_state.json", "adapter/adapter_model.safetensors"):
            self.assertTrue((self.settings.output_dir / name).is_file(), name)
        config.validate_adapter_base(self.settings.output_dir / "adapter", self.settings.model_dir)

        # Exercise QLoRA wiring with the same fake objects; no GPU/weights are used.
        self.settings.qlora = True
        self.settings.output_dir = self.root / "qlora-run"
        modules["transformers"].BitsAndBytesConfig = lambda **kwargs: kwargs
        def prepare_kbit(base, **kwargs):
            observed["prepare_kbit"] = kwargs
            return base
        modules["peft"].prepare_model_for_kbit_training = prepare_kbit
        with patch.object(training, "preflight", return_value=(report, tokenizer, encoded)), \
             patch.dict(sys.modules, modules):
            training.train(self.settings)
        self.assertEqual(observed["loader"]["device_map"], {"": 0})
        self.assertEqual(observed["loader"]["quantization_config"]["bnb_4bit_quant_type"], "nf4")
        self.assertTrue(observed["prepare_kbit"]["use_gradient_checkpointing"])

        for device in ("mps", "cpu"):
            self.settings.qlora = False
            self.settings.development = True
            self.settings.output_dir = self.root / f"development-{device}"
            device_report = dict(report, resolved_device=device, resolved_precision="fp32",
                                 development_only=True, mode="development", experiment_ready=False)
            with patch.object(training, "preflight", return_value=(device_report, tokenizer, encoded)), \
                 patch.dict(sys.modules, modules):
                result = training.train(self.settings)
            self.assertTrue(result["development_only"])
            self.assertEqual(observed["loader"]["torch_dtype"], "fp32")
            self.assertNotIn("quantization_config", observed["loader"])
            self.assertEqual(observed["trainer"]["args"].kwargs["use_cpu"], device == "cpu")
            provenance = json.loads((self.settings.output_dir / "adapter/training_provenance.json").read_text())
            self.assertTrue(provenance["development_only"])

    def test_cli_defaults_to_preflight(self):
        import contextlib
        import io
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import train_pedagogy
        with patch.object(train_pedagogy, "preflight", return_value=({"ready_for_training": False}, None, {})), \
             patch.object(train_pedagogy, "train", side_effect=AssertionError("must not train")), \
             contextlib.redirect_stdout(io.StringIO()):
            code = train_pedagogy.main(["--train-file", str(self.settings.train_file),
                                        "--validation-file", str(self.settings.validation_file)])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
