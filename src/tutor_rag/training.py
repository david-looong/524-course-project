"""Offline pedagogical LoRA SFT on CUDA/MPS/CPU; preflight never loads weights."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Optional

from . import config
from .pedagogy_data import ValidationError, read_jsonl, require, validate_dataset, validate_record, write_jsonl
from .sft_format import (format_example, load_local_tokenizer, pad_tokenized_batch,
                         tokenize_assistant_target)

MINIMUM_VERSIONS = {"torch": (2, 2), "transformers": (4, 51),
                    "accelerate": (0, 30), "peft": (0, 15), "jinja2": (3, 1)}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class TrainingConfig:
    train_file: Path
    validation_file: Path
    model_dir: Path = Path(config.LOCAL_MODEL_PATH or config.DATA_DIR / "models" / "Qwen3-4B")
    tokenizer_dir: Path = config.TOKENIZER_DIR
    output_dir: Optional[Path] = None
    model_id: str = config.TUTOR_MODEL
    model_revision: str = ""
    tokenizer_id: str = config.TUTOR_MODEL
    tokenizer_revision: str = ""
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    learning_rate: float = 1e-4
    max_length: int = 2048
    epochs: float = 1.0
    batch_size: int = 1
    gradient_accumulation: int = 16
    gradient_checkpointing: bool = True
    qlora: bool = False
    precision: str = "auto"
    seed: int = config.SEED
    max_steps: int = -1
    save_steps: int = 50
    eval_steps: int = 50
    use_profile: bool = True
    development: bool = False

    def validate(self):
        if self.output_dir is None:
            self.output_dir = config.RESULTS_DIR / "training" / ("development_lora" if self.development else "pedagogy_lora")
        if self.development and self.max_steps == -1:
            self.max_steps = 5
        for name in ("train_file", "validation_file", "model_dir", "tokenizer_dir", "output_dir"):
            setattr(self, name, Path(getattr(self, name)).expanduser().resolve())
        for name in ("rank", "alpha", "max_length", "batch_size", "gradient_accumulation",
                     "save_steps", "eval_steps"):
            value = getattr(self, name)
            require(type(value) is int and value > 0, f"{name} must be a positive integer")
        for name in ("learning_rate", "epochs"):
            value = getattr(self, name)
            require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                    f"{name} must be positive and finite")
        require(type(self.dropout) in (int, float) and math.isfinite(self.dropout)
                and 0 <= self.dropout < 1, "dropout must be in [0, 1)")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "seed must be a uint32")
        require(type(self.max_steps) is int and (self.max_steps == -1 or self.max_steps > 0),
                "max_steps must be -1 or positive")
        require(self.precision in {"auto", "fp16", "bf16", "fp32"}, "precision must be auto, fp16, bf16, or fp32")
        for name in ("model_id", "tokenizer_id"):
            require(isinstance(getattr(self, name), str) and getattr(self, name).strip(), f"missing {name}")
        for name in ("model_revision", "tokenizer_revision"):
            require(isinstance(getattr(self, name), str), f"{name} must be a string")
        require(self.train_file != self.validation_file, "training and validation files must differ")
        for source in (self.train_file, self.validation_file, self.model_dir, self.tokenizer_dir):
            require(self.output_dir != source and self.output_dir not in source.parents
                    and source not in self.output_dir.parents, "output directory must be isolated from inputs")
        return self

    def resolved(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def snapshot_revision(directory):
    """Read a locally recorded pinned HF commit; never resolve a revision online."""
    path = directory / "REVISION.txt"
    if not path.is_file():
        return ""
    revision = path.read_text().strip()
    require(re.fullmatch(r"[0-9a-fA-F]{40}", revision) is not None,
            f"{path} must contain one exact 40-character Hugging Face commit hash")
    return revision.lower()


def eligible_record(row, split, development=False):
    """Apply the same gates to validation targets; format_example only flags train."""
    validate_record(row)
    require(row["kind"] == "sft" and row["split"] == split, f"expected {split} SFT records")
    p = row["provenance"]
    require(p["original_split"] not in {"test", "val", "validation"},
            "publisher held-out targets cannot enter SFT train/validation exports")
    if development:
        return
    require(not row.get("development_only"), "development-only data cannot be used for an experiment")
    require(not p["synthetic"] and row["profile_basis"] != "synthetic_evidence",
            "synthetic test fixtures cannot be used for training or validation loss")
    require(row["review_status"] == "approved" and p["label_mapping"]["status"] == "reviewed",
            "every target requires approved human review and a reviewed strategy label")
    require(p["schema_verified"], "source schema is unverified")
    require(bool(p["license"]["name"]) and bool(p["license"]["url"]),
            "training requires confirmed license name and HTTPS license URL")
    require(bool(p["dataset_revision"]), "training requires provenance.dataset_revision")
    if p["dataset"].casefold() == "mathdial":
        review = p.get("manual_review", {})
        require(isinstance(review, dict) and review.get("decision") == "approve" and review.get("quality_approved") is True
                and bool(review.get("reviewer")) and bool(review.get("rationale")),
                "MathDial requires its explicit human approval metadata")


def inspect_data(settings):
    rows, formatted, counts, hashes, blockers = {}, {}, {}, {}, []
    for split, path in (("train", settings.train_file), ("validation", settings.validation_file)):
        rows[split], formatted[split] = [], []
        try:
            hashes[split] = file_sha256(path)
            rows[split] = read_jsonl(path)
        except (OSError, ValueError) as exc:
            blockers.append(f"{split}: {exc}")
        if not rows[split]:
            needed = "canonical development examples" if settings.development else "reviewed non-synthetic examples"
            blockers.append(f"{split} export is empty; {needed} are required")
        eligible = []
        for i, row in enumerate(rows[split]):
            try:
                eligible_record(row, split, development=settings.development)
                formatted[split].append(format_example(row, use_profile=settings.use_profile,
                    allow_unreviewed=settings.development, allow_fixtures=settings.development))
                eligible.append(row)
            except (ValueError, TypeError, KeyError) as exc:
                blockers.append(f"{split} record {i + 1} ({row.get('example_id', '?')}): {exc}")
        present = sum(r["scenario"]["profile_snapshot"] is not None for r in eligible)
        counts[split] = {"records": len(rows[split]), "eligible": len(eligible),
                         "strategies": dict(Counter(r["target"]["move"] for r in eligible)),
                         "profile_present": present, "profile_absent": len(eligible) - present,
                         "profile_in_prompt": present if settings.use_profile else 0}
    if all(rows.values()):
        try:
            validate_dataset(rows["train"], rows["validation"])
        except (ValueError, TypeError, KeyError) as exc:
            blockers.append(f"dataset isolation/validation: {exc}")
    return formatted, counts, hashes, blockers


def prepare_development_data(candidate_file, output_dir, train_limit=8, validation_limit=2):
    """Export a tiny unreviewed plumbing dataset without changing any approvals."""
    from .mathdial import candidate_to_record
    from .mathdial_review import candidate_hash

    out = Path(output_dir).expanduser().resolve()
    require(config.SCRATCH_DIR.resolve() in out.parents, "development exports must be under scratch/")
    require(not out.exists(), "development output already exists; choose a new directory")
    require(train_limit > 0 and validation_limit > 0, "development split limits must be positive")
    pools = {"train": [], "validation": []}
    limits = {"train": train_limit, "validation": validation_limit}
    skipped = 0
    with Path(candidate_file).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            candidate = json.loads(line)
            split = candidate.get("assigned_split")
            if split not in pools or len(pools[split]) >= limits[split]:
                continue
            proposal = candidate.get("proposal", {})
            # Never use leakage-quarantined sources or invent a missing move.
            if candidate.get("block_reasons") != [] or not proposal.get("move"):
                continue
            # Select short complete examples, rather than truncating a response/history.
            if len(candidate["record"]["scenario"]["history"]) > 4:
                continue
            require(candidate.get("candidate_sha256") == candidate_hash(candidate), "candidate source hash changed")
            mapping = {"original": candidate["original_label"], "mapped": proposal["move"],
                       "status": "mapped", "rationale": "Unreviewed development proposal: " + proposal["rationale"]}
            require(candidate["record"]["provenance"]["original_split"] == "train", "development data must come from publisher train")
            try:
                record = candidate_to_record(candidate, mapping)
                record.update(split=split, review_status="needs_review", development_only=True)
                # Skip whole invalid/duplicate examples; never relabel a split or truncate.
                proposed = {s: rows + ([record] if s == split else []) for s, rows in pools.items()}
                validate_dataset(proposed["train"], proposed["validation"])
            except ValidationError:
                skipped += 1
                continue
            pools[split].append(record)
            if all(len(pools[s]) >= limits[s] for s in pools):
                break
    require(all(pools.values()), "no usable development train/validation candidates")
    validate_dataset(pools["train"], pools["validation"])
    out.mkdir(parents=True, exist_ok=False)
    for split, rows in pools.items():
        write_jsonl(rows, out / f"{split}.jsonl")
    manifest = {"development_only": True, "source": str(Path(candidate_file).resolve()),
                "source_sha256": file_sha256(candidate_file), "manual_review_performed": False,
                "max_history_messages": 4,
                "skipped_invalid_or_overlapping": skipped,
                "counts": {s: len(rows) for s, rows in pools.items()},
                "paths": {s: str(out / f"{s}.jsonl") for s in pools}}
    write_json(out / "manifest.json", manifest)
    return manifest


def environment_report(qlora=False):
    """Inspect installed packages and CUDA, without importing any model loader."""
    minimums = dict(MINIMUM_VERSIONS)
    if qlora:
        minimums["bitsandbytes"] = (0, 43)
    versions, blockers = {}, []
    if sys.version_info < (3, 9):
        blockers.append("Python >=3.9 is required")
    for name, minimum in minimums.items():
        try:
            version = importlib.metadata.version(name)
            versions[name] = version
            parsed = tuple(int(n) for n in re.findall(r"\d+", version)[:2])
            if parsed < minimum or (name == "transformers" and parsed >= (5, 0)):
                blockers.append(f"{name} {version} is unsupported; requires >= {'.'.join(map(str, minimum))}"
                                + (", <5" if name == "transformers" else ""))
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            blockers.append(f"missing dependency: {name}>={'.'.join(map(str, minimum))}")
    for name in ("tokenizers", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cuda = {"available": False, "bf16": False, "device_count": 0}
    device, mps_available = "cpu", False
    if versions["torch"]:
        try:
            import torch
            device = config.select_device(torch)
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            mps_available = mps is not None and mps.is_available()
            cuda = {"available": torch.cuda.is_available(),
                    "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                    "device_count": torch.cuda.device_count()}
        except (ImportError, OSError, RuntimeError) as exc:
            blockers.append(f"torch/CUDA inspection failed: {exc}")
    if qlora and device != "cuda":
        blockers.append("QLoRA requires CUDA; omit --qlora to use ordinary LoRA on MPS/CPU")
    if cuda["device_count"] > 1:
        blockers.append("expose one CUDA GPU with CUDA_VISIBLE_DEVICES=0; multi-GPU training is not supported")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        blockers.append("this minimal trainer supports one process/GPU; do not launch with torchrun")
    return {"python": sys.version.split()[0], "libraries": versions, "cuda": cuda,
            "mps": {"available": bool(mps_available)}, "device": device}, blockers


def tokenizer_compatibility(model_dir, tokenizer_dir):
    """A separately provisioned tokenizer must match the base snapshot exactly."""
    for name in ("tokenizer.json",):
        require(file_sha256(model_dir / name) == file_sha256(tokenizer_dir / name),
                f"tokenizer/base mismatch: {name}")
    model_meta = json.loads((model_dir / "tokenizer_config.json").read_text())
    token_meta = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
    for key in ("chat_template", "bos_token", "eos_token", "pad_token", "added_tokens_decoder"):
        require(model_meta.get(key) == token_meta.get(key), f"tokenizer/base mismatch: {key}")
    # Newer snapshots can carry the template in a separate file.
    for name in ("chat_template.jinja",):
        base, selected = model_dir / name, tokenizer_dir / name
        require(base.exists() == selected.exists() and
                (not base.exists() or file_sha256(base) == file_sha256(selected)),
                f"tokenizer/base mismatch: {name}")


def length_summary(examples):
    lengths = sorted(len(e["input_ids"]) for e in examples)
    if not lengths:
        return None
    return {"n": len(lengths), "min": lengths[0], "median": lengths[len(lengths) // 2],
            "p95": lengths[min(len(lengths) - 1, math.ceil(len(lengths) * .95) - 1)],
            "max": lengths[-1], "supervised_tokens": sum(e["target_token_count"] for e in examples)}


class MaskedCollator:
    """Pad existing labels verbatim; no LM collator, retokenization, or truncation."""
    def __init__(self, pad_token_id, max_length, padding_side="right"):
        self.pad_token_id, self.max_length, self.padding_side = pad_token_id, max_length, padding_side

    def __call__(self, features):
        batch = pad_tokenized_batch(features, pad_token_id=self.pad_token_id,
                                    max_length=self.max_length, padding_side=self.padding_side)
        import torch
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def preflight(settings):
    """Recompute real-tokenizer masks for every eligible record; never trust old flags.

    Returns the JSON report plus in-memory tokenizer/encoded data for the explicit
    training path. No model weights are loaded and no output files are written.
    """
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    settings.validate()
    formatted, counts, hashes, blockers = inspect_data(settings)
    environment, problems = environment_report(settings.qlora)
    blockers += problems
    model_complete, tokenizer_matches_base = False, False
    try:
        config.validate_local_resource(settings.model_dir, "model")
        model_complete = True
        tokenizer_compatibility(settings.model_dir, settings.tokenizer_dir)
        tokenizer_matches_base = True
    except (OSError, ValueError, TypeError) as exc:
        blockers.append(f"base model/tokenizer: {exc}")
    revision_sources = {}
    for prefix, directory in (("model", settings.model_dir), ("tokenizer", settings.tokenizer_dir)):
        name = prefix + "_revision"
        try:
            recorded = snapshot_revision(directory)
            supplied = getattr(settings, name).strip()
            require(not (recorded and supplied and recorded != supplied),
                    f"--{name.replace('_', '-')} disagrees with {directory / 'REVISION.txt'}")
            if not supplied and recorded:
                setattr(settings, name, recorded)
            if getattr(settings, name):
                revision_sources[prefix] = "explicit" if supplied else str(directory / "REVISION.txt")
        except (OSError, ValueError) as exc:
            blockers.append(f"{prefix} revision: {exc}")
    # Inherit only for the same model identity and matching tokenizer bytes.
    if (not settings.tokenizer_revision and settings.model_revision and tokenizer_matches_base
            and settings.tokenizer_id == settings.model_id
            and file_sha256(settings.model_dir / "tokenizer_config.json")
            == file_sha256(settings.tokenizer_dir / "tokenizer_config.json")):
        settings.tokenizer_revision = settings.model_revision
        revision_sources["tokenizer"] = "byte-matching base tokenizer"
    for name in ("model_revision", "tokenizer_revision"):
        if not getattr(settings, name).strip():
            blockers.append(f"set --{name.replace('_', '-')} to the exact provisioned revision")
    if settings.output_dir.exists():
        blockers.append(f"output directory already exists; choose a fresh run path: {settings.output_dir}")
    precision = settings.precision
    device = environment["device"]
    if precision == "auto":
        precision = ("bf16" if environment["cuda"]["bf16"] else "fp16") if device == "cuda" else "fp32"
    if device != "cuda" and precision != "fp32":
        blockers.append("MPS/CPU training uses fp32; select --precision auto or fp32")
    if precision == "bf16" and not environment["cuda"]["bf16"]:
        blockers.append("bf16 requested but CUDA bf16 support is unavailable")
    tokenizer, encoded = None, {"train": [], "validation": []}
    mask_errors = []
    try:
        tokenizer = load_local_tokenizer(settings.tokenizer_dir)
        require(tokenizer.pad_token_id is not None, "local tokenizer needs an explicit pad token")
        if model_complete:
            metadata = json.loads((settings.model_dir / "config.json").read_text())
            require(type(metadata.get("vocab_size")) is int and len(tokenizer) <= metadata["vocab_size"],
                    "tokenizer vocabulary exceeds or is missing from model config.vocab_size")
        for split in encoded:
            for row in formatted[split]:
                try:
                    tokens = tokenize_assistant_target(row, tokenizer, max_length=settings.max_length)
                    # Exercise the identical padding checks that will run in the collator.
                    pad_tokenized_batch([tokens], pad_token_id=tokenizer.pad_token_id,
                                        max_length=settings.max_length)
                    encoded[split].append(tokens)
                except (ValueError, TypeError) as exc:
                    mask_errors.append(f"{split}/{row['example_id']}: {exc}")
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, AttributeError, KeyError) as exc:
        mask_errors.append(f"local tokenizer unavailable: {exc}")
    masks_verified = (not mask_errors and all(encoded.values()) and
                      all(len(encoded[s]) == counts[s]["records"] for s in encoded))
    have_eligible_examples = any(counts[s]["eligible"] for s in counts)
    mask_status = ("verified" if masks_verified else
                   "failed" if have_eligible_examples else "not_run_no_eligible_examples")
    if not masks_verified and have_eligible_examples:
        blockers.append("real-tokenizer assistant masks are not verified for every train/validation record")
    blockers += mask_errors
    effective_batch = settings.batch_size * settings.gradient_accumulation
    steps_per_epoch = math.ceil(math.ceil(counts["train"]["eligible"] / settings.batch_size)
                                / settings.gradient_accumulation)
    steps = settings.max_steps if settings.max_steps > 0 else math.ceil(steps_per_epoch * settings.epochs)
    report = {"ready_for_training": not blockers, "configuration": settings.resolved(),
              "mode": "development" if settings.development else "experiment",
              "development_only": settings.development,
              "experiment_ready": not settings.development and not blockers,
              "resolved_device": device,
              "resolved_precision": precision, "data": counts, "dataset_sha256": hashes,
              "environment": environment, "real_tokenizer_masks_verified": bool(masks_verified),
              "mask_verification_status": mask_status, "revision_sources": revision_sources,
              "model_files_present": model_complete, "tokenizer_matches_base": tokenizer_matches_base,
              "token_lengths": {s: length_summary(encoded[s]) for s in encoded},
              "effective_batch_size": effective_batch, "estimated_optimizer_steps": steps,
              "optimizer_step_note": "One device; ceil microbatches/accumulation per epoch; max_steps overrides epochs.",
              "paths": {"run": str(settings.output_dir), "checkpoints": str(settings.output_dir / "checkpoints"),
                        "adapter": str(settings.output_dir / "adapter")}, "blockers": blockers}
    return report, tokenizer, encoded


def training_arguments(settings, precision, device="cuda"):
    """Plain kwargs kept inspectable without importing Transformers or Accelerate."""
    return dict(output_dir=str(settings.output_dir / "checkpoints"),
                num_train_epochs=settings.epochs, max_steps=settings.max_steps,
                per_device_train_batch_size=settings.batch_size, per_device_eval_batch_size=1,
                gradient_accumulation_steps=settings.gradient_accumulation,
                learning_rate=settings.learning_rate, lr_scheduler_type="linear", warmup_ratio=0.03,
                weight_decay=0.0, max_grad_norm=1.0, optim="adamw_torch",
                fp16=precision == "fp16", bf16=precision == "bf16",
                gradient_checkpointing=settings.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                eval_strategy="steps", eval_steps=settings.eval_steps,
                save_strategy="steps", save_steps=settings.save_steps, save_total_limit=2,
                save_safetensors=True, logging_strategy="steps", logging_steps=1,
                seed=settings.seed, data_seed=settings.seed, full_determinism=device != "mps",
                use_cpu=device == "cpu",
                report_to=[], push_to_hub=False, remove_unused_columns=False,
                label_names=["labels"], label_smoothing_factor=0.0,
                dataloader_num_workers=0, dataloader_drop_last=False)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def train(settings):
    """Only the CLI's explicit --train path calls this function."""
    # All input gates run again immediately before any model load.
    report, tokenizer, encoded = preflight(settings)
    require(report["ready_for_training"], "Training blocked:\n" + "\n".join(report["blockers"]))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    set_seed(settings.seed)
    settings.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "starting", "started_utc": datetime.now(timezone.utc).isoformat(),
                **report, "base_model": {"id": settings.model_id, "revision": settings.model_revision,
                                        "path": str(settings.model_dir)},
                "tokenizer": {"id": settings.tokenizer_id, "revision": settings.tokenizer_revision,
                              "path": str(settings.tokenizer_dir)},
                "tokenizer_sha256": {p.name: file_sha256(p) for p in settings.tokenizer_dir.iterdir() if p.is_file()},
                "model_config_sha256": file_sha256(settings.model_dir / "config.json"),
                "source_sha256": {name: file_sha256(Path(__file__).parent / name) for name in
                                  ("training.py", "sft_format.py", "prompts.py", "pedagogy_data.py")}}
    write_json(settings.output_dir / "manifest.json", manifest)
    write_json(settings.output_dir / "configuration.json", settings.resolved())
    try:
        precision = report["resolved_precision"]
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        kw = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                  torch_dtype=dtype, low_cpu_mem_usage=True)
        if settings.qlora:
            from transformers import BitsAndBytesConfig
            kw.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype))
        model = AutoModelForCausalLM.from_pretrained(str(settings.model_dir), **kw)
        model.config.use_cache = False
        if settings.qlora:
            model = prepare_model_for_kbit_training(model,
                use_gradient_checkpointing=settings.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False})
        elif settings.gradient_checkpointing:
            require(model.supports_gradient_checkpointing, "model does not support gradient checkpointing")
            model.enable_input_require_grads()
        lora = LoraConfig(task_type="CAUSAL_LM", r=settings.rank, lora_alpha=settings.alpha,
                          lora_dropout=settings.dropout, target_modules=TARGET_MODULES, bias="none")
        lora.base_model_name_or_path = str(settings.model_dir)
        lora.revision = settings.model_revision
        model = get_peft_model(model, lora)
        adapter_configuration = lora.to_dict()
        adapter_configuration["target_modules"] = sorted(adapter_configuration["target_modules"])
        write_json(settings.output_dir / "adapter_configuration.json", adapter_configuration)
        args = TrainingArguments(**training_arguments(settings, precision, report["resolved_device"]))
        write_json(settings.output_dir / "trainer_arguments.json", args.to_dict())
        trainer = Trainer(model=model, args=args, processing_class=tokenizer,
                          train_dataset=encoded["train"], eval_dataset=encoded["validation"],
                          data_collator=MaskedCollator(tokenizer.pad_token_id, settings.max_length))
        # Trainer receives pretokenized records; neither it nor the collator renders text.
        trained = trainer.train()
        metrics = {"development_only": settings.development, "train": trained.metrics, "validation": trainer.evaluate()}
        trainer.save_metrics("train", metrics["train"])
        trainer.save_metrics("eval", metrics["validation"])
        trainer.save_state()
        write_json(settings.output_dir / "metrics.json", metrics)
        write_json(settings.output_dir / "loss_history.json", trainer.state.log_history)
        adapter_dir = settings.output_dir / "adapter"
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(adapter_dir))
        # HFChatLLM still uses the base tokenizer; retain the provenance beside the adapter.
        write_json(adapter_dir / "training_provenance.json", {
            "development_only": settings.development,
            "base_model": manifest["base_model"], "tokenizer": manifest["tokenizer"],
            "model_config_sha256": manifest["model_config_sha256"],
            "base_tokenizer_sha256": {name: file_sha256(settings.model_dir / name) for name in
                                      ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                                      if (settings.model_dir / name).is_file()},
            "tokenizer_sha256": manifest["tokenizer_sha256"], "dataset_sha256": report["dataset_sha256"]})
        manifest.update(status="complete", metrics=metrics)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(settings.output_dir / "manifest.json", manifest)
    return manifest
