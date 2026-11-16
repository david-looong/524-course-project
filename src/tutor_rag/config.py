"""Shared paths and defaults. Change values here, not inside scripts, so every run uses the same settings."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_DIR = ROOT / "scratch"
DATA_DIR = Path(os.environ.get("TUTOR_DATA_DIR", SCRATCH_DIR / "data"))
TQA_DIR = DATA_DIR / "tqa"
CACHE_DIR = DATA_DIR / "cache"
# Fixed evaluation inputs stay versioned; downloads and generated samples do not.
SAMPLES_DIR = Path(os.environ.get("TUTOR_SAMPLES_DIR", ROOT / "data" / "samples"))
RESULTS_DIR = Path(os.environ.get("TUTOR_RESULTS_DIR", SCRATCH_DIR / "results"))
MATHDIAL_RAW_DIR = DATA_DIR / "mathdial" / "raw"
TOKENIZER_DIR = DATA_DIR / "tokenizers" / "Qwen3-4B"

TQA_ZIP_URL = "https://ai2-public-datasets.s3.amazonaws.com/tqa/tqa_train_val_test.zip"
TQA_FILES = {
    "train": "train/tqa_v1_train.json",
    "val": "val/tqa_v1_val.json",
    "test": "test/tqa_v2_test.json",
}

SEED = 524

# One small open model for every condition, so retrieval is the only variable.
TUTOR_MODEL = "Qwen/Qwen3-4B"

# Dense retriever. Check the model card for query/passage prefixes (see retrieval.PREFIXES).
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Optional API judge / reference model (see llm.AnthropicChatLLM).
JUDGE_MODEL = "claude-opus-5-5"

DEFAULT_K = 3
K_VALUES = (1, 3, 5, 10)

# Strict by default: remote IDs remain documentation/online-mode defaults only.
OFFLINE = os.environ.get("TUTOR_OFFLINE", "1").lower() not in {"0", "false", "no"}
LOCAL_MODEL_PATH = os.environ.get("TUTOR_MODEL_PATH") or None
LOCAL_EMBED_PATH = os.environ.get("TUTOR_EMBED_PATH") or None
EMBED_PREFIX_MODEL = os.environ.get("TUTOR_EMBED_PREFIX_MODEL", EMBED_MODEL)
LORA_ADAPTER_PATH = os.environ.get("TUTOR_ADAPTER_PATH") or None
POLICY_MODES = ("rule", "model")
EVALUATION_CONDITIONS = {
    "base_no_profile": {"use_adapter": False, "use_profile": False},
    "base_profile": {"use_adapter": False, "use_profile": True},
    "finetuned_no_profile": {"use_adapter": True, "use_profile": False},
    "finetuned_profile": {"use_adapter": True, "use_profile": True},
}


def select_device(torch):
    """Prefer CUDA, then Apple MPS, otherwise CPU; no model allocation."""
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


def validate_local_resource(source, kind: str) -> str:
    """Validate a local HF snapshot before importing any model libraries.

    No cache resolution or network access. Safetensors snapshots only; index files
    must use relative paths. Local HF cache symlinks are supported.
    """
    if kind not in {"model", "embedding", "adapter"}:
        raise ValueError(f"unknown resource kind: {kind}")
    path = Path(source).expanduser().resolve()
    env = {"model": "TUTOR_MODEL_PATH", "embedding": "TUTOR_EMBED_PATH",
           "adapter": "TUTOR_ADAPTER_PATH"}[kind]

    def fail(detail):
        raise FileNotFoundError(
            f"Incomplete local {kind} at {path}: {detail}. "
            f"Manually provision a complete snapshot and set {env}. "
            "See README.md setup instructions; nothing was downloaded.")

    if not path.is_dir():
        fail("directory does not exist")

    def read_json(name):
        try:
            value = json.loads((path / name).read_text())
            if not isinstance(value, dict):
                raise ValueError("expected JSON object")
            return value
        except (OSError, ValueError) as exc:
            fail(f"missing or invalid {name}: {exc}")

    if kind == "adapter":
        metadata = read_json("adapter_config.json")
        if metadata.get("peft_type") != "LORA":
            raise ValueError(f"{path}: expected a LoRA adapter (peft_type=LORA)")
        if not (path / "adapter_model.safetensors").is_file():
            fail("missing adapter_model.safetensors")
    else:
        read_json("config.json")
        read_json("tokenizer_config.json")
        if not any((path / n).is_file() for n in ("tokenizer.json", "tokenizer.model", "vocab.txt")):
            fail("missing tokenizer assets (tokenizer.json, tokenizer.model, or vocab.txt)")
        if not (path / "model.safetensors").is_file():
            index = read_json("model.safetensors.index.json")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map or any(
                    not isinstance(v, str) for v in weight_map.values()):
                fail("missing or invalid weight_map in model.safetensors.index.json")
            shards = set(weight_map.values())
            for shard in shards:
                relative = Path(shard)
                if relative.is_absolute() or ".." in relative.parts or not (path / relative).is_file():
                    fail(f"missing or invalid weight shard {shard}")
        if kind == "embedding":
            try:
                modules = json.loads((path / "modules.json").read_text())
                if not isinstance(modules, list) or not modules:
                    raise ValueError("expected nonempty module list")
                for module in modules:
                    target = (path / module["path"]).resolve()
                    if target != path and (path not in target.parents or not target.is_dir()):
                        fail(f"missing or invalid embedding module {module['path']}")
                    if module.get("type", "").endswith(".Pooling") and not (target / "config.json").is_file():
                        fail("missing pooling config.json")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                fail(f"missing or invalid modules.json: {exc}")
    return str(path)


def resolve_resource(source, kind: str, offline: bool = OFFLINE) -> str:
    """Offline requires an explicit complete directory, never a remote/cache ID."""
    source = str(source)
    if offline or Path(source).expanduser().exists() or source.startswith(("/", "~", ".")):
        return validate_local_resource(source, kind)
    return source


def validate_adapter_base(adapter_path, model_path):
    """Check provenance from this trainer; externally provisioned adapters still work."""
    provenance = Path(adapter_path) / "training_provenance.json"
    if not provenance.is_file():
        return
    try:
        recorded = json.loads(provenance.read_text())
        fingerprints = {"config.json": recorded["model_config_sha256"],
                        **recorded["base_tokenizer_sha256"]}
        if not {"config.json", "tokenizer.json"}.issubset(fingerprints) or any(
                name not in {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
                or not isinstance(value, str) or len(value) != 64 for name, value in fingerprints.items()):
            raise ValueError("invalid snapshot fingerprints")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid adapter training provenance at {provenance}: {exc}") from exc
    for name, expected in fingerprints.items():
        path = Path(model_path) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Adapter/base mismatch for {name}; use the exact base snapshot recorded in {provenance}")
