"""Shared paths and defaults. Change values here, not inside scripts, so every run uses the same settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TUTOR_DATA_DIR", ROOT / "data"))
TQA_DIR = DATA_DIR / "tqa"
CACHE_DIR = DATA_DIR / "cache"
SAMPLES_DIR = DATA_DIR / "samples"
RESULTS_DIR = Path(os.environ.get("TUTOR_RESULTS_DIR", ROOT / "results"))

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
