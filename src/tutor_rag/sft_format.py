"""Shared-message SFT formatting and fail-closed assistant-only token masks.

No Transformers import unless explicitly loading a complete local tokenizer.
No model weights, inference, training, or automatic truncation.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import prompts
from .pedagogy_data import ValidationError, require, validate_record
from .tutor import parse_pedagogical_output


def format_example(record, *, use_profile=True, allow_fixtures=False, allow_unreviewed=False):
    scenario = validate_record(record)
    require(record["kind"] == "sft", "evaluation scenario cannot be formatted as a training target")
    synthetic = record["provenance"]["synthetic"]
    require(not synthetic or allow_fixtures, "synthetic fixtures are test-only; pass allow_fixtures explicitly for a preview")
    require(allow_fixtures or record["review_status"] != "fixture_only", "fixture-only record cannot be training data")
    require(allow_unreviewed or record["review_status"] == "approved" or (synthetic and allow_fixtures),
            "target needs human review; allow_unreviewed is preview-only")
    require(allow_unreviewed or record["provenance"]["schema_verified"] or (synthetic and allow_fixtures),
            "source schema has not been verified against real data")
    concepts, sources = prompts.pedagogy_ids(scenario, use_profile)
    target = parse_pedagogical_output(json.dumps(record["target"]), concepts, sources)
    target_text = json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    prompt_messages = prompts.build_pedagogy_messages(scenario, use_profile)
    return {
        "example_id": record["example_id"], "episode_id": record["episode_id"],
        "family_id": record["family_id"], "counterfactual_id": record.get("counterfactual_id"),
        "split": record["split"], "use_profile": use_profile,
        "prompt_messages": prompt_messages, "target_text": target_text,
        "messages": prompt_messages + [{"role": "assistant", "content": target_text}],
        "training_eligible": (record["split"] == "train" and not synthetic and not record.get("development_only")
                              and record["review_status"] == "approved"
                              and record["provenance"]["schema_verified"]
                              and record["provenance"]["license"]["name"] is not None),
    }


def load_local_tokenizer(directory):
    """Tokenizer-only snapshot; full model weights are neither needed nor loaded."""
    path = Path(directory).expanduser().resolve()
    # The supplied tokenizer_config identifies Qwen2Tokenizer, so AutoTokenizer
    # can resolve the class without a full model config/weights snapshot.
    required = ("tokenizer_config.json", "tokenizer.json")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Local tokenizer verification blocked at {path}: missing {', '.join(missing)}. "
            "Manually copy Qwen/Qwen3-4B tokenizer/config files from "
            "https://huggingface.co/Qwen/Qwen3-4B/tree/main; include its chat template. "
            "No model weights are required and nothing was downloaded.")
    metadata = json.loads((path / "tokenizer_config.json").read_text())
    require(bool(metadata.get("tokenizer_class")) or (path / "config.json").is_file(),
            "tokenizer_config needs tokenizer_class, or supply local config.json")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Real-tokenizer verification requires locally installed Transformers/tokenizers; "
                          "nothing was installed. Mock-tokenizer checks are not real Qwen3 verification.") from exc
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    require(tokenizer.is_fast and bool(tokenizer.chat_template), "verification needs a fast tokenizer with its chat template")
    return tokenizer


def tokenize_assistant_target(formatted, tokenizer, *, max_length=None, include_eos=True):
    """Verify exact inference prefix and supervise final target JSON (+ EOS) only.

    Uses offsets, never a separately tokenized prefix length or text search. Rejects
    boundary-straddling tokens, template drift, and overlength examples instead of
    silently training the wrong span. Earlier assistant history remains masked.
    """
    require(getattr(tokenizer, "is_fast", False), "exact masking requires a fast tokenizer with offsets")
    prefix = prompts.render_chat_text(tokenizer, formatted["prompt_messages"], enable_thinking=False)
    full = prompts.render_chat_text(tokenizer, formatted["messages"], add_generation_prompt=False, enable_thinking=False)
    target = formatted["target_text"]
    start, stop = len(prefix), len(prefix) + len(target)
    require(full.startswith(prefix) and full[start:stop] == target,
            "chat-template drift: full assistant turn does not extend the exact inference prefix")
    eos = getattr(tokenizer, "eos_token", None)
    if include_eos:
        require(isinstance(eos, str) and full[stop:].startswith(eos), "expected end-of-turn EOS immediately after target")
        stop += len(eos)
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    require(len(ids) == len(offsets) and all(type(i) is int for i in ids), "invalid tokenizer output")
    require(max_length is None or len(ids) <= max_length, "sequence exceeds max_length; shorten history explicitly (no silent truncation)")
    labels, supervised = [], []
    for token_id, (a, b) in zip(ids, offsets):
        intersects = b > start and a < stop
        require(not intersects or start <= a < b <= stop, "token crosses assistant-target boundary")
        selected = intersects and b > a
        labels.append(token_id if selected else -100)
        if selected:
            supervised.append(token_id)
    require(bool(supervised), "empty assistant loss mask")
    decoded = tokenizer.decode(supervised, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    require(decoded == target + (eos if include_eos else ""), "masked token decode differs from intended target")
    return {"input_ids": ids, "attention_mask": encoded.get("attention_mask", [1] * len(ids)),
            "labels": labels, "target_token_count": len(supervised),
            "target_character_span": [start, stop], "enable_thinking": False}


def pad_tokenized_batch(examples, *, pad_token_id, padding_side="right", max_length=None):
    """Offline format check, not a trainer: preserve labels and mask every pad."""
    require(bool(examples), "cannot pad an empty batch")
    require(type(pad_token_id) is int and pad_token_id >= 0, "valid pad_token_id required")
    require(padding_side in {"left", "right"}, "invalid padding_side")
    width = max(len(e["input_ids"]) for e in examples)
    require(max_length is None or width <= max_length, "batch exceeds max_length; truncation is forbidden")
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        ids, labels = list(e["input_ids"]), list(e["labels"])
        attention = list(e.get("attention_mask", [1] * len(ids)))
        require(len(ids) == len(labels) == len(attention) and all(a == 1 for a in attention),
                "padding expects validated unpadded examples")
        require(any(v != -100 for v in labels) and all(v == -100 or v == token for v, token in zip(labels, ids)),
                "empty or invalid supervised span")
        n = width - len(ids)
        for key, values, padding in (("input_ids", ids, [pad_token_id] * n),
                                     ("attention_mask", attention, [0] * n), ("labels", labels, [-100] * n)):
            batch[key].append(padding + values if padding_side == "left" else values + padding)
    return batch
