"""Offline LoRA SFT (CUDA -> MPS -> CPU). Defaults to preflight; --train starts training."""
import argparse
import json
from pathlib import Path
import sys

import _common  # noqa: F401
from tutor_rag.training import TrainingConfig, preflight, train


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="default; no model weights or training")
    mode.add_argument("--train", action="store_true", help="explicitly start training after preflight passes")
    ap.add_argument("--development", action="store_true",
                    help="unreviewed/fixture plumbing runs; outputs are marked development-only")
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--validation-file", type=Path, required=True)
    defaults = TrainingConfig(Path("train.jsonl"), Path("validation.jsonl"))
    for name in ("model_dir", "tokenizer_dir", "output_dir"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    for name in ("model_id", "model_revision", "tokenizer_id", "tokenizer_revision", "precision"):
        ap.add_argument("--" + name.replace("_", "-"), default=getattr(defaults, name))
    for name in ("rank", "alpha", "max_length", "batch_size", "gradient_accumulation", "seed",
                 "max_steps", "save_steps", "eval_steps"):
        ap.add_argument("--" + name.replace("_", "-"), type=int,
                        default=None if name == "gradient_accumulation" else getattr(defaults, name))
    for name in ("dropout", "learning_rate", "epochs"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    ap.add_argument("--qlora", action="store_true", help="NF4 double quantization; requires CUDA bitsandbytes")
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    ap.add_argument("--without-profile", dest="use_profile", action="store_false",
                    help="omit existing profiles; never fabricates profiles for profile-absent records")
    args = vars(ap.parse_args(argv))
    if args["gradient_accumulation"] is None:
        args["gradient_accumulation"] = 1 if args["development"] else defaults.gradient_accumulation
    start_training = args.pop("train")
    args.pop("preflight")
    try:
        settings = TrainingConfig(**args)
        report = train(settings) if start_training else preflight(settings)[0]
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ready_for_training"] else 2
    except (ValueError, OSError, ImportError) as exc:
        print(f"train_pedagogy: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
