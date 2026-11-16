"""Offline-only MathDial conversion, validation, splitting, formatting, and mask checks."""
import argparse
import json
from pathlib import Path
import sys

import _common
from tutor_rag.mathdial import convert_mathdial
from tutor_rag.pedagogy_data import (ValidationError, assign_grouped_splits, dataset_report,
                                    digest, read_jsonl, validate_dataset, write_jsonl)
from tutor_rag.sft_format import format_example, load_local_tokenizer, tokenize_assistant_target


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    development = commands.add_parser("development", help="tiny unreviewed development-only candidate exports")
    development.add_argument("--input", type=Path, required=True, help="existing MathDial candidates.jsonl")
    development.add_argument("--output-dir", type=Path, required=True, help="fresh directory under scratch/")
    development.add_argument("--train-limit", type=int, default=8)
    development.add_argument("--validation-limit", type=int, default=2)
    convert = commands.add_parser("mathdial", help="convert local release JSONL; quarantine ambiguous targets")
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--split", choices=["train", "validation", "test"], required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--report", type=Path, required=True)
    convert.add_argument("--license-name", default=None)
    convert.add_argument("--license-url", default=None)
    convert.add_argument("--dataset-revision", default=None)
    convert.add_argument("--schema-verified", action="store_true", help="manual assertion after inspecting real release schema")
    convert.add_argument("--fixture", action="store_true", help="mark all outputs synthetic/test-only")
    convert.add_argument("--mapping-overrides", type=Path, help="JSON mapping of example ID -> {move, rationale}")
    validate = commands.add_parser("validate")
    split = commands.add_parser("split", help="explicitly repartition connected families; retains original_split")
    fmt = commands.add_parser("format", help="write shared prompt/target messages, without tokenization")
    verify = commands.add_parser("verify-tokenizer", help="tokenizer-only local offset/mask verification")
    for parser in (validate, split, fmt, verify):
        parser.add_argument("--input", action="append", type=Path, required=True)
        parser.add_argument("--held-out", action="append", type=Path, default=[])
    split.add_argument("--seed", type=int, default=524)
    split.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    split.add_argument("--output", type=Path, required=True)
    for parser in (fmt, verify):
        parser.add_argument("--without-profile", action="store_true")
        parser.add_argument("--allow-fixtures", action="store_true", help="test previews only")
        parser.add_argument("--allow-unreviewed", action="store_true", help="unreviewed preview only, not training approval")
    fmt.add_argument("--output", type=Path, required=True)
    verify.add_argument("--tokenizer-dir", type=Path, required=True)
    verify.add_argument("--max-length", type=int, default=2048)
    verify.add_argument("--output", type=Path, help="optional tokenized JSONL (labels include -100)")
    args = ap.parse_args(argv)
    try:
        if args.command == "development":
            from tutor_rag.training import prepare_development_data
            report = prepare_development_data(args.input, args.output_dir, args.train_limit, args.validation_limit)
            print(json.dumps(report, indent=2))
            return 0
        inputs = [args.input] if args.command == "mathdial" else args.input + args.held_out
        if args.command == "mathdial" and args.mapping_overrides:
            inputs.append(args.mapping_overrides)
        outputs = [p for p in (getattr(args, "output", None), getattr(args, "report", None)) if p]
        input_paths = {p.resolve() for p in inputs}
        if any(p.resolve() in input_paths for p in outputs) or len({p.resolve() for p in outputs}) != len(outputs):
            raise ValidationError("output/report paths must differ from all inputs and from each other")
        if args.command == "mathdial":
            rows = read_jsonl(args.input)
            overrides = json.loads(args.mapping_overrides.read_text()) if args.mapping_overrides else None
            converted, report = convert_mathdial(
                rows, split=args.split, license_info={"name": args.license_name, "url": args.license_url},
                dataset_revision=args.dataset_revision, schema_verified=args.schema_verified,
                synthetic=args.fixture, overrides=overrides)
            report["source_file"] = str(args.input.resolve())
            if converted:
                validate_dataset(converted)
            write_jsonl(converted, args.output)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(json.dumps({k: v for k, v in report.items() if k != "excluded"}, indent=2))
            return 0 if converted else 1
        rows = [r for path in args.input for r in read_jsonl(path)]
        held = [r for path in args.held_out for r in read_jsonl(path)]
        if args.command == "split":
            rows = assign_grouped_splits(rows, seed=args.seed, ratios=args.ratios)
        report = validate_dataset(rows, held)
        if args.command == "validate":
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        if args.command == "split":
            write_jsonl(rows, args.output)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        formatted = [format_example(r, use_profile=not args.without_profile,
                                    allow_fixtures=args.allow_fixtures,
                                    allow_unreviewed=args.allow_unreviewed) for r in rows]
        if args.command == "format":
            write_jsonl(formatted, args.output)
            print(json.dumps({"formatted": len(formatted), "content_sha256": digest(formatted),
                              "training_eligible": sum(r["training_eligible"] for r in formatted),
                              "mask_verification": "not run; message formatting only"}, indent=2))
            return 0
        tok = load_local_tokenizer(args.tokenizer_dir)
        tokenized = [dict(example_id=f["example_id"], **tokenize_assistant_target(f, tok, max_length=args.max_length))
                     for f in formatted]
        if args.output:
            write_jsonl(tokenized, args.output)
        print(json.dumps({"verified_examples": len(tokenized), "tokenizer": str(args.tokenizer_dir.resolve()),
                          "tokenizer_class": type(tok).__name__, "thinking": False,
                          "max_length": args.max_length, "content_sha256": digest(tokenized),
                          "target_tokens": sum(t["target_token_count"] for t in tokenized)}, indent=2))
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
