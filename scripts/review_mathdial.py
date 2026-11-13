"""Prepare local MathDial audit/review/export artifacts; never auto-approve labels."""
import argparse
import json
from pathlib import Path
import sys

import _common
from tutor_rag import config
from tutor_rag.mathdial_review import import_reviews, prepare_local_data
from tutor_rag.pedagogy_data import read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--train", type=Path, default=config.MATHDIAL_RAW_DIR / "train.jsonl")
    prepare.add_argument("--test", type=Path, default=config.MATHDIAL_RAW_DIR / "test.jsonl")
    prepare.add_argument("--output-dir", type=Path, required=True, help="new directory; existing runs are never overwritten")
    prepare.add_argument("--reviews", type=Path, help="JSON sidecar produced by import-reviews")
    prepare.add_argument("--license-name", default=None)
    prepare.add_argument("--license-url", default=None)
    prepare.add_argument("--tokenizer-dir", type=Path, default=config.TOKENIZER_DIR)
    prepare.add_argument("--seed", type=int, default=524)
    prepare.add_argument("--per-label", type=int, default=12)
    prepare.add_argument("--history-held-out", type=Path, action="append", default=[])
    prepare.add_argument("--mask-fixtures", type=Path, help="optional synthetic RAG/profile examples for tokenizer checks only")
    review = sub.add_parser("import-reviews")
    review.add_argument("--candidates", type=Path, required=True)
    review.add_argument("--queue", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "import-reviews":
            if args.output.exists():
                raise ValueError("reviews output already exists; choose a new path")
            reviews = import_reviews(read_jsonl(args.candidates), args.queue)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(reviews, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"imported_decisions": len(reviews), "approved": sum(
                r["decision"] == "approve" for r in reviews.values())}))
            return 0
        reviews = json.loads(args.reviews.read_text()) if args.reviews else None
        held = [r for p in args.history_held_out for r in read_jsonl(p)]
        fixtures = read_jsonl(args.mask_fixtures) if args.mask_fixtures else []
        audit, leakage, readiness = prepare_local_data(
            args.train, args.test, args.output_dir, reviews=reviews,
            license_info={"name": args.license_name, "url": args.license_url}, tokenizer_dir=args.tokenizer_dir,
            seed=args.seed, per_label=args.per_label, history_heldout=held, fixture_records=fixtures)
        print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                          "raw_dialogues": {s: a["dialogues"] for s, a in audit["raw"].items()},
                          "candidate_counts": audit["candidate_counts"],
                          "overlapping_problem_ids": len(leakage["test_problem_id_overlap"]),
                          "eligible_training_examples": readiness["eligible_training_examples"],
                          "eligible_validation_examples": readiness["eligible_validation_examples"],
                          "quarantined": readiness["quarantined"], "review_queue_examples": readiness["review_queue_examples"],
                          "mask_status": readiness["real_tokenizer_masks"]["status"],
                          "ready_for_lora": readiness["ready_for_lora"]}, indent=2))
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
