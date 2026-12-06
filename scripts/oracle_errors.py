"""Oracle error analysis: export the questions the oracle condition got wrong, and tally the hand labels.

    python scripts/oracle_errors.py export   # writes results/qa/oracle_errors_unlabeled.csv (needs the qa *.jsonl runs)
    python scripts/oracle_errors.py tally    # error type x group table from the labeled results/qa/oracle_errors.csv

`export` never overwrites the labeled file. The labels in results/qa/oracle_errors.csv were assigned by hand
(one labeler) using the five types below; the `notes` column gives a short justification for each.

  format_trap         a combination answer ("all of the above", "a & b"), a negation, or a true/false
                      statement that swaps one term of a passage sentence
  bad_question        the answer key looks wrong, more than one answer is defensible, or the question
                      depends on a figure or another question the model never sees
  misread             the answer is in the passages and the model still chose wrong
  not_in_passages     the three retrieved sections don't contain the answer
  knowledge_conflict  the passage says one thing and the model followed its prior belief

Groups (automatic, from the other conditions):
  1_context_hurt           correct with no passages, wrong with the gold lesson's passages
  2_other_passages_helped  BM25 or dense passages (from another lesson) gave the right answer
  3_always_wrong           wrong in every condition
"""
import argparse
import collections
import csv
import re

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa

TYPES = ["format_trap", "bad_question", "misread", "not_in_passages", "knowledge_conflict"]
COMBINATION = ("all of", "two of", "a & b", "both")


def is_combination_key(q):
    return q.choices[q.answer].lower().startswith(COMBINATION)


def load_runs(model_tag):
    qa_dir = config.RESULTS_DIR / "qa"
    names = {"none": "none_k0", "bm25": "bm25_k3", "dense": "dense_k3", "oracle": "oracle_k3"}
    runs = {}
    for name, prefix in names.items():
        path = qa_dir / f"{prefix}_topic_{model_tag}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}. Run run_qa_eval.py for this condition or set TUTOR_RESULTS_DIR.")
        runs[name] = {r["qid"]: r for r in _common.read_jsonl(path)}
    return runs


def group(runs, q):
    if runs["none"][q]["correct"]:
        return "1_context_hurt"
    if runs["bm25"][q]["correct"] or runs["dense"][q]["correct"]:
        return "2_other_passages_helped"
    return "3_always_wrong"


def patterns(q):
    words = set(re.findall(r"[a-z]+", q.stem.lower()))
    tags = []
    if words & {"not", "except", "never", "false", "incorrect"}:
        tags.append("negation")
    if any("of the above" in c.lower() for c in q.choices.values()):
        tags.append("all/none of the above")
    return tags


def export(args):
    runs = load_runs(args.model_tag)
    qmap = {q.qid: q for q in load_sample(args.sample)}
    lessons, _ = load_tqa()
    by_id = {c.chunk_id: c for c in build_chunks(lessons, "topic")}
    wrong = [q for q in runs["oracle"] if not runs["oracle"][q]["correct"]]

    print(f"{len(wrong)} oracle errors:", dict(sorted(collections.Counter(group(runs, q) for q in wrong).items())))
    combo = [q for q in runs["oracle"] if is_combination_key(qmap[q])]
    rest = [q for q in runs["oracle"] if not is_combination_key(qmap[q])]
    err = lambda ids: sum(not runs["oracle"][q]["correct"] for q in ids)
    print(f"oracle error rate, combination-answer questions: {err(combo)}/{len(combo)} = {err(combo) / len(combo):.3f}")
    print(f"oracle error rate, all other questions:          {err(rest)}/{len(rest)} = {err(rest) / len(rest):.3f}")

    out = config.RESULTS_DIR / "qa" / "oracle_errors_unlabeled.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "group", "kind", "patterns", "question", "options", "correct", "oracle_pred",
                    "none_pred", "bm25_pred", "dense_pred", "oracle_passages", "error_type", "notes"])
        for q in sorted(wrong, key=lambda q: group(runs, q)):
            Q = qmap[q]
            p = lambda r: (runs[r][q]["pred"] or "?").upper()
            w.writerow([q, group(runs, q), Q.kind, ", ".join(patterns(Q)), Q.stem, Q.format_choices(),
                        f"{Q.answer.upper()}. {Q.answer_text()}", p("oracle"), p("none"), p("bm25"), p("dense"),
                        "\n\n".join(by_id[c].as_passage() for c in runs["oracle"][q]["retrieved"]), "", ""])
    print(f"-> {out}")


def tally(args):
    with open(args.labels) as f:
        rows = list(csv.DictReader(f))
    missing = [r["qid"] for r in rows if r["error_type"] not in TYPES]
    if missing:
        raise SystemExit(f"{len(missing)} rows have no valid error_type, e.g. {missing[:3]}")
    groups = sorted({r["group"] for r in rows})
    counts = collections.Counter((r["error_type"], r["group"]) for r in rows)
    print(f"{len(rows)} labeled oracle errors\n")
    print("| Error type | " + " | ".join(groups) + " | Total |")
    print("|---" * (len(groups) + 2) + "|")
    for t in TYPES:
        cells = [counts[(t, g)] for g in groups]
        print(f"| {t} | " + " | ".join(map(str, cells)) + f" | {sum(cells)} |")
    totals = [sum(counts[(t, g)] for t in TYPES) for g in groups]
    print("| total | " + " | ".join(map(str, totals)) + f" | {sum(totals)} |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--model-tag", default="Qwen3-4B")
    e.add_argument("--sample", default=str(_common.DEFAULT_SAMPLE))
    t = sub.add_parser("tally")
    t.add_argument("--labels", default=str(config.RESULTS_DIR / "qa" / "oracle_errors.csv"))
    args = ap.parse_args()
    export(args) if args.cmd == "export" else tally(args)


if __name__ == "__main__":
    main()
