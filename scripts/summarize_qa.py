"""Experiment 1b roll-up: accuracy table, paired tests against no retrieval, and the shared-miss check.

Reads the per-question files written by run_qa_eval.py (results/qa/*.jsonl). Those files are git-ignored,
so on a new machine either rerun run_qa_eval.py or copy them in from wherever the runs were saved
(set TUTOR_RESULTS_DIR to that folder, e.g. the Google Drive folder used in notebooks/COSC_524_Qwen.ipynb).

    python scripts/summarize_qa.py                     # Qwen3-4B runs at k = 3
    python scripts/summarize_qa.py --model-tag scripted   # check the plumbing on dry-run files

Writes results/qa/qa_comparison_summary.json and prints a markdown table.
"""
import argparse
import collections

import _common
from tutor_rag import config
from tutor_rag.data import load_sample
from tutor_rag.metrics import bootstrap_ci, paired_bootstrap_p

CONDITIONS = [("none", "none_k0"), ("bm25", "bm25_k3"), ("dense", "dense_k3"), ("oracle", "oracle_k3")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="Qwen3-4B", help="suffix of the run files, e.g. Qwen3-4B")
    ap.add_argument("--chunking", default="topic")
    ap.add_argument("--sample", default=str(_common.DEFAULT_SAMPLE))
    args = ap.parse_args()

    qa_dir = config.RESULTS_DIR / "qa"
    runs = {}
    for name, prefix in CONDITIONS:
        path = qa_dir / f"{prefix}_{args.chunking}_{args.model_tag}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}. Run run_qa_eval.py for this condition or set TUTOR_RESULTS_DIR.")
        runs[name] = {r["qid"]: r for r in _common.read_jsonl(path)}
    ids = sorted(runs["none"])
    if any(sorted(r) != ids for r in runs.values()):
        raise SystemExit("conditions were run on different questions; rerun them on the same sample")

    qs = {q.qid: q for q in load_sample(args.sample)}
    correct = {n: [float(runs[n][q]["correct"]) for q in ids] for n in runs}
    summary = {"model": args.model_tag, "n": len(ids), "baselines": {}, "conditions": {}}

    for kind in ("mc", "tf"):
        sub = [q for q in ids if qs[q].kind == kind]
        letter, n = collections.Counter(qs[q].answer for q in sub).most_common(1)[0]
        summary["baselines"][kind] = {"always": letter, "accuracy": n / len(sub)}

    for name in runs:
        row = {"accuracy": bootstrap_ci(correct[name]),
               "unparsed": sum(runs[name][q]["pred"] is None for q in ids)}
        for kind in ("mc", "tf"):
            sub = [q for q in ids if qs[q].kind == kind]
            row[f"accuracy_{kind}"] = sum(runs[name][q]["correct"] for q in sub) / len(sub)
        if name != "none":
            row["p_vs_none"] = paired_bootstrap_p(correct[name], correct["none"])
        summary["conditions"][name] = row

    # Questions both real retrievers missed (no gold-lesson chunk in their top k).
    shared = [q for q in ids if not runs["bm25"][q]["gold_lesson_retrieved"]
              and not runs["dense"][q]["gold_lesson_retrieved"]]
    acc = lambda n, sub: sum(runs[n][q]["correct"] for q in sub) / len(sub) if sub else None
    summary["shared_misses"] = {"n": len(shared), **{n: acc(n, shared) for n in ("none", "bm25", "dense")}}

    out = qa_dir / "qa_comparison_summary.json"
    _common.write_json(summary, out)
    print(f"\n| Condition | Accuracy [95% CI] | MC | T/F | p vs. none |\n|---|---|---|---|---|")
    for name, row in summary["conditions"].items():
        a = row["accuracy"]
        p = row.get("p_vs_none")
        p_txt = "—" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")
        print(f"| {name} | {a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}] | {row['accuracy_mc']:.3f} "
              f"| {row['accuracy_tf']:.3f} | {p_txt} |")
    b = summary["baselines"]
    print(f"| most common letter | — | {b['mc']['accuracy']:.3f} | {b['tf']['accuracy']:.3f} | — |")
    s = summary["shared_misses"]
    print(f"\nShared retrieval misses (n = {s['n']}): none {s['none']:.3f}, bm25 {s['bm25']:.3f}, dense {s['dense']:.3f}")


if __name__ == "__main__":
    main()
