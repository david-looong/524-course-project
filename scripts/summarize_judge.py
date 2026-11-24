"""Experiment 3 roll-up: one table across tutor conditions from the per-turn judge outputs.

    python scripts/summarize_judge.py                                  # every results/judge/*_judged.jsonl
    python scripts/summarize_judge.py results/judge/rag_bm25_judged.jsonl results/judge/no_retrieval_judged.jsonl
    python scripts/summarize_judge.py --baseline no_retrieval          # paired tests against this condition

Per condition and dimension: mean score (yes = 1, partly = 0.5, no = 0) with a bootstrap 95% CI, plus
the share of turns the judge failed to label. Conditions are judged on the same questions, so each one
is also compared with the baseline by a paired bootstrap on matched qids.
Writes results/judge/experiment3_summary.json and prints a markdown table for the slides/report.
"""
import argparse
from pathlib import Path

import _common
from tutor_rag import config
from tutor_rag.judge import DIMENSIONS
from tutor_rag.metrics import bootstrap_ci, paired_bootstrap_p

SHORT = {"mistake_identified": "mistake id", "accurate_and_grounded": "accurate", "no_answer_reveal": "no reveal",
         "actionable": "actionable"}


def condition_name(path: Path) -> str:
    return path.stem[: -len("_judged")] if path.stem.endswith("_judged") else path.stem


def turn_scores(row):
    vals = [row.get(d + "_score") for d in DIMENSIONS]
    return None if any(v is None for v in vals) else sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--baseline", default="no_retrieval")
    args = ap.parse_args()

    out_dir = config.RESULTS_DIR / "judge"
    files = args.files or sorted(p for p in out_dir.glob("*_judged.jsonl") if not p.name.startswith("controls"))
    if not files:
        raise SystemExit(f"no *_judged.jsonl under {out_dir}; run scripts/run_judge.py first")

    runs = {condition_name(p): _common.read_jsonl(p) for p in files}
    summary = {}
    for cond, rows in runs.items():
        s = {"n": len(rows), "unlabeled_share": sum(any(r.get(d) is None for d in DIMENSIONS) for r in rows) / len(rows)}
        for d in DIMENSIONS:
            vals = [r[d + "_score"] for r in rows if r.get(d + "_score") is not None]
            s[d] = bootstrap_ci(vals) if vals else None
        overall = [v for v in map(turn_scores, rows) if v is not None]
        s["overall"] = bootstrap_ci(overall) if overall else None
        s["moves"] = {}
        for r in rows:
            s["moves"][r["move"]] = s["moves"].get(r["move"], 0) + 1
        summary[cond] = s

    base = runs.get(args.baseline)
    if base:
        base_by = {r["qid"]: r for r in base}
        for cond, rows in runs.items():
            if cond == args.baseline:
                continue
            paired = {}
            for d in DIMENSIONS + ("overall",):
                a, b = [], []
                for r in rows:
                    o = base_by.get(r["qid"])
                    if not o:
                        continue
                    x = turn_scores(r) if d == "overall" else r.get(d + "_score")
                    y = turn_scores(o) if d == "overall" else o.get(d + "_score")
                    if x is not None and y is not None:
                        a.append(x); b.append(y)
                if a:
                    paired[d] = {"n": len(a), "diff": sum(a) / len(a) - sum(b) / len(b),
                                 "p_greater": paired_bootstrap_p(a, b), "p_less": paired_bootstrap_p(b, a)}
            summary[cond]["vs_" + args.baseline] = paired

    _common.write_json(summary, out_dir / "experiment3_summary.json")

    def cell(ci):
        return "-" if not ci else f"{100 * ci['mean']:.0f}% [{100 * ci['lo']:.0f}-{100 * ci['hi']:.0f}]"

    print("\n| Condition | n | " + " | ".join(SHORT[d] for d in DIMENSIONS) + " | overall |")
    print("|---|---|" + "---|" * (len(DIMENSIONS) + 1))
    for cond, s in summary.items():
        print(f"| {cond} | {s['n']} | " + " | ".join(cell(s[d]) for d in DIMENSIONS) + f" | {cell(s['overall'])} |")
    if base:
        print(f"\nPaired vs {args.baseline} (difference in points, one-sided p that the condition is higher / lower):")
        for cond, s in summary.items():
            for d, v in s.get("vs_" + args.baseline, {}).items():
                print(f"  {cond:18} {SHORT.get(d, d):11} {100 * v['diff']:+5.1f}  p> {v['p_greater']:.3f}  p< {v['p_less']:.3f}  (n={v['n']})")


if __name__ == "__main__":
    main()
