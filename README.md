# 524-course-project

Course project for COSC 524 (NLP) at the University of Tennessee, Knoxville.

**A retrieval-augmented tutor for course material.** The tutor uses retrieved textbook passages and a
simple student profile to diagnose what a student is missing, choose a teaching move (question, hint,
explanation), and track which kind of help works for that student. Corpus and questions come from
[TQA](https://allenai.org/data/tqa) (middle-school science textbooks).

Scope, decisions and schedule are in [PLAN.md](PLAN.md). Background notes are in [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.9+
pip install -r requirements.txt && pip install -e .
python scripts/download_tqa.py                         # ~60 MB of JSON into data/tqa/ (skips the 1.7 GB of images)
python -m pytest -q                                    # fast CPU tests on a toy corpus
```

Run everything with the venv activated. If you use Anaconda, a bare `pytest` can resolve to
`/opt/anaconda3/bin/pytest` and fail with `No module named 'rank_bm25'`. `python -m pytest`
(or `.venv/bin/python -m pytest`) always uses the venv's packages.

GPU experiments run on a free Colab T4 with [notebooks/COSC_524_Qwen.ipynb](notebooks/COSC_524_Qwen.ipynb),
the notebook that produced the reported Qwen3-4B results. Its first cell clones the repo (with a GitHub
token stored as the Colab secret `GH_PAT`, needed only while the repo is private), installs dependencies,
downloads TQA and sends all outputs to Google Drive (`TUTOR_RESULTS_DIR`) so a disconnect doesn't lose them.
[notebooks/COSC_524_Course_Project.ipynb](notebooks/COSC_524_Course_Project.ipynb) holds the dense-retrieval
run and the BM25-vs-dense comparison. `notebooks/colab_runner.ipynb` is the original template and is superseded.

## Reproducing results

All experiments use the fixed sample `data/samples/test_500.json` (500 test questions, seed 524;
regenerate with `python scripts/make_sample.py`). Develop prompts on `data/samples/val_300.json` and
report on test. Every script writes per-item `*.jsonl` and a `*_summary.json` under `results/`.

| Experiment | Command | Hardware |
|---|---|---|
| Data stats and baselines | `python scripts/inspect_tqa.py` | CPU |
| 1a. Retrieval recall@k | `python scripts/run_retrieval_eval.py --retriever {bm25,dense,hybrid} --chunking {topic,topic+adjunct,window}` | CPU (dense is faster on GPU) |
| 1b. Answer accuracy | `python scripts/run_qa_eval.py --retriever {none,bm25,dense,hybrid,oracle} --k 3` | GPU |
| 1b. Accuracy table, paired tests, shared misses | `python scripts/summarize_qa.py` (after the four runs above) | CPU |
| 1b. Oracle error analysis | `python scripts/oracle_errors.py export` (questions to label), `python scripts/oracle_errors.py tally` (table from the labels) | CPU |
| 2. Tutor diagnosis | `python scripts/run_tutor_eval.py --condition {no_retrieval,rag,rag_profile}` | GPU |
| 3. Pedagogy judge | `python scripts/run_judge.py results/tutor/<run>.jsonl` | API key or GPU |
| 3. Judge control set (known-label replies) | `python scripts/run_judge_controls.py` (`--backend scripted` for a CPU plumbing check) | API key or GPU |
| 3. Hand labels / agreement | `python scripts/run_judge.py <run>.jsonl --export-hand-labels 50`, then `--agreement <csv>` | CPU |
| Profile recovery | `python scripts/run_simulated_students.py` | CPU |
| Live demo | `python scripts/demo_chat.py --lesson L_0002` | GPU |

Every model-dependent script accepts `--backend scripted --limit 10` for a CPU dry run that checks the
pipeline without loading a model. Scripted results are meaningless; don't report them.

Per-question outputs (`*.jsonl`) are git-ignored because of their size; the committed `*_summary.json`
files hold the reported numbers. To rerun a roll-up script (`summarize_qa.py`, `oracle_errors.py export`)
on existing runs instead of regenerating them, point `TUTOR_RESULTS_DIR` at the folder holding the
`.jsonl` files (for the reported runs, the Google Drive folder from the Qwen notebook).

### Where each reported result comes from

| Result in the report | Committed file | How it was produced |
|---|---|---|
| Retrieval recall@k and MRR (BM25, dense; topic, topic + adjunct and window chunks; with and without answer options) | `results/retrieval/*_summary.json` | `run_retrieval_eval.py`; dense runs in `COSC_524_Course_Project.ipynb` |
| BM25 vs. dense agreement and shared misses (retrieval) | `results/retrieval/miss_labels.csv` | BM25-vs-dense cells in `COSC_524_Course_Project.ipynb` |
| Question-answering accuracy (none / BM25 / dense / oracle, k = 3, Qwen3-4B, 500 questions) | `results/qa/*_summary.json` | `run_qa_eval.py`, cell 2 of `COSC_524_Qwen.ipynb` |
| Paired tests and the shared-miss accuracy check | `results/qa/qa_comparison_summary.json` | `summarize_qa.py`, cell 10 of `COSC_524_Qwen.ipynb` (first computed in cell 5) |
| Oracle error types (62 hand-labeled errors) | `results/qa/oracle_errors.csv` | `oracle_errors.py export`, then labeled by hand (one labeler, with a justification per row); `oracle_errors.py tally` prints the table |
| Tutor pilot (50 questions, three conditions) | `results/tutor/*_summary.json` | `run_tutor_eval.py --limit 50`, cell 4 of `COSC_524_Qwen.ipynb` |
| Tutor full run (200 questions from 122 lessons, three conditions; the input to the LLM judge) | `results/tutor_full200/*_summary.json` | `run_tutor_eval.py --limit 200` with `TUTOR_RESULTS_DIR` set to a separate folder, cells 11–12 of `COSC_524_Qwen.ipynb` |
| Judge validation on 16 known-label replies | `results/judge/controls_summary.json` | `run_judge_controls.py` with the Claude API judge |
| Simulated students (profile recovery, help turns) | `results/simulated/summary.json` | `run_simulated_students.py` |

All model runs use Qwen3-4B (fp16, thinking mode off, greedy decoding) on a Colab T4.

## Layout

```
src/tutor_rag/
  config.py             paths, model ids, seed, k values
  data.py               TQA loader (lessons, MC + T/F questions), fixed samples
  chunking.py           topic-section and fixed-window chunking          (Claudia)
  retrieval.py          BM25, dense, hybrid (RRF), oracle retrievers       (David)
  llm.py                Qwen3 on HF, Claude API judge, scripted test model
  qa.py                 experiment 1 prompting and answer parsing
  prompts.py            every prompt template                              (Laura)
  profile.py            student profile: concept mastery + help-level stats
  policy.py             rule-based teaching move selection                 (Laura)
  tutor.py              diagnose -> update profile -> choose move -> respond
  judge.py              concept grounding + LLM judge                      (Casey)
  metrics.py            recall@k, MRR, bootstrap CIs, kappa                (Casey)
  simulated_student.py  personas with planted weaknesses
scripts/                one script per experiment (see table above)
notebooks/              Colab notebooks (COSC_524_Qwen.ipynb runs the Qwen experiments)
data/samples/           committed evaluation samples and the judge control set (data/tqa/ is downloaded, not committed)
results/                summaries are committed; per-item jsonl files are git-ignored
tests/                  CPU tests
```

## Team

Casey Collins, Claudia Levi, David Long, Laura Smith. Per-member contributions are listed in the final report.

### Optional pedagogy supplement (Laura)

See [PEDAGOGY_README.md](PEDAGOGY_README.md) for the additive policy, prompt and persona refinement, CPU simulation, and optional Colab validation. Original experiment commands continue to use the legacy behavior.
