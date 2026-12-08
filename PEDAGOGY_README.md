# Laura — optional pedagogy refinement

This supplement preserves the original prompts, policy, personas and reported result files. New behavior is enabled using `--pedagogy`. Do not treat results from the original prompts as results of this refinement.

## CPU-only reproduction (no model or external dataset download)
From the repository root:

```bash
python scripts/run_pedagogy_simulation.py
```

Uses the committed validation sample, 20 original-style students plus 10 replicas of each of five new probability profiles, seed 524, 40 questions/student. Each student sees the same questions and per-question random seed across three policies. Results: `results/pedagogy_simulation/summary.json` and `students.jsonl`. All policies use the same first-attempt mastery statistics. The behavioral names describe probability parameters, not validated cognitive or conversational models; persistent misconceptions are modeled as low retry probabilities, not explicit repeated beliefs. Guesses can be scored correct without knowledge. No LLM is used. The new policy starts at level 0 or 1, permits level 2 after failure, and allows explanation on the fourth incorrect attempt or explicit request. It may repeat level 2. A correct response resets the consecutive miss count. A separate per-question counter prevents lesson-wide mistakes from immediately triggering answer disclosure.

## Tests
```bash
python -m pip install -e . pytest numpy rank_bm25
python -m pytest -q
```
Three new tests pass in the supplied environment; four existing retrieval-dependent tests could not run successfully because rank_bm25 was unavailable and installation failed. The other seven existing tests passed. The scripted integration test does not validate actual language quality.

## Colab validation (optional; GPU)
Upload the supplied full repository ZIP to Colab, select a T4 GPU, then use `notebooks/laura_pedagogy_colab.ipynb` (or follow the commands below). If T4 is unavailable, the simulation remains CPU-only. No need to train the model.

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_tqa.py
TUTOR_RESULTS_DIR=results/pedagogy_validation python scripts/run_tutor_eval.py --condition rag_profile --sample data/samples/val_300.json --limit 30 --load-in-4bit --batch-size 4
TUTOR_RESULTS_DIR=results/pedagogy_validation python scripts/run_tutor_eval.py --condition rag_profile --sample data/samples/val_300.json --limit 30 --load-in-4bit --batch-size 4 --pedagogy
python scripts/make_pedagogy_review.py
```
Both runs use identical sampled questions and wrong options. Compare manually for scientific accuracy, mistake diagnosis, leakage, actionable next step and move adherence. This single-turn evaluator has no retries; refined mode treats each question as a new attempt. A paired comparison therefore mixes prompt and policy changes. To evaluate only prompt wording, use matched intended-move pairs in the review CSV (exploratory; smaller sample). The GPU runs and human review have NOT been performed in this environment. The original test-200 results used legacy behavior and must remain separate. Quantization must be reported for these new runs.

Interactive demo: `python scripts/demo_chat.py --pedagogy --backend hf`. Enter `explain` to explicitly request an explanation. The request does not count as a new attempt. After an explanation the demo advances; the follow-up question is generated but not automatically graded.

## Merge notes
Only six existing Python files have been edited/extended (prompts, policy, simulated_student, tutor, demo_chat, run_tutor_eval). New scripts, tests, notebook, documentation and result summaries are separate. The original repository snapshot was ac54650ead5dda613936d80bf24721a0354fec85. Review the patch before merging since the team feature freeze passed. Do not overwrite newer teammate changes.
