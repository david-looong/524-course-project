# Project plan: RAG tutor for course material

COSC 524, fall 2026. Last updated 2026-11-07. This is the working plan: the decisions we've made,
what's in and out of scope, how we'll evaluate, and the schedule to the presentation. Background is in
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and the original brainstorm is in `Project Plan.pdf`.

## The short version

We build the scoped design from PROJECT_CONTEXT.md and take the strongest ideas from the
Project Plan PDF (student profile, choosing a teaching move, LLM judge, simulated students) as a
light layer on top. The course grades understanding and analysis, not model performance, so a small
system with clean comparisons and honest error analysis is worth more than a large, half-finished one.

**Research question:** Does grounding a tutor in retrieved course material and a student profile
improve its ability to diagnose and address student errors, compared with an ungrounded tutor?

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | **Domain: TQA (middle-school science), not history.** | TQA gives free automatic scoring: multiple-choice answers, a gold lesson per question for retrieval scoring, and wrong options to stand in for student mistakes. History would mean building that ourselves (2-3 days of a 14-day budget). The tutor design doesn't depend on the subject, so Laura's history examples still work in the presentation to explain the teaching approach. |
| 2 | **No fine-tuning or RL in the reported results.** Fine-tuning is explored as a prototype on the `finetuning` branch (Claudia: MathDial data pipeline, LoRA/QLoRA trainer, base vs. fine-tuned comparison setup) and presented as work in progress. RL stays future work. | All reported results use prompting only. No adapter has been trained yet: training needs human-reviewed examples, and MathDial is math tutoring while our tutor teaches science. The prototype is included if a trained adapter and a comparison are ready before the report. |
| 3 | **No GraphRAG, hierarchical RAG or multi-hop retrieval.** | TQA's lesson and topic structure is already a natural two-level hierarchy. The chunking comparison is fixed windows vs. one chunk per topic section. |
| 4 | One small open model (**Qwen3-4B**, thinking mode off) for every tutor condition. | Retrieval and profile are then the only variables. Thinking off saves T4 time. |
| 5 | Diagnosis and response are **separate model calls**. | Each can be scored and debugged on its own. |
| 6 | Teaching-move choice is **rule-based**, not learned. | Transparent and easy to explain and ablate. |
| 7 | Student profile is **JSON counts**, not a knowledge-tracing model. | Enough to show the idea; easy to inspect in the demo. |

## Scope

**In scope**
- TQA text-only questions (multiple choice and true/false). Matching and diagram questions are dropped.
- Retrievers: BM25, dense (`BAAI/bge-small-en-v1.5`), hybrid (reciprocal rank fusion), oracle (gold lesson only, as an upper bound).
- Chunking: one chunk per topic section (with and without lesson intro, summary and vocabulary) vs. fixed 128-word windows.
- Tutor loop: diagnose, update profile, choose move, respond.
- Five teaching moves: diagnostic question, Socratic question, hint (two levels), full explanation, check understanding.
- Help escalation (scaffolding): each repeated miss moves one rung up the ladder, starting from the student's **minimum effective help level** learned from their history. This is the "learns how the student learns" feature.
- LLM judge with a hand-checked sample; simulated students with planted weaknesses.

**Out of scope (goes in the report's future work)**
- Fine-tuning or RL on tutoring dialogues
- Graph-based, prerequisite-graph, hierarchical or multi-hop retrieval
- Spaced repetition across sessions
- Adjusting question difficulty automatically
- "Learning how to learn" (meta-learning) conversations
- A history domain
- A polished user interface (the demo is a terminal chat)

## System

```
student answer ──► 1. Diagnose        retrieve passages; model names the concept, misconception, prerequisite, evidence
                   2. Update profile  concept -> attempts, correct, misses in a row, recent misconceptions
                   3. Choose move     correct -> check understanding
                                      wrong   -> ladder: Socratic question -> hint 1 -> hint 2 -> explanation,
                                                 starting at the student's preferred help level
                   4. Respond         grounded in the passages, constrained by the move, doesn't reveal the answer
```

Code map: `src/tutor_rag/` (`tutor.py` ties it together). See the [README](README.md) for commands.

## Data facts (checked against the released files)

- 1,076 lessons (666 train, 200 val, 210 test). We index all splits together so retrieval is non-trivial.
- 5,001 topic-section chunks (median 107 words). 6,730 fixed-window chunks.
- Text-only questions: test has 1,292 multiple choice and 908 true/false; val has 1,220 and 994.
- **Questions link to a lesson, not a topic**, so retrieval is scored at the lesson level ("did any top-k chunk come from the right lesson").
- **Answer letter bias:** "d" is correct in about 30% of multiple-choice questions (25% would be even). Report the always-"d" baseline next to model accuracy.
- About 18 questions have broken answer keys; the loader drops them.
- Fixed samples, committed: `data/samples/test_500.json` (289 multiple choice, 211 true/false) for reporting and `val_300.json` for prompt development.
- **To do:** check the TQA license before the report.

## Evaluation

| # | Experiment | Measures | Status |
|---|---|---|---|
| 1a | Retrieval: BM25 / dense / hybrid × chunking | Lesson recall@1, 3, 5, 10 and MRR, with bootstrap 95% CIs | BM25 and dense done on topic chunks; hybrid and dense on other chunkings to run |
| 1b | Question answering: none / BM25 / dense / oracle, k = 1, 3, 5 | Accuracy (with CI), split by question type and by whether the gold lesson was retrieved | k = 3 done (Qwen3-4B, all 500 questions): none 0.792, BM25 0.876, dense 0.866, oracle 0.876; both retrievers beat none at p < 0.001. k = 1 and 5 to run |
| 2 | Tutor diagnosis on simulated mistakes (a wrong option is the student's answer): no retrieval / RAG / RAG + profile | Concept grounding@3 (does the diagnosed concept lead back to the gold lesson? an automatic **proxy**), share of diagnoses that parse, distribution of moves | Pilot done (50 questions, BM25): all diagnoses parse; concept grounding 0.80 / 0.82 / 0.80, no difference. Full 200-question run to do |
| 3 | Teaching quality: LLM judge on the experiment 2 responses | Four dimensions following the BEA 2025 shared task (MRBench): mistake identified, accurate and grounded, doesn't reveal the answer, actionable. Judge vs. hand labels on 50 items (agreement, Cohen's kappa) | To run |
| 3b | Judge control set: 16 hand-written replies to test_500 questions with known labels (answer revealed, wrong science, empty reply, good reply, ...) | Judge agreement and kappa against the intended labels per dimension. Run before experiment 3 so judge errors are caught before they contaminate real scores | Built; needs an API key to run |
| 4 | Simulated students (no model needed) | Precision of recovered weak topics; how often the planted help level is recovered; help turns per miss, adaptive vs. fixed ladder | First run done |
| — | Error analysis | Missed retrieval vs. context ignored vs. misread question (compare oracle and BM25 runs, read 30 failures) | After 1b |

### Early results (2026-11-07, test_500)

BM25 retrieval, lesson-level:

| Chunking | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| Topic sections | 0.632 | 0.822 | 0.870 | 0.916 | 0.735 |
| Topic + intro/summary/vocabulary | 0.636 | 0.824 | 0.870 | 0.920 | 0.738 |
| Fixed 128-word windows | 0.622 | 0.786 | 0.852 | 0.904 | 0.719 |

Searching with the question stem only (without the answer options) drops R@1 to 0.528. Including the options helps.

Simulated students (20 students, 10 lessons each, 6 questions per lesson): the profile finds the planted
weak topics with 0.925 precision. The adaptive policy needs **1.54** help turns per miss vs. **2.11**
for the fixed ladder, and recovers the planted help level for 95% of students (the fixed ladder recovers 100%, because
it tries every level). These numbers come from a simulation whose rules we wrote; present them as a sanity check of the mechanism, not evidence about real students.

### Dense vs. BM25 (2026-11-08, test_500, topic chunks, bge-small-en-v1.5)

| Retriever and query | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| BM25, question + options | 0.632 | 0.822 | 0.870 | 0.916 | 0.735 |
| Dense, question + options | 0.530 | 0.762 | 0.840 | 0.920 | 0.667 |
| BM25, question only | 0.528 | 0.720 | 0.792 | 0.870 | 0.644 |
| Dense, question only | 0.488 | 0.708 | 0.796 | 0.902 | 0.622 |

- At R@3 with options, the 95% CIs overlap (BM25 0.786-0.856, dense 0.724-0.800). We have not run a paired test.
- Agreement at top 3: both hit 354, only BM25 57, only dense 27, neither 62. The union is 87.6%, using up to 6 passages.
- R@3 by question type: multiple choice is BM25 0.844, dense 0.768. True/false is BM25 0.791, dense 0.754.
- BM25 fails on word sense ("poles" retrieves magnetic poles; "mold" retrieves fossil molds).
- **Lesson-level recall probably understates retrieval quality.** TQA has overlapping textbooks, so the same fact can appear in several lessons. In 15 shared misses, most retrieved titles looked able to answer the question, and dense looked better than BM25. This is from titles only; `miss_labels.csv` (30 misses, 60 passage sets) will measure it.
- **Update (2026-11-22, Qwen3-4B question answering):** retrieval misses do not change accuracy. On the 62 questions both retrievers missed, accuracy is 0.887 with no retrieval, 0.871 with BM25 and 0.887 with dense. These questions are easier than average (0.887 vs. 0.792 overall with no retrieval): retrieval fails mostly on general-knowledge questions the model already answers correctly. So the overall gain from retrieval comes from questions where the gold lesson was found. The higher accuracy on dense's own misses (0.840 vs. BM25's 0.798) reflects a different, easier question set, not more useful passages.
- Decision: do not pick a retriever from recall alone. Run both through question answering.

### Known caveats to address in the report

- In experiment 2, the synthetic student is always wrong. With a profile, repeated misses in a lesson push the tutor toward full explanations. That changes the move mix between conditions, so compare judge scores within each move as well as overall.
- `rag_profile` changes two things at once: profile text in the prompt, and adaptive move choice. If there's time, add a variant with the profile in the prompt but fixed move choice, to separate the two.
- Concept grounding is a proxy (TQA has no labelled misconceptions). The judge plus hand labels are the main evidence for diagnosis quality.
- Qwen3-4B runs in fp16 on the T4. If outputs come out garbled, switch to `--load-in-4bit` and record that in the report.
- Lesson-level gold penalizes correct content from another lesson. This affects recall@k, `concept_grounding` in `judge.py`, and the judge's reference passage, which always comes from the gold lesson.
- `run_retrieval_eval.py` output filenames omit the embedding model, so a second model overwrites the first. Fix this before comparing models.

## Team and ownership

| Person | Owns | Code |
|---|---|---|
| David | Retrieval and pipeline integration, README | `retrieval.py`, `qa.py`, `tutor.py`, scripts |
| Claudia | Chunking comparison and retrieval error analysis | `chunking.py`, experiment 1a |
| Laura | Teaching prompts, move rules, simulated student personas | `prompts.py`, `policy.py`, `simulated_student.py` |
| Casey | Evaluation: metrics, judge, hand labels, sample design | `metrics.py`, `judge.py`, experiments 1b, 2, 3 |

Everyone works on the slides, the demo and the report in the last three days.

## Schedule

Day 1 = Sun Nov 8. **Feature freeze at the end of day 9 (Mon Nov 16).** After that it's experiments and writing only.
Presentation date: Tuesday, Nov 24

| Days | David | Claudia | Laura | Casey |
|---|---|---|---|---|
| 1-3 (Nov 8-10) | ~~TQA loader, BM25 index~~ (done); ~~dense retriever on Colab~~ (done) | ~~Two chunking strategies~~ (done); try one more (e.g. 256-word windows, or topic + adjunct) (not done) | Prompts for the 5 moves; check the move rules in `policy.py` (no prompt or rule changes committed yet) | ~~Accuracy, recall@k scripts, fixed sample~~ (done); decide the judge backend |
| 4-6 (Nov 11-13) | ~~Run experiment 1b (all retrieval conditions) on Colab~~ (done Nov 22: none / BM25 / dense / oracle at k = 3 on all 500 questions, paired tests, shared-miss check; k = 1 and 5 still to run). Also fixed `--limit` to take a seeded random subset | Compare chunking by recall (1a, dense + hybrid) (not done). Instead started fine-tuning on the `finetuning` branch (Nov 13): MathDial conversion and review tools, training-data validation, SFT formatting with assistant-only loss masking | Diagnosis prompt; tune prompts on `val_300` | Review 1b results, bootstrap comparisons |
| 7-9 (Nov 14-16) | ~~Connect the tutor loop~~ (done); experiment 2 pilot done Nov 22 (50 questions, three conditions, BM25). Full run (200 questions) still to do for the report | Error analysis: missed retrieval vs. context ignored (not done; `miss_labels.csv` still unlabeled). Added a LoRA/QLoRA trainer and a base vs. fine-tuned comparison setup on `finetuning` (Nov 16). No adapter trained yet: training needs human-reviewed examples | Personas and the simulated student run; demo script | Run experiment 2 summaries |
| 10-11 (Nov 17-18) | Freeze code, finish README (Colab notebooks and result summaries committed Nov 22) | Figures for retrieval | Demo dry run | LLM judge + 50 hand labels, agreement (experiment 3) |
| 12-14 (Nov 19-21) | Everyone: slides, live demo, report draft (ACL format, max 5 pages) | | Slides (in progress) | |

**If time runs short:** experiments 1a and 1b alone (retrieval and question answering with error analysis) are a
complete project. Experiment 2 is the next priority, then 3, then the simulation.

## Open decisions

1. **Judge model.** The code defaults to the Claude API (`claude-opus-5-5` in `config.py`, a few dollars for ~600 judgments, needs an `ANTHROPIC_API_KEY`). The alternative is a larger open model on Colab, which is tight on a T4. Decide by day 3.
2. ~~**Presentation date**, to fix the schedule above.~~ Resolved: Tuesday, Nov 24.
3. **TQA license** check before submission.
4. Whether to run the extra variant that separates the profile text from adaptive move choice (see caveats).

## Future work (for the report)

Fine-tuning or RL on tutoring dialogues (e.g. the Eedi and Google Education Dialogue datasets in the PDF);
prerequisite or concept-graph retrieval; a history domain with primary-source and causation questions;
spaced repetition and memory across sessions; adjusting question difficulty automatically; a formal
knowledge-tracing model in place of counts; and studies with real students.
