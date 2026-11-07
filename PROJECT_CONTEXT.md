# Project context: RAG tutor for course material (COSC 524)

Background and design decisions for this repo, carried over from planning discussions.
Items marked **(decided)** are team decisions; items marked **(proposed)** are suggestions not yet confirmed.

## Course constraints

- COSC 524 (Natural Language Processing), UTK, fall 2026. Type A project: apply NLP to another field (education).
- Graded on understanding of the problem and quality of analysis, not model performance. Beating baselines is not required.
- Deliverables: midterm report (1 page), final presentation, final report (max 5 pages, ACL two-column format) plus code.
- Code must be organized with a README giving setup steps and the commands to reproduce reported results.
- Report must describe each team member's contribution.
- Team: Casey Collins, Claudia Levi, David Long, Laura Smith.

## Project goal (decided)

Build and evaluate a retrieval-augmented tutor for course material. Beyond answering questions, the tutor uses
retrieved course content to diagnose what a student is missing, track strengths and weaknesses, and break down
concepts the student needs to learn.

Working research question (proposed): Does grounding a tutor in retrieved course material and a student profile
improve its ability to diagnose and address student errors, compared with an ungrounded tutor?

## Compute (decided direction)

- Free Google Colab T4 as the main environment.
- ISAAC (UTK cluster, 32 GB GPUs) only if access is granted; treat as optional.

## Data (proposed)

- Main: TQA (Textbook Question Answering, Allen AI) — middle-school science lessons as the corpus.
  Use text-only (non-diagram) questions to keep scope tight. Multiple choice and true/false, so accuracy is automatic.
- Possible stress test: KnowShiftQA / EduKDQA (textbook facts altered to conflict with model memory). Confirm the data is released before using.
- Fallback: OpenStax college textbooks plus end-of-chapter exercises (OpenStaxQA).
- Check every dataset's license before committing.

## Retrieval design (proposed)

- Chunking: one chunk per TQA lesson topic section (not fixed token windows). Keeps chunks coherent and makes recall@k easy.
- Index lessons from all splits together so retrieval is non-trivial.
- Sparse: BM25 via `rank_bm25`.
- Dense: `sentence-transformers` embedding model (e.g. `BAAI/bge-small-en-v1.5` or `intfloat/e5-base-v2`); FAISS or NumPy cosine similarity.
  Check the model card for required query/passage prefixes.
- Optional: hybrid (BM25 + dense via reciprocal rank fusion); cross-encoder reranking of top 20 (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- Ablation: k = 1, 3, 5 retrieved passages.

## Tutor design (decided direction, details proposed)

Retrieval feeds three kinds of context:
1. Concept content — the textbook section behind the question.
2. Concept structure — related or prerequisite concepts (TQA topic sections; check the JSON for vocabulary/summary sections).
3. Student profile — simple JSON of concept → correct/incorrect counts. No formal knowledge-tracing model.

Tutor loop:
1. Student answers a question.
2. Diagnosis call: check the answer, retrieve the concept passage, identify the missing concept or misconception.
3. Update the student profile.
4. Response call: grounded explanation, broken into steps if needed; give a hint rather than the answer; ask a follow-up on the weak concept.

Keep diagnosis and response as separate LLM calls so each can be evaluated and debugged on its own.

## Models (proposed)

- One small open model across all conditions (e.g. Qwen3 4B in 4-bit, or Llama 3.2 3B) so retrieval is the only variable.
- Tutor reasoning likely needs ~4B or larger; 1.7B may struggle. Note as a limitation.
- Optional API model (GPT/Claude) as a reference baseline only.

## Experimental conditions (proposed)

Retrieval comparison:
- Plain LLM (no retrieval)
- BM25 + LLM
- Dense + LLM
- Hybrid + LLM (optional)
- Oracle context (gold lesson passage given directly) — upper bound that separates retrieval failures from generation failures

Tutor comparison:
1. Tutor with no retrieval
2. Tutor with RAG over course material
3. Tutor with RAG + student profile

## Evaluation (proposed)

- Answer accuracy (automatic, multiple choice). Prompt the model to output only the option letter.
- Retrieval recall@k against the question's gold lesson.
- Simulated student errors: use TQA distractors as the "student answer"; score whether the tutor diagnoses the right concept.
- Simulated students (optional): LLM persona with a planted weakness; check whether the profile identifies it.
- Pedagogy rubric (LLM judge + hand-checked sample): mistake identified correctly, explanation correct and grounded,
  avoids revealing the answer, actionable next step. Dimensions roughly follow the BEA 2025 shared task on AI tutor evaluation (MRBench).
- Error analysis: retrieval miss vs. ignored context vs. misread question.

## Out of scope

GraphRAG, agentic/multi-step RAG, query rewriting, retriever fine-tuning, persistent multi-session memory,
adaptive curricula, polished UI, physical robot (speech/movement) — possible future work only.

## Build order

1. Corpus loading and chunking
2. Plain QA pipeline + baselines (plain LLM, BM25, dense)
3. Retrieval evaluation (recall@k) and accuracy
4. Tutor layer (diagnosis, profile, response)
5. Tutor evaluation and error analysis
6. Report and README

If time runs short, steps 1–3 alone are a complete project.
