# Adaptive Educational Tutor

A retrieval-augmented tutor that uses course passages and a dynamic student profile
to diagnose mistakes, choose teaching strategies, and guide students through retries.
The working baseline uses TQA middle-school science material.

## Core architecture

Content RAG retrieves passages with BM25, dense embeddings, or hybrid search.
A local LLM generates guidance using rule-based or model-selected teaching moves;
a supplied pedagogical LoRA adapter can be loaded for inference. The student profile
tracks independent mastery evidence, assisted retries, and which help succeeds.

## Main functionality

- Interactive tutoring with hints, explanations, and linked retry tracking.
- TQA retrieval, answer accuracy, tutor, judge, and simulated-student evaluation.
- Local MathDial conversion/review, SFT schema and leakage checks, and assistant-only target masking.
- Frozen response scenarios for replay with or without a profile.

Offline LoRA/QLoRA SFT is implemented; it requires approved, isolated train/validation
records and verified real-tokenizer masks. Trained adapters remain local under `scratch/`;
the full controlled four-condition experiment runner is not included.

## Setup

Use Python 3.9+ in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
# Optional training dependencies (add the qlora extra for CUDA NF4):
pip install -e '.[training]'
```

Offline mode is the default. Supply TQA split JSON files under `scratch/data/tqa/`
(`train/tqa_v1_train.json`, `val/tqa_v1_val.json`, `test/tqa_v2_test.json`) and set
`TUTOR_MODEL_PATH` to a complete local Hugging Face model/tokenizer snapshot.
Dense retrieval also needs `TUTOR_EMBED_PATH`; existing adapters use `TUTOR_ADAPTER_PATH`.
HF inference and LoRA training select CUDA, then MPS, then CPU. The `scripted` backend needs no model.

Local inputs/caches default to `scratch/data/`; evaluation outputs to `scratch/results/`.
Override these with `TUTOR_DATA_DIR` and `TUTOR_RESULTS_DIR`. Fixed versioned evaluation
samples remain in `data/samples/` (`TUTOR_SAMPLES_DIR` overrides that location).
All `scratch/` content is local and ignored by Git.

## Usage

Run from the repository root after supplying the required local inputs:

```bash
python scripts/demo_chat.py --lesson L_0002
python scripts/run_retrieval_eval.py --retriever bm25
python scripts/run_qa_eval.py --backend scripted --limit 10
python scripts/run_tutor_eval.py --backend scripted --limit 10
python scripts/review_mathdial.py prepare --output-dir scratch/data/pedagogy/prepared/new_run
python scripts/prepare_pedagogy.py validate --input /path/to/reviewed.jsonl
python scripts/prepare_pedagogy.py format --input /path/to/reviewed.jsonl --output scratch/data/pedagogy/prepared/messages.jsonl
python scripts/train_pedagogy.py --preflight --train-file /path/to/train.jsonl --validation-file /path/to/validation.jsonl
python -m pytest -q
```

MathDial preparation expects local `scratch/data/mathdial/raw/{train,test}.jsonl`
and tokenizer assets in `scratch/data/tokenizers/Qwen3-4B/`. Use the CLI options to
override inputs. Scripted evaluations check plumbing, not model quality. Tests use
tiny synthetic fixtures; the standard-library subset runs without dependencies:
`python3 -B -m unittest discover -s tests -p 'test_*.py'`.

Training preflight loads only a local tokenizer and reports all blocking resources/data.
Use `--model-dir` and `--tokenizer-dir`. Pinned revisions come from local `REVISION.txt`
files or explicit revision flags; an identical base tokenizer can inherit its revision.
Training requires Transformers >=4.51,<5. MPS/CPU use float32; QLoRA requires CUDA.
Experiment mode requires human-reviewed, licensed data. For a development-only run:

```bash
python scripts/prepare_pedagogy.py development --input scratch/data/pedagogy/prepared/mathdial_real_v3/candidates.jsonl --output-dir scratch/data/pedagogy/development_smoke
python scripts/train_pedagogy.py --development --preflight --train-file scratch/data/pedagogy/development_smoke/train.jsonl --validation-file scratch/data/pedagogy/development_smoke/validation.jsonl
```

Preparation selects eight train/two validation examples from unblocked automatic proposals,
preserves unreviewed status, and writes marked data under `scratch/`. These files already
exist locally after setup; reuse them or choose a fresh output directory for preparation.
Development defaults to five optimizer steps, accumulation 1, and `scratch/results/training/development_lora/`.
Schema, split isolation, length limits, and real-tokenizer masks still apply.
Only explicit `--train` starts training; `--qlora` selects CUDA NF4. Defaults are
rank 8, alpha 16, LR 1e-4, length 2048, one epoch, batch 1 × accumulation 16.
Runs require a fresh output directory (default `scratch/results/training/pedagogy_lora/`),
containing manifests, metrics, `checkpoints/`, and the final HFChatLLM-compatible `adapter/`.

Frozen functional comparisons reuse `run_tutor_eval.py --frozen-scenarios FILE --comparison-condition base|adapter`.
Add `--preflight` for file checks only; `--comparison-report BASE_JSONL ADAPTER_JSONL` writes a side-by-side Markdown report.
