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

SFT preparation and adapter loading are implemented. A training entry point, trained
adapter, and controlled four-condition experiment runner are not included.

## Setup

Use Python 3.9+ in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
# Optional, for loading an existing LoRA adapter:
pip install -e '.[adapters]'
```

Offline mode is the default. Supply TQA split JSON files under `scratch/data/tqa/`
(`train/tqa_v1_train.json`, `val/tqa_v1_val.json`, `test/tqa_v2_test.json`) and set
`TUTOR_MODEL_PATH` to a complete local Hugging Face model/tokenizer snapshot.
Dense retrieval also needs `TUTOR_EMBED_PATH`; existing adapters use `TUTOR_ADAPTER_PATH`.
HF inference uses CUDA-oriented settings. The `scripted` backend needs no model.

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
python -m pytest -q
```

MathDial preparation expects local `scratch/data/mathdial/raw/{train,test}.jsonl`
and tokenizer assets in `scratch/data/tokenizers/Qwen3-4B/`. Use the CLI options to
override inputs. Scripted evaluations check plumbing, not model quality. Tests use
tiny synthetic fixtures; the standard-library subset runs without dependencies:
`python3 -B -m unittest discover -s tests -p 'test_*.py'`.
