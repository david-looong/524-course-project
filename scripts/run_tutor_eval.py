"""Experiment 2: tutor turns on simulated student errors (a TQA distractor is the student's answer).

Writes one record per turn (diagnosis, move, response) and the automatic concept-grounding score.
Responses are scored afterwards by scripts/run_judge.py.
Frozen functional checks use --frozen-scenarios and --comparison-condition;
--preflight checks files only, and --comparison-report joins two saved runs.

    python scripts/run_tutor_eval.py --condition no_retrieval
    python scripts/run_tutor_eval.py --condition rag --retriever bm25
    python scripts/run_tutor_eval.py --condition rag_profile --retriever bm25
    python scripts/run_tutor_eval.py --condition rag --backend scripted --limit 10   # CPU dry run
"""
import argparse
import collections
import copy
import hashlib
import html
import json
import os
import random
from pathlib import Path

import _common
from tutor_rag import config, prompts
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.judge import concept_grounding
from tutor_rag.llm import ChatLLM, build_llm
from tutor_rag.pedagogy_data import digest, read_jsonl, require, validate_dataset, validate_record
from tutor_rag.metrics import bootstrap_ci
from tutor_rag.profile import StudentProfile
from tutor_rag.retrieval import BM25Retriever, build_retriever
from tutor_rag.tutor import CONDITIONS, Tutor
from tutor_rag.training import file_sha256, snapshot_revision


class RecordedLLM(ChatLLM):
    """Keep primary and fallback calls, including the decoder's unfiltered text."""
    def __init__(self, llm):
        self.llm, self.name, self.calls = llm, llm.name, []

    def generate(self, conversations, **settings):
        outputs = self.llm.generate(conversations, **settings)
        self.calls.append({"messages": copy.deepcopy(conversations), "settings": settings,
                           "outputs": list(outputs),
                           "raw_outputs": list(getattr(self.llm, "last_raw_outputs", outputs))})
        return outputs


def comparison_preflight(args):
    """Validate files, revisions, and scenario isolation without loading weights."""
    model = Path(args.model or config.LOCAL_MODEL_PATH or config.DATA_DIR / "models/Qwen3-4B").expanduser().resolve()
    adapter = Path(args.adapter_path or config.RESULTS_DIR / "training/development_lora/adapter").expanduser().resolve()
    config.validate_local_resource(model, "model")
    config.validate_local_resource(adapter, "adapter")
    config.validate_adapter_base(adapter, model)
    metadata = json.loads((adapter / "adapter_config.json").read_text())
    provenance = json.loads((adapter / "training_provenance.json").read_text())
    require(Path(metadata["base_model_name_or_path"]).resolve() == model,
            "adapter references a different base model path")
    revision = snapshot_revision(model)
    require(bool(revision) and revision == metadata["revision"] == provenance["base_model"]["revision"],
            "adapter/base revisions do not agree")
    require(provenance["tokenizer"]["revision"] == revision, "tokenizer revision differs from the base revision")
    run = json.loads((adapter.parent / "manifest.json").read_text())
    require(run["status"] == "complete", "training run is not complete")
    training_rows = []
    for split in ("train", "validation"):
        path = Path(run["configuration"][split + "_file"])
        require(file_sha256(path) == provenance["dataset_sha256"][split], f"saved {split} input has changed")
        training_rows += read_jsonl(path)
    records = read_jsonl(args.frozen_scenarios)
    require(bool(records), "no frozen scenarios supplied")
    require(all(r.get("kind") == "evaluation" and r.get("split") == "test" for r in records),
            "comparison inputs must be canonical held-out evaluation records")
    validate_dataset(training_rows, records)
    scenarios = [(r, validate_record(r)) for r in records[:args.limit]]
    require(bool(scenarios), "--limit must select at least one scenario")
    report = {"model": str(model), "adapter": str(adapter), "base_revision": revision,
              "development_only": provenance.get("development_only", False),
              "scenarios": len(scenarios), "scenario_ids": [s.scenario_id for _, s in scenarios],
              "scenarios_sha256": file_sha256(args.frozen_scenarios),
              "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
              "generation_config_sha256": file_sha256(model / "generation_config.json"),
              "generation": {"max_new_tokens": 320, "fallback_max_new_tokens": 220,
                             "temperature": 0.0, "seed": args.seed, "batch_size": 1,
                             "enable_thinking": False, "use_profile": True},
              "dataset_isolation_verified": True}
    return report, scenarios


def run_frozen_comparison(args, report, scenarios):
    """One condition per process. Explicit None prevents environment adapter leakage."""
    require(args.backend == "hf", "frozen comparison uses the strictly local HF backend")
    require(not args.load_in_4bit, "use the same unquantized base weights for this comparison")
    out = Path(args.output_dir)
    destination = out / f"{args.comparison_condition}.jsonl"
    require(not destination.exists(), f"output already exists; choose a fresh --output-dir: {destination}")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_llm("hf", model_id=report["model"], offline=True, batch_size=1,
                      enable_thinking=False,
                      adapter_path=report["adapter"] if args.comparison_condition == "adapter" else None)
    recorder = RecordedLLM(model)
    tutor = Tutor(recorder, condition="rag", policy_mode="model", use_profile=True)
    out.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        for record, scenario in scenarios:
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            recorder.calls = []
            before = scenario.to_dict()
            messages = prompts.build_pedagogy_messages(scenario, use_profile=True)
            turn = tutor.respond_frozen(scenario)
            require(scenario.to_dict() == before, "frozen scenario was mutated")
            require(recorder.calls[0]["messages"] == [messages], "unexpected response prompt")
            try:
                parsed = json.loads(turn.raw_pedagogy)
                json_parsed = True
            except ValueError:
                parsed, json_parsed = None, False
            model_move = parsed.get("move") if isinstance(parsed, dict) else None
            row = dict(turn.to_dict(), comparison_condition=args.comparison_condition,
                       expected_moves=record["acceptable_moves"], model_move=model_move,
                       json_parsed=json_parsed,
                       strategy_label_valid=isinstance(model_move, str) and model_move in prompts.MOVE_INSTRUCTIONS,
                       structured_output_valid=turn.parse_error is None,
                       parsed_output=parsed, question=scenario.question.stem,
                       student_message=scenario.student_message, prompt_sha256=digest(messages),
                       scenario_sha256=digest(before), generation_calls=recorder.calls,
                       comparison_metadata=report, device=model.device)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    print(f"Saved {len(scenarios)} frozen responses -> {destination}")


def comparison_report(base_path, adapter_path, output_dir):
    """Join paired outputs, refusing comparisons with different experimental inputs."""
    base, adapter = read_jsonl(base_path), read_jsonl(adapter_path)
    require(base and len(base) == len(adapter), "comparison files must contain the same scenarios")
    def index(rows, condition):
        require(all(r["comparison_condition"] == condition for r in rows), f"expected {condition} responses")
        result = {r["scenario_id"]: r for r in rows}
        require(len(result) == len(rows), "duplicate scenario IDs")
        return result
    left, right = index(base, "base"), index(adapter, "adapter")
    require(left.keys() == right.keys(), "scenario IDs differ")
    lines = ["# Base versus development adapter: functional check", "",
             "Development adapter; these outputs do not establish pedagogical improvement.", "",
             "Primary prompts, scenarios, generation settings, base revision and device are checked for equality.",
             "Raw primary and fallback generations are retained in the source JSONL files.", ""]
    def cell(value):
        return html.escape(str(value)).replace("|", "&#124;").replace("\n", "<br>")
    for sid, a in left.items():
        b = right[sid]
        for field in ("scenario_sha256", "prompt_sha256", "comparison_metadata", "device"):
            require(a[field] == b[field], f"comparison mismatch for {sid}: {field}")
        require(a["generation_calls"][0]["settings"] == b["generation_calls"][0]["settings"],
                f"generation settings differ for {sid}")
        require(a["generation_calls"][0]["messages"] == b["generation_calls"][0]["messages"],
                f"primary prompts differ for {sid}")
        lines += [f"## {sid}", "", cell(a["question"]), "", "Student: " + cell(a["student_message"]), "",
                  "Scenario coverage: " + cell(", ".join(a["expected_moves"])), "",
                  "| Field | Base | Development adapter |", "|---|---|---|"]
        for label, key in (("JSON parsed", "json_parsed"), ("Valid strategy label", "strategy_label_valid"),
                           ("Structured output valid", "structured_output_valid"), ("Model move", "model_move"),
                           ("Final move", "move"), ("Target concept", "target_concept"), ("Source IDs", "source_ids"),
                           ("Rule fallback", "fallback_used"), ("Final response", "response"), ("Parse error", "parse_error")):
            lines.append(f"| {label} | {cell(a[key])} | {cell(b[key])} |")
        lines.append(f"| Raw primary output | {cell(a['generation_calls'][0]['raw_outputs'][0])} | "
                     f"{cell(b['generation_calls'][0]['raw_outputs'][0])} |")
        lines.append("")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print(f"Comparison report -> {out / 'comparison.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="rag", choices=CONDITIONS)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid", "oracle"])
    ap.add_argument("--k", type=int, default=config.DEFAULT_K)
    ap.add_argument("--chunking", default="topic")
    ap.add_argument("--sample", type=Path, default=_common.DEFAULT_SAMPLE)
    ap.add_argument("--backend", default="hf", choices=["hf", "anthropic", "scripted"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--model", default=None, help="explicit local model path in offline mode")
    ap.add_argument("--adapter-path", default=config.LORA_ADAPTER_PATH, help="local LoRA directory")
    ap.add_argument("--policy-mode", choices=config.POLICY_MODES, default="rule")
    ap.add_argument("--evaluation-condition", choices=tuple(config.EVALUATION_CONDITIONS), default=None,
                    help="future 2x2 factors; fixes RAG on and overrides --condition")
    ap.add_argument("--limit", type=int, default=200, help="tutor turns are slower than QA; 200 is plenty")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--frozen-scenarios", type=Path, help="canonical evaluation JSONL; no retrieval/diagnosis calls")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--comparison-condition", choices=["base", "adapter"], help="run one frozen comparison condition")
    mode.add_argument("--comparison-report", type=Path, nargs=2, metavar=("BASE_JSONL", "ADAPTER_JSONL"))
    ap.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR / "inference/base_adapter_smoke")
    ap.add_argument("--preflight", action="store_true", help="frozen comparison file checks only; never load weights")
    args = ap.parse_args(argv)

    if args.comparison_report:
        comparison_report(*args.comparison_report, args.output_dir)
        return
    if args.frozen_scenarios or args.comparison_condition or args.preflight:
        if not args.frozen_scenarios or not args.comparison_condition:
            ap.error("frozen comparison requires --frozen-scenarios and --comparison-condition")
        report, scenarios = comparison_preflight(args)
        if args.preflight:
            print(json.dumps(report, indent=2))
        else:
            run_frozen_comparison(args, report, scenarios)
        return

    factors = config.EVALUATION_CONDITIONS.get(args.evaluation_condition)
    adapter = args.adapter_path
    if factors:
        args.condition = "rag"
        adapter = adapter if factors["use_adapter"] else None
        if factors["use_adapter"] and not adapter:
            ap.error("fine-tuned condition requires --adapter-path (local LoRA snapshot)")
    if adapter and args.backend != "hf":
        ap.error("LoRA adapters require --backend hf")
    if factors and factors["use_adapter"] and args.backend != "hf":
        ap.error("fine-tuned conditions require --backend hf")

    lessons, _ = load_tqa()
    chunks = build_chunks(lessons, args.chunking)
    qs = sorted(load_sample(args.sample)[: args.limit], key=lambda q: (q.lesson_id, q.qid))
    rng = random.Random(args.seed)
    items = [(q, rng.choice(q.distractors)) for q in qs]  # same wrong answers for every condition

    retriever = build_retriever(args.retriever, chunks) if args.condition != "no_retrieval" else None
    llm_kw = {"load_in_4bit": args.load_in_4bit, "batch_size": args.batch_size,
              "adapter_path": adapter} if args.backend == "hf" else {}
    if args.model:
        llm_kw["model" if args.backend == "anthropic" else "model_id"] = args.model
    tutor = Tutor(build_llm(args.backend, **llm_kw), retriever, args.k, args.condition,
                  policy_mode=args.policy_mode, use_profile=factors["use_profile"] if factors else None)
    # One synthetic student; questions are ordered by lesson so the profile builds up within a lesson.
    profile = StudentProfile("distractor_student") if tutor.use_profile else None
    turns = tutor.step_batch(items, profile)

    grounding = concept_grounding(turns, {q.qid: q for q in qs}, BM25Retriever(chunks))
    rows = [dict(t.to_dict(), concept_grounding=g, evaluation_condition=args.evaluation_condition,
                 model=tutor.llm.name) for t, g in zip(turns, grounding)]
    summary = {
        "condition": args.condition, "retriever": args.retriever if retriever else None, "k": args.k,
        "n": len(rows), "diagnosis_parsed": sum(bool(t.diagnosis) for t in turns) / len(turns),
        "concept_grounding@3": bootstrap_ci(grounding),
        "moves": dict(collections.Counter(t.move for t in turns)),
        "policy_mode": args.policy_mode, "evaluation_condition": args.evaluation_condition,
        "model": tutor.llm.name, "adapter_path": adapter, "use_profile": tutor.use_profile,
        "fallbacks": sum(t.fallback_used for t in turns),
    }
    tag = (args.evaluation_condition or args.condition) + (f"_{args.retriever}" if retriever else "")
    if args.policy_mode != "rule" or adapter:
        tag += "_" + args.policy_mode + ("_adapter" if adapter else "")
    _common.write_jsonl(rows, config.RESULTS_DIR / "tutor" / f"{tag}.jsonl")
    if profile:
        profile.save(config.RESULTS_DIR / "tutor" / f"{tag}_profile.json")
    _common.write_json(summary, config.RESULTS_DIR / "tutor" / f"{tag}_summary.json")


if __name__ == "__main__":
    main()
