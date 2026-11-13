"""Conservative converter for *local* MathDial JSONL, with quarantine reporting.

Observed local release shape (audited in the real-data stage): qid,
question, ground_truth, student_incorrect_solution, student_profile, conversation.
conversation is Teacher:/Student: text separated by |EOM|, with (action) on
teacher turns. Named students matching the static persona name are supported.
Consecutive/empty turns and unknown speakers are quarantined, never silently merged.
"""
from __future__ import annotations

import re
from collections import Counter

from .data import Question
from .pedagogy_data import ValidationError, digest, require, text, validate_record
from .prompts import MOVE_INSTRUCTIONS
from .tutor import FrozenScenario

# Only the broad telling -> explanation relation is unambiguous enough by label
# alone. The finer labels need review of the actual utterance and student context.
LABELS = {
    "telling": ("explanation", "Direct instruction maps to the project's explanation family; review response quality."),
    "probing": (None, "Could be diagnostic_question, socratic_question, or check_understanding."),
    "focus": (None, "Could be socratic_question or a hint; hint strength is unspecified."),
    "generic": (None, "Social/management language has no justified instructional strategy mapping."),
}


def map_strategy(label, override=None):
    original = label or "<missing>"
    normalized = original.strip().casefold()
    mapped, rationale = LABELS.get(normalized, (None, "Unknown label; manual annotation required."))
    status = "mapped" if mapped else "ambiguous"
    if override is not None:
        require(isinstance(override, dict) and override.get("move") in LABEL_MOVE_NAMES
                and text(override.get("rationale")), "mapping override needs valid move and rationale")
        mapped, rationale, status = override["move"], override["rationale"], "reviewed"
    return {"original": original, "mapped": mapped, "status": status, "rationale": rationale}


LABEL_MOVE_NAMES = set(MOVE_INSTRUCTIONS)


def parse_conversation(value, student_name=None):
    require(text(value), "conversation must be |EOM|-separated Teacher:/Student: text")
    pieces = value.split("|EOM|")
    if pieces and not pieces[-1].strip():
        pieces.pop()
    turns = []
    for i, piece in enumerate(pieces):
        speakers = "Teacher|Student" + ("|" + re.escape(student_name) if student_name else "")
        match = re.fullmatch(r"\s*(" + speakers + r"):\s*(.*?)\s*", piece, re.S)
        require(match is not None, f"unrecognized conversation turn {i}")
        role, content = match.groups()
        label = None
        if role == "Teacher":
            annotation = re.match(r"^\(([^)]+)\)\s*(.*)$", content, re.S)
            if annotation:
                label, content = annotation.groups()
        require(text(content), f"empty conversation turn {i}")
        role = "assistant" if role == "Teacher" else "user"
        require(not turns or turns[-1]["role"] != role, f"nonalternating conversation at turn {i}")
        turns.append({"role": role, "content": content, "label": label, "index": i})
    require(bool(turns), "empty conversation")
    return turns


def collect_mathdial_candidates(rows, *, split, license_info=None, dataset_revision=None,
                                schema_verified=False, synthetic=False):
    """All structurally valid teacher turns, including unresolved labels.

    Candidate envelopes are review artifacts, NOT canonical training examples.
    Whole malformed dialogues are excluded to avoid inventing/merging turns.
    """
    require(split in {"train", "validation", "test"}, "invalid split")
    candidates, excluded = [], []
    fields, missing, labels = Counter(), Counter(), Counter()
    lengths = []
    for row_index, raw in enumerate(rows):
        for key, value in raw.items():
            fields[f"{key}:{type(value).__name__}"] += 1
        absent = [k for k in ("qid", "question", "student_incorrect_solution", "conversation")
                  if k not in raw or raw[k] is None or raw[k] == ""]
        missing.update(absent)
        for key in ("ground_truth", "student_profile", "teacher_described_confusion"):
            if not raw.get(key):
                missing[key] += 1
        if absent:
            excluded.append({"row": row_index, "reason": "missing fields", "fields": absent})
            continue
        try:
            require(isinstance(raw["qid"], (str, int)) and not isinstance(raw["qid"], bool),
                    "qid must be a string or integer")
            require(text(raw["question"]) and text(raw["student_incorrect_solution"]),
                    "question/initial solution must be text")
            # A name is a speaker alias, never evidence of mastery.
            profile = raw.get("student_profile")
            name = profile.split()[0] if isinstance(profile, str) and profile.strip() else None
            turns = parse_conversation(raw["conversation"], name)
        except ValidationError as exc:
            excluded.append({"row": row_index, "reason": str(exc)})
            continue
        lengths.append(len(turns))
        qid = str(raw["qid"])
        dialogue_id = str(raw.get("dialogue_id") or digest(raw["conversation"])[:16])
        episode_id, concept = f"mathdial:{qid}:{dialogue_id}", f"mathdial:problem:{qid}"
        prefix = [] if turns[0]["role"] == "user" else [{
            "role": "user", "content": raw["student_incorrect_solution"], "index": -1}]
        for turn in turns:
            if turn["role"] == "assistant":
                example_id = f"{episode_id}:turn:{turn['index']}"
                labels[turn["label"] or "<missing>"] += 1
                current, history = prefix[-1], prefix[:-1]
                reference = raw.get("ground_truth")
                reference = str(reference) if reference is not None else None
                q = Question(f"mathdial:{qid}", concept, "MathDial problem", split, "open", raw["question"], {}, "")
                scenario = FrozenScenario(
                    example_id, q, "", diagnosis={},
                    history=[{k: h[k] for k in ("role", "content")} for h in history],
                    target_concept=concept, student_message=current["content"], reference_answer=reference,
                    objective="Support the student's reasoning about the supplied problem.")
                record = {
                    "schema_version": 1, "kind": "sft", "example_id": example_id,
                    "episode_id": episode_id, "family_id": concept, "counterfactual_id": None,
                    "split": split, "review_status": "fixture_only" if synthetic else "needs_review",
                    "profile_basis": "unknown", "scenario": scenario.to_dict(),
                    "timeline": {"target_turn": turn["index"], "observed_through": {
                        "student": current["index"], "history": [h["index"] for h in history],
                        "profile": None, "diagnosis": None, "objective": -1}},
                    "provenance": {
                        "dataset": "MathDial", "author": ("Project expected-schema test fixture" if synthetic else
                                                           "MathDial dataset contributors (eth-nlped)"),
                        "original_id": f"{qid}:{dialogue_id}", "original_problem_id": qid,
                        "original_dialogue_id": dialogue_id, "original_turn": turn["index"],
                        "original_scenario": raw.get("scenario"), "original_split": split,
                        "annotation_source": "Original teacher annotation; mapping requires project review",
                        "dataset_revision": dataset_revision, "license": license_info or {"name": None, "url": None},
                        "source_record_sha256": digest(raw), "synthetic": synthetic,
                        "schema_verified": schema_verified, "static_student_description": raw.get("student_profile"),
                        "concept_granularity": "problem", "retrieval_status": "not_available",
                        "excluded_input_fields": ["teacher_described_confusion", "self-correctness",
                                                  "self-typical-confusion", "self-typical-interactions"],
                    },
                }
                candidates.append({"example_id": example_id, "original_label": turn["label"] or "<missing>",
                                   "teacher_response": turn["content"], "record": record})
            prefix.append(turn)
    return candidates, {
        "source_rows": len(rows), "excluded": excluded, "missing_fields": dict(missing),
        "field_types": dict(fields), "original_labels": dict(labels),
        "dialogue_lengths": dict(sorted(Counter(lengths).items())),
        "source_content_sha256": digest(rows), "converter_version": 2,
        "schema_verified_against_real_data": schema_verified and not synthetic,
        "warnings": ["Only the locally inspected encoding is supported; malformed dialogues are excluded.",
                     "Static profiles and post-dialogue confusion/correctness metadata are excluded from model inputs.",
                     "All converted targets need response-level review before training; telling alone does not certify pedagogy."]}


def candidate_to_record(candidate, mapping, *, response=None, review=None):
    import copy
    record = copy.deepcopy(candidate["record"])
    record["target"] = {"move": mapping["mapped"], "target_concept": record["scenario"]["target_concept"],
                        "response": candidate["teacher_response"] if response is None else response, "source_ids": []}
    record["provenance"]["label_mapping"] = mapping
    if review is not None:
        record["provenance"]["manual_review"] = review
        record["review_status"] = "approved"
    validate_record(record)
    return record


def convert_mathdial(rows, *, split, license_info=None, dataset_revision=None,
                     schema_verified=False, synthetic=False, overrides=None):
    """Legacy conservative conversion; use review workflow for approved exports."""
    candidates, report = collect_mathdial_candidates(
        rows, split=split, license_info=license_info, dataset_revision=dataset_revision,
        schema_verified=schema_verified, synthetic=synthetic)
    overrides = overrides or {}
    output, excluded, seen_overrides, strategies = [], list(report["excluded"]), set(), Counter()
    for candidate in candidates:
        eid = candidate["example_id"]
        if eid in overrides:
            seen_overrides.add(eid)
        mapping = map_strategy(candidate["original_label"], overrides.get(eid))
        if mapping["mapped"] is None:
            excluded.append({"example_id": eid, "reason": "ambiguous/unmapped strategy", "mapping": mapping})
            continue
        try:
            output.append(candidate_to_record(candidate, mapping))
        except ValidationError as exc:
            excluded.append({"example_id": eid, "reason": str(exc)})
        else:
            strategies[mapping["mapped"]] += 1
    require(set(overrides) == seen_overrides, f"unused mapping override IDs: {sorted(set(overrides) - seen_overrides)}")
    report.update(converted_targets=len(output), excluded_count=len(excluded), excluded=excluded, strategies=dict(strategies))
    return output, report
