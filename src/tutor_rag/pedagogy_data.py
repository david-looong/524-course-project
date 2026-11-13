"""Local pedagogical record validation, grouping, and held-out scenario checks.

No model dependencies. Indices/provenance make temporal checks auditable; semantic
leakage hidden in mislabeled free text still requires source inspection.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import config, prompts
from .profile import StudentProfile
from .tutor import FrozenScenario, parse_pedagogical_output

SCHEMA_VERSION = 1
SPLITS = {"train", "validation", "test"}


class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def integer(value):
    return type(value) is int


def normalized(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                require(isinstance(row, dict), "record must be an object")
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValidationError(f"{path}:{line_number}: {exc}") from exc
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def _validate_profile(snapshot):
    if snapshot is None:
        return
    require(isinstance(snapshot, dict), "profile must be null or an object")
    expected = {"student_id", "concepts", "help_stats", "max_misconceptions", "objectives",
                "prerequisites", "interventions", "sequence", "schema_version"}
    require(set(snapshot) == expected, "canonical profile requires the complete schema-version-2 fields")
    require(text(snapshot.get("student_id")), "profile.student_id is required")
    require(snapshot.get("schema_version") == 2, "canonical profiles require schema_version=2")
    for key in ("concepts", "help_stats", "prerequisites"):
        require(isinstance(snapshot.get(key), dict), f"profile.{key} must be an object")
    require(isinstance(snapshot.get("objectives"), list) and all(text(x) for x in snapshot["objectives"]),
            "profile.objectives must be a list of text")
    for key in ("sequence", "max_misconceptions"):
        require(integer(snapshot.get(key)) and snapshot[key] >= 0, f"invalid profile.{key}")
    attempts = {}
    for cid, c in snapshot["concepts"].items():
        require(text(cid) and isinstance(c, dict) and text(c.get("name")), "invalid profile concept")
        for key in ("attempts", "correct", "assisted_attempts", "assisted_correct", "consecutive_misses"):
            require(integer(c.get(key)) and c[key] >= 0, f"invalid concept {cid}.{key}")
        require(c["correct"] <= c["attempts"] and c["assisted_correct"] <= c["assisted_attempts"],
                "profile correct counts exceed observations")
        require(isinstance(c.get("misconceptions"), list) and all(text(x) for x in c["misconceptions"]),
                "invalid misconceptions")
        for key in ("evidence", "misconception_evidence"):
            require(isinstance(c.get(key), list) and all(isinstance(x, dict) for x in c[key]),
                    f"invalid concept {key}")
        for event in c["evidence"]:
            require(text(event.get("attempt_id")) and type(event.get("correct")) is bool
                    and type(event.get("assisted")) is bool, "malformed mastery evidence")
            require(event["attempt_id"] not in attempts, "duplicate profile attempt ID")
            attempts[event["attempt_id"]] = event
        # Legacy counts may lack event-level evidence; do not fabricate missing events.
        require(sum(not e["assisted"] for e in c["evidence"]) <= c["attempts"]
                and sum(e["assisted"] for e in c["evidence"]) <= c["assisted_attempts"],
                "profile evidence exceeds counters")
        require(sum(e["correct"] for e in c["evidence"] if not e["assisted"]) <= c["correct"]
                and sum(e["correct"] for e in c["evidence"] if e["assisted"]) <= c["assisted_correct"],
                "profile correctness evidence exceeds counters")
    for cid, prereqs in snapshot["prerequisites"].items():
        require(text(cid) and isinstance(prereqs, list) and all(text(p) for p in prereqs),
                "invalid prerequisite mapping")
    for h in snapshot["help_stats"].values():
        require(isinstance(h, dict) and integer(h.get("used")) and integer(h.get("succeeded"))
                and 0 <= h["succeeded"] <= h["used"], "invalid help outcome counters")
    require(isinstance(snapshot.get("interventions"), list), "invalid interventions")
    ids = set()
    for intervention in snapshot["interventions"]:
        require(isinstance(intervention, dict) and text(intervention.get("intervention_id")),
                "invalid intervention")
        require(intervention["intervention_id"] not in ids, "duplicate intervention ID")
        ids.add(intervention["intervention_id"])
        require(intervention.get("move") in prompts.MOVE_INSTRUCTIONS, "invalid intervention strategy")
        require(text(intervention.get("concept_id")) and integer(intervention.get("help_level"))
                and -1 <= intervention["help_level"] <= 3 and isinstance(intervention.get("outcomes"), list),
                "malformed assistance history")
        for outcome in intervention["outcomes"]:
            require(isinstance(outcome, dict) and text(outcome.get("attempt_id"))
                    and type(outcome.get("correct")) is bool, "invalid intervention outcome")
            attempt = attempts.get(outcome["attempt_id"])
            require(attempt is not None and attempt["assisted"] and
                    attempt.get("intervention_id") == intervention["intervention_id"] and
                    attempt["correct"] == outcome["correct"], "outcome has no matching observed assisted attempt")
    try:
        StudentProfile.from_dict(snapshot)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValidationError(f"malformed student profile: {exc}") from exc


def validate_profile(snapshot):
    try:
        return _validate_profile(snapshot)
    except ValidationError:
        raise
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"malformed student profile: {exc}") from exc


def _check_temporal(value, cutoff):
    """Check stamped observations recursively; reject known future-outcome containers."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(key not in {"future_turns", "future_outcomes", "final_outcome", "final_correctness",
                                "self-correctness", "self_correctness"}, f"future/outcome field in input: {key}")
            if key in {"observed_turn", "turn_index"}:
                require(integer(item) and -1 <= item <= cutoff, f"future observation: {key}")
            _check_temporal(item, cutoff)
    elif isinstance(value, list):
        for item in value:
            _check_temporal(item, cutoff)


def _validate_record(record):
    require(isinstance(record, dict), "record must be an object")
    require(record.get("schema_version") == SCHEMA_VERSION, "unsupported record schema_version")
    require(record.get("kind") in {"sft", "evaluation"}, "kind must be sft or evaluation")
    for key in ("example_id", "episode_id", "family_id"):
        require(text(record.get(key)), f"missing {key}")
    require(record.get("counterfactual_id") is None or text(record["counterfactual_id"]), "invalid counterfactual_id")
    require(record.get("split") in SPLITS, "split must be train, validation, or test")
    require(record.get("review_status") in {"approved", "needs_review", "fixture_only"}, "invalid review_status")
    require(record.get("profile_basis") in {"unknown", "recorded_evidence", "synthetic_evidence"},
            "profile_basis must explicitly describe student state")
    provenance = record.get("provenance")
    require(isinstance(provenance, dict), "missing provenance")
    for key in ("dataset", "author", "original_id", "annotation_source", "original_split"):
        require(text(provenance.get(key)), f"missing provenance.{key}")
    for key in ("synthetic", "schema_verified"):
        require(type(provenance.get(key)) is bool, f"missing provenance.{key}")
    require("dataset_revision" in provenance and (provenance["dataset_revision"] is None
            or text(provenance["dataset_revision"])), "invalid dataset_revision")
    license_info = provenance.get("license")
    require(isinstance(license_info, dict) and set(license_info) == {"name", "url"}, "license requires name/url (nullable)")
    require(license_info["name"] is None or text(license_info["name"]), "invalid license name")
    require(license_info["url"] is None or (text(license_info["url"])
            and license_info["url"].startswith("https://")), "invalid license URL")
    scenario_data = record.get("scenario")
    require(isinstance(scenario_data, dict), "missing scenario")
    required_inputs = {"scenario_id", "question", "student_letter", "student_message", "objective",
                       "reference_answer", "known_correct", "hits", "diagnosis", "history",
                       "profile_snapshot", "target_concept", "profile_timing"}
    require(required_inputs.issubset(scenario_data), f"missing scenario fields: {sorted(required_inputs - set(scenario_data))}")
    validate_profile(scenario_data.get("profile_snapshot"))
    require((scenario_data.get("profile_snapshot") is None) == (record["profile_basis"] == "unknown"),
            "unknown student state must use a null profile")
    if record["profile_basis"] == "synthetic_evidence":
        require(provenance["synthetic"], "synthetic profile evidence requires synthetic provenance")
    try:
        scenario = FrozenScenario.from_dict(scenario_data)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ValidationError(f"malformed scenario: {exc}") from exc
    require(scenario.scenario_id == record["example_id"], "scenario_id must equal example_id")
    require(text(scenario.question.qid) and text(scenario.question.lesson_id) and text(scenario.question.stem),
            "question needs qid, lesson_id, and stem")
    require(scenario.question.kind in {"open", "mc", "tf"}, "invalid question kind")
    if scenario.question.kind != "open":
        require(scenario.question.answer in scenario.question.choices and all(text(v) for v in scenario.question.choices.values()),
                "invalid question choices/answer")
    require(text(scenario.target_concept) and text(scenario.objective), "target concept and current objective are required")
    require(scenario.known_correct is None or type(scenario.known_correct) is bool, "known_correct must be bool or null")
    require(isinstance(scenario.diagnosis, dict) and all(isinstance(v, str) for v in scenario.diagnosis.values()),
            "diagnosis must contain text evidence or be {}")
    require(isinstance(scenario.reference_answer, str) or scenario.reference_answer is None, "invalid reference_answer")
    require(not scenario.raw_diagnosis, "store reviewed diagnosis fields only; raw_diagnosis must be empty in datasets")
    # A final current-student message is added by the shared renderer.
    require([m["role"] for m in scenario.history] == ["user", "assistant"] * (len(scenario.history) // 2),
            "history must alternate user/assistant and end before the current student message")
    require(all(text(m["content"]) for m in scenario.history), "empty history content")
    source_ids = []
    for h in scenario.hits:
        require(text(h.chunk.chunk_id) and text(h.chunk.lesson_id) and text(h.chunk.text), "malformed source passage")
        require(type(h.score) in (int, float) and math.isfinite(h.score), "invalid source score")
        source_ids.append(h.chunk.chunk_id)
    require(len(source_ids) == len(set(source_ids)), "duplicate source ID")
    timeline = record.get("timeline")
    require(isinstance(timeline, dict) and integer(timeline.get("target_turn")) and timeline["target_turn"] >= 0,
            "timeline.target_turn is required")
    observed = timeline.get("observed_through")
    require(isinstance(observed, dict) and set(observed) == {"student", "history", "profile", "diagnosis", "objective"},
            "timeline requires observed_through for each input component")
    cutoff = timeline["target_turn"] - 1
    require(integer(observed["student"]) and -1 <= observed["student"] <= cutoff, "future current student turn")
    history_turns = observed["history"]
    require(isinstance(history_turns, list) and len(history_turns) == len(scenario.history)
            and all(integer(i) and -1 <= i < observed["student"] for i in history_turns)
            and history_turns == sorted(set(history_turns)), "future/unordered history turn indices")
    for name in ("profile", "diagnosis", "objective"):
        stamp = observed[name]
        present = bool(getattr(scenario, "profile_snapshot" if name == "profile" else name))
        require((not present and stamp is None) or (present and integer(stamp) and -1 <= stamp <= cutoff),
                f"missing or future {name} observation boundary")
    _check_temporal(scenario_data, cutoff)
    if scenario.profile_snapshot is not None:
        _check_temporal(scenario.profile_snapshot, observed["profile"])
    if scenario.diagnosis:
        _check_temporal(scenario.diagnosis, observed["diagnosis"])
    concepts, sources = prompts.pedagogy_ids(scenario, True)
    if record["kind"] == "sft":
        require(isinstance(record.get("target"), dict) and set(record["target"]) == {
            "move", "target_concept", "response", "source_ids"}, "target requires exactly the four pedagogical output fields")
        try:
            parse_pedagogical_output(json.dumps(record.get("target")), concepts, sources)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"invalid target: {exc}") from exc
        mapping = provenance.get("label_mapping")
        require(isinstance(mapping, dict) and mapping.get("mapped") == record["target"]["move"]
                and mapping.get("status") in {"mapped", "reviewed"} and text(mapping.get("rationale"))
                and text(mapping.get("original")), "missing/invalid strategy label mapping")
        response = normalized(record["target"]["response"])
        prompt = normalized(json.dumps(prompts.build_pedagogy_messages(scenario), ensure_ascii=False))
        require(len(response) < 16 or response not in prompt, "target response already present in input")
    else:
        require(record["split"] != "train" and "target" not in record, "evaluation scenarios cannot be training targets")
        require({"acceptable_moves", "rationale", "reference_response"}.issubset(record),
                "evaluation annotations must be explicit (empty actions/null rationale/response allowed)")
        actions = record.get("acceptable_moves")
        require(isinstance(actions, list) and len(actions) == len(set(actions))
                and all(isinstance(a, str) and a in prompts.MOVE_INSTRUCTIONS for a in actions),
                "invalid acceptable_moves (use [] when unannotated)")
        require(record.get("rationale") is None or text(record["rationale"]), "invalid evaluation rationale")
        require(record.get("reference_response") is None or text(record["reference_response"]), "invalid reference_response")
    return scenario


def validate_record(record):
    """Normalize malformed shapes to one actionable validation exception."""
    try:
        return _validate_record(record)
    except ValidationError:
        raise
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"malformed record shape: {exc}") from exc


def group_keys(record):
    p, s = record["provenance"], record["scenario"]
    keys = [("episode", record["episode_id"]), ("family", record["family_id"]),
            ("original", p["dataset"], p["original_id"]),
            ("question", normalized(s["question"]["stem"]))]
    if record.get("counterfactual_id"):
        keys.append(("counterfactual", record["counterfactual_id"]))
    keys += [("source_lesson", h["chunk"]["lesson_id"]) for h in s["hits"]]
    return keys


def validate_dataset(records, held_out=()):
    records, held_out = list(records), list(held_out)
    require(all(r.get("split") in {"validation", "test"} for r in held_out),
            "held_out records must have validation/test assignments")
    all_rows = records + held_out
    require(bool(all_rows), "dataset is empty")
    ids, signatures, memberships, source_registry = set(), set(), defaultdict(set), {}
    for row in all_rows:
        validate_record(row)
        require(row["example_id"] not in ids, f"duplicate example_id: {row['example_id']}")
        ids.add(row["example_id"])
        content = copy.deepcopy(row["scenario"])
        content.pop("scenario_id", None)
        signature = digest([content, row.get("target"), row.get("acceptable_moves")])
        require(signature not in signatures, f"duplicate example content: {row['example_id']}")
        signatures.add(signature)
        for key in group_keys(row):
            memberships[key].add(row["split"])
        for hit in row["scenario"]["hits"]:
            cid = hit["chunk"]["chunk_id"]
            fingerprint = digest(hit["chunk"])
            require(cid not in source_registry or source_registry[cid] == fingerprint,
                    f"inconsistent content for source ID: {cid}")
            source_registry[cid] = fingerprint
    for key, splits in memberships.items():
        require(len(splits) == 1, f"group overlap across splits: {key}: {sorted(splits)}")
    held_responses = {normalized(r.get("target", {}).get("response") or r.get("reference_response") or "")
                      for r in all_rows if r["split"] != "train"}
    held_responses.discard("")
    protected = set()
    test_path = config.SAMPLES_DIR / "test_500.json"
    if test_path.is_file():
        protected = {q["qid"] for q in json.loads(test_path.read_text())}
    for row in all_rows:
        if row["split"] != "train":
            continue
        p, q = row["provenance"], row["scenario"]["question"]
        require(q["qid"] not in protected and p["original_id"] not in protected,
                "existing TQA test question cannot be used for training")
        require(not (p["dataset"].casefold() == "tqa" and
                     (p["original_split"] in {"test", "val", "validation"} or q["split"] in {"test", "val", "validation"})),
                "held-out TQA source cannot be used for training")
        require(normalized(row.get("target", {}).get("response", "")) not in held_responses,
                "held-out target response reused in training")
        prompt = normalized(json.dumps(prompts.build_pedagogy_messages(FrozenScenario.from_dict(row["scenario"]))))
        for response in held_responses:
            require(len(response) < 16 or response not in prompt, "held-out response found in training input")
    return dataset_report(all_rows)


def assign_grouped_splits(records, *, seed=config.SEED, ratios=(0.8, 0.1, 0.1)):
    """Stable hash assignment of connected families, never individual dialogue turns.

    Explicit repartitioning only; original_split provenance remains unchanged.
    """
    require(len(ratios) == 3 and all(x >= 0 for x in ratios) and abs(sum(ratios) - 1) < 1e-9,
            "ratios must be three nonnegative values summing to 1")
    rows = copy.deepcopy(records)
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    owners = {}
    for i, row in enumerate(rows):
        validate_record(row)
        require(row["kind"] == "sft", "do not repartition evaluation scenarios")
        require(row["provenance"]["original_split"] not in {"val", "validation", "test"},
                "do not repartition original held-out data; split only a candidate training pool")
        for key in group_keys(row):
            if key in owners:
                parents[find(i)] = find(owners[key])
            owners[key] = i
    families = defaultdict(list)
    for i in range(len(rows)):
        families[find(i)].append(i)
    for indices in families.values():
        identity = sorted({key for i in indices for key in group_keys(rows[i])})
        fraction = int(digest([seed, identity])[:16], 16) / 2**64
        split = "train" if fraction < ratios[0] else ("validation" if fraction < sum(ratios[:2]) else "test")
        for i in indices:
            rows[i]["split"] = split
    validate_dataset(rows)
    return rows


def dataset_report(records):
    return {
        "schema_version": SCHEMA_VERSION, "n": len(records),
        "splits": dict(Counter(r["split"] for r in records)),
        "strategies": dict(Counter(r["target"]["move"] for r in records if r["kind"] == "sft")),
        "unknown_profiles": sum(r["profile_basis"] == "unknown" for r in records),
        "synthetic": sum(r["provenance"]["synthetic"] for r in records),
        "unverified_schema": sum(not r["provenance"]["schema_verified"] for r in records),
        "unknown_license": sum(r["provenance"]["license"]["name"] is None for r in records),
        "unreviewed": sum(r["review_status"] != "approved" for r in records),
        "content_sha256": digest(records),
    }
