"""Auditable local MathDial preparation: proposals != human approvals.

No annotation model, network, training, or automatic approval. Publisher test data
is immutable held-out source material; overlapping training families are quarantined.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import prompts
from .mathdial import candidate_to_record, collect_mathdial_candidates
from .pedagogy_data import (ValidationError, digest, normalized, read_jsonl, require,
                            text, validate_dataset, validate_record, write_jsonl)
from .sft_format import (format_example, load_local_tokenizer, pad_tokenized_batch,
                         tokenize_assistant_target)
from .tutor import FrozenScenario


REVIEW_FIELDS = ["example_id", "candidate_sha256", "assigned_split", "original_label", "proposed_move",
                 "proposal_rationale", "quality_flags", "question", "current_student_message", "recent_turns",
                 "teacher_response", "reference_answer", "decision", "chosen_move", "reviewer", "rationale", "quality_approved",
                 "response_override"]


def summary(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "min": None, "median": None, "p95": None, "max": None}
    return {"n": len(values), "min": values[0], "median": values[len(values) // 2],
            "p95": values[min(int(len(values) * .95), len(values) - 1)], "max": values[-1]}


def propose_strategy(candidate):
    """Transparent contextual heuristics, never verified pedagogical labels."""
    label, response = candidate["original_label"], candidate["teacher_response"]
    low = response.casefold()
    first = candidate["record"]["timeline"]["target_turn"] <= 1
    flags = []
    if len(response.split()) > 120:
        flags.append("exceeds_inference_word_budget")
    if re.search(r"\b[A-Z]{5,}\b", response):
        flags.append("tone_review_capitals")
    if len(response.split()) < 4:
        flags.append("very_short")
    if re.search(r"talk.*through|walk.*through|how did you|your (?:thinking|approach|solution)", low) and first:
        move, reason = "diagnostic_question", "Initial request for the student's approach, even if originally labeled generic."
    elif label == "telling" and "?" not in response and len(response.split()) >= 6:
        move, reason = "explanation", "Declarative instructional content; review accuracy, tone, answer disclosure and completeness."
        flags.append("check_explanation_ends_with_comprehension_check")
    elif "?" in response and re.search(r"\b(why|what if|suppose|how would|if you)\b", low):
        move, reason = "socratic_question", "Question frames a reasoning step or analogy; diagnostic intent remains a human judgment."
    elif label in {"focus", "telling"} and "?" not in response and re.search(r"\b(remember|consider|look at|check|think about)\b", low):
        move, reason = "hint_1", "Brief attention-directing cue; a reviewer must assess hint strength and answer revelation."
    else:
        move, reason = None, "Label/utterance alone does not resolve diagnostic vs guiding vs hint vs social action."
    if label == "telling" and "?" in response:
        flags.append("telling_is_question_not_necessarily_explanation")
    if move is None:
        flags.append("ambiguous_or_no_matching_action")
    return {"move": move, "rationale": reason, "status": "automatic_proposal_only", "quality_flags": flags}


def raw_audit(rows):
    labels, speakers, lengths, turns, missing = Counter(), Counter(), [], 0, Counter()
    for row in rows:
        value = row.get("conversation", "")
        pieces = [s for s in value.split("|EOM|") if s.strip()] if isinstance(value, str) else []
        lengths.append(len(pieces))
        for key, value in row.items():
            if value is None or value == "":
                missing[key] += 1
        for piece in pieces:
            speaker, sep, body = piece.partition(":")
            speakers[speaker.strip() if sep else "<unparsed>"] += 1
            if speaker.strip() == "Teacher":
                turns += 1
                match = re.match(r"\s*\(([^)]+)\)", body)
                labels[match[1] if match else "<missing>"] += 1
    return {"dialogues": len(rows), "tutor_turns": turns, "original_labels": dict(labels),
            "speakers": dict(speakers), "dialogue_turn_lengths": summary(lengths),
            "missing_or_null_values": dict(missing),
            "duplicate_conversations": len(rows) - len({digest(r.get("conversation")) for r in rows}),
            "unique_problem_ids": len({str(r.get("qid")) for r in rows}),
            "end_of_dialogue_correctness_metadata": dict(Counter(str(r.get("self-correctness")) for r in rows))}


def raw_teacher_responses(rows):
    """Reserve test responses even when their containing dialogue is malformed."""
    responses = set()
    for row in rows:
        value = row.get("conversation")
        if not isinstance(value, str):
            continue
        for piece in value.split("|EOM|"):
            match = re.match(r"\s*Teacher:\s*(?:\([^)]+\)\s*)?(.*)", piece, re.S)
            if match and match[1].strip():
                responses.add(normalized(match[1]))
    return responses


def near_question_pairs(left, right=None, threshold=.9):
    """Deterministic exact word-4-shingle Jaccard screen; not semantic matching."""
    def shingles(value):
        words = normalized(value).split()
        return {tuple(words[i:i + 4]) for i in range(len(words) - 3)} if len(words) >= 4 else {tuple(words)}
    left = sorted(set(left))
    right = left if right is None else sorted(set(right))
    bags = [shingles(t) for t in right]
    index = defaultdict(set)
    for i, bag in enumerate(bags):
        for item in bag:
            index[item].add(i)
    matches = []
    within = left == right
    for i, value in enumerate(left):
        a = shingles(value)
        possible = set().union(*(index.get(item, set()) for item in a)) if a else set()
        for j in sorted(possible):
            if within and j <= i or value == right[j]:
                continue
            b = bags[j]
            if min(len(a), len(b)) / max(len(a), len(b), 1) < threshold:
                continue
            score = len(a & b) / max(len(a | b), 1)
            if score >= threshold:
                matches.append({"left": value, "right": right[j], "jaccard": score})
    return matches


def partition_sources(train_rows, test_rows, *, seed=524, validation_fraction=.1):
    """Group repeated qids/questions and near-duplicate problems before assignment."""
    require(0 < validation_fraction < 1, "validation_fraction must be between 0 and 1")
    tq, eq = defaultdict(set), defaultdict(set)
    for rows, table in ((train_rows, tq), (test_rows, eq)):
        for row in rows:
            if text(row.get("question")) and isinstance(row.get("qid"), (str, int)) and not isinstance(row["qid"], bool):
                table[normalized(row["question"])].add(str(row["qid"]))
    parents = {qid: qid for ids in tq.values() for qid in ids}
    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    def union(ids):
        ids = sorted(ids)
        for qid in ids[1:]:
            parents[find(qid)] = find(ids[0])
    for ids in tq.values():
        union(ids)
    internal = near_question_pairs(tq)
    for pair in internal:
        union(tq[pair["left"]] | tq[pair["right"]])
    blocked = defaultdict(set)
    test_ids = {str(r["qid"]) for r in test_rows}
    for qid in parents.keys() & test_ids:
        blocked[qid].add("publisher_test_problem_id_overlap")
    for question in tq.keys() & eq.keys():
        for qid in tq[question]:
            blocked[qid].add("publisher_test_exact_question_overlap")
    cross = near_question_pairs(tq, eq)
    for pair in cross:
        for qid in tq[pair["left"]]:
            blocked[qid].add("publisher_test_near_question_overlap")
    groups = defaultdict(list)
    for qid in parents:
        groups[find(qid)].append(qid)
    assignment = {}
    for group in groups.values():
        reasons = sorted({reason for qid in group for reason in blocked[qid]})
        fraction = int(digest([seed, sorted(group)])[:16], 16) / 2**64
        split = "validation" if fraction < validation_fraction else "train"
        for qid in group:
            assignment[qid] = {"split": None if reasons else split, "reasons": reasons}
    return assignment, {"original_test_preserved": True, "seed": seed,
        "validation_fraction": validation_fraction, "test_problem_id_overlap": sorted(parents.keys() & test_ids),
        "exact_question_overlap": sorted(tq.keys() & eq.keys()), "cross_split_near_questions": cross,
        "within_train_near_questions": internal,
        "near_duplicate_method": "exact Jaccard >= 0.9 on normalized word 4-shingles; semantic paraphrases not certified",
        "quarantined_training_problem_families": sum(v["split"] is None for v in assignment.values()),
        "assigned_problem_families": dict(Counter(v["split"] or "quarantine" for v in assignment.values()))}


def candidate_hash(candidate):
    """Bind a decision to source content, not mutable license/split/proposal metadata."""
    return digest([candidate["example_id"], candidate["original_label"], candidate["teacher_response"],
                   candidate["record"]["scenario"], candidate["record"]["provenance"]["source_record_sha256"]])


def review_row(candidate):
    scenario, proposal = candidate["record"]["scenario"], candidate["proposal"]
    return {"example_id": candidate["example_id"], "candidate_sha256": candidate["candidate_sha256"],
            "assigned_split": candidate["assigned_split"] or "quarantine", "original_label": candidate["original_label"],
            "proposed_move": proposal["move"] or "", "proposal_rationale": proposal["rationale"],
            "quality_flags": ";".join(proposal["quality_flags"]), "question": scenario["question"]["stem"],
            "current_student_message": scenario["student_message"],
            "recent_turns": json.dumps(scenario["history"], ensure_ascii=False),
            "teacher_response": candidate["teacher_response"], "reference_answer": scenario["reference_answer"] or "Unknown",
            "decision": "", "chosen_move": "",
            "reviewer": "", "rationale": "", "quality_approved": "", "response_override": ""}


def select_queue(candidates, per_label=12, seed=524):
    """Round-robin ambiguity/context-length strata within each original category."""
    require(per_label > 0, "per_label must be positive")
    buckets = defaultdict(lambda: defaultdict(list))
    for c in candidates:
        if c["block_reasons"]:
            continue
        n = len(c["record"]["scenario"]["history"])
        stratum = (c["proposal"]["move"] is None, "short" if n < 4 else "medium" if n < 12 else "long")
        buckets[c["original_label"]][stratum].append(c)
    selected = []
    for label in sorted(buckets):
        strata = {k: sorted(v, key=lambda c: digest([seed, c["example_id"]])) for k, v in buckets[label].items()}
        chosen = []
        while len(chosen) < per_label and any(strata.values()):
            for key in sorted(strata):
                if strata[key] and len(chosen) < per_label:
                    chosen.append(strata[key].pop(0))
        selected += chosen
    return selected


def import_reviews(candidates, queue_path):
    """Validate human edits against immutable source context and stable hashes."""
    registry = {c["example_id"]: c for c in candidates}
    reviews = {}
    with Path(queue_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not row.get("decision", "").strip():
                continue
            eid = row["example_id"]
            require(eid in registry and eid not in reviews, "unknown or duplicate review example ID")
            candidate = registry[eid]
            require(candidate["candidate_sha256"] == candidate_hash(candidate), "candidate source hash changed")
            expected = review_row(candidate)
            for field in REVIEW_FIELDS[:-6]:
                require(row.get(field) == str(expected[field]), f"source review column changed for {eid}: {field}")
            decision = row["decision"].strip().casefold()
            require(decision in {"approve", "reject", "needs_review"}, "invalid review decision")
            require(text(row.get("reviewer")) and text(row.get("rationale")), "reviewer and rationale required")
            require(not candidate["block_reasons"], "cannot approve or relabel a leakage-quarantined source")
            if decision == "approve":
                require(row.get("chosen_move") in prompts.MOVE_INSTRUCTIONS, "approval requires a valid chosen_move")
                require(row.get("quality_approved", "").strip().casefold() == "yes",
                        "approval requires quality_approved=yes (accuracy/tone/context/strategy reviewed)")
            reviews[eid] = {"decision": decision, "candidate_sha256": candidate["candidate_sha256"],
                            "chosen_move": row.get("chosen_move") or None, "reviewer": row["reviewer"].strip(),
                            "rationale": row["rationale"].strip(), "quality_approved": decision == "approve",
                            "response_override": row.get("response_override") or None}
    return reviews


def _approved_record(candidate, review):
    if review is None or review["decision"] != "approve":
        return None
    require(review.get("candidate_sha256") == candidate["candidate_sha256"], "stale review: candidate hash changed")
    require(text(review.get("reviewer")) and text(review.get("rationale")) and review.get("quality_approved") is True,
            "review approval requires reviewer, rationale and quality confirmation")
    mapping = {"original": candidate["original_label"], "mapped": review["chosen_move"],
               "status": "reviewed", "rationale": review["rationale"]}
    return candidate_to_record(candidate, mapping, response=review.get("response_override"), review=review)


def export_approved(candidates, heldout_candidates, reviews, *, history_heldout=(), heldout_responses=()):
    """No default automatic proposals, unknown licenses, fixtures, or test targets."""
    registry = {c["example_id"]: c for c in candidates}
    require(set(reviews).issubset(registry), "reviews reference unknown candidates")
    eligible, quarantine = [], []
    held_text = {normalized(c["teacher_response"]) for c in heldout_candidates} | set(heldout_responses)
    for c in candidates:
        require(c["candidate_sha256"] == candidate_hash(c), "candidate source hash changed")
        reasons = list(c["block_reasons"])
        review = reviews.get(c["example_id"])
        if review and review.get("candidate_sha256") != c["candidate_sha256"]:
            raise ValidationError("stale review: regenerate queue for changed source/configuration")
        if review is None or review.get("decision") != "approve":
            reasons.append("manual_review_not_approved")
        p = c["record"]["provenance"]
        if p["license"]["name"] is None:
            reasons.append("license_unconfirmed")
        if p["synthetic"] or not p["schema_verified"]:
            reasons.append("synthetic_or_unverified_schema")
        record = None
        if not reasons:
            try:
                record = _approved_record(c, review)
                require(record["provenance"]["original_split"] == "train" and record["split"] in {"train", "validation"},
                        "publisher test data cannot enter SFT exports")
                require(normalized(record["target"]["response"]) not in held_text, "publisher held-out response collision")
                prompt = normalized(json.dumps(prompts.build_pedagogy_messages(FrozenScenario.from_dict(record["scenario"]))))
                require(not any(len(r) >= 16 and r in prompt for r in held_text), "publisher held-out response appears in prompt")
            except ValidationError as exc:
                reasons.append(str(exc))
        if reasons:
            quarantine.append({"example_id": c["example_id"], "reasons": sorted(set(reasons))})
        else:
            eligible.append(record)
    # Check internal validation and future history annotations as well as source split assignment.
    if eligible:
        validate_dataset(eligible, history_heldout)
    return eligible, quarantine


def verify_representative_masks(candidates, tokenizer_dir, fixture_records=(), max_length=2048):
    if tokenizer_dir is None:
        return {"status": "blocked", "reason": "No local tokenizer directory supplied", "verified_examples": 0}
    try:
        tok = load_local_tokenizer(tokenizer_dir)
    except (ImportError, OSError, ValueError) as exc:
        return {"status": "blocked", "reason": str(exc), "verified_examples": 0, "real_tokenizer_verified": False}
    available = [c for c in candidates if c["proposal"]["move"] is not None]
    available.sort(key=lambda c: len(json.dumps(c["record"]["scenario"])))
    chosen = available[:4] + available[-4:]
    records = []
    for c in chosen:
        mapping = {"original": c["original_label"], "mapped": c["proposal"]["move"],
                   "status": "mapped", "rationale": c["proposal"]["rationale"]}
        try:
            records.append(candidate_to_record(c, mapping))
        except ValidationError:
            pass
    records += list(fixture_records)
    sizes, overlength, failures, masks = [], [], [], []
    for r in records:
        try:
            f = format_example(r, allow_fixtures=True, allow_unreviewed=True)
            tokens = tokenize_assistant_target(f, tok)
            sizes.append(len(tokens["input_ids"]))
            if len(tokens["input_ids"]) > max_length:
                overlength.append(r["example_id"])
                try:
                    tokenize_assistant_target(f, tok, max_length=max_length)
                except ValidationError:
                    pass
                else:
                    raise ValidationError("overlength target was not rejected")
            else:
                masks.append(tokens)
        except (ValueError, TypeError) as exc:
            failures.append({"example_id": r["example_id"], "reason": str(exc)})
    if masks:
        for side in ("left", "right"):
            pad_tokenized_batch(masks, pad_token_id=tok.pad_token_id, padding_side=side, max_length=max_length)
    return {"status": "passed" if not failures and sizes else "failed", "real_tokenizer_verified": not failures and bool(sizes),
            "verified_examples": len(sizes), "token_lengths": summary(sizes), "overlength_rejected": overlength,
            "failures": failures, "padding_sides_checked": ["left", "right"] if masks else [],
            "thinking": False, "max_length": max_length}


def verify_export_masks(records, tokenizer_dir, max_length=2048):
    """Withhold default training exports until every exported span is verified."""
    if not records:
        return [], {"status": "no_approved_examples", "verified_examples": 0, "failures": []}
    try:
        require(tokenizer_dir is not None, "local tokenizer directory required")
        tok = load_local_tokenizer(tokenizer_dir)
    except (ValueError, OSError, ImportError) as exc:
        return [], {"status": "blocked", "verified_examples": 0, "reason": str(exc),
                    "failures": [{"example_id": r["example_id"], "reason": "export_mask_verification_blocked"} for r in records]}
    valid, failures, lengths = [], [], []
    for record in records:
        try:
            tokens = tokenize_assistant_target(format_example(record), tok, max_length=max_length)
            # Exercise both batch padding paths; no model tensors or trainer involved.
            for side in ("left", "right"):
                pad_tokenized_batch([tokens], pad_token_id=tok.pad_token_id, padding_side=side, max_length=max_length)
        except (ValueError, TypeError) as exc:
            failures.append({"example_id": record["example_id"], "reason": str(exc)})
        else:
            valid.append(record)
            lengths.append(len(tokens["input_ids"]))
    return valid, {"status": "passed" if not failures else "failed", "verified_examples": len(valid),
                   "token_lengths": summary(lengths), "failures": failures, "max_length": max_length}


def prepare_local_data(train_path, test_path, output_dir, *, reviews=None, license_info=None,
                       tokenizer_dir=None, seed=524, per_label=12, history_heldout=(), fixture_records=()):
    """Materialize audit/review/empty-or-approved exports without touching raw files."""
    train_path, test_path, out = Path(train_path), Path(test_path), Path(output_dir)
    require(not out.exists(), "output directory already exists; choose a new run directory to preserve review edits")
    train, test = read_jsonl(train_path), read_jsonl(test_path)
    hashes = {"train": hashlib.sha256(train_path.read_bytes()).hexdigest(),
              "test": hashlib.sha256(test_path.read_bytes()).hexdigest()}
    assignment, leakage = partition_sources(train, test, seed=seed)
    pools, reports = {}, {}
    for split, rows in (("train", train), ("test", test)):
        pools[split], reports[split] = collect_mathdial_candidates(
            rows, split=split, schema_verified=True, dataset_revision="local-sha256:" + hashes[split], license_info=license_info)
    held_responses = raw_teacher_responses(test)
    seen = set()
    for c in pools["train"]:
        qid = c["record"]["provenance"]["original_problem_id"]
        plan = assignment[qid]
        c["assigned_split"], c["block_reasons"] = plan["split"], list(plan["reasons"])
        if plan["split"]:
            c["record"]["split"] = plan["split"]
        if normalized(c["teacher_response"]) in held_responses:
            c["block_reasons"].append("publisher_test_exact_response_collision")
        signature = digest([c["record"]["scenario"]["question"]["stem"], c["record"]["scenario"]["student_message"],
                            c["record"]["scenario"]["history"], normalized(c["teacher_response"])])
        if signature in seen:
            c["block_reasons"].append("duplicate_training_turn")
        seen.add(signature)
        c["proposal"] = propose_strategy(c)
        c["candidate_sha256"] = candidate_hash(c)
    leakage["reserved_raw_test_response_texts"] = len(held_responses)
    reviewed, quarantine = export_approved(pools["train"], pools["test"], reviews or {},
                                            history_heldout=history_heldout, heldout_responses=held_responses)
    eligible, export_masks = verify_export_masks(reviewed, tokenizer_dir)
    quarantine += [{"example_id": e["example_id"], "reasons": [e["reason"]]} for e in export_masks["failures"]]
    queue = select_queue(pools["train"], per_label=per_label, seed=seed)
    masks = verify_representative_masks(pools["train"], tokenizer_dir, fixture_records)
    audit = {"source_files": {"train": str(train_path.resolve()), "test": str(test_path.resolve())},
             "source_file_sha256": hashes, "converter_version": 2,
             "raw": {s: raw_audit(rows) for s, rows in (("train", train), ("test", test))},
             "conversion": reports,
             "candidate_counts": {s: len(pools[s]) for s in pools}, "malformed_json_lines": 0}
    contexts = [len(json.dumps(c["record"]["scenario"]["history"])) for c in pools["train"]]
    counts = Counter(r["split"] for r in eligible)
    readiness = {"ready_for_lora": False, "eligible_training_examples": counts["train"],
        "eligible_validation_examples": counts["validation"], "approved_exports_by_strategy": dict(Counter(r["target"]["move"] for r in eligible)),
        "label_approved_before_mask_gate": len(reviewed), "export_mask_verification": export_masks,
        "candidates": len(pools["train"]), "quarantined": len(quarantine),
        "reviewable_after_leakage_filters": sum(not c["block_reasons"] for c in pools["train"]),
        "reviewable_by_assigned_split": dict(Counter(c["assigned_split"] for c in pools["train"] if not c["block_reasons"])),
        "excluded_invalid_dialogue_tutor_turns": audit["raw"]["train"]["tutor_turns"] - len(pools["train"]),
        "quarantine_reason_counts": dict(Counter(reason for row in quarantine for reason in row["reasons"])),
        "review_queue_examples": len(queue), "review_queue_original_labels": dict(Counter(c["original_label"] for c in queue)),
        "proportion_requiring_manual_review": sum(c["example_id"] not in (reviews or {}) or
            (reviews or {})[c["example_id"]].get("decision") != "approve" for c in pools["train"]) / max(len(pools["train"]), 1),
        "proposed_strategies_unverified": dict(Counter(c["proposal"]["move"] or "ambiguous" for c in pools["train"])),
        "dialogue_context_characters": summary(contexts), "profile_present": 0,
        "history_message_counts": summary([len(c["record"]["scenario"]["history"]) for c in pools["train"]]),
        "input_prompt_characters": summary([sum(len(m["content"]) for m in prompts.build_pedagogy_messages(
            FrozenScenario.from_dict(c["record"]["scenario"]))) for c in pools["train"]]),
        "response_word_lengths": summary([len(c["teacher_response"].split()) for c in pools["train"]]),
        "token_length_statistics": masks.get("token_lengths"),
        "profile_absent": len(pools["train"]), "real_tokenizer_masks": masks,
        "remaining_issues": ["Human response/strategy approvals required; automatic proposals are never verified labels.",
            "Local license documentation is missing; confirm permitted training/redistribution and supply metadata.",
            "MathDial has no RAG evidence or longitudinal profiles; history/profile adaptation is unestablished.",
            "No independent real history evaluation set has been supplied.",
            "Exact/shingle leakage screening does not certify absence of semantic paraphrases."]}
    readiness["potential_class_imbalance"] = "No approved examples; heuristic proposal counts are not verified class frequencies."
    readiness["history_evaluation_supplied"] = bool(history_heldout)
    if license_info and license_info.get("name"):
        readiness["remaining_issues"] = [i for i in readiness["remaining_issues"] if not i.startswith("Local license")]
    if history_heldout:
        readiness["remaining_issues"] = [i for i in readiness["remaining_issues"] if not i.startswith("No independent")]
    if counts["train"] and counts["validation"] and masks.get("real_tokenizer_verified") and export_masks["status"] == "passed":
        readiness["ready_for_lora"] = True
    out.mkdir(parents=True)
    for name, value in (("audit.json", audit), ("leakage.json", leakage), ("readiness.json", readiness)):
        (out / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    write_jsonl(pools["train"], out / "candidates.jsonl")
    write_jsonl(pools["test"], out / "test_candidates.jsonl")
    write_jsonl(quarantine, out / "quarantined.jsonl")
    write_jsonl(reviewed, out / "reviewed_candidates.jsonl")
    for split in ("train", "validation"):
        rows = [r for r in eligible if r["split"] == split]
        write_jsonl(rows, out / f"{split}.jsonl")
        write_jsonl([format_example(r) for r in rows], out / f"{split}_messages.jsonl")
    with (out / "review_queue.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(review_row(c) for c in queue)
    preview = ["# Real MathDial review previews", "", "Automatic proposals only; not approved training data.", ""]
    for c in queue[:2] + [next(c for c in queue if c["original_label"] == label) for label in sorted({c["original_label"] for c in queue})]:
        preview += [f"## {c['example_id']} ({c['original_label']})", "", c["proposal"]["rationale"], ""]
        scenario = FrozenScenario.from_dict(c["record"]["scenario"])
        preview += ["```json", json.dumps(prompts.build_pedagogy_messages(scenario), ensure_ascii=False, indent=2), "```", ""]
        preview += ["Original teacher response: " + c["teacher_response"], ""]
        if c["proposal"]["move"]:
            preview += ["Proposed target (unverified):", "```json", json.dumps({"move": c["proposal"]["move"],
                "target_concept": scenario.target_concept, "response": c["teacher_response"], "source_ids": []}, ensure_ascii=False), "```", ""]
        else:
            preview += ["No SFT target until the strategy is resolved by a reviewer.", ""]
    (out / "preview.md").write_text("\n".join(preview))
    return audit, leakage, readiness
