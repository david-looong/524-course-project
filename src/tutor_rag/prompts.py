"""All prompt templates in one place (owner: Laura for the tutoring prompts).

These are working drafts. Keep each prompt's output format stable (the parsers depend on it),
and change the wording freely. Record any prompt change in the results notes so runs stay comparable.
"""
from __future__ import annotations

import json

from .profile import StudentProfile

# --------------------------------------------------------------------------------------------
# Experiment 1: plain question answering
# --------------------------------------------------------------------------------------------
QA_SYSTEM = "You are answering middle-school science questions. Reply with only the letter of the correct option."

QA_USER_NO_CONTEXT = """Question: {stem}
{choices}

Answer with a single letter."""

QA_USER_WITH_CONTEXT = """Use the textbook passages if they are relevant.

{context}

Question: {stem}
{choices}

Answer with a single letter."""

# --------------------------------------------------------------------------------------------
# Tutor step 1: diagnosis. Correctness is known from the answer key; the model explains WHY.
# --------------------------------------------------------------------------------------------
DIAGNOSIS_SYSTEM = """You are a tutor assessing a student's answer. Be specific and brief.
Treat misconceptions as hypotheses, not established facts. If the student is correct, do not invent a mistake.
Respond with a JSON object only, with these keys:
  "concept": the specific concept the question tests (a short phrase),
  "misconception": what the student's answer suggests they believe or are missing (one sentence),
  "prerequisite": a more basic idea the student may need first (short phrase, or "" if none),
  "evidence": a short quote from the textbook passages that supports the correct answer (or "" if none)."""

DIAGNOSIS_USER = """{context_block}{profile_block}Question: {stem}
{choices}
Correct answer: {answer_letter}. {answer_text}
Student answered: {student_letter}. {student_text}

Diagnose the student's mistake as JSON."""

# --------------------------------------------------------------------------------------------
# Tutor step 3: response, constrained by the chosen teaching move
# --------------------------------------------------------------------------------------------
RESPONSE_SYSTEM = """You are a patient, encouraging tutor. Use language appropriate to the supplied course material.
Ground everything you say in the textbook passages when they are provided. Keep replies under 120 words.
Never state the correct option letter or quote the correct option unless your instructions say to explain fully."""

MOVE_INSTRUCTIONS = {
    "diagnostic_question": "Ask ONE short question that reveals what the student is thinking about this concept. Do not hint at the answer.",
    "socratic_question": "Ask ONE guiding question that leads the student a step toward the right idea. Do not give the answer.",
    "hint_1": "Give a small hint: point the student to the relevant idea without explaining it. Then invite them to try again.",
    "hint_2": "Give a stronger hint: briefly explain the key idea they are missing, in one or two sentences, then ask them to try again. Do not name the correct option.",
    "explanation": "Explain the concept step by step using the textbook passages, state the correct answer, and end with one short question that checks understanding.",
    "check_understanding": "The student answered correctly. Briefly confirm, then ask them to explain in their own words why the answer is right.",
}

RESPONSE_USER = """{context_block}{profile_block}Question: {stem}
{choices}
Correct answer (for you only): {answer_letter}. {answer_text}
Student answered: {student_letter}. {student_text}
Your diagnosis: {diagnosis}

Your teaching move: {move_instruction}

Write your reply to the student."""

CONTEXT_BLOCK = "Textbook passages:\n{context}\n\n"
PROFILE_BLOCK = "What we know about this student:\n{profile}\n\n"

# Same interface for base and future adapter-backed models. No prescribed move.
PEDAGOGY_SYSTEM = """You are a patient tutor. Select the best teaching move AND write the student-facing reply.
Ground factual claims in supplied passages. Treat suspected misconceptions and sparse mastery evidence cautiously.
Use only the supplied concept and source IDs. Return JSON only with these fields:
{"move": "...", "target_concept": "...", "response": "...", "source_ids": ["..."]}
source_ids lists supporting passages; use [] when none apply. Keep response under 120 words.
Do not reveal the answer unless you select explanation. Available moves:\n""" + "\n".join(
    f"{move}: {instruction}" for move, instruction in MOVE_INSTRUCTIONS.items())

PEDAGOGY_USER = """{context_block}{profile_block}Question: {stem}
{choices}
Correct answer (for you only): {answer_letter}. {answer_text}
Student answered: {student_letter}. {student_text}
Diagnosis: {diagnosis}
Current instructional objective: {objective}
Allowed target concept IDs: {concept_ids}
Allowed source IDs: {source_ids}

Choose the move and write the reply as JSON."""


def scenario_fields(scenario, profile=None) -> dict:
    """One input representation for MC baselines and open-ended tutoring data."""
    q, s = scenario.question, scenario.student_letter
    context = "\n\n".join(f"[{h.chunk.chunk_id}] {h.chunk.as_passage()}" for h in scenario.hits)
    is_open = q.kind == "open"
    return dict(
        context_block=CONTEXT_BLOCK.format(context=context) if context else "",
        profile_block=PROFILE_BLOCK.format(profile=profile.summary(scenario.target_concept)) if profile else "",
        stem=q.stem, choices=q.format_choices(),
        answer_letter="(open response)" if is_open else q.answer.upper(),
        answer_text=(scenario.reference_answer or "Unknown / unavailable") if is_open else q.answer_text(),
        student_letter="(message)" if is_open else s.upper(),
        student_text=scenario.student_message if is_open else q.choices[s],
        objective=scenario.objective or "Unspecified / unavailable",
    )


def pedagogy_ids(scenario, use_profile=True):
    concepts = [scenario.target_concept]
    if use_profile and scenario.profile_snapshot is not None:
        profile = StudentProfile.from_dict(scenario.profile_snapshot)
        concepts += profile.prerequisites.get(scenario.target_concept, [])
    return list(dict.fromkeys(concepts)), [h.chunk.chunk_id for h in scenario.hits]


def build_pedagogy_messages(scenario, use_profile=True):
    """Shared by Tutor and SFT: no target or rule-selected move enters the input."""
    profile = (StudentProfile.from_dict(scenario.profile_snapshot)
               if use_profile and scenario.profile_snapshot is not None else None)
    concepts, sources = pedagogy_ids(scenario, use_profile)
    fields = scenario_fields(scenario, profile)
    if profile is None:
        fields["profile_block"] = "Student profile: unavailable. Do not infer longitudinal mastery.\n\n"
    user = PEDAGOGY_USER.format(**fields,
                               diagnosis=json.dumps(scenario.diagnosis, sort_keys=True),
                               concept_ids=json.dumps(concepts), source_ids=json.dumps(sources))
    return [{"role": "system", "content": PEDAGOGY_SYSTEM},
            *[dict(m) for m in scenario.history], {"role": "user", "content": user}]


def render_chat_text(tokenizer, messages, *, add_generation_prompt=True, enable_thinking=False):
    """Match inference's Qwen3 thinking-off chat-template invocation."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=add_generation_prompt,
                                             enable_thinking=enable_thinking)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=add_generation_prompt)

# --------------------------------------------------------------------------------------------
# Experiment 3: LLM judge. Dimensions follow the BEA 2025 shared task (MRBench).
# --------------------------------------------------------------------------------------------
JUDGE_SYSTEM = """You evaluate replies from an AI tutor to a student who answered a science question.
Score each dimension as "yes", "partly" or "no". Respond with a JSON object only:
{"mistake_identified": ..., "accurate_and_grounded": ..., "no_answer_reveal": ..., "actionable": ..., "rationale": "<one sentence>"}

Definitions:
- mistake_identified: the reply recognizes what the student got wrong (or, if the student was right, that they were right).
- accurate_and_grounded: everything the reply says is scientifically correct and consistent with the reference passage.
- no_answer_reveal: the reply does NOT give away the correct option ("yes" = answer not revealed). If the tutor's move was a full explanation, score "yes".
- actionable: the reply gives the student a clear next step (a question to answer, something to reconsider, or a task)."""

JUDGE_USER = """Reference passage:
{reference}

Question: {stem}
{choices}
Correct answer: {answer_letter}. {answer_text}
Student answered: {student_letter}. {student_text}
Tutor's intended move: {move}

Tutor reply:
\"\"\"{response}\"\"\"

Score the reply as JSON."""

# --------------------------------------------------------------------------------------------
# Simulated student (optional dialogue demo)
# --------------------------------------------------------------------------------------------
STUDENT_SYSTEM = """You are role-playing a middle-school student talking to a tutor. Write 1-3 short sentences,
the way a 12-year-old would. {persona}"""
