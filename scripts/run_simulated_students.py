"""Does the profile recover planted weaknesses and each student's needed help level?

No LLM needed: simulated students answer from their persona, the profile and move policy react.
Compares the adaptive policy (start at the profile's preferred help level) against a fixed ladder.

    python scripts/run_simulated_students.py --students 20 --lessons 10 --per-lesson 6
"""
import argparse
import random
import statistics

import _common
from tutor_rag import config
from tutor_rag.data import load_tqa
from tutor_rag.policy import MAX_LEVEL, choose_move
from tutor_rag.profile import StudentProfile
from tutor_rag.simulated_student import SimulatedStudent, make_personas, recovery_scores


def run_student(student, questions, adaptive: bool):
    profile = StudentProfile(student.persona.name)
    help_turns = []
    for q in questions:
        letter = student.answer(q)
        profile.record_attempt(q.lesson_id, q.lesson_name, letter == q.answer)
        turns = 0
        while letter != q.answer:
            if adaptive:
                _, level = choose_move(False, q.lesson_id, profile)
            else:
                level = min(turns, MAX_LEVEL)  # always start at the lowest rung
            letter = student.retry(q, level)
            profile.record_help_outcome(level, letter == q.answer)
            profile.record_retry(q.lesson_id, letter == q.answer)
            turns += 1
            if level == MAX_LEVEL:  # after a full explanation we move on
                break
        if turns:
            help_turns.append(turns)
    return profile, help_turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=20)
    ap.add_argument("--lessons", type=int, default=10)
    ap.add_argument("--per-lesson", type=int, default=6)
    ap.add_argument("--n-weak", type=int, default=2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    _, questions = load_tqa(("test",))
    by_lesson = {}
    for q in questions:
        by_lesson.setdefault(q.lesson_id, []).append(q)
    eligible = sorted(l for l, qs in by_lesson.items() if len(qs) >= args.per_lesson)
    rng = random.Random(args.seed)

    results = {"adaptive": [], "fixed": []}
    for i, persona in enumerate(make_personas(eligible, args.students, args.n_weak, args.seed)):
        others = rng.sample([l for l in eligible if l not in persona.weak_lessons], args.lessons - args.n_weak)
        qs = [q for l in sorted(persona.weak_lessons) + others for q in rng.sample(by_lesson[l], args.per_lesson)]
        rng.shuffle(qs)
        for mode in results:
            student = SimulatedStudent(persona, seed=args.seed + i)  # same randomness for both modes
            profile, help_turns = run_student(student, qs, adaptive=(mode == "adaptive"))
            rec = recovery_scores(persona.weak_lessons, profile.weakest(args.n_weak))
            results[mode].append({
                "student": persona.name, "planted_level": persona.effective_level,
                "recovered_level": profile.preferred_help_level(),
                "weak_precision": rec["precision"],
                "mean_help_turns": statistics.mean(help_turns) if help_turns else 0.0,
            })

    summary = {"config": vars(args)}
    for mode, rows in results.items():
        summary[mode] = {
            "weak_topic_precision@n_weak": statistics.mean(r["weak_precision"] for r in rows),
            "help_level_recovered_exactly": statistics.mean(r["planted_level"] == r["recovered_level"] for r in rows),
            "mean_help_turns_per_miss": statistics.mean(r["mean_help_turns"] for r in rows),
        }
    _common.write_jsonl([dict(r, mode=m) for m, rows in results.items() for r in rows],
                        config.RESULTS_DIR / "simulated" / "students.jsonl")
    _common.write_json(summary, config.RESULTS_DIR / "simulated" / "summary.json")


if __name__ == "__main__":
    main()
