"""CPU-only supplementary simulation on committed validation questions."""
import argparse
import random
import statistics
from collections import defaultdict
import _common
from tutor_rag import config
from tutor_rag.data import load_sample
from tutor_rag.policy import choose_move, choose_pedagogy_move
from tutor_rag.profile import StudentProfile
from tutor_rag.simulated_student import make_personas, make_behavioral_personas, SimulatedStudent, recovery_scores


def run(persona, questions, mode, seed):
    profile = StudentProfile(persona.name)
    errors = turns = resolved = explanations = 0
    for i, q in enumerate(questions):
        # Same initial and retry random streams across policies, independent of earlier turn counts.
        student = SimulatedStudent(persona, seed=seed + i * 1009)
        letter = student.answer(q)
        profile.record_attempt(q.lesson_id, q.lesson_name, letter == q.answer)
        if letter == q.answer:
            continue
        errors += 1
        attempts = 0
        while letter != q.answer:
            if mode == 'fixed':
                level = min(attempts, 3)
            elif mode == 'legacy_adaptive':
                _, level = choose_move(False, q.lesson_id, profile)
            else:
                _, level = choose_pedagogy_move(False, q.lesson_id, profile, question_misses=attempts + 1)
            letter = student.retry(q, level)
            profile.record_help_outcome(level, letter == q.answer)
            profile.record_retry(q.lesson_id, letter == q.answer)
            attempts += 1
            explanations += int(level == 3)
            if level == 3:
                break
        turns += attempts
        resolved += int(letter == q.answer)
    return dict(student=persona.name, mode=mode, errors=errors, turns=turns, resolved=resolved,
                explanations=explanations, weak_precision=recovery_scores(persona.weak_lessons, profile.weakest(len(persona.weak_lessons)))['precision'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=config.SEED)
    ap.add_argument('--replicates', type=int, default=10)
    args = ap.parse_args()
    by_lesson = defaultdict(list)
    for q in load_sample(config.SAMPLES_DIR / 'val_300.json'):
        by_lesson[q.lesson_id].append(q)
    eligible = sorted(l for l, qs in by_lesson.items() if len(qs) >= 4)
    personas = make_personas(eligible, 20, 2, args.seed) + make_behavioral_personas(eligible, 2, args.seed, args.replicates)
    rng = random.Random(args.seed)
    rows = []
    for i, persona in enumerate(personas):
        lessons = sorted(persona.weak_lessons) + rng.sample([l for l in eligible if l not in persona.weak_lessons], 8)
        qs = [q for l in lessons for q in rng.sample(by_lesson[l], 4)]
        rng.shuffle(qs)
        for mode in ('fixed', 'legacy_adaptive', 'refined_adaptive'):
            row = run(persona, qs, mode, args.seed + i * 100003)
            row['group'] = persona.name.rsplit('_', 1)[0] if not persona.name.startswith('student_') else 'original'
            rows.append(row)
    summary = {}
    for group in sorted({r['group'] for r in rows} | {'all'}):
        summary[group] = {}
        for mode in ('fixed', 'legacy_adaptive', 'refined_adaptive'):
            subset = [r for r in rows if r['mode'] == mode and (group == 'all' or r['group'] == group)]
            n = sum(r['errors'] for r in subset)
            summary[group][mode] = dict(students=len(subset), initial_errors=n,
                help_turns_per_error=sum(r['turns'] for r in subset)/max(n,1),
                retry_resolution=sum(r['resolved'] for r in subset)/max(n,1),
                explanation_rate=sum(r['explanations'] for r in subset)/max(n,1),
                weak_precision=statistics.mean(r['weak_precision'] for r in subset))
    out = config.RESULTS_DIR / 'pedagogy_simulation'
    _common.write_jsonl(rows, out / 'students.jsonl')
    _common.write_json(dict(config=vars(args), questions_per_student=40, groups=summary), out / 'summary.json')

if __name__ == '__main__':
    main()
