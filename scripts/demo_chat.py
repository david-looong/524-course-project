"""Interactive tutor for the presentation demo. The student answers questions from one lesson.

    python scripts/demo_chat.py --lesson L_0002
"""
import argparse
import random

import _common
from tutor_rag import config
from tutor_rag.chunking import build_chunks
from tutor_rag.data import load_tqa
from tutor_rag.llm import build_llm
from tutor_rag.profile import StudentProfile
from tutor_rag.retrieval import build_retriever
from tutor_rag.tutor import Tutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lesson", default=None, help="lesson id, e.g. L_0002 (random if omitted)")
    ap.add_argument("--backend", default="hf", choices=["hf", "anthropic", "scripted"])
    ap.add_argument("--retriever", default="bm25")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--pedagogy", action="store_true")
    args = ap.parse_args()

    lessons, questions = load_tqa()
    rng = random.Random(config.SEED)
    lesson = args.lesson or rng.choice(sorted({q.lesson_id for q in questions}))
    qs = [q for q in questions if q.lesson_id == lesson and q.kind == "mc"][: args.n]
    tutor = Tutor(build_llm(args.backend), build_retriever(args.retriever, build_chunks(lessons)), 3, "rag_profile", pedagogy=args.pedagogy)
    profile = StudentProfile("demo")

    for q in qs:
        print(f"\n{q.stem}\n{q.format_choices()}")
        last_help = None  # help level given before this attempt, if any
        misses = 0
        previous = None
        while True:
            raw = input("your answer (or explain)> " if args.pedagogy else "your answer> ").strip().lower()
            if args.pedagogy and raw == "explain":
                response = tutor.explain_pedagogy(q, previous, profile)
                print(f"\n[tutor | explanation] {response}")
                break
            ans = raw[:1]
            if ans not in q.choices:
                continue
            if args.pedagogy:
                if last_help is not None:
                    profile.record_help_outcome(last_help, ans == q.answer)
                misses += int(ans != q.answer)
                turn = tutor.step_pedagogy(q, ans, profile, question_misses=misses, retry=previous is not None)
                previous = ans
            else:
                turn = tutor.step_batch([(q, ans)], profile)[0]
                if last_help is not None:
                    profile.record_help_outcome(last_help, turn.correct)
            print(f"\n[tutor | {turn.move}] {turn.response}")
            if turn.correct or turn.move == "explanation":
                break
            last_help = turn.help_level
            if input("try again? [y/n]> ").strip().lower() != "y":
                break
    print("\nProfile:\n" + profile.summary())


if __name__ == "__main__":
    main()
