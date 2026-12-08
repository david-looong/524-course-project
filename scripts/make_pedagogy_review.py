"""Prepare paired manual-review rows after the optional validation runs; no automated claims."""
import csv
import _common
from tutor_rag import config
from tutor_rag.data import load_sample, load_tqa
from tutor_rag.chunking import build_chunks
from tutor_rag.retrieval import BM25Retriever, OracleRetriever, format_context, question_to_query


def main():
    root = config.ROOT / 'results' / 'pedagogy_validation' / 'tutor'
    legacy = _common.read_jsonl(root / 'rag_profile_bm25.jsonl')
    refined = _common.read_jsonl(root / 'pedagogy_rag_profile_bm25.jsonl')
    qs = {q.qid:q for q in load_sample(config.SAMPLES_DIR/'val_300.json')}
    lessons, _ = load_tqa()
    oracle = OracleRetriever(BM25Retriever(build_chunks(lessons, 'topic')))
    indexed = {(r['qid'],r['student_letter']):r for r in refined}
    if len(legacy) != len(indexed) or {(r['qid'],r['student_letter']) for r in legacy} != set(indexed):
        raise ValueError('Validation runs must contain matching questions and student answers')
    out = root / 'paired_review.csv'
    fields = ['qid','stem','choices','correct_answer','student_answer','reference_passages','version','move','response','diagnosis','accuracy','mistake_identification','no_answer_leakage','actionable','move_adherence','notes']
    with out.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in legacy:
            q = qs[r['qid']]
            reference = format_context(oracle.retrieve(question_to_query(q), 2, q))
            for name, row in [('legacy',r),('refined',indexed[(r['qid'],r['student_letter'])])]:
                w.writerow(dict(qid=q.qid,stem=q.stem,choices=q.format_choices(),correct_answer=q.answer_text(),student_answer=q.choices[row['student_letter']],reference_passages=reference,version=name,move=row['move'],response=row['response'],diagnosis=row['diagnosis']))
    print(out)

if __name__ == '__main__':
    main()
