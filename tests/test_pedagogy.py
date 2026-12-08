from tutor_rag.policy import choose_move, choose_pedagogy_move
from tutor_rag.profile import StudentProfile
from tutor_rag.simulated_student import make_behavioral_personas, make_personas


def test_scaffolding_and_requests():
    p = StudentProfile('test')
    for _ in range(4):
        p.record_help_outcome(3, True)
        p.record_attempt('lesson', 'Lesson', False)
    assert choose_move(False, 'lesson', p)[0] == 'explanation'
    assert [choose_pedagogy_move(False, 'lesson', p, question_misses=i)[0] for i in range(1,5)] == ['hint_1','hint_2','hint_2','explanation']
    assert choose_pedagogy_move(True, 'lesson', p)[0] == 'check_understanding'
    assert choose_pedagogy_move(False, 'lesson', p, explanation_requested=True)[0] == 'explanation'
    assert choose_pedagogy_move(False, 'lesson', p, False)[0] == 'diagnostic_question'


def test_personas_additive():
    ids = ['a','b','c']
    original = make_personas(ids, seed=5)
    extras = make_behavioral_personas(ids, seed=5, replicates=2)
    assert len(extras) == 10
    assert extras == make_behavioral_personas(ids, seed=5, replicates=2)
    assert original == make_personas(ids, seed=5)
    assert len({p.name for p in original + extras}) == 15


def test_optional_tutor_integration():
    from tutor_rag.data import Question
    from tutor_rag.tutor import Tutor
    from tutor_rag.llm import ScriptedLLM
    from tutor_rag import prompts
    seen = []
    def fake(messages):
        seen.append(messages)
        if 'Diagnose' in messages[-1]['content']:
            return '{"concept":"plant cells", "misconception":"possibly confuses cell parts"}'
        return 'A scripted reply.'
    q = Question('q','l','plants','val','mc','What makes sugars?',{'a':'wall','b':'chloroplast'},'b')
    p = StudentProfile('s')
    t = Tutor(ScriptedLLM(fake), condition='rag_profile', pedagogy=True)
    assert t.step_pedagogy(q,'a',p).move == 'socratic_question'
    assert t.step_pedagogy(q,'a',p,question_misses=2,retry=True).move == 'hint_1'
    assert t.step_pedagogy(q,'a',p,question_misses=3,retry=True).move == 'hint_2'
    assert t.step_pedagogy(q,'a',p,question_misses=4,retry=True).move == 'explanation'
    assert p.concepts['l'].attempts == 1
    assert t.step_pedagogy(q,'b',p,retry=True).move == 'check_understanding'
    assert p.concepts['l'].attempts == 1 and p.concepts['l'].consecutive_misses == 0
    assert seen[0][0]['content'] == prompts.PEDAGOGY_DIAGNOSIS_SYSTEM
    t.explain_pedagogy(q,profile=p)
    assert 'No answer submitted' in seen[-1][-1]['content']
    assert p.concepts['l'].attempts == 1
    legacy = Tutor(ScriptedLLM(fake), condition='rag_profile')
    legacy.step_batch([(q,'a')],StudentProfile('legacy'))
    assert seen[-2][0]['content'] == prompts.DIAGNOSIS_SYSTEM
