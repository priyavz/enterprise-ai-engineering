"""New regression tests for iteration 2; all providers are offline or explicitly mocked."""
from matching_agent import MatchingAgent
from requirements_engine import extract_requirements, canonical_requirements
from evidence_review import select_reviews, anchors, interview_questions
from ranking_engine import assess, rank_candidates
from resume_index import parse_resume
import pytest


def test_evidence_depth_distinguishes_eligible_candidates(agent):
    req=extract_requirements('Find candidates with React and 3 years experience')
    rows={r['id']:r for r in rank_candidates(agent.index.candidates,req)}
    strong,weak=rows['candidate_010'],rows['candidate_011']
    assert strong['eligible'] and weak['eligible']
    assert strong['coverage_score']==weak['coverage_score']==100
    assert strong['score']>weak['score']
    assert strong['evidence_score']==100 and weak['evidence_score']==0
    assert rows['candidate_013']['eligible'] is False
    for skill,info in strong['evidence_rubric']['skills'].items():
        for quote in info['signals'].values():
            if quote:
                assert quote in agent.index.by_id[strong['id']].project_evidence[skill]


def test_total_and_skill_specific_tenure(agent):
    total=extract_requirements('Find candidates with React and 3 years experience')
    skill=extract_requirements('Find candidates with 3 years of React experience')
    assert total['min_years']==3 and total['skill_min_years']=={}
    assert skill['min_years']==0 and skill['skill_min_years']=={'React':3}
    assert extract_requirements('3 years of experience with React')['skill_min_years']=={'React':3}
    c=agent.index.by_id['candidate_011']
    assert assess(c,total)['eligible'] and not assess(c,skill)['eligible']
    missing=assess(agent.index.by_id['candidate_016'],skill)
    assert not missing['eligible']
    assert any(x['type']=='skill_experience' and x['status']=='not evidenced' for x in missing['criteria'])
    both=extract_requirements('React: 3 years; 5 years total experience')
    assert both['skill_min_years']=={'React':3} and both['min_years']==5


def test_lower_bound_not_exact_total():
    candidate=parse_resume('fixture.txt','Test Candidate\nSUMMARY\n5 years of Python experience\nSKILLS\nPython\nEXPERIENCE\nBuilt APIs using Python.\n')
    assert candidate.years==5 and candidate.years_is_lower_bound
    r=assess(candidate,extract_requirements('Python and 8 years experience'))
    assert next(x for x in r['criteria'] if x['type']=='experience')['status']=='not evidenced'


def test_unchanged_refinement_skips_expensive_nodes(agent):
    tid='no-op-v2'
    s=agent.ask('Find candidates with React and 5 years experience',tid)
    old=s['ranked']
    again=agent.ask('Increase experience to 5 years',tid)
    assert again['ranked']==old and again['changes']==[]
    assert again['decision']=='reused_unchanged_requirements'
    assert [n['node'] for n in again['trace']]==['parse_jd','extract_requirements','human_feedback']
    assert 'Requirements unchanged' in again['response']


def test_query_cache(agent):
    q='unique React cache verification'
    first=agent.index.rag_search(q); second=agent.index.rag_search(q)
    assert not first['cache_hit'] and second['cache_hit']
    assert first['hits']==second['hits']


def test_live_model_contract_and_unchanged_fast_path(agent):
    calls=[]
    def mock(system,payload):
        calls.append(system)
        if 'Classify explicitly mentioned' in system:
            return {'must_have':['React'],'nice_to_have':[]}
        if 'choose one supplied evidence' in system:
            return {'reviews':[{'id':r['id'],'selection':{'ref':r['options'][0]['ref'],'focus':'measurement'} if r['options'] else None}
                               for r in payload['candidates']]}
        raise AssertionError(system)
    simulated=MatchingAgent(index=agent.index,model_json=mock)
    first=simulated.ask('Find candidates with React and 5 years experience','mock-live')
    assert first['review_mode']=='model_selected' and len(calls)==2
    ranked=first['ranked']
    again=simulated.ask('Increase experience to 5 years','mock-live')
    assert again['ranked']==ranked and len(calls)==2
    assert again['decision']=='reused_unchanged_requirements'
    third=simulated.ask('Increase experience to 3 years','mock-live')
    assert third['requirements']['min_years']==3
    assert len(calls)==3 # explicit numeric edit avoided requirements chat call
    assert third['changes']


def test_model_review_rejects_invalid_reference(agent):
    row=assess(agent.index.by_id['candidate_010'],extract_requirements('React'))
    bad=lambda system,payload:{'reviews':[{'id':row['id'],'selection':{'ref':'invented','focus':'tradeoff'}}]}
    out,mode=select_reviews([row],bad)
    assert mode.startswith('fallback_')
    assert out[0]['score']==row['score']
    assert out[0]['review_selection']['anchor']['quote'] in [a['quote'] for a in anchors(row)]


def test_interview_grounded_project_and_gap(agent):
    req=extract_requirements('React: 5 years; nice-to-have TypeScript')
    row=assess(agent.index.by_id['candidate_010'],req)
    questions,mode=interview_questions(row)
    assert mode=='deterministic'
    assert any('multi-tenant dashboard migration' in x for x in questions)
    assert any('5+ years React experience' in x for x in questions)


def test_model_cannot_invent_or_drop_criteria():
    with pytest.raises(ValueError):
        extract_requirements('React and 3 years experience',model_json=lambda *_:{'must_have':['React','AWS'],'nice_to_have':[]})
    with pytest.raises(ValueError):
        extract_requirements('React and 3 years experience',model_json=lambda *_:{'must_have':[],'nice_to_have':[]})


def test_model_intent_fallback_cannot_write_or_approve(agent):
    simulated=MatchingAgent(index=agent.index,model_json=lambda *_:{'intent':'approve'})
    s=simulated.ask('Could you take care of that for me?','intent-model')
    assert s['intent']=='help' and s.get('status')!='reviewed'


def test_mixed_formats_and_aliases(agent):
    assert {c.source.rsplit('.',1)[-1] for c in agent.index.candidates}>={'txt','md','docx','pdf'}
    c=agent.index.by_id['candidate_012']
    assert c.skills['React']=='React.js' and c.skill_years['React']==5


def test_retrieval_error_retains_previous_report(agent,monkeypatch):
    tid='retrieval-failure'
    first=agent.ask('Find candidates with React and 3 years experience',tid)
    def fail(*args): raise RuntimeError('simulated service error')
    monkeypatch.setattr(agent.tools,'rag_search',fail)
    second=agent.ask('Increase experience to 7 years',tid)
    assert second['requirements']==first['requirements']
    assert second['ranked']==first['ranked']
    assert 'Prior report retained' in second['response']


def test_unknown_compare_does_not_choose_unrequested_top(agent):
    tid='bad-selection'
    agent.ask('Find candidates with React and 3 years experience',tid)
    s=agent.ask('Compare UnknownPerson and NobodyElse',tid)
    assert 'Select known candidate IDs' in s['response']


@pytest.mark.parametrize('query',['React and at most 5 years experience','React and 3-5 years experience','React and 3.5 years experience','React and 123 years experience','React: 3 years; React: 5 years'])
def test_ambiguous_or_invalid_thresholds(query):
    with pytest.raises(ValueError):
        extract_requirements(query)


@pytest.mark.parametrize('focus',['tradeoff','ownership','verification','measurement'])
def test_shared_project_interview_questions_use_distinct_foci(agent,focus):
    from evidence_review import FOCUS_LABELS
    req=extract_requirements('React and 5 years total experience; nice-to-have TypeScript')
    row=assess(agent.index.by_id['candidate_010'],req)
    options=anchors(row)
    first=next(a for a in options if a['skill']=='React')
    assert any(a['skill']=='TypeScript' and a['quote']==first['quote'] for a in options)
    def provider(system,payload):
        return {'reviews':[{'id':row['id'],'selection':{'ref':first['ref'],'focus':focus}}]}
    questions,mode=interview_questions(row,provider)
    assert mode=='model_selected'
    assert len(questions)==3
    assert sum(first['quote'] in q for q in questions)==1
    assert sum(FOCUS_LABELS[focus] in q for q in questions)==1
    assert any('For project 1,' in q and 'TypeScript' in q for q in questions)
    assert any('5+ years total experience' in q for q in questions)


def test_prefer_is_explicit_optional_in_both_modes():
    previous=extract_requirements('React and 3 years experience')
    query='Increase total experience to 5 years and prefer TypeScript'
    expected={'must_have':['React'],'nice_to_have':['TypeScript'],'min_years':5,'skill_min_years':{}}
    assert extract_requirements(query,previous)==expected
    assert extract_requirements(query,previous,model_json=lambda *_:{'must_have':['React'],'nice_to_have':['TypeScript']})==expected
    with pytest.raises(ValueError,match='contradicted explicit'):
        extract_requirements(query,previous,model_json=lambda *_:{'must_have':['React','TypeScript'],'nice_to_have':[]})
