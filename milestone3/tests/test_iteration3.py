"""Persistence and cache regressions; no access to live provider credentials."""
import json
import sqlite3
import pytest
from matching_agent import MatchingAgent
from runtime_store import RuntimeStore, digest, validate_session
from resume_index import ResumeIndex, resume_identity
from ranking_engine import assess
from requirements_engine import extract_requirements
from evidence_review import select_reviews


@pytest.fixture(scope='module')
def persisted(tmp_path_factory):
    store=RuntimeStore(tmp_path_factory.mktemp('m3-runtime'))
    return store,MatchingAgent(store=store)


def test_restart_reuses_vectors_and_retrieval(persisted):
    store, first=persisted
    q='React 3 years total experience'
    first.index.rag_search(q)
    second=ResumeIndex(store=store)
    assert second.startup_metrics['vectors_embedded']==0
    assert second.startup_metrics['vector_cache_hits']==100
    result=second.rag_search(q)
    assert result['cache_hit'] and result['cache_layer']=='disk'
    assert result['timings_ms']=={}


def test_completed_session_resume_and_isolation(persisted):
    store,first=persisted
    s=first.ask('Find candidates with React and 3 years experience','durable')
    restarted=MatchingAgent(index=first.index,store=store)
    followup=restarted.ask('Compare the top 3 matches side by side','durable')
    assert 'Candidate comparison' in followup['response']
    assert followup['ranked']==s['ranked'] and len(followup['messages'])==4
    assert followup['turn_metrics']['resumed_revision']==1
    assert restarted.ask('Compare the top 3 matches','new-session')['response']=='Screen candidates first.'
    assert len(store.metrics(first.namespace,'durable'))==2


def test_persistent_unchanged_fast_path(persisted):
    store,agent=persisted
    s=agent.ask('Find candidates with React and 5 years experience','resume-noop')
    again=MatchingAgent(index=agent.index,store=store).ask('Increase experience to 5 years','resume-noop')
    assert again['ranked']==s['ranked']
    assert again['decision']=='reused_unchanged_requirements'
    assert again['turn_metrics']['provider_attempts']==0
    assert again['turn_metrics']['retrieval_cache_layer'] is None


def test_cache_reviews_individually_validated(persisted):
    store,agent=persisted
    rows=[assess(agent.index.by_id[cid],extract_requirements('React')) for cid in ('candidate_010','candidate_012')]
    calls=[]
    def fake(system,payload):
        calls.append(payload)
        return {'reviews':[{'id':r['id'],'selection':{'ref':r['options'][0]['ref'],'focus':'measurement'}} for r in payload['candidates']]}
    one,mode=select_reviews(rows[:1],fake,store,'mock-v3')
    assert mode=='model_selected'
    two,mode=select_reviews(rows,fake,store,'mock-v3')
    assert mode=='mixed_model_cache' and len(calls[-1]['candidates'])==1
    three,mode=select_reviews(rows,fake,store,'mock-v3')
    assert mode=='cache_selected' and len(calls)==2
    assert two[0]['review_selection']==one[0]['review_selection']==three[0]['review_selection']
    select_reviews(rows,fake,store,'new-model-v3')
    assert len(calls)==3


def test_fallback_not_cached(persisted):
    store,agent=persisted
    row=assess(agent.index.by_id['candidate_010'],extract_requirements('React'))
    calls=[]
    def fail(*args):
        calls.append(1); raise RuntimeError('simulated failure')
    for _ in range(2):
        _,mode=select_reviews([row],fail,store,'failed-review-v3')
        assert mode=='fallback_RuntimeError'
    assert len(calls)==2


def test_corpus_namespace_includes_structured_source(persisted):
    from dataclasses import replace
    _,agent=persisted
    original=agent.index.candidates
    modified=[replace(original[0],years_evidence='Different evidence'),*original[1:]]
    a=resume_identity('offline',original); b=resume_identity('offline',modified)
    assert a[0]==b[0] and a[1:]!=b[1:]
    assert resume_identity('cohere',original)[0]!=a[0]


def test_atomic_conflict_and_reset(persisted):
    store,agent=persisted
    agent.ask('Find candidates with React','conflict')
    rev,state=store.load_session(agent.namespace,'conflict')
    store.clear_session(agent.namespace,'conflict')
    assert store.load_session(agent.namespace,'conflict')==(rev+1,{})
    with pytest.raises(RuntimeError,match='changed'):
        store.save_turn(agent.namespace,'conflict',rev,state,{'trace_id':'stale'})
    assert store.metrics(agent.namespace,'conflict')==[]


def test_metrics_are_metadata_only(persisted):
    store,agent=persisted
    agent.ask('Find candidates with React','metric-test')
    m=store.metrics(agent.namespace,'metric-test')[0]
    assert m['provider_attempts']==0 and m['operations']=={'chat':0,'embed':0,'rerank':0}
    assert 'Find candidates' not in json.dumps(m)
    assert len(m['trace_id'])==32


def test_private_runtime_and_session_guard(tmp_path):
    store=RuntimeStore(tmp_path/'private')
    assert store.path.stat().st_mode & 0o077 == 0
    for invalid in ['../x','a/b','', 'x'*81]:
        with pytest.raises(ValueError): validate_session(invalid)
    link=tmp_path/'link'
    link.symlink_to(store.path.parent,target_is_directory=True)
    with pytest.raises(ValueError): RuntimeStore(link)


def test_invalid_cache_value_treated_as_miss(tmp_path):
    store=RuntimeStore(tmp_path/'bad-cache')
    store.put('retrieval','key',{'test':1})
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE cache SET value='not JSON' WHERE key='key'")
    assert store.get('retrieval','key') is None


def test_mocked_cohere_warm_restart_avoids_embeddings_and_reviews(tmp_path,monkeypatch):
    import qa_engine
    from resume_index import Pipeline,offline_embeddings
    store=RuntimeStore(tmp_path/'mock-live')
    embed_calls=[]; review_calls=[]
    def fake_embed(self,texts,input_type='search_document'):
        embed_calls.append((input_type,len(texts)))
        return offline_embeddings(texts)
    def fake_model(system,payload):
        if 'Classify explicitly mentioned' in system:
            return {'must_have':['React'],'nice_to_have':[]}
        review_calls.append(len(payload['candidates']))
        return {'reviews':[{'id':r['id'],'selection':{'ref':r['options'][0]['ref'],'focus':'tradeoff'} if r['options'] else None}
                           for r in payload['candidates']]}
    monkeypatch.setattr(Pipeline,'embed',fake_embed)
    monkeypatch.setattr(qa_engine,'model_json',fake_model)
    monkeypatch.setenv('COHERE_EMBEDDING_MODEL','mock-embedding-v3')
    monkeypatch.setenv('COHERE_CHAT_MODEL','mock-chat-v3')
    cold=MatchingAgent('cohere',store=store)
    first=cold.ask('Find candidates with React and 5 years experience','mock-cold')
    assert embed_calls==[('search_document',64),('search_document',36),('search_query',1)]
    assert review_calls==[10] and first['review_mode']=='model_selected'
    warm=MatchingAgent('cohere',store=store)
    second=warm.ask('Find candidates with React and 5 years experience','mock-warm')
    assert warm.index.startup_metrics['vector_cache_hits']==100
    assert second['retrieval']['cache_layer']=='disk'
    assert second['review_mode']=='cache_selected'
    assert embed_calls==[('search_document',64),('search_document',36),('search_query',1)]
    assert review_calls==[10] and second['ranked']==first['ranked']
    monkeypatch.setenv('COHERE_EMBEDDING_MODEL','mock-changed-embedding-v3')
    changed=MatchingAgent('cohere',store=store)
    assert changed.namespace!=warm.namespace
    assert changed.index.startup_metrics['vectors_embedded']==100


def test_cached_review_invalid_ref_replaced(persisted):
    from evidence_review import anchors,FOCI
    store,agent=persisted
    row=assess(agent.index.by_id['candidate_010'],extract_requirements('React'))
    payload={'id':row['id'],'criteria':row['strengths'],'options':anchors(row)}
    key=digest(['corrupt-review-v3',payload,list(FOCI)])
    store.put('review',key,{'selection':{'ref':['bad'],'focus':'tradeoff'}})
    def good(system,payload):
        return {'reviews':[{'id':row['id'],'selection':{'ref':'e1','focus':'tradeoff'}}]}
    _,mode=select_reviews([row],good,store,'corrupt-review-v3')
    assert mode=='model_selected'
    assert store.get('review',key)=={'selection':{'ref':'e1','focus':'tradeoff'}}
