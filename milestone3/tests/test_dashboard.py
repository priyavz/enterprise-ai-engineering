"""UI adapter and actual Streamlit AppTest flows over the real offline agent."""
import pytest

from dashboard_logic import (requirements_query, screening_counts, shortlist_table, compare_table,
                             metric_totals, Workspace, comparison_message, grouped_project_evidence, node_timing_chart)
from requirements_engine import extract_requirements
from pathlib import Path


def test_structured_form_round_trip():
    q=requirements_query(['React','TypeScript'],['CSS'],5,'React: 3; TypeScript: 2')
    assert extract_requirements(q)=={'must_have':['React','TypeScript'],'nice_to_have':['CSS'],
                                   'min_years':5,'skill_min_years':{'React':3,'TypeScript':2}}
    assert requirements_query(['React'],[],5,'',extract_requirements('React and 3 years experience'))=='Set experience to 5 years'
    assert 'New search:' in requirements_query(['Python'],[],5,'',extract_requirements('React'))
    assert extract_requirements(requirements_query([],['CSS'],0,''))['nice_to_have']==['CSS']


@pytest.mark.parametrize('must,preferred,years,tenure',[
    (['React'],['React'],3,''), ([],[],0,''), (['React'],[],3,'React: 2; React: 3'),
    (['React'],[],3,'Python: 3'), (['React'],[],3,'React: three'), (['React'],[],3,'React: 0')
])
def test_structured_form_rejects_invalid_input(must,preferred,years,tenure):
    with pytest.raises(ValueError):
        requirements_query(must,preferred,years,tenure)


def test_adapter_reflects_agent_results_without_reranking(agent):
    state=agent.ask('Find candidates with React and 3 years experience','dashboard-adapter')
    rows=shortlist_table(state)
    assert [r['Candidate'] for r in rows]==[r['name'] for r in state['shortlist']]
    assert screening_counts(state)=={'screened':100,'eligible':15,'shortlisted':10,'retrieved_eligible':sum(r['eligible'] and r['id'] in {h['id'] for h in state['retrieval']['hits']} for r in state['ranked'])}
    assert len(compare_table(state['ranked'][:3]))>=6
    assert metric_totals([state['turn_metrics']])['attempts']==0
    assert {'Recommendation','Source','React project evidence'} <= {r['Criterion'] for r in compare_table(state['ranked'][:3])}


def test_streamlit_screen_compare_interview_and_approve():
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'dashboard.py'),default_timeout=90).run()
    assert not at.exception
    at.button(key='FormSubmitter:open-workspace-Open workspace').click().run()
    assert not at.exception
    assert at.session_state.workspace.state=={}
    wid=at.session_state.workspace_widget_id
    at.button(key=f'example-react-{wid}').click().run()
    assert not at.exception
    state=at.session_state.workspace.state
    assert screening_counts(state)['eligible']==15
    assert len(state['messages'])==2
    # A passive UI rerun must not add a conversation or repeat any screening call.
    at.run()
    assert not at.exception and len(at.session_state.workspace.state['messages'])==2
    at.button(key=f'explain-{wid}').click().run()
    assert not at.exception and at.session_state.workspace.state['intent']=='compare'
    assert at.session_state.workspace.metrics()[-1]['provider_attempts']==0
    assert any(exp.label=='Original comparison report' for exp in at.expander)
    assert any('Use the Compare tab' in caption.value for caption in at.caption)
    at.button(key=f'interview-{wid}').click().run()
    assert not at.exception
    assert 'interview' in at.session_state.workspace.state['query'].lower()
    at.chat_input(key=f'chat-{wid}').set_value('Increase total experience to 5 years and prefer TypeScript').run()
    assert not at.exception and screening_counts(at.session_state.workspace.state)['eligible']==11
    assert at.session_state.workspace.state['requirements']['must_have']==['React']
    assert at.session_state.workspace.state['requirements']['nice_to_have']==['TypeScript']
    comparison=next(w for w in at.multiselect if w.label=='Select candidates to compare')
    assert comparison.value==[r['id'] for r in at.session_state.workspace.state['ranked'][:3]]
    from requirements_engine import canonical_requirements
    from runtime_store import digest
    form_id=f"{wid}-{digest(canonical_requirements(at.session_state.workspace.state['requirements']))[:12]}"
    at.number_input(key=f'years-{form_id}').set_value(3).run()
    assert len(at.session_state.workspace.state['messages'])==8
    at.button(key=f'apply-{form_id}').click().run()
    assert not at.exception and screening_counts(at.session_state.workspace.state)['eligible']==15
    form_id=f"{wid}-{digest(canonical_requirements(at.session_state.workspace.state['requirements']))[:12]}"
    at.multiselect(key=f'tenure-skills-{form_id}').select('React').run()
    assert not at.exception
    assert metric_totals(at.session_state.workspace.metrics())['turns']==5
    at.number_input(key=f'tenure-years-{form_id}-React').set_value(3).run()
    assert metric_totals(at.session_state.workspace.metrics())['turns']==5
    at.button(key=f'apply-{form_id}').click().run()
    assert not at.exception
    assert at.session_state.workspace.state['requirements']['skill_min_years']=={'React':3}
    assert screening_counts(at.session_state.workspace.state)['eligible']==5
    at.button(key=f'approve-{wid}').click().run()
    assert not at.exception and at.session_state.workspace.state['status']=='reviewed'
    assert metric_totals(at.session_state.workspace.metrics())['turns']==7


def test_dashboard_opens_cli_completed_session(tmp_path):
    from matching_agent import MatchingAgent
    from runtime_store import RuntimeStore
    store=RuntimeStore(tmp_path/'dashboard-runtime')
    cli=MatchingAgent(store=store)
    previous=cli.ask('Find candidates with React and 3 years experience','cli-demo')
    workspace=Workspace('offline','cli-demo',True,store.path.parent)
    assert workspace.revision==1
    assert workspace.startup['vector_cache_hits']==100
    assert workspace.state['ranked']==previous['ranked']
    workspace.ask('Compare top 3')
    assert store.load_session(cli.namespace,'cli-demo')[0]==2
    assert workspace.metrics()[-1]['provider_attempts']==0

def test_compact_comparison_preserves_historical_tool_response(agent):
    first=agent.ask('Find candidates with React and 3 years experience','history-summary')
    result=agent.ask('Compare top 3','history-summary')
    message=result['response']
    summary=comparison_message(message)
    assert [r['name'] for r in summary['candidates']]==[f"#{r['rank']} {r['name']}" for r in first['ranked'][:3]]
    assert summary['candidates'][2]['experience']=='4 years'
    assert 'stable candidate-ID tie-break' in summary['explanation'][0]
    agent.ask('Increase experience to 5 years','history-summary')
    assert comparison_message(message)==summary
    assert comparison_message('Screen candidates first.') is None
    assert comparison_message('Candidate comparison (same job criteria):\n| Criterion | Candidate |') is None


def test_group_evidence_once_preserves_every_dimension(agent):
    state=agent.ask('Find candidates with React and 5 years total experience; nice-to-have TypeScript','group-evidence')
    skills=next(r for r in state['shortlist'] if r['id']=='candidate_010')['evidence_rubric']['skills']
    groups=grouped_project_evidence(skills)
    assert len([g for g in groups if g['quote']])==1
    assert set(groups[0]['skills'])=={'React','TypeScript'}
    original={(skill,dimension,quote) for skill,detail in skills.items() for dimension,quote in detail['signals'].items()}
    grouped={(skill,dimension,g['quote']) for g in groups for skill,dimensions in g['skills'].items() for dimension in dimensions}
    assert original==grouped
    assert grouped_project_evidence({'React':{'signals':{'application':None}}})==[{'quote':None,'skills':{'React':['application']}}]


def test_trace_chart_execution_order():
    pytest.importorskip('altair')
    chart=node_timing_chart([{'node':'parse_jd','elapsed_ms':0.1},{'node':'extract_requirements','elapsed_ms':12.3},
                             {'node':'parse_jd','elapsed_ms':2.1},{'node':'human_feedback','elapsed_ms':0}])
    assert chart.to_dict()['encoding']['y']['sort']==['1. parse_jd','2. extract_requirements','3. parse_jd','4. human_feedback']
