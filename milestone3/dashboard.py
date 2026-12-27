"""Local-only Streamlit client for the existing LangGraph screening agent."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from dashboard_logic import (
    Workspace, requirements_query, screening_counts, shortlist_table,
    compare_table, experience_label, metric_totals, comparison_message,
    grouped_project_evidence, node_timing_chart,
)
from requirements_engine import SKILLS, EMPTY, canonical_requirements
from resume_index import ROOT

st.set_page_config(page_title='Enterprise AI Engineering | Screening workspace',
                   page_icon=':material/account_tree:', layout='wide')
load_dotenv(ROOT / '.env')
load_dotenv(ROOT / 'milestone2' / 'enterprise-rag-cohere-optimized' / '.env')

# The browser session owns its agent object: never share state using a global resource cache.
if 'workspace' not in st.session_state:
    st.session_state.workspace=None
    st.session_state.workspace_widget_id=uuid.uuid4().hex[:8]


def notify(message: str):
    st.session_state['workspace_notice']=message


def run_query(query: str):
    w=st.session_state.workspace
    if not w:
        notify('Open a workspace first.')
        st.rerun()
    try:
        with st.spinner('Executing LangGraph workflow…'):
            w.ask(query)
    except ValueError as exc:
        notify(str(exc))
    except Exception as exc:
        # Never render a provider exception body (may contain request metadata).
        notify(f'Unable to complete this turn ({type(exc).__name__}). Previous completed state retained when using persistence. Retry or check your local configuration.')
    st.rerun()


def open_workspace(mode: str, session: str, persist: bool):
    try:
        if mode=='cohere' and not os.getenv('COHERE_API_KEY'):
            raise ValueError('Set COHERE_API_KEY through your local environment before opening Cohere mode.')
        with st.spinner('Preparing the synthetic resume index…'):
            new=Workspace(mode,session,persist)
        st.session_state.workspace=new
        st.session_state.workspace_widget_id=uuid.uuid4().hex[:8]
    except ValueError as exc:
        notify(str(exc))
    except Exception as exc:
        notify(f'Workspace could not be opened ({type(exc).__name__}). Check local configuration or runtime permissions.')
    st.rerun()


def status_text(state):
    return {'reviewed':'Reviewed by human','awaiting_feedback':'Awaiting human review',
            'screening':'Screening','idle':'Ready'}.get(state.get('status','idle'),'Ready')


def render_assistant_message(content: str):
    if content.startswith('## Synthetic screening report'):
        lines=content.splitlines()
        overview=[line for line in lines if line.startswith(('Round 1:','Round 2:','Retrieval coverage of mandatory-eligible fixtures:'))]
        if overview:
            st.markdown('\n'.join(f'- {line}' for line in overview))
        with st.expander('Complete evidence report'):
            st.markdown(content)
    elif summary:=comparison_message(content):
        st.markdown('**Candidate comparison**')
        for row in summary['candidates']:
            st.markdown(f"- **{row['name']}** — {row['score']} · {row['experience']} · Mandatory: {row['eligibility']}")
        for explanation in summary['explanation']:
            st.write(explanation)
        st.caption('Use the Compare tab for a full-width view of your current screening results.')
        # Keep the original snapshot accessible even after later criteria changes.
        with st.expander('Original comparison report'):
            st.markdown(content)
    else:
        st.markdown(content)


def render_conversation(state, wid):
    st.subheader('Conversation')
    messages=state.get('messages',[])
    with st.container(height=416 if messages else 215,border=True):
        if not messages:
            st.markdown('**What role are you screening for?**')
            st.write('Describe required and preferred skills, and minimum experience. Refine the criteria or ask for a comparison after the initial screen.')
        if len(messages)>12:
            st.caption(f'Showing the latest 12 of {len(messages)} messages.')
        for msg in messages[-12:]:
            role=msg.get('role')
            if role not in {'user','assistant'}: continue
            with st.chat_message(role):
                if role=='user':
                    st.text(msg.get('content',''))
                else:
                    render_assistant_message(msg.get('content',''))
    prompt=st.chat_input('Ask the screening agent…',key=f'chat-{wid}',max_chars=8000)
    if prompt: run_query(prompt)
    if not state.get('ranked'):
        st.caption('Start with a sample job description')
        a,b=st.columns(2)
        if a.button('React · 3+ years',key=f'example-react-{wid}',width='stretch'):
            run_query('Find me candidates with React and 3+ years experience')
        if b.button('Python · 5+ years',key=f'example-python-{wid}',width='stretch'):
            run_query('Find me candidates with Python and 5 years experience')
    else:
        a,b=st.columns(2)
        if a.button('Compare top 3',key=f'quick-compare-{wid}',width='stretch'):
            run_query('Compare the top 3 matches side by side')
        if b.button('Set total to 5 years',key=f'quick-refine-{wid}',width='stretch'):
            run_query('Set experience to 5 years')


def render_requirements(state,wid):
    req=state.get('requirements') or EMPTY
    # Reset form widget identity only when the active requirements or workspace changes.
    from runtime_store import digest
    form_id=f"{wid}-{digest(canonical_requirements(req))[:12]}"
    with st.expander('Edit job requirements',expanded=not bool(state.get('ranked'))):
        # Widgets intentionally sit outside st.form: changing the required skills
        # can immediately update the available skill-tenure choices. Only Apply
        # criteria executes the graph.
        must=st.multiselect('Required skills',list(SKILLS),default=req['must_have'],
                            key=f'must-{form_id}',placeholder='Select required skills')
        preferred=st.multiselect('Preferred skills',[s for s in SKILLS if s not in must],
                                 default=[s for s in req['nice_to_have'] if s not in must],
                                 key=f'nice-{form_id}',placeholder='Select optional skills')
        years=st.number_input('Minimum total experience (years)',min_value=0,max_value=50,
                              value=req['min_years'],step=1,key=f'years-{form_id}')
        selected=st.multiselect('Require experience in specific skills (optional)',must,
                                default=[s for s in req.get('skill_min_years',{}) if s in must],
                                key=f'tenure-skills-{form_id}',disabled=not bool(must),
                                placeholder='Choose from required skills',
                                help='Total experience and skill-specific experience are separate criteria.')
        tenure={}
        for skill in selected:
            if skill not in must:
                continue
            tenure[skill]=int(st.number_input(f'{skill} minimum experience (years)',min_value=1,max_value=50,
                            value=req.get('skill_min_years',{}).get(skill,1),step=1,
                            key=f'tenure-years-{form_id}-{skill}'))
        if st.button('Apply criteria',type='primary',width='stretch',key=f'apply-{form_id}'):
            try:
                # User input is structured. The adapter still round-trips this
                # internally generated query through the original parser.
                query=requirements_query(must,preferred,int(years),
                                         '; '.join(f'{k}: {v}' for k,v in tenure.items()),
                                         state.get('requirements'))
            except ValueError as exc:
                st.error(str(exc))
            else:
                run_query(query)
        st.caption('Experience-only edits refine the current screening. Other edits replace the job criteria.')


def render_shortlist(state,wid):
    st.subheader('Shortlist')
    req=state.get('requirements')
    if req:
        st.caption('Required: '+(', '.join(req['must_have']) or 'None')+
                   '  •  Preferred: '+(', '.join(req['nice_to_have']) or 'None')+
                   f"  •  Total: {req['min_years']}+ years")
        if req.get('skill_min_years'):
            st.caption('Skill tenure: '+', '.join(f'{k} {v}+ years' for k,v in req['skill_min_years'].items()))
    render_requirements(state,wid)
    if not state.get('shortlist'):
        st.info('No shortlist yet. Submit a job description or apply criteria.')
        return
    only=st.toggle('Show only mandatory-eligible candidates',key=f'eligible-{wid}')
    data=shortlist_table(state,only)
    if data:
        st.dataframe(data,hide_index=True,width='stretch',height=min(410,37*(len(data)+1)),
            column_order=['Rank','Candidate','Score','Eligibility'],
            column_config={
                'Rank':st.column_config.NumberColumn(width='small'),
                'Candidate':st.column_config.TextColumn(width='medium'),
                'Score':st.column_config.ProgressColumn('Score / 100',min_value=0,max_value=100,format='%.1f'),
                'Coverage':st.column_config.NumberColumn(format='%.1f'),
                'Evidence':st.column_config.NumberColumn(format='%.1f'),
            },key=f'shortlist-{wid}')
    else:
        st.warning('No candidate in the shortlist meets all mandatory criteria.')
    st.caption('Scores measure documented evidence coverage, not predicted performance. Eligibility takes precedence; ineligible rows can appear when fewer than ten qualify.')
    if state.get('changes'):
        with st.expander('Changes since the previous refinement'):
            st.write(f"{len(state['changes'])} candidates changed rank or score.")
            rows=[{'Candidate':r['name'],'Previous rank':r['from_rank'],'Current rank':r['to_rank'],
                   'Previous score':r['from_score'],'Current score':r['to_score'],
                   'New gaps':', '.join(r['new_gaps']) or '—'}
                  for r in state['changes'] if r['from_rank']<=10 or r['to_rank']<=10]
            st.dataframe(rows,hide_index=True,width='stretch')
    a,b=st.columns(2)
    if a.button('Mark report reviewed',type='primary',disabled=state.get('status')=='reviewed',
                key=f'approve-{wid}',width='stretch'):
        run_query('Approve')
    b.download_button('Download report',state['report'],file_name='synthetic-screening-report.md',
                      mime='text/markdown',key=f'download-{wid}',on_click='ignore',width='stretch')
    st.caption('Human review only. No hiring action is taken.')


def render_evidence(state,wid):
    ranked=state.get('shortlist',[])
    if not ranked:
        st.info('Screen candidates to inspect project evidence.')
        return
    ids=[r['id'] for r in ranked]
    lookup={r['id']:r for r in ranked}
    cid=st.selectbox('Candidate',ids,format_func=lambda i:f"#{lookup[i]['rank']} · {lookup[i]['name']}",key=f'evidence-{wid}')
    row=lookup[cid]
    a,b,c=st.columns(3,border=True)
    a.metric('Match score',f"{row['score']:.1f}/100")
    b.metric('Criteria coverage',f"{row['coverage_score']:.1f}/100")
    evidence=row['evidence_score']
    c.metric('Project evidence depth',f'{evidence:.1f}/100' if evidence is not None else 'N/A')
    st.write(row['recommendation'])
    st.caption(f"Source: {row['source']} · Total experience evidence: {experience_label(row)}")
    left,right=st.columns(2)
    with left:
        st.markdown('#### Criteria evidence')
        st.dataframe([{'Criterion':c['criterion'],'Status':c['status'],'Verbatim evidence':c.get('quote') or 'Not evidenced'}
                       for c in row['criteria']],hide_index=True,width='stretch',height='auto')
        st.markdown('#### Strengths and gaps')
        st.write('**Strengths:** '+(', '.join(row['strengths']) or 'None evidenced'))
        st.write('**Gaps:** '+(', '.join(row['gaps']) or 'None'))
    with right:
        st.markdown('#### Project evidence rubric')
        skills=row['evidence_rubric']['skills']
        for skill,detail in skills.items():
            st.write(f"**{skill}** — {detail['score']}/100")
            st.progress(detail['score']/100)
        for group in grouped_project_evidence(skills):
            with st.container(border=True):
                st.write(group['quote'] or 'Not evidenced')
                for skill,dimensions in group['skills'].items():
                    st.caption(f"{skill}: "+', '.join(d.replace('_',' ').title() for d in dimensions))
    if row.get('improvement_suggestions'):
        st.markdown('#### Evidence to verify')
        for suggestion in row['improvement_suggestions']: st.write('• '+suggestion)
    selection=row.get('review_selection')
    if selection:
        st.info(f"Review focus: {selection['focus'].title()} · {selection['anchor']['skill']} (see project evidence above)")
    if st.button('Generate interview questions',type='primary',key=f'interview-{wid}'):
        run_query(f'Generate interview questions for {cid}')
    if state.get('intent')=='questions' and state.get('query','').find(cid)!=-1:
        st.markdown(state.get('response',''))


def render_comparison(state,wid):
    ranked=state.get('ranked',[])
    if not ranked:
        st.info('Screen candidates before comparing them.')
        return
    lookup={r['id']:r for r in ranked}
    from runtime_store import digest
    selection_key=f"comparison-{wid}-{digest(canonical_requirements(state['requirements']))[:12]}"
    selected=st.multiselect('Select candidates to compare',list(lookup),
        default=[r['id'] for r in ranked[:3]],
        format_func=lambda i:f"#{lookup[i]['rank']} {lookup[i]['name']}",
        max_selections=5,key=selection_key)
    if len(selected)<2:
        st.info('Select at least two candidates.')
        return
    st.dataframe(compare_table([lookup[i] for i in selected]),hide_index=True,width='stretch',height='auto')
    if st.button('Explain comparison with agent',type='primary',key=f'explain-{wid}'):
        run_query('Compare '+' and '.join(selected))
    if state.get('intent')=='compare':
        summary=comparison_message(state.get('response',''))
        if summary and [r['name'] for r in summary['candidates']]==[f"#{lookup[i]['rank']} {lookup[i]['name']}" for i in selected]:
            for explanation in summary['explanation']:
                st.write(explanation)
    st.caption('Equal scores and eligibility are ordered by stable candidate ID, not implied preference.')


def render_operations(workspace,state,wid):
    data=workspace.metrics()
    totals=metric_totals(data)
    st.subheader('Session telemetry')
    a,b,c,d=st.columns(4,border=True)
    a.metric('Completed turns',totals['turns'])
    b.metric('Provider attempts',totals['attempts'])
    c.metric('Provider failures',totals['failures'])
    d.metric('Retrieval cache hits',totals['cache_hits'])
    st.caption('Provider attempts are counted separately from startup. No token or monetary costs are inferred.')
    if data:
        latest=data[-1]
        st.markdown('#### Latest turn')
        a,b,c=st.columns(3)
        a.metric('Wall time',f"{latest['elapsed_ms']:.2f} ms")
        b.metric('Provider request time',f"{latest['provider_request_ms']:.2f} ms")
        c.metric('Provider attempts',latest['provider_attempts'])
        st.write(f"**Retrieval:** {latest.get('retrieval_cache_layer') or 'Not executed'}  ·  **Review:** {latest.get('review_mode') or 'Not executed'}")
        st.altair_chart(node_timing_chart(latest['nodes']),width='stretch')
        with st.expander('Structured trace'):
            st.json(latest)
        if len(data)>1:
            st.markdown('#### Session latency by turn')
            series=[{'Turn':i+1,'Elapsed milliseconds':m['elapsed_ms']} for i,m in enumerate(data)]
            st.line_chart(series,x='Turn',y='Elapsed milliseconds',color='#087F75')
        st.download_button('Download telemetry JSON',json.dumps(data,indent=2),file_name='session-telemetry.json',
                           mime='application/json',key=f'telemetry-{wid}',on_click='ignore')
    else:
        st.info('Telemetry will appear after the first conversation turn.')
    st.divider()
    st.markdown('#### Startup indexing')
    st.dataframe([workspace.startup],hide_index=True,width='stretch')
    with st.expander('Verified cold vs. warm benchmark · live Cohere on macOS'):
        benchmark=json.loads((Path(__file__).with_name('live_benchmark.json')).read_text())
        fields=[('Startup','startup_ms'),('Screening','screening_ms'),('Evidence review','review_ms')]
        chart=[{'Operation':label,'Cold (ms)':benchmark['cold'][key],'Warm (ms)':benchmark['warm'][key]} for label,key in fields]
        st.bar_chart(chart,x='Operation',y=['Cold (ms)','Warm (ms)'],stack=False,color=['#94A3B8','#087F75'])
        a,b=st.columns(2)
        cold_attempts=benchmark['cold']['startup_provider_attempts']+benchmark['cold']['screening_provider_attempts']
        warm_attempts=benchmark['warm']['startup_provider_attempts']+benchmark['warm']['screening_provider_attempts']
        a.metric('Cold provider attempts',cold_attempts)
        b.metric('Warm provider attempts',warm_attempts,delta=f'{100*(cold_attempts-warm_attempts)/cold_attempts:.0f}% fewer',delta_color='normal')
        st.caption(benchmark['scope'])
    with st.expander('LangGraph state machine'):
        st.image(str(Path(__file__).with_name('state_machine.svg')),width='stretch')


with st.sidebar:
    st.markdown('### Enterprise AI Engineering')
    st.caption('LangGraph · RAG · human review')
    current=st.session_state.workspace
    if current:
        st.markdown('#### Active conversation')
        st.write(f'**{current.session}**')
        st.caption(('Cohere live' if current.mode=='cohere' else 'Offline')+' · '+('Persistent' if current.persist else 'In memory'))
        st.caption(f"Index: {current.startup['vector_cache_hits']}/{current.startup['documents']} cached vectors")
        st.caption(f"Startup: {current.startup['elapsed_ms']:.0f} ms · {current.startup['provider_attempts']} provider attempts")
    with st.expander('Open or switch workspace',expanded=not bool(current)):
        with st.form('open-workspace'):
            mode=st.radio('Execution mode',['offline','cohere'],index=0,
                          format_func=lambda m:'Offline · local' if m=='offline' else 'Cohere · live API')
            session=st.text_input('Conversation ID',value='dashboard-demo',max_chars=80)
            persist=st.checkbox('Remember conversation on disk',value=False,
                               help='Opt in to storing synthetic conversation/report data and cache in private, unencrypted local SQLite.')
            submitted=st.form_submit_button('Open workspace',type='primary',width='stretch')
        st.caption('Reuse a conversation ID to restore a persistent session. Enter synthetic data only.')
    if submitted:
        open_workspace(mode,session,persist)
    if current and st.button('Close workspace',width='stretch'):
        st.session_state.workspace=None
        st.session_state.workspace_widget_id=uuid.uuid4().hex[:8]
        st.rerun()

st.title('Talent screening workspace')
st.caption('Evidence-based screening for 100 fictional resumes. Human review required; not a production hiring system.')
if notice:=st.session_state.pop('workspace_notice',None):
    st.warning(notice)

workspace=st.session_state.workspace
if not workspace:
    st.info('Open an offline or Cohere workspace from the sidebar to start.')
    st.markdown('### Screening workflow')
    a,b,c=st.columns(3,border=True)
    a.markdown('**Screening**')
    a.write('Define job criteria and review evidence coverage across the full synthetic corpus.')
    b.markdown('**Evidence review**')
    b.write('Compare candidates and generate questions grounded in resume excerpts.')
    c.markdown('**Human review**')
    c.write('Review the report, refine requirements or export the evidence for assessment.')
    st.stop()
try:
    state=workspace.refresh()
except Exception as exc:
    st.error(f'Unable to read the saved conversation ({type(exc).__name__}). Reopen a valid session.')
    st.stop()
wid=st.session_state.workspace_widget_id
counts=screening_counts(state)
a,b,c,d=st.columns(4,border=True)
a.metric('Resumes screened',counts['screened'])
b.metric('Mandatory eligible',counts['eligible'])
c.metric('Shortlist size',counts['shortlisted'])
d.markdown('**Review status**')
d.write(status_text(state))
if counts['eligible']:
    st.caption(f"RAG context covered {counts['retrieved_eligible']}/{counts['eligible']} eligible candidates. Full-corpus eligibility scan remains authoritative.")
tabs=st.tabs(['Screening','Candidate evidence','Compare','Observability'])
with tabs[0]:
    left,right=st.columns([5,6],gap='large')
    with left: render_conversation(state,wid)
    with right: render_shortlist(state,wid)
with tabs[1]: render_evidence(state,wid)
with tabs[2]: render_comparison(state,wid)
with tabs[3]: render_operations(workspace,state,wid)
