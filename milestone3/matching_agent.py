"""Stateful LangGraph resume screening demo. All people in this dataset are fictional."""
from __future__ import annotations
import argparse
import json
import os
import re
import time
import uuid
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from agent_state import AgentState
from agent_tools import AgentTools
from resume_index import ResumeIndex, ROOT, load_candidates, resume_identity
from ranking_engine import rank_candidates, deep_analyze, rank_changes
from requirements_engine import mentioned_skills, canonical_requirements, DISALLOWED
from generate_resumes import CORPUS_REL
from pathlib import Path
from runtime_store import RuntimeStore, digest, source_revision, validate_session


def route_intent(query: str, state: AgentState) -> str:
    q = query.strip().lower()
    if DISALLOWED.search(query):
        return 'screen'  # reject through validated requirements extraction
    if re.match(r'^(approve|accept|finish|done|finalize)\b', q):
        return 'approve'
    if 'compare' in q or re.search(r'\bwhy\b.*\b(rank|higher|lower|above|below)', q):
        return 'compare'
    if 'interview question' in q or 'screening question' in q:
        return 'questions'
    if re.match(r'^(list|show)\s+(?:all\s+)?resumes\b', q):
        return 'list_files'
    if re.match(r'^(read|show)\s+resume\b', q):
        return 'read_file'
    if re.match(r'^search\s+resumes?\s+for\b', q):
        return 'search_files'
    if re.match(r'^save\s+(?:the\s+)?report\b', q):
        return 'save'
    if (re.search(r'\b(?:find|screen|match|looking for|search|role|requirements|job description|new job|new search)\b', q)
            or mentioned_skills(query) or re.search(r'\b\d+\s*\+?\s*(?:years?|yrs?)\b', q)
            or re.search(r'\b(?:remove|drop)\s+(?:the\s+)?(?:minimum\s+)?experience\b', q)):
        if state.get('requirements') and not re.search(r'\b(?:new job|new search|start over|reset|find me candidates|find candidates|job description)\b', q):
            return 'refine'
        return 'screen'
    return 'help'


def select_ids(query: str, ranked: list[dict], default_top: int = 0) -> list[str]:
    top = re.search(r'\btop\s+(\d{1,3})\b', query, re.I)
    if top:
        return [r['id'] for r in ranked[:min(10, int(top.group(1)))]]
    found = []
    for row in ranked:
        name = row['name']
        terms = [row['id'], name, name.split()[0] if not name.startswith('Candidate ') else name]
        positions = [m.start() for term in terms if (m := re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', query, re.I))]
        if positions:
            found.append((min(positions), row['id']))
    return [i for _, i in sorted(found)] if found else [r['id'] for r in ranked[:default_top]]


def render_report(state: AgentState) -> str:
    req = state['requirements']
    rows = state['shortlist']
    eligible = sum(r['eligible'] for r in state['ranked'])
    retrieved = {r['id'] for r in state['retrieval']['hits']}
    retrieved_eligible = sum(r['eligible'] and r['id'] in retrieved for r in state['ranked'])
    skill_tenure = ', '.join(f'{k}: {v}+ years' for k,v in req.get('skill_min_years',{}).items()) or 'None'
    result = [f'## Synthetic screening report — {len(state["ranked"])} resumes',
              f'Must-have: {", ".join(req["must_have"]) or "None"} | Nice-to-have: {", ".join(req["nice_to_have"]) or "None"} | Minimum total experience: {req["min_years"]} years | Skill tenure: {skill_tenure}',
              f'Round 1: {len(state["ranked"])} evaluated; {eligible} meet all stated mandatory criteria. RAG retrieved {len(state["retrieval"]["hits"])} context records ({state["retrieval"]["mode"]}).',
              f'Retrieval coverage of mandatory-eligible fixtures: {retrieved_eligible}/{eligible} (context only; never an eligibility gate).',
              f'Round 2: evidence review of top {len(rows)} ({state.get("review_mode","deterministic")}). Round 3: non-binding screening recommendations.', '']
    for r in rows:
        result += [f'### #{r["rank"]} {r["name"]} — {r["score"]:.2f}/100', f'{r["recommendation"]} | Source: {r["source"]}',
                   f'Criteria coverage: {r["coverage_score"]:.2f}/100 | Evidence depth: {r["evidence_score"] if r["evidence_score"] is not None else "n/a"}/100',
                   f'Strengths: {", ".join(r["strengths"]) or "None evidenced"}', f'Gaps: {", ".join(r["gaps"]) or "None"}']
        for c in r['criteria']:
            quote = f' — resume evidence: “{c["quote"]}”' if c['quote'] else ''
            result.append(f'- {c["criterion"]}: {c["status"]}{quote}')
        result.append('Hybrid retrieval: ' + ('returned this candidate' if r['retrieved_by_rag'] else 'not in the top-20 retrieval context; still fully screened'))
        for skill, quotes in r['project_evidence'].items():
            result.append(f'- Project evidence for {skill}: ' + (' | '.join(quotes) if quotes else 'Skill listed; practical application not evidenced. Verify at interview.'))
        for skill, detail in r['evidence_rubric']['skills'].items():
            awarded = ', '.join(k.replace('_',' ') for k,q in detail['signals'].items() if q) or 'none'
            result.append(f'- Evidence depth for {skill}: {detail["score"]}/100 (documented signals: {awarded})')
        if r.get('review_selection'):
            a=r['review_selection']['anchor']
            result.append(f'- Review focus ({r["review_selection"]["focus"]}): “{a["quote"]}”')
        if r['improvement_suggestions']:
            result += ['Verification / improvement: ' + ' '.join(r['improvement_suggestions'])]
        result.append('')
    if not eligible:
        result += ['No candidate meets every mandatory criterion on available evidence. Do not treat the top-ranked candidates as qualified automatically.', '']
    if state.get('previous_requirements'):
        result += [f'Previous criteria: {json.dumps(state["previous_requirements"], ensure_ascii=False)}',
                   f'Rank or score changed for {len(state.get("changes", []))} candidates. The same corpus and rubric were used.']
        for c in [c for c in state.get('changes', []) if c['to_rank'] <= 10 or c['from_rank'] <= 10][:20]:
            result.append(f'- {c["name"]}: #{c["from_rank"]} → #{c["to_rank"]}; score {c["from_score"]:.2f} → {c["to_score"]:.2f}; new gaps: {", ".join(c["new_gaps"]) or "none"}; resolved: {", ".join(c["resolved_gaps"]) or "none"}.')
    result += ['', 'Fictional demo only. Evidence gaps are not proof of inability. Interview and verify evidence before making any hiring decision.']
    return '\n'.join(result)


def session_namespace(mode, retrieval_namespace):
    return digest([retrieval_namespace,mode,
            os.getenv('COHERE_CHAT_MODEL','command-a-03-2025') if mode=='cohere' else 'offline',
            source_revision([Path(__file__).with_name(f) for f in ['matching_agent.py','agent_tools.py','agent_state.py','requirements_engine.py','ranking_engine.py','evidence_review.py']])])


class MatchingAgent:
    def __init__(self, mode='offline', index=None, model_json=None, store=None):
        self.store=store
        self.index = index or ResumeIndex(mode,store=store)
        self.tools = AgentTools(self.index, model_json=model_json,store=store)
        # A completed-turn snapshot is portable across processes, but not incompatible
        # corpus/model/rubric revisions. No credentials participate in its identity.
        self.namespace=session_namespace(self.index.mode,self.index.retrieval_namespace)
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)

        def timed(name, fn):
            def node(state):
                start = time.perf_counter()
                update = fn(state)
                trace = update.pop('trace', state.get('trace', []))
                return {**update, 'trace': [*trace, {'node': name, 'elapsed_ms': round((time.perf_counter()-start)*1000, 2)}]}
            return node

        def parse(state):
            q = state['query']
            intent=route_intent(q,state)
            decision='rule_router'
            if intent=='help' and self.tools.model_json is not None:
                intent=self.tools.classify_intent(q,state.get('requirements'))
                decision='constrained_intent_fallback'
            return {'intent':intent,'messages':[*state.get('messages',[]),{'role':'user','content':q}],
                    'response':'','trace':[],'decision':decision}

        def extract(state):
            try:
                req = self.tools.extract_requirements(state['query'], state.get('requirements') if state['intent']=='refine' else None)
            except ValueError as e:
                return {'intent': 'help', 'response': f'Please clarify: {e}'}
            except Exception as e:
                return {'intent':'help','response':f'Requirement extraction unavailable ({type(e).__name__}); retry. Prior report retained.'}
            if state.get('report') and state.get('requirements') and canonical_requirements(req)==canonical_requirements(state['requirements']):
                return {'intent':'unchanged','pending_requirements':None,'changes':[],
                        'response':'Requirements unchanged. Existing shortlist retained; retrieval, ranking and deep review skipped.',
                        'decision':'reused_unchanged_requirements'}
            return {'pending_requirements':req}

        def search(state):
            req=state['pending_requirements']
            q=' '.join(sorted(req['must_have'])+sorted(req['nice_to_have'])+
                       ([f'{req["min_years"]} years total experience'] if req['min_years'] else [])+
                       [f'{v} years {k} experience' for k,v in sorted(req['skill_min_years'].items())])
            try:
                retrieval=self.tools.rag_search(q)
            except Exception as e:
                return {'intent':'help','pending_requirements':None,'response':f'Retrieval unavailable ({type(e).__name__}); retry. Prior report retained.'}
            return {'retrieval':retrieval,'requirements':req,'pending_requirements':None,
                    'previous_requirements':state.get('requirements') if state['intent']=='refine' else None,
                    'previous_ranks':state.get('ranked',[]) if state['intent']=='refine' else [],
                    'status':'screening'}

        def rank(state):
            ranked = rank_candidates(self.index.candidates, state['requirements'])
            return {'ranked': ranked, 'shortlist': ranked[:10], 'changes': rank_changes(state.get('previous_ranks', []), ranked)}

        def deep(state):
            reviewed=deep_analyze(state['shortlist'],self.index.by_id,{r['id'] for r in state['retrieval']['hits']})
            rows,mode=self.tools.review(reviewed)
            return {'shortlist':rows,'review_mode':mode}

        def report(state):
            output = render_report(state)
            return {'report': output, 'response': output, 'status': 'awaiting_feedback'}

        def action(state):
            q, intent, ranked = state['query'], state['intent'], state.get('ranked', [])
            try:
                if intent == 'compare':
                    default=3 if re.search(r'\b(?:top|best|shortlist)\b',q,re.I) else 0
                    text = self.tools.compare_candidates(select_ids(q, ranked, default), ranked) if ranked else 'Screen candidates first.'
                elif intent == 'questions':
                    ids = select_ids(q, ranked)
                    text = self.tools.generate_interview_questions(ids[0], ranked) if len(ids)==1 else 'Specify exactly one candidate name or ID.'
                elif intent == 'list_files':
                    files = self.tools.list_files() + self.tools.list_files(CORPUS_REL)
                    text = f'{len(files)} synthetic resumes. First 10: ' + ', '.join(f['name'] for f in files[:10])
                elif intent == 'read_file':
                    ids = select_ids(q, [{'id': c.id, 'name': c.name} for c in self.index.candidates])
                    text = self.tools.read_file(self.index.by_id[ids[0]].source)['content'] if len(ids)==1 else 'Specify exactly one candidate name or ID.'
                elif intent == 'search_files':
                    keyword = re.sub(r'^search\s+resumes?\s+for\s*', '', q, flags=re.I).strip()
                    if not keyword or len(keyword)>80:
                        raise ValueError('Specify a short job-related keyword.')
                    hits = [c.id for c in self.index.candidates if self.tools.search_in_file(c.source, keyword).get('found')]
                    text = f'{len(hits)} normalized evidence matches: ' + ', '.join(hits)
                elif intent == 'save':
                    if not state.get('report'):
                        text = 'Generate a report first.'
                    else:
                        result = self.tools.write_file(f'milestone3/outputs/report_{uuid.uuid4().hex[:8]}.md', state['report'])
                        text = f'Saved {result["filepath"]}' if result['success'] else 'Report was not saved.'
                else:
                    text = state.get('response') or 'Try: Find candidates with React and 3+ years experience; compare the top 3; why did John rank higher than Jane; screening questions for Candidate 009; increase experience to 5 years; approve.'
            except ValueError as e:
                text = str(e)
            return {'response': text}

        def feedback(state):
            response = state.get('response', '')
            status = state.get('status', 'idle')
            if state['intent'] == 'approve':
                if not state.get('report'):
                    response = 'Generate a report before approving the shortlist.'
                else:
                    response = 'Human feedback recorded. Shortlist review completed; no hiring action was taken.'
                    status = 'reviewed'
            elif state['intent'] in {'screen', 'refine'} and state.get('report'):
                response += '\n\nYou can compare, ask about evidence, refine criteria, or approve the screening report.'
            return {'response': response, 'status': status, 'feedback': state['query'] if state['intent'] in {'refine', 'approve'} else state.get('feedback', ''),
                    'messages': [*state.get('messages', []), {'role': 'assistant', 'content': response}]}

        for name, fn in [('parse_jd', parse), ('extract_requirements', extract), ('search_resumes', search), ('rank_candidates', rank),
                         ('deep_analysis', deep), ('generate_report', report), ('tool_action', action), ('human_feedback', feedback)]:
            g.add_node(name, timed(name, fn))
        g.add_edge(START, 'parse_jd')
        g.add_conditional_edges('parse_jd', lambda s: 'extract' if s['intent'] in {'screen','refine'} else 'feedback' if s['intent']=='approve' else 'action',
                                {'extract':'extract_requirements','feedback':'human_feedback','action':'tool_action'})
        g.add_conditional_edges('extract_requirements',lambda s: 'action' if s['intent']=='help' else 'feedback' if s['intent']=='unchanged' else 'search', {'action':'tool_action','feedback':'human_feedback','search':'search_resumes'})
        g.add_conditional_edges('search_resumes',lambda s:'feedback' if s['intent']=='help' else 'rank',{'feedback':'human_feedback','rank':'rank_candidates'}); g.add_edge('rank_candidates','deep_analysis'); g.add_edge('deep_analysis','generate_report')
        g.add_edge('generate_report','human_feedback'); g.add_edge('tool_action','human_feedback'); g.add_edge('human_feedback',END)
        return g.compile(checkpointer=None if self.store else InMemorySaver())

    def ask(self, query: str, thread_id='local-demo') -> AgentState:
        if not query.strip() or len(query)>8000:
            raise ValueError('Enter a non-empty query up to 8,000 characters.')
        validate_session(thread_id)
        from cohere_client import telemetry
        calls = []
        trace_id=uuid.uuid4().hex
        started=time.perf_counter()
        revision, snapshot = self.store.load_session(self.namespace,thread_id) if self.store else (0,{})
        token = telemetry.set(calls)
        try:
            state = self.graph.invoke({**snapshot,'query': query}, config={'configurable': {'thread_id': thread_id}})
        finally:
            telemetry.reset(token)
        state['provider_calls'] = calls
        nodes={n['node'] for n in state['trace']}
        metrics={'trace_id':trace_id,'elapsed_ms':round((time.perf_counter()-started)*1000,2),
                 'provider_attempts':len(calls),'provider_failures':sum(c['status']!='ok' for c in calls),
                 'provider_request_ms':round(sum(c['request_ms'] for c in calls),2),
                 'provider_wait_ms':round(sum(c['wait_ms'] for c in calls),2),
                 'operations':{op:sum(c['operation']==op for c in calls) for op in ['chat','embed','rerank']},
                 'nodes':state['trace'],'decision':state.get('decision',''),
                 'retrieval_cache_layer':state.get('retrieval',{}).get('cache_layer') if 'search_resumes' in nodes else None,
                 'review_mode':state.get('review_mode') if 'deep_analysis' in nodes else None,
                 'resumed_revision':revision}
        if self.store:
            # Only a successfully completed graph turn is durable. Metrics omit
            # raw query, prompt, document text, candidate names, and credentials.
            snapshot={k:v for k,v in state.items() if k not in {'provider_calls','trace'}}
            self.store.save_turn(self.namespace,thread_id,revision,snapshot,metrics)
        state['turn_metrics']=metrics
        return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['offline','cohere'], default='offline')
    p.add_argument('--query', '-q', action='append', help='Repeat for multiple conversational turns.')
    p.add_argument('--trace', action='store_true')
    p.add_argument('--persist', action='store_true', help='Opt in to private local SQLite cache and completed-turn snapshots.')
    p.add_argument('--session', default='local-demo', help='Local conversation ID; use a different ID for a new conversation.')
    p.add_argument('--metrics', action='store_true', help='Print persisted per-turn metrics for this session and exit.')
    p.add_argument('--reset-session', action='store_true', help='Delete this session snapshot and metrics, keeping reusable caches.')
    args = p.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env'); load_dotenv(ROOT / 'milestone2' / 'enterprise-rag-cohere-optimized' / '.env')
    if args.mode == 'cohere' and not (args.metrics or args.reset_session) and not os.getenv('COHERE_API_KEY'):
        p.error('COHERE_API_KEY must be set locally; never commit it.')
    validate_session(args.session)
    if (args.metrics or args.reset_session) and not args.persist:
        p.error('--metrics and --reset-session require --persist.')
    if args.metrics and args.reset_session:
        p.error('Choose metrics or reset-session, not both.')
    store=RuntimeStore(ROOT/'milestone3'/'.runtime') if args.persist else None
    # Inspect/reset locally without creating an index or calling a provider.
    if args.metrics or args.reset_session:
        namespace=session_namespace(args.mode,resume_identity(args.mode,load_candidates())[2])
        if args.metrics:
            print(json.dumps(store.metrics(namespace,args.session),indent=2))
        else:
            store.clear_session(namespace,args.session)
            print('Session cleared. Reusable caches retained.')
        return
    from cohere_client import telemetry
    startup_calls=[]
    token=telemetry.set(startup_calls)
    try:
        agent = MatchingAgent(args.mode,store=store)
    finally:
        telemetry.reset(token)
    if args.trace:
        print('Startup:',json.dumps({**agent.index.startup_metrics,'provider_attempts':len(startup_calls),
                                     'provider_calls':startup_calls},indent=2))
    if args.persist:
        revision,_=store.load_session(agent.namespace,args.session)
        print(f'Local persistence enabled · session {args.session} · snapshot revision {revision}')
    print(f'Enterprise AI Engineering · Synthetic resume screening · {args.mode} · 100 resumes')
    def run(q):
        try:
            state = agent.ask(q,args.session)
            print(state['response'])
            if args.trace:
                print('Execution trace:', json.dumps(state['trace'], indent=2))
                print('Decision:', state.get('decision',''))
                if 'search_resumes' in [n['node'] for n in state['trace']]:
                    print('Retrieval cache hit:', state.get('retrieval',{}).get('cache_hit','unavailable'))
                print('Provider calls:', json.dumps(state['provider_calls'], indent=2))
                print('Turn metrics:',json.dumps(state['turn_metrics'],indent=2))
        except (ValueError, RuntimeError) as e:
            print('Unable to complete screening:', str(e))
    if args.query:
        for q in args.query:
            print('\nYou:', q); run(q)
    else:
        while True:
            try:
                q = input('\nYou (exit to quit): ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {'exit','quit'}:
                break
            if not q:
                continue
            run(q)


if __name__ == '__main__':
    main()
