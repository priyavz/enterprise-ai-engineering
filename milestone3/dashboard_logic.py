"""Presentation adapter. It never ranks candidates or implements agent tools."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from matching_agent import MatchingAgent, ROOT
from requirements_engine import canonical_requirements, extract_requirements, validate
from runtime_store import RuntimeStore, validate_session

RUNTIME_DIR = ROOT / 'milestone3' / '.runtime'


def requirements_query(must: list[str], preferred: list[str], years: int,
                       tenure_text: str, previous: dict | None = None) -> str:
    """Translate the structured form into verified natural-language agent input."""
    if set(must) & set(preferred):
        raise ValueError('Put each skill in either required or preferred, not both.')
    tenure = {}
    for entry in tenure_text.split(';'):
        if not entry.strip():
            continue
        parts = entry.split(':')
        if len(parts) != 2 or not parts[1].strip().isdigit():
            raise ValueError('Use skill tenure as Skill: years; e.g. React: 3; TypeScript: 2.')
        name, duration = parts[0].strip(), int(parts[1].strip())
        if name in tenure:
            raise ValueError('Enter each skill tenure only once.')
        tenure[name] = duration
    req = validate({'must_have':must, 'nice_to_have':preferred, 'min_years':years, 'skill_min_years':tenure})
    if not must and not preferred and not years:
        raise ValueError('Specify at least one skill or a minimum experience threshold.')
    # Preserve the graph's iterative refinement path for a total-only edit.
    if previous:
        old = {**previous, 'min_years':years}
        if canonical_requirements(old) == canonical_requirements(req):
            return f'Set experience to {years} years'
    mandatory = [f'{skill}: {tenure[skill]} years' if skill in tenure else skill for skill in must]
    fields = []
    if mandatory:
        fields.append('must-have: ' + ', '.join(mandatory))
    if years:
        fields.append(f'{years} years total experience')
    if preferred:
        fields.append('nice-to-have: ' + ', '.join(preferred))
    query = 'New search: ' + '; '.join(fields)
    # Form serialization must round-trip through the application's parser.
    if canonical_requirements(extract_requirements(query)) != canonical_requirements(req):
        raise ValueError('Could not express these criteria unambiguously. Use the conversational interface.')
    return query


def experience_label(row: dict) -> str:
    if row.get('years') is None:
        return 'Not evidenced'
    return ('At least ' if row.get('years_is_lower_bound') else '') + f'{row["years"]} years'


def shortlist_table(state: dict, eligible_only: bool=False) -> list[dict]:
    return [{'Rank':r['rank'], 'Candidate':r['name'], 'Score':r['score'],
             'Coverage':r['coverage_score'], 'Evidence':r['evidence_score'],
             'Experience':experience_label(r),
             'Eligibility':'Met' if r['eligible'] else 'Not fully evidenced'}
            for r in state.get('shortlist',[]) if not eligible_only or r['eligible']]


def screening_counts(state: dict) -> dict:
    ranked=state.get('ranked',[])
    hit_ids={r['id'] for r in state.get('retrieval',{}).get('hits',[])}
    eligible=[r for r in ranked if r['eligible']]
    return {'screened':len(ranked), 'eligible':len(eligible), 'shortlisted':len(state.get('shortlist',[])),
            'retrieved_eligible':sum(r['id'] in hit_ids for r in eligible)}


def compare_table(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    result=[]
    def add(label,values):
        result.append({'Criterion':label, **{f"#{r['rank']} {r['name']}":v for r,v in zip(rows,values)}})
    add('Score',[f'{r["score"]:.2f}/100' for r in rows])
    add('Criteria coverage',[f'{r["coverage_score"]:.2f}/100' for r in rows])
    add('Evidence depth',[f'{r["evidence_score"]:.2f}/100' if r['evidence_score'] is not None else 'Not applicable' for r in rows])
    add('Total experience',[experience_label(r) for r in rows])
    add('Mandatory eligibility',['Met' if r['eligible'] else 'Not fully evidenced' for r in rows])
    for criterion in rows[0]['criteria']:
        label=criterion['criterion']
        add(label,[next((c['status'] for c in r['criteria'] if c['criterion']==label),'Not evaluated') for r in rows])
    for skill in rows[0]['evidence_rubric']['skills']:
        add(f'{skill} project evidence',[f"{r['evidence_rubric']['skills'][skill]['score']}/100" for r in rows])
    add('Recommendation',[r['recommendation'] for r in rows])
    add('Source',[r['source'] for r in rows])
    return result


def comparison_message(content: str) -> dict | None:
    """Summarize the stored tool output, not today's potentially changed rankings."""
    if not content.startswith('Candidate comparison (same job criteria):'):
        return None
    table=[line.strip('|').split('|') for line in content.splitlines() if line.startswith('|')]
    if len(table)<3:
        return None
    table=[[value.strip() for value in line] for line in table]
    headers=table[0]
    if headers[0]!='Criterion' or len(headers)<2 or any(len(line)!=len(headers) for line in table):
        return None
    lookup={line[0]:line[1:] for line in table[2:]}
    needed=('Score','Total experience evidence','Mandatory criteria')
    if any(key not in lookup for key in needed):
        return None
    return {'candidates':[{'name':name,'score':lookup['Score'][i],
                           'experience':lookup['Total experience evidence'][i],
                           'eligibility':lookup['Mandatory criteria'][i]}
                          for i,name in enumerate(headers[1:])],
            'explanation':[line for line in content.splitlines() if line.startswith('Why ')]}


def grouped_project_evidence(skills: dict) -> list[dict]:
    """Group a verbatim source excerpt once, retaining each skill and dimension."""
    groups={}
    for skill,detail in skills.items():
        for dimension,quote in detail['signals'].items():
            groups.setdefault(quote,{}).setdefault(skill,[]).append(dimension)
    return [{'quote':quote,'skills':mapping} for quote,mapping in groups.items()]


def node_timing_chart(nodes: list[dict]):
    """Label each occurrence with its execution position; repeated nodes stay distinct."""
    import altair as alt
    import pandas as pd
    records=[{'step':f"{i+1}. {node['node']}",'elapsed_ms':node['elapsed_ms']}
             for i,node in enumerate(nodes)]
    return alt.Chart(pd.DataFrame(records,columns=['step','elapsed_ms'])).mark_bar(color='#087F75').encode(
        y=alt.Y('step:N',sort=[r['step'] for r in records],title=None,axis=alt.Axis(labelLimit=260)),
        x=alt.X('elapsed_ms:Q',title='Elapsed milliseconds'),
        tooltip=[alt.Tooltip('step:N',title='Execution step'),alt.Tooltip('elapsed_ms:Q',title='Elapsed ms',format='.2f')],
    ).properties(height=max(150,32*len(records)))


def metric_totals(metrics: list[dict]) -> dict:
    return {'turns':len(metrics),
            'attempts':sum(m['provider_attempts'] for m in metrics),
            'failures':sum(m['provider_failures'] for m in metrics),
            'cache_hits':sum(m.get('retrieval_cache_layer') in {'memory','disk'} for m in metrics)}


class Workspace:
    """One browser-session instance. Persistent state intentionally uses the CLI's namespace."""
    def __init__(self, mode: str, session: str, persist: bool, runtime_dir: Path | None=None):
        from cohere_client import telemetry
        validate_session(session)
        self.mode=mode
        self.session=session
        self.persist=persist
        self.store=RuntimeStore(runtime_dir or RUNTIME_DIR) if persist else None
        calls=[]
        token=telemetry.set(calls)
        try:
            self.agent=MatchingAgent(mode=mode,store=self.store)
        finally:
            telemetry.reset(token)
        self.startup={**self.agent.index.startup_metrics, 'provider_attempts':len(calls)}
        self.state:dict[str, Any]={}
        self.revision=0
        self._metrics=[]
        self.refresh()

    def refresh(self):
        if self.store:
            self.revision,self.state=self.store.load_session(self.agent.namespace,self.session)
        return self.state

    def ask(self, query: str):
        if not query.strip():
            raise ValueError('Enter a query.')
        result=self.agent.ask(query,self.session)
        self.state=result
        if self.store:
            self.refresh()
        else:
            self._metrics.append(result['turn_metrics'])
            self.revision+=1
        return self.state

    def metrics(self):
        return self.store.metrics(self.agent.namespace,self.session) if self.store else self._metrics
