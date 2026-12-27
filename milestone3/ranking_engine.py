"""Deterministic eligibility gates and job-related evidence coverage rubric."""
import re
from agent_state import Requirements
from resume_index import Candidate

# These signals assess the specificity of written evidence, not ability or performance.
OWNERSHIP = re.compile(r'\b(?:owned|led|accountable for|responsible for)\b', re.I)
CONTEXT = re.compile(r'\b(?:multi-tenant|migration|design system|accessibility|integration tests?|failure recovery|performance profiling|reconciliation|distributed|test coverage|concurrent)\b', re.I)
OUTCOME = re.compile(r'\b(?:reduced|increased|improved|cut|raised|lowered)\b[^.;]{0,90}\b\d{1,3}\s*(?:%|percent|ms|seconds?|points?)', re.I)
EVIDENCE_WEIGHTS = {'application':40,'ownership':20,'engineering_context':20,'measurable_outcome':20}


def evidence_rubric(candidate: Candidate, req: Requirements) -> dict:
    """Score evidence for requested skills only; attach a real quote to every awarded point."""
    skills=list(dict.fromkeys(req['must_have']+req['nice_to_have']))
    detail={}
    for skill in skills:
        lines=candidate.project_evidence.get(skill,[]) if skill in candidate.skills else []
        signals={'application':lines[0] if lines else None,
                 'ownership':next((q for q in lines if OWNERSHIP.search(q)),None),
                 'engineering_context':next((q for q in lines if CONTEXT.search(q)),None),
                 'measurable_outcome':next((q for q in lines if OUTCOME.search(q)),None)}
        detail[skill]={'score':sum(w for k,w in EVIDENCE_WEIGHTS.items() if signals[k]),
                       'signals':signals}
    # Mandatory evidence has greater influence than optional evidence.
    weighted=[(v['score'],2 if s in req['must_have'] else 1) for s,v in detail.items()]
    score=round(sum(v*w for v,w in weighted)/sum(w for _,w in weighted),2) if weighted else None
    return {'score':score,'skills':detail}


def assess(candidate: Candidate, req: Requirements) -> dict:
    criteria=[]
    for group,weight in [('must_have',70),('nice_to_have',10)]:
        for skill in req[group]:
            quote=candidate.skills.get(skill)
            criteria.append({'criterion':skill,'type':group,'status':'met' if quote else 'not evidenced',
                             'weight':weight/len(req[group]),'quote':quote})
    if req['min_years']:
        years=candidate.years
        status='not evidenced' if years is None or (candidate.years_is_lower_bound and years<req['min_years']) else 'met' if years>=req['min_years'] else 'below threshold'
        criteria.append({'criterion':f'{req["min_years"]}+ years total experience','type':'experience','status':status,
                         'weight':20,'quote':candidate.years_evidence})
    for skill,minimum in req.get('skill_min_years',{}).items():
        years=candidate.skill_years.get(skill)
        criteria.append({'criterion':f'{minimum}+ years {skill} experience','type':'skill_experience','skill':skill,
                         'status':'not evidenced' if years is None else 'met' if years>=minimum else 'below threshold',
                         'weight':20/len(req['skill_min_years']),'quote':candidate.skill_years_evidence.get(skill)})
    total=sum(c['weight'] for c in criteria)
    coverage=round(100*sum(c['weight'] for c in criteria if c['status']=='met')/total,2)
    rubric=evidence_rubric(candidate,req)
    # 70% criteria coverage, 30% evidence depth. Without a requested skill, use coverage alone.
    score=coverage if rubric['score'] is None else round(.70*coverage+.30*rubric['score'],2)
    mandatory_gaps=[c for c in criteria if c['type']!='nice_to_have' and c['status']!='met']
    recommendation=('Do not advance on stated criteria' if any(c['status']=='below threshold' for c in mandatory_gaps)
                    else 'Hold — verify missing evidence' if mandatory_gaps else 'Advance to human screening')
    return {'id':candidate.id,'name':candidate.name,'source':candidate.source,'years':candidate.years,
            'years_is_lower_bound':candidate.years_is_lower_bound,'eligible':not mandatory_gaps,
            'score':score,'coverage_score':coverage,'evidence_score':rubric['score'],'evidence_rubric':rubric,
            'criteria':criteria,'recommendation':recommendation,
            'strengths':[c['criterion'] for c in criteria if c['status']=='met'],
            'gaps':[c['criterion'] for c in criteria if c['status']!='met']}


def rank_candidates(candidates: list[Candidate], req: Requirements) -> list[dict]:
    assessed=[assess(c,req) for c in candidates]
    assessed.sort(key=lambda r:(not r['eligible'],-r['score'],r['id']))
    for i,row in enumerate(assessed,1): row['rank']=i
    return assessed


def deep_analyze(rows: list[dict], candidates: dict[str,Candidate], rag_hits:set[str]) -> list[dict]:
    return [{**row,'retrieved_by_rag':row['id'] in rag_hits,
             'project_evidence':{skill:candidates[row['id']].project_evidence.get(skill,[])
                                 for skill in row['evidence_rubric']['skills'] if skill in candidates[row['id']].skills},
             'improvement_suggestions':[
                  f'Provide verifiable project evidence or a work sample for {c["criterion"]}.'
                  if c['status']=='not evidenced' else f'Build or verify additional relevant experience for {c["criterion"]}.'
                  for c in row['criteria'] if c['status']!='met']}
            for row in rows]


def rank_changes(previous: list[dict], current: list[dict]) -> list[dict]:
    prior={r['id']:r for r in previous}
    result=[]
    for row in current:
        old=prior.get(row['id'])
        if old and (old['rank']!=row['rank'] or old['score']!=row['score'] or old['eligible']!=row['eligible']):
            result.append({'id':row['id'],'name':row['name'],'from_rank':old['rank'],'to_rank':row['rank'],
                           'from_score':old['score'],'to_score':row['score'],'new_gaps':sorted(set(row['gaps'])-set(old['gaps'])),
                           'resolved_gaps':sorted(set(old['gaps'])-set(row['gaps']))})
    return result
