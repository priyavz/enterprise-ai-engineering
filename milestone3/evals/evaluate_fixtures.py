"""Offline judged-subset evaluation; does not infer ground truth for unlabeled resumes."""
from pathlib import Path
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matching_agent import MatchingAgent


def dcg(grades):
    return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(grades))


def evaluate(agent=None):
    agent=agent or MatchingAgent('offline')
    data=json.loads((Path(__file__).with_name('fixture_judgments.json')).read_text())
    results=[]
    for case in data['cases']:
        grades=case['grades']
        s=agent.ask(case['query'],thread_id='judged-'+case['id'])
        by_id={r['id']:r for r in s['ranked']}
        missing=set(grades)-set(by_id)
        if missing: raise RuntimeError(f'Judged fixture missing: {missing}')
        eligible={cid for cid,v in grades.items() if v>0}
        predicted={cid for cid in grades if by_id[cid]['eligible']}
        relevance=[grades[r['id']] for r in s['ranked'] if r['id'] in grades]
        ideal=dcg(sorted(grades.values(),reverse=True))
        hits={r['id'] for r in s['retrieval']['hits']}
        results.append({'case':case['id'],'judged_count':len(grades),
                        'judged_eligibility_accuracy':sum((i in predicted)==(i in eligible) for i in grades)/len(grades),
                        'judged_eligible_recall':len(predicted&eligible)/len(eligible) if eligible else None,
                        'judged_eligible_precision':len(predicted&eligible)/len(predicted) if predicted else None,
                        'judged_subset_ndcg':round(dcg(relevance)/ideal,4) if ideal else None,
                        'retrieval_recall_of_judged_eligible_at_20':len(hits&eligible)/len(eligible) if eligible else None,
                        'all_candidates_screened':len(s['ranked']),
                        'live_model_used':False})
    return {'scope':data['description'],'cases':results}


if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2))
