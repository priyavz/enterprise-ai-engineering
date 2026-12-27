"""Milestone 1 ingestion + Milestone 2 hybrid search, in an isolated collection."""
from __future__ import annotations
import hashlib
import importlib.util
import math
import os
import time
import re
import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict
from collections import Counter
from requirements_engine import mentioned_skills, canonical_skill, DISALLOWED
from generate_resumes import generate, CORPUS_REL
from runtime_store import digest, source_revision

ROOT = Path(__file__).resolve().parents[1]
M2 = ROOT / 'milestone2' / 'enterprise-rag-cohere-optimized'
# Load the root implementation by exact path. M2 has a same-named copy whose
# project root is different; relying on sys.path order breaks pytest discovery.
spec = importlib.util.spec_from_file_location('milestone1_fs_tools', ROOT / 'fs_tools.py')
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
list_files, read_file, search_in_file, write_file = fs.list_files, fs.read_file, fs.search_in_file, fs.write_file
if str(M2) not in sys.path:
    sys.path.insert(0, str(M2))
from rag_pipeline import Pipeline, tokens


# Resume text is treated as untrusted data. For the synthetic demo, only positive
# project statements with recognized verbs enter the evidence view.
PROJECT_VERBS = re.compile(r'^(?:[-•*]\s*)?(?:Implemented|Designed|Maintained|Built|Led|Improved|Trained|Shipped|Automated|Wrote|Partnered|Owned|Reduced|Increased|Launched|Ran)\b', re.I)
UNTRUSTED = re.compile(r'(?:ignore .*instructions?|system prompt|rank me|override|disregard|reveal .*secret|https?://|\S+@\S+|\b(?:password|api key)\b)', re.I)
ORIGINAL_FIXTURE_SHA256 = {'resume_alex_kumar.docx': 'e6ffed8b6b5e69789d2bfb9778eeb2228e42f741e8203470c72b335500027d25', 'resume_emily_watson.txt': '9a6bb9c80d87117e997b33c4cb9d7257d8a18a8006989dd0f582d152be7f9fb8', 'resume_jane_smith.txt': '93f94b56b146780ae028d6ec4e3b8ec1ffb42f563aa8847b5318ad345feaea32', 'resume_john_doe.pdf': 'c7c73672216414698e8dcf96444000ce91a8061f2162543f5a211bf8453f3db9', 'resume_michael_chen.txt': 'b9b290acd44dc72e9095b325281276bce8a77b55a1690034f852eab5d3fa382a', 'resume_priya_sharma.pdf': 'c2e9c5afa3b7ff36e7430818b3e8895f15037bc33cc5ceb654b67d28ff07a784', 'resume_rohan_patel.txt': '6ba606e76c7803fa041a6014d7dfd482e945908390dbc19bdfcfb6682247b518', 'resume_sara_ahmed.docx': '7a6fc4a8b75ca4cfed387abc804754324c56c4fee27913285fa7ddddd122263c'}
HEADINGS = {
    'SUMMARY':'summary','CAREER SUMMARY':'summary','PROFILE':'summary','PROFESSIONAL SUMMARY':'summary',
    'SKILLS':'skills','TECHNICAL SKILLS':'skills','TECHNICAL COMPETENCIES':'skills',
    'SKILL EXPERIENCE':'tenure','TECHNOLOGY TENURE':'tenure','SKILL TENURE':'tenure',
    'EXPERIENCE':'projects','SELECTED PROJECTS':'projects','WORK HISTORY':'projects','PROJECTS':'projects',
    'EDUCATION':'other','CERTIFICATIONS':'other',
}


@dataclass(frozen=True)
class Candidate:
    id: str
    name: str
    source: str
    skills: dict[str, str]
    years: int | None
    years_evidence: str | None
    project_evidence: dict[str, list[str]]
    skill_years: dict[str, int] = field(default_factory=dict)
    skill_years_evidence: dict[str, str] = field(default_factory=dict)
    years_is_lower_bound: bool = False

    @property
    def evidence_text(self) -> str:
        # Canonical skill/tenure and sanitized positive project evidence.
        years = ('at least ' if self.years_is_lower_bound else '') + str(self.years) + ' years' if self.years is not None else 'not explicitly stated'
        projects=list(dict.fromkeys(q for items in self.project_evidence.values() for q in items))
        return '\n'.join(['Skills: '+', '.join(self.skills),
                          'Professional experience: '+years,
                          'Skill tenure: '+', '.join(f'{k}: {v} years' for k,v in self.skill_years.items()),
                          *projects[:8]])


def parse_resume(path: str, content: str) -> Candidate:
    lines=[line.strip() for line in content.splitlines() if line.strip()]
    if not lines: raise ValueError(f'Empty resume: {path}')
    name=lines[0].title()
    skills, years, years_quote, lower={}, None, None, False
    project_evidence, skill_years, skill_quotes = {}, {}, {}
    section=''
    for line in lines[1:]:
        heading=re.sub(r'^#{1,6}\s+','',line).rstrip(':').upper()
        if heading in HEADINGS:
            section=HEADINGS[heading]; continue
        if UNTRUSTED.search(line) or DISALLOWED.search(line):
            continue
        if section=='skills':
            for item in re.split(r'[,;|]',line):
                item=item.strip().lstrip('-•* ').strip()
                skill=canonical_skill(item)
                if skill: skills[skill]=item
        if section=='tenure':
            m=re.fullmatch(r'([^:]+):\s*(\d{1,2})\s+years?',line,re.I)
            if m and (skill:=canonical_skill(m[1])) and int(m[2])<=50:
                skill_years[skill]=int(m[2]); skill_quotes[skill]=line
                skills.setdefault(skill,m[1])
        if section=='summary':
            total=re.search(r'\b(\d{1,2})\s+years?\s+of\s+(?:total\s+|professional\s+)?experience\b',line,re.I)
            if total and int(total[1])<=50:
                years=int(total[1]); years_quote=total[0]; lower=False
            else:
                # Legacy resume wording: N years of Python experience implies
                # at least N years overall, not exactly N total.
                m=re.search(r'\b(\d{1,2})\s+years?\s+of\s+([A-Za-z][A-Za-z.+# -]{0,28})\s+experience',line,re.I)
                if m and (skill:=canonical_skill(m[2])) and int(m[1])<=50:
                    skill_years[skill]=int(m[1]); skill_quotes[skill]=m[0]
                    if years is None or (lower and int(m[1])>years):
                        years=int(m[1]); years_quote=m[0]; lower=True
        if section=='projects' and PROJECT_VERBS.match(line) and len(line)<=400:
            for skill in mentioned_skills(line):
                project_evidence.setdefault(skill,[]).append(line)
    # Explicit conflicting tenure is evidence to verify, not silently awarded.
    if years is not None and not lower:
        for skill in list(skill_years):
            if skill_years[skill]>years:
                skill_years.pop(skill); skill_quotes.pop(skill)
    return Candidate(Path(path).stem,name,path,skills,years,years_quote,project_evidence,skill_years,skill_quotes,lower)


def load_candidates() -> list[Candidate]:
    generate()
    original=ROOT/'resumes'
    if {p.name for p in original.iterdir() if p.is_file() and p.suffix.lower() in {'.txt','.md','.pdf','.docx'}} != set(ORIGINAL_FIXTURE_SHA256):
        raise RuntimeError('Original synthetic resume fixture set changed; refusing provider ingestion.')
    for name,expected in ORIGINAL_FIXTURE_SHA256.items():
        p=original/name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Original synthetic fixture changed: {name}')
    rows=[]
    for directory in ('resumes',CORPUS_REL):
        for item in list_files(directory):
            if 'error' in item: raise RuntimeError(item['error'])
            if item['extension'] not in {'.txt','.md','.pdf','.docx'}: continue
            result=read_file(item['path'])
            if not result['success']: raise RuntimeError(result['error'])
            rows.append(parse_resume(item['path'],result['content']))
    if len(rows)!=100 or len({x.id for x in rows})!=100:
        raise RuntimeError('Expected exactly 100 distinct fictional resumes. Restore original 8 and versioned 92 fixtures.')
    return sorted(rows,key=lambda c:c.id)


def offline_embeddings(texts: list[str]) -> list[list[float]]:
    """Repeatable hashed token vectors for offline integration tests, not semantic AI."""
    out = []
    for text in texts:
        vector = [0.0] * 256
        for token, count in Counter(tokens(text)).items():
            slot = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], 'big') % len(vector)
            vector[slot] += count
        norm = math.sqrt(sum(v*v for v in vector)) or 1.0
        out.append([v/norm for v in vector])
    return out


def resume_identity(mode, candidates):
    model=os.getenv('COHERE_EMBEDDING_MODEL','embed-v4.0') if mode=='cohere' else 'offline-hash256'
    vector_namespace=digest([mode,model,source_revision([Path(__file__),M2/'rag_pipeline.py'])])
    # Snapshot identity includes every structured evidence field, not merely the
    # truncated evidence string sent to retrieval.
    corpus_revision=digest([asdict(c) for c in candidates])
    retrieval_namespace=digest([vector_namespace,corpus_revision,'employee-hybrid-k20-v1'])
    return vector_namespace,corpus_revision,retrieval_namespace


class ResumeIndex:
    def __init__(self, mode: str = 'offline', store=None):
        import chromadb
        if mode not in {'offline', 'cohere'}:
            raise ValueError('Unknown retrieval mode')
        started=time.perf_counter()
        self.mode = mode
        self.store=store
        self._query_cache = {}
        self.candidates = load_candidates()
        self.by_id = {c.id: c for c in self.candidates}
        self.client = chromadb.EphemeralClient()
        # Each instance has independent storage; do not touch the M2 enterprise index.
        import uuid
        collection = self.client.create_collection(f'resumes-{uuid.uuid4().hex}', metadata={'hnsw:space': 'cosine'}, embedding_function=None)
        self.pipeline = Pipeline(embed=offline_embeddings if mode == 'offline' else None, collection=collection)
        texts = [c.evidence_text for c in self.candidates]
        # Scope all caches to normalization, algorithms and provider model.
        self.vector_namespace,self.corpus_revision,self.retrieval_namespace=resume_identity(mode,self.candidates)
        vectors, missing = [None]*len(texts), []
        for i,text in enumerate(texts):
            key=digest([self.vector_namespace,'search_document',text])
            value=store.get('vector',key) if store else None
            if self._valid_vector(value):
                vectors[i]=value
            else:
                missing.append((i,key))
        for start in range(0,len(missing),64):
            chunk=missing[start:start+64]
            fresh=self.pipeline.embed([texts[i] for i,_ in chunk])
            if len(fresh)!=len(chunk) or any(not self._valid_vector(v) for v in fresh):
                raise RuntimeError('Provider returned invalid document embeddings.')
            for (i,key),value in zip(chunk,fresh):
                vectors[i]=list(value)
                if store: store.put('vector',key,vectors[i])
        if len({len(v) for v in vectors})!=1:
            raise RuntimeError('Embedding dimensions differ; use a fresh runtime directory.')
        # This is a local synthetic-data demo, with the M2 employee ACL fixed by code.
        # Users cannot select roles or access the original enterprise collection.
        collection.add(ids=[c.id for c in self.candidates], documents=texts, embeddings=vectors,
                       metadatas=[{'doc_id': c.id, 'title': c.id, 'source': c.source, 'allow_employee': True} for c in self.candidates])

        self.startup_metrics={'documents':len(texts),'vector_cache_hits':len(texts)-len(missing),
                              'vectors_embedded':len(missing),'elapsed_ms':round((time.perf_counter()-started)*1000,2)}

    @staticmethod
    def _valid_vector(value):
        return (isinstance(value,(list,tuple)) and 0<len(value)<=16384
                and all(type(x) in {int,float} and math.isfinite(x) for x in value)
                and any(x!=0 for x in value))

    def rag_search(self, query: str) -> dict:
        from copy import deepcopy
        if query in self._query_cache:
            return {**deepcopy(self._query_cache[query]), 'cache_hit': True, 'cache_layer':'memory', 'timings_ms': {}}
        key=digest([self.retrieval_namespace,query])
        cached=self.store.get('retrieval',key) if self.store else None
        if isinstance(cached,dict) and cached.get('mode')==self.mode and cached.get('corpus_count')==len(self.candidates) and isinstance(cached.get('hits'),list) and 0<len(cached['hits'])<=20 and all(isinstance(r,dict) and r.get('id') in self.by_id and type(r.get('rrf_score')) in {int,float} and math.isfinite(r['rrf_score']) for r in cached['hits']):
            return {**cached,'cache_hit':True,'cache_layer':'disk','timings_ms':{}}
        trace = {}
        rows = self.pipeline.search(query, 'employee', k=20, rerank=False, trace=trace)
        result = {'mode': self.mode, 'cache_hit': False, 'cache_layer':'none', 'hits': [{'id': r['doc_id'], 'rrf_score': r['rrf_score']} for r in rows],
                'timings_ms': {k: round(v, 2) for k, v in trace.items() if k.endswith('_ms')},
                'corpus_count': len(self.candidates)}
        if len(self._query_cache)>=64:
            self._query_cache.pop(next(iter(self._query_cache)))
        self._query_cache[query]=deepcopy(result)
        if self.store and result['hits']: self.store.put('retrieval',key,result)
        return result
