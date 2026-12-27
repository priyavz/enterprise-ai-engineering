"""Versioned, reproducible fictional resumes. Existing iteration-1 files are untouched."""
from pathlib import Path
import random
from docx import Document

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / 'generated_resumes_v2'
CORPUS_REL = 'milestone3/generated_resumes_v2'
PROFILES = [
    ('Frontend Engineer', ['React', 'JavaScript', 'TypeScript', 'CSS', 'Next.js', 'Playwright']),
    ('Backend Engineer', ['Python', 'FastAPI', 'Django', 'PostgreSQL', 'Redis', 'Docker']),
    ('Platform Engineer', ['AWS', 'Terraform', 'Kubernetes', 'Docker', 'GitHub Actions', 'Bash']),
    ('Data Engineer', ['Python', 'SQL', 'Spark', 'Airflow', 'PostgreSQL', 'AWS']),
    ('Java Engineer', ['Java', 'Spring Boot', 'Kafka', 'MySQL', 'Kubernetes', 'Docker']),
    ('Full Stack Engineer', ['React', 'TypeScript', 'Node.js', 'PostgreSQL', 'Docker', 'AWS']),
]

# Hand-authored challenge fixtures. No real people or employer claims.
CURATED = {
    9: ('Frontend Engineer', 3, ['React', 'TypeScript', 'CSS'], {'React': 2},
        ['Built a dashboard using React and TypeScript.']),
    10: ('Frontend Engineer', 6, ['React', 'TypeScript', 'Playwright'], {'React': 4},
         ['Owned a multi-tenant dashboard migration using React and TypeScript; reduced page load by 24%.',
          'Implemented accessibility checks and integration tests using React and Playwright.']),
    11: ('Frontend Developer', 10, ['React', 'CSS'], {'React': 1}, []),
    12: ('Frontend Lead', 7, ['React', 'JavaScript', 'Next.js'], {'React': 5},
         ['Led a design system migration using React and Next.js; reduced duplicated components by 35%.',
          'Owned performance profiling for a React dashboard; reduced interaction latency by 20%.']),
    13: ('Frontend Developer', 2, ['React', 'TypeScript'], {'React': 2},
         ['Owned accessibility testing using React and TypeScript; increased test coverage from 52% to 80%.']),
    14: ('Backend Engineer', 8, ['Python', 'FastAPI', 'PostgreSQL'], {'Python': 6},
         ['Owned a multi-tenant API migration using Python and FastAPI; reduced error rates by 18%.']),
    15: ('Frontend Engineer', None, ['React', 'JavaScript'], {},
         ['Built a dashboard using React and JavaScript.']),
    16: ('Full Stack Engineer', 6, ['React', 'Node.js'], {},
         ['Maintained an integration using React and Node.js.']),
}
# Specific scope and outcome are intentionally varied. Records do not all earn the same evidence score.
TEMPLATES = [
    lambda s, n: [f'Implemented a service using {s}.'],
    lambda s, n: [f'Owned integration tests and failure recovery for an application using {s}.'],
    lambda s, n: [f'Built a migration workflow using {s}; reduced processing time by {n}%.'],
    lambda s, n: [f'Led a multi-tenant migration using {s}; reduced error rates by {n}%.',
                  f'Implemented integration tests using {s}.'],
    lambda s, n: [],
]
HEADINGS = [
    ('SUMMARY', 'SKILLS', 'SKILL EXPERIENCE', 'EXPERIENCE'),
    ('CAREER SUMMARY', 'TECHNICAL SKILLS', 'TECHNOLOGY TENURE', 'SELECTED PROJECTS'),
    ('PROFILE', 'TECHNICAL COMPETENCIES', 'SKILL TENURE', 'WORK HISTORY'),
]


def _write_fixture(path: Path, body: str) -> None:
    if path.is_symlink():
        raise RuntimeError(f'Refusing symlink fixture: {path.name}')
    if path.exists():
        if path.suffix == '.docx':
            existing = '\n'.join(p.text for p in Document(path).paragraphs)
        else:
            existing = path.read_text(encoding='utf-8')
        if existing.strip() != body.strip():
            raise RuntimeError(f'Refusing to overwrite modified fixture: {path.name}')
        return
    if path.suffix == '.docx':
        doc = Document()
        for line in body.strip().splitlines():
            doc.add_paragraph(line)
        doc.save(path)
    else:
        path.write_text(body.strip()+'\n', encoding='utf-8')


def generate() -> Path:
    """92 fictional v2 files (.txt/.md/.docx), plus 8 unchanged Milestone 1 files at runtime."""
    CORPUS.mkdir(exist_ok=True)
    rng = random.Random(2026)
    for n in range(9, 101):
        if n in CURATED:
            role, years, skills, tenure, projects = CURATED[n]
        else:
            role, pool = PROFILES[(n-9) % len(PROFILES)]
            years = rng.choice([None, 1, 2, 3, 4, 5, 6, 8, 10])
            skills = [s for s in pool if rng.random() < .80] or pool[:1]
            tenure = {s: rng.randint(1, years) for s in skills[:2] if years and rng.random()<.75}
            projects = rng.choice(TEMPLATES)(', '.join(skills[:3]), rng.randint(8, 36))
        # Alternate heading vocabulary and delimiters, without altering explicit claims.
        summary, skill_heading, tenure_heading, exp = HEADINGS[n % len(HEADINGS)]
        ext = ('.txt', '.md', '.docx')[n % 3]
        h = (lambda text: '## '+text) if ext == '.md' else (lambda text: text)
        aliases = {'React': 'React.js', 'PostgreSQL': 'Postgres', 'Node.js': 'NodeJS'} if n % 4 == 0 else {}
        skill_text = ('; ' if n%2 else ', ').join(aliases.get(s, s) for s in skills)
        lines = [f'Candidate {n:03d}', role, '', h(summary),
                 f'{years} years of professional experience as a {role.lower()}.' if years is not None else 'Professional tenure not explicitly stated.',
                 '', h(skill_heading), skill_text, '', h(tenure_heading)]
        lines.extend(f'{aliases.get(skill, skill)}: {yrs} years' for skill, yrs in tenure.items())
        lines.extend(['', h(exp)])
        lines.extend('- '+p if n%2 else p for p in projects)
        lines.extend(['', 'EDUCATION', 'Synthetic fixture — no personal data.'])
        _write_fixture(CORPUS/f'candidate_{n:03d}{ext}', '\n'.join(lines))
    return CORPUS


if __name__ == '__main__':
    print(f'Generated 92 v2 fictional resumes in {generate()}')
