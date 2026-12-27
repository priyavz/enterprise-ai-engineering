# Enterprise AI Engineering

An engineering portfolio tracing the evolution of LLM applications from filesystem tools to permission-aware retrieval, security hardening and stateful agent orchestration. All demonstrations use fictional data; these are local engineering prototypes, not claims of production deployment.

## Portfolio roadmap

| Track | Engineering focus | Where to find it |
| --- | --- | --- |
| Milestone 1 | Tool calling, guarded filesystem I/O and document extraction | Repository root; original implementation below |
| Milestone 2 | Hybrid RAG, structured ingestion, permission-aware retrieval, grounded answers, evaluation and tracing | [Enterprise RAG](milestone2/enterprise-rag-cohere-optimized/README.md) |
| Milestone 3 — authenticated RAG | Authenticated retrieval and access control | Separate branch: `milestone3-authenticated-rag`, directory `milestone3/enterprise-rag-auth/` |
| Milestone 3 — security hardening | Secure RAG extension | Separate branch: `milestone3-security-hardening`, directory `milestone3/enterprise-rag-secure/` |
| Milestone 3 — agentic matching | LangGraph conversation state, three-round evidence screening, iterative refinement, human review, local persistence and observability | [Agent implementation and setup](milestone3/README.md) on the agentic-matching branch |

The authentication and security-hardening tracks are preserved on separate branches; their implementation is not merged into the agentic-matching branch. The screening dashboard is local-only and is not an authenticated, production hiring system.

## Featured project: Stateful talent screening

- **100 synthetic resumes** screened across Markdown, plain text, PDF and DOCX. A full-corpus mandatory eligibility check prevents retrieval truncation from excluding eligible candidates.
- **Three screening rounds:** evaluate documented criteria, inspect the top ten using explicit evidence scoring, and produce non-binding recommendations for human screening.
- **Iterative conversation:** preserve requirements, distinguish mandatory from preferred skills, refine experience thresholds, compare candidates and generate grounded interview prompts.
- **Deterministic ranking:** application-owned eligibility and evidence rubric; the model can select a verified source excerpt and interview focus but cannot set scores or authorize employment decisions.
- **Operational discipline:** offline and Cohere modes, local versioned persistence, embedding/retrieval/review caches, provider telemetry and node-level timings.

| Verified result | Evidence |
| --- | --- |
| 60 automated regressions passed locally | [Validation](milestone3/VALIDATION.md) |
| Live refinement: 15 → 11 mandatory-eligible candidates | 100 fictional resumes, React required, 3 → 5 total years, TypeScript preferred |
| Screening latency: 5.25 s → 1.03 s | Earlier measured repeated live Cohere workload, cold versus warm |
| Startup: 2.69 s → 0.58 s | Same earlier workload, 100 cached document vectors |
| Provider attempts: 5 → 1 | Combined startup and screening in the earlier observed workload |

The latency and attempt reductions are single observed synthetic cold/warm measurements (not production percentiles or monetary cost estimates). Final-version live screening, refinement, compact comparison and grounded interview generation have also been verified on macOS.

![LangGraph state machine](milestone3/state_machine.svg)

### Explore the implementation

- [Quickstart and local dashboard](milestone3/README.md)
- [Architecture, scoring and persistence](milestone3/ARCHITECTURE.md)
- [Validation, test results and limitations](milestone3/VALIDATION.md)
- [5–6 minute demo recording plan](milestone3/demo.md)

After installing the Milestone 3 dependencies, run the CLI from the repository root with `python milestone3/matching_agent.py --trace`, or launch the dashboard with `python -m streamlit run milestone3/dashboard.py --server.address 127.0.0.1`. Offline mode does not require an API key. See the quickstart for setup and live Cohere configuration.

---

# Milestone 1 — LLM-Powered File System Assistant

Python tools that read, list, search, and write files, wired into an LLM via **function calling**. The model chooses tools; Python executes them.

## Project layout

```
.
├── fs_tools.py              # Part A: file tools
├── llm_file_assistant.py    # Part B: OpenAI tool calling
├── generate_sample_data.py  # builds dummy resumes
├── requirements.txt
├── resumes/                 # 8 sample resumes (.txt / .pdf / .docx)
└── outputs/                 # created at runtime (summaries)
```

## Setup

```bash
# From the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_sample_data.py
```

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. The assistant talks to OpenRouter (`openai/gpt-4o-mini` by default).

## Part A — run tools without an LLM

```bash
python fs_tools.py
```

| Tool | Purpose |
|------|---------|
| `read_file(filepath)` | Extract text from PDF / TXT / DOCX + metadata |
| `list_files(directory, extension=None)` | List files with size and modified date |
| `write_file(filepath, content)` | Write text; create folders if needed |
| `search_in_file(filepath, keyword)` | Case-insensitive search with context snippets |

Paths cannot escape the project folder (path-traversal guard).

## Part B — LLM assistant

```bash
python llm_file_assistant.py
```

One-shot (good for a demo recording):

```bash
python llm_file_assistant.py -q "Read all resumes in the resumes folder"
python llm_file_assistant.py -q "Find resumes mentioning Python experience"
python llm_file_assistant.py -q "Create a summary file for resume_john_doe.pdf"
```

The terminal prints each **tool call** and a short **tool result** so you can show function calling on video.

### Example queries from the brief

- Read all resumes in the resumes folder
- Find resumes mentioning Python experience
- Create a summary file for resume_john_doe.pdf

## Demo video (2–3 min)

1. Show `fs_tools.py` running (`list_files` / `read_file` / `search_in_file`).
2. Run the three queries above with `llm_file_assistant.py`.
3. Open the summary file the model wrote under `outputs/`.

## Design notes (interview)

- **Tools vs model:** the LLM only emits structured tool calls; I/O stays in Python.
- **Structured interfaces:** every tool returns JSON-serializable dicts/lists with `success` or metadata.
- **Document parsing:** `pypdf` for PDF, `python-docx` for DOCX, UTF-8 for text.
- **Safety:** resolve paths under the project root; catch errors and return them instead of crashing.
- **Loop:** chat completions with `tools=` until the model returns a normal message (max 12 rounds).

## Dependencies

See `requirements.txt`. Default model: `openai/gpt-4o-mini` on OpenRouter (override with `OPENAI_MODEL`). Never commit `.env`.
