# Milestone 3 — Evidence-Based Resume Screening Agent

**Iteration 4 — local review, not pushed.** A LangGraph-based conversational screening demo over 100 fictional resumes. Uses job-related criteria, grounded evidence, explainable and repeatable ranking, and human feedback. It is not a production hiring system.

## Run

From the repository root (Python 3.12 tested for iteration 2; iteration 1 also ran on Python 3.14.10 on macOS):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r milestone3/requirements.txt
python milestone3/matching_agent.py --trace
```

No API key is required in offline mode. It uses a transparent skill/experience parser and deterministic hashed token vectors through the real Milestone 2 hybrid retrieval pipeline. It executes the actual LangGraph workflow, not a mock graph. Hashed vectors are a local test substitute, not a semantic embedding model.

For live Cohere mode, reuse your locally stored `COHERE_API_KEY` (root `.env` or the Milestone 2 `.env`; do not copy a key into source):

```bash
python milestone3/matching_agent.py --mode cohere --trace
```

This invokes the existing Cohere gateway for embeddings, constrained requirements classification, and batched selection of evidence for further review. Iterations 1 and 2 were verified on macOS with live Cohere. Iteration 3 adds opt-in persistent caches, durable completed turns and structured timing/call metrics. Default mode remains ephemeral, preserving iteration 2 behavior. Iteration 3 live Cohere warm/cold verification succeeded on the user’s Mac. Iteration 4 adds a Streamlit client without changing core agent behavior; live UI validation is pending.

### Replay a conversation

```bash
python milestone3/matching_agent.py --trace \
  -q 'Find me candidates with React and 3+ years experience' \
  -q 'Compare the top 3 matches side by side' \
  -q 'Increase experience to 5 years' \
  -q 'Increase experience to 5 years' \
  -q 'Generate interview questions for Candidate 010' \
  -q 'Approve'
```

Separate session:

```bash
python milestone3/matching_agent.py --trace \
  -q 'Find candidates with Python and 3+ years experience' \
  -q 'Why did John rank higher than Jane?' \
  -q 'Generate interview questions for John' \
  -q 'Save report'
```

Other commands: `List resumes`, `Read resume John`, `Search resumes for Python`, `Make React optional`, `Remove TypeScript`, `New search: Python and 5 years experience`.

## What is implemented

| Assignment | Implementation |
| --- | --- |
| Conversation history | LangGraph checkpoints, per-thread history, current and prior requirements and results |
| Required graph | Parse JD → Extract Requirements → Search Resumes → Rank Candidates → Deep Analysis → Generate Report → Human Feedback → END |
| Existing tools | Root Milestone 1 file tools via constrained wrappers, Milestone 2 `Pipeline.search` through isolated resume collection |
| New tools | Requirement extraction, candidate comparison and candidate-specific interview questions |
| Multi-round screening | Full-corpus evidence scoring, top-10 deeper review, non-binding screening recommendation |
| Refinement | Explicit requirement changes, before/after score/rank/gap deltas; unchanged criteria skip retrieval and ranking |
| Explainability | Criterion status, verbatim skill/experience evidence, source, project evidence, missing evidence and improvement suggestions |
| CLI | Interactive or repeatable command-line queries with optional execution trace |
| Test scenarios | Automated offline conversation and safety regression tests |
| State diagram | [Architecture](ARCHITECTURE.md) and [state machine](state_machine.svg) |
| Demo video | [Recording guide](demo.md); actual recording deferred until later review |

The assignment calls for hire/no-hire recommendations. This prototype deliberately produces **advance / hold for verification / do not advance on stated criteria** recommendations for synthetic candidates, not an autonomous hiring decision. Human approval only marks the report reviewed.

## Test

```bash
python -m pytest milestone3/tests -v
python milestone3/evals/evaluate_fixtures.py
```

Run Milestone 2 regression tests independently if making shared-code changes. The implementation leaves baseline M1/M2 source, CI and evaluation artifacts unchanged.

## Design boundaries

- The eight original resumes are preserved, plus 92 deterministic mixed-format synthetic fixtures in generated_resumes_v2/. Iteration 1 fixtures are not overwritten. No real resumes or credentials are needed.
- Supported skills, minimum total experience, and explicitly requested per-skill tenure are scored. Compare “React and 3 years experience” with “3 years of React experience”. No skill tenure is inferred from total experience.
- Missing evidence is not proof of absence. The transparent rubric combines criterion coverage (70%) and job-related project evidence depth (30%). Mandatory eligibility always takes priority. See architecture for the exact weights.
- Hybrid retrieval provides a top-20 context view. All 100 candidates are still evaluated for eligibility, including candidates not retrieved.
- The router supports documented query patterns, plus an optional constrained read-only intent fallback in Cohere mode. The model selects valid evidence references and interview focus; it cannot change scoring or authorize actions. Model review failures fall back to deterministic evidence selection.
- By default graph checkpoints are in memory; opt-in persistence stores completed turns in private local SQLite. Report output is explicitly requested and scoped to `milestone3/outputs`. No actual hiring action, external write, or automatic rejection.
- Future iterations: independent retrieval and ranking evaluation, authenticated multi-user isolation, explicit graph interrupt/resume, token/currency cost accounting and live UI integration checks.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the graph, ranking math and traces.

## Iteration 3 — optional local persistence

No new dependencies. Keep the default CLI ephemeral, or opt in for synthetic testing:

```bash
python milestone3/matching_agent.py --persist --session demo-v3 --trace
```

Screen candidates, exit, then run the same command again and compare the previous top 3. The index is reconstructed locally from cached document embeddings; startup displays the number of reused and newly embedded vectors. Use a different session ID to start a separate conversation while sharing reusable synthetic-data caches.

```bash
python milestone3/matching_agent.py --persist --session demo-v3 --metrics
python milestone3/matching_agent.py --persist --session demo-v3 --reset-session
```

Use the same `--mode cohere` and model configuration as the original session for live-mode metrics/reset. Both management commands avoid provider calls. Metrics include trace ID, wall time through graph invocation, request and wait time, attempts, failures, and node timings; startup is tracked separately. They do not estimate currency costs or token usage. Reset clears the current compatible session snapshot and its metrics, not reusable caches. SQLite deletion is not forensic erasure.

The ignored `milestone3/.runtime/` directory contains a private, unencrypted SQLite database. Only opt in with this fictional demo; snapshots contain the conversation and report, not just metadata. Do not enter confidential or personal data. Cache entries are bounded and expire (document vectors: 90 days; retrieval and review: 7 days); old session namespaces remain on disk until locally removed. Do not mix models or manually edit the database. There is no authentication, distributed lock, automatic crash replay, or encryption at rest. Completed-turn snapshots are atomic, with optimistic revision checks for concurrent writes. See ARCHITECTURE.md.

## Iteration 4 — Streamlit dashboard

From the repository root, in the existing virtual environment:

```bash
python -m pip install -r milestone3/requirements-ui.txt
python -m streamlit run milestone3/dashboard.py --server.address 127.0.0.1
```

Open the displayed local URL. In **Open or switch workspace**, choose **Offline · local**, set a conversation ID, and click **Open workspace**. Use the chat, a sample query, or the structured criteria editor. Select a required skill before optionally setting its own experience minimum. Changing widgets does not invoke the agent until you click Apply criteria. The four views are:

- **Screening:** editable criteria, skill-specific experience selectors with numeric inputs, conversational history, full shortlist, requirement-change deltas, report download, and mark-reviewed control.
- **Candidate evidence:** sourced criterion quotes, evidence rubric, strengths and gaps, and grounded screening questions.
- **Compare:** select up to five candidates, view equivalent criteria side-by-side and invoke the agent comparison.
- **Observability:** real startup and per-turn metrics, graph node timings, trace JSON download, historical live cold/warm benchmark and state diagram.

To launch live Cohere, set the existing local environment variables before starting Streamlit and select **Cohere · live API**. If a key is already available in the root or the existing Milestone 2 optimized folder's local .env, the app loads it without displaying it. For the user's separate original Milestone 2 worktree, use the same environment loading technique used for the CLI. The Streamlit process and CLI use the identical agent, corpus, model configuration and snapshot namespace. For a new live demo, select Cohere, enable Remember conversation on disk, and use a new ID (e.g. `cohere-final-demo`). Reopen that same compatible session to recover the report without provider calls once the index is prepared. The earlier `cohere-v3-warm` session belongs to the previous review-logic revision; see the compatibility note below.

The local dashboard binds to loopback via repository Streamlit configuration, and disables Streamlit usage telemetry. Do not expose it on a public host; authentication and encrypted storage are not implemented. No resume uploads or real hiring actions are supported. Each browser session owns its own agent instance; persistence is opt-in and the shared local database is not an authenticated tenant boundary.

Run the entire regression suite after installing the UI dependencies:

```bash
python -m pytest milestone3/tests -v
```

The Streamlit interaction test is skipped if the optional UI dependency is absent. See VALIDATION.md for exact measured results and the recording plan in demo.md.

## Final usability and interview review

The chat summarizes candidate comparisons in a narrow-column-friendly format while retaining the exact historical tool report in an expander. The Compare tab provides the current full-width rubric, recommendations and sources; its default top three refresh after criteria changes. Project evidence is grouped by exact excerpt with each skill and scoring dimension retained. Graph timing labels show execution order, including repeated nodes. Interview questions cite a shared project once and use distinct focus prompts for its skills, rather than repeating the same question. Explicit wording such as “prefer TypeScript” is optional in both offline and Cohere modes; contradictory model classifications are rejected.

**Persistence compatibility:** the revised interview wording and explicit preference parsing change the source-revision key used by the session cache. The interview source revision also changes evidence-review cache identity. Previous SQLite snapshots and review selections are not deleted or migrated, but the new version does not reopen them. Start a fresh named conversation; document-vector and retrieval cache identities are unchanged if the corpus/model/configuration are unchanged and entries have not expired. The historical cold/warm measurement is still the earlier observed workload; it is not a benchmark of this final revision.
