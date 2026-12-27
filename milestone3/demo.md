# Demo recording plan (5–6 minutes)

Record the actual local dashboard, not a mock UI. Use the fictional dataset only. Run the offline mode first to confirm all interactions; live mode is optional after validation. Keep your API key and unrelated terminal output off-screen.

## Before recording

```bash
python -m pip install -r milestone3/requirements-ui.txt
python -m pytest milestone3/tests -v
python -m streamlit run milestone3/dashboard.py --server.address 127.0.0.1
```

Open the local URL, select Offline mode, check Remember conversation on disk if demonstrating restart, use a new conversation ID (e.g. `final-demo`), and open the workspace. The final interview-logic revision has a new namespace; do not expect older versioned sessions to reopen. On macOS, use Shift-Command-5 to record the browser window or selected portion; enable your microphone if narrating. The actual video still needs to be recorded by the demonstrator.

| Time | Show | Suggested narration |
|---|---|---|
| 0:00–0:35 | Title, architecture diagram in Observability | “This is Enterprise AI Engineering's synthetic resume screening agent. It orchestrates earlier filesystem and hybrid-RAG milestones using a typed LangGraph conversation state. No autonomous hiring action is taken.” |
| 0:35–1:30 | Screening: enter `Find me candidates with React and 3+ years experience` | “We evaluate all 100 resumes for mandatory eligibility, rather than excluding candidates based solely on a retrieval cap. Scores combine documented criteria coverage and skill-specific project evidence.” |
| 1:30–2:10 | Candidate evidence: select Candidate 010, inspect strengths, gaps, sources and generate interview questions | “Evidence is tied to quoted resume text. The 70/30 scoring rubric is explicit; Cohere selects validated evidence and interview focus, but cannot assign numerical ranks or approve candidates.” |
| 2:10–2:50 | Compare: top three, explain comparison | “The graph answers using stored results, without rerunning search or ranking. A stable ID breaks exact ties, without implying hiring preference.” |
| 2:50–3:35 | Chat: `Increase total experience to 5 years and prefer TypeScript`; then `Set experience to 5 years` | “The agent retains React, treats TypeScript as preferred, and adjusts total experience. The shortlist changes from 15 to 11 eligible fixtures. A subsequent unchanged numeric edit skips redundant screening.” |
| 3:35–4:20 | Observability: latest trace, graph node latency, provider attempts, measured cold/warm benchmark | “On the previously measured live repeated workload, startup dropped from 2.69 to 0.58 seconds and screening from 5.25 to 1.03 seconds. Five provider attempts became one through persistent caches. This is one measured synthetic workload, not a cost or percentile claim.” |
| 4:20–5:00 | Mark report reviewed, download Markdown; if time permits reopen saved session | “Human review marks the report as reviewed without taking hiring action. Private local snapshots can resume completed turns. Cached content is scoped to model and corpus revisions.” |
| 5:00–5:40 | Show pytest summary and validation file | “The suite covers conversation, evidence grounding, tested cache and persistence behaviors, failure handling, and Streamlit interactions. The small labelled fixture evaluation is intentionally not a general hiring-accuracy or fairness benchmark.” |

Optional live demo: use a preconfigured local Cohere environment, enable persistence and open a known compatible session; do not display API keys. Show the recorded benchmark separately from any current-session metrics. Display the actual graph and evidence, not hidden model reasoning.
