# Architecture — Agentic RAG with evidence-based screening

![State machine](state_machine.svg)

The graph ends a conversational turn at Human Feedback. A user response enters START again with the same checkpoint thread ID. Changed requirements send the graph through screening again; unchanged criteria reuse the current report. Comparisons and interview questions use stored results rather than re-embedding resumes; interview evidence selection may invoke one constrained model call. This is a turn-based feedback loop, not a blocking LangGraph interrupt.

```mermaid
flowchart TD
    S([START / next turn]) --> P[Parse JD and intent]
    P -->|New or refined criteria| E[Extract requirements]
    E -->|Changed and valid| R[Search resumes]
    E -->|Unchanged| H[Human feedback]
    R -->|Unavailable| H
    E -->|Clarify criteria| T[Tool response]
    R --> Q[Rank all 100 candidates]
    Q --> D[Deep analysis of top 10]
    D --> G[Generate evidence report]
    P -->|Compare / explain / questions / files| T
    P -->|Approve| H[Human feedback]
    T --> H
    G --> H
    H --> X([END of turn])
    X -. Same checkpoint thread: next input .-> S
```

## State and graph

- `messages` tracks user and assistant turns; `requirements` contains mandatory/optional skills, total experience, and explicitly requested skill tenure.
- `previous_requirements`, `previous_ranks`, `ranked`, `shortlist` and `changes` preserve evidence and change history.
- `retrieval` captures allowed context IDs and timing; `status` records review status.
- `trace` contains named node execution and elapsed milliseconds. Provider telemetry is attached to the returned turn, while raw prompts and raw resume files are not written to a trace.
- The checkpoint thread isolates conversation history. In-memory state disappears at process exit unless explicitly opting into completed-turn snapshots (below). This demo does not supply authenticated multitenancy.

## Reuse instead of rewrite

`resume_index.py` loads root `fs_tools.py` by exact path, avoiding collision with the identically named Milestone 2 helper. Use existing `list_files` and `read_file` to ingest the original mixed-format fixtures and the generated mixed-format records. The original Milestone 2 `Pipeline.search` executes ACL-filtered dense retrieval, BM25 and reciprocal rank fusion. A separate ephemeral Chroma collection prevents any overlap with the enterprise index. Offline mode uses deterministic token vectors; live mode uses Cohere Embed and structured Command A requirements classification and evidence selection. The existing provider rate-limit/retry gateway is reused.

## The screening and ranking contract

Round 1 is a structured scan of all 100 candidates: a similarity-only top-k screen risks overlooking candidates that meet explicit constraints. Retrieval supplies up to 20 context records, which the deep report identifies.

For criterion coverage, use the following weights over active categories:
- Mandatory skills: 70, divided equally.
- Minimum total experience: 20.
- Explicit skill-specific minimum experience: 20, divided equally.
- Nice-to-have skills: 10, divided equally.

Normalize by the sum of active weights; a criterion is met only when supported by explicit evidence. A missing duration is not treated as zero years.

Project evidence gets a separate rubric for each requested skill: application 40, ownership 20, engineering context 20, measurable outcome 20. Each awarded signal has a source quote. Aggregate the per-skill scores with mandatory skills weighted twice as much as optional skills. Final evidence score = 0.70 × normalized coverage + 0.30 × project evidence depth. If no skills are requested, use coverage alone. Order candidates first by mandatory eligibility, then descending score, then stable candidate ID. Ties are not interpreted as preference.

Round 2 reviews the top 10 against exact project and criterion evidence. A single batched Cohere chat can select a supplied evidence anchor and interview focus per candidate; validate all IDs, references, and allowed focus values, then render application-owned wording. When skill evidence shares an exact excerpt, interview prompts quote that project once and choose distinct competencies for the same project, preserving individual skill and tenure verification. Invalid or unavailable output falls back to deterministic review. The model cannot set numerical scores or change eligibility. Round 3 supplies non-binding advance / hold / do-not-advance screening labels, requiring a human reviewer. Missing evidence is not proof of inability; scores are heuristic evidence coverage, not predictions of performance.

## Cost and scaling trade-offs

At 100 fictional candidates, a full structured scan prevents the top-k retrieval eligibility blind spot. Cohere mode can use one requirements-classification chat, one query embedding and one batched evidence-review chat for a fresh screening (excluding startup embeddings and retries). Explicit total-experience edits bypass extraction chat; repeated identical edits skip retrieval and screening entirely. A bounded in-memory cache reuses identical retrievals within the process. Comparison does not invoke the model; interview review may make one chat call. Real provider costs and latency for iteration 2 have not yet been measured.

For larger workloads, use authorized candidate-level profiles and chunk-level evidence, immutable index revisions, quotas, and independent measured accuracy. See VALIDATION.md for the small synthetic challenge-set regression; do not generalize Milestone 2 benchmarks to this workload.

## Safety and reliability scope

The runtime intentionally limits screening to the synthetic corpus; no user-provided path or role is accepted as an ACL. The retrieval text is canonical professional data rather than names, contact details, or arbitrary resume instructions. The file tools expose only synthetic resumes or sanitized evidence, write only explicit report requests under outputs, and reject outside paths. Supported skill and experience inputs are validated; demographic filters are rejected. This is a local single-user prototype; production hiring governance, comprehensive prompt-injection testing, authentication, deletion, persistence and independent fairness evaluation are out of scope.

## Iteration 3: local durability and cache boundaries

The default graph still uses LangGraph InMemorySaver. With `--persist`, the graph reads the last completed JSON state from SQLite, runs the actual graph, and commits the resulting snapshot and metrics in one transaction. This is a completed-turn snapshot, not a durable per-node LangGraph checkpointer or blocking interrupt. A failed invocation leaves the last completed snapshot intact. Optimistic revisions reject stale concurrent writes; reset uses an empty revision tombstone to reject stale writers.

- Document vectors: SHA-256 key of normalized evidence text, embedding model, algorithm/source revision and input type. Build the ephemeral Chroma collection from reusable embeddings; embed missing entries in batches. The Chroma graph itself is **not** persisted. Vector cache reuses only identical text.
- Retrieval cache: additionally keys by full structured corpus revision, fixed ACL, retrieval algorithm and exact canonical query. Validate cached IDs and scores; report cache layer, never present stale stage timings. The original hybrid pipeline still runs on cache misses.
- Review cache: per-candidate exact evidence payload, supplied criteria, allowed focus, chat model and prompt implementation version. Cache only validated choices; revalidate on read; submit remaining candidates as a single batch. Failed/malformed responses are not cached. Cached review choices can be reused for questions without a provider call when the payload matches. Cache entries do not influence rankings or eligibility.
- Conversation namespace includes full structured corpus, mode, provider model and source revision of the graph, rubric, extraction and review. Incompatible namespaces start new sessions rather than reusing stale rank reports.
- SQLite provides private local storage, not authentication or distributed tenants. Snapshots contain synthetic conversation/report text; runtime files are ignored by Git. Cache limits and TTLs bound reuse, not the amount of retained session history. Stop the program before deleting the local runtime directory.

Per-turn metrics persist alongside the snapshot: correlation ID, graph/node timings, actual provider attempts and failures, request time, gateway wait time, retrieval cache layer and review mode. Clocks do not include the final snapshot write in turn latency. Metrics avoid raw prompts/resume text; actual token usage and currency spend are not available in the reused gateway, so no cost figure is invented. Startup indexing requests are printed separately with trace enabled. The existing Milestone 2 timeout/rate-limit/retry gateway remains unchanged.

The design deliberately leaves original M1/M2 code and the synthetic-only ingestion guard unchanged. Content-addressed vector caching enables selective embedding reuse across unchanged evidence, but this assignment does not ingest arbitrary modified or new real resumes. No production hiring, authenticated multitenancy, encrypted persistence, cross-process rate limiting or live iteration 3 performance claims.

## Iteration 4: presentation layer

`dashboard.py` exposes a local Streamlit UI. `dashboard_logic.py` is a thin presentation adapter that serializes explicit fields to a validated natural-language query and calls the existing `MatchingAgent.ask`. Round-trip parsing prevents silent criteria loss; total-experience-only changes use the existing numeric refinement path, and other form edits are explicitly new searches. The agent remains the single source of truth for ranking, tool calls, evidence and feedback.

Each browser session owns its agent and its in-memory UI state. No shared Streamlit resource cache contains conversation objects. Opt-in persistent mode reads and writes the existing versioned SQLite snapshots and metrics; the shared core-source namespace allows the CLI and UI to reopen the same compatible named session. The final explicit-preference parser and interview-format revisions intentionally invalidate previous conversation/review namespaces without deleting their SQLite records; document and retrieval cache identities are unchanged. An inactive control or passive UI rerun does not execute the graph. Observability displays measured current-session metrics separately from a labelled one-run historical live benchmark. The UI uses only known synthetic candidate IDs, has no upload, and never renders provider exception bodies or credentials.

The dashboard is a local demonstration, not a hosted recruitment platform. Loopback binding and private file permissions do not replace authentication, authorization, encrypted retention, or independent fairness and quality evaluations.

Final presentation: chat comparisons summarize the stored tool result, with the original report retained; the comparison tab operates on the current criteria and resets its default selection when criteria change. Evidence grouping is presentation-only and graph telemetry labels preserve execution order.
