# Iteration 1 — local validation

Base source: verified GitHub main snapshot `d31eec713417ee1ce80c59e480206fedabbba6d2` (80 original file blobs verified against Git object IDs). Work is local only, on a snapshot-based working branch. The original repository has not been renamed remotely and nothing has been pushed.

## Test run

Python 3.12.16, LangGraph 1.3.6, ChromaDB 1.5.9; offline mode, generated fictional fixtures. `python -m pytest milestone3/tests -q`: **12 passed**. `pip check`: no broken requirements found.

| Conversation | Observed outcome |
| --- | --- |
| React and 3+ years | 100 evaluated, 18 met mandatory criteria, top 10 reviewed |
| Compare top 3 | 3 graph nodes: parse, tool action, feedback; no repeated screening |
| Increase to 5 years | 100 re-evaluated, 10 met criteria, 81 candidates changed rank/score/eligibility |
| Approve | Review status became `reviewed`; no hiring action was taken |
| Python, John vs Jane | Evidence-based ordering explained (mandatory evidence takes priority) |
| Impossible experience threshold | No eligible candidates; gaps surfaced rather than fabricated matches |

The tests also check isolated thread memory, requirement edits, scoped files, unsupported demographic filters, basic prompt-injection resistance, exact criterion evidence, and scoring for candidates outside the top-20 RAG context.

Limitations: this is an offline regression run, not a measured live Cohere benchmark or general-purpose hiring quality evaluation. Python 3.11, live API mode, real-world resume variation, independent ranking labels and fairness evaluation remain unverified. The video has not been recorded yet.

# Iteration 2 — local validation

**30 passed** in the offline/mocked-provider regression suite (Python 3.12). The iteration 1 Mac run also passed all 12 tests on Python 3.14.10 and successfully made live Cohere chat and embed calls. Iteration 2 has not yet been run with a live key or on the user's Mac.

The 100-record versioned synthetic corpus contains 92 newly generated, varied fixtures plus the eight original resumes. Because the corpus and scoring rubric changed, raw match counts cannot be compared as a quality improvement over iteration 1.

| Conversation | Observed offline result |
| --- | --- |
| React and 3+ years total experience | 15 eligible; top 10 scores range from 82 to 100 |
| Increase experience to 5 years | 11 eligible; top 10 scores range from 82 to 100 |
| Repeat the same 5-year refinement | Existing shortlist retained; retrieval, ranking and deep review skipped |
| 3+ years of React experience | 5 eligible; explicit skill-tenure evidence required |
| Interview questions for Candidate 010 | Grounded in the candidate's synthetic dashboard migration and stated outcome |
| Retrieval failure during refinement | Previous requirements and report preserved |

The mock provider tests verify constrained classification, batched evidence selection, rejection of fabricated references, read-only intent fallback, and zero model calls for repeated explicit total-experience edits. The offline suite uses deterministic token vectors, not live semantic embeddings.

## Hand-labelled fixture evaluation

Run `python milestone3/evals/evaluate_fixtures.py`. Each case evaluates a deliberately constructed set of eight judged challenge candidates; all 100 are screened, but only these eight are labelled.

| Query | Judged eligibility accuracy | Judged-subset NDCG | RAG top-20 recall among judged eligible |
| --- | ---: | ---: | ---: |
| React + 3 years total | 1.00 | 1.00 | 0.80 |
| 3 years React-specific tenure | 1.00 | 1.00 | 1.00 |
| React + 5 years total; optional TypeScript | 1.00 | 1.00 | 0.50 |

Judged eligibility precision and recall were both 1.00 for all three cases. These are designed regression fixtures, not an independent full-corpus quality evaluation, fairness assessment, or predictor of hiring success. Lower retrieval recall reinforces the reason for the all-candidate eligibility scan. No iteration 2 live cost or latency claims are made. Persistent storage, independent labels, UI and demo recording remain future work.

## Iteration 2 live Cohere baseline (user's Mac)

Python 3.14.10: 30 passed, 1 non-blocking dependency deprecation warning in 2.57 seconds. All six conversation flows executed successfully with Cohere and no retries. Node-time sums below omit startup indexing, outer graph overhead and terminal I/O.

| Interaction | Provider attempts | Node time sum |
| --- | ---: | ---: |
| React + 3 years total | 3 | 5177.61 ms |
| Compare top 3 | 0 | 0.27 ms |
| Increase to 5 years | 2 | 4382.31 ms |
| Repeat 5 years | 0 | 0.21 ms |
| Candidate 010 interview | 1 | 934.79 ms |
| Approval | 0 | 0.04 ms |

Initial evidence review: 3895.05 ms (75.2% of initial node time). This is one observed session, not a p50/p95 benchmark.

# Iteration 3 — local persistence and cache verification

The previous 30 tests and 12 additional persistence/cache regressions passed (42 distinct cases, Python 3.12, offline or mocked providers). The judged-subset fixture evaluation retained all three iteration 2 NDCG scores and all three retrieval recall values. No candidate scoring weights or fixture changes.

Actual offline CLI restart smoke test: first process embedded 100 document vectors; next process reused 100/100 vectors and embedded zero, restored the previous report, compared top three, refined the total threshold, and skipped repeated refinement. Persisted metrics recorded four completed turns. The mocked Cohere test verified 2 document-embedding batches plus one query on a cold start; a warm restart and independent session reused document vectors, retrieval results and 10 validated reviews, leaving only requirements classification. Changing embedding model invalidated vector cache and the session namespace. A malformed cached review was rejected and replaced; model fallback was not cached.

Iteration 3 live Cohere validation on the user's Mac remains pending. Offline startup times vary with environment and local reconstruction; no live latency improvement or monetary savings is asserted yet. Startup still reconstructs Chroma locally, and the session snapshot is completed-turn only, not a per-node durable checkpointer. Token and currency cost accounting, authenticated multitenancy, encryption at rest and independent hiring evaluation remain outside this increment.

## Iteration 3 live validation (user's Mac)

The user verified an offline restart with all 100 vectors reused, 0 new embeddings, a 445.77 ms warm startup, and the previous top-three comparison recovered in 5.49 ms graph wall time. In live Cohere mode, a new warm conversation used the same criteria as a cold conversation with persisted caches.

| Measured workload | Cold | Warm |
| --- | ---: | ---: |
| Startup | 2693.95 ms | 584.53 ms |
| Document embeddings | 100 | 0 |
| Startup attempts | 2 | 0 |
| Screening wall time | 5247.68 ms | 1031.90 ms |
| Evidence review node | 3853.19 ms | 2.75 ms |
| Screening provider attempts | 3 | 1 |
| Full shortlist eligibility count | 15 | 15 |
| Retrieval layer | none | disk |
| Review mode | model_selected | cache_selected |

Single observed cold/warm run, not percentile benchmark. 78.3% lower startup latency, 80.3% lower screening latency, and 80% fewer combined startup and screening attempts for this repeated synthetic workload. The gateway does not expose currency/token usage, so no monetary savings claim is made. Source: user's provided terminal traces. The measured benchmark is stored in live_benchmark.json.

# Iteration 4 — local Streamlit UI validation

Python 3.12, Streamlit 1.69.0: **52 passed in 28.77 seconds** in the final full offline/mock-provider regression run (42 earlier tests and 10 UI/adapter cases). `pip check`: no broken requirements. The Streamlit tests use its actual AppTest interaction engine, not a fabricated UI response.

Verified: open workspace; real offline screening of 100 synthetic resumes; passive rerun without repeated graph calls; candidate selection and comparison; grounded interview question; chat-based experience refinement; structured experience form; human review; CLI-created persisted session reopened from the UI adapter; exact form parser round-trip and invalid field handling. The local Streamlit server started on loopback. A working Chromium executable was not available in the execution environment, so full browser layout/screenshot verification and live Cohere through the UI are pending on the user's Mac. The core agent's namespace-defining files are unchanged relative to iteration 3. No remote changes or user-data upload.

## Iteration 4 Mac visual review and usability polish

User's Mac: all 52 tests passed in 16.11 seconds, with one non-blocking ChromaDB dependency deprecation warning. Streamlit started on loopback and the user supplied screenshots of the populated offline shortlist (100 screened, 15 eligible). The screenshots revealed an avoidable free-text skill tenure input error and a partially clipped tenth shortlist row. The follow-up UI-only patch replaces the text format with required-skill selection and per-skill numeric inputs, increases shortlist height, condenses the empty chat and collapses workspace configuration after opening a conversation. The agent, ranking rubric, cache and durable session namespace remain unchanged. Updated browser layout and live Cohere via the dashboard still need user verification.

Polish regression run: all 10 dashboard/adapter tests passed in 42.87 seconds (Streamlit 1.69.0). The updated AppTest selects React-specific tenure, enters 3 years, verifies widget changes do not run the graph, then applies criteria and confirms 5 mandatory-eligible synthetic candidates. Only the dashboard and its test/documentation files changed.

## Live dashboard review and final refinement (user's Mac)

User-supplied screenshots verified reopening the earlier `cohere-v3-warm` session in Streamlit after restarting the terminal: 100/100 cached vectors, 540 ms startup, zero startup provider attempts; 100 screened, 15 eligible and 10 shortlisted. All four views rendered. Observability recovered the previous 1031.90 ms screening turn with disk retrieval and cached review; the actual request time was 1011.99 ms, one provider attempt, zero failures. These are historical measurements, not a final-version benchmark.

User chat refinement `Increase total experience to 5 years and prefer TypeScript` screened all 100 fixtures, found 11 mandatory-eligible, and returned 20 RAG context records covering 7/11 eligible candidates. Live review displayed `model_selected`. The comparison displayed React, TypeScript and 5+ total years. Interview generation for Candidate 010 displayed grounded React/TypeScript project evidence, the 5+ years verification question and `cache_selected`. The original UI duplicated the excerpt in several rubric dimensions, overfilled the narrow chat with a comparison table, sorted node names alphabetically, and repeated the trade-off question for a shared project.

The final patch groups exact evidence excerpts and keeps rubric mappings, compactly summarizes the immutable historical comparison response while preserving the full report, refreshes comparison defaults on criteria changes, labels graph node timings by execution position, and asks distinct interview competencies for a shared project. An expanded AppTest reproduced the user's compound refinement offline, initially revealing that “prefer TypeScript” was interpreted as mandatory (7 eligible instead of 11). The parser now treats explicit “prefer” wording as optional, and validates Cohere against that explicit preference. Ranking weights and corpus are unchanged. Revising requirements and interview logic changes the conservative session/review cache namespace; old snapshots remain on disk but a fresh compatible session is needed. Vector and retrieval caches are unchanged. Final-version live Mac verification is recorded below.

Final full regression in the working execution environment (Python 3.12, Streamlit 1.69.0): **60 passed in 29.81s**. Dependency check: no broken requirements. The exact compound refinement now retains React as required, TypeScript as preferred and gives 11 eligible synthetic resumes in offline mode. Tests cover all four bounded interview focus selections, quote grouping, historical comparison summaries, comparison selection refresh, execution order, and explicit preference validation using a mocked model.

## Final acceptance — macOS, 27 December 2026

The user confirmed all 60 automated regressions passed on their Mac, then provided screenshots of the four final-version live Cohere dashboard smoke tests.

| Scenario | Observed outcome |
| --- | --- |
| Initial React + 3 years total | 100 evaluated; 15 mandatory-eligible; 20 RAG context records; 9/15 eligible covered by retrieval; model-selected review |
| Increase total experience to five years and prefer TypeScript | 100 evaluated; 11 mandatory-eligible; 20 RAG context records; 7/11 eligible covered by retrieval; model-selected review |
| Compare the top three | Candidate 010: 100/100, six years; Candidate 063 and 069: 94/100, five years. All three met mandatory criteria. The comparison explained the 100 versus 80 project-evidence-depth score and rendered a compact chat summary with the original report retained. |
| Interview questions for Candidate 010 | Cached selection used. The shared project was quoted once, with distinct React trade-off, TypeScript verification and total-tenure questions. |

These four final live flows passed. The exact final-version live timings were not captured; the cold/warm benchmark above is from iteration 3. Earlier tests verified human report review, persistence restart recovery and all dashboard views. The assignment's actual 5–6 minute recording is still to be produced. All data is fictional; no real employment outcome or generalizable hiring accuracy is asserted.

## Continuous integration policy

The first live Milestone 2 RAG quality-gate run on the agentic-matching pull request completed 43 of 49 cases. Six provider rate-limit errors (`TooManyRequestsError`) left the evaluation incomplete. The completed cases reported recall@5, MRR, answer correctness, citation accuracy, faithfulness and refusal accuracy of 1.0, zero observed permission leaks, and p95 of 1449.48 ms. These partial metrics do not constitute a full-suite pass. The operational-failure and incomplete-evaluation gates correctly failed that run.

The provider-free regression workflow runs both the legacy RAG tests and Milestone 3 agent/dashboard tests on every pull request, without passing API secrets. The live RAG workflow separately checks the PR's changed paths; changes under `milestone2/`, shared root filesystem/dependency/sample-data files or `resumes/` trigger the existing full live quality/latency gate. Other changes, including agent-only and CI-policy-only changes, skip the live job as not applicable. Manual dispatch runs the full live suite regardless of changed paths. No live thresholds, evaluator behavior or failure criteria have been relaxed. A skipped live job is not evidence that a complete live evaluation passed.
