# Roadmap

This is ordered by dependency, not by how impressive the feature sounds. The
foundation has to keep its invariants before anything is stacked on top.

## M0: Foundation (done)

- SQLite with migrations, WAL and transactional writes
- Memory kinds, CRUD, evidence-backed provenance
- FTS5 lexical retrieval with filters and transparent scoring
- Tenant isolation enforced by schema and queries
- Idempotent ingestion, optimistic concurrency
- Version history, audit events, hard deletion
- Dependency links, cycle prevention, cascading invalidation
- Explicit contradictions and resolution
- Unit, property, isolation and concurrency tests
- Synthetic latency/recall benchmark

Acceptance: the test suite passes on Python 3.12 and 3.13, lint and strict type
checks pass, and every listed operation has a test that exercises failure paths.

## M1: Hybrid retrieval (done)

- Define a small `EmbeddingProvider` protocol. No framework lock-in.
- Store embeddings outside the `memories` table so lexical-only databases still
  open cleanly.
- Add a deterministic local embedder for tests, and optional providers for local
  models and hosted APIs. The core must still work without one.
- Combine lexical and semantic candidates using reciprocal rank fusion.
- Measure retrieval quality and latency before claiming an improvement. Extend
  the benchmark with a labeled retrieval set.
- Decide on a vector index based on measurements, not fashion. Exact scan first,
  `sqlite-vec` or pgvector only if the numbers demand it.

Landed: `EmbeddingProvider`, `CallableEmbeddingProvider`,
`HashingEmbeddingProvider`, a `memory_embeddings` side table keyed by model and
content hash, embedding on write and revision, `embed_pending()` for backfills,
RRF recall, per-result `strategy`, `lexical_score` and `semantic_score`, and a
benchmark with exact and typo-labeled queries. The exact scan stays. No index has
earned its place yet.

Acceptance: hybrid recall has a reproducible evaluation, lexical fallback is
unchanged, and a missing embedding provider degrades instead of failing writes.

## M1.1: Retrieval hardening (done)

- Move provider calls out of write transactions. A slow model must not hold the
  SQLite write lock, and a revision raced by another writer must retry instead
  of overwriting a newer version.
- Record provider, revision and dimensions next to each vector. A model name
  alone cannot tell two providers apart, and a dimension check is not an
  identity check.
- Skip corrupt vectors and count them. Report stale vectors separately, and only
  when the caller asks for diagnostics.
- Degrade to lexical retrieval when the provider fails at query time, and say so
  in `RecallDiagnostics` instead of raising.
- Keep exact token matches ahead of prefix neighbours. FTS5 prefix matching is
  useful and blunt; `service42` should not lose to `service420`.
- Make ranking deterministic. Equal scores break by memory id, not by heap
  insertion order.
- Add a genuinely semantic local provider behind an optional extra, with
  downloads off by default.
- Add a labeled retrieval-quality evaluation beside the synthetic benchmark.

Acceptance: all of the above has a test, the evaluation is reproducible offline,
and the benchmark reports the tail latency rather than hiding it.

Not done, and not claimed: approximate indexes, calibrated relevance thresholds,
and evaluation on LoCoMo or LongMemEval.

## M2: Extraction and ingestion (done)

- LLM provider interface with structured outputs and timeouts.
- Candidate extraction that produces content, kind, tags and per-candidate
  evidence, never a memory without a quote.
- Verification step before persist: the quote must exist in the source and the
  candidate must be attributable.
- Idempotent conversation/document ingestion with chunk-level keys.
- Prompt injection tests where the source text tries to instruct the extractor.
- Trust levels on sources so retrieval can distinguish user statements from
  tool output or web content.

Landed: `ExtractionProvider`, `CallableExtractionProvider`,
`SentenceExtractionProvider`, `ExtractedCandidate`, `ExtractionRequest`,
`extract_candidates()`, `ingest()`, `IngestionReport`, chunking with offsets,
quote-existence and support checks, reserved-metadata rejection, per-tenant
content deduplication, chunk-scoped idempotency keys, and `trust` on evidence
(schema version 4).

Acceptance: extraction failures are visible, partial batches cannot silently
drop facts, and prompt injection test cases cannot bypass the evidence check.

Not done, and not claimed: a hosted LLM client, prompt templates, a supervised
extraction-quality benchmark, cross-document entity resolution, and trust-based
recall filtering. Extraction quality is covered by deterministic tests and an
offline sentence baseline, not by a model evaluation.


## M3: Memory reasoning and truth maintenance (done)

- Explicit validity windows separate from recording time. Occurrence and
  observation timestamps survive out-of-order and late evidence, and nothing is
  invented when the caller does not know.
- Relationship semantics for dependency, contradiction, supersession and
  support, with cycle checks only where propagation applies.
- Contradiction candidate generation as a deterministic, inspectable step,
  separate from classification.
- A strictly typed reasoning provider that proposes decisions. It cannot write
  SQL, choose unknown ids or bypass validation.
- Reviewable proposals: inspect, apply, reject, idempotent generation, stale
  version protection and one transaction per application.
- Supersession that preserves history and conservative, evidence-backed
  resolution. Ambiguous cases stay pending.
- Dependency reassessment that keeps a dependent alive when alternative support
  survives, and records why.
- Reasoning-aware retrieval and diagnostics, plus explanation and inspection
  APIs for a memory's evidence, history, links and proposals.
- A synthetic reasoning evaluation and a dependency-graph benchmark.

Landed: schema version 6 with `valid_from`, `valid_to`, `superseded_by`,
`supersedes` and `supports` links, `reasoning_proposals`;
`recall(as_of=..., include_inactive=..., exclude_conflicted=...)`;
`supersede()`; `generate_candidates()`; `ReasoningProvider`,
`CallableReasoningProvider` and `HeuristicReasoningProvider`; proposal
generation, inspection, application and rejection; stale-version checks;
`reassess_dependents()` with alternative support; `explain()`;
`benchmarks/reasoning_eval.py` and `benchmarks/graph_bench.py`.

Acceptance: stale proposals cannot be applied, a proposal never resolves a pair
it did not describe, history survives every supersession, and all of the above
has tests for the failure paths.

Measured on the synthetic reasoning set: candidate generation found 4/4 labelled
conflict pairs with one false positive (6/7 precision, 100% recall). The
heuristic provider found 3/4 conflicts with one false positive (75% precision and
recall). The oracle pipeline applied 7 proposals, created 3 contradictions and 1
supersession, and left nothing pending. These numbers describe the fixture and
the baseline, not a model.

The dependency-graph benchmark is honest about the cost: cascading invalidation
of a 1,000-node chain took 474 ms median, and a 1,000-node star took 619 ms
median. Building the chain was much slower than building the star because each
`depends_on` insert walks the descendants of its target. That is a known
limitation of the current cycle check, not a solved problem.

Not planned in M3: automatic application, a model requirement, a public
contradiction benchmark, or full truth maintenance with nogoods.

## M3.1: Consolidation and forgetting

- Duplicate and near-duplicate detection with an explicit merge operation.
- Observation-style memories derived from multiple evidence rows, linked to
  their inputs.
- Decay and retention policies by kind, age, access and importance.
- A maintenance command that expires working memory, proposes merges and reports
  health. Proposals stay reviewable; no silent rewrites.
- Health metrics: orphan rate, contradiction rate, stale dependents, evidence
  coverage.

Acceptance: consolidation is deterministic, versioned, reversible where
possible, and every derived memory has a dependency path to its inputs.

## M4: Context optimization

- Token-budget-aware packing across memories and evidence.
- Deduplication and conflict grouping before a context is returned.
- Predictive recall based on current task context, with a measured hit rate.
- A budget API that reports what was included, what was dropped and why.

Acceptance: a returned context never exceeds its budget, and the packer has
tests for ties, conflicts, expired memories and large evidence quotes.

## M5: Interfaces

- FastAPI service with authentication hooks, tenant middleware and explicit
  request limits.
- MCP server exposing remember, recall, revise and forget.
- TypeScript client generated from a stable schema.
- A small Next.js inspector for local use. Read-only first.
- OpenTelemetry instrumentation, off by default, with no content in spans.

Acceptance: the HTTP surface has the same tenant and deletion semantics as the
Python API, and no endpoint can be used without a tenant.

## M6: Scale and operations

- PostgreSQL and pgvector storage adapter with the same test suite.
- Migrations and schema compatibility checks for both backends.
- Docker image for the service and a local development compose file.
- Soak tests for concurrent writers, large dependency graphs and long-running
  maintenance jobs.
- Cost and storage benchmarks with documented methodology.

Acceptance: the Postgres adapter passes the isolation and concurrency suite, and
benchmarks are reproducible from a clean checkout.

## Not planned

- A generic vector database.
- A hosted service owned by this project.
- Silent extraction, silent consolidation or silent contradiction resolution.
- Telemetry that is on by default.
- A dashboard before the engine is worth looking at.
