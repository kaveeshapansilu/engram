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

The dependency-graph benchmark used to be worse: building a 1,000-node chain took
14.8 s because every `depends_on` insert walked the descendants of its target.
A new node has no dependents yet, so no path can lead back to it; the cycle check
now short-circuits in that case and chain insertion at 1,000 nodes takes 273 ms.
Traversal itself is unchanged at roughly 466 ms for a chain and 465 ms for a star.
Cycle safety is still checked for every edge that could close a loop, and the
1,000-node ceiling is a benchmark limit, not a scale claim.

Not planned in M3: automatic application, a model requirement, a public
contradiction benchmark, or full truth maintenance with nogoods.

## M3.1: Reasoning hardening (done)

- Dependency support is an explicit rule: a dependent stays active only while at
  least one active `depends_on` parent or an active `supports` edge survives.
  Retention propagates outward, and every retained memory is audited.
- A reasoning proposal stores a digest of the content version, evidence and links
  it was generated from. Appending evidence or changing a link makes the
  proposal stale just like a content revision does.
- Duplicate evidence and atomic ingestion replay are covered by regression tests:
  the same source and quote is a no-op, a different source keeps independent
  evidence, and a replayed atomic batch writes nothing.
- The cycle check short-circuits when nothing depends on the new node. Chain
  insertion at 1,000 nodes dropped from 14.8 s to 273 ms without weakening cycle
  safety. Cascading traversal is unchanged.
- Validity boundaries are tested: `valid_from` is inclusive and `valid_to` is
  exclusive.

Known limit: current recall answers "what was valid at this instant" and can
include a retired memory when asked for history. It does not reconstruct the
transaction-time belief state, and it does not rewrite old content versions.

## M4: Adaptive memory intelligence (done)

- Consolidation and conservative duplicate merging with explicit evidence.
- Evidence-preserving summaries, never treated as verified facts.
- Importance, freshness and retention policies. Adaptive forgetting protects
  important memories and distinguishes archival from hard deletion.
- Memory health diagnostics and expiry cleanup.
- A bounded maintenance pipeline, optionally scheduled by the caller, with
  dry-run previews and idempotent execution.

Landed: schema version 8 with `maintenance_proposals`; `RetentionPolicy`,
`MaintenanceAction`, `MaintenanceProposal`, `MaintenanceReport`,
`MemoryAssessment` and `MemoryHealth`; `generate_maintenance_proposals()`,
`maintenance_proposals()`, `get_maintenance_proposal()`,
`apply_maintenance_proposal()`, `reject_maintenance_proposal()`,
`run_maintenance()`, `health()`, `assess()` and `restore()`; exact duplicate
merging, extractive summaries, archive/expire/forget actions and stale-state
protection. `stats()` reports pending and stale maintenance proposals.

Acceptance: maintenance is conservative by default, reversible where possible,
keeps provenance and dependency correctness, and never runs inference inside a
write transaction. It works without a model.

## M5: Context intelligence (done)

- Token-budget-aware selection with pluggable counting and an explicit
  estimation fallback.
- Relevance, importance, freshness and evidence-aware ranking, redundancy
  reduction and dependency-aware assembly.
- Uncertainty and provenance survive packing.
- Configurable formatting and explainable inclusion/exclusion decisions.
- Deterministic predictive recall from task context or access patterns, with an
  optional provider that is never required.

Landed: `ContextPolicy`, `ContextFormat`, `ContextScore`, `ContextCandidate`,
`ContextItem`, `ContextExclusion`, `ContextExclusionReason` and `ContextPackage`
in `context.py`; `TokenCounter`, `EstimatedTokenCounter` and
`CallableTokenCounter`; `assemble_context()` and `predict_context()` on the
engine; hard-budget rendering that includes headers, separators and provenance;
redundancy by token-set overlap; depth-limited active dependency context; and
`benchmarks/context_eval.py`.

Acceptance: the token budget is a hard ceiling on the rendered block, the package
reports `exact_counting` separately from `estimated_counting`, and selection is
measured against a retrieval-only baseline. The evaluation uses 17 synthetic
memories and 8 hand-labelled queries with a 90-token whitespace estimate. The
retrieval-only arm scored 0.938 gold recall, 0.500 gold precision, 0.000 support
recall, 2 forbidden inclusions and 67.0 mean tokens. The packing arm scored 1.000
gold recall, 0.521 gold precision, 1.000 support recall, 2 forbidden inclusions,
2 redundant exclusions, 4 dependency items and 75.8 mean tokens. The fixture is
synthetic and the counter is an estimate; this is not a model evaluation. Both
arms still admitted the two lexical distractors, so relevance scoring alone does
not enforce a hard exclusion.

Not done, and not claimed: model-specific tokenization, calibrated weights,
compression or abstractive summaries, and evaluation on a real agent transcript.

## M6: Developer ecosystem (done)

- Public Python API polish, FastAPI service with authentication and tenant
  resolution, MCP server, and a CLI for operations and inspection.
- Integration examples, a minimal Docker deployment and optional dependency
  groups. The default install stays offline and lightweight.
- Narrow MCP tools with explicit safeguards for destructive operations.

Landed: the `engram` CLI; `engram.api` with a static bearer authenticator,
principal-derived tenants, per-route scopes, request bounds and structured
errors; `engram.mcp_server` and `engram-mcp` with one-tenant binding, read tools,
opt-in writes and an opt-in destructive delete; `server` and `mcp` extras;
offline examples; and a non-root container image.

Acceptance: the service resolves the tenant from the authenticated principal and
refuses a mismatched header or a tenant in the body; bodies over 256 KB are
refused when declared; destructive operations need a scope and a confirmation;
and the wheel installs and runs with only Pydantic and SQLite. The image starts
only with an auth file, answers `/healthz`, returns 401 without a token and 200
with one.

Not done: token rotation or a user database, OAuth, TLS termination, a published
image or package, and MCP resources or prompts. The MCP extra targets the 2.x SDK
only. Rate limiting landed in M6.1.

## M6.1: Adapter and context hardening (done)

- Measure the request body limit on received and chunked bytes, not just a
  declared `Content-Length`, and test malformed and interrupted bodies
- Review authentication, scope checks, tenant resolution and destructive
  safeguards under the HTTP and MCP adapters
- Add a relevance floor to context selection without filtering dependency
  support, and a tokenizer adapter that does not add a tokenizer dependency
- Add a context holdout split so filtering is not tuned and reported on the same
  rows
- Verify maintenance, evidence, deletion and MCP tool metadata with regression
  tests

Acceptance: the body limit applies to what arrives, a low-relevance parent can
still appear as support, and the context evaluation reports dev and holdout
separately.

## M7: Production essentials (done)

- Configurable body, concurrency and per-principal rate limits, with failed
  authentication attempts limited separately
- Documented single-process and multi-process limits instead of pretending the
  in-memory bucket is global
- `/readyz` plus `Engram.ping()` for readiness without a write
- Online `Engram.backup()` and an `engram backup` CLI command
- Deployment notes for TLS, reverse proxies, shutdown, backup, restore and
  migrations
- Build checks that keep the base install lightweight

Acceptance: the service fails closed without an auth file, refuses oversized and
over-capacity requests with honest status codes, reports readiness, and can take
a snapshot without stopping writers.

Not done: distributed rate limiting, automatic token rotation, a metrics
endpoint, a TLS listener and a published container image.

## M8: Evaluation (done, with limits)

- One reproducible suite over the existing write, retrieval, reasoning and graph
  benchmarks
- Deterministic capability checks for temporal validity, contradictions,
  dependency invalidation, evidence, maintenance, deletion, context, unanswerable
  queries and tenant isolation
- Separate tuning, evaluation and holdout rows where the fixtures support them
- Documented opt-in real-model evaluation, with no paid inference or large
  downloads in the default path

Acceptance: `benchmarks/suite.py --quick` runs offline, a failed capability check
is visible, and the documentation says which numbers are measured and which are
not.

Not done: LoCoMo, LongMemEval, hosted-model evaluation, a calibrated relevance
threshold and an independent comparison against another framework. No model was
run for this candidate.

## M9: Alpha release candidate (prepared, not publishable)

- Version `0.3.0a1`, a changelog, public API docs, deployment and security docs,
  dependency attribution and a release checklist
- Build-only release workflow with wheel and sdist checks, no publishing
- Clean-install tests for the base wheel, the extras and the sdist

Acceptance: the candidate can be built, installed and exercised from an artifact.

Blockers: the distribution is `engram-py` and the name was available on PyPI at
review time, but it is not claimed or published; the local real-model evaluation
is small; and there was no external security review. See `RELEASE_CHECKLIST.md`.
The repository stays private and nothing was published.

## Not planned

- A generic vector database.
- A hosted service owned by this project.
- Silent extraction, silent consolidation or silent contradiction resolution.
- Telemetry that is on by default.
- A dashboard before the engine is worth looking at.
