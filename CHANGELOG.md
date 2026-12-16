# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and
the project uses semantic versioning once there is a stable public API.

## 0.3.0a3 - 2026-12-16

Developer experience and package metadata. No memory engine changes.

### Added

- `engram --version` and a custom `engram --help` screen with the ASCII mark
  and first-run examples
- `engram doctor`, a read-only runtime, SQLite, database, schema and optional
  extra check with human and `--json` output
- Package metadata for the author and project URLs

### Changed

- Human-readable `engram health` and `engram stats` output is aligned and uses
  status indicators; `--json` output is unchanged
- CLI colors are enabled only for capable terminals and respect `NO_COLOR` and
  `TERM=dumb`
- Documentation now reflects the published alpha on PyPI instead of describing
  the package as unpublished

## 0.3.0a2 - 2026-12-15

Distribution rename. No engine changes.

### Changed

- The distribution is `engram-local`, matching the accepted PyPI trusted
  publisher. The import package, CLI, MCP entry point, environment variables and
  repository name are unchanged.
- Version bumped for the second private alpha package.

## 0.3.0a1 - 2026-12-15

Alpha release candidate. Hardening, production essentials, evaluation and
packaging. The package and container image were published as private alpha
artifacts.

### Added

- `RecallDiagnostics` and `recall_with_diagnostics()`, reporting the requested and
  actual strategy, embedding identity, candidate counts, stale and invalid vector
  counts, and degradation reason
- `provider` and `revision` columns on `memory_embeddings` (schema version 3), so
  two providers using the same model name cannot share vectors
- `SentenceTransformerEmbeddingProvider` behind the optional
  `engram-py[semantic]` extra, with downloads disabled by default
- `retrieval="semantic"` for vector-only recall, useful for honest evaluation
  rather than for production defaults
- A labeled retrieval-quality evaluation in `benchmarks/retrieval_eval.py`
- `ExtractionProvider`, `CallableExtractionProvider` and a deterministic
  `SentenceExtractionProvider`
- `ExtractedCandidate`, `ExtractionRequest`, `ExtractionPreview` and
  `IngestionReport`
- `extract_candidates()` for validated, non-persisted extraction output
- `ingest()` with deterministic chunking, quote spans, chunk-scoped idempotency
  keys and per-tenant exact-duplicate skipping
- Quote-existence, content-support and reserved-metadata checks before any write
- `trust` on evidence (schema version 4), derived from the source kind and
  overridable at ingestion
- `valid_from`, `valid_to` and `superseded_by` on memories and versions (schema
  version 5), with `as_of` recall and explicit `supersede()`
- `supersedes` and `supports` link relations; cycle checks now apply only to
  `depends_on`
- `ReasoningProvider`, `CallableReasoningProvider` and a conservative
  `HeuristicReasoningProvider`
- Deterministic contradiction candidate generation in `generate_candidates()`
- Reviewable reasoning proposals (schema version 6) with
  `generate_reasoning_proposals()`, `proposals()`, `get_proposal()`,
  `apply_proposal()` and `reject_proposal()`
- Stale-version protection, per-snapshot idempotency keys and transactional
  application for proposals
- A base-state digest on proposals (schema version 7), so appended evidence or a
  changed dependency/support link also marks a proposal stale
- `reassess_dependents()` and alternative `depends_on`/`supports` justification
  during cascading invalidation
- `explain()` returning evidence, versions, links, proposals and audit for one
  memory
- `benchmarks/reasoning_eval.py` and `benchmarks/graph_bench.py`
- Reviewable maintenance proposals (schema version 8) with `RetentionPolicy`,
  `generate_maintenance_proposals()`, `apply_maintenance_proposal()`,
  `reject_maintenance_proposal()` and `run_maintenance()`
- `health()` diagnostics, `assess()` importance/freshness scoring and `restore()`
  for reversible archival
- Exact duplicate merging with evidence union and dependency repointing, and
  extractive summaries marked derived and unverified
- Stale-state protection, idempotent generation and policy bounds for maintenance
- `assemble_context()` for hard-budget context packing with provenance,
  redundancy reduction and dependency-aware assembly
- `ContextPolicy.min_relevance` with a `low_relevance` exclusion reason, applied
  to recall items but not dependency support
- `EncoderTokenCounter` for any tokenizer with `encode(text) -> Sequence[int]`
- Request body limits measured on received chunked bytes, with replay and
  disconnect handling
- Process concurrency, per-principal rate and failed-authentication limits
- `/readyz`, `Engram.ping()` and online `Engram.backup()` with an `engram backup`
  command
- A reproducible evaluation suite in `benchmarks/suite.py`, including
  deterministic capability checks and a context holdout split
- `benchmarks/model_eval.py`, a bounded local extraction, reasoning and context
  evaluation against an Ollama endpoint, with no downloads and no non-local host
  unless `--allow-remote` is passed
- `ContextPolicy.coverage_exponent`, which discounts a candidate by the fraction
  of query terms it contains, defaulting to `0.5`; `0.0` disables it
- `API.md`, `DEPLOYMENT.md`, `THIRD_PARTY.md` and `RELEASE_CHECKLIST.md`
- Build-only release workflow with clean wheel and sdist install checks
- `predict_context()` for deterministic predictive recall, with an optional
  query-suggestion provider and an access-frequency weight
- `TokenCounter`, `EstimatedTokenCounter` and `CallableTokenCounter`, plus
  explicit `exact_counting`/`estimated_counting` reporting on the package
- `ContextPolicy`, `ContextFormat`, `ContextPackage` and per-candidate
  `ContextExclusion` reasons
- `benchmarks/context_eval.py`, comparing packing with a retrieval-only arm
- `engram` CLI for remember, recall, get, explain, stats, health, maintenance,
  context and predict, with JSON output
- Optional `server` extra: an authenticated FastAPI service whose tenant comes
  from the bearer principal, with scopes, bounded requests and structured errors
- Optional `mcp` extra: `engram-mcp`, bound to one tenant, with read tools
  always on, writes on by default, and hard delete behind `--allow-forget` plus
  `confirm="DELETE"`
- Offline examples for the Python API, the HTTP client, MCP configuration and an
  auth file
- A minimal non-root `Dockerfile` and `.dockerignore`, plus a check that the base
  install imports neither FastAPI nor the MCP SDK

### Changed

- The distribution is `engram-py`. The import package stays `engram`, and the
  CLI, MCP entry point and `ENGRAM_*` environment variables are unchanged.
- `revise()` probes and embeds outside the write transaction, then applies a
  version-checked update with bounded retries. A pinned `expected_version`
  conflict is still raised, not retried.
- `recall()` degrades to lexical retrieval when the provider fails at query time
  and records why. `retrieval="semantic"` still raises, because there is no
  meaningful fallback.
- Lexical and fused ranking break score ties by memory id. Identical scores now
  produce identical order across runs.
- Exact token coverage boosts literal matches over prefix neighbours, and
  reciprocal rank fusion accepts optional weights.
- Cascading invalidation now keeps a dependent when another active parent or a
  `supports` edge survives, and audits the retention.
- The dependency cycle check no longer walks descendants when nothing depends on
  the node being linked. Building a 1,000-node chain dropped from 14.8 s to
  273 ms; cycle detection is unchanged for edges that could close a loop.
- `stats()` reports pending and stale maintenance proposals.
- `stats()` reports pending and stale reasoning proposals.
- The reasoning benchmark applies proposals in fixture-key order, so the applied
  and stale counts no longer depend on the process hash seed.
- The labeled retrieval fixture gives the old office claim a closed validity
  window, so `outdated` is no longer an expected failure.

### Fixed

- Corrupt, non-finite and zero-length stored vectors are skipped and counted
  instead of failing the whole recall.
- Vectors whose content hash no longer matches the memory are excluded from the
  semantic candidate list and counted as stale.
- HTTP recall no longer moves access counters for a read-scope principal.
  `track_access` is off by default and needs the `write` scope.
- A 5xx HTTP response returns a generic detail instead of a SQLite or provider
  message.
- The HTTP rate-limiter key table is bounded at 10,000 entries and evicts the
  least recently used key.
- The MCP `read_memory` tool returns evidence, as its docstring promised.
- MCP `forget_memory` is no longer annotated idempotent; a repeat call raises
  `NotFoundError`.
- Forgetting a memory also hard-deletes summaries derived from its quotes, so
  `explain` and inactive recall cannot still surface the text.
- A maintenance hard delete records the content hash in its audit event, matching
  `forget()`.
- A backup destination is created with mode `0600` using `O_EXCL`, closing the
  permission and symlink race.
- Context packing discounts a result by query-term coverage, dropping the
  `analytics-db` distractor on the billing-region query without losing the gold
  row.

### Known limitations

- Reasoning quality is measured on a small synthetic fixture. No hosted or local
  model was evaluated; the heuristic baseline is not a semantic classifier.
- Proposals are never applied automatically.
- The dependency-graph benchmark stops at 1,000 nodes, and chain insertion is
  superlinear because the cycle check walks descendants.
- Maintenance merges exact normalized duplicates only. Near-duplicate detection
  is not implemented and no threshold was measured.
- Summaries are extractive joins of existing quotes, not model paraphrases, and
  are marked unverified. No summary quality was evaluated.
- Context weights and the redundancy threshold are not calibrated. The context
  evaluation is a 17-memory synthetic fixture with a whitespace token estimate.
  The coverage discount removes the known `analytics-db` distractor on the
  billing-region query, but that is one fixture, not a general calibration.
- The default token counter is an estimate and can undercount scripts where
  characters are denser than four per token. Pass a real counter when the budget
  matters.
- Packing re-renders the block for every candidate so the hard budget includes
  framing, which is quadratic in the selected item count. The item ceiling bounds
  the damage.
- The HTTP service uses a static bearer token table. There is no rotation,
  revocation, user database or OAuth flow, and one token maps to one tenant.
  The rate limiter is per process, so multiple workers multiply the configured
  rate.
- Request bodies are measured up to the configured limit, but a reverse proxy
  should still enforce its own limit before traffic reaches Python.
- The container image is built and smoke-tested locally but not published, and
  it contains only the HTTP service, not the MCP server.
- The MCP extra tracks the 2.x SDK. Older 1.x clients are not supported.
- Real-model evidence is bounded to one local `mistral:latest` run over four
  extraction chunks, a reasoning fixture and five context questions. There is no
  hosted-model, LoCoMo, LongMemEval or multi-session result.
- No external security review or penetration test has been performed.
- Package and image publishing is disabled. A PyPI name check is not a
  reservation.
- There is no metrics endpoint, tracing exporter or distributed rate limiter.

## 0.2.0 - 2026-12-15

Hybrid retrieval. The package is not published.

### Added

- `EmbeddingProvider` protocol, `CallableEmbeddingProvider` adapter and a
  deterministic local `HashingEmbeddingProvider`
- `memory_embeddings` side table keyed by tenant, memory and model, with the
  content hash used to reject stale vectors
- Embedding on `remember()` and content-changing `revise()`
- `embed_pending()` backfill in committed batches
- Reciprocal rank fusion of lexical and vector candidates
- `retrieval`, `min_similarity`, per-result `strategy`, `lexical_score` and
  `semantic_score` on `recall()`
- Benchmark with exact and typo-labeled queries, lexical versus hybrid quality,
  latency and storage

### Changed

- `recall()` returns hybrid results when an embedder is configured. Without one,
  or with `retrieval="lexical"`, the lexical path is unchanged.
- Schema version is 2. Existing databases migrate in place.

### Known limitations

- The vector scan is exact and linear in the tenant's embedding count.
- The bundled embedder handles typos and morphology, not synonyms. Bring a real
  provider for semantic retrieval.
- No approximate index. It will be added only if measurements justify it.
- No automatic extraction, consolidation, dreaming or decay policy.
- Contradictions must be recorded and resolved explicitly.
- Working memory expiry is enforced during recall, not by a background job.
- The dependency graph has not been load-tested at tens of thousands of edges.
- Package publishing and release automation are not configured.

## 0.1.0 - 2026-12-15

Initial foundation release. The package is not published.

### Added

- Persistent SQLite storage with numbered migrations and WAL mode
- Episodic, semantic, procedural and working memory kinds
- `remember`, `get`, `recall`, `revise`, `invalidate`, `forget`, `link`, `unlink`
- Evidence-backed provenance with immutable source quotes
- FTS5 lexical retrieval with tenant, kind, tag, status, expiry and time filters
- Transparent BM25, recency and importance scoring
- Idempotent ingestion with tenant-scoped keys
- Optimistic concurrency through `expected_version`
- Version snapshots and append-only audit events
- Dependency links with cycle detection and cascading invalidation
- Explicit contradiction links and resolution with a chosen winner
- Hard deletion with dependent invalidation and minimal audit records
- Strict tenant isolation with composite foreign keys
- Public exception hierarchy and strict type annotations
- Unit, property, isolation and concurrency tests
- Synthetic retrieval latency and storage benchmark

### Known limitations

- Lexical retrieval only. No embeddings or semantic search.
- No automatic extraction, consolidation, dreaming or decay policy.
- Contradictions must be recorded and resolved explicitly.
- Working memory expiry is enforced during recall, not by a background job.
- The dependency graph has not been load-tested at tens of thousands of edges.
- Package publishing and release automation are not configured.
