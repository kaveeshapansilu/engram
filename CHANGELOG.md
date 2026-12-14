# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and
the project uses semantic versioning once there is a stable public API.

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
