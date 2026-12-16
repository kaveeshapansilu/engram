# API

The Python API is the source of truth. The CLI, HTTP service and MCP server are
adapters with fewer capabilities. This page is a map; the docstrings and tests
are the exact contract.

```python
from engram import Engram

with Engram("./memory.db") as engram:
    ...
```

`Engram` owns one SQLite connection and serializes access to it. It is safe to
share one instance between threads, but every call is serialized, so a pool of
engines on the same file buys little. Use one instance per process unless you
have measured otherwise.

## Install

```bash
pip install --pre engram-local
```

Extras are installable from PyPI with `pip install "engram-local[server]"` or
from a checkout with `uv sync --extra server`:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `server` | FastAPI, uvicorn | `engram.api` |
| `mcp` | MCP SDK 2.x | `engram-mcp` |
| `semantic` | sentence-transformers | local neural embeddings |
| `fast` | numpy | faster batch vector scoring |

The base install is Pydantic and SQLite. Importing `engram` does not import
FastAPI, MCP, numpy or a model runtime.

## CLI

The `engram` entry point is a local operator tool. `engram --help` lists the
commands, `engram --version` prints the installed version, `engram doctor` runs
read-only runtime and database diagnostics, and `engram health` shows expired,
stale and duplicate counts for a tenant. Global flags (`--db`, `--tenant`,
`--json`) go before the command. `--json` output is machine-readable and never
contains color codes. See the README for examples.

## Opening a database

`Engram(path, *, busy_timeout_ms=5000, embedder=None, extractor=None, reasoner=None)`

- `path` may be `":memory:"`.
- Missing parent directories are created. The database is migrated on open.
- A newer schema than the installed binary knows about raises `StorageError`.
- Optional providers are caller-supplied. The core never constructs one.
- `close()` is idempotent from the caller's side; use the context manager.
- `ping()` returns `True` when a trivial query works and raises `StorageError`
  after the connection is closed.
- `backup(destination)` writes a consistent snapshot and refuses to overwrite.
- `schema_version` reports the applied migration number.

## Writing

All writes are transactional. A failure leaves no partial memory.

| Method | Notes |
| --- | --- |
| `remember(tenant, content, *, source, kind=..., tags=..., ...)` | Evidence is required |
| `revise(tenant, id, patch, *, source=None, expected_version=None, cascade=False)` | New content needs new evidence |
| `invalidate(tenant, id, *, cascade=True)` | Reversible, keeps content |
| `restore(tenant, id)` | Active again if the state allows it |
| `supersede(tenant, winner_id, loser_id, *, reason=...)` | Older claim retires |
| `forget(tenant, id, *, reason=...)` | Hard delete, content cannot be recovered |
| `link(tenant, from_id, to_id, *, relation=...)` | Cycle-checked for `depends_on` |
| `unlink(tenant, from_id, to_id, *, relation=...)` | Removes one link |

`expected_version` gives optimistic concurrency. `IdempotencyConflictError`
means the key was reused with different content. `CycleError` means a dependency
edge would create a cycle. `InvalidStateError` means the operation is not legal
for the memory's current status.

## Reading and recall

| Method | Notes |
| --- | --- |
| `get(tenant, id)` | One memory or `NotFoundError` |
| `recall(tenant, query, *, limit=10, ...)` | Ranked results, expired and inactive excluded by default |
| `recall_with_diagnostics(...)` | Adds requested/actual strategy and degradation details |
| `evidence(tenant, id)` | Provenance quotes and trust |
| `history(tenant, id)` | Version snapshots, oldest first |
| `explain(tenant, id)` | Evidence, history, links, proposals and audit |
| `stats(tenant)` | Counts by status and kind |
| `health(tenant, ...)` | Expired, stale, duplicate and protected counts |
| `assess(tenant, id, ...)` | Importance, freshness and support scores |
| `audit(tenant, ...)` | Append-only events with ids and hashes, no content |

Recall filters include kinds, tags, time windows, `as_of`, `include_inactive`,
`include_expired` and `exclude_conflicted`. A query is tokenized and quoted
before it reaches FTS5. Use bound parameters for anything else; do not build SQL
from caller text.

Retrieval modes are `lexical`, `hybrid` and `semantic`. `semantic` requires an
embedding provider. If a provider fails during hybrid recall, the engine
degrades to lexical and reports it; semantic-only recall raises instead of
returning results that were not semantically ranked.

## Reasoning

Reasoning is proposal-based, never silent:

```python
report = engram.generate_reasoning_proposals("user:alice", provider=provider)
for proposal in report.proposals:
    engram.apply_proposal("user:alice", proposal.id)
```

`generate_candidates()` is deterministic and does not call a model.
`generate_reasoning_proposals()` calls the provider outside the write
transaction and stores typed proposals. `apply_proposal()` re-checks content,
evidence and link digests; if anything moved, it raises `ConflictError` rather
than writing against a stale snapshot. `reject_proposal()` closes one without a
write. A provider may not name memories it was not shown, add fields or return a
non-typed decision.

## Maintenance

Maintenance is dry run by default:

```python
report = engram.run_maintenance("user:alice", dry_run=True)
for item in report.proposals:
    print(item.action, item.memory_ids, item.reason)
```

`generate_maintenance_proposals()` stores pending items. `apply_maintenance_proposal()`
applies one. `reject_maintenance_proposal()` closes one. Expiry and archive keep
content and evidence. Exact-duplicate merge unions evidence. Summaries are marked
derived and unverified. Hard delete needs `allow_hard_delete` and an explicit
retention window, and is refused for protected memories.

## Context

`assemble_context(tenant, query, *, policy=..., counter=..., format=...)` returns
a `ContextPackage` with items, text, token use, exclusions and diagnostics. The
budget is a hard ceiling on rendered text. `ContextPolicy` controls candidate
count, per-item limits, dependency inclusion, redundancy reduction,
`min_relevance` and `coverage_exponent`. The coverage discount multiplies a
candidate's normalized relevance by the fraction of query terms it contains;
the default `0.5` is a square root, and `0.0` disables it.

`predict_context()` adds task terms and optional provider-suggested queries. The
provider may only return query strings, bounded by count and length. It cannot
select ids.

Token counting is pluggable:

- `EstimatedTokenCounter` is the default and is approximate.
- `CallableTokenCounter` wraps your function and reports whatever exactness you
  claim.
- `EncoderTokenCounter` wraps an object with `encode(text) -> Sequence[int]` and
  reports `exact=True`. Use a tokenizer you trust.

Nothing in context assembly calls a model or writes to storage.

## Extraction and ingestion

`extract_candidates()` validates without writing. `ingest()` chunks text,
extracts candidates, verifies that each quote exists verbatim in its chunk,
checks content support, then stores the accepted candidates with evidence.

Rejected candidates are returned with a reason. A provider failure in one chunk
is reported in `chunk_errors` and does not silently drop the other chunks.
Extraction is not a trust upgrade: a malicious source can still contain a
plausible lie. Evidence makes it traceable, not true.

## Embeddings

`EmbeddingProvider` is a small protocol. The bundled
`HashingEmbeddingProvider` is deterministic and offline. The optional
`SentenceTransformerEmbeddingProvider` loads a local model and refuses to
download unless you pass `allow_download=True`. Vectors live in a side table keyed
by model identity and content hash; a vector whose hash no longer matches is
ignored. `embed_pending()` backfills missing vectors.

## Errors

All expected failures derive from `EngramError`:

| Error | Meaning |
| --- | --- |
| `InvalidInputError` | Bad identifier, field, time or caller input |
| `InvalidQueryError` | Query cannot be tokenized into a usable FTS expression |
| `NotFoundError` | The row does not exist in this tenant |
| `ConflictError` | Version, proposal or state conflict |
| `IdempotencyConflictError` | Key reused with different content or tenant |
| `InvalidStateError` | Operation not allowed for the current status |
| `CycleError` | Dependency edge would create a cycle |
| `StorageError` | SQLite or migration failure |
| `EmbeddingError` | Provider or vector failure |
| `ExtractionError` | Provider or validation failure |
| `ReasoningError` | Provider or proposal validation failure |

Do not catch bare `Exception` around engine calls. A `StorageError` usually means
the process should stop serving, not retry in a loop.

## Stability

The alpha line may change signatures between minor versions. The invariants in
[ARCHITECTURE.md](ARCHITECTURE.md) are the part that should not change: evidence
on every write, tenant in every query, versions on content change, cycle checks,
transactional writes, and deletion that removes content.

Model/provider protocols are intentionally small and may gain optional members.
A caller-supplied provider should implement the documented protocol and tolerate
engram calling it from a worker thread during ingestion or recall.

## Versioning

The package follows semantic versioning once the public API stabilizes. Alpha
releases may break. The installed version is available as `engram.__version__`
and matches the package metadata.
