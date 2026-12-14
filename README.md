# Engram

Local-first memory infrastructure for AI agents.

Your agent shouldn't have the memory of a goldfish. But bolting on a vector
database is not enough either. Vector search is cool until your agent starts
confidently remembering things that never happened.

Engram treats memory as state that has to be maintained, not a pile of chunks
that has to be searched. Every memory has evidence behind it, a tenant boundary
around it, a version history, and links to the memories that depend on it. When
a fact changes, Engram can tell you what it replaced and what became stale.

SQLite first. You don't need a distributed cluster to remember someone's
favorite programming language.

## Status

This is the foundation release, not a finished product. The core engine works
and is covered by tests. Anything not listed here is not implemented yet. See
[ROADMAP.md](ROADMAP.md) for the honest version.

Working now:

- Persistent SQLite storage with schema migrations
- Episodic, semantic, procedural and working memory kinds
- Memory creation, retrieval, revision and deletion
- Evidence-backed provenance with immutable source quotes
- FTS5 lexical retrieval with recency and importance ranking
- Transactional writes and optimistic concurrency
- Strict tenant isolation
- Idempotent ingestion with caller-provided keys
- Version history and append-only audit events
- Dependency links with cycle prevention and cascading invalidation
- Explicit contradiction records and resolution
- TTL-expiring working memory
- A small Python API

Not here yet: embedding providers, automatic extraction, consolidation,
background maintenance, token budgeting, a server, MCP, a dashboard, Postgres
or pgvector. The interfaces are not pretending otherwise.

## Requirements

- Python 3.12 or newer
- SQLite built with FTS5 (the standard library build on macOS, Linux and
  Windows has it)

## Install

The package is not published yet. Install from a checkout:

```bash
# from a checkout of the repository
uv sync
uv run python -c "import engram; print(engram.__version__)"
```

## Quickstart

```python
from engram import Engram, MemoryKind, Source, MemoryPatch

engram = Engram("./memory.db")

# A memory without evidence is a rumor. Pass the actual supporting text.
memory = engram.remember(
    "user:alice",
    "Alice deploys the billing service to Fly.io",
    kind=MemoryKind.SEMANTIC,
    tags=["infra", "billing"],
    source=Source(
        kind="conversation",
        id="conversation-42#message-7",
        quote="we moved billing to Fly.io last week",
    ),
    idempotency_key="conversation-42#message-7",
)

results = engram.recall("user:alice", "where does billing run?", limit=5)
for result in results:
    print(result.score, result.memory.content)

# Replaying the same ingestion key does not create a duplicate.
assert (
    engram.remember(
        "user:alice",
        "Alice deploys the billing service to Fly.io",
        source=Source(
            kind="conversation",
            id="conversation-42#message-7",
            quote="we moved billing to Fly.io last week",
        ),
        idempotency_key="conversation-42#message-7",
    ).id
    == memory.id
)

# Revisions keep history. Content changes need new evidence.
updated = engram.revise(
    "user:alice",
    memory.id,
    MemoryPatch(content="Alice deploys the billing service to Railway"),
    source=Source(
        kind="conversation",
        id="conversation-88#message-2",
        quote="billing is on Railway now, Fly was too expensive",
        observed_at="2026-02-01T10:00:00Z",
    ),
    expected_version=memory.version,
    reason="deployment target changed",
)
assert updated.version == 2
assert len(engram.history("user:alice", memory.id)) == 2

engram.forget("user:alice", memory.id, reason="user asked for deletion")
engram.close()
```

Use a context manager if you prefer:

```python
with Engram("./memory.db") as engram:
    ...
```

## Core ideas

**Evidence first.** `remember()` requires a `Source` containing the exact quote
that supports the memory. Revisions that change content require new evidence.
The quote is stored separately and never silently rewritten. Retrieval returns
it next to the memory so the caller can decide whether to trust the summary.

**Tenants are boundaries, not filters.** Tenant ids are validated (letters,
digits, `.`, `_`, `:` and `-`, up to 64 characters), and every table is keyed by
tenant. Every query includes the tenant, and composite foreign keys make
cross-tenant links impossible. Asking for another tenant's memory returns
`NotFoundError`, not an empty result that hints the row exists.

**Memory is versioned.** The current row is the fast path. `memory_versions`
keeps a full snapshot for every revision and invalidation, including who changed
it and why. `audit_events` survives deletion but contains identifiers and hashes,
never memory content.

**Dependencies are explicit.** Link a memory to the fact it was derived from
with `depends_on`. Engram rejects cycles. Deleting or invalidating a memory
invalidates its active dependents in the same transaction. Old facts die. Their
dependent memories should probably get the memo.

**Contradictions are data.** Engram does not guess whether two sentences
contradict each other. You record the contradiction, then resolve it with an
explicit winner. The loser becomes `superseded`, its dependents are invalidated,
and the history stays inspectable. Automatic detection can come later, with
benchmarks and a way to turn it off.

**Deletion means deletion.** `forget()` hard-deletes the memory, its evidence and
its versions, and SQLite runs with `secure_delete` enabled so freed pages are
zeroed. The audit event keeps a content hash so an operator can prove what was
removed without retaining the text. Filesystem snapshots, backups and WAL pages
held by other processes are outside Engram's control, as they are for any
database.

## API at a glance

| Method | What it does |
| --- | --- |
| `remember(...)` | Store a memory with provenance and optional idempotency key |
| `get(tenant, id)` | Fetch one memory by id |
| `recall(tenant, query, ...)` | Lexical search with filters and ranking |
| `revise(tenant, id, patch, ...)` | Create a new version, optionally cascading |
| `invalidate(tenant, id, ...)` | Retire a memory and its dependents |
| `forget(tenant, id, ...)` | Hard-delete a memory |
| `link(tenant, from, to, relation=...)` | Add a dependency or contradiction |
| `unlink(...)` | Remove a link |
| `resolve_contradiction(...)` | Pick a winner and supersede the loser |
| `contradictions(tenant)` | List unresolved contradiction pairs |
| `evidence(tenant, id)` | Read provenance for a memory |
| `history(tenant, id)` | Read version snapshots |
| `audit(tenant, ...)` | Read append-only audit events |
| `stats(tenant)` | Counts by status and kind |

All mutating methods run in a single SQLite transaction. `revise()` accepts
`expected_version` for optimistic concurrency. `recall()` excludes expired and
inactive memories by default.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The design decisions and their tradeoffs live in
[ARCHITECTURE.md](ARCHITECTURE.md). Competitive notes, including what is still
unproven, live in [RESEARCH.md](RESEARCH.md). Security policy is in
[SECURITY.md](SECURITY.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
