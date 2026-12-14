# AGENTS.md

Instructions for coding agents and humans who want the short version.

## Commands

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python benchmarks/bench.py --count 1000 --queries 100
```

Run all four checks before claiming a change is done. A passing test suite with a
type error is not done.

## Non-negotiable invariants

1. Every memory has evidence. Do not add a write path that skips provenance.
2. Every query that touches memory tables includes `tenant_id`.
3. Tenant-owned foreign keys are composite and include `tenant_id`.
4. Content changes create a version. No silent overwrites.
5. Dependency links are cycle-checked before insertion and cascade invalidation
   is cycle-safe.
6. Deletion removes memory content, evidence and versions. Audit keeps ids and
   hashes only.
7. Writes are transactional. A failure must leave no partial memory.
8. No telemetry, no hidden network calls, no credentials in the core.
9. FTS input is tokenized and quoted. Never interpolate caller text into SQL.
10. Do not weaken an invariant to make a feature easier. Rework the feature.

## Repository map

- `src/engram/engine.py`: public API and SQL
- `src/engram/models.py`: Pydantic models and normalization
- `src/engram/db.py`: connection, pragmas, migrations
- `src/engram/retrieval.py`: query construction and scoring
- `src/engram/migrations/`: append-only SQL migrations
- `tests/`: behavior, isolation, concurrency and properties
- `ARCHITECTURE.md`: why the pieces exist
- `RESEARCH.md`: what other projects do and what remains unproven

## Schema changes

Add a new `NNN_name.sql` migration. Never edit an applied migration. The runner
wraps each migration and its bookkeeping in one transaction, so do not put
`COMMIT` in the file. Add a migration test.

## Tests

Use specific exceptions. Do not use `pytest.raises(Exception)`. Do not sleep to
synchronize threads. Do not mark a feature complete because a happy path passes;
add the failure path.

For retrieval or write-path changes, run the benchmark and report the numbers and
methodology. Do not commit generated output. Do not compare against another
framework unless both were run under equivalent conditions.

## Style and tone

- Strict types. Pydantic at boundaries.
- Comments explain why, especially for transaction and graph logic.
- Developer-facing prose is plain, dry and specific.
- No corporate filler, no em dash, no excessive badges, no fake enthusiasm.
- Security and API docs stay literal. Humor does not belong in an error path.
- Do not fabricate contributors, history, adoption, benchmarks or authorship.
- Do not add an author name, organization, AI branding or promotional link.

## Ownership

The maintainer controls the repository, accounts, credentials and publishing.
Do not publish packages, images or releases. Do not add CI secrets. Do not create
accounts or external services on the project's behalf.

## Current state

The foundation engine is implemented and tested. Semantic retrieval, extraction,
consolidation, a server, MCP and a dashboard are not. Check `ROADMAP.md` before
starting work and update this file only when the invariants change.
