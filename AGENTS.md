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
6. Deletion removes memory content, evidence, versions and vectors. Audit keeps
   ids and hashes only.
7. Writes are transactional. A failure must leave no partial memory.
8. No telemetry, no hidden network calls, no credentials in the core.
9. FTS input is tokenized and quoted. Never interpolate caller text into SQL.
10. Embeddings are derived data. Store them outside `memories`, key them by
    model, and ignore any vector whose content hash no longer matches.
11. Do not weaken an invariant to make a feature easier. Rework the feature.

## Repository map

- `src/engram/engine.py`: public API and SQL
- `src/engram/models.py`: Pydantic models and normalization
- `src/engram/db.py`: connection, pragmas, migrations
- `src/engram/embeddings.py`: provider protocol, hashing embedder, vector math
- `src/engram/retrieval.py`: query construction and scoring
- `src/engram/reasoning.py`: contradiction candidates, provider protocol, decision validation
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
- Comments explain why, especially for transaction and graph logic. Casual is
  fine where it fits; accuracy is not optional.
- Developer-facing prose is plain, dry and specific, with the occasional bit of
  developer slang. Write like a person who maintains the code, not like a
  release-notes generator.
- README voice: natural programmer language, dry humor used sparingly. It should
  read like a README, not a landing page.
- No corporate filler, no em dash, no excessive badges, no fake enthusiasm, no
  emoji spam, no robotic AI phrasing.
- Security and API docs stay literal. Humor does not belong in an error path.
- Do not fabricate contributors, history, adoption, benchmarks or authorship.
- Do not add an author name, organization, AI branding or promotional link.

## Commits and pushing

- Break features into small, independently verifiable tasks before coding. Commit
  each completed task as soon as its targeted checks pass, not at the end of a
  subsystem.
- Inspect `git diff` before staging. Use selective staging when unrelated changes
  share the working tree.
- Keep directly dependent implementation and tests in the same commit. Separate
  independent interfaces, algorithms, migrations, validation, fixes,
  optimizations, regression tests and documentation.
- Run targeted tests per commit and the full four-check suite at milestone
  boundaries. Do not spend a full-suite run on a one-line commit that has a
  narrower test.
- Do not squash independently meaningful commits, rewrite published history or
  invent commits to hit a quota. Commit real work only.
- Commit messages are lowercase, short, imperative and developer-native:
  `fix stale dependency traversal`, not `Fixed the issue with dependencies!`
- Commit real work. No empty, ceremonial or backdated commits.
- Use the maintainer's configured Git identity. Do not invent an identity, add
  AI co-author trailers or attribute work to someone who did not do it. Preserve
  license and third-party notices the project is required to keep.
- Push each completed and verified milestone to the private `origin`. Do not
  force-push or rewrite published history.
- The repository stays private unless the maintainer says otherwise.

## Ownership

The maintainer controls the repository, accounts, credentials and publishing.
Do not publish packages, images or releases. Do not add CI secrets. Do not create
accounts or external services on the project's behalf.

## Current state

The foundation engine, M1 hybrid retrieval, M2 evidence-backed extraction and
ingestion, M3 temporal and reasoning layers, M4 maintenance, M5 context packing,
M6 interfaces (CLI, HTTP service, MCP server, examples, container), M6.1 adapter
hardening, M7 production essentials and M8 evaluation are implemented and tested.
M9 packaging is prepared but not publishable: the `engram-local` distribution has
an accepted pending PyPI trusted publisher but no published project, the
real-model evaluation is one small local run, and there was no external security
review. Nothing is published. A dashboard is not implemented.
The vector scan is exact and intentionally unindexed. Check `ROADMAP.md` before
starting work and update this file only when the invariants change.
