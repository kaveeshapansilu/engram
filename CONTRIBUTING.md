# Contributing

If you are here to make memory less fragile, good. Read the invariants in
[ARCHITECTURE.md](ARCHITECTURE.md) first. Most bad patches are locally reasonable
and violate one of them.

## Development setup

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Python 3.12 or newer. SQLite must have FTS5, which the standard builds do.

Run the synthetic benchmark if you touch retrieval or the write path:

```bash
uv run python benchmarks/bench.py --count 2000 --queries 200
```

The benchmark builds a lexical-only database and a hybrid database, evaluates
exact and typo-labeled queries against both, and checks that lexical fallback on
the hybrid database produces the same quality numbers. The typo set measures
character overlap from the hashing embedder, not semantic understanding. Do not
quote it as a paraphrase result.

Reasoning or graph changes need the other two benchmarks:

```bash
uv run python benchmarks/reasoning_eval.py --repeats 5
uv run python benchmarks/graph_bench.py --sizes 100,500,1000 --repeats 3
```

Do not commit benchmark output. Report methodology and numbers in the pull
request. If a change makes retrieval slower or the fallback drift, say so.

## What a good change looks like

- It has tests for the happy path and at least one failure path.
- It keeps the tenant boundary in the schema, not just in a Python branch.
- It does not make a write silently lose data.
- It does not add a dependency without a concrete use.
- It does not add telemetry, network calls or credentials to the core.
- It keeps memory content out of audit details and logs.
- It updates documentation when behavior changes.
- It follows the existing naming and module boundaries instead of inventing a
  parallel abstraction.

## Schema changes

1. Add a new numbered migration under `src/engram/migrations/`. Never edit an
   applied migration.
2. Keep it transactional. Do not put `COMMIT` in the SQL file; the runner wraps
   it.
3. Add or update indexes based on a query you can point to.
4. Add a test that opens an old database and migrates it.
5. Verify that composite foreign keys still include `tenant_id`.

If a migration cannot be applied safely without downtime, say so in the pull
request. This project would rather stop than guess.

## Tests

The suite covers persistence, retrieval, revisions, idempotency, contradictions,
dependency invalidation, deletion, tenant isolation, malformed input, simulated
write failures, concurrency and property-based query handling.

Use `pytest.raises` with a specific Engram exception. Do not use bare `Exception`.
Do not sleep in tests to simulate concurrency. Use barriers or threads with a
deterministic assertion.

Hypothesis tests should generate valid and invalid input, but keep runtimes
reasonable. If a property test needs more than a few seconds, reduce examples or
move the scenario to a normal test.

## Style

- Type annotations on public and internal functions. Strict mypy is the target.
- Pydantic models for domain boundaries.
- Comments explain why a non-obvious choice exists, not what the next line does.
- Error messages are for developers: say what failed and what to do next.
- Documentation and error text are plain and accurate. Dry humor is fine in
  READMEs and comments. It is not fine in security guidance.
- No em dashes in docs. No corporate filler. No badges that do not mean anything.

## Commits

Small, focused commits with a lowercase imperative summary:

```
add sqlite memory store
fix stale dependency traversal
prevent circular memory references
reduce recall token overhead
fix tenant isolation regression
```

Do not add generated files, editor state, database files or unrelated formatting.
Do not fabricate history or add empty commits.

## Security and publishing

- Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).
- Do not add credentials, API keys or personal data to tests, docs or fixtures.
- Do not publish packages, images or releases. The maintainer owns publishing.
- Do not add a telemetry SDK to the core. If observability is added, it is opt-in
  and content-free.

## Pull requests

Include:

- what changed and why
- the architectural tradeoff, if any
- test command and result
- known limitations
- benchmark numbers if retrieval or writes changed

A pull request that says "improves performance" without a measurement will get
asked for one. A pull request that says "adds AI memory magic" will get closed.
