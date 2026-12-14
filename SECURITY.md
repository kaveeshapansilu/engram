# Security

## Reporting

Use the repository's private vulnerability reporting feature. If it is not
enabled, open an issue that asks for a private channel and do not include exploit
details, tenant data or credentials in the issue.

Please include the affected version, a minimal reproduction, and the impact you
believe it has. Do not test against data you do not own.

## Supported versions

The current 0.2.x line receives security fixes. There are no long-term support
branches yet. This will change when there is a stable release to support.

## Threat model

Engram is a local library. It assumes the process and the database file are
controlled by the application operator. It does not defend against a local user
who can already read the database file, debug the process or modify Python code.

It does defend against:

- one tenant reading, revising, linking or deleting another tenant's memories
- a caller smuggling FTS5 syntax through a query string
- cross-tenant links created by a bug or a direct SQL write
- dependency cycles caused by malicious or accidental link orders
- deleted memory content surviving in audit events
- partial writes after an extraction or embedding failure
- a newer database schema being opened by an older binary

It does not defend against:

- a compromised host, filesystem snapshots, backups or memory dumps
- an application that hands the same tenant id to users who should be separated
- a model that follows instructions embedded in retrieved content
- a caller that stores false information with a real-looking quote
- timing side channels that reveal whether a memory id exists in another tenant
  beyond the uniform `NotFoundError` response

## Tenant isolation

Tenant ids are validated and required on every operation. Every tenant-owned
table is keyed by `(tenant_id, id)`, and evidence, versions and links use composite
foreign keys that include the tenant. A cross-tenant link fails the foreign key,
not just an application check. Tests cover cross-tenant reads, writes, links,
idempotency keys, audit queries and direct SQL insertion.

Choose tenant ids that map to your real trust boundary. A tenant is not a user
profile filter. If two agents must not read each other's working memory, give
them different tenants or wait for the scoped-memory work in the roadmap.

## Prompt injection and memory poisoning

The core never sends memory content to a model and never interprets it as
instructions. Content is stored as data, returned as data, and rendered by the
caller. That is the whole defense in this layer.

This does not make memory safe. A malicious source can still contain a plausible
lie, and a model can still be tricked by it. The evidence requirement makes the
lie traceable, not true. When extraction is added, it must:

- treat source text as untrusted input
- require the exact supporting quote to exist in the source
- keep the extractor's instructions separate from the source content
- record trust level and source kind
- make failures visible rather than dropping candidates

Do not add an LLM call to the write path without tests for instruction injection,
quote spoofing and cross-tenant prompt content.

## Deletion

`forget()` hard-deletes the memory, its evidence, its versions and its vectors,
and invalidates active dependents. The audit event retains ids and a content hash,
not the text. Embedding rows cascade from the tenant-scoped memory key, so a
deleted memory cannot leave a vector behind through the normal API.
SQLite runs with `secure_delete=ON`, which zeroes freed page content. The FTS5
index is updated through the delete trigger, but index segments that have not
been merged yet may still contain tokenized text until SQLite rewrites them.

This is not a guarantee of forensic erasure. FTS segments, WAL frames held by
other processes, filesystem snapshots, backups and SSD wear-leveling are outside
Engram's control. For regulated deletion, follow your storage provider's
deletion procedure as well.

## SQL and FTS5

Values are bound parameters. Query text is tokenized into words and quoted before
it reaches FTS5's MATCH grammar. The only dynamic SQL fragments are fixed strings
or a count of placeholders, both marked in the source. Do not introduce string
interpolation with caller-controlled values.

## Embedding providers

An `EmbeddingProvider` is caller-supplied. Engram validates the model name,
dimensions and returned vectors, stores the model and content hash next to each
vector, and never calls a provider on its own. A provider failure on a write
happens before the transaction, so it cannot leave a memory without a vector. A
provider failure on recall raises `EmbeddingError`; it does not quietly return a
different result set and pretend the query succeeded.

The bundled `HashingEmbeddingProvider` is local and deterministic. It sends
nothing anywhere. A caller that wraps a hosted API owns that API's data boundary:
memory content leaves the process only because the caller's provider sends it.
Do not put provider credentials in Engram's database or audit events.

## Secrets

The core does not read environment variables for credentials and does not make
network calls. Provider integrations must take credentials explicitly, must not
log them, and must not put them in errors, audit events or traces.

## Dependencies

The runtime dependency is Pydantic. SQLite comes from the standard library. CI
runs lint, strict type checks and the test suite. Dependency auditing is part of
the release checklist. Adding a dependency that executes network calls at import
time is a security review item, not a convenience.

## Telemetry

There is none. No analytics, no phone-home, no crash reporting. If OpenTelemetry
is added later, it will be opt-in, content-free and documented.
