# Architecture

This document explains what Engram does, why the pieces look the way they do,
and where the sharp edges are. If you only read one file before changing the
storage layer, read this one.

## Goals

Engram is a local-first memory store for agents. The core has to be boring in
the good way: durable writes, clear isolation boundaries, and retrieval that can
explain itself. It should work with no API key and no services.

The core makes no LLM calls and downloads no models. Extraction, hosted
embedding and consolidation are layers on top of a store that already has the
invariants they need. Adding those before the store is trustworthy produces a
very confident system with no idea why it believes anything. Hybrid retrieval
exists now because an embedding is derived data and the storage boundary is
small. The caller still supplies the provider.

Non-goals for now: being a vector database, a chat history table, or a hosted
platform. Engram may use a vector index later. It will not become a generic
index with a memory-themed README.

## Layout

```
src/engram/
  engine.py     -> public API and SQL
  models.py     -> domain models, normalization, input contracts
  embeddings.py -> provider protocol, hashing provider, vector math, RRF
  db.py         -> connection pragmas, transactions, migrations
  retrieval.py  -> query tokenization, FTS5 expressions, scoring
  reasoning.py  -> contradiction candidates, provider protocol, decision validation
  errors.py     -> public exception hierarchy
  migrations/   -> numbered SQL migrations
```

SQL lives in `engine.py` on purpose. The schema is small, and the invariants
span multiple tables. Hiding each query behind a repository method would make
the transaction boundaries harder to follow, not easier.

## Data model

```
memories ──< evidence
    │
    ├──< memory_versions
    │
    ├──< memory_embeddings (tenant, memory, model)
    │
    ├──< memory_links (from_id) >── memories (to_id)
    │
    ├──< reasoning_proposals
    │
    └──  audit_events (no foreign key, survives deletion)
```

`memories` is the current row. `memory_versions` is the snapshot history.
`evidence` is append-only provenance. `memory_embeddings` holds one vector per
memory and model. `memory_links` holds `depends_on`, `contradicts`, `supersedes`
and `supports` edges. `reasoning_proposals` records a decision about a pair,
including the versions it was based on. `audit_events` records operations and
deliberately has no foreign key to `memories`, so the event survives a hard
delete.

All tenant-owned tables use `(tenant_id, id)` as the key. Evidence, versions and
links use composite foreign keys that include `tenant_id`. A cross-tenant link
is not a policy violation that Engram has to remember to check. It is a foreign
key violation SQLite will not accept.

### Memory kinds

- `episodic`: something that happened, with `occurred_at` carrying the event time
- `semantic`: a fact or preference
- `procedural`: how to do something
- `working`: short-lived state, usually with `expires_at`

The kind affects filtering and future maintenance policy. It does not change
storage shape. Working memories are hidden from recall after expiry but remain
readable by id until a retention job removes them.

### Time

There are three clocks, and confusing them corrupts history. `created_at` is
when Engram recorded the row (transaction time). `occurred_at` is when the thing
happened. `valid_from` and `valid_to` are the interval in which the claim is
asserted to be true in the world (valid time). Evidence keeps its own
`observed_at`, which can arrive out of order and can be later than the event.

`valid_from` defaults to `occurred_at`; a null `valid_to` means the end is
unknown, not that the claim is eternally true. `recall(as_of=...)` filters on the
validity interval at that instant. With `include_inactive=True` it also returns
memories retired after that instant, using `invalidated_at`. That is an
approximation of "active then": it does not reconstruct old content, and the
response says so through diagnostics rather than pretending otherwise.

Timestamps are stored as fixed-width UTC strings with microseconds. That format
sorts lexicographically in SQLite and avoids timezone ambiguity.

## Invariants

1. A memory always has at least one evidence row.
2. Evidence quotes are immutable. Revisions add evidence, they do not rewrite it.
3. Every content change creates a version snapshot.
4. A memory can only link to another memory in the same tenant.
5. Dependency paths are acyclic. Insertion checks reachability before writing.
   `contradicts`, `supersedes` and `supports` edges are not dependency paths and
   are not forced into a DAG.
6. Cascading invalidation uses a recursive CTE with `UNION`, so even a corrupted
   graph cannot make the query loop forever.
7. Inactive memories do not appear in default recall.
8. Hard deletion removes memory content, evidence and versions. Audit events keep
   ids and hashes only.
9. A write either commits completely or leaves no trace in the memory tables.
10. A stored vector carries the model, dimensions and content hash it was built
    from. Recall ignores a vector whose hash does not match the current content.
11. Invalidating or deleting a memory keeps a dependent only when another active
    parent or support edge survives. Every retained dependent is audited.
12. A proposal stores the versions it was generated from. Applying it after either
    version moved is refused and the proposal is marked stale.
13. Reasoning inference happens outside the write transaction. A provider can be
    slow or hostile; it must not hold the SQLite write lock.
14. A proposal records the version, evidence and link state it was generated
    from. Apply refuses a proposal when any of those moved.
15. Maintenance changes memory only through a pending proposal. Hard deletion is
    opt in, protected memories are refused, and generated summaries are marked
    derived and unverified.
16. Context packing never exceeds the rendered token budget, counts the framing
    it emits, and says whether the counter was exact or an estimate.
17. A network-facing adapter takes the tenant from the authenticated principal,
    never from caller-supplied content. Destructive tools are opt-in and
    annotated.

## Transactions and concurrency

SQLite runs in WAL mode with `BEGIN IMMEDIATE` for writes, `foreign_keys=ON`,
`busy_timeout` and `secure_delete=ON`. DDL participates in transactions, so a
failed migration rolls back as a unit.

One `Engram` instance owns one connection and serializes calls with a reentrant
lock. That is enough for a local process and makes the library predictable.
Multiple processes can still open the same file; WAL and `BEGIN IMMEDIATE` handle
the write lock. A process with a long write transaction can make another process
wait up to `busy_timeout_ms`.

`revise()` supports `expected_version` for optimistic concurrency. It is worth
using when several agents may correct the same memory.

The current lock model is intentionally conservative. A future server will use a
connection pool and short read transactions. The storage invariants do not change
when that happens.

## Retrieval

Recall is lexical first. FTS5 with the `unicode61` tokenizer gives BM25 ranks
without downloading a model. User input never reaches the MATCH grammar raw:
words are extracted, normalized, deduplicated, quoted and joined with `OR` or
`AND`. Terms on the prefix path (`"deploy"*`) let a query match `deploys` and
`deployment`. CJK terms use prefix matching because FTS5 treats a run of CJK
characters as one token.

Final score:

```
lexical = max(0, -bm25_rank)
recency = exp(-age_days / 30)
score   = lexical * (0.85 + 0.10 * recency + 0.05 * importance)
```

BM25 stays in charge. Recency and importance break ties, which is exactly what
you want when an old fact and a new fact are equally relevant. The constants are
deliberately visible rather than hidden in a reranker. `matched_terms` reports
what actually matched, including prefix matches.

Tenant, kind, tag, status, expiry, `occurred_at` and validity filters are applied
in SQL before ranking. `as_of` uses the validity interval; `exclude_conflicted`
removes memories with an active contradiction counterpart. Diagnostics report
`validity_filtered`, `conflict_filtered`, `as_of` and `history_included`, so an
empty result can be distinguished from an over-eager filter. Evidence for the
returned memories is fetched in one query and attached to each result. A memory
is useful; a memory plus the quote that supports it is auditable.

### Hybrid retrieval

Vectors live in a side table so a database written without a provider still opens
and recalls lexically. A vector row is keyed by `(tenant_id, memory_id, model)`
and stores provider, revision, dimensions, a float32 blob and the
`content_sha256` it was built from. The hash is the freshness check. A stale row
is ignored rather than trusted, and `embed_pending()` writes a replacement for
the current identity.

The provider name and revision exist because a model id is not an identity. Two
providers can serve `text-embedding-3-small`, a local model can be quantized
differently across releases, and a dimension check catches none of that. Recall
selects on model, provider, revision and dimensions, so a config change produces
zero semantic candidates instead of silently mixing spaces. `embed_pending()`
then fills the new identity in.

`Engram(..., embedder=provider)` embeds on `remember()` and on content changes in
`revise()`. Embedding happens before the write transaction so a provider call
never holds the SQLite write lock and a provider failure leaves no partial
memory. `revise()` re-reads the version inside the transaction and applies the
patch only if it still matches, retrying a bounded number of times. A caller that
pinned `expected_version` gets a `ConflictError` instead, because retrying a pinned
write would silently overwrite someone else's assumption.

Recall gets candidates from FTS5 and from an exact scan of the tenant's vectors
for the configured identity. The two ranked lists are fused with weighted
reciprocal rank fusion:

```
score(id) = sum over lists of weight / (60 + rank(id))
```

Lexical is weight 1.0 and semantic is 0.6. RRF is used because BM25 scores and
cosine similarities do not share a scale and pretending otherwise produces a
weights debate with no data behind it. The fused score is not returned as a
probability. `lexical_score` and `semantic_score` remain available for inspection.

Fusion alone put prefix neighbours ahead of literal matches, because BM25
rewards the shorter document and FTS5 prefix matching makes `service42` match
`service420`. Exact token coverage is therefore added as a small bonus, both to
the lexical score and to the fused score. It is a tie-break with a longer reach,
not a second query language. Ties break on memory id so identical scores produce
identical order.

The vector scan is exact and keeps a bounded heap. No approximate index is used
yet. The scan is linear and the benchmark shows it: thousands of vectors cost tens
of milliseconds per query on a laptop. That is acceptable for a local library and
it is not free. An index can be added behind the same candidate interface when a
deployment measures a problem. Filters for tenant, kind, tag, status, expiry and
`occurred_at` are applied in SQL, so an inactive or expired memory cannot sneak
back in through the vector path.

Without a provider, or with `retrieval="lexical"`, recall takes the same code
path as before. The lexical fallback is not a reduced mode; it is the baseline.
If the provider raises during a hybrid query, recall answers lexically and marks
the response degraded with a reason. `recall_with_diagnostics()` returns that
record; `recall()` returns only results and skips the extra stale-vector count.
`retrieval="semantic"` has no fallback and raises, because returning lexical
results for a vector-only request would be a lie.


## Extraction and ingestion

`ingest()` is the only path that turns a document into many memories. It is
deliberately separate from `remember()`, because the invariants that matter are
different: `remember()` trusts the caller to supply content and a quote,
`ingest()` trusts nothing.

The pipeline:

1. Validate tenant, source id, evidence kind, trust and size, then normalize the
   text with NFC.
2. Chunk on paragraph boundaries, then sentences, then whitespace. Chunks carry
   their offsets, and chunking is deterministic, so the same document produces the
   same chunk ids on every run.
3. Send each chunk to the provider with `max_candidates`. Provider errors are
   caught per chunk and reported, not raised, because one broken chunk should not
   discard the rest of a document.
4. Validate every candidate: pydantic structure, quote present verbatim in the
   chunk, content supported by the quote, no reserved metadata keys, no duplicate
   content inside the batch.
5. Skip active memories in the tenant with the same content hash.
6. Store the rest with `remember()`, a derived idempotency key, the chunk offsets
   and the extractor identity in metadata.

The quote check is the load-bearing security control. A model that summarizes
correctly but paraphrases its evidence is rejected; that is annoying, and it is
the difference between provenance and decoration. Matching is NFC-normalized and
case sensitive for the same reason. `support_coverage` then asks whether the
content's terms appear in the quote. It is a threshold, not a proof, and it is
documented as such.

Prompt injection is treated as a data problem, not a prompt problem. Engram does
not concatenate untrusted text into system instructions because it does not own
your prompts. It does assume the extractor may follow an injected instruction and
therefore checks the output: a fabricated quote fails, a candidate cannot write
its own provenance, and injected text that is genuinely present in the source is
stored as an evidence-backed memory with its trust level. Storing a hostile
sentence is not the same as obeying it. Retrieval returns the trust level so the
caller can decide what to do with a web page that claims to be an operator.

Trust is stored on evidence, not on memories. One memory can be supported by a
user statement and a tool result, and the provenance should say so. The default is
derived from `EvidenceKind`; callers can override it at ingestion. There is no
trust-based filter in recall yet. Adding one without a policy would be a way to
lose relevant memories quietly.

Ingestion commits one memory per transaction by default, not one document per
transaction. That is a deliberate tradeoff: a long document cannot hold the write
lock for its whole extraction run, and a crash leaves a prefix that the
idempotency keys make safe to replay. `atomic=True` is the other contract: one
bounded transaction for the whole document, so a failure leaves nothing behind.
Extraction, validation and embedding still happen before the transaction, and
atomic ingestion refuses batches over `MAX_ATOMIC_CANDIDATES`. The report is the
contract either way: every chunk and every rejection is counted.

Exact duplicate content is not written twice. The duplicate check runs inside the
write transaction, so two concurrent ingestions cannot both insert the same
content. A second source with the same content is independent evidence, not a new
claim, so the evidence row is attached to the existing memory and counted
separately (`duplicates` and `evidence_added`). Replaying the same source and
quote writes nothing. Merging two differently worded claims that mean the same
thing is still consolidation, which this layer does not do.

## Revisions, invalidation and deletion

`revise()` applies a `MemoryPatch`. It requires a new `Source` when the content
changes. Metadata-only changes do not need new evidence. A no-op patch returns
the current memory and does not create a version.

`invalidate()` retires a memory and, by default, every active memory that
transitively depends on it. The support rule is explicit: a dependent survives
only if at least one active `depends_on` parent remains outside the dying set or
an active memory has a `supports` edge into it. An inactive supporter is not a
justification. Survivors propagate: if a retained child keeps its own dependents
alive, those dependents stay too, because their parent is still active. Every
retained memory is audited with the supporting ids.
`cascade=False` exists for callers that will repair dependents themselves; it is
an explicit footgun, not the default. `reassess_dependents()` runs the same
survivor calculation later, which repairs a skipped cascade without rewriting
retained memories.

`forget()` invalidates active dependents and then hard-deletes the target. The
alternative, leaving dependents pointing at a deleted row, is worse. Links are
removed by cascade foreign keys after the dependents have been retired.

Contradictions are explicit. `link(..., relation="contradicts")` records a pair.
`resolve_contradiction(..., winner_id=...)` marks the loser `superseded`, retires
its dependents, and leaves the pair in history. `supersede()` is the direct form
and refuses a winner whose validity starts earlier than the loser it replaces.

## Reasoning proposals

The reasoning layer has a narrow boundary. `generate_candidates()` pairs active
semantic memories that share at least two content terms and differ in a small,
inspectable way: a negation, a number or a short value span. It is precision
first. Paraphrases are missed on purpose, because a false candidate costs a
provider call and a false contradiction can retire a true memory.

A `ReasoningProvider` receives a typed `ReasoningRequest` containing two memory
snapshots and a bounded evidence summary. It returns a `ReasoningDecision` or a
mapping that is parsed by the same strict model. The decision may name only the
two supplied ids. Unknown ids, extra fields, a missing rationale or a
supersession without a winner are rejected before anything is stored. The
provider never receives a SQL handle and never writes.

Generation reads and calls the provider outside any write transaction. A second,
short transaction re-reads both rows, skips the pair if either moved, and inserts
a pending `reasoning_proposals` row with an idempotency key derived from provider,
model, pair, verdict and base versions. Re-running generation for the same
snapshot is a no-op. If a provider fails, the pair is reported as an error with
the exception type only; provider output and prompts are not copied into storage
or audit details.

`apply_proposal()` is one transaction. An applied proposal returns unchanged. A
rejected or stale one cannot be applied. If either base version differs from the
current row, the proposal becomes `stale` and a `ConflictError` is raised. The
version counter alone is not enough: evidence can be attached and links can move
without a content revision. Generation stores a digest of version, status,
evidence and links for each side, and apply recomputes it. Either a moved version
or a moved digest marks the proposal stale, so a decision is never applied to a
snapshot the provider did not see.
Otherwise the decision becomes either a `contradicts` link, a supersession, or
nothing for `consistent` and `insufficient_evidence`. Supersession reuses the
same guards as the direct API: both sides active, winner not earlier, and the
winner's best trust class and evidence count not weaker than the loser's.

Decision confidence is provider self-report. It is stored on the proposal for
inspection and is not a probability, an ordering guarantee or an apply threshold.
Trust is categorical and lives on evidence, not on the memory row. Keeping the two
separate is deliberate; a scalar that blends them would be easy to compute and
hard to defend. `reject_proposal()` requires a pending proposal and stores the
reason in an audited update.

`explain()` returns the current row, evidence, every version, directional links,
related proposals and recent audit events. It is a read model over existing rows,
not a second source of truth.

## Maintenance

Maintenance items live in their own `maintenance_proposals` table instead of
being forced into reasoning verdicts. They reuse the proposal mechanics that
matter: deterministic generation, an idempotency key, a base-state digest per
memory, one transaction per application, and an audit event.

`RetentionPolicy` is the whole policy surface. Its defaults only expire memories
with an explicit `expires_at`. Archiving by age, hard deletion, merging and
summarizing are opt in. Protection is an importance threshold plus kind and tag
sets; it is checked during generation and again in the delete path, so a memory
that becomes important between proposal and application is not removed.

Archival is an ordinary invalidation: content, evidence and versions stay, and
`restore()` can bring the row back with a new version. Hard deletion is separate,
requires `allow_hard_delete`, and reuses `forget()` semantics: dependents are
retired first so they never point at a missing row.

Duplicate merging is deliberately narrow. It only groups exact normalized
content of the same kind, never groups a pair with a `contradicts` edge, picks
the best-evidenced copy as the survivor, copies evidence rows with `INSERT OR
IGNORE`, repoints dependency edges when the cycle check allows it, and invalidates
the loser with a `supersedes` link. It does not merge near-duplicates; a fuzzy
merge would need a measured threshold and a stronger review path.

Summarization is extractive. The new content is a bounded join of existing
quotes, every quote stays attached as evidence, the inputs are `depends_on`
parents, and the row is marked derived and unverified with confidence 0.0.
There is no model call and nothing in the engine treats the summary as a fact.

`run_maintenance()` generates at most `max_actions` items and, when not a dry
run, applies them one at a time. There is no scheduler, thread or implicit
background work. A caller that wants periodic maintenance calls it on its own
schedule.

## Context assembly

Retrieval and assembly are separate layers. Recall answers what matches and
returns scored results. `context.py` takes those results, scores them with the
caller's weights, removes redundancy, adds dependency context and renders the
result under a hard budget.

The budget check re-renders the whole block after every candidate, so the cost
of headers, separators and provenance is included rather than estimated
separately. That is slower than summing item counts and it is the only way to
keep "hard budget" honest across tokenizers that do not add cleanly. An item
that cannot fit is excluded instead of silently truncated.

Counters are a protocol. The built-in character estimate labels itself
`exact=False`; a caller can wrap the target model's tokenizer and claim
exactness. The package records both the counter name and the estimate flag, so
downstream code does not have to guess which one it got.

Scoring is additive and transparent: normalised relevance, importance,
freshness, evidence breadth/trust and optional access frequency. Redundancy is
token-set Jaccard, not an embedding similarity, because it is deterministic and
cheap. Dependency assembly adds active `depends_on` parents of selected items,
depth-limited and after the primary candidates, so supporting context never
displaces the thing the query asked for.

`predict_context()` is deterministic when no provider is supplied: the task is
the query, and access frequency is a policy weight. A provider may suggest up to
four extra query strings. Suggestions are validated and fused by reciprocal
rank. The provider cannot supply ids or content.

Context assembly is read-only. It does not mutate access counters, create
summaries or call an embedding model beyond whatever recall itself needs.

## Adapters

The CLI, HTTP service and MCP server are adapters over the same engine. None of
them reimplement storage, scoring or transaction rules. That keeps the
invariants in one place and makes the transport a deployment choice.

The CLI trusts `--tenant`. It runs as the invoking OS user with that user's file
permissions, the same way `sqlite3` or `psql` does. The HTTP service cannot work
that way: it resolves the tenant from the authenticated principal, refuses a
mismatched tenant header, and its request models forbid unknown fields so a body
cannot smuggle one in. Scopes are checked per route. Destructive deletes are a
separate scope and a separate confirmation string, and applying a maintenance
policy that allows hard delete requires that scope again.

The MCP server is configured with one tenant and exposes a fixed tool list. The
tools accept content, queries and ids, never a tenant or a path. Read tools are
annotated read-only. The delete tool is annotated destructive and is not
registered unless the operator asks for it. The server has no tool for merging,
maintenance or linking, because those are decisions an operator should make with
full context, not something a model should trigger mid-conversation.

FastAPI and the MCP SDK are optional extras. Importing `engram` does not import
either, and a clean base install still stores, recalls and packs context. The
service fails closed: the HTTP factory raises if `ENGRAM_AUTH_FILE` is missing,
and the image ships no default token.

## Security boundaries

- Tenant ids are validated and included in every query and every composite key.
- `NotFoundError` is used for another tenant's ids, matching the response for a
  genuinely missing id.
- Audit details contain ids, hashes and counts, never memory text.
- FTS input is tokenized, not interpolated.
- Dynamic SQL is built only from fixed fragments; values are bound parameters.
- Memory content is untrusted data. The core never executes it or treats it as
  instructions. Any extraction layer added later must keep that boundary.
- There is no telemetry, no background network call, and no credential handling
  in the core.

Prompt injection is not solved by a regex. The design position is that stored
memories are data, retrieval results are data, and any model consuming them needs
its own instruction hierarchy and tool permissions. Engram can attach provenance
and trust metadata so the caller can make that decision. It cannot make a model
obedient.

## Tradeoffs

**SQLite only.** Great for a single developer, a laptop or a single node. Not the
right answer for a multi-region service. Postgres support should arrive when
there is a concrete deployment that needs it.

**One connection per instance.** Simple and predictable, at the cost of write
concurrency inside one process. The workload is memory bookkeeping, not high
frequency market data.

**Explicit contradictions, reviewable reasoning.** Fewer magic tricks, more
honest data. Candidate generation is deterministic; a provider only proposes, and
applying a decision is a separate, guarded transaction. Automatic application is
not a default and would need a stronger evidence policy than "the model said so".

**Extraction is opt in, not automatic.** A memory engine that silently turns
every passing sentence into a fact is a liability. Extraction belongs behind a
provider with a source, a confidence and a way to turn it off. The bundled
sentence extractor is a deterministic baseline, not a claim that extraction is
solved.

**Optional embeddings, exact scan.** Lexical retrieval is fast, local,
explainable and needs no model. Hybrid retrieval adds a caller-supplied provider
and fuses ranks. The exact scan is honest about its cost: linear in the tenant's
vector count. An optional numpy batch path scores float32 vectors in chunks,
shortlists candidates and re-scores the shortlist with the canonical scalar dot
product, falling back to the scalar scan when float32 error could affect the
cutoff. That changes the constant, not the complexity. At some size the linear
scan stops being acceptable. That is the point where a measured index earns its
place, and this repository still has not justified one.

**The bundled embedder is not semantic.** It hashes words and character n-grams,
so it catches typos and morphology and misses synonyms. Treating its benchmark as
a semantic retrieval result would be a lie with extra steps.

## Future seams

The next layers should plug in without rewriting the invariants:

- a vector index behind the same candidate interface, only if measurements demand it
- consolidation jobs that create new memories linked to their inputs
- retention policies that operate on versions and evidence, not raw rows
- an HTTP/MCP surface that carries tenant and actor through every call
- a richer reasoning provider, behind the same proposal and stale-version checks

If a future feature needs to weaken tenant isolation, provenance or transactional
consistency, it is the wrong feature.
