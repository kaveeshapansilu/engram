# Competitive notes

Research date: December 2026. This is a working note, not a benchmark paper.
I read the public READMEs, documentation and open issue trackers for the
projects below. I did not run their systems, reproduce their benchmarks, or
audit every source file. Treat vendor benchmark numbers as vendor numbers.

The point of this file is not to declare Engram better. It is to write down which
problems are already solved, which ones are still open, and which choices Engram
should make for a reason.

## Projects reviewed

### Mem0

Mem0 is the most widely deployed open memory layer. The current README describes
a v3 pipeline with single-pass, ADD-only extraction, entity linking, and hybrid
semantic, BM25 and entity retrieval. It has managed and self-hosted paths, many
integrations, and a large integration surface.

What is good:

- Extraction and retrieval are packaged into a small API.
- The v3 algorithm has published evaluation code and token/latency numbers.
- The integration ecosystem is far ahead of a new project, and the SDK is easy
  to evaluate.

Open problems visible in public issues:

- ADD-only accumulation can surface stale or contradictory facts, especially for
  mutable attributes such as current employer or city. Issue
  [#4956](https://github.com/mem0ai/mem0/issues/4956) describes exactly this and
  notes that retrieval scoring does not incorporate recency.
- A batch embedding failure can silently drop extracted memories. Issue
  [#5245](https://github.com/mem0ai/mem0/issues/5245) walks through the fallback
  path and the lack of an error to the caller.
- `delete_all()` has been reported to leave recent session messages behind,
  which are then re-sent to the LLM on the next `add()`:
  [#7452](https://github.com/mem0ai/mem0/issues/7452).
- Extraction provenance is coarse. A request for a pre-persist verification hook
  notes that a single LLM call produces facts and the write path has no supported
  per-fact verification point: [#7283](https://github.com/mem0ai/mem0/issues/7283).

Relevant design choice for Engram: do not make recency an afterthought, do not
silently drop a write, and do not let deletion leave shadow copies in an ingestion
buffer.

### Graphiti

Graphiti builds temporal context graphs. Its data model is the strongest part of
the public design: entities, relationship facts with validity windows, episodes
as raw source data, and hybrid semantic, keyword and graph retrieval. Contradicted
facts are invalidated rather than deleted, and history is queryable.

What is good:

- Bi-temporal facts with explicit validity windows.
- Episodes give real provenance from derived fact back to source.
- Incremental ingestion without full graph recomputation.
- A clear security warning: the reference MCP and REST servers have no
  authentication, authorization or prompt-injection protection and are not
  production deployments.

Open problems and costs:

- It needs a graph database and an LLM provider. That is a legitimate architecture
  for a server, not a local-first default.
- Small and local models often fail structured extraction. The README documents
  the failure modes and the `json_schema` versus `json_object` workaround.
- It collects anonymous telemetry by default, with an opt-out environment
  variable. That is a defensible product decision, but it is not the default
  Engram wants.
- The public issue tracker has recurring local-model and driver problems, for
  example Ollama quickstart failures (#868) and FalkorDB query errors (#757).

Relevant design choice for Engram: temporal validity and provenance are worth
copying as ideas. A graph database is not required to get either. Application-level
dependencies are a different problem from fact validity windows, and Engram should
model them explicitly.

### Hindsight

Hindsight focuses on learning rather than only recalling. It has world facts,
experiences, observations built from evidence, mental models, and decision
models. Its recall runs semantic, BM25, graph and temporal retrieval, fuses with
reciprocal rank fusion, reranks, and trims to a token budget. Memory is partitioned
into banks with strict isolation.

What is good:

- Evidence-backed observations with supporting quotes and proof counts.
- A clear retain, recall, reflect split.
- Explicit bank isolation.
- An embedded mode exists, but the production path is a server with PostgreSQL
  and pgvector, plus an LLM.

Open problems and costs:

- The system is large. The core value is in layers above storage, and those layers
  need models and infrastructure.
- Its benchmark claims are published by the vendor, even where third parties are
  cited. They are not reproduced here and Engram should not quote them as facts.
- The README itself includes a tracking pixel. Not a security flaw, but a reminder
  to check defaults before adopting a memory layer.

Relevant design choice for Engram: observations and mental models are useful later.
The foundation first needs evidence at write time and a reliable way to retire
derived memories.

### MemOS

MemOS presents itself as a memory operating system: unified add, retrieve, edit
and delete, multi-modal memory, memory cubes, scheduling and feedback. The
self-hosted path uses Neo4j and Qdrant. There is a local plugin with SQLite and
FTS5 for some agent ecosystems.

What is good:

- Memory cubes are a useful isolation/composition primitive.
- The project takes tool traces and multi-modal memory seriously.
- Local plugin work shows demand for a no-cloud path.

Open problems visible in public issues:

- An issue titled "confine automatic recall to the calling session by default"
  (#2562) points at session isolation as an active concern.
- A retrieval fix orders a vector scan window by recency rather than physical
  position (#2310), which is the same class of stale-recall problem seen elsewhere.
- The self-hosted footprint is heavy for a single developer.

Relevant design choice for Engram: isolation belongs in the schema and the query,
not in a caller convention. Start with one tenant boundary that is hard to bypass,
then add scopes when the data model earns them.

### LangMem

LangMem provides extraction, prompt optimization and memory tools that integrate
with LangGraph's store. The functional primitives are deliberately small and can
be used with other storage.

What is good:

- Hot-path and background memory management are both first-class.
- The API is small and composable.
- It does not pretend a vector store is a memory system.

Gaps for the problem Engram is targeting:

- Storage is LangGraph's store, so provenance, contradiction handling, dependency
  invalidation and tenant guarantees are mostly the host application's problem.
- Public issues include persistence questions (#154), recursion limits (#133),
  and extraction/state bugs. Those are normal for a young layer, but they show
  the storage semantics are not the main product.

Relevant design choice for Engram: keep the core storage independent of any agent
framework. Integrations can come later.

## Truth maintenance, belief revision and temporal validity

This section is background for M3. It is a reading note, not an evaluation. I
read the summaries and papers listed at the end; I did not re-run anyone's
experiments or measure their systems.

### Belief revision

The AGM account (Alchourrón, Gärdenfors and Makinson, 1985) describes three
operations on a belief set: expansion adds a sentence, revision adds a sentence
while restoring consistency, and contraction removes a sentence without adding
its negation. The interesting part is not the notation. It is the requirement
that the result be independent of the order in which consistent inputs arrive,
and that the choice of what to give up be explicit.

AGM assumes a deductively closed belief set and an entrenchment ordering over
every sentence. Engram stores a finite set of memories with quotes, not a
logical closure, so it cannot implement AGM literally. The useful checklist is
smaller:

- A revision has to retire or replace the old claim, not quietly keep both.
- A contraction has to consider whether the removed claim was the only support
  for something else.
- The order of inputs must not decide the answer when the inputs are
  inconsistent and their occurrence times are known.
- When the system cannot tell which claim is better, it should say so instead of
  inventing a winner.

The last point is the one most memory systems skip. A conflict detector that
always returns a winner turns an open question into a silent data loss.

### Truth maintenance systems

Doyle's truth maintenance system (1979) stores nodes with justifications. A node
is in when at least one of its justifications is valid, and out when none are.
Dependency-directed backtracking records why a contradiction happened and
revises the smallest set of assumptions that caused it. The assumption-based
truth maintenance system (de Kleer, 1986) generalises this to environments and
labels, which is powerful and much heavier than a local SQLite store needs.

Engram's `depends_on` link is a monotone justification, not a full TMS. It says
"this memory was derived from that one" and cascades invalidation. It has no
disjunctive justifications and no nogood database. That is why a chain
invalidation currently kills every dependent even when a second parent still
supports it. M3 adds the smallest useful piece: a dependent survives if another
active dependency or an independent support edge survives. It still does not
implement assumption-based reasoning, and it should not claim to.

### Valid time and transaction time

Bitemporal databases separate valid time, when a fact is true in the world, from
transaction time, when the database recorded it. SQL:2011 standardised
application-time and system-time periods around the same split. The distinction
matters as soon as ingestion is not ordered:

- A user says "I moved to Berlin in March" in December. The occurrence time is
  March. The recording time is December.
- A retracted document arrives after a newer document. Arrival order is not
  truth order.
- Evidence can be observed late. The observation timestamp belongs to the
  evidence, not to the ingestion run.

The failure mode is to use `now()` for both and then sort by arrival. That makes
the newest write win, which is a storage policy pretending to be a truth policy.
Engram keeps `created_at` as transaction time, `occurred_at` and evidence
`observed_at` as occurrence time, and adds nullable validity bounds. Null means
unknown. It does not mean "now" and it does not mean "forever". A query that
asks for a historical instant filters on the validity interval, not on the order
in which rows were inserted.

Graphiti and Zep make a similar split with validity windows on relationship
facts and episodes as the raw source. That is the right shape. Engram does not
need a graph database to copy it, but it does need to stop treating status as
the only temporal information it has.

### Contradiction detection

There is no reliable, cheap, model-free contradiction detector for arbitrary
text. Natural language inference models can label a pair as contradiction, but
the labels are not calibrated across domains, and a false positive here is more
expensive than a miss: it can retire a true memory. The open-world assumption
makes it worse, because "I have no memory of X" is not evidence against X.

The practical pattern is two stages:

1. Candidate generation with cheap, inspectable signals: shared subject terms,
   high lexical overlap, a small differing span, negation cues, or incompatible
   numeric and date values.
2. Classification by a typed model or a human, with the candidate, the
   evidence, and the reason recorded.

Keeping the stages separate is not architectural purity. Candidate generation is
deterministic and can be tested; classification is probabilistic and has to be
auditable. Mixing them means a bad classifier silently changes what counts as a
candidate, and nobody can reproduce why.

### Supersession, confidence and trust

Supersession is a claim about the world: the newer fact replaced the older one.
It is not the same as deletion, and it is not the same as "the row was updated".
History stays queryable, the replacement is explicit, and the actor and reason
are recorded. The conservative rule is that a memory can only supersede another
when the new claim is at least as well supported by evidence and its validity
does not begin before the claim it replaces. Otherwise the system is guessing.

Extraction confidence is not a probability. A model's 0.9 means "this candidate
looks good to me", not "90 percent of these are true". Source trust is a
categorical policy: a user statement, tool output, document and web page are
different kinds of evidence. Multiplying the two into a fake posterior is worse
than keeping them separate and showing both. Conflict resolution should use
evidence count, trust class and validity, and refuse when the case is not clear.

### What Engram does in M3

- Nullable `valid_to` and a `valid_from` that defaults to `occurred_at`, separate
  from `created_at`, with an `as_of` recall filter. No invented timestamps.
- `supersedes` and `supports` link semantics beside `depends_on` and
  `contradicts`, with cycle checks only where propagation applies.
- Deterministic contradiction candidate generation in its own module.
- A strictly typed reasoning provider that returns a decision, not SQL. Every
  proposal is validated against the snapshot it was generated from.
- Reviewable proposals with inspect, apply, reject, idempotency and stale
  version protection. Applying a proposal is transactional.
- Dependency reassessment that keeps a dependent when alternative support
  exists and records why.
- Explanation and inspection APIs, and reasoning counts in recall diagnostics.
- A synthetic evaluation and a graph benchmark. Neither is evidence of truth
  quality on real data.

### What remains unproven

- Whether lexical candidate generation finds the contradictions people care
  about. It will miss paraphrase and it will propose pairs that share a subject
  but not a claim. On the synthetic fixture it found 4/4 labelled conflicts and
  produced one false positive; that is a fixture result, not a general one.
- Whether a real model classifier is calibrated enough to apply automatically.
  Engram defaults to review, and the evaluation is synthetic. No real model was
  run.
- Whether validity intervals supplied by callers are honest. A wrong interval
  produces a confident answer at the wrong time.
- Behaviour on large dependency graphs. The graph benchmark stops at 1,000 nodes
  and already shows superlinear chain insertion. That is measurement, not proof
  of behaviour at production scale.
- Conflict resolution quality against a public benchmark. None of the projects
  reviewed here publish one that is reproducible offline.

## Where Engram is trying to be different

These are hypotheses, not proven advantages.

1. **Local-first without a model requirement.** Lexical retrieval and all core
   operations work with the standard library and SQLite. An API key is optional
   by construction, not by a fallback path.
2. **Evidence is required at write time.** A memory without a source cannot enter
   the store. The quote is returned with recall results and never rewritten.
3. **Dependencies are application state.** Graphiti tracks fact validity; Engram
   also tracks which memories were derived from which, rejects cycles, and retires
   dependents when the upstream memory dies.
4. **Contradictions are explicit decisions.** Recording a contradiction and
   choosing a winner are separate operations with audit history. Candidate
   generation and a typed provider can propose a decision, but applying it is a
   separate transaction and it never silently rewrites facts.
5. **Tenant isolation is enforced by the schema.** Composite foreign keys make
   cross-tenant links an integrity error, not a code review checklist item.
6. **Deletion is a first-class operation.** Hard delete, dependent invalidation,
   append-only audit with hashes, and no hidden ingestion buffer. The audit trail
   is useful without becoming a second copy of the data.
7. **No telemetry.** The core makes no network calls. If observability is added,
   it will be opt-in OpenTelemetry in a later layer, not a default phone-home.

## What is still unproven

- Retrieval quality against real memory benchmarks. There is now a small labeled
  set in `benchmarks/retrieval_eval.py` (17 memories, 13 queries) covering
  paraphrases, typos, similar entities, outdated facts and cross-tenant leakage.
  It is a regression net, not evidence of general quality. LoCoMo and LongMemEval
  are still unrun.
- Whether explicit contradiction handling is usable without an extraction layer.
  It is correct but manual. A deterministic provider and reviewable proposals now
  exist, but their quality was measured only on a small synthetic fixture.
- Extraction quality. The pipeline validates structure and evidence, and the
  bundled sentence extractor is deterministic, but no real LLM was run against a
  labeled extraction set. Precision, recall and cost of extraction remain
  unmeasured. The security tests cover fabricated quotes and reserved metadata,
  not a model that has been adversarially prompted.
- How the dependency graph behaves at tens of thousands of edges. The recursive
  CTEs are cycle-safe and the benchmark reaches 1,000 nodes, but chain insertion
  is already superlinear and production scale is unmeasured.
- Cross-process write behavior under sustained contention. There are tests for
  two instances and a busy timeout, not a soak test.
- Paraphrase retrieval with a real embedding model. The bundled hashing provider
  measures typo tolerance, not semantic understanding. One local
  sentence-transformers model was run against the small labeled set and did
  better than hashing, but a single 17-memory set says little about provider
  quality, cost or dimension tradeoffs.
- Vector index economics. The exact scan is measured at small scale but not
  compared against `sqlite-vec` or another index under the same conditions.
- Token-budget optimization and predictive retrieval. Not implemented.

## Sources

- Mem0: <https://github.com/mem0ai/mem0>
- Graphiti: <https://github.com/getzep/graphiti>
- Hindsight: <https://github.com/hindsightai/hindsight>
- MemOS: <https://github.com/MemTensor/MemOS>
- LangMem: <https://github.com/langchain-ai/langmem>
- Mem0 issues: [#4956](https://github.com/mem0ai/mem0/issues/4956),
  [#5245](https://github.com/mem0ai/mem0/issues/5245),
  [#7452](https://github.com/mem0ai/mem0/issues/7452),
  [#7283](https://github.com/mem0ai/mem0/issues/7283)
- Graphiti issues: [#868](https://github.com/getzep/graphiti/issues/868),
  [#757](https://github.com/getzep/graphiti/issues/757)
- MemOS issues: [#2562](https://github.com/MemTensor/MemOS/issues/2562),
  [#2310](https://github.com/MemTensor/MemOS/issues/2310)
- LangMem issues: [#154](https://github.com/langchain-ai/langmem/issues/154),
  [#133](https://github.com/langchain-ai/langmem/issues/133)
- AGM belief revision: Alchourrón, Gärdenfors and Makinson, "On the logic of
  theory change", *Journal of Symbolic Logic* 50(2), 1985.
  <https://doi.org/10.2307/2274239>
- Truth maintenance: Doyle, "A truth maintenance system", *Artificial
  Intelligence* 12(3), 1979. <https://doi.org/10.1016/0004-3702(79)90008-0>
- Assumption-based truth maintenance: de Kleer, "An assumption-based TMS",
  *Artificial Intelligence* 28(2), 1986.
  <https://doi.org/10.1016/0004-3702(86)90080-9>
- Bitemporal data: Snodgrass and Ahn, "A taxonomy of time in databases", 1985;
  SQL:2011 temporal features, ISO/IEC 9075-2:2011.
- Belief revision overview: <https://en.wikipedia.org/wiki/Belief_revision>
- Truth maintenance overview:
  <https://en.wikipedia.org/wiki/Truth_maintenance_system>
- Temporal database overview:
  <https://en.wikipedia.org/wiki/Temporal_database>
- Zep: Rasmussen et al., "Zep: A Temporal Knowledge Graph Architecture for Agent
  Memory", 2025. <https://arxiv.org/abs/2501.13956>
- Open-world assumption:
  <https://en.wikipedia.org/wiki/Open-world_assumption>
