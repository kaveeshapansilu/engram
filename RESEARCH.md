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
   choosing a winner are separate operations with audit history. Automatic
   detection can propose candidates later, but it will not silently rewrite facts.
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
  It is correct but manual.
- Extraction quality. The pipeline validates structure and evidence, and the
  bundled sentence extractor is deterministic, but no real LLM was run against a
  labeled extraction set. Precision, recall and cost of extraction remain
  unmeasured. The security tests cover fabricated quotes and reserved metadata,
  not a model that has been adversarially prompted.
- How the dependency graph behaves at tens of thousands of edges. The recursive
  CTEs are cycle-safe, but they have not been load-tested at that scale.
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
