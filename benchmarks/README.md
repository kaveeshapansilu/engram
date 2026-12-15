# Benchmarks

`bench.py` is a synthetic smoke benchmark. It exists to catch regressions in the
write path, FTS indexing, recall latency and storage size. It is not a memory
quality benchmark.

```bash
uv run python benchmarks/bench.py
uv run python benchmarks/bench.py --count 5000 --queries 500 --json
```

Dataset: each memory is a deterministic sentence with a zero-padded unique
`serviceNNNNN` token, a platform, a region and a team. Queries contain the unique
service token and the platform token, so `hit@10` should stay near 100% unless
indexing or filtering is broken. The padding matters because recall supports
prefix matching: a variable-width id like `service42` would also match
`service420`, which makes a hit-rate check noisy for reasons that have nothing to
do with the engine. That is the point of the benchmark. It says nothing about
paraphrases, temporal reasoning or contradiction handling.

Metrics:

- insert throughput, including one transaction and one FTS update per memory
- recall p50, p95 and max latency with `track_access=False`
- synthetic hit@1 and hit@10
- approximate context tokens, using `len(content) // 4` per returned memory
- on-disk size after a WAL checkpoint, and bytes per memory

The token count is an approximation. A real tokenizer will produce different
numbers, and evidence quotes are not included in the context estimate.

Do not commit generated results. Report the command, machine and output in the
pull request. Compare against another framework only if both were run on the same
machine, with the same corpus, the same query set and the same result limit.
Vendor benchmark numbers are not a substitute for that.

## Evaluation suite

`suite.py` runs the existing benchmarks plus a set of deterministic capability
checks in one command. The checks assert that documented behaviour still happens:
temporal filtering, contradiction resolution, dependency invalidation, evidence
retention, maintenance, deletion, context packing, unanswerable queries and
tenant isolation.

```bash
uv run python benchmarks/suite.py --quick
uv run python benchmarks/suite.py --json > /tmp/engram-suite.json
```

The full run uses the default `bench.py` workload (1,000 writes, 100 queries).
`--quick` uses 200 writes and 20 queries. The suite is a regression report, not a
quality score. A failed check prints on its own; the numbers below it come from
the named benchmarks.

`tests/test_suite.py` runs only the capability checks so a broken invariant fails
the normal test suite without paying for the write benchmark.

### Splits and model runs

The retrieval fixture separates tuning and evaluation queries. The context
fixture has `dev` and `holdout` queries and reports each arm per split. Do not
tune a threshold on the holdout rows and then report them as held out.

Real-model evaluation is opt-in and is not part of `suite.py`:

```bash
uv sync --extra semantic
uv run python benchmarks/retrieval_eval.py --providers lexical,hashing,semantic \
    --model sentence-transformers/all-MiniLM-L6-v2 --allow-download
```

It downloads a model, uses local inference, and has not been run in this
repository's default checks. There is no hosted-model evaluation, no paid
inference and no LoCoMo or LongMemEval result. Treat the deterministic numbers as
what they are: a regression net, not evidence about a model you have not tested.

`model_eval.py` is the bounded local-model check for extraction, reasoning and
context. It does not download anything: the model must already be in `ollama
list`, the endpoint defaults to loopback, and a non-local host needs
`--allow-remote`. Generation uses temperature 0, seed 0 and a 512-token cap.

```bash
uv run python benchmarks/model_eval.py --model mistral:latest
uv run python benchmarks/model_eval.py --model mistral:latest --json > /tmp/model-eval.json
```

The run on the development machine used `mistral:latest` (7.2B Q4_K_M, digest
`6577803aa9a0`). The final run made 16 calls, used about 2,700 prompt tokens and
1,000 generated tokens, and took 66 seconds.

| section | result |
| --- | --- |
| extraction | 6 memories stored from 4 chunks, 0 rejected, 0 chunk errors, mean fact recall 0.875 |
| reasoning | 4 TP / 2 FP / 0 FN, precision 0.667, recall 1.000, 0 invalid JSON |
| context | 5/5 answers correct, 0 forbidden values used, 37.2 mean tokens |

Extraction missed "internal identity service" in the third chunk and stored only
"short lived tokens". The reasoning misses are both paraphrase pairs that the
model labelled `supersedes`; the candidate filter still selected them, and the
model invented a temporal argument. Context packages came from the filtered arm
above. This is one small model on one small fixture. The unlabelled
`service-off`/`staging` pair was also called a contradiction and is reported but
excluded from precision and recall.

## Retrieval quality evaluation

`retrieval_eval.py` is a small, labeled evaluation of retrieval behaviour. It is
not a leaderboard entry. It exists so that ranking changes have to answer to
something other than a demo.

```bash
uv run python benchmarks/retrieval_eval.py --providers lexical,hashing
uv run python benchmarks/retrieval_eval.py --providers lexical,hashing,semantic \
    --model sentence-transformers/all-MiniLM-L6-v2 --allow-download
```

The dataset is 17 memories across two tenants and 13 hand-written queries. Labels
were written before any model was run, and no threshold was tuned against them.
Categories cover exact matches, paraphrases, synonyms, morphology, typos,
similar-but-wrong entities, contradictions, outdated facts, inactive and expired
memories, cross-tenant leakage and a no-answer query.

Metrics:

- `hit@k`, `recall@k`, `precision@k`, `MRR` and `nDCG@k` over queries with at
  least one relevant memory
- `forbidden_violations`: a memory the labels say must not appear
- `no_answer_false_positives`: results returned for a query with no relevant memory
- per-category breakdown, p50/p95/p99 latency, degraded-query count
- insert throughput and on-disk storage for each provider

`--providers semantic` needs the optional extra and is the only mode that touches
the network, and only when `--allow-download` is passed. Lexical and hashing runs
are offline and reproducible.

The set is deliberately small. It will overfit if every ranking change is tuned
against it, so treat a single-point gain with suspicion. It is a regression net
for obvious failures: cross-tenant leakage, inactive memories resurfacing, exact
identifiers losing to prefix neighbours, and provider outages taking recall down.

### Known limits

- `outdated` now passes because the old office claim has a closed validity
  window. Retrieval must still be given a validity window or an explicit
  supersession; Engram does not infer that a newer memory replaces an older one.
- The `no_answer` query returns candidates under hashing and semantic retrieval
  because `min_similarity` defaults to 0.0. Retrieval scores are not calibrated
  confidence values. Callers that need to reject weak matches should set a
  threshold and measure it.
- One embedding model is not a survey. Real memory benchmarks (LoCoMo,
  LongMemEval) remain unrun.

## Reasoning evaluation

`reasoning_eval.py` evaluates candidate generation, the deterministic heuristic
classifier, the proposal/apply pipeline and temporal retrieval on a labelled
fixture. It is small enough to inspect and separate from retrieval quality.

```bash
uv run python benchmarks/reasoning_eval.py --repeats 5
```

The fixture has 15 memories and 6 labelled pairs: 4 conflicts, 2 consistent
paraphrases, plus one deliberately unlabelled candidate. Candidate generation is
scored against the pairs that should reach a provider. The heuristic provider is
scored against the conflict label. An oracle provider, driven by the labels,
exercises proposal generation and application; it is an upper bound on the
pipeline, not a model result.

The temporal check covers two cases: explicit validity windows with `as_of`, and
the pre-M3 case where two active claims have no window and an explicit
supersession is required. The second case is why `supersede()` exists.

Reported metrics:

- candidate precision, recall, true/false positives and latency
- heuristic decision precision and recall
- proposals generated, applied, superseded, contradictions created and pending
- retrieval violations before and after supersession, and historical recall
- proposal generation and application latency

No model was run. The heuristic baseline is not evidence that an LLM classifies
contradictions well, and the fixture is too small to support a general claim.

## Context selection evaluation

`context_eval.py` packs context with the baseline selector and with
`assemble_context`, including dependency support. It reports gold recall,
precision, support recall, forbidden inclusions, redundant exclusions and mean
tokens, overall and per split.

```bash
uv run python benchmarks/context_eval.py
uv run python benchmarks/context_eval.py --rows --json
```

There are 17 memories and 12 queries: 8 in `dev` and 4 in `holdout`. One fixture
(`auth-legacy`) has a closed validity window in the past, so the temporal path is
exercised instead of a label that filtering cannot reach. The `filtered` arm sets
`ContextPolicy.min_relevance=0.5`; dependency parents are exempt from the floor
because a parent can be relevant as support without matching the query.

The last run on the development machine, with whitespace token estimates:

| arm | gold recall | precision | support | forbidden | tokens |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.958 | 0.493 | 0.333 | 2 | 66.6 |
| pipeline | 1.000 | 0.521 | 1.000 | 2 | 71.2 |
| filtered | 1.000 | 0.875 | 1.000 | 0 | 41.0 |

The pipeline discounts a candidate's normalized score by query-term coverage
(`ContextPolicy.coverage_exponent`, default `0.5`). The `analytics-db` row used
to ride into the billing-region context on shared words like "the database".
It now falls below the relevance floor without losing the gold row. Dev and
holdout rows improved together; the discount was not tuned on holdout. Set the
exponent to `0.0` to get the old relevance-only ordering.

The holdout rows are reported separately, and the floor was chosen on the dev
rows before the holdout rows were added.

## Dependency graph benchmark

`graph_bench.py` measures cascading invalidation and dependency reassessment on
generated graphs.

```bash
uv run python benchmarks/graph_bench.py --sizes 100,500,1000 --repeats 3
```

Shapes:

- `chain`: each node depends on the previous one, the worst case for depth
- `star`: one root with N direct children, the worst case for fan-out
- `star-support`: each child also depends on an active alternative parent, so the
  cascade should retain every child

Each run uses a fresh database. Build time is reported separately from the
traversal operation. Rows include invalidated, retained and retired counts, so a
fast but wrong result is visible.

At 1,000 nodes, the measured medians on this machine were 474 ms for a chain
invalidation, 619 ms for a star invalidation, and 423 ms for a star with
alternative support. Chain insertion is much slower than star insertion because
the cycle check walks the target's descendants on every edge; the benchmark
shows the cost instead of hiding it.

## Where the latency goes

At 5,000 memories with 512-dimension vectors, profiling puts almost all hybrid
recall time in the exact vector scan: `math.sumprod` over float32 rows. The
lexical side is a few milliseconds. That split is the reason the scan has not
been replaced by an index yet, and the reason a 512-dimension provider at 5k
memories is a local-library workload, not a server workload.

The `stale_vectors` diagnostic runs a second count over the embedding table. It
is useful, it roughly doubles the scan work, and it is therefore only computed
by `recall_with_diagnostics()`. `recall()` passes `_collect_stale=False` and
reports `None` rather than paying for a diagnostic the caller did not ask for.
