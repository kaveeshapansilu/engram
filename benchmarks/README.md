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

- `outdated` is expected to fail. Without a supersession rule, an old and a new
  fact are both legitimate matches. The label records the failure instead of
  hiding it.
- The `no_answer` query returns candidates under hashing and semantic retrieval
  because `min_similarity` defaults to 0.0. Retrieval scores are not calibrated
  confidence values. Callers that need to reject weak matches should set a
  threshold and measure it.
- One embedding model is not a survey. Real memory benchmarks (LoCoMo,
  LongMemEval) remain unrun.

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
