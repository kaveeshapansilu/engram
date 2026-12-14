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
