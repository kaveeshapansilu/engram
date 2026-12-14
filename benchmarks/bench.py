"""Reproducible synthetic benchmark for the foundation engine.

This is not a semantic memory benchmark. It measures the local write path,
lexical recall latency, storage footprint and a synthetic hit rate where every
query contains a unique service id. Treat the recall numbers as a smoke test:
they catch broken indexing, not whether the engine understands a conversation.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import statistics
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from engram import Engram, MemoryKind, Source, __version__


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _content(index: int) -> str:
    # Zero-pad the service id so no id is a prefix of another. Recall uses prefix
    # matching for long terms, which is useful in real queries but would make a
    # variable-width id ambiguous in this synthetic hit-rate check.
    return (
        f"service{index:05d} runs on platform{index % 7} in region{index % 11} "
        f"and is owned by team{index % 13}"
    )


def run(count: int, queries: int, repeats: int) -> dict[str, Any]:
    if count < 1:
        raise ValueError("count must be at least 1")
    if queries < 1:
        raise ValueError("queries must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    queries = min(queries, count)

    with tempfile.TemporaryDirectory(prefix="engram-bench-") as directory:
        database = Path(directory) / "bench.db"
        engram = Engram(database)
        expected: dict[int, str] = {}
        base_time = datetime.now(UTC)

        insert_started = time.perf_counter()
        for index in range(count):
            content = _content(index)
            memory = engram.remember(
                "bench",
                content,
                kind=MemoryKind.SEMANTIC,
                tags=[f"platform{index % 7}", f"region{index % 11}"],
                source=Source(kind="import", id=f"doc-{index}", quote=content),
                occurred_at=base_time - timedelta(days=index % 365),
            )
            expected[index] = memory.id
        insert_seconds = time.perf_counter() - insert_started

        latencies: list[float] = []
        hit_at_1 = 0
        hit_at_10 = 0
        tokens_per_query: list[int] = []
        step = max(1, count // queries)

        for query_index in range(queries):
            index = (query_index * step) % count
            query = f"service{index:05d} platform{index % 7}"
            results = []
            for repeat in range(repeats):
                started = time.perf_counter()
                results = engram.recall("bench", query, limit=10, track_access=False)
                latencies.append((time.perf_counter() - started) * 1_000)
                if repeat != 0:
                    continue
                ids = [result.memory.id for result in results]
                if ids and ids[0] == expected[index]:
                    hit_at_1 += 1
                if expected[index] in ids:
                    hit_at_10 += 1
                tokens_per_query.append(
                    sum(max(1, len(result.memory.content) // 4) for result in results)
                )

        engram.close()

        checkpoint = sqlite3.connect(database)
        try:
            checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            checkpoint.close()

        storage_bytes = sum(
            path.stat().st_size
            for path in (database, Path(f"{database}-wal"), Path(f"{database}-shm"))
            if path.exists()
        )

    return {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "config": {
            "memories": count,
            "queries": queries,
            "repeats": repeats,
            "limit": 10,
            "track_access": False,
        },
        "results": {
            "insert_seconds": round(insert_seconds, 4),
            "insert_per_second": round(count / insert_seconds, 1) if insert_seconds else 0.0,
            "recall_p50_ms": round(statistics.median(latencies), 3),
            "recall_p95_ms": round(_percentile(latencies, 0.95), 3),
            "recall_max_ms": round(max(latencies), 3),
            "hit_at_1": round(hit_at_1 / queries, 4),
            "hit_at_10": round(hit_at_10 / queries, 4),
            "avg_approx_context_tokens": round(
                statistics.fmean(tokens_per_query) if tokens_per_query else 0.0, 2
            ),
            "storage_bytes": storage_bytes,
            "storage_bytes_per_memory": round(storage_bytes / count, 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1_000, help="memories to insert")
    parser.add_argument("--queries", type=int, default=100, help="query count")
    parser.add_argument("--repeats", type=int, default=3, help="repeats per query")
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args()

    report = run(args.count, args.queries, args.repeats)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    environment = report["environment"]
    results = report["results"]
    print(
        f"Engram {environment['engram']} on Python {environment['python']}, "
        f"SQLite {environment['sqlite']}"
    )
    print(f"memories: {report['config']['memories']:,}")
    print(f"insert: {results['insert_per_second']:,.1f}/s ({results['insert_seconds']:.3f}s)")
    print(
        "recall: "
        f"p50 {results['recall_p50_ms']:.3f} ms, "
        f"p95 {results['recall_p95_ms']:.3f} ms, "
        f"max {results['recall_max_ms']:.3f} ms"
    )
    print(f"synthetic hit@1: {results['hit_at_1']:.1%}, hit@10: {results['hit_at_10']:.1%}")
    print(f"approx context tokens/query: {results['avg_approx_context_tokens']:.1f}")
    print(
        "storage: "
        f"{results['storage_bytes'] / 1_048_576:.2f} MiB "
        f"({results['storage_bytes_per_memory']:.0f} bytes/memory)"
    )


if __name__ == "__main__":
    main()
