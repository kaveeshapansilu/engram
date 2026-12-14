"""Reproducible synthetic benchmark for lexical and hybrid retrieval.

This is not a semantic memory benchmark. It measures the local write path,
retrieval latency and storage footprint on generated text, plus a small labeled
set with two query types:

- exact: the service id and platform appear verbatim in the target memory
- typo: one transposed pair of characters in the service id

The typo set rewards character overlap. That is the deterministic hashing
provider's one party trick. It says nothing about synonym or paraphrase quality,
so do not quote these numbers as evidence that the engine understands language.
A real model plugged in through ``EmbeddingProvider`` needs its own evaluation.

Every query has exactly one correct memory. Hit rates are fractions of labeled
queries, not guesses about what a user meant.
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
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from engram import Engram, HashingEmbeddingProvider, MemoryKind, Source, __version__
from engram.retrieval import RetrievalStrategy

DEFAULT_DIMENSIONS = 512


@dataclass(frozen=True)
class LabeledQuery:
    category: str
    query: str
    expected_index: int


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


def _typo(service_id: str) -> str:
    """Transpose two adjacent characters in the middle of a token."""
    midpoint = len(service_id) // 2
    characters = list(service_id)
    characters[midpoint - 1], characters[midpoint] = (
        characters[midpoint],
        characters[midpoint - 1],
    )
    return "".join(characters)


def _labels(count: int, queries: int) -> list[LabeledQuery]:
    step = max(1, count // queries)
    labels: list[LabeledQuery] = []
    for query_index in range(queries):
        index = (query_index * step) % count
        service_id = f"service{index:05d}"
        labels.append(
            LabeledQuery(
                category="exact",
                query=f"{service_id} platform{index % 7}",
                expected_index=index,
            )
        )
        labels.append(
            LabeledQuery(
                category="typo",
                query=f"{_typo(service_id)}",
                expected_index=index,
            )
        )
    return labels


def _insert(instance: Engram, count: int, base_time: datetime) -> dict[int, str]:
    expected: dict[int, str] = {}
    for index in range(count):
        content = _content(index)
        memory = instance.remember(
            "bench",
            content,
            kind=MemoryKind.SEMANTIC,
            tags=[f"platform{index % 7}", f"region{index % 11}"],
            source=Source(kind="import", id=f"doc-{index}", quote=content),
            occurred_at=base_time - timedelta(days=index % 365),
        )
        expected[index] = memory.id
    return expected


def _evaluate(
    instance: Engram,
    labels: list[LabeledQuery],
    expected: dict[int, str],
    *,
    retrieval: RetrievalStrategy,
    repeats: int,
) -> dict[str, Any]:
    latencies: list[float] = []
    categories: dict[str, dict[str, float]] = {}
    for label in labels:
        bucket = categories.setdefault(
            label.category, {"queries": 0, "hit_at_1": 0, "hit_at_10": 0, "mrr": 0.0}
        )
        found = False
        for repeat in range(repeats):
            started = time.perf_counter()
            results = instance.recall(
                "bench",
                label.query,
                limit=10,
                retrieval=retrieval,
                track_access=False,
            )
            latencies.append((time.perf_counter() - started) * 1_000)
            if repeat != 0:
                continue
            found = True
            ids = [result.memory.id for result in results]
            target = expected[label.expected_index]
            bucket["queries"] += 1
            if ids and ids[0] == target:
                bucket["hit_at_1"] += 1
            if target in ids:
                bucket["hit_at_10"] += 1
                bucket["mrr"] += 1.0 / (ids.index(target) + 1)
        if not found:
            raise AssertionError("repeats must be at least 1")

    overall = {"queries": 0, "hit_at_1": 0, "hit_at_10": 0, "mrr": 0.0}
    for category in categories.values():
        for key in overall:
            overall[key] += category[key]
    for category in categories.values():
        total = int(category["queries"])
        category["hit_at_1"] = round(int(category["hit_at_1"]) / total, 4) if total else 0.0
        category["hit_at_10"] = round(int(category["hit_at_10"]) / total, 4) if total else 0.0
        category["mrr"] = round(category["mrr"] / total, 4) if total else 0.0
    total = int(overall["queries"])
    quality = {
        "overall": {
            "queries": total,
            "hit_at_1": round(int(overall["hit_at_1"]) / total, 4) if total else 0.0,
            "hit_at_10": round(int(overall["hit_at_10"]) / total, 4) if total else 0.0,
            "mrr": round(overall["mrr"] / total, 4) if total else 0.0,
        },
        **categories,
    }

    return {
        "recall_p50_ms": round(statistics.median(latencies), 3),
        "recall_p95_ms": round(_percentile(latencies, 0.95), 3),
        "recall_max_ms": round(max(latencies), 3),
        "quality": quality,
    }


def _storage(database: Path) -> int:
    checkpoint = sqlite3.connect(database)
    try:
        checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        checkpoint.close()
    return sum(
        path.stat().st_size
        for path in (database, Path(f"{database}-wal"), Path(f"{database}-shm"))
        if path.exists()
    )


def run(count: int, queries: int, repeats: int, dimensions: int) -> dict[str, Any]:
    if count < 1:
        raise ValueError("count must be at least 1")
    if queries < 1:
        raise ValueError("queries must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if dimensions < 1:
        raise ValueError("dimensions must be at least 1")
    queries = min(queries, count)
    labels = _labels(count, queries)
    base_time = datetime.now(UTC)

    provider = HashingEmbeddingProvider(dimensions=dimensions)
    with tempfile.TemporaryDirectory(prefix="engram-bench-") as directory:
        lexical_path = Path(directory) / "lexical.db"
        hybrid_path = Path(directory) / "hybrid.db"
        lexical_engram = Engram(lexical_path)
        hybrid_engram = Engram(hybrid_path, embedder=provider)

        try:
            started = time.perf_counter()
            lexical_expected = _insert(lexical_engram, count, base_time)
            lexical_insert_seconds = time.perf_counter() - started

            started = time.perf_counter()
            hybrid_expected = _insert(hybrid_engram, count, base_time)
            hybrid_insert_seconds = time.perf_counter() - started

            lexical_results = _evaluate(
                lexical_engram,
                labels,
                lexical_expected,
                retrieval="lexical",
                repeats=repeats,
            )
            hybrid_lexical_results = _evaluate(
                hybrid_engram,
                labels,
                hybrid_expected,
                retrieval="lexical",
                repeats=repeats,
            )
            hybrid_results = _evaluate(
                hybrid_engram,
                labels,
                hybrid_expected,
                retrieval="hybrid",
                repeats=repeats,
            )
        finally:
            lexical_engram.close()
            hybrid_engram.close()

        lexical_storage = _storage(lexical_path)
        hybrid_storage = _storage(hybrid_path)

    lexical_results["insert_per_second"] = (
        round(count / lexical_insert_seconds, 1) if lexical_insert_seconds else 0.0
    )
    hybrid_results["insert_per_second"] = (
        round(count / hybrid_insert_seconds, 1) if hybrid_insert_seconds else 0.0
    )
    for results, storage in (
        (lexical_results, lexical_storage),
        (hybrid_results, hybrid_storage),
    ):
        results["storage_bytes"] = storage
        results["storage_bytes_per_memory"] = round(storage / count, 1)

    return {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "config": {
            "memories": count,
            "labeled_queries": len(labels),
            "repeats": repeats,
            "limit": 10,
            "track_access": False,
            "embedding_model": provider.model,
            "dimensions": dimensions,
        },
        "results": {
            "lexical": lexical_results,
            "hybrid": hybrid_results,
            "hybrid_lexical_fallback": hybrid_lexical_results,
            "fallback_matches": (hybrid_lexical_results["quality"] == lexical_results["quality"]),
        },
    }


def _print_quality(name: str, results: dict[str, Any]) -> None:
    quality = results["quality"]["overall"]
    print(
        f"{name}: hit@1 {quality['hit_at_1']:.1%}, "
        f"hit@10 {quality['hit_at_10']:.1%}, MRR {quality['mrr']:.3f}"
    )
    for category, values in results["quality"].items():
        if category == "overall":
            continue
        print(
            f"  {category}: hit@1 {values['hit_at_1']:.1%}, "
            f"hit@10 {values['hit_at_10']:.1%}, MRR {values['mrr']:.3f} "
            f"({int(values['queries'])} queries)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1_000, help="memories to insert")
    parser.add_argument("--queries", type=int, default=100, help="labeled query count")
    parser.add_argument("--repeats", type=int, default=3, help="repeats per query")
    parser.add_argument(
        "--dimensions",
        type=int,
        default=DEFAULT_DIMENSIONS,
        help="hashing embedding dimensions",
    )
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args()

    report = run(args.count, args.queries, args.repeats, args.dimensions)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    environment = report["environment"]
    lexical = report["results"]["lexical"]
    hybrid = report["results"]["hybrid"]
    print(
        f"Engram {environment['engram']} on Python {environment['python']}, "
        f"SQLite {environment['sqlite']}"
    )
    print(
        f"memories: {report['config']['memories']:,}, "
        f"labeled queries: {report['config']['labeled_queries']:,}, "
        f"dimensions: {report['config']['dimensions']}"
    )
    print(
        "lexical insert: "
        f"{lexical['insert_per_second']:,.1f}/s, "
        f"recall p50 {lexical['recall_p50_ms']:.3f} ms, "
        f"p95 {lexical['recall_p95_ms']:.3f} ms, "
        f"max {lexical['recall_max_ms']:.3f} ms"
    )
    print(
        "hybrid insert: "
        f"{hybrid['insert_per_second']:,.1f}/s, "
        f"recall p50 {hybrid['recall_p50_ms']:.3f} ms, "
        f"p95 {hybrid['recall_p95_ms']:.3f} ms, "
        f"max {hybrid['recall_max_ms']:.3f} ms"
    )
    _print_quality("lexical", lexical)
    _print_quality("hybrid", hybrid)
    print(
        "lexical fallback on the hybrid database: "
        f"{'unchanged' if report['results']['fallback_matches'] else 'CHANGED'}"
    )
    print(
        "storage: "
        f"lexical {lexical['storage_bytes'] / 1_048_576:.2f} MiB "
        f"({lexical['storage_bytes_per_memory']:.0f} bytes/memory), "
        f"hybrid {hybrid['storage_bytes'] / 1_048_576:.2f} MiB "
        f"({hybrid['storage_bytes_per_memory']:.0f} bytes/memory)"
    )


if __name__ == "__main__":
    main()
