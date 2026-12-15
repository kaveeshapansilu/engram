"""Synthetic graph scaling benchmark for dependency invalidation.

The engine keeps dependency edges in SQLite and walks them with a recursive CTE.
This benchmark measures what that costs as a graph grows. It is not a claim about
production graphs, which are wider, messier and usually have alternative support.

Shapes:

- ``chain``: one parent per memory, the worst case for transitive depth
- ``star``: one root with N direct children, the worst case for fan-out
- ``star-support``: every child also depends on an active alternative parent, so
  the cascade should retain all of them

Each operation is timed on a fresh database. Build time is reported separately
because it is write-path cost, not traversal cost.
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
from pathlib import Path
from typing import Any

from engram import Engram, Source, __version__

SHAPES = ("chain", "star", "star-support")


@dataclass(frozen=True)
class BuiltGraph:
    root_id: str
    memories: int
    links: int
    build_ms: float


def _source(index: int) -> Source:
    return Source(kind="import", id=f"graph:{index}", quote=f"graph node {index}")


def _build(engram: Engram, shape: str, size: int) -> BuiltGraph:
    started = time.perf_counter()
    root = engram.remember(
        "bench",
        "root fact",
        source=_source(0),
    )
    links = 0
    if shape == "chain":
        parent = root
        for index in range(1, size):
            memory = engram.remember(
                "bench",
                f"chain fact {index}",
                source=_source(index),
            )
            engram.link("bench", memory.id, parent.id)
            links += 1
            parent = memory
    elif shape == "star":
        for index in range(1, size):
            memory = engram.remember(
                "bench",
                f"star fact {index}",
                source=_source(index),
            )
            engram.link("bench", memory.id, root.id)
            links += 1
    elif shape == "star-support":
        alternative = engram.remember(
            "bench",
            "alternative root fact",
            source=_source(size + 1),
        )
        for index in range(1, size):
            memory = engram.remember(
                "bench",
                f"supported fact {index}",
                source=_source(index),
            )
            engram.link("bench", memory.id, root.id)
            engram.link("bench", memory.id, alternative.id)
            links += 2
    else:
        raise ValueError(f"unknown shape: {shape!r}")
    return BuiltGraph(
        root_id=root.id,
        memories=1 + (1 if shape == "star-support" else 0) + (size - 1),
        links=links,
        build_ms=round((time.perf_counter() - started) * 1_000, 3),
    )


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


def _one(shape: str, size: int, operation: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="engram-graph-") as directory:
        database = Path(directory) / "graph.db"
        with Engram(database) as engram:
            built = _build(engram, shape, size)
            started = time.perf_counter()
            if operation == "invalidate":
                before = engram.stats("bench").invalidated
                engram.invalidate("bench", built.root_id, reason="graph benchmark")
                after = engram.stats("bench").invalidated
                outcome = {"invalidated": after - before, "retained": 0, "retired": 0}
            elif operation == "reassess":
                report = engram.reassess_dependents("bench", built.root_id)
                outcome = {
                    "invalidated": 0,
                    "retained": len(report.retained),
                    "retired": len(report.retired),
                }
            else:
                raise ValueError(f"unknown operation: {operation!r}")
            operation_ms = (time.perf_counter() - started) * 1_000
            stats = engram.stats("bench")
            storage = _storage(database)
    return {
        "shape": shape,
        "size": size,
        "operation": operation,
        "memories": built.memories,
        "links": built.links,
        "build_ms": built.build_ms,
        "operation_ms": round(operation_ms, 3),
        "ms_per_memory": round(operation_ms / built.memories, 4),
        **outcome,
        "dependencies": stats.dependencies,
        "storage_bytes": storage,
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def run(
    *,
    sizes: list[int],
    shapes: list[str],
    operations: list[str],
    repeats: int,
) -> dict[str, Any]:
    if any(size < 2 for size in sizes):
        raise ValueError("sizes must be at least 2")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    rows: list[dict[str, Any]] = []
    for shape in shapes:
        for size in sizes:
            for operation in operations:
                samples = [_one(shape, size, operation) for _ in range(repeats)]
                first = samples[0]
                rows.append(
                    {
                        **{key: value for key, value in first.items() if key != "operation_ms"},
                        "operation_ms": {
                            "median": round(
                                statistics.median(item["operation_ms"] for item in samples), 3
                            ),
                            "p95": round(
                                _percentile([item["operation_ms"] for item in samples], 0.95),
                                3,
                            ),
                            "max": round(max(item["operation_ms"] for item in samples), 3),
                        },
                    }
                )
    return {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "config": {
            "sizes": sizes,
            "shapes": shapes,
            "operations": operations,
            "repeats": repeats,
        },
        "rows": rows,
    }


def _print_report(report: dict[str, Any]) -> None:
    environment = report["environment"]
    print(
        f"Engram {environment['engram']} on Python {environment['python']}, "
        f"SQLite {environment['sqlite']}"
    )
    print(
        "shape         size   op          build ms   op median ms   invalidated  retained  retired"
    )
    for row in report["rows"]:
        timing = row["operation_ms"]
        print(
            f"{row['shape']:<13} {row['size']:>5}   {row['operation']:<10} "
            f"{row['build_ms']:>9.1f}   {timing['median']:>12.3f}   "
            f"{row['invalidated']:>11}  {row['retained']:>8}  {row['retired']:>7}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="100,500,1000")
    parser.add_argument("--shapes", default=",".join(SHAPES))
    parser.add_argument("--operations", default="invalidate,reassess")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    sizes = [int(part) for part in args.sizes.split(",") if part.strip()]
    shapes = [part.strip() for part in args.shapes.split(",") if part.strip()]
    operations = [part.strip() for part in args.operations.split(",") if part.strip()]
    unknown = set(shapes) - set(SHAPES)
    if unknown:
        raise SystemExit(f"unknown shapes: {', '.join(sorted(unknown))}")
    unknown = set(operations) - {"invalidate", "reassess"}
    if unknown:
        raise SystemExit(f"unknown operations: {', '.join(sorted(unknown))}")
    report = run(
        sizes=sizes,
        shapes=shapes,
        operations=operations,
        repeats=args.repeats,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()
