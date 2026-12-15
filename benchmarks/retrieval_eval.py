"""Labeled retrieval evaluation for lexical, hashing and semantic retrieval.

This is deliberately separate from ``bench.py``. That benchmark measures the
storage path and a synthetic typo set. This one asks a smaller, more awkward
question: given hand-labeled memories and queries, which relevant memories come
back, which forbidden ones leak, and what does it cost?

The dataset is small enough to inspect and fixed enough to reproduce. It is not
a substitute for LoCoMo, LongMemEval or a domain-specific set. Labels were written
before running the models, and no thresholds were tuned against these queries.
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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from engram import (
    Engram,
    HashingEmbeddingProvider,
    Memory,
    MemoryKind,
    RelevancePolicy,
    SentenceTransformerEmbeddingProvider,
    Source,
    __version__,
)
from engram.embeddings import EmbeddingProvider
from engram.retrieval import RetrievalStrategy

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class EvalMemory:
    key: str
    tenant: str
    content: str
    kind: MemoryKind = MemoryKind.SEMANTIC
    tags: tuple[str, ...] = ()
    occurred_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    expires_in_days: int | None = None
    invalidate: bool = False


@dataclass(frozen=True)
class EvalQuery:
    key: str
    category: str
    tenant: str
    query: str
    relevant: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    note: str = ""


def _now() -> datetime:
    return datetime.now(UTC)


def _memories() -> list[EvalMemory]:
    return [
        EvalMemory(
            "prod-billing",
            "tenant-a",
            "The production billing service deploys to Fly.io every Friday at 14:00 UTC.",
            tags=("billing", "deploy"),
        ),
        EvalMemory(
            "payments-worker",
            "tenant-a",
            "A Python worker processes customer payments through the Stripe API.",
            tags=("payments",),
        ),
        EvalMemory(
            "oncall",
            "tenant-a",
            "The on-call rotation hands over every Monday at 09:00 UTC.",
            tags=("operations",),
        ),
        EvalMemory(
            "deploy-pipeline",
            "tenant-a",
            "The deployment pipeline retries a failed build twice before alerting the team.",
            tags=("deploy",),
        ),
        EvalMemory(
            "k8s",
            "tenant-a",
            "The Kubernetes cluster runs in eu-west-1 on three nodes.",
            tags=("infra",),
        ),
        EvalMemory(
            "billing-dashboard",
            "tenant-a",
            "The billing dashboard is a Grafana board owned by the observability team.",
            tags=("billing", "observability"),
        ),
        EvalMemory(
            "staging-billing",
            "tenant-a",
            "The staging billing service deploys to Render for preview builds.",
            tags=("billing", "deploy", "staging"),
        ),
        EvalMemory(
            "deploy-old",
            "tenant-a",
            "The production deploy window is Thursday at 16:00 UTC.",
            tags=("deploy",),
            occurred_at=_now() - timedelta(days=500),
        ),
        EvalMemory(
            "deploy-new",
            "tenant-a",
            "The production deploy window is Friday at 14:00 UTC.",
            tags=("deploy",),
            occurred_at=_now() - timedelta(days=2),
        ),
        EvalMemory(
            "expired-heroku",
            "tenant-a",
            "The legacy billing service uses Heroku.",
            tags=("billing", "legacy"),
            expires_in_days=-1,
        ),
        EvalMemory(
            "invalidated-lambda",
            "tenant-a",
            "The billing service deploys to AWS Lambda.",
            tags=("billing", "deploy"),
            invalidate=True,
        ),
        EvalMemory(
            "office-old",
            "tenant-a",
            "The office is in Shoreditch.",
            tags=("office",),
            occurred_at=_now() - timedelta(days=900),
            valid_from=_now() - timedelta(days=900),
            valid_to=_now() - timedelta(days=10),
        ),
        EvalMemory(
            "office-new",
            "tenant-a",
            "The office moved to Camden in 2026.",
            tags=("office",),
            occurred_at=_now() - timedelta(days=10),
            valid_from=_now() - timedelta(days=10),
        ),
        EvalMemory(
            "rate-limit-100",
            "tenant-a",
            "The API rate limit is 100 requests per minute.",
            tags=("api",),
        ),
        EvalMemory(
            "rate-limit-500",
            "tenant-a",
            "The API rate limit is 500 requests per minute.",
            tags=("api",),
        ),
        EvalMemory(
            "other-tenant-billing",
            "tenant-b",
            "The production billing service deploys to Vercel.",
            tags=("billing", "deploy"),
        ),
        EvalMemory(
            "other-tenant-office",
            "tenant-b",
            "The office is in Berlin.",
            tags=("office",),
        ),
    ]


def _queries() -> list[EvalQuery]:
    return [
        EvalQuery(
            "exact",
            "exact",
            "tenant-a",
            "production billing service Fly.io",
            relevant=("prod-billing",),
        ),
        EvalQuery(
            "paraphrase",
            "paraphrase",
            "tenant-a",
            "which provider handles card charges?",
            relevant=("payments-worker",),
        ),
        EvalQuery(
            "synonym",
            "synonym",
            "tenant-a",
            "who carries the pager this week?",
            relevant=("oncall",),
        ),
        EvalQuery(
            "morphology",
            "morphology",
            "tenant-a",
            "deploying retried builds",
            relevant=("deploy-pipeline",),
        ),
        EvalQuery(
            "typo",
            "typo",
            "tenant-a",
            "kubernetse cluster region",
            relevant=("k8s",),
        ),
        EvalQuery(
            "related-irrelevant",
            "related_irrelevant",
            "tenant-a",
            "where does the billing dashboard live?",
            relevant=("billing-dashboard",),
        ),
        EvalQuery(
            "similar-entity",
            "similar_entity",
            "tenant-a",
            "staging billing preview deploy target",
            relevant=("staging-billing",),
        ),
        EvalQuery(
            "conflicting",
            "conflicting",
            "tenant-a",
            "API rate limit",
            relevant=("rate-limit-100", "rate-limit-500"),
            note="Both sides are relevant until a human resolves the contradiction.",
        ),
        EvalQuery(
            "outdated",
            "outdated",
            "tenant-a",
            "where is the office?",
            relevant=("office-new",),
            forbidden=("office-old",),
            note="The old office claim has a closed validity window.",
        ),
        EvalQuery(
            "invalidated",
            "invalidated",
            "tenant-a",
            "billing lambda deployment",
            forbidden=("invalidated-lambda",),
        ),
        EvalQuery(
            "expired",
            "expired",
            "tenant-a",
            "legacy billing Heroku",
            forbidden=("expired-heroku",),
        ),
        EvalQuery(
            "cross-tenant",
            "cross_tenant",
            "tenant-a",
            "production billing service deploy target",
            relevant=("prod-billing",),
            forbidden=("other-tenant-billing",),
        ),
        EvalQuery(
            "no-answer",
            "no_answer",
            "tenant-a",
            "quantum chromodynamics lattice",
            note="Any returned memory is a false positive.",
        ),
    ]


@dataclass(frozen=True)
class NoAnswerQuery:
    key: str
    split: str
    query: str
    note: str = ""


# Fixed before the eval split was run. The policy only sees exact query tokens,
# so it has no way to reward a result that merely shares a stem or a synonym.
NO_ANSWER_POLICY = RelevancePolicy(
    min_term_coverage=0.5,
    require_lexical_support=True,
)


def _no_answer_queries() -> list[NoAnswerQuery]:
    """Queries with no correct memory in the fixture.

    The tuning split was used to pick the policy. The eval split is reported as
    is, including the case the policy does not fix: ``grafana dashboard alert
    thresholds`` still matches a memory that mentions two of its four tokens.
    """

    return [
        NoAnswerQuery(
            "no-answer-k8s",
            "tuning",
            "kubernetes rollback runbook",
            note="One of three tokens appears; the corpus has no rollback runbook.",
        ),
        NoAnswerQuery(
            "no-answer-stripe",
            "tuning",
            "stripe webhook signature rotation",
            note="Two tokens appear in unrelated memories.",
        ),
        NoAnswerQuery(
            "no-answer-grafana",
            "eval",
            "grafana dashboard alert thresholds",
            note="Half the tokens appear. A coverage floor of 0.5 keeps this one.",
        ),
        NoAnswerQuery(
            "no-answer-oncall",
            "eval",
            "on-call pager escalation policy Tokyo",
            note="The rotation memory is related but does not answer the question.",
        ),
    ]


def _evaluate_no_answer_policy(
    engram: Engram,
    retrieval: RetrievalStrategy,
    ids: dict[str, Memory],
    *,
    k: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for no_answer_query in _no_answer_queries():
        baseline = engram.recall(
            "tenant-a",
            no_answer_query.query,
            limit=k,
            retrieval=retrieval,
            track_access=False,
        )
        filtered = engram.recall(
            "tenant-a",
            no_answer_query.query,
            limit=k,
            retrieval=retrieval,
            track_access=False,
            relevance=NO_ANSWER_POLICY,
        )
        rows.append(
            {
                "key": no_answer_query.key,
                "split": no_answer_query.split,
                "query": no_answer_query.query,
                "returned": len(baseline),
                "returned_with_policy": len(filtered),
            }
        )
    splits: dict[str, dict[str, float | int]] = {}
    for split in ("tuning", "eval"):
        selected = [row for row in rows if row["split"] == split]
        splits[split] = {
            "queries": len(selected),
            "false_positives": sum(1 for row in selected if int(row["returned"]) > 0),
            "false_positives_with_policy": sum(
                1 for row in selected if int(row["returned_with_policy"]) > 0
            ),
        }

    answerable = [query for query in _queries() if query.relevant]
    hits_before = 0
    hits_after = 0
    lost: list[str] = []
    for query in answerable:
        relevant = {ids[key].id for key in query.relevant}
        baseline = engram.recall(
            "tenant-a",
            query.query,
            limit=k,
            retrieval=retrieval,
            track_access=False,
        )
        filtered = engram.recall(
            "tenant-a",
            query.query,
            limit=k,
            retrieval=retrieval,
            track_access=False,
            relevance=NO_ANSWER_POLICY,
        )
        before = any(result.memory.id in relevant for result in baseline)
        after = any(result.memory.id in relevant for result in filtered)
        hits_before += int(before)
        hits_after += int(after)
        if before and not after:
            lost.append(query.key)

    return {
        "policy": NO_ANSWER_POLICY.model_dump(),
        "splits": splits,
        "answerable": {
            "queries": len(answerable),
            "hits_without_policy": hits_before,
            "hits_with_policy": hits_after,
            "lost": lost,
        },
        "rows": rows,
    }


def _insert(engram: Engram, memories: Iterable[EvalMemory]) -> dict[str, Memory]:
    inserted: dict[str, Memory] = {}
    for item in memories:
        expires_at = (
            _now() + timedelta(days=item.expires_in_days)
            if item.expires_in_days is not None
            else None
        )
        memory = engram.remember(
            item.tenant,
            item.content,
            kind=item.kind,
            tags=item.tags,
            source=Source(kind="import", id=f"eval:{item.key}", quote=item.content),
            occurred_at=item.occurred_at,
            valid_from=item.valid_from,
            valid_to=item.valid_to,
            expires_at=expires_at,
        )
        inserted[item.key] = memory
        if item.invalidate:
            engram.invalidate(item.tenant, memory.id, reason="evaluation fixture")
    return inserted


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _dcg(relevances: Sequence[int]) -> float:
    return sum(relevance / math.log2(index + 2) for index, relevance in enumerate(relevances))


def _score_query(
    results: Sequence[Memory],
    relevant: set[str],
    forbidden: set[str],
    *,
    k: int,
) -> dict[str, float | int | bool]:
    ids = [memory.id for memory in results[:k]]
    hits = [memory_id for memory_id in ids if memory_id in relevant]
    first_rank = next(
        (index + 1 for index, memory_id in enumerate(ids) if memory_id in relevant),
        None,
    )
    if relevant:
        recall = len(set(hits)) / len(relevant)
        precision = len(set(hits)) / k
        hit = 1.0 if hits else 0.0
        reciprocal_rank = 0.0 if first_rank is None else 1.0 / first_rank
        gains = [1 if memory_id in relevant else 0 for memory_id in ids]
        ideal = [1] * min(len(relevant), k)
        ndcg = _dcg(gains) / _dcg(ideal) if ideal else 0.0
    else:
        recall = 0.0
        precision = 0.0
        hit = 0.0
        reciprocal_rank = 0.0
        ndcg = 0.0
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "hit_at_k": hit,
        "mrr": reciprocal_rank,
        "ndcg_at_k": ndcg,
        "returned": len(ids),
        "forbidden_returned": any(memory_id in forbidden for memory_id in ids),
    }


def _evaluate(
    engram: Engram,
    retrieval: RetrievalStrategy,
    queries: Sequence[EvalQuery],
    ids: dict[str, Memory],
    *,
    k: int,
) -> dict[str, Any]:
    latencies: list[float] = []
    rows: list[dict[str, Any]] = []
    degraded = 0
    for query in queries:
        started = time.perf_counter()
        try:
            response = engram.recall_with_diagnostics(
                query.tenant,
                query.query,
                limit=k,
                retrieval=retrieval,
                track_access=False,
            )
        except Exception as exc:  # an eval failure should be reported, not hidden
            rows.append(
                {
                    "key": query.key,
                    "category": query.category,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        latencies.append((time.perf_counter() - started) * 1_000)
        if response.diagnostics.degraded:
            degraded += 1
        relevant = {ids[key].id for key in query.relevant}
        forbidden = {ids[key].id for key in query.forbidden}
        score = _score_query(
            [result.memory for result in response.results],
            relevant,
            forbidden,
            k=k,
        )
        rows.append(
            {
                "key": query.key,
                "category": query.category,
                "query": query.query,
                "relevant": len(relevant),
                "returned_ids": [result.memory.id for result in response.results],
                "strategy": response.diagnostics.strategy,
                **score,
            }
        )

    scored = [row for row in rows if "error" not in row and row["relevant"]]
    by_category: dict[str, dict[str, float | int]] = {}
    for row in scored:
        bucket = by_category.setdefault(
            str(row["category"]),
            {
                "queries": 0,
                "recall_at_k": 0.0,
                "precision_at_k": 0.0,
                "hit_at_k": 0.0,
                "mrr": 0.0,
                "ndcg_at_k": 0.0,
                "forbidden_violations": 0,
            },
        )
        bucket["queries"] = int(bucket["queries"]) + 1
        for metric in ("recall_at_k", "precision_at_k", "hit_at_k", "mrr", "ndcg_at_k"):
            bucket[metric] = float(bucket[metric]) + float(row[metric])
        if row["forbidden_returned"]:
            bucket["forbidden_violations"] = int(bucket["forbidden_violations"]) + 1
    for bucket in by_category.values():
        count = int(bucket["queries"])
        for metric in ("recall_at_k", "precision_at_k", "hit_at_k", "mrr", "ndcg_at_k"):
            bucket[metric] = round(float(bucket[metric]) / count, 4) if count else 0.0

    no_answer = [row for row in rows if row["category"] == "no_answer" and "error" not in row]
    return {
        "retrieval": retrieval,
        "queries": len(rows),
        "errors": sum(1 for row in rows if "error" in row),
        "degraded_queries": degraded,
        "quality": {
            "scored_queries": len(scored),
            "recall_at_k": round(statistics.mean(float(row["recall_at_k"]) for row in scored), 4)
            if scored
            else 0.0,
            "precision_at_k": round(
                statistics.mean(float(row["precision_at_k"]) for row in scored), 4
            )
            if scored
            else 0.0,
            "hit_at_k": round(statistics.mean(float(row["hit_at_k"]) for row in scored), 4)
            if scored
            else 0.0,
            "mrr": round(statistics.mean(float(row["mrr"]) for row in scored), 4)
            if scored
            else 0.0,
            "ndcg_at_k": round(statistics.mean(float(row["ndcg_at_k"]) for row in scored), 4)
            if scored
            else 0.0,
            "forbidden_violations": sum(1 for row in scored if row["forbidden_returned"]),
            "no_answer_false_positives": sum(1 for row in no_answer if int(row["returned"]) > 0),
            "by_category": by_category,
        },
        "latency": {
            "p50_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95_ms": round(_percentile(latencies, 0.95), 3),
            "p99_ms": round(_percentile(latencies, 0.99), 3),
            "max_ms": round(max(latencies), 3) if latencies else 0.0,
        },
        "rows": rows,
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


def _run_database(
    provider: EmbeddingProvider | None,
    modes: Sequence[RetrievalStrategy],
    *,
    k: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="engram-eval-") as directory:
        database = Path(directory) / "eval.db"
        engram = Engram(database, embedder=provider)
        try:
            started = time.perf_counter()
            ids = _insert(engram, _memories())
            insert_seconds = time.perf_counter() - started
            # Warm the provider and SQLite page cache once. The warmup is not
            # timed; cold-start cost is reported separately in the docs.
            warmup_started = time.perf_counter()
            for mode in modes:
                engram.recall("tenant-a", "warmup", limit=1, retrieval=mode, track_access=False)
            warmup_seconds = time.perf_counter() - warmup_started
            modes_report = {}
            for mode in modes:
                evaluation = _evaluate(engram, mode, _queries(), ids, k=k)
                evaluation["no_answer_policy"] = _evaluate_no_answer_policy(engram, mode, ids, k=k)
                modes_report[mode] = evaluation
        finally:
            engram.close()
        storage = _storage(database)

    report: dict[str, Any] = {
        "embedding_model": provider.model if provider is not None else None,
        "embedding_provider": getattr(provider, "provider", None) if provider else None,
        "embedding_revision": getattr(provider, "revision", None) if provider else None,
        "embedding_dimensions": provider.dimensions if provider is not None else None,
        "insert_seconds": round(insert_seconds, 4),
        "warmup_seconds": round(warmup_seconds, 4),
        "insert_per_second": round(len(_memories()) / insert_seconds, 1) if insert_seconds else 0.0,
        "storage_bytes": storage,
        "storage_bytes_per_memory": round(storage / len(_memories()), 1),
        "modes": modes_report,
    }
    return report


def run(
    *,
    model: str,
    k: int,
    providers: Sequence[str],
    allow_download: bool,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be at least 1")
    report: dict[str, Any] = {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "config": {
            "k": k,
            "model": model,
            "providers": list(providers),
            "allow_download": allow_download,
            "queries": len(_queries()),
            "no_answer_queries": len(_no_answer_queries()),
            "memories": len(_memories()),
        },
        "results": {},
    }
    if "lexical" in providers:
        report["results"]["lexical"] = _run_database(None, ["lexical"], k=k)
    if "hashing" in providers:
        report["results"]["hashing"] = _run_database(
            HashingEmbeddingProvider(dimensions=512),
            ["hybrid", "semantic"],
            k=k,
        )
    if "semantic" in providers:
        report["results"]["semantic"] = _run_database(
            SentenceTransformerEmbeddingProvider(model, allow_download=allow_download),
            ["hybrid", "semantic"],
            k=k,
        )
    return report


def _print_report(report: dict[str, Any]) -> None:
    environment = report["environment"]
    print(
        f"Engram {environment['engram']} on Python {environment['python']}, "
        f"SQLite {environment['sqlite']}"
    )
    print(
        f"memories: {report['config']['memories']}, queries: {report['config']['queries']}, "
        f"k: {report['config']['k']}"
    )
    for name, database in report["results"].items():
        print(
            f"{name}: model {database['embedding_model'] or 'none'}, "
            f"insert {database['insert_per_second']:,.1f}/s, "
            f"storage {database['storage_bytes'] / 1_048_576:.2f} MiB"
        )
        for mode, result in database["modes"].items():
            quality = result["quality"]
            latency = result["latency"]
            print(
                f"  {mode}: hit@{report['config']['k']} {quality['hit_at_k']:.1%}, "
                f"MRR {quality['mrr']:.3f}, nDCG {quality['ndcg_at_k']:.3f}, "
                f"forbidden {quality['forbidden_violations']}, "
                f"no-answer FP {quality['no_answer_false_positives']}, "
                f"p50 {latency['p50_ms']:.3f} ms, p95 {latency['p95_ms']:.3f} ms, "
                f"p99 {latency['p99_ms']:.3f} ms"
            )
            policy = result["no_answer_policy"]
            tuning = policy["splits"]["tuning"]
            evaluation = policy["splits"]["eval"]
            answerable = policy["answerable"]
            print(
                f"    relevance policy: tuning FP {tuning['false_positives']}/"
                f"{tuning['queries']} -> {tuning['false_positives_with_policy']}, "
                f"eval FP {evaluation['false_positives']}/"
                f"{evaluation['queries']} -> {evaluation['false_positives_with_policy']}, "
                f"answerable hits {answerable['hits_without_policy']}/"
                f"{answerable['queries']} -> {answerable['hits_with_policy']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--providers",
        default="lexical,hashing",
        help="comma-separated: lexical, hashing, semantic",
    )
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    providers = [part.strip() for part in args.providers.split(",") if part.strip()]
    unknown = set(providers) - {"lexical", "hashing", "semantic"}
    if unknown:
        raise SystemExit(f"unknown providers: {', '.join(sorted(unknown))}")
    report = run(
        model=args.model,
        k=args.k,
        providers=providers,
        allow_download=args.allow_download,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()
