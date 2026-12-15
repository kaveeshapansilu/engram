"""Context selection evaluation against a retrieval-only baseline.

The fixture is small and hand labelled. It asks whether budget-aware packing
keeps the labelled memories, drops redundant copies, pulls in a required active
dependency, and leaks nothing forbidden under the same token ceiling.

The counter is a whitespace approximation, labelled as an estimate. It is not a
model tokenizer, so the token numbers are comparable between the two arms of this
benchmark, not portable to a specific model.
"""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import statistics
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

from engram import (
    CallableTokenCounter,
    ContextCandidate,
    ContextExclusionReason,
    ContextFormat,
    ContextPackage,
    ContextPolicy,
    Engram,
    MemoryKind,
    Source,
    __version__,
    pack_context,
)
from engram.context import redundancy_ratio, score_memory

TENANT = "tenant-a"
BUDGET = 90
CANDIDATE_LIMIT = 50


@dataclass(frozen=True)
class FixtureMemory:
    key: str
    content: str
    kind: MemoryKind = MemoryKind.SEMANTIC
    tags: tuple[str, ...] = ()
    importance: float = 0.5
    age_days: int = 0
    valid_from_days_ago: int | None = None
    valid_to_days_ago: int | None = None
    idempotency_key: str | None = None


@dataclass(frozen=True)
class FixtureQuery:
    key: str
    query: str
    gold: tuple[str, ...]
    support: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    note: str = ""
    split: str = "dev"


def _memories() -> list[FixtureMemory]:
    return [
        FixtureMemory(
            "billing-prod",
            "The production billing service deploys to Fly.io every Friday at 14:00 UTC.",
            tags=("billing", "deploy"),
            importance=0.9,
        ),
        FixtureMemory(
            "billing-copy",
            "Production billing deploys to Fly.io every Friday at 14:00 UTC.",
            tags=("billing", "deploy"),
            importance=0.4,
        ),
        FixtureMemory(
            "billing-runbook",
            "Billing deploys require release approval from finance before the window opens.",
            tags=("billing", "deploy", "release"),
            importance=0.8,
        ),
        FixtureMemory(
            "billing-db",
            "The billing database is in eu-west-1.",
            tags=("billing", "database"),
            importance=0.85,
        ),
        FixtureMemory(
            "analytics-db",
            "The analytics database is in us-east-1.",
            tags=("analytics", "database"),
            importance=0.7,
        ),
        FixtureMemory(
            "deploy-key",
            "The deploy key rotates every quarter and the old key is revoked after one week.",
            tags=("deploy", "security"),
            importance=0.75,
        ),
        FixtureMemory(
            "oncall",
            "The on-call rotation starts Monday at 09:00 and hands over on the following Monday.",
            tags=("oncall",),
            importance=0.6,
        ),
        FixtureMemory(
            "auth",
            "Authentication uses short lived tokens issued by the internal identity service.",
            tags=("auth", "security"),
            importance=0.8,
        ),
        FixtureMemory(
            "auth-legacy",
            "Authentication used long lived tokens before 2024 and that path is retired.",
            tags=("auth", "legacy"),
            importance=0.3,
            age_days=500,
            valid_from_days_ago=500,
            valid_to_days_ago=365,
        ),
        FixtureMemory(
            "legacy-retired",
            "Legacy integration is retired.",
            importance=0.65,
        ),
        FixtureMemory(
            "importer",
            "Importer calls legacy integration nightly.",
            importance=0.8,
        ),
        FixtureMemory(
            "importer-owner",
            "Importer ownership sits with the data team.",
            tags=("importer",),
            importance=0.7,
        ),
        FixtureMemory(
            "data-team",
            "Data team reviews night runs weekly.",
            importance=0.6,
        ),
        FixtureMemory(
            "importer-noise-a",
            (
                "The importer dashboard has a long history of cosmetic changes, including "
                "colour tweaks, column reordering, pagination fixes, label edits, tooltip "
                "wording, chart sizing, legend placement, export naming and empty state copy, "
                "none of which changed how the importer actually runs or who owns it."
            ),
            importance=0.2,
        ),
        FixtureMemory(
            "importer-noise-b",
            (
                "An old importer planning note lists eleven possible future ideas, including "
                "a revised retry policy, a new queue, a different scheduler, a rewritten "
                "parser, a metrics page, a status badge, a second owner rota, a cost report, "
                "a weekly digest, a dry run mode and a renamed job, all still unimplemented."
            ),
            importance=0.2,
        ),
        FixtureMemory(
            "release-finance",
            "Finance approves release windows on Wednesday afternoons.",
            tags=("release", "finance"),
            importance=0.65,
        ),
        FixtureMemory(
            "release-noise",
            (
                "A historical release retrospective records scheduling complaints, meeting "
                "notes, holiday coverage, room bookings, slide templates, attendee lists, "
                "action items, follow-up reminders and several abandoned proposals about "
                "changing the meeting day, none of which are current release policy."
            ),
            importance=0.15,
        ),
    ]


def _queries() -> list[FixtureQuery]:
    return [
        FixtureQuery(
            key="billing-deploy",
            query="where does billing deploy",
            gold=("billing-prod", "billing-runbook"),
            forbidden=("analytics-db",),
            note="a near-duplicate copy competes with the real record",
        ),
        FixtureQuery(
            key="importer-vendor",
            query="importer nightly schedule",
            gold=("importer",),
            support=("legacy-retired",),
            forbidden=("auth-legacy",),
            note="the required parent is not lexical and the distractors are long",
        ),
        FixtureQuery(
            key="billing-region",
            query="which region hosts the billing database",
            gold=("billing-db",),
            forbidden=("analytics-db",),
        ),
        FixtureQuery(
            key="deploy-key",
            query="deploy key rotation",
            gold=("deploy-key",),
        ),
        FixtureQuery(
            key="auth-tokens",
            query="what tokens does authentication use",
            gold=("auth",),
            forbidden=("auth-legacy",),
        ),
        FixtureQuery(
            key="importer-owner",
            query="importer owner",
            gold=("importer-owner",),
            support=("data-team",),
        ),
        FixtureQuery(
            key="release-approval",
            query="release approval finance",
            gold=("billing-runbook", "release-finance"),
        ),
        FixtureQuery(
            key="oncall",
            query="when does the on call rotation start",
            gold=("oncall",),
        ),
        FixtureQuery(
            key="holdout-prod-deploy",
            query="billing production deploy time",
            gold=("billing-prod",),
            forbidden=("analytics-db",),
            split="holdout",
        ),
        FixtureQuery(
            key="holdout-analytics-region",
            query="analytics database region",
            gold=("analytics-db",),
            forbidden=("billing-db",),
            split="holdout",
        ),
        FixtureQuery(
            key="holdout-oncall-handover",
            query="on call handover day",
            gold=("oncall",),
            split="holdout",
        ),
        FixtureQuery(
            key="holdout-importer-owner",
            query="importer data owner",
            gold=("importer-owner",),
            support=("data-team",),
            split="holdout",
        ),
    ]


def _source(memory: FixtureMemory, observed_at: datetime) -> Source:
    return Source(
        kind="conversation",
        id=f"fixture-{memory.key}",
        quote=memory.content,
        observed_at=observed_at,
    )


def _seed(engram: Engram) -> dict[str, str]:
    now = datetime.now(UTC)
    ids: dict[str, str] = {}
    for memory in _memories():
        occurred_at = now - timedelta(days=memory.age_days)
        valid_from = (
            now - timedelta(days=memory.valid_from_days_ago)
            if memory.valid_from_days_ago is not None
            else None
        )
        valid_to = (
            now - timedelta(days=memory.valid_to_days_ago)
            if memory.valid_to_days_ago is not None
            else None
        )
        created = engram.remember(
            TENANT,
            memory.content,
            source=_source(memory, occurred_at),
            kind=memory.kind,
            tags=memory.tags,
            importance=memory.importance,
            occurred_at=occurred_at,
            valid_from=valid_from,
            valid_to=valid_to,
            idempotency_key=memory.idempotency_key,
        )
        ids[memory.key] = created.id
    engram.link(TENANT, ids["importer"], ids["legacy-retired"], relation="depends_on")
    engram.link(TENANT, ids["importer-owner"], ids["data-team"], relation="depends_on")
    return ids


def _baseline(
    engram: Engram, query: str, *, budget: int, counter: CallableTokenCounter
) -> ContextPackage:
    """Relevance-only selection: no redundancy pass, dependencies or priors."""
    policy = ContextPolicy(
        max_tokens=budget,
        relevance_weight=1.0,
        importance_weight=0.0,
        freshness_weight=0.0,
        evidence_weight=0.0,
        access_weight=0.0,
        reduce_redundancy=False,
        include_dependencies=False,
    )
    response = engram.recall_with_diagnostics(
        TENANT, query, limit=CANDIDATE_LIMIT, track_access=False
    )
    max_relevance = max((result.score for result in response.results), default=0.0)
    candidates = [
        ContextCandidate(
            memory=result.memory,
            score=score_memory(
                result.memory,
                relevance_raw=result.score,
                max_relevance=max_relevance,
                evidence=result.evidence,
                policy=policy,
                now=datetime.now(UTC),
            ),
            evidence=result.evidence,
        )
        for result in response.results
    ]
    return pack_context(
        tenant_id=TENANT,
        query=query,
        candidates=candidates,
        policy=policy,
        format=ContextFormat.plain(),
        counter=counter,
    )


def _pipeline(
    engram: Engram,
    query: str,
    *,
    budget: int,
    counter: CallableTokenCounter,
    min_relevance: float = 0.0,
) -> ContextPackage:
    return engram.assemble_context(
        TENANT,
        query,
        policy=ContextPolicy(max_tokens=budget, min_relevance=min_relevance),
        format=ContextFormat.plain(),
        counter=counter,
        limit=CANDIDATE_LIMIT,
    )


def _measure(
    package: ContextPackage,
    *,
    ids: dict[str, str],
    fixture: FixtureQuery,
) -> dict[str, Any]:
    selected = [item.memory.id for item in package.items]
    selected_set = set(selected)
    gold = {ids[key] for key in fixture.gold}
    support = {ids[key] for key in fixture.support}
    forbidden = {ids[key] for key in fixture.forbidden}
    redundant = sum(
        1
        for left, right in combinations(package.items, 2)
        if redundancy_ratio(left.memory, right.memory) >= 0.85
    )
    return {
        "query": fixture.key,
        "selected": len(selected),
        "tokens": package.tokens_used,
        "budget": package.token_budget,
        "gold_recall": len(gold & selected_set) / len(gold) if gold else 0.0,
        "gold_precision": len(gold & selected_set) / len(selected) if selected else 0.0,
        "support_recall": (len(support & selected_set) / len(support) if support else None),
        "forbidden_included": len(forbidden & selected_set),
        "redundant_pairs": redundant,
        "redundant_excluded": sum(
            1
            for exclusion in package.excluded
            if exclusion.reason is ContextExclusionReason.REDUNDANT
        ),
        "dependencies": package.dependency_items,
        "excluded": len(package.excluded),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    support_rows = [row for row in rows if row["support_recall"] is not None]
    return {
        "queries": len(rows),
        "gold_recall": statistics.fmean(row["gold_recall"] for row in rows),
        "gold_precision": statistics.fmean(row["gold_precision"] for row in rows),
        "support_recall": (
            statistics.fmean(row["support_recall"] for row in support_rows)
            if support_rows
            else None
        ),
        "forbidden_included": sum(row["forbidden_included"] for row in rows),
        "redundant_pairs": sum(row["redundant_pairs"] for row in rows),
        "redundant_excluded": sum(row["redundant_excluded"] for row in rows),
        "dependencies": sum(row["dependencies"] for row in rows),
        "mean_tokens": statistics.fmean(row["tokens"] for row in rows),
        "mean_excluded": statistics.fmean(row["excluded"] for row in rows),
    }


ARMS = ("baseline", "pipeline", "filtered")
RELEVANCE_FLOOR = 0.5


def run(
    *,
    budget: int = BUDGET,
    include_rows: bool = False,
) -> dict[str, Any]:
    counter = CallableTokenCounter(
        lambda text: len(text.split()), name="estimate:whitespace", exact=False
    )
    fixtures = _queries()
    rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "context-eval.db"
        with Engram(path) as engram:
            ids = _seed(engram)
            for fixture in fixtures:
                baseline = _baseline(engram, fixture.query, budget=budget, counter=counter)
                pipeline = _pipeline(engram, fixture.query, budget=budget, counter=counter)
                filtered = _pipeline(
                    engram,
                    fixture.query,
                    budget=budget,
                    counter=counter,
                    min_relevance=RELEVANCE_FLOOR,
                )
                rows["baseline"].append(_measure(baseline, ids=ids, fixture=fixture))
                rows["pipeline"].append(_measure(pipeline, ids=ids, fixture=fixture))
                rows["filtered"].append(_measure(filtered, ids=ids, fixture=fixture))

    splits = sorted({fixture.split for fixture in fixtures})
    by_split: dict[str, dict[str, Any]] = {}
    for split in splits:
        split_rows = {
            arm: [
                row
                for row, fixture in zip(rows[arm], fixtures, strict=True)
                if fixture.split == split
            ]
            for arm in ARMS
        }
        by_split[split] = {arm: _aggregate(split_rows[arm]) for arm in ARMS}

    report: dict[str, Any] = {
        "engram_version": __version__,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "counter": counter.name,
        "exact_counting": counter.exact,
        "budget_tokens": budget,
        "candidate_limit": CANDIDATE_LIMIT,
        "relevance_floor": RELEVANCE_FLOOR,
        "memories": len(_memories()),
        "queries": len(fixtures),
        "splits": {split: sum(1 for f in fixtures if f.split == split) for split in splits},
        "by_split": by_split,
    }
    report.update({arm: _aggregate(rows[arm]) for arm in ARMS})
    if include_rows:
        report["rows"] = rows
    return report


def _print_table(rows: dict[str, Any], arms: tuple[str, ...] = ARMS) -> None:
    header = (
        f"{'arm':<10}{'gold recall':>12}{'precision':>11}{'support':>9}"
        f"{'forbidden':>10}{'red out':>9}{'deps':>6}{'tokens':>8}"
    )
    print(header)
    print("-" * len(header))
    for arm in arms:
        row = rows[arm]
        support = row["support_recall"]
        print(
            f"{arm:<10}{row['gold_recall']:>12.3f}{row['gold_precision']:>11.3f}"
            f"{(f'{support:.3f}' if support is not None else 'n/a'):>9}"
            f"{row['forbidden_included']:>10}{row['redundant_excluded']:>9}"
            f"{row['dependencies']:>6}{row['mean_tokens']:>8.1f}"
        )


def _print_report(report: dict[str, Any]) -> None:
    print("Context selection evaluation")
    print(
        f"python {report['python']}, sqlite {report['sqlite']}, "
        f"engram {report['engram_version']}, counter {report['counter']} "
        f"(exact={report['exact_counting']})"
    )
    print(
        f"{report['memories']} memories, {report['queries']} queries "
        f"({report['splits']}), budget {report['budget_tokens']} tokens, "
        f"relevance floor {report['relevance_floor']}"
    )
    print()
    print("all queries")
    _print_table(report)
    for split, arms in report["by_split"].items():
        print()
        print(split)
        _print_table(arms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--rows", action="store_true", help="include per-query rows")
    args = parser.parse_args()
    if not 32 <= args.budget <= 200_000:
        raise SystemExit("budget must be between 32 and 200000")
    report = run(budget=args.budget, include_rows=args.rows)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()
