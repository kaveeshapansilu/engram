from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from engram import Engram, InvalidInputError, InvalidQueryError, MemoryKind, Source


def test_lexical_ranking_puts_the_best_match_first(
    engram: Engram, source: Callable[..., Source]
) -> None:
    billing = engram.remember(
        "tenant-a",
        "Alice deploys the billing service to Fly.io",
        source=source("billing is on Fly.io"),
        tags=["infra", "billing"],
    )
    engram.remember(
        "tenant-a",
        "Alice writes Python services for the platform team",
        source=source("Alice writes Python"),
        tags=["python"],
    )
    engram.remember(
        "tenant-a",
        "Bob deploys a Rust service to AWS",
        source=source("Bob deploys Rust"),
        tags=["infra"],
    )
    engram.remember(
        "tenant-a",
        "The billing dashboard lives in Grafana",
        source=source("billing dashboard is Grafana"),
        tags=["observability"],
    )

    results = engram.recall("tenant-a", "billing deploy")
    assert results
    assert results[0].memory.id == billing.id
    assert "billing" in results[0].matched_terms
    assert "deploy" in results[0].matched_terms
    assert results[0].evidence[0].quote == "billing is on Fly.io"


def test_match_all_requires_every_term(engram: Engram, source: Callable[..., Source]) -> None:
    billing = engram.remember(
        "tenant-a",
        "Alice deploys billing on Fly.io",
        source=source("billing on fly"),
    )
    dashboard = engram.remember(
        "tenant-a",
        "The billing dashboard lives in Grafana",
        source=source("billing dashboard"),
    )

    any_results = engram.recall("tenant-a", "billing grafana", mode="any")
    all_results = engram.recall("tenant-a", "billing grafana", mode="all")

    assert {result.memory.id for result in any_results} >= {billing.id, dashboard.id}
    assert [result.memory.id for result in all_results] == [dashboard.id]


def test_kind_and_tag_filters(engram: Engram, source: Callable[..., Source]) -> None:
    semantic = engram.remember(
        "tenant-a",
        "The deploy window is Friday",
        kind=MemoryKind.SEMANTIC,
        tags=["deploy", "ops"],
        source=source("deploy window Friday"),
    )
    episodic = engram.remember(
        "tenant-a",
        "The deploy failed on Friday",
        kind=MemoryKind.EPISODIC,
        tags=["deploy", "incident"],
        source=source("deploy failed"),
    )

    by_kind = engram.recall("tenant-a", "deploy", kinds=[MemoryKind.EPISODIC])
    assert [result.memory.id for result in by_kind] == [episodic.id]

    by_tag = engram.recall("tenant-a", "deploy", tags=["ops"])
    assert [result.memory.id for result in by_tag] == [semantic.id]

    both_tags = engram.recall("tenant-a", "deploy", tags=["deploy", "incident"])
    assert [result.memory.id for result in both_tags] == [episodic.id]


def test_temporal_filters_use_occurred_at(engram: Engram, source: Callable[..., Source]) -> None:
    old = engram.remember(
        "tenant-a",
        "The office was in Shoreditch",
        source=source("Shoreditch office", observed_at=datetime(2025, 1, 1, tzinfo=UTC)),
        occurred_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    recent = engram.remember(
        "tenant-a",
        "The office is in Camden",
        source=source("Camden office", observed_at=datetime(2026, 2, 1, tzinfo=UTC)),
        occurred_at=datetime(2026, 2, 1, tzinfo=UTC),
    )

    results = engram.recall(
        "tenant-a",
        "office",
        since=datetime(2025, 6, 1, tzinfo=UTC),
    )
    assert [result.memory.id for result in results] == [recent.id]

    before = engram.recall(
        "tenant-a",
        "office",
        until=datetime(2025, 6, 1, tzinfo=UTC),
    )
    assert [result.memory.id for result in before] == [old.id]


def test_recency_breaks_equal_relevance(engram: Engram, source: Callable[..., Source]) -> None:
    now = datetime.now(UTC)
    engram.remember(
        "tenant-a",
        "The deploy target is Fly.io",
        source=source("deploy target Fly", observed_at=now - timedelta(days=400)),
        occurred_at=now - timedelta(days=400),
    )
    fresh = engram.remember(
        "tenant-a",
        "The deploy target is Railway",
        source=source("deploy target Railway", observed_at=now),
        occurred_at=now,
    )

    results = engram.recall("tenant-a", "deploy target")
    assert results[0].memory.id == fresh.id


def test_include_inactive(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.invalidate("tenant-a", memory.id, reason="stale")

    assert engram.recall("tenant-a", "tea") == []
    results = engram.recall("tenant-a", "tea", include_inactive=True)
    assert [result.memory.id for result in results] == [memory.id]


def test_special_characters_do_not_break_fts(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember(
        "tenant-a",
        'The config value is "foo:bar" and it\'s not a wildcard *',
        source=source("config foo bar"),
    )

    for query in ['"', "*", "!!!"]:
        with pytest.raises(InvalidQueryError):
            engram.recall("tenant-a", query)

    for query in ["foo:bar", "it's", "AND OR NOT", "-foo", "(bar)", "foo*"]:
        results = engram.recall("tenant-a", query)
        assert all(isinstance(result.score, float) for result in results)

    assert engram.recall("tenant-a", "foo")[0].memory.id == memory.id


def test_unicode_query(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember(
        "tenant-a",
        "東京のオフィスは千代田区にあります",
        source=source("東京のオフィス"),
    )
    results = engram.recall("tenant-a", "東京")
    assert [result.memory.id for result in results] == [memory.id]


def test_empty_and_punctuation_only_queries_are_rejected(engram: Engram) -> None:
    for query in ["", "   ", "!!!", '""', "***"]:
        with pytest.raises(InvalidQueryError):
            engram.recall("tenant-a", query)


def test_limit_validation(engram: Engram) -> None:
    for limit in (0, -1, 101, True, "5"):
        with pytest.raises(InvalidInputError):
            engram.recall("tenant-a", "tea", limit=limit)  # type: ignore[arg-type]


def test_empty_query_misses_return_empty(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    assert engram.recall("tenant-a", "quantum chromodynamics") == []


def test_recall_is_tenant_scoped(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    assert engram.recall("tenant-b", "tea") == []


def test_recall_only_tracks_returned_memories(
    engram: Engram, source: Callable[..., Source]
) -> None:
    for index in range(10):
        engram.remember(
            "tenant-a",
            f"Alice likes tea variant {index}",
            source=source(f"tea {index}"),
        )

    results = engram.recall("tenant-a", "tea", limit=2)
    assert len(results) == 2
    total_accesses = sum(
        engram.get("tenant-a", result.memory.id).access_count for result in results
    )
    assert total_accesses == 2


def test_recall_sees_revised_and_deleted_content(
    engram: Engram, source: Callable[..., Source]
) -> None:
    from engram import MemoryPatch

    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(content="Alice likes coffee", tags=["coffee"]),
        source=source("coffee"),
    )

    assert engram.recall("tenant-a", "tea") == []
    assert [result.memory.id for result in engram.recall("tenant-a", "coffee")] == [memory.id]
    assert [
        result.memory.id for result in engram.recall("tenant-a", "coffee", tags=["coffee"])
    ] == [memory.id]

    engram.forget("tenant-a", memory.id)
    assert engram.recall("tenant-a", "coffee") == []
