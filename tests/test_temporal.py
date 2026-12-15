from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from engram import (
    Engram,
    InvalidInputError,
    InvalidStateError,
    LinkRelation,
    MemoryPatch,
    MemoryStatus,
    Source,
)


def _at(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def test_validity_defaults_to_occurrence_and_evidence_keeps_observation_time(
    engram: Engram,
) -> None:
    observed = _at(2020, 3, 1)
    memory = engram.remember(
        "tenant-a",
        "Alice works in London",
        source=Source(
            kind="conversation", id="c-1", quote="I work in London", observed_at=observed
        ),
    )

    assert memory.occurred_at == observed
    assert memory.valid_from == observed
    assert memory.valid_to is None
    assert memory.created_at > observed

    evidence = engram.evidence("tenant-a", memory.id)[0]
    assert evidence.observed_at == observed
    assert evidence.created_at > observed


def test_explicit_validity_window_is_stored_and_versioned(engram: Engram) -> None:
    memory = engram.remember(
        "tenant-a",
        "The office is in Lisbon",
        source=Source.manual("we opened the Lisbon office"),
        occurred_at=_at(2022, 1, 1),
        valid_from=_at(2022, 2, 1),
        valid_to=_at(2024, 1, 1),
    )
    assert memory.valid_from == _at(2022, 2, 1)
    assert memory.valid_to == _at(2024, 1, 1)

    revised = engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(valid_to=_at(2025, 1, 1)),
        reason="lease extended",
    )
    assert revised.valid_to == _at(2025, 1, 1)

    versions = engram.history("tenant-a", memory.id)
    assert [version.valid_to for version in versions] == [_at(2024, 1, 1), _at(2025, 1, 1)]


def test_validity_interval_must_move_forward(engram: Engram) -> None:
    with pytest.raises(InvalidInputError, match="valid_to"):
        engram.remember(
            "tenant-a",
            "Impossible interval",
            source=Source.manual("bad interval"),
            valid_from=_at(2024),
            valid_to=_at(2023),
        )

    memory = engram.remember(
        "tenant-a",
        "A normal fact",
        source=Source.manual("normal"),
        valid_from=_at(2024),
    )
    with pytest.raises(InvalidInputError, match="valid_to"):
        engram.revise("tenant-a", memory.id, MemoryPatch(valid_to=_at(2023)))


def test_as_of_filters_on_valid_time(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember(
        "tenant-a",
        "The office is in London",
        source=source("London office"),
        occurred_at=_at(2020),
        valid_from=_at(2020),
        valid_to=_at(2022),
    )
    new = engram.remember(
        "tenant-a",
        "The office is in Berlin",
        source=source("Berlin office"),
        occurred_at=_at(2022),
        valid_from=_at(2022),
    )

    historical = engram.recall("tenant-a", "office", as_of=_at(2021), track_access=False)
    assert [result.memory.id for result in historical] == [old.id]

    current = engram.recall("tenant-a", "office", track_access=False)
    assert [result.memory.id for result in current] == [new.id]

    response = engram.recall_with_diagnostics("tenant-a", "office", as_of=_at(2021))
    assert response.diagnostics.as_of == _at(2021)
    assert response.diagnostics.validity_filtered == 1


def test_retired_memory_is_visible_as_history_when_asked(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        valid_from=_at(2020),
        valid_to=_at(2023),
    )
    new = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        valid_from=_at(2023),
    )
    engram.supersede("tenant-a", new.id, old.id, reason="Alice moved")

    assert engram.get("tenant-a", old.id).status is MemoryStatus.SUPERSEDED
    assert engram.recall("tenant-a", "Alice", track_access=False)[0].memory.id == new.id

    response = engram.recall_with_diagnostics(
        "tenant-a",
        "Alice",
        as_of=_at(2021),
        include_inactive=True,
        track_access=False,
    )
    assert [result.memory.id for result in response.results] == [old.id]
    assert response.diagnostics.history_included is True


def test_supersession_preserves_history_and_records_the_replacement(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        valid_from=_at(2020),
        valid_to=_at(2023),
    )
    new = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        valid_from=_at(2023),
    )

    resolution = engram.supersede("tenant-a", new.id, old.id, reason="Alice moved")

    assert resolution.winner.id == new.id
    assert resolution.loser.status is MemoryStatus.SUPERSEDED
    assert resolution.loser.superseded_by == new.id
    assert engram.get("tenant-a", old.id).superseded_by == new.id
    assert len(engram.history("tenant-a", old.id)) == 2
    assert engram.stats("tenant-a").superseded == 1

    with pytest.raises(InvalidStateError, match="active"):
        engram.supersede("tenant-a", new.id, old.id)


def test_an_older_claim_cannot_supersede_a_newer_one(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    older = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        valid_from=_at(2020),
    )
    newer = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        valid_from=_at(2024),
    )

    with pytest.raises(InvalidStateError, match="starts earlier"):
        engram.supersede("tenant-a", older.id, newer.id)

    resolution = engram.supersede("tenant-a", newer.id, older.id)
    assert resolution.winner.id == newer.id


def test_relation_values_have_separate_semantics(engram: Engram) -> None:
    a = engram.remember("tenant-a", "Fact A", source=Source.manual("a"))
    b = engram.remember("tenant-a", "Fact B", source=Source.manual("b"))
    c = engram.remember("tenant-a", "Fact C", source=Source.manual("c"))

    assert engram.link("tenant-a", a.id, b.id, relation=LinkRelation.SUPPORTS)
    assert engram.link("tenant-a", b.id, c.id, relation=LinkRelation.SUPERSEDES)

    # Only dependency edges are propagated, so support and supersession edges do
    # not have to be acyclic.
    assert engram.link("tenant-a", c.id, a.id, relation=LinkRelation.SUPPORTS)


def test_excluding_conflicted_memories_is_opt_in(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    engram.link("tenant-a", left.id, right.id, relation=LinkRelation.CONTRADICTS)

    assert len(engram.recall("tenant-a", "Alice", track_access=False)) == 2

    response = engram.recall_with_diagnostics(
        "tenant-a",
        "Alice",
        exclude_conflicted=True,
        track_access=False,
    )
    assert response.results == ()
    assert response.diagnostics.conflict_filtered == 2


def test_temporal_migration_backfills_legacy_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3

    import engram.db

    path = tmp_path / "temporal.db"
    discover = engram.db._discover_migrations
    monkeypatch.setattr(
        engram.db,
        "_discover_migrations",
        lambda: [migration for migration in discover() if migration.version <= 4],
    )
    with Engram(path) as instance:
        assert instance.schema_version == 4
        now = "2026-01-01T00:00:00.000000Z"
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                """
                INSERT INTO memories (
                    tenant_id, id, kind, content, content_sha256, tags, tags_text,
                    metadata, status, importance, confidence, version, occurred_at,
                    created_at, updated_at, access_count
                ) VALUES ('tenant-a', 'mem_legacy', 'semantic', 'Legacy fact',
                          'hash', '[]', '', '{}', 'active', 0.5, 1.0, 1,
                          ?, ?, ?, 0)
                """,
                (now, now, now),
            )
            conn.commit()
        finally:
            conn.close()

    monkeypatch.setattr(engram.db, "_discover_migrations", discover)
    with Engram(path) as instance:
        assert instance.schema_version == 8
        memory = instance.get("tenant-a", "mem_legacy")
        assert memory.valid_from == datetime(2026, 1, 1, tzinfo=UTC)
        assert memory.valid_to is None


def test_validity_window_is_start_inclusive_and_end_exclusive(engram: Engram) -> None:
    memory = engram.remember(
        "tenant-a",
        "The office is in Shoreditch",
        source=Source(kind="document", id="handbook", quote="Office: Shoreditch"),
        occurred_at=_at(2024),
        valid_from=_at(2024),
        valid_to=_at(2026),
    )

    at_start = engram.recall("tenant-a", "office", as_of=_at(2024), track_access=False)
    at_end = engram.recall("tenant-a", "office", as_of=_at(2026), track_access=False)

    assert [result.memory.id for result in at_start] == [memory.id]
    assert at_end == []


def test_out_of_order_ingestion_keeps_occurrence_time(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    newer = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin", observed_at=_at(2026)),
        occurred_at=_at(2026),
    )
    older = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London", observed_at=_at(2024)),
        occurred_at=_at(2024),
    )

    assert newer.created_at > newer.valid_from
    assert older.created_at > older.valid_from
    assert older.valid_from < newer.valid_from

    historical = engram.recall("tenant-a", "Alice", as_of=_at(2025), track_access=False)
    assert [result.memory.id for result in historical] == [older.id]
