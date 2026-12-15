from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from engram import (
    Engram,
    EvidenceKind,
    InvalidInputError,
    InvalidStateError,
    MemoryKind,
    MemoryPatch,
    MemoryStatus,
    NotFoundError,
    Source,
    StorageError,
)


def test_remember_stores_memory_with_evidence(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "Alice likes tea",
        source=source(
            "Alice said she likes tea",
            kind="conversation",
            source_id="msg-1",
            metadata={"speaker": "alice"},
        ),
        kind=MemoryKind.SEMANTIC,
        tags=["Preferences", "tea", "preferences"],
        metadata={"topic": "drink"},
        importance=0.8,
        confidence=0.9,
    )

    assert memory.tenant_id == "tenant-a"
    assert memory.content == "Alice likes tea"
    assert memory.kind is MemoryKind.SEMANTIC
    assert memory.status is MemoryStatus.ACTIVE
    assert memory.tags == ("preferences", "tea")
    assert memory.metadata == {"topic": "drink"}
    assert memory.version == 1
    assert memory.access_count == 0
    assert memory.occurred_at.tzinfo is not None
    assert engram.get("tenant-a", memory.id) == memory

    evidence = engram.evidence("tenant-a", memory.id)
    assert len(evidence) == 1
    assert evidence[0].memory_id == memory.id
    assert evidence[0].kind is EvidenceKind.CONVERSATION
    assert evidence[0].source_id == "msg-1"
    assert evidence[0].quote == "Alice said she likes tea"
    assert evidence[0].metadata == {"speaker": "alice"}

    versions = engram.history("tenant-a", memory.id)
    assert len(versions) == 1
    assert versions[0].version == 1
    assert versions[0].reason == "created"
    assert versions[0].content == "Alice likes tea"

    audit = engram.audit("tenant-a", memory_id=memory.id)
    assert [event.action for event in audit] == ["memory.created"]
    assert "Alice likes tea" not in json.dumps(audit[0].detail)


def test_state_persists_across_reopen(tmp_path, source: Callable[..., Source]) -> None:
    path = tmp_path / "reopen.db"
    first = Engram(path)
    memory = first.remember(
        "tenant-a",
        "The release train leaves on Friday",
        source=source("release train leaves Friday"),
        tags=["release"],
    )
    first.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(importance=0.9),
        reason="important release",
    )
    first.close()

    second = Engram(path)
    try:
        loaded = second.get("tenant-a", memory.id)
        assert loaded.content == "The release train leaves on Friday"
        assert loaded.importance == 0.9
        assert loaded.version == 2
        assert len(second.evidence("tenant-a", memory.id)) == 1
        assert [version.version for version in second.history("tenant-a", memory.id)] == [1, 2]
        assert second.schema_version == 8
    finally:
        second.close()


def test_idempotent_ingestion_returns_original(
    engram: Engram, source: Callable[..., Source]
) -> None:
    kwargs = {
        "source": source("deploys billing to Fly.io", source_id="conv-1#msg-7"),
        "idempotency_key": "conv-1#msg-7",
    }
    first = engram.remember("tenant-a", "Billing runs on Fly.io", **kwargs)
    second = engram.remember("tenant-a", "Billing runs on Fly.io", **kwargs)

    assert first.id == second.id
    assert engram.stats("tenant-a").total == 1
    assert engram.stats("tenant-a").evidence == 1


def test_idempotency_key_reuse_with_new_content_is_rejected(
    engram: Engram, source: Callable[..., Source]
) -> None:
    from engram import IdempotencyConflictError

    engram.remember(
        "tenant-a",
        "Billing runs on Fly.io",
        source=source("billing on fly"),
        idempotency_key="event-1",
    )
    with pytest.raises(IdempotencyConflictError):
        engram.remember(
            "tenant-a",
            "Billing runs on Railway",
            source=source("billing on railway"),
            idempotency_key="event-1",
        )
    assert engram.stats("tenant-a").total == 1


def test_same_content_with_different_keys_is_two_memories(
    engram: Engram, source: Callable[..., Source]
) -> None:
    first = engram.remember(
        "tenant-a", "same text", source=source("same text"), idempotency_key="a"
    )
    second = engram.remember(
        "tenant-a", "same text", source=source("same text"), idempotency_key="b"
    )
    assert first.id != second.id
    assert engram.stats("tenant-a").total == 2


def test_revision_requires_evidence_for_content_change(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "Alice works at Acme",
        source=source("Alice joined Acme"),
    )

    with pytest.raises(InvalidInputError, match="needs evidence"):
        engram.revise(
            "tenant-a",
            memory.id,
            MemoryPatch(content="Alice works at Globex"),
            reason="correction",
        )

    assert engram.get("tenant-a", memory.id).content == "Alice works at Acme"
    assert len(engram.history("tenant-a", memory.id)) == 1
    assert len(engram.evidence("tenant-a", memory.id)) == 1


def test_revision_creates_version_and_keeps_old_evidence(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "Alice works at Acme",
        source=source("Alice joined Acme", source_id="msg-1"),
    )
    revised = engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(content="Alice works at Globex", tags=["work"]),
        source=source("Alice moved to Globex", source_id="msg-2"),
        expected_version=1,
        reason="job change",
    )

    assert revised.version == 2
    assert revised.content == "Alice works at Globex"
    assert revised.tags == ("work",)
    assert engram.get("tenant-a", memory.id).content == "Alice works at Globex"

    history = engram.history("tenant-a", memory.id)
    assert [version.content for version in history] == [
        "Alice works at Acme",
        "Alice works at Globex",
    ]
    assert history[1].reason == "job change"
    assert len(engram.evidence("tenant-a", memory.id)) == 2
    assert engram.evidence("tenant-a", memory.id)[0].quote == "Alice joined Acme"


def test_metadata_revision_does_not_require_new_evidence(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    revised = engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(metadata={"confidence_note": "confirmed twice"}),
        reason="metadata cleanup",
    )
    assert revised.version == 2
    assert len(engram.evidence("tenant-a", memory.id)) == 1


def test_identical_patch_is_a_noop(engram: Engram, source: Callable[..., Source]) -> None:
    original_source = source("tea", source_id="tea-source")
    memory = engram.remember("tenant-a", "Alice likes tea", source=original_source)
    unchanged = engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(content="Alice likes tea"),
        source=original_source,
        reason="noop",
    )
    assert unchanged.version == 1
    assert len(engram.history("tenant-a", memory.id)) == 1
    assert len(engram.evidence("tenant-a", memory.id)) == 1


def test_optimistic_concurrency_conflict(engram: Engram, source: Callable[..., Source]) -> None:
    from engram import ConflictError

    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.revise(
        "tenant-a",
        memory.id,
        MemoryPatch(importance=0.7),
        expected_version=1,
    )
    with pytest.raises(ConflictError, match="expected version 1"):
        engram.revise(
            "tenant-a",
            memory.id,
            MemoryPatch(importance=0.8),
            expected_version=1,
        )
    assert engram.get("tenant-a", memory.id).version == 2


def test_invalidated_memory_cannot_be_revised(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.invalidate("tenant-a", memory.id, reason="stale")
    with pytest.raises(InvalidStateError):
        engram.revise(
            "tenant-a",
            memory.id,
            MemoryPatch(importance=0.2),
            reason="late edit",
        )


def test_forget_hard_deletes_and_keeps_minimal_audit(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "Alice's card ends in 4242",
        source=source("card ends 4242"),
    )
    engram.forget("tenant-a", memory.id, reason="user deletion request")

    with pytest.raises(NotFoundError):
        engram.get("tenant-a", memory.id)
    with pytest.raises(NotFoundError):
        engram.evidence("tenant-a", memory.id)
    with pytest.raises(NotFoundError):
        engram.history("tenant-a", memory.id)
    assert engram.stats("tenant-a").total == 0

    events = engram.audit("tenant-a")
    assert events[0].action == "memory.forgotten"
    assert events[0].memory_id == memory.id
    serialized = json.dumps(events[0].detail)
    assert "4242" not in serialized
    assert "Alice" not in serialized


def test_forget_missing_memory_is_not_found(engram: Engram) -> None:
    with pytest.raises(NotFoundError):
        engram.forget("tenant-a", "mem_missing")


def test_get_unknown_memory_is_not_found(engram: Engram) -> None:
    with pytest.raises(NotFoundError):
        engram.get("tenant-a", "mem_missing")
    assert engram.recall("tenant-a", "anything") == []


def test_working_memory_expiry(engram: Engram, source: Callable[..., Source]) -> None:
    now = datetime.now(UTC)
    expired = engram.remember(
        "tenant-a",
        "Build 928 is running",
        kind=MemoryKind.WORKING,
        source=source("build 928 running"),
        expires_at=now - timedelta(minutes=1),
    )
    live = engram.remember(
        "tenant-a",
        "Build 929 is running",
        kind=MemoryKind.WORKING,
        source=source("build 929 running"),
        expires_at=now + timedelta(hours=1),
    )

    results = engram.recall("tenant-a", "build running")
    ids = [result.memory.id for result in results]
    assert live.id in ids
    assert expired.id not in ids

    expanded = engram.recall("tenant-a", "build running", include_expired=True)
    expanded_ids = [result.memory.id for result in expanded]
    assert expired.id in expanded_ids
    assert live.id in expanded_ids


def test_access_tracking(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))

    results = engram.recall("tenant-a", "tea")
    assert len(results) == 1
    assert results[0].memory.access_count == 1
    assert results[0].memory.last_accessed_at is not None
    assert engram.get("tenant-a", memory.id).access_count == 1

    engram.recall("tenant-a", "tea", track_access=False)
    assert engram.get("tenant-a", memory.id).access_count == 1


def test_stats(engram: Engram, source: Callable[..., Source]) -> None:
    semantic = engram.remember(
        "tenant-a", "Alice likes tea", kind=MemoryKind.SEMANTIC, source=source("tea")
    )
    engram.remember(
        "tenant-a", "Deploy on Friday", kind=MemoryKind.PROCEDURAL, source=source("deploy")
    )
    engram.remember(
        "tenant-a", "Last build passed", kind=MemoryKind.EPISODIC, source=source("build")
    )
    engram.invalidate("tenant-a", semantic.id, reason="wrong")

    stats = engram.stats("tenant-a")
    assert stats.total == 3
    assert stats.active == 2
    assert stats.invalidated == 1
    assert stats.superseded == 0
    assert stats.by_kind == {
        "episodic": 1,
        "semantic": 1,
        "procedural": 1,
        "working": 0,
    }
    assert stats.evidence == 3


def test_audit_is_append_only_and_scoped(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.revise("tenant-a", memory.id, MemoryPatch(importance=0.9))
    engram.remember("tenant-b", "Bob likes coffee", source=source("coffee"))

    events_a = engram.audit("tenant-a")
    events_b = engram.audit("tenant-b")
    assert [event.action for event in events_a] == ["memory.revised", "memory.created"]
    assert [event.action for event in events_b] == ["memory.created"]
    assert all(event.tenant_id == "tenant-a" for event in events_a)
    assert all(event.tenant_id == "tenant-b" for event in events_b)


def test_source_is_required(engram: Engram) -> None:
    with pytest.raises(InvalidInputError, match="source"):
        engram.remember("tenant-a", "no evidence", source=None)  # type: ignore[arg-type]


def test_schema_version_and_migration_record(engram: Engram) -> None:
    import sqlite3

    assert engram.schema_version == 8
    conn = sqlite3.connect(engram.path)
    try:
        rows = conn.execute(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [
        (1, "initial"),
        (2, "embeddings"),
        (3, "embedding_identity"),
        (4, "source_trust"),
        (5, "temporal_validity"),
        (6, "reasoning_proposals"),
        (7, "reasoning_state"),
        (8, "maintenance_proposals"),
    ]


def test_opening_a_newer_schema_fails_loudly(tmp_path, source: Callable[..., Source]) -> None:
    from engram import StorageError

    path = tmp_path / "future.db"
    current = Engram(path)
    current.remember("tenant-a", "fact", source=source("fact"))
    current.close()

    import sqlite3

    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) "
            "VALUES (99, 'from_the_future', '2030-01-01T00:00:00.000000Z')"
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(StorageError, match="newer"):
        Engram(path)


def test_ping_reports_a_usable_connection(engram: Engram) -> None:
    assert engram.ping() is True


def test_ping_raises_after_the_engine_is_closed(tmp_path: Path) -> None:
    instance = Engram(tmp_path / "closed.db")
    instance.close()

    with pytest.raises(StorageError):
        instance.ping()
