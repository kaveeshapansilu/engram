from __future__ import annotations

import sqlite3
from collections.abc import Callable

import pytest

from engram import Engram, MemoryPatch, NotFoundError, Source


def test_every_memory_operation_is_tenant_scoped(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "Alice deploys billing to Fly.io",
        source=source("billing on fly"),
    )

    for operation in (
        lambda: engram.get("tenant-b", memory.id),
        lambda: engram.evidence("tenant-b", memory.id),
        lambda: engram.history("tenant-b", memory.id),
        lambda: engram.revise(
            "tenant-b", memory.id, MemoryPatch(importance=0.1), reason="cross tenant"
        ),
        lambda: engram.invalidate("tenant-b", memory.id, reason="cross tenant"),
        lambda: engram.forget("tenant-b", memory.id, reason="cross tenant"),
    ):
        with pytest.raises(NotFoundError):
            operation()

    assert engram.get("tenant-a", memory.id).content == "Alice deploys billing to Fly.io"


def test_recall_does_not_cross_tenants(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "Alice likes tea", source=source("tea"))
    engram.remember("tenant-b", "Bob likes coffee", source=source("coffee"))

    assert [result.memory.content for result in engram.recall("tenant-a", "likes")] == [
        "Alice likes tea"
    ]
    assert [result.memory.content for result in engram.recall("tenant-b", "likes")] == [
        "Bob likes coffee"
    ]
    assert engram.recall("tenant-c", "likes") == []


def test_links_cannot_cross_tenants(engram: Engram, source: Callable[..., Source]) -> None:
    tenant_a = engram.remember("tenant-a", "Fact A", source=source("a"))
    tenant_b = engram.remember("tenant-b", "Fact B", source=source("b"))

    with pytest.raises(NotFoundError):
        engram.link("tenant-a", tenant_b.id, tenant_a.id)
    with pytest.raises(NotFoundError):
        engram.link("tenant-a", tenant_a.id, tenant_b.id)
    with pytest.raises(NotFoundError):
        engram.link("tenant-a", tenant_a.id, tenant_b.id, relation="contradicts")


def test_database_rejects_cross_tenant_links(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "Fact A", source=source("a"))
    tenant_b = engram.remember("tenant-b", "Fact B", source=source("b"))

    conn = sqlite3.connect(engram.path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO memory_links
                    (tenant_id, from_id, to_id, relation, created_by, created_at)
                VALUES (?, ?, ?, 'depends_on', 'test', '2026-01-01T00:00:00.000000Z')
                """,
                ("tenant-a", tenant_b.id, tenant_b.id),
            )
    finally:
        conn.close()


def test_idempotency_keys_are_tenant_scoped(engram: Engram, source: Callable[..., Source]) -> None:
    first = engram.remember(
        "tenant-a",
        "Alice likes tea",
        source=source("tea"),
        idempotency_key="shared-key",
    )
    second = engram.remember(
        "tenant-b",
        "Bob likes coffee",
        source=source("coffee"),
        idempotency_key="shared-key",
    )
    assert first.id != second.id
    assert first.tenant_id == "tenant-a"
    assert second.tenant_id == "tenant-b"


def test_audit_and_stats_are_tenant_scoped(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "A fact", source=source("a"))
    engram.remember("tenant-b", "B fact", source=source("b"))
    engram.remember("tenant-b", "B fact 2", source=source("b2"))

    assert engram.stats("tenant-a").total == 1
    assert engram.stats("tenant-b").total == 2
    assert len(engram.audit("tenant-a")) == 1
    assert len(engram.audit("tenant-b")) == 2


def test_contradictions_are_tenant_scoped(engram: Engram, source: Callable[..., Source]) -> None:
    a1 = engram.remember("tenant-a", "A one", source=source("a1"))
    a2 = engram.remember("tenant-a", "A two", source=source("a2"))
    b1 = engram.remember("tenant-b", "B one", source=source("b1"))
    b2 = engram.remember("tenant-b", "B two", source=source("b2"))
    engram.link("tenant-a", a1.id, a2.id, relation="contradicts")
    engram.link("tenant-b", b1.id, b2.id, relation="contradicts")

    assert len(engram.contradictions("tenant-a")) == 1
    assert len(engram.contradictions("tenant-b")) == 1

    engram.resolve_contradiction("tenant-a", a1.id, a2.id, winner_id=a1.id)
    assert engram.contradictions("tenant-a") == []
    assert len(engram.contradictions("tenant-b")) == 1
