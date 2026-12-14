from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from engram import ConflictError, CycleError, Engram, MemoryPatch, Source


def test_concurrent_writers_do_not_lose_memories(
    engram: Engram, source: Callable[..., Source]
) -> None:
    def worker(worker_id: int) -> None:
        for index in range(10):
            engram.remember(
                "tenant-a",
                f"worker {worker_id} fact {index}",
                source=source(
                    f"quote {worker_id} {index}",
                    source_id=f"src-{worker_id}-{index}",
                ),
            )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(worker, range(8)))

    stats = engram.stats("tenant-a")
    assert stats.total == 80
    assert stats.active == 80
    assert stats.evidence == 80


def test_two_instances_on_the_same_file(engram: Engram, source: Callable[..., Source]) -> None:
    other = Engram(engram.path)
    try:

        def worker(worker_id: int) -> None:
            instance = engram if worker_id % 2 == 0 else other
            for index in range(5):
                instance.remember(
                    "tenant-a",
                    f"instance {worker_id} fact {index}",
                    source=source(f"quote {worker_id} {index}"),
                )

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(worker, range(4)))

        assert engram.stats("tenant-a").total == 20
        assert other.stats("tenant-a").total == 20
    finally:
        other.close()


def test_optimistic_concurrency_allows_exactly_one_writer(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "initial", source=source("initial"))
    barrier = Barrier(8)

    def worker(worker_id: int) -> str:
        barrier.wait()
        try:
            engram.revise(
                "tenant-a",
                memory.id,
                MemoryPatch(content=f"revision {worker_id}"),
                source=source(f"revision {worker_id}"),
                expected_version=1,
            )
        except ConflictError:
            return "conflict"
        return "ok"

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(worker, range(8)))

    assert outcomes.count("ok") == 1
    assert outcomes.count("conflict") == 7
    assert engram.get("tenant-a", memory.id).version == 2
    assert len(engram.history("tenant-a", memory.id)) == 2


def test_concurrent_idempotent_ingestion_creates_one_memory(
    engram: Engram, source: Callable[..., Source]
) -> None:
    evidence = source("same quote", source_id="same-source")

    def worker(_: int) -> str:
        memory = engram.remember(
            "tenant-a",
            "same content",
            source=evidence,
            idempotency_key="same-key",
        )
        return memory.id

    with ThreadPoolExecutor(max_workers=8) as executor:
        ids = list(executor.map(worker, range(16)))

    assert len(set(ids)) == 1
    assert engram.stats("tenant-a").total == 1
    assert engram.stats("tenant-a").evidence == 1


def test_failed_write_rolls_back_everything(
    engram: Engram,
    source: Callable[..., Source],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected failure")

    monkeypatch.setattr(engram, "_insert_version", explode)

    with pytest.raises(RuntimeError, match="injected failure"):
        engram.remember(
            "tenant-a",
            "should not survive",
            source=source("nope"),
            idempotency_key="rollback-key",
        )

    stats = engram.stats("tenant-a")
    assert stats.total == 0
    assert stats.evidence == 0
    assert engram.audit("tenant-a") == []


def test_failed_cycle_link_leaves_no_audit_or_link(
    engram: Engram, source: Callable[..., Source]
) -> None:
    a = engram.remember("tenant-a", "A", source=source("a"))
    b = engram.remember("tenant-a", "B", source=source("b"))
    c = engram.remember("tenant-a", "C", source=source("c"))
    engram.link("tenant-a", a.id, b.id)
    engram.link("tenant-a", b.id, c.id)
    audit_before = len(engram.audit("tenant-a", limit=500))

    with pytest.raises(CycleError):
        engram.link("tenant-a", c.id, a.id)

    assert engram.stats("tenant-a").dependencies == 2
    assert len(engram.audit("tenant-a", limit=500)) == audit_before


def test_failed_idempotency_conflict_leaves_state_unchanged(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "original",
        source=source("original"),
        idempotency_key="key",
    )
    before = engram.stats("tenant-a")
    audit_before = len(engram.audit("tenant-a", limit=500))

    from engram import IdempotencyConflictError

    with pytest.raises(IdempotencyConflictError):
        engram.remember(
            "tenant-a",
            "changed",
            source=source("changed"),
            idempotency_key="key",
        )

    after = engram.stats("tenant-a")
    assert after == before
    assert len(engram.audit("tenant-a", limit=500)) == audit_before
