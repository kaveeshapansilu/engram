from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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


def test_concurrent_hybrid_writes_embed_every_memory(
    tmp_path: Path,
    source: Callable[..., Source],
) -> None:
    import sqlite3

    from engram import HashingEmbeddingProvider

    path = tmp_path / "hybrid.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=64)) as instance:

        def worker(worker_id: int) -> None:
            for index in range(8):
                instance.remember(
                    "tenant-a",
                    f"worker {worker_id} retrieval fact {index}",
                    source=source(f"quote {worker_id} {index}"),
                )

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(worker, range(8)))

        assert instance.stats("tenant-a").total == 64

    conn = sqlite3.connect(path)
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM memory_embeddings WHERE tenant_id = 'tenant-a'"
        ).fetchone()[0]
        mismatched = conn.execute(
            """
            SELECT COUNT(*) FROM memory_embeddings AS e
            JOIN memories AS m ON m.tenant_id = e.tenant_id AND m.id = e.memory_id
            WHERE e.content_sha256 != m.content_sha256
            """
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 64
    assert mismatched == 0


def test_revise_does_not_hold_the_write_lock_during_embedding(tmp_path: Path) -> None:
    from threading import Event

    from engram import HashingEmbeddingProvider

    class BlockingProvider:
        model = "blocking-test"
        dimensions = 16

        def __init__(self) -> None:
            self.inner = HashingEmbeddingProvider(dimensions=16)
            self.started = Event()
            self.release = Event()
            self.calls = 0

        def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
            self.calls += 1
            if self.calls == 2:
                self.started.set()
                assert self.release.wait(timeout=2), "test provider was never released"
            return [self.inner.embed([text])[0] for text in texts]

    provider = BlockingProvider()
    path = tmp_path / "lock.db"
    with Engram(path, embedder=provider, busy_timeout_ms=250) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                instance.revise,
                "tenant-a",
                memory.id,
                MemoryPatch(content="Alice deploys billing on Mondays"),
                source=Source(kind="conversation", id="s2", quote="Mondays"),
            )
            assert provider.started.wait(timeout=2)
            # A second connection must be able to write while inference is in
            # flight. If revise embedded inside BEGIN IMMEDIATE this would hit the
            # busy timeout and raise StorageError.
            with Engram(path, busy_timeout_ms=250) as other:
                other.remember(
                    "tenant-a",
                    "unrelated fact",
                    source=Source(kind="conversation", id="s3", quote="unrelated"),
                )
            provider.release.set()
            assert future.result(timeout=2).version == 2


def test_unpinned_concurrent_revisions_retry_instead_of_losing_one(
    tmp_path: Path, source: Callable[..., Source]
) -> None:
    from engram import HashingEmbeddingProvider

    path = tmp_path / "retry.db"
    barrier = Barrier(2)
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        memory = instance.remember("tenant-a", "initial text", source=source("initial"))

        def worker(worker_id: int) -> int:
            barrier.wait()
            revised = instance.revise(
                "tenant-a",
                memory.id,
                MemoryPatch(content=f"revision {worker_id}"),
                source=source(f"revision {worker_id}"),
            )
            return revised.version

        with ThreadPoolExecutor(max_workers=2) as executor:
            versions = sorted(executor.map(worker, range(2)))

        assert versions == [2, 3]
        assert instance.get("tenant-a", memory.id).version == 3


def test_concurrent_proposal_apply_resolves_once(
    engram: Engram, source: Callable[..., Source]
) -> None:
    from engram import CallableReasoningProvider, ReasoningDecision

    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=CallableReasoningProvider(
            name="scripted",
            model="v1",
            propose=lambda request: ReasoningDecision(
                verdict="contradicts",
                confidence=0.7,
                rationale="different city",
            ),
        ),
    )
    proposal = report.proposals[0]
    barrier = Barrier(2)

    def worker(_: int) -> bool:
        barrier.wait()
        application = engram.apply_proposal("tenant-a", proposal.id)
        return application.resolution is not None or application.contradiction_created

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(worker, range(2)))

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert len(engram.contradictions("tenant-a")) == 1
    assert engram.stats("tenant-a").pending_proposals == 0
