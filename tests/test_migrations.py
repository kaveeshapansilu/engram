from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

import engram.db
from engram import Engram, HashingEmbeddingProvider, InvalidStateError, Source, StorageError
from engram.db import Migration


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'trigger')"
        ).fetchall()
    finally:
        conn.close()
    return {str(row[0]) for row in rows}


def test_initial_migration_builds_the_schema(tmp_path: Path) -> None:
    path = tmp_path / "fresh.db"
    with Engram(path) as engram:
        assert engram.schema_version == 3

    objects = _tables(path)
    assert {
        "memories",
        "evidence",
        "memory_versions",
        "memory_links",
        "audit_events",
        "memory_embeddings",
        "memory_fts",
        "schema_migrations",
    } <= objects
    assert {
        "memories_after_insert",
        "memories_after_update",
        "memories_after_delete",
    } <= objects


def test_a_failed_migration_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "broken.db"

    def broken() -> list[Migration]:
        return [
            Migration(
                version=1,
                name="broken",
                sql="CREATE TABLE half_built (id INTEGER);\nSELECT * FROM missing_table;",
            )
        ]

    monkeypatch.setattr(engram.db, "_discover_migrations", broken)

    with pytest.raises(StorageError, match="migration 001_broken failed"):
        Engram(path)

    objects = _tables(path)
    assert "half_built" not in objects
    assert "memories" not in objects


def test_embedding_migration_upgrades_an_existing_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: Callable[..., Source],
) -> None:
    path = tmp_path / "upgrade.db"
    discover = engram.db._discover_migrations
    monkeypatch.setattr(
        engram.db,
        "_discover_migrations",
        lambda: [migration for migration in discover() if migration.version == 1],
    )
    with Engram(path) as instance:
        assert instance.schema_version == 1
        instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=source("billing"),
        )
        with pytest.raises(InvalidStateError, match="no embedding provider"):
            instance.embed_pending("tenant-a")

    monkeypatch.setattr(engram.db, "_discover_migrations", discover)

    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=16)) as instance:
        assert instance.schema_version == 3
        assert instance.embed_pending("tenant-a") == 1
        result = instance.recall("tenant-a", "billing")[0]
        assert result.semantic_score is not None


def test_embedding_identity_migration_keeps_hashing_vectors_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: Callable[..., Source],
) -> None:
    import sqlite3

    from engram.embeddings import pack_vector
    from engram.models import content_sha256

    path = tmp_path / "identity.db"
    discover = engram.db._discover_migrations
    monkeypatch.setattr(
        engram.db,
        "_discover_migrations",
        lambda: [migration for migration in discover() if migration.version <= 2],
    )
    provider = HashingEmbeddingProvider(dimensions=16)
    with Engram(path) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=source("billing"),
        )
        vector = provider.embed([memory.content])[0]
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_embeddings
                    (tenant_id, memory_id, model, dimensions, vector, content_sha256,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "tenant-a",
                    memory.id,
                    provider.model,
                    16,
                    pack_vector(vector),
                    content_sha256(memory.content),
                    "2026-01-01T00:00:00.000000Z",
                    "2026-01-01T00:00:00.000000Z",
                ),
            )
            conn.commit()
        finally:
            conn.close()

    monkeypatch.setattr(engram.db, "_discover_migrations", discover)
    with Engram(path, embedder=provider) as instance:
        response = instance.recall_with_diagnostics("tenant-a", "billing")
        assert response.diagnostics.invalid_vectors == 0
        assert response.diagnostics.semantic_candidates == 1
        assert response.results[0].semantic_score is not None
