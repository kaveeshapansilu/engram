from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from engram import (
    CallableEmbeddingProvider,
    EmbeddingError,
    Engram,
    HashingEmbeddingProvider,
    InvalidInputError,
    InvalidStateError,
    MemoryPatch,
    Source,
    StorageError,
)
from engram.embeddings import (
    cosine_similarity,
    dot_from_blob,
    normalize_vector,
    pack_vector,
    unpack_vector,
)
from engram.models import content_sha256


class RecordingProvider:
    """Wraps the hashing provider so tests can see batching and failures."""

    def __init__(self, inner: HashingEmbeddingProvider | None = None) -> None:
        self.inner = inner or HashingEmbeddingProvider(dimensions=64)
        self.calls: list[int] = []
        self.fail = False

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def provider(self) -> str:
        return self.inner.provider

    @property
    def revision(self) -> str:
        return self.inner.revision

    @property
    def dimensions(self) -> int:
        return self.inner.dimensions

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls.append(len(texts))
        if self.fail:
            raise RuntimeError("provider is down")
        return self.inner.embed(texts)


def _embedding_rows(path: str, tenant: str = "tenant-a") -> list[sqlite3.Row]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            """
            SELECT model, dimensions, vector, content_sha256
            FROM memory_embeddings WHERE tenant_id = ? ORDER BY memory_id
            """,
            (tenant,),
        ).fetchall()
    finally:
        conn.close()


def test_hashing_provider_is_deterministic_and_unit_length() -> None:
    provider = HashingEmbeddingProvider(dimensions=128)
    first, second, other = provider.embed(["Deploy billing", "Deploy billing", "Rust service"])
    assert first == second
    assert first != other
    assert len(first) == 128
    assert math.isclose(math.sumprod(first, first), 1.0, rel_tol=1e-6)


def test_hashing_provider_handles_symbol_only_text() -> None:
    provider = HashingEmbeddingProvider(dimensions=32)
    (vector,) = provider.embed(["!!!"])
    assert len(vector) == 32
    assert any(value != 0.0 for value in vector)


def test_hashing_provider_rejects_non_text_and_bad_options() -> None:
    provider = HashingEmbeddingProvider(dimensions=16)
    with pytest.raises(EmbeddingError, match="text"):
        provider.embed([None])  # type: ignore[list-item]
    for dimensions in (0, -1, 4_097, True):
        with pytest.raises(ValueError, match="dimensions"):
            HashingEmbeddingProvider(dimensions=dimensions)  # type: ignore[arg-type]
    for ngram_size in (0, 9, True):
        with pytest.raises(ValueError, match="ngram_size"):
            HashingEmbeddingProvider(ngram_size=ngram_size)  # type: ignore[arg-type]


def test_callable_provider_validates_shape() -> None:
    provider = CallableEmbeddingProvider(
        model="custom-embed",
        dimensions=3,
        embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
    )
    assert provider.model == "custom-embed"
    assert provider.dimensions == 3
    assert len(provider.embed(["a", "b"])) == 2

    with pytest.raises(ValueError, match="embed must be callable"):
        CallableEmbeddingProvider(model="x", dimensions=3, embed=None)  # type: ignore[arg-type]


def test_vector_helpers_round_trip_and_validate() -> None:
    vector = normalize_vector([3.0, 4.0], 2)
    assert vector == (0.6, 0.8)
    packed = pack_vector(vector)
    unpacked = unpack_vector(packed, 2)
    assert unpacked == pytest.approx(vector, abs=1e-7)
    assert cosine_similarity(vector, vector) == pytest.approx(1.0, abs=1e-6)
    assert dot_from_blob(vector, packed, 2) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(StorageError, match="expected 8"):
        dot_from_blob(vector, b"short", 2)

    with pytest.raises(EmbeddingError, match="zero magnitude"):
        normalize_vector([0.0, 0.0], 2)
    with pytest.raises(EmbeddingError, match="expected 3 dimensions"):
        normalize_vector([1.0, 0.0], 3)
    with pytest.raises(EmbeddingError, match="non-finite"):
        normalize_vector([float("nan"), 1.0], 2)
    with pytest.raises(EmbeddingError, match="numbers, not booleans"):
        normalize_vector([True, False], 2)  # type: ignore[list-item]


def test_invalid_provider_configuration_is_rejected(tmp_path: Path) -> None:
    class NoModel:
        dimensions = 8

        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            return [[1.0] * 8 for _ in texts]

    class BadDimensions:
        model = "bad"

        @property
        def dimensions(self) -> int:
            return 0

        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    for provider in (NoModel(), BadDimensions()):
        with pytest.raises(InvalidInputError, match="embedding provider"):
            Engram(tmp_path / "bad.db", embedder=provider)  # type: ignore[arg-type]


def test_remember_stores_a_normalized_vector(tmp_path: Path) -> None:
    provider = HashingEmbeddingProvider(dimensions=64)
    path = tmp_path / "memory.db"
    with Engram(path, embedder=provider) as instance:
        assert instance.embedding_model == provider.model
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing on Fridays"),
        )

    rows = _embedding_rows(str(path))
    assert len(rows) == 1
    assert rows[0]["model"] == provider.model
    assert rows[0]["dimensions"] == 64
    vector = unpack_vector(rows[0]["vector"], 64)
    assert math.isclose(math.sumprod(vector, vector), 1.0, rel_tol=1e-5)
    assert rows[0]["content_sha256"] == content_sha256(memory.content)


def test_recall_without_a_provider_is_lexical(tmp_path: Path) -> None:
    with Engram(tmp_path / "lexical.db") as instance:
        instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        (result,) = instance.recall("tenant-a", "billing")
        assert result.strategy == "lexical"
        assert result.lexical_score is not None
        assert result.semantic_score is None


def test_revise_replaces_the_vector(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=64)) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        instance.revise(
            "tenant-a",
            memory.id,
            MemoryPatch(content="Alice deploys billing on Mondays"),
            source=Source(kind="conversation", id="s2", quote="Mondays now"),
        )

    rows = _embedding_rows(str(path))
    assert len(rows) == 1
    assert rows[0]["content_sha256"] != content_sha256(memory.content)


def test_revise_skips_the_provider_when_content_is_unchanged(tmp_path: Path) -> None:
    provider = RecordingProvider()
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        assert provider.calls == [1]
        instance.revise("tenant-a", memory.id, MemoryPatch(importance=0.9))
        assert provider.calls == [1]


def test_idempotent_replay_does_not_embed_twice(tmp_path: Path) -> None:
    provider = RecordingProvider()
    evidence = Source(kind="conversation", id="s1", quote="billing")
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        first = instance.remember(
            "tenant-a", "Alice deploys billing", source=evidence, idempotency_key="k"
        )
        second = instance.remember(
            "tenant-a", "Alice deploys billing", source=evidence, idempotency_key="k"
        )
        assert first.id == second.id
        assert provider.calls == [1]


def test_forget_cascades_to_embeddings(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        instance.forget("tenant-a", memory.id)

    assert _embedding_rows(str(path)) == []


def test_embeddings_are_tenant_scoped(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="a", quote="billing"),
        )
        instance.remember(
            "tenant-b",
            "Bob deploys billing",
            source=Source(kind="conversation", id="b", quote="billing"),
        )

    assert len(_embedding_rows(str(path), "tenant-a")) == 1
    assert len(_embedding_rows(str(path), "tenant-b")) == 1


def test_provider_failure_leaves_no_partial_memory(tmp_path: Path) -> None:
    provider = RecordingProvider()
    provider.fail = True
    path = tmp_path / "memory.db"
    with Engram(path, embedder=provider) as instance:
        with pytest.raises(EmbeddingError, match="provider is down"):
            instance.remember(
                "tenant-a",
                "Alice deploys billing",
                source=Source(kind="conversation", id="s1", quote="billing"),
            )
        assert instance.stats("tenant-a").total == 0
        assert instance.stats("tenant-a").evidence == 0
        assert instance.audit("tenant-a") == []

    # The provider failed before the write, so the database contains nothing.
    assert _embedding_rows(str(path)) == []


@pytest.mark.parametrize(
    ("bad_vectors", "message"),
    [
        ([], "returned 0 vectors for 1 inputs"),
        ([[1.0, 0.0, 0.0]], "bad vector at index 0"),
        ([[float("inf"), 0.0]], "non-finite"),
        ([[0.0, 0.0]], "zero magnitude"),
    ],
)
def test_provider_shape_errors_abort_the_write(
    tmp_path: Path,
    bad_vectors: list[list[float]],
    message: str,
) -> None:
    class BadProvider:
        model = "bad-provider"
        dimensions = 2

        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            return bad_vectors

    with Engram(tmp_path / "memory.db", embedder=BadProvider()) as instance:
        with pytest.raises(EmbeddingError, match=message):
            instance.remember(
                "tenant-a",
                "Alice deploys billing",
                source=Source(kind="conversation", id="s1", quote="billing"),
            )
        assert instance.stats("tenant-a").total == 0


def test_backfill_embeds_existing_memories_in_batches(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path) as instance:
        for index in range(5):
            instance.remember(
                "tenant-a",
                f"fact number {index}",
                source=Source(kind="conversation", id=f"s{index}", quote=f"fact {index}"),
            )

    provider = RecordingProvider()
    with Engram(path, embedder=provider) as instance:
        assert instance.embed_pending("tenant-a", batch_size=2) == 5
        assert provider.calls == [2, 2, 1]
        assert instance.embed_pending("tenant-a") == 0

    assert len(_embedding_rows(str(path))) == 5


def test_backfill_can_include_inactive_memories(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        instance.invalidate("tenant-a", memory.id)

    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        assert instance.embed_pending("tenant-a") == 0
        assert instance.embed_pending("tenant-a", include_inactive=True) == 1


def test_backfill_validates_arguments(tmp_path: Path) -> None:
    with (
        Engram(tmp_path / "memory.db") as instance,
        pytest.raises(InvalidStateError, match="no embedding provider"),
    ):
        instance.embed_pending("tenant-a")

    with Engram(
        tmp_path / "with_provider.db", embedder=HashingEmbeddingProvider(dimensions=8)
    ) as instance:
        for batch_size in (0, 257, True, "4"):
            with pytest.raises(InvalidInputError, match="batch_size"):
                instance.embed_pending("tenant-a", batch_size=batch_size)  # type: ignore[arg-type]
        with pytest.raises(InvalidInputError, match="include_inactive"):
            instance.embed_pending("tenant-a", include_inactive=1)  # type: ignore[arg-type]


def test_vectors_are_partitioned_by_model(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    first = HashingEmbeddingProvider(dimensions=64, model="model-a")
    second = HashingEmbeddingProvider(dimensions=64, model="model-b")
    with Engram(path, embedder=first) as instance:
        instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )

    with Engram(path, embedder=second) as instance:
        assert instance.embed_pending("tenant-a") == 1
        result = instance.recall("tenant-a", "billing")[0]
        assert result.strategy == "hybrid"
        assert result.semantic_score is not None

    rows = _embedding_rows(str(path))
    assert {row["model"] for row in rows} == {"model-a", "model-b"}


def test_stale_vector_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=64)) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )

        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "UPDATE memories SET content_sha256 = 'stale' WHERE tenant_id = ? AND id = ?",
                ("tenant-a", memory.id),
            )
            conn.commit()
        finally:
            conn.close()

        result = instance.recall("tenant-a", "billing")[0]
        assert result.strategy == "hybrid"
        assert result.lexical_score is not None
        assert result.semantic_score is None


def test_callable_provider_can_drive_hybrid_recall(tmp_path: Path) -> None:
    def embed(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        matches = any(word in text.casefold() for word in ("billing", "payment") for text in texts)
        return [[1.0, 0.0] if matches else [0.0, 1.0] for _ in texts]

    provider = CallableEmbeddingProvider(model="toy", dimensions=2, embed=embed)
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        billing = instance.remember(
            "tenant-a",
            "Alice deploys the billing service",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        assert instance.recall("tenant-a", "payment", retrieval="lexical") == []
        result = instance.recall("tenant-a", "payment", retrieval="hybrid")[0]
        assert result.memory.id == billing.id
        assert result.semantic_score == pytest.approx(1.0)


def test_source_failure_before_embedding_still_rejected(tmp_path: Path) -> None:
    provider = RecordingProvider()
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        with pytest.raises(InvalidInputError, match="source"):
            instance.remember("tenant-a", "no evidence", source=None)  # type: ignore[arg-type]
        assert provider.calls == []


def test_revise_provider_failure_creates_no_version(tmp_path: Path) -> None:
    provider = RecordingProvider()
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing on Fridays",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        provider.fail = True
        with pytest.raises(EmbeddingError, match="provider is down"):
            instance.revise(
                "tenant-a",
                memory.id,
                MemoryPatch(content="Alice deploys billing on Mondays"),
                source=Source(kind="conversation", id="s2", quote="Mondays"),
            )
        current = instance.get("tenant-a", memory.id)
        assert current.version == 1
        assert current.content == "Alice deploys billing on Fridays"
        assert len(instance.history("tenant-a", memory.id)) == 1
        assert len(instance.evidence("tenant-a", memory.id)) == 1


def test_backfill_keeps_completed_batches_after_a_provider_failure(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path) as instance:
        for index in range(4):
            instance.remember(
                "tenant-a",
                f"fact number {index}",
                source=Source(kind="conversation", id=f"s{index}", quote=f"fact {index}"),
            )

    class FlakyProvider(RecordingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.remaining_good_calls = 1

        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            if self.remaining_good_calls == 0:
                raise RuntimeError("provider is down")
            self.remaining_good_calls -= 1
            return super().embed(texts)

    provider = FlakyProvider()
    with Engram(path, embedder=provider) as instance:
        with pytest.raises(EmbeddingError, match="provider is down"):
            instance.embed_pending("tenant-a", batch_size=2)
        assert instance.stats("tenant-a").total == 4

    assert len(_embedding_rows(str(path))) == 2

    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=64)) as instance:
        assert instance.embed_pending("tenant-a", batch_size=2) == 2

    assert len(_embedding_rows(str(path))) == 4


def test_recall_skips_corrupt_vectors_and_reports_them(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "UPDATE memory_embeddings SET vector = ? WHERE tenant_id = ? AND memory_id = ?",
                (pack_vector([float("nan")] * 32), "tenant-a", memory.id),
            )
            conn.commit()
        finally:
            conn.close()

        response = instance.recall_with_diagnostics("tenant-a", "billing")
        assert response.diagnostics.invalid_vectors == 1
        assert response.diagnostics.stale_vectors == 0
        assert response.diagnostics.degraded is False
        assert [result.memory.id for result in response.results] == [memory.id]
        assert response.results[0].semantic_score is None


def test_embedding_identity_must_match_before_vectors_are_used(tmp_path: Path) -> None:
    from engram import CallableEmbeddingProvider

    def embed(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0] for _ in texts]

    first = CallableEmbeddingProvider(
        model="same-model",
        provider="first",
        revision="1",
        dimensions=2,
        embed=embed,
    )
    second = CallableEmbeddingProvider(
        model="same-model",
        provider="second",
        revision="1",
        dimensions=2,
        embed=embed,
    )
    path = tmp_path / "memory.db"
    with Engram(path, embedder=first) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )

    with Engram(path, embedder=second) as instance:
        response = instance.recall_with_diagnostics("tenant-a", "billing")
        assert response.diagnostics.semantic_candidates == 0
        assert [result.memory.id for result in response.results] == [memory.id]
        assert instance.embed_pending("tenant-a") == 1
        assert instance.recall("tenant-a", "billing")[0].semantic_score == pytest.approx(1.0)


def test_sentence_transformer_provider_wraps_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from engram import SentenceTransformerEmbeddingProvider

    calls: dict[str, object] = {}

    class FakeModel:
        def __init__(self, name: str, **kwargs: object) -> None:
            calls["name"] = name
            calls["init"] = kwargs

        def get_sentence_embedding_dimension(self) -> int:
            return 3

        def encode(self, texts: Sequence[str], **kwargs: object) -> list[list[float]]:
            calls["encode"] = kwargs
            return [[1.0, 0.0, 0.0] for _ in texts]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    provider = SentenceTransformerEmbeddingProvider(
        "fake/mini",
        device="cpu",
        batch_size=7,
        allow_download=False,
        revision="2",
    )
    assert provider.model == "st:fake/mini"
    assert provider.provider == "sentence-transformers"
    assert provider.revision == "2"
    assert provider.dimensions == 3
    assert calls["name"] == "fake/mini"
    assert calls["init"] == {
        "device": "cpu",
        "cache_folder": None,
        "local_files_only": True,
    }
    (vector,) = provider.embed(["hello"])
    assert vector == [1.0, 0.0, 0.0]
    assert calls["encode"] == {
        "batch_size": 7,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }


def test_sentence_transformer_provider_reports_a_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from engram import SentenceTransformerEmbeddingProvider

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingError, match=r"engram-memory\[semantic\]"):
        SentenceTransformerEmbeddingProvider("fake/mini")


def test_sentence_transformer_provider_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from engram import SentenceTransformerEmbeddingProvider

    class FakeModel:
        def __init__(self, name: str, **kwargs: object) -> None:
            pass

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: Sequence[str], **kwargs: object) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    with pytest.raises(ValueError, match="model_name"):
        SentenceTransformerEmbeddingProvider("")
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformerEmbeddingProvider("fake/mini", batch_size=0)
    provider = SentenceTransformerEmbeddingProvider("fake/mini")
    with pytest.raises(EmbeddingError, match="must be text"):
        provider.embed([None])  # type: ignore[list-item]


def test_recall_reports_stale_vectors_without_trusting_them(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with Engram(path, embedder=HashingEmbeddingProvider(dimensions=32)) as instance:
        memory = instance.remember(
            "tenant-a",
            "Alice deploys billing",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        # Simulate a write path that changed content but died before the vector
        # update committed. The vector still exists; its hash no longer matches.
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "UPDATE memories SET content = ?, content_sha256 = ? WHERE id = ?",
                (
                    "Alice deploys billing from the moon",
                    content_sha256("Alice deploys billing from the moon"),
                    memory.id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        response = instance.recall_with_diagnostics("tenant-a", "billing")
        assert response.diagnostics.stale_vectors == 1
        assert response.diagnostics.semantic_candidates == 0
        assert response.diagnostics.invalid_vectors == 0
        assert [result.memory.id for result in response.results] == [memory.id]
        assert response.results[0].semantic_score is None
