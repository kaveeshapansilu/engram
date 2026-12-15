from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from engram import (
    CallableEmbeddingProvider,
    Engram,
    HashingEmbeddingProvider,
    InvalidInputError,
    InvalidStateError,
    MemoryKind,
    Source,
)
from engram.embeddings import reciprocal_rank_fusion


def _engram(path: Path, *, dimensions: int = 128, model: str | None = None) -> Engram:
    return Engram(
        path,
        embedder=HashingEmbeddingProvider(dimensions=dimensions, model=model),
    )


def _source(label: str) -> Source:
    return Source(kind="conversation", id=f"src-{label}", quote=label)


def test_rrf_agrees_on_shared_results() -> None:
    scores = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "d", "a"],
        ]
    )
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["b"] > scores["a"] > scores["c"]
    assert scores["d"] == pytest.approx(1 / 62)


def test_rrf_dedupes_within_a_ranking_and_validates_k() -> None:
    scores = reciprocal_rank_fusion([["a", "a", "b"]])
    assert scores.keys() == {"a", "b"}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    for k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="k must be a positive integer"):
            reciprocal_rank_fusion([["a"]], k=k)  # type: ignore[arg-type]


def test_hybrid_finds_what_lexical_misses(tmp_path: Path) -> None:
    with _engram(tmp_path / "memory.db") as instance:
        memory = instance.remember(
            "tenant-a",
            "The kubernetes cluster upgrade happens on Friday",
            source=_source("cluster upgrade"),
            tags=["ops"],
        )

        assert instance.recall("tenant-a", "kubernetse", retrieval="lexical") == []

        (result,) = instance.recall("tenant-a", "kubernetse")
        assert result.memory.id == memory.id
        assert result.strategy == "hybrid"
        assert result.lexical_score is None
        assert result.semantic_score is not None
        assert result.semantic_score > 0.0


def test_hybrid_keeps_lexical_scores_for_matches(tmp_path: Path) -> None:
    with _engram(tmp_path / "memory.db") as instance:
        instance.remember(
            "tenant-a",
            "The deploy window is Friday",
            source=_source("deploy window"),
        )
        (result,) = instance.recall("tenant-a", "deploy window")
        assert result.lexical_score is not None
        assert result.semantic_score is not None
        assert result.score > 0.0


def test_hybrid_respects_tenant_and_filters(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with _engram(path) as instance:
        invalidated = instance.remember(
            "tenant-a",
            "The kubernetes cluster upgrade happens on Friday",
            source=_source("cluster upgrade"),
            tags=["ops"],
        )
        expired = instance.remember(
            "tenant-a",
            "The kubernetes control plane rotates certificates",
            source=_source("control plane"),
            tags=["ops"],
            expires_at=datetime.now(UTC) - timedelta(days=1),
        )
        other_kind = instance.remember(
            "tenant-b",
            "The kubernetes dashboard lives in Grafana",
            kind=MemoryKind.EPISODIC,
            source=_source("dashboard"),
            tags=["observability"],
        )
        instance.invalidate("tenant-a", invalidated.id)

        assert instance.recall("tenant-a", "kubernetse") == []
        assert [
            r.memory.id for r in instance.recall("tenant-a", "kubernetse", include_inactive=True)
        ] == [invalidated.id]
        assert [
            r.memory.id for r in instance.recall("tenant-a", "kubernetse", include_expired=True)
        ] == [expired.id]
        assert instance.recall("tenant-b", "kubernetse")[0].memory.id == other_kind.id
        assert instance.recall("tenant-b", "kubernetse", kinds=[MemoryKind.SEMANTIC]) == []
        assert instance.recall("tenant-b", "kubernetse", tags=["operations"]) == []
        assert [
            r.memory.id for r in instance.recall("tenant-b", "kubernetse", tags=["observability"])
        ] == [other_kind.id]


def test_min_similarity_drops_weak_semantic_candidates(tmp_path: Path) -> None:
    with _engram(tmp_path / "memory.db") as instance:
        instance.remember(
            "tenant-a",
            "The kubernetes cluster upgrade happens on Friday",
            source=_source("cluster upgrade"),
        )
        assert instance.recall("tenant-a", "kubernetse", min_similarity=0.99) == []
        assert instance.recall("tenant-a", "kubernetse", min_similarity=0.0)

        for value in (2.0, -2.0, float("nan"), True, "0.5"):
            with pytest.raises(InvalidInputError, match="min_similarity"):
                instance.recall("tenant-a", "kubernetse", min_similarity=value)  # type: ignore[arg-type]


def test_hybrid_rejects_unknown_retrieval_mode(tmp_path: Path) -> None:
    with (
        _engram(tmp_path / "memory.db") as instance,
        pytest.raises(InvalidInputError, match="retrieval"),
    ):
        instance.recall("tenant-a", "tea", retrieval="vector")  # type: ignore[arg-type]


def test_lexical_ranking_is_unchanged_by_an_embedder(tmp_path: Path) -> None:
    corpus = [
        "Alice deploys the billing service to Fly.io",
        "Bob deploys a Rust service to AWS",
        "The billing dashboard lives in Grafana",
        "Alice writes Python services for the platform team",
    ]
    plain_path = tmp_path / "plain.db"
    with Engram(plain_path) as plain:
        for index, content in enumerate(corpus):
            plain.remember("tenant-a", content, source=_source(f"plain-{index}"))
        plain_ids = [result.memory.content for result in plain.recall("tenant-a", "billing deploy")]

    with _engram(tmp_path / "hybrid.db") as hybrid:
        for index, content in enumerate(corpus):
            hybrid.remember("tenant-a", content, source=_source(f"hybrid-{index}"))
        hybrid_ids = [
            result.memory.content
            for result in hybrid.recall("tenant-a", "billing deploy", retrieval="lexical")
        ]
        assert hybrid_ids == plain_ids

        for result in hybrid.recall("tenant-a", "billing deploy"):
            assert result.strategy == "hybrid"


def test_hybrid_access_tracking_counts_returned_results(tmp_path: Path) -> None:
    with _engram(tmp_path / "memory.db") as instance:
        memory = instance.remember(
            "tenant-a",
            "The kubernetes cluster upgrade happens on Friday",
            source=_source("cluster upgrade"),
        )
        results = instance.recall("tenant-a", "kubernetse")
        assert [result.memory.id for result in results] == [memory.id]
        assert instance.get("tenant-a", memory.id).access_count == 1

        instance.recall("tenant-a", "kubernetse", track_access=False)
        assert instance.get("tenant-a", memory.id).access_count == 1


def test_provider_failure_during_recall_degrades_to_lexical(tmp_path: Path) -> None:
    class ToggleProvider:
        model = "toggle"
        dimensions = 4
        fail = False

        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            if self.fail:
                raise RuntimeError("down")
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    provider = ToggleProvider()
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        memory = instance.remember("tenant-a", "billing fact", source=_source("billing"))
        provider.fail = True
        response = instance.recall_with_diagnostics("tenant-a", "billing")
        assert response.diagnostics.degraded is True
        assert response.diagnostics.strategy == "lexical"
        assert response.diagnostics.degradation_reason is not None
        assert [result.memory.id for result in response.results] == [memory.id]
        assert instance.get("tenant-a", memory.id).access_count == 1


def test_rrf_weights_shift_rankings_without_rescaling_scores() -> None:
    scores = reciprocal_rank_fusion(
        [["lexical-first"], ["semantic-first"]],
        weights=[1.0, 0.5],
    )
    assert scores["lexical-first"] == pytest.approx(1 / 61)
    assert scores["semantic-first"] == pytest.approx(0.5 / 61)
    assert scores["lexical-first"] > scores["semantic-first"]

    for weights in ([1.0], [1.0, -1.0], [1.0, float("nan")], [1.0, True]):
        with pytest.raises(ValueError, match="weights"):
            reciprocal_rank_fusion([["a"], ["b"]], weights=weights)  # type: ignore[arg-type]


def test_exact_identifier_beats_a_prefix_neighbour(tmp_path: Path) -> None:
    def source(label: str) -> Source:
        return Source(kind="conversation", id=label, quote=label)

    with Engram(tmp_path / "memory.db") as instance:
        exact = instance.remember(
            "tenant-a",
            "service42 runs in region one",
            source=source("exact"),
        )
        prefix = instance.remember(
            "tenant-a",
            "service420 runs in region two",
            source=source("prefix"),
        )

        results = instance.recall("tenant-a", "service42", retrieval="lexical")
        assert [result.memory.id for result in results[:2]] == [exact.id, prefix.id]


def test_semantic_retrieval_skips_the_lexical_candidates(tmp_path: Path) -> None:
    def embed(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        match = any("billing" in text.casefold() or "payment" in text.casefold() for text in texts)
        return [[1.0, 0.0] if match else [0.0, 1.0] for _ in texts]

    provider = CallableEmbeddingProvider(model="toy", dimensions=2, embed=embed)
    with Engram(tmp_path / "memory.db", embedder=provider) as instance:
        billing = instance.remember(
            "tenant-a",
            "Alice deploys the billing service",
            source=Source(kind="conversation", id="s1", quote="billing"),
        )
        instance.remember(
            "tenant-a",
            "The office coffee machine is broken",
            source=Source(kind="conversation", id="s2", quote="coffee"),
        )

        assert instance.recall("tenant-a", "payment", retrieval="lexical") == []
        (result,) = instance.recall("tenant-a", "payment", retrieval="semantic")
        assert result.memory.id == billing.id
        assert result.strategy == "semantic"
        assert result.lexical_score is None
        assert result.semantic_score == pytest.approx(1.0)


def test_semantic_retrieval_requires_a_provider(tmp_path: Path) -> None:
    with (
        Engram(tmp_path / "memory.db") as instance,
        pytest.raises(InvalidStateError, match="semantic"),
    ):
        instance.recall("tenant-a", "billing", retrieval="semantic")


def test_batch_dot_scores_matches_the_canonical_score() -> None:
    pytest.importorskip("numpy")
    from engram.embeddings import (
        VECTOR_SCORE_ERROR_BOUND,
        batch_dot_scores,
        normalize_vector,
        pack_vector,
        stored_vector_similarity,
    )

    query = normalize_vector([0.1, -0.4, 0.9, 0.2, 0.7], 5)
    vectors = [
        normalize_vector([0.3, 0.1, -0.8, 0.5, 0.2], 5),
        normalize_vector([-0.9, 0.2, 0.1, 0.3, 0.1], 5),
        normalize_vector([0.2, 0.6, 0.4, -0.7, 0.1], 5),
    ]
    blobs = [pack_vector(vector) for vector in vectors]
    scores = batch_dot_scores(query, blobs, 5)
    assert scores is not None
    for blob, score in zip(blobs, scores, strict=True):
        canonical = stored_vector_similarity(query, blob, 5)
        assert canonical is not None
        assert score == pytest.approx(canonical, abs=VECTOR_SCORE_ERROR_BOUND)


def test_batch_dot_scores_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    import engram.embeddings as embeddings

    monkeypatch.setattr(embeddings, "_NP", None)
    monkeypatch.setattr(embeddings, "_NP_CHECKED", True)
    assert embeddings.numpy_available() is False
    assert embeddings.batch_dot_scores((1.0, 0.0), [b"\x00" * 8], 2) is None


def test_hybrid_ranking_is_the_same_without_numpy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _engram(tmp_path / "memory.db") as instance:
        for index in range(40):
            instance.remember(
                "tenant-a",
                f"service{index:03d} runs on platform{index % 4} in region{index % 5}",
                source=_source(f"service{index:03d}"),
            )
        queries = ["service007 platform3", "service021 region1", "service039", "platform2 region4"]
        with_numpy = {
            query: [
                (result.memory.id, result.semantic_score)
                for result in instance.recall("tenant-a", query, track_access=False)
            ]
            for query in queries
        }

        import engram.embeddings as embeddings

        monkeypatch.setattr(embeddings, "_NP", None)
        monkeypatch.setattr(embeddings, "_NP_CHECKED", True)
        for query in queries:
            without = instance.recall("tenant-a", query, track_access=False)
            assert [(result.memory.id, result.semantic_score) for result in without] == (
                with_numpy[query]
            )
