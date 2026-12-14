from __future__ import annotations

import math
import unicodedata

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from engram import CycleError, Engram, InvalidQueryError, Source
from engram.embeddings import HashingEmbeddingProvider
from engram.models import normalize_tags
from engram.retrieval import extract_terms

SETTINGS = settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@given(st.text(max_size=120))
@SETTINGS
def test_arbitrary_query_text_cannot_break_fts(query: str) -> None:
    engram = Engram(":memory:")
    try:
        if not extract_terms(query):
            try:
                engram.recall("tenant-a", query)
            except InvalidQueryError:
                pass
            else:
                raise AssertionError("punctuation-only query should be rejected")
        else:
            assert engram.recall("tenant-a", query) == []
    finally:
        engram.close()


@given(
    st.text(min_size=1, max_size=120).filter(
        lambda value: bool(value.strip()) and "\x00" not in value
    )
)
@SETTINGS
def test_content_round_trips_after_normalization(content: str) -> None:
    engram = Engram(":memory:")
    try:
        memory = engram.remember(
            "tenant-a",
            content,
            source=Source(kind="manual", id="prop", quote="source"),
        )
        expected = unicodedata.normalize("NFC", content).strip()
        assert engram.get("tenant-a", memory.id).content == expected
    finally:
        engram.close()


@given(
    st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789._:-",
            min_size=1,
            max_size=30,
        ).filter(lambda value: value[0].isalnum() and value[-1].isalnum()),
        max_size=10,
    )
)
@SETTINGS
def test_tag_normalization_is_idempotent(tags: list[str]) -> None:
    once = normalize_tags(tags)
    assert normalize_tags(once) == once


@given(
    st.lists(
        st.tuples(st.integers(min_value=0, max_value=7), st.integers(min_value=0, max_value=7)),
        max_size=15,
    )
)
@SETTINGS
def test_cycle_rejections_never_create_links(pairs: list[tuple[int, int]]) -> None:
    engram = Engram(":memory:")
    try:
        memories = [
            engram.remember(
                "tenant-a",
                f"node {index}",
                source=Source(kind="manual", id=f"node-{index}", quote=f"node {index}"),
            )
            for index in range(8)
        ]
        expected = 0
        for left, right in pairs:
            source = memories[left]
            target = memories[right]
            try:
                created = engram.link("tenant-a", source.id, target.id)
            except CycleError:
                continue
            if created:
                expected += 1
        assert engram.stats("tenant-a").dependencies == expected
    finally:
        engram.close()


@given(st.text(max_size=120))
@SETTINGS
def test_hashing_vectors_are_deterministic_and_unit_length(text: str) -> None:
    provider = HashingEmbeddingProvider(dimensions=8)
    (vector,) = provider.embed([text])
    assert vector == provider.embed([text])[0]
    assert len(vector) == 8
    assert math.isclose(math.sumprod(vector, vector), 1.0, rel_tol=1e-5)
