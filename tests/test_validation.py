from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from engram import (
    Engram,
    InvalidInputError,
    MemoryPatch,
    Source,
)


def test_invalid_tenant_ids(engram: Engram, source: Callable[..., Source]) -> None:
    for tenant in ("", " leading", "has space", "a" * 65, "tenant/one", "tenant\none"):
        with pytest.raises(InvalidInputError):
            engram.remember(tenant, "fact", source=source("fact"))


def test_namespaced_tenant_ids_are_allowed(engram: Engram, source: Callable[..., Source]) -> None:
    for tenant in ("user:alice", "org.acme", "team_1", "agent-7"):
        memory = engram.remember(tenant, "fact", source=source("fact"))
        assert memory.tenant_id == tenant


def test_invalid_content(engram: Engram, source: Callable[..., Source]) -> None:
    for content in ("", "   ", "\x00hidden", "x" * 100_001):
        with pytest.raises(InvalidInputError):
            engram.remember("tenant-a", content, source=source("quote"))


def test_invalid_tags(engram: Engram, source: Callable[..., Source]) -> None:
    for tags in (
        "string",
        [""],
        ["Bad Tag"],
        ["with/slash"],
        ["a" * 65],
        [f"tag{i}" for i in range(33)],
    ):
        with pytest.raises(InvalidInputError):
            engram.remember("tenant-a", "fact", source=source("fact"), tags=tags)


def test_invalid_metadata(engram: Engram, source: Callable[..., Source]) -> None:
    with pytest.raises(InvalidInputError):
        engram.remember("tenant-a", "fact", source=source("fact"), metadata={"x": object()})
    with pytest.raises(InvalidInputError):
        engram.remember("tenant-a", "fact", source=source("fact"), metadata={"x": float("nan")})
    with pytest.raises(InvalidInputError):
        engram.remember("tenant-a", "fact", source=source("fact"), metadata={"x": "y" * 40_000})


def test_invalid_probabilities(engram: Engram, source: Callable[..., Source]) -> None:
    for importance in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(InvalidInputError):
            engram.remember("tenant-a", "fact", source=source("fact"), importance=importance)
    for confidence in (-0.1, 1.1, float("nan"), "0.5"):
        with pytest.raises(InvalidInputError):
            engram.remember("tenant-a", "fact", source=source("fact"), confidence=confidence)


def test_naive_datetimes_are_rejected(engram: Engram, source: Callable[..., Source]) -> None:
    with pytest.raises(InvalidInputError, match="timezone"):
        engram.remember(
            "tenant-a",
            "fact",
            source=source("fact"),
            occurred_at=datetime(2026, 1, 1),
        )
    with pytest.raises(InvalidInputError, match="timezone"):
        engram.remember(
            "tenant-a",
            "fact",
            source=source("fact"),
            expires_at=datetime(2026, 1, 1),
        )
    with pytest.raises(InvalidInputError, match="timezone"):
        engram.recall("tenant-a", "fact", since=datetime(2026, 1, 1))


def test_invalid_kind_and_mode(engram: Engram, source: Callable[..., Source]) -> None:
    with pytest.raises(InvalidInputError):
        engram.remember("tenant-a", "fact", source=source("fact"), kind="imaginary")
    with pytest.raises(InvalidInputError):
        engram.recall("tenant-a", "fact", mode="some")  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        engram.recall("tenant-a", "fact", kinds="semantic")  # type: ignore[arg-type]


def test_invalid_time_range(engram: Engram) -> None:
    with pytest.raises(InvalidInputError):
        engram.recall(
            "tenant-a",
            "fact",
            since=datetime(2026, 2, 1, tzinfo=UTC),
            until=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_invalid_revision_arguments(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember("tenant-a", "fact", source=source("fact"))
    with pytest.raises(ValidationError):
        MemoryPatch()
    with pytest.raises(ValidationError):
        MemoryPatch(content=None)
    with pytest.raises(InvalidInputError):
        engram.revise("tenant-a", memory.id, MemoryPatch(importance=0.2), reason="")
    with pytest.raises(InvalidInputError):
        engram.revise(
            "tenant-a",
            memory.id,
            MemoryPatch(importance=0.2),
            expected_version=0,
        )
    with pytest.raises(InvalidInputError):
        engram.revise("tenant-a", memory.id, "not a patch")  # type: ignore[arg-type]


def test_invalid_link_relation(engram: Engram, source: Callable[..., Source]) -> None:
    a = engram.remember("tenant-a", "a", source=source("a"))
    b = engram.remember("tenant-a", "b", source=source("b"))
    with pytest.raises(InvalidInputError):
        engram.link("tenant-a", a.id, b.id, relation="related_to")


def test_source_validation() -> None:
    with pytest.raises(ValidationError):
        Source(kind="conversation", id="", quote="quote")
    with pytest.raises(ValidationError):
        Source(kind="conversation", id="id", quote="")
    with pytest.raises(ValidationError):
        Source(kind="telepathy", id="id", quote="quote")  # type: ignore[arg-type]


def test_invalid_limits(engram: Engram) -> None:
    with pytest.raises(InvalidInputError):
        engram.audit("tenant-a", limit=0)
    with pytest.raises(InvalidInputError):
        engram.contradictions("tenant-a", limit=0)
