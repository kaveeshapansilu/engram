from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from engram import Engram, Source


@pytest.fixture
def engram(tmp_path: Path) -> Iterator[Engram]:
    instance = Engram(tmp_path / "memory.db")
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def source() -> Callable[..., Source]:
    def make(
        quote: str,
        *,
        kind: str = "conversation",
        source_id: str | None = None,
        observed_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Source:
        return Source(
            kind=kind,  # type: ignore[arg-type]
            id=source_id or f"src-{uuid4().hex}",
            quote=quote,
            observed_at=observed_at or datetime.now(UTC),
            metadata=metadata or {},
        )

    return make


@pytest.fixture
def remember(engram: Engram, source: Callable[..., Source]) -> Callable[..., Any]:
    sequence = count()

    def make(tenant: str = "tenant-a", content: str = "A remembered fact", **kwargs: Any) -> Any:
        kwargs.setdefault("source", source(content, source_id=f"auto-{next(sequence)}"))
        return engram.remember(tenant, content, **kwargs)

    return make
