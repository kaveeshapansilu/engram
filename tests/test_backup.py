from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from engram import Engram, InvalidInputError, Source


def _remember(engram: Engram, source: Callable[..., Source], content: str, source_id: str) -> str:
    return engram.remember("tenant-a", content, source=source(content, source_id=source_id)).id


def test_backup_is_a_consistent_snapshot(
    engram: Engram, source: Callable[..., Source], tmp_path: Path
) -> None:
    first = _remember(engram, source, "Billing deploys on Fridays", "note-1")

    path = engram.backup(tmp_path / "snapshot.db")
    _remember(engram, source, "Analytics lives in us-east-1", "note-2")

    with Engram(path) as restored:
        assert restored.stats("tenant-a").total == 1
        assert restored.get("tenant-a", first).content == "Billing deploys on Fridays"
        assert restored.evidence("tenant-a", first)[0].quote == "Billing deploys on Fridays"
        assert restored.ping() is True
        assert restored.schema_version == engram.schema_version


def test_backup_does_not_overwrite_an_existing_file(engram: Engram, tmp_path: Path) -> None:
    destination = tmp_path / "exists.db"
    destination.write_text("do not lose me")

    with pytest.raises(InvalidInputError, match="already exists"):
        engram.backup(destination)

    assert destination.read_text() == "do not lose me"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_backup_file_is_not_world_readable(engram: Engram, tmp_path: Path) -> None:
    destination = engram.backup(tmp_path / "private.db")

    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_backup_refuses_the_live_database(engram: Engram, tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="live database"):
        engram.backup(engram.path)


def test_restore_is_a_file_swap(
    engram: Engram, source: Callable[..., Source], tmp_path: Path
) -> None:
    memory_id = _remember(engram, source, "Billing deploys on Fridays", "note-1")
    backup = engram.backup(tmp_path / "snapshot.db")
    _remember(engram, source, "Added after the snapshot", "note-2")
    live = Path(engram.path)
    staging = tmp_path / "restored.db"
    shutil.copyfile(backup, staging)

    engram.close()
    shutil.copyfile(staging, live)

    with Engram(live) as restored:
        assert restored.stats("tenant-a").total == 1
        assert restored.get("tenant-a", memory_id).content == "Billing deploys on Fridays"


def test_an_in_memory_database_can_be_backed_up(tmp_path: Path) -> None:
    with Engram(":memory:") as engram:
        engram.remember(
            "tenant-a",
            "Working memory cat",
            source=Source(
                kind="conversation",
                id="note-1",
                quote="Working memory cat",
                observed_at=datetime(2026, 12, 15, tzinfo=UTC),
            ),
        )
        path = engram.backup(tmp_path / "copy.db")

    with Engram(path) as restored:
        assert restored.stats("tenant-a").total == 1
