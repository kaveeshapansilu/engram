from __future__ import annotations

import json
from pathlib import Path

import pytest

from engram.cli import main


def _db(tmp_path: Path) -> str:
    return str(tmp_path / "cli.db")


def _remember(db: str, tenant: str = "tenant-a", content: str = "Billing is weekly") -> int:
    return main(
        [
            "--db",
            db,
            "--tenant",
            tenant,
            "remember",
            content,
            "--source-id",
            "note-1",
            "--quote",
            content,
        ]
    )


def test_cli_remember_then_recall(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = _db(tmp_path)

    assert _remember(db) == 0
    capsys.readouterr()
    assert main(["--db", db, "--tenant", "tenant-a", "--json", "recall", "billing"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["memory"]["content"] == "Billing is weekly"
    assert payload[0]["evidence"][0]["quote"] == "Billing is weekly"


def test_cli_recall_respects_tenants(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    assert main(["--db", db, "--tenant", "tenant-b", "--json", "recall", "billing"]) == 0

    assert json.loads(capsys.readouterr().out) == []


def test_cli_get_missing_returns_a_safe_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--db", _db(tmp_path), "--tenant", "tenant-a", "get", "mem_missing"])

    captured = capsys.readouterr()
    assert code == 2
    assert "does not exist" in captured.err
    assert "Traceback" not in captured.err


def test_cli_rejects_missing_provenance(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--db", _db(tmp_path), "remember", "A fact"])

    assert exc.value.code == 2


def test_cli_context_prints_text_and_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _db(tmp_path)
    assert _remember(db, content="The billing database is in eu-west-1") == 0
    capsys.readouterr()

    code = main(
        [
            "--db",
            db,
            "--tenant",
            "tenant-a",
            "context",
            "billing database",
            "--budget",
            "200",
            "--counter",
            "whitespace",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "eu-west-1" in captured.out
    assert "exact=False" in captured.err


def test_cli_stats_and_health_are_machine_readable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    assert main(["--db", db, "--tenant", "tenant-a", "--json", "stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["total"] == 1

    assert main(["--db", db, "--tenant", "tenant-a", "--json", "health"]) == 0
    health = json.loads(capsys.readouterr().out)
    assert health["active"] == 1


def test_cli_maintenance_is_a_dry_run_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    assert (
        main(
            [
                "--db",
                db,
                "--tenant",
                "tenant-a",
                "--json",
                "maintenance",
                "--archive-after-days",
                "1",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    assert report["proposals"] == []


def test_cli_backup_writes_a_restorable_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from engram import Engram

    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()
    target = tmp_path / "snapshot.db"

    code = main(["--db", db, "backup", "--to", str(target)])

    assert code == 0
    assert str(target) in capsys.readouterr().out
    with Engram(target) as restored:
        assert restored.stats("tenant-a").total == 1
