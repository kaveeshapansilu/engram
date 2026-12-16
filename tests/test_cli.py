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


def test_cli_help_shows_logo_commands_and_examples(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "Local-first memory infrastructure for AI agents." in out
    assert "Usage" in out
    assert "Get started" in out
    for command in (
        "remember",
        "recall",
        "get",
        "explain",
        "stats",
        "health",
        "maintenance",
        "backup",
        "context",
        "predict",
        "doctor",
    ):
        assert command in out
    assert "\x1b[" not in out


def test_cli_subcommand_help_still_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["remember", "--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: engram remember" in out
    assert "--source-id" in out


def test_cli_version_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    from engram import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"engram {__version__}"


def test_cli_doctor_is_read_only_when_database_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "nested" / "engram.db"

    assert main(["--db", str(missing), "doctor"]) == 0
    out = capsys.readouterr().out
    assert "version" in out
    assert "python" in out
    assert "platform" in out
    assert "sqlite" in out
    assert "FTS5" in out
    assert "not found" in out
    assert "not checked" in out
    assert not missing.exists()
    assert not missing.parent.exists()

    assert main(["--db", str(missing), "--json", "doctor"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["database"]["exists"] is False
    assert payload["database"]["readable"] is False
    assert payload["database"]["schema_version"] is None
    assert payload["schema"]["latest"] >= 1
    assert payload["sqlite"]["fts5"] is True
    assert set(payload["adapters"]) == {"fast", "mcp", "semantic", "server"}
    assert not missing.exists()


def test_cli_doctor_reports_existing_database_and_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    assert main(["--db", db, "doctor"]) == 0
    out = capsys.readouterr().out
    assert "(readable)" in out
    assert "current" in out
    assert "All checks passed." in out

    assert main(["--db", db, "--json", "doctor"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["database"]["readable"] is True
    assert payload["database"]["schema_version"] == payload["schema"]["latest"]
    assert payload["python"]["implementation"]
    assert payload["platform"]


def test_cli_doctor_flags_schema_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import engram.cli as engram_cli

    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    monkeypatch.setattr(engram_cli, "latest_schema_version", lambda: 999)
    assert main(["--db", db, "doctor"]) == 0
    assert "migrated on next open" in capsys.readouterr().out

    monkeypatch.setattr(engram_cli, "latest_schema_version", lambda: 1)
    assert main(["--db", db, "doctor"]) == 1
    out = capsys.readouterr().out
    assert "newer than this CLI supports" in out
    assert "Some checks failed." in out


def test_cli_doctor_does_not_initialize_empty_database_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "empty.db"
    db.write_bytes(b"")

    assert main(["--db", str(db), "doctor"]) == 0
    out = capsys.readouterr().out
    assert "no Engram schema" in out
    assert db.read_bytes() == b""


def test_cli_doctor_rejects_a_directory_database_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--db", str(tmp_path), "doctor"]) == 1
    out = capsys.readouterr().out
    assert "is a directory" in out


def test_cli_doctor_reports_adapter_availability(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import engram.cli as engram_cli

    monkeypatch.setattr(engram_cli, "_module_available", lambda name: name == "numpy")
    assert main(["--db", str(tmp_path / "nodb.db"), "--json", "doctor"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["adapters"] == {
        "fast": True,
        "mcp": False,
        "semantic": False,
        "server": False,
    }


def test_cli_color_respects_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert main(["--db", db, "doctor"]) == 0
    assert "\x1b[" in capsys.readouterr().out

    monkeypatch.setenv("NO_COLOR", "1")
    assert main(["--db", db, "doctor"]) == 0
    assert "\x1b[" not in capsys.readouterr().out


def test_cli_json_output_ignores_forced_color(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert main(["--db", db, "--tenant", "tenant-a", "--json", "health"]) == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    assert json.loads(out)["active"] == 1

    assert main(["--db", db, "--json", "doctor"]) == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    json.loads(out)


def test_cli_health_human_output_is_readable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _db(tmp_path)
    assert _remember(db) == 0
    capsys.readouterr()

    assert main(["--db", db, "--tenant", "tenant-a", "health"]) == 0
    out = capsys.readouterr().out
    assert "engram health" in out
    assert "tenant tenant-a" in out
    assert "unresolved contradictions" in out
    assert "No memories for this tenant yet" not in out

    assert main(["--db", db, "--tenant", "tenant-b", "health"]) == 0
    empty = capsys.readouterr().out
    assert "No memories for this tenant yet" in empty
    assert "\x1b[" not in empty
