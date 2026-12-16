"""SQLite connection management, pragmas and schema migrations."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from threading import RLock
from typing import NamedTuple

from engram.errors import ConflictError, StorageError
from engram.models import to_db_timestamp, utc_now

MIGRATION_RE = re.compile(r"^(?P<version>\d{3})_(?P<name>[a-z0-9_]+)\.sql$")


class Migration(NamedTuple):
    version: int
    name: str
    sql: str


def _discover_migrations() -> list[Migration]:
    root: Traversable = files("engram").joinpath("migrations")
    migrations: list[Migration] = []
    for entry in root.iterdir():
        match = MIGRATION_RE.fullmatch(entry.name)
        if not match or not entry.is_file():
            continue
        migrations.append(
            Migration(
                version=int(match.group("version")),
                name=match.group("name"),
                sql=entry.read_text(encoding="utf-8"),
            )
        )
    migrations.sort(key=lambda migration: migration.version)
    versions = [migration.version for migration in migrations]
    if versions != list(range(1, len(migrations) + 1)):
        raise StorageError(f"migration files must be numbered contiguously from 001: {versions}")
    return migrations


def latest_schema_version() -> int:
    """Highest migration number bundled with this install."""
    migrations = _discover_migrations()
    return migrations[-1].version if migrations else 0


class Database:
    """Owns one SQLite connection and serializes access to it.

    SQLite has one writer at a time anyway. A process-wide lock keeps the API
    predictable while WAL still lets other processes read the same file.
    """

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5_000) -> None:
        if not isinstance(busy_timeout_ms, int) or busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be a non-negative integer")

        self._path = str(path)
        self._lock = RLock()

        if self._path != ":memory:":
            database_path = Path(self._path).expanduser()
            if database_path.is_dir():
                raise StorageError(f"database path is a directory: {database_path}")
            try:
                database_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise StorageError(
                    f"could not create the database directory {database_path.parent}: {exc}"
                ) from exc
            self._path = str(database_path)

        try:
            self._conn = sqlite3.connect(
                self._path,
                timeout=busy_timeout_ms / 1_000,
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"could not open database {self._path!r}: {exc}") from exc

        self._conn.row_factory = sqlite3.Row
        self._configure(busy_timeout_ms)
        self._verify_fts5()
        self._migrate()

    @property
    def path(self) -> str:
        return self._path

    def _configure(self, busy_timeout_ms: int) -> None:
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            # Deleted memory text should not linger in free pages.
            self._conn.execute("PRAGMA secure_delete = ON")
        except sqlite3.Error as exc:
            self._conn.close()
            raise StorageError(f"could not configure SQLite: {exc}") from exc

    def _verify_fts5(self) -> None:
        try:
            self._conn.execute("CREATE VIRTUAL TABLE temp.fts5_probe USING fts5(x)")
            self._conn.execute("DROP TABLE temp.fts5_probe")
        except sqlite3.Error as exc:
            self._conn.close()
            raise StorageError(
                "this SQLite build does not support FTS5, which Engram needs for recall"
            ) from exc

    def _migrate(self) -> None:
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version    INTEGER PRIMARY KEY,
                    name       TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(row["version"])
                for row in self._conn.execute("SELECT version FROM schema_migrations")
            }
        except sqlite3.Error as exc:
            self._conn.close()
            raise StorageError(f"could not read schema migrations: {exc}") from exc

        try:
            migrations = _discover_migrations()
        except StorageError:
            self._conn.close()
            raise
        latest = migrations[-1].version if migrations else 0
        if applied:
            highest = max(applied)
            if highest > latest:
                self._conn.close()
                raise StorageError(
                    f"database schema version {highest} is newer than this Engram knows about "
                    f"({latest}); upgrade Engram before opening it"
                )
            if applied != set(range(1, highest + 1)):
                self._conn.close()
                raise StorageError("database migration history is not contiguous")

        for migration in migrations:
            if migration.version in applied:
                continue
            # DDL is transactional in SQLite. Put the migration and its bookkeeping
            # in one script so a failed migration cannot leave a half-built schema.
            applied_at = to_db_timestamp(utc_now())
            script = (
                "BEGIN IMMEDIATE;\n"
                f"{migration.sql}\n"
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES "
                f"({migration.version}, '{migration.name}', '{applied_at}');\n"
                "COMMIT;"
            )
            try:
                self._conn.executescript(script)
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.rollback()
                self._conn.close()
                raise StorageError(
                    f"migration {migration.version:03d}_{migration.name} failed: {exc}"
                ) from exc

    def schema_version(self) -> int:
        with self.read() as conn:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations")
            return int(row.fetchone()["version"])

    def _rollback(self) -> None:
        if self._conn.in_transaction:
            with suppress(sqlite3.Error):
                self._conn.execute("ROLLBACK")

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
            except sqlite3.Error as exc:
                raise StorageError(f"storage read failed: {exc}") from exc

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield self._conn
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                self._rollback()
                raise ConflictError(f"storage integrity check failed: {exc}") from exc
            except sqlite3.Error as exc:
                self._rollback()
                raise StorageError(f"storage write failed: {exc}") from exc
            except BaseException:
                self._rollback()
                raise

    def ping(self) -> bool:
        """One trivial query. Raises StorageError if the connection is unusable."""
        with self.read() as conn:
            row = conn.execute("SELECT 1").fetchone()
            return row is not None and int(row[0]) == 1

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                raise StorageError(f"could not close database: {exc}") from exc

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
