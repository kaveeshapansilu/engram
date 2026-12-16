"""Command line access to an Engram database.

The CLI is a local operator tool. It runs with the authority of the OS user who
invoked it, so ``--tenant`` is trusted here. The HTTP service does not work that
way: it derives the tenant from an authenticated principal and ignores a tenant
supplied by the caller.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote

from pydantic import ValidationError

from engram import __version__
from engram.context import (
    CallableTokenCounter,
    ContextFormat,
    ContextPolicy,
    EstimatedTokenCounter,
)
from engram.db import latest_schema_version
from engram.engine import Engram
from engram.errors import EngramError
from engram.maintenance import RetentionPolicy
from engram.models import EvidenceKind, MemoryKind, Source

DEFAULT_DB = "engram.db"
DEFAULT_TENANT = "local"

_LOGO = """\
       #####
   ############
   #####    ##
 ##     #######
 #  ########
 ##   ##  #####
 #     #######
      ####"""

_COMMANDS: tuple[tuple[str, str], ...] = (
    ("remember", "store one memory with evidence"),
    ("recall", "search memories"),
    ("get", "read one memory"),
    ("explain", "show evidence, history, links and audit"),
    ("stats", "count memories by status and kind"),
    ("health", "count expired, stale and duplicate memories"),
    ("maintenance", "preview or apply maintenance"),
    ("backup", "write a consistent SQLite snapshot"),
    ("context", "pack a token-budgeted context block"),
    ("predict", "pack context using predictive recall"),
    ("doctor", "check runtime, database and optional extras"),
)

_ADAPTERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fast", ("numpy",)),
    ("mcp", ("mcp",)),
    ("semantic", ("sentence_transformers",)),
    ("server", ("fastapi", "uvicorn")),
)


class _Style:
    """Minimal ANSI styling that falls back to plain text."""

    _RESET = "\x1b[0m"

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"{code}{text}{self._RESET}" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("\x1b[1m", text)

    def dim(self, text: str) -> str:
        return self._wrap("\x1b[2m", text)

    def red(self, text: str) -> str:
        return self._wrap("\x1b[31m", text)

    def green(self, text: str) -> str:
        return self._wrap("\x1b[32m", text)

    def yellow(self, text: str) -> str:
        return self._wrap("\x1b[33m", text)


def _supports_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") not in (None, "", "0"):
        return True
    if os.environ.get("TERM", "") == "dumb":
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError):
        return False


def _style(stream: TextIO) -> _Style:
    return _Style(_supports_color(stream))


def _glyphs(stream: TextIO) -> dict[str, str]:
    encoding = (getattr(stream, "encoding", None) or "").lower()
    if "utf" in encoding:
        return {"ok": "✓", "warn": "!", "fail": "✗", "info": "·"}
    return {"ok": "+", "warn": "!", "fail": "x", "info": "-"}


def _color(style: _Style, level: str, text: str) -> str:
    if level == "ok":
        return style.green(text)
    if level == "warn":
        return style.yellow(text)
    if level == "fail":
        return style.red(text)
    return style.dim(text)


def _print_rows(style: _Style, stream: TextIO, rows: list[tuple[str, str, str]]) -> None:
    glyphs = _glyphs(stream)
    width = max((len(label) for _, label, _ in rows), default=0)
    for level, label, value in rows:
        indicator = _color(style, level, glyphs[level])
        print(f"  {indicator}  {style.dim(label.ljust(width))}  {value}", file=stream)


def _print_help(stream: TextIO) -> None:
    style = _style(stream)
    print(f"{style.bold('Engram')} {__version__}", file=stream)
    print("Local-first memory infrastructure for AI agents.", file=stream)
    print(file=stream)
    for line in _LOGO.splitlines():
        print(f"  {style.dim(line)}", file=stream)
    print(file=stream)
    print(style.bold("Usage"), file=stream)
    print("  engram [--db PATH] [--tenant ID] [--json] <command> [options]", file=stream)
    print(file=stream)
    print(style.bold("Commands"), file=stream)
    width = max(len(name) for name, _ in _COMMANDS)
    for name, summary in _COMMANDS:
        print(f"  {style.bold(name.ljust(width))}  {style.dim(summary)}", file=stream)
    print(file=stream)
    print(style.bold("Options"), file=stream)
    options = (
        ("--db PATH", f"SQLite path (default: $ENGRAM_DB or {DEFAULT_DB})"),
        ("--tenant ID", "tenant id; trusted because this is a local command"),
        ("--json", "machine-readable output"),
        ("-h, --help", "show this help and exit"),
        ("--version", "show the version and exit"),
    )
    width = max(len(flag) for flag, _ in options)
    for flag, summary in options:
        print(f"  {flag.ljust(width)}  {style.dim(summary)}", file=stream)
    print(file=stream)
    print(style.bold("Get started"), file=stream)
    print(
        '  engram remember "Billing deploys on Fridays" --source-id chat-1',
        file=stream,
    )
    print('  engram recall "billing deploy"', file=stream)
    print("  engram doctor", file=stream)
    print(file=stream)
    print(style.dim("Run 'engram <command> --help' for command options."), file=stream)


class _Parser(argparse.ArgumentParser):
    def print_help(self, file: Any = None) -> None:
        if self.prog == "engram":
            _print_help(file or sys.stdout)
        else:
            super().print_help(file)


def _json(value: Any) -> None:
    def default(item: Any) -> Any:
        if hasattr(item, "model_dump"):
            return item.model_dump(mode="json")
        if isinstance(item, datetime):
            return item.isoformat()
        raise TypeError(f"cannot serialize {type(item).__name__}")

    print(json.dumps(value, indent=2, sort_keys=True, default=default))


def _print_memory(memory: Any) -> None:
    print(f"{memory.id}  {memory.status.value}  v{memory.version}  {memory.kind.value}")
    print(memory.content)


def _print_recall(results: Any) -> None:
    if not results:
        print("no matches")
        return
    for index, result in enumerate(results, start=1):
        print(f"{index}. {result.memory.id}  score={result.score:.6f}  {result.memory.kind.value}")
        print(f"   {result.memory.content}")
        for evidence in result.evidence:
            print(f'   evidence {evidence.trust}:{evidence.source_id} "{evidence.quote}"')


def _source(args: argparse.Namespace) -> Source:
    quote = args.quote if args.quote is not None else args.content
    return Source(
        kind=args.source_kind,
        id=args.source_id,
        quote=quote,
        observed_at=datetime.now(UTC),
    )


def _remember(engram: Engram, args: argparse.Namespace) -> int:
    memory = engram.remember(
        args.tenant,
        args.content,
        source=_source(args),
        kind=args.kind,
        tags=tuple(args.tag or ()),
        importance=args.importance,
        confidence=args.confidence,
        idempotency_key=args.idempotency_key,
        actor="cli",
    )
    if args.json:
        _json(memory)
    else:
        _print_memory(memory)
    return 0


def _recall(engram: Engram, args: argparse.Namespace) -> int:
    results = engram.recall(
        args.tenant,
        args.query,
        limit=args.limit,
        kinds=tuple(args.kind or ()) or None,
        tags=tuple(args.tag or ()),
        retrieval=args.retrieval,
        include_inactive=args.include_inactive,
    )
    if args.json:
        _json(
            [
                {
                    "memory": result.memory.model_dump(mode="json"),
                    "score": result.score,
                    "strategy": result.strategy,
                    "matched_terms": list(result.matched_terms),
                    "evidence": [item.model_dump(mode="json") for item in result.evidence],
                }
                for result in results
            ]
        )
    else:
        _print_recall(results)
    return 0


def _get(engram: Engram, args: argparse.Namespace) -> int:
    memory = engram.get(args.tenant, args.memory_id)
    if args.json:
        _json(memory)
    else:
        _print_memory(memory)
    return 0


def _explain(engram: Engram, args: argparse.Namespace) -> int:
    explanation = engram.explain(args.tenant, args.memory_id, audit_limit=args.audit_limit)
    if args.json:
        _json(explanation)
        return 0
    _print_memory(explanation.memory)
    print(f"evidence: {len(explanation.evidence)}")
    print(f"versions: {len(explanation.versions)}")
    print(f"depends_on: {len(explanation.depends_on)}")
    print(f"dependents: {len(explanation.dependents)}")
    print(f"contradictions: {len(explanation.contradictions)}")
    print(f"proposals: {len(explanation.proposals)}")
    print(f"audit: {len(explanation.audit)}")
    return 0


def _stats(engram: Engram, args: argparse.Namespace) -> int:
    stats = engram.stats(args.tenant)
    if args.json:
        _json(stats)
        return 0
    style = _style(sys.stdout)
    rows: list[tuple[str, str, str]] = [
        ("info", "total", str(stats.total)),
        ("info", "active", str(stats.active)),
        ("info", "invalidated", str(stats.invalidated)),
        ("info", "superseded", str(stats.superseded)),
        ("info", "evidence", str(stats.evidence)),
        ("info", "dependencies", str(stats.dependencies)),
    ]
    for kind, count in sorted(stats.by_kind.items()):
        rows.append(("info", f"kind {kind}", str(count)))
    issue_rows = (
        ("unresolved contradictions", stats.unresolved_contradictions),
        ("pending proposals", stats.pending_proposals),
        ("stale proposals", stats.stale_proposals),
        ("pending maintenance", stats.pending_maintenance),
        ("stale maintenance", stats.stale_maintenance),
    )
    for label, count in issue_rows:
        rows.append(("ok" if count == 0 else "warn", label, str(count)))
    print(f"{style.bold('engram stats')}  {style.dim(f'tenant {args.tenant}')}")
    print()
    _print_rows(style, sys.stdout, rows)
    return 0


def _health(engram: Engram, args: argparse.Namespace) -> int:
    health = engram.health(args.tenant)
    if args.json:
        _json(health)
        return 0
    style = _style(sys.stdout)
    issue_rows = (
        ("expired active", health.expired_active),
        ("stale dependents", health.stale_dependents),
        ("duplicate groups", health.duplicate_groups),
        ("pending maintenance", health.pending_maintenance),
        ("stale maintenance", health.stale_maintenance),
        ("unresolved contradictions", health.unresolved_contradictions),
    )
    rows: list[tuple[str, str, str]] = [
        ("info", "total", str(health.total)),
        ("info", "active", str(health.active)),
        ("info", "protected active", str(health.protected_active)),
    ]
    for label, count in issue_rows:
        rows.append(("ok" if count == 0 else "warn", label, str(count)))
    print(f"{style.bold('engram health')}  {style.dim(f'tenant {args.tenant}')}")
    print()
    _print_rows(style, sys.stdout, rows)
    if health.total == 0:
        print()
        print(style.dim("No memories for this tenant yet. Store one:"))
        print('  engram remember "Billing deploys on Fridays" --source-id chat-1')
    elif any(count > 0 for _, count in issue_rows):
        print()
        print(style.dim("Preview cleanup with: engram maintenance --archive-after-days 90"))
    return 0


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _sqlite_fts5_available() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE temp.fts5_probe")
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _inspect_database(path: Path) -> dict[str, Any]:
    """Read-only look at a database file. Never creates or migrates anything."""
    report: dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "readable": False,
        "schema_version": None,
        "status": "missing",
    }
    if str(path) == ":memory:":
        report["status"] = "memory"
        return report
    if not path.exists():
        return report
    report["exists"] = True
    if path.is_dir():
        report["status"] = "directory"
        return report
    try:
        uri = f"file:{quote(str(path.resolve()))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        report["status"] = "unreadable"
        report["error"] = str(exc)
        return report
    try:
        conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
        report["readable"] = True
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
        ).fetchone()
        if row is None:
            report["schema_version"] = 0
            report["status"] = "uninitialized"
        else:
            version = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
            ).fetchone()
            report["schema_version"] = int(version[0])
            report["status"] = "ok"
    except sqlite3.Error as exc:
        report["readable"] = False
        report["schema_version"] = None
        report["status"] = "unreadable"
        report["error"] = str(exc)
    finally:
        conn.close()
    return report


def _doctor(args: argparse.Namespace) -> int:
    path = Path(args.db).expanduser()
    latest = latest_schema_version()
    database = _inspect_database(path)
    fts5 = _sqlite_fts5_available()
    adapters = {
        name: all(_module_available(module) for module in modules) for name, modules in _ADAPTERS
    }
    rows: list[tuple[str, str, str]] = [
        ("ok", "version", __version__),
        (
            "ok",
            "python",
            f"{platform.python_version()} ({platform.python_implementation()})",
        ),
        ("ok", "platform", platform.platform()),
        (
            "ok" if fts5 else "fail",
            "sqlite",
            f"{sqlite3.sqlite_version} (FTS5 {'available' if fts5 else 'missing'})",
        ),
    ]
    status = str(database["status"])
    db_path = str(path)
    if status == "memory":
        rows.append(("info", "database", ":memory: (ephemeral)"))
    elif status == "missing":
        rows.append(("warn", "database", f"{db_path} (not found; created on first command)"))
    elif status == "directory":
        rows.append(("fail", "database", f"{db_path} (is a directory)"))
    elif status == "unreadable":
        error = database.get("error", "unknown error")
        rows.append(("fail", "database", f"{db_path} (unreadable: {error})"))
    elif status == "uninitialized":
        rows.append(("warn", "database", f"{db_path} (no Engram schema yet)"))
    else:
        rows.append(("ok", "database", f"{db_path} (readable)"))

    schema_version = database["schema_version"]
    if schema_version is None:
        rows.append(("info", "schema", "not checked (no readable database)"))
    elif schema_version == 0:
        rows.append(("warn", "schema", f"0 (latest {latest}; migrated on first open)"))
    elif schema_version == latest:
        rows.append(("ok", "schema", f"{schema_version} (current)"))
    elif schema_version < latest:
        rows.append(
            ("warn", "schema", f"{schema_version} (latest {latest}; migrated on next open)")
        )
    else:
        rows.append(
            ("fail", "schema", f"{schema_version} (newer than this CLI supports: {latest})")
        )

    for name, installed in adapters.items():
        if installed:
            rows.append(("ok", f"extra {name}", "installed"))
        else:
            rows.append(("info", f"extra {name}", "not installed"))

    failed = any(level == "fail" for level, _, _ in rows)
    data: dict[str, Any] = {
        "ok": not failed,
        "version": __version__,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "sqlite": {"version": sqlite3.sqlite_version, "fts5": fts5},
        "database": database,
        "schema": {"version": schema_version, "latest": latest},
        "adapters": adapters,
    }
    if args.json:
        _json(data)
        return 1 if failed else 0

    style = _style(sys.stdout)
    print(f"{style.bold('Engram')} {__version__}")
    print("Local-first memory infrastructure for AI agents.")
    print()
    _print_rows(style, sys.stdout, rows)
    print()
    if failed:
        print(style.red("Some checks failed."))
    elif any(level == "warn" for level, _, _ in rows):
        print(style.yellow("Checks finished with warnings."))
    else:
        print(style.green("All checks passed."))
    if status == "missing":
        print()
        print(style.dim("Next: store a memory and create the database:"))
        print('  engram remember "Billing deploys on Fridays" --source-id chat-1')
    return 1 if failed else 0


def _maintenance(engram: Engram, args: argparse.Namespace) -> int:
    policy = RetentionPolicy(
        archive_after_days=args.archive_after_days,
        forget_after_days=args.forget_after_days,
        allow_hard_delete=args.allow_hard_delete,
        allow_merges=args.allow_merges,
        allow_summaries=args.allow_summaries,
        max_actions=args.max_actions,
        protect_importance=args.protect_importance,
        protect_tags=tuple(args.protect_tag or ()),
        protect_kinds=tuple(MemoryKind(kind) for kind in (args.protect_kind or ())),
    )
    report = engram.run_maintenance(
        args.tenant,
        policy=policy,
        dry_run=not args.apply,
        actor="cli",
    )
    if args.json:
        _json(report)
        return 0
    print(f"dry_run: {report.dry_run}")
    print(f"generated: {report.generated}")
    print(f"applied: {len(report.applied)}")
    print(f"skipped: {report.skipped}")
    print(f"protected: {report.protected}")
    for proposal in report.proposals:
        print(f"  {proposal.id}  {proposal.action.value}  {', '.join(proposal.memory_ids)}")
    for error in report.errors:
        print(f"  error: {error}")
    return 0


def _backup(engram: Engram, args: argparse.Namespace) -> int:
    path = engram.backup(args.to)
    if args.json:
        _json({"backup": str(path), "bytes": path.stat().st_size})
    else:
        print(path)
    return 0


def _context(engram: Engram, args: argparse.Namespace) -> int:
    counter = (
        CallableTokenCounter(
            lambda text: len(text.split()), name="estimate:whitespace", exact=False
        )
        if args.counter == "whitespace"
        else EstimatedTokenCounter()
    )
    format = ContextFormat(style=args.style)
    policy = ContextPolicy(
        max_tokens=args.budget,
        reserve_tokens=args.reserve,
        max_items=args.max_items,
    )
    package = engram.assemble_context(
        args.tenant,
        args.query,
        policy=policy,
        format=format,
        counter=counter,
        limit=args.candidates,
    )
    if args.json:
        _json(package)
    else:
        print(package.text)
        print(
            f"\n-- {package.tokens_used}/{package.token_budget} tokens "
            f"({package.counter_name}, exact={package.exact_counting}), "
            f"{len(package.items)} items, {len(package.excluded)} excluded",
            file=sys.stderr,
        )
    return 0


def _predict(engram: Engram, args: argparse.Namespace) -> int:
    package = engram.predict_context(
        args.tenant,
        args.task,
        policy=ContextPolicy(max_tokens=args.budget, max_items=args.max_items),
        format=ContextFormat(style=args.style),
    )
    if args.json:
        _json(package)
    else:
        print(package.text)
        print(
            f"\n-- {package.tokens_used}/{package.token_budget} tokens, {len(package.items)} items",
            file=sys.stderr,
        )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="engram", description="Local Engram operations")
    parser.add_argument(
        "--version",
        action="version",
        version=f"engram {__version__}",
        help="show the version and exit",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("ENGRAM_DB", DEFAULT_DB),
        help=f"SQLite path (default: $ENGRAM_DB or {DEFAULT_DB})",
    )
    parser.add_argument(
        "--tenant",
        default=os.environ.get("ENGRAM_TENANT", DEFAULT_TENANT),
        help="tenant id; trusted because this is a local command",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    remember = sub.add_parser("remember", help="store one memory")
    remember.add_argument("content")
    remember.add_argument("--source-id", required=True)
    remember.add_argument("--quote", default=None, help="evidence quote (defaults to content)")
    remember.add_argument(
        "--source-kind", default="conversation", choices=[k.value for k in EvidenceKind]
    )
    remember.add_argument(
        "--kind", default=MemoryKind.SEMANTIC.value, choices=[k.value for k in MemoryKind]
    )
    remember.add_argument("--tag", action="append")
    remember.add_argument("--importance", type=float, default=0.5)
    remember.add_argument("--confidence", type=float, default=1.0)
    remember.add_argument("--idempotency-key")
    remember.set_defaults(handler=_remember)

    recall = sub.add_parser("recall", help="search memories")
    recall.add_argument("query")
    recall.add_argument("--limit", type=int, default=10)
    recall.add_argument("--kind", action="append", choices=[k.value for k in MemoryKind])
    recall.add_argument("--tag", action="append")
    recall.add_argument("--retrieval", default="hybrid", choices=["lexical", "hybrid", "semantic"])
    recall.add_argument("--include-inactive", action="store_true")
    recall.set_defaults(handler=_recall)

    get = sub.add_parser("get", help="read one memory")
    get.add_argument("memory_id")
    get.set_defaults(handler=_get)

    explain = sub.add_parser("explain", help="read evidence, history, links and audit")
    explain.add_argument("memory_id")
    explain.add_argument("--audit-limit", type=int, default=20)
    explain.set_defaults(handler=_explain)

    stats = sub.add_parser("stats", help="count memories by status and kind")
    stats.set_defaults(handler=_stats)

    health = sub.add_parser("health", help="count expired, stale and duplicate memories")
    health.set_defaults(handler=_health)

    maintenance = sub.add_parser("maintenance", help="preview or apply maintenance")
    maintenance.add_argument("--apply", action="store_true", help="apply the generated items")
    maintenance.add_argument("--archive-after-days", type=float)
    maintenance.add_argument("--forget-after-days", type=float)
    maintenance.add_argument("--allow-hard-delete", action="store_true")
    maintenance.add_argument("--allow-merges", action="store_true")
    maintenance.add_argument("--allow-summaries", action="store_true")
    maintenance.add_argument("--max-actions", type=int, default=50)
    maintenance.add_argument("--protect-importance", type=float, default=0.7)
    maintenance.add_argument("--protect-tag", action="append")
    maintenance.add_argument(
        "--protect-kind", action="append", choices=[k.value for k in MemoryKind]
    )
    maintenance.set_defaults(handler=_maintenance)

    backup = sub.add_parser("backup", help="write a consistent SQLite snapshot")
    backup.add_argument("--to", required=True, help="destination path; must not exist")
    backup.set_defaults(handler=_backup)

    context = sub.add_parser("context", help="pack a token-budgeted context block")
    context.add_argument("query")
    context.add_argument("--budget", type=int, default=1200)
    context.add_argument("--reserve", type=int, default=0)
    context.add_argument("--max-items", type=int, default=32)
    context.add_argument("--candidates", type=int, default=50)
    context.add_argument("--style", default="plain", choices=["plain", "markdown"])
    context.add_argument("--counter", default="estimate", choices=["estimate", "whitespace"])
    context.set_defaults(handler=_context)

    predict = sub.add_parser("predict", help="pack context using predictive recall")
    predict.add_argument("task")
    predict.add_argument("--budget", type=int, default=1200)
    predict.add_argument("--max-items", type=int, default=32)
    predict.add_argument("--style", default="plain", choices=["plain", "markdown"])
    predict.set_defaults(handler=_predict)

    doctor = sub.add_parser("doctor", help="check runtime, database and optional extras")
    doctor.set_defaults()

    return parser


def _fail(message: str) -> None:
    style = _style(sys.stderr)
    print(f"{style.red('engram:')} {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args)
    path = Path(args.db).expanduser()
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Engram(path) as engram:
            handler = args.handler
            return int(handler(engram, args))
    except EngramError as exc:
        _fail(str(exc))
        return 2
    except ValidationError as exc:
        _fail(f"invalid input: {exc}")
        return 2
    except OSError as exc:
        _fail(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
