"""Command line access to an Engram database.

The CLI is a local operator tool. It runs with the authority of the OS user who
invoked it, so ``--tenant`` is trusted here. The HTTP service does not work that
way: it derives the tenant from an authenticated principal and ignores a tenant
supplied by the caller.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from engram.context import (
    CallableTokenCounter,
    ContextFormat,
    ContextPolicy,
    EstimatedTokenCounter,
)
from engram.engine import Engram
from engram.errors import EngramError
from engram.maintenance import RetentionPolicy
from engram.models import EvidenceKind, MemoryKind, Source

DEFAULT_DB = "engram.db"
DEFAULT_TENANT = "local"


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
    else:
        for key, value in stats.model_dump().items():
            print(f"{key}: {value}")
    return 0


def _health(engram: Engram, args: argparse.Namespace) -> int:
    health = engram.health(args.tenant)
    if args.json:
        _json(health)
    else:
        for key, value in health.model_dump().items():
            print(f"{key}: {value}")
    return 0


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
    parser = argparse.ArgumentParser(prog="engram", description="Local Engram operations")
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    path = Path(args.db).expanduser()
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Engram(path) as engram:
            handler = args.handler
            return int(handler(engram, args))
    except EngramError as exc:
        print(f"engram: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"engram: invalid input: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"engram: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
