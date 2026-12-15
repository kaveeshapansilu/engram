"""Model Context Protocol server for Engram.

The server exposes a deliberately small set of tools. A model cannot pass a
tenant id, open a database, read arbitrary files or apply maintenance. The tenant
comes from the server configuration (the process that launched it), and writes
and destructive deletes are separate opt-ins.

``mcp`` is an optional dependency. Importing this module without the ``mcp``
extra installed raises a normal ``ImportError``; the core engine does not depend
on it.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from engram.context import ContextFormat, ContextPolicy
from engram.engine import Engram
from engram.models import Evidence, Memory, Source, validate_tenant_id

MAX_QUERY_CHARS = 10_000
MAX_LIMIT = 50
MIN_CONFIRM = "DELETE"


def _clip(value: str, limit: int, label: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{label} must not be empty")
    if len(text) > limit:
        raise ValueError(f"{label} exceeds {limit} characters")
    return text


def _bounded(value: int, low: int, high: int, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{label} must be between {low} and {high}")
    return value


def _memory_record(memory: Memory) -> dict[str, Any]:
    return {
        "id": memory.id,
        "content": memory.content,
        "kind": memory.kind.value,
        "status": memory.status.value,
        "tags": list(memory.tags),
        "importance": memory.importance,
        "confidence": memory.confidence,
        "version": memory.version,
        "occurred_at": memory.occurred_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
    }


def _evidence_records(evidence: Sequence[Evidence]) -> list[dict[str, Any]]:
    return [
        {
            "source_kind": item.kind,
            "source_id": item.source_id,
            "quote": item.quote,
            "trust": item.trust,
            "observed_at": item.observed_at.isoformat(),
        }
        for item in evidence
    ]


def _source(kind: str, source_id: str, quote: str) -> Source:
    from datetime import UTC, datetime

    return Source(
        kind=kind,
        id=_clip(source_id, 200, "source_id"),
        quote=_clip(quote, 20_000, "quote"),
        observed_at=datetime.now(UTC),
    )


def create_mcp_server(
    engram: Engram,
    tenant_id: str,
    *,
    actor: str = "mcp",
    allow_writes: bool = True,
    allow_forget: bool = False,
) -> MCPServer:
    """Build an MCP server bound to one tenant.

    ``allow_writes`` gates storing memories. ``allow_forget`` gates the hard
    delete tool and defaults to off: a model should not be able to erase history
    because a prompt asked it to.
    """
    if not isinstance(engram, Engram):
        raise TypeError("engram must be an Engram instance")
    tenant = validate_tenant_id(tenant_id)

    server = MCPServer(
        name="engram",
        instructions=(
            "Engram stores durable memories with evidence. Search before assuming, "
            "store only facts that came from the conversation, and never invent a "
            "source quote."
        ),
    )

    def recall_memory(query: str, limit: int = 5) -> dict[str, Any]:
        """Search this tenant's memories for content relevant to a query."""
        text = _clip(query, MAX_QUERY_CHARS, "query")
        count = _bounded(limit, 1, MAX_LIMIT, "limit")
        response = engram.recall_with_diagnostics(tenant, text, limit=count, track_access=False)
        return {
            "results": [
                {
                    **_memory_record(result.memory),
                    "score": result.score,
                    "strategy": result.strategy,
                    "matched_terms": list(result.matched_terms),
                    "evidence": _evidence_records(result.evidence),
                }
                for result in response.results
            ],
            "strategy": response.diagnostics.strategy,
        }

    def read_memory(memory_id: str) -> dict[str, Any]:
        """Read one memory, including its evidence and validity window."""
        explanation = engram.explain(tenant, _clip(memory_id, 200, "memory_id"))
        memory = explanation.memory
        return {
            **_memory_record(memory),
            "valid_from": memory.valid_from.isoformat() if memory.valid_from else None,
            "valid_to": memory.valid_to.isoformat() if memory.valid_to else None,
            "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
            "evidence": _evidence_records(explanation.evidence),
        }

    def assemble_context(query: str, budget: int = 800, style: str = "plain") -> dict[str, Any]:
        """Pack relevant memories into a token-budgeted block with provenance."""
        text = _clip(query, MAX_QUERY_CHARS, "query")
        tokens = _bounded(budget, 32, 32_000, "budget")
        if style == "plain":
            format = ContextFormat.plain()
        elif style == "markdown":
            format = ContextFormat.markdown()
        else:
            raise ValueError("style must be 'plain' or 'markdown'")
        package = engram.assemble_context(
            tenant,
            text,
            policy=ContextPolicy(max_tokens=tokens),
            format=format,
            limit=MAX_LIMIT,
        )
        return {
            "text": package.text,
            "tokens_used": package.tokens_used,
            "token_budget": package.token_budget,
            "exact_counting": package.exact_counting,
            "items": [_memory_record(item.memory) for item in package.items],
            "excluded": len(package.excluded),
        }

    def memory_health() -> dict[str, Any]:
        """Summarise counts, expiry, duplicates and pending proposals."""
        stats = engram.stats(tenant)
        health = engram.health(tenant)
        return {
            "stats": stats.model_dump(mode="json"),
            "health": health.model_dump(mode="json"),
        }

    def remember_memory(
        content: str,
        source_id: str,
        quote: str,
        source_kind: str = "conversation",
        importance: float = 0.5,
    ) -> dict[str, Any]:
        """Store one memory. The quote is the evidence and must be real text."""
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        memory = engram.remember(
            tenant,
            _clip(content, 100_000, "content"),
            source=_source(source_kind, source_id, quote),
            importance=importance,
            actor=actor,
        )
        return _memory_record(memory)

    def forget_memory(memory_id: str, confirm: str) -> dict[str, Any]:
        """Hard-delete one memory. Requires confirm="DELETE" and deletes history."""
        if confirm != MIN_CONFIRM:
            raise ValueError(f'confirm must be "{MIN_CONFIRM}"')
        engram.forget(tenant, _clip(memory_id, 200, "memory_id"), reason="mcp request", actor=actor)
        return {"memory_id": memory_id, "deleted": True}

    _add(
        server,
        recall_memory,
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
    _add(
        server,
        read_memory,
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
    _add(
        server,
        assemble_context,
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
    _add(
        server,
        memory_health,
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
    if allow_writes:
        _add(
            server,
            remember_memory,
            annotations=ToolAnnotations(
                read_only_hint=False, destructive_hint=False, idempotent_hint=False
            ),
        )
    if allow_forget:
        _add(
            server,
            forget_memory,
            annotations=ToolAnnotations(
                read_only_hint=False, destructive_hint=True, idempotent_hint=False
            ),
        )
    return server


def _add(
    server: MCPServer,
    fn: Callable[..., Any],
    *,
    annotations: ToolAnnotations,
) -> None:
    server.add_tool(fn, description=(fn.__doc__ or "").strip(), annotations=annotations)


def serve_stdio(
    db_path: str,
    tenant_id: str,
    *,
    allow_writes: bool = True,
    allow_forget: bool = False,
) -> None:
    """Run the server over stdio for a local MCP client."""
    with Engram(db_path) as engram:
        server = create_mcp_server(
            engram,
            tenant_id,
            allow_writes=allow_writes,
            allow_forget=allow_forget,
        )
        server.run("stdio")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="engram-mcp",
        description="Serve one Engram tenant over MCP stdio",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("ENGRAM_DB", "engram.db"),
        help="SQLite path (default: $ENGRAM_DB or engram.db)",
    )
    parser.add_argument(
        "--tenant",
        default=os.environ.get("ENGRAM_TENANT"),
        help="tenant this process serves; required",
    )
    parser.add_argument("--read-only", action="store_true", help="do not expose write tools")
    parser.add_argument(
        "--allow-forget",
        action="store_true",
        help="expose the hard-delete tool; off by default",
    )
    args = parser.parse_args(argv)
    if not args.tenant:
        parser.error("--tenant or ENGRAM_TENANT is required")
    serve_stdio(
        args.db,
        args.tenant,
        allow_writes=not args.read_only,
        allow_forget=args.allow_forget,
    )
    return 0
