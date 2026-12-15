"""Offline tour of the core API.

Run with the base install only:

    uv run python examples/quickstart.py

No model, network call or extra dependency is involved.
"""

from __future__ import annotations

import argparse
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from engram import ContextPolicy, Engram, Source

TENANT = "user:alice"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=None, help="SQLite path (default: a temp file)")
    args = parser.parse_args()

    directory = tempfile.TemporaryDirectory() if args.db is None else None
    path = Path(args.db) if args.db else Path(directory.name) / "quickstart.db"  # type: ignore[union-attr]
    try:
        with Engram(path) as engram:
            note = "The production billing service deploys to Fly.io every Friday at 14:00 UTC."
            memory = engram.remember(
                TENANT,
                note,
                source=Source(
                    kind="conversation",
                    id="chat-2026-12-15",
                    quote=note,
                    observed_at=datetime.now(UTC),
                ),
                tags=("billing", "deploy"),
                importance=0.9,
            )
            print(f"stored {memory.id} (v{memory.version})")

            results = engram.recall(TENANT, "when does billing deploy")
            for result in results:
                print(f"recall {result.score:.3f}  {result.memory.content}")

            context = engram.assemble_context(
                TENANT,
                "when does billing deploy",
                policy=ContextPolicy(max_tokens=200),
            )
            print()
            print(context.text)
            print(
                f"\n{context.tokens_used}/{context.token_budget} tokens, "
                f"exact={context.exact_counting}"
            )
    finally:
        if directory is not None:
            directory.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
