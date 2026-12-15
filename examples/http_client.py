"""Call the HTTP service with only the standard library.

Start the service first:

    ENGRAM_DB=./engram.db ENGRAM_AUTH_FILE=./auth.json \
        uv run uvicorn --factory engram.api:create_app_from_env --port 8000

Then:

    ENGRAM_TOKEN=... uv run python examples/http_client.py --memory ...

The token is read from the environment so it does not end up in shell history
or in the process list.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from typing import Any

BASE_URL = "http://127.0.0.1:8000"


def _call(
    method: str,
    path: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(  # noqa: S310
        f"{BASE_URL}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {body}") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="billing deploy")
    parser.add_argument("--memory", help="store this content before searching")
    args = parser.parse_args()

    token = os.environ.get("ENGRAM_TOKEN")
    if not token:
        raise SystemExit("ENGRAM_TOKEN is required")

    if args.memory:
        created = _call(
            "POST",
            "/v1/memories",
            token,
            {
                "content": args.memory,
                "source": {
                    "kind": "conversation",
                    "id": "example-1",
                    "quote": args.memory,
                    "observed_at": "2026-12-15T00:00:00Z",
                },
            },
        )
        print(f"stored {created['id']}")

    recalled = _call("POST", "/v1/recall", token, {"query": args.query})
    for result in recalled["results"]:
        print(f"{result['score']:.3f}  {result['memory']['content']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
