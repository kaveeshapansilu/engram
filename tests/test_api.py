from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from engram.api import (
    ConcurrencyLimitMiddleware,
    InMemoryRateLimiter,
    Principal,
    ServerLimits,
    StaticTokenAuthenticator,
    _limits_from_env,
    create_app,
)
from engram.engine import Engram
from engram.errors import StorageError

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
TOKEN_A = "token-a-0123456789abcdef"  # noqa: S105
TOKEN_B = "token-b-0123456789abcdef"  # noqa: S105
TOKEN_READ_ONLY = "token-ro-0123456789abcdef"  # noqa: S105
TOKEN_NO_FORGET = "token-w-0123456789abcdef"  # noqa: S105


@pytest.fixture
def engram(tmp_path: Path) -> Iterator[Engram]:
    with Engram(tmp_path / "api.db") as instance:
        yield instance


@pytest.fixture
def client(engram: Engram) -> Iterator[TestClient]:
    authenticator = StaticTokenAuthenticator(
        {
            TOKEN_A: Principal(
                subject="alice",
                tenant_id=TENANT_A,
                scopes=frozenset({"read", "write", "maintain", "forget"}),
            ),
            TOKEN_B: Principal(
                subject="bob", tenant_id=TENANT_B, scopes=frozenset({"read", "write"})
            ),
            TOKEN_READ_ONLY: Principal(
                subject="reader", tenant_id=TENANT_A, scopes=frozenset({"read"})
            ),
            TOKEN_NO_FORGET: Principal(
                subject="writer",
                tenant_id=TENANT_A,
                scopes=frozenset({"read", "write", "maintain"}),
            ),
        }
    )
    with TestClient(create_app(engram, authenticator)) as test_client:
        yield test_client


def _headers(token: str, tenant: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if tenant is not None:
        headers["X-Engram-Tenant"] = tenant
    return headers


def _payload(content: str = "Billing deploys on Fridays") -> dict[str, object]:
    return {
        "content": content,
        "source": {
            "kind": "conversation",
            "id": "note-1",
            "quote": content,
            "observed_at": "2026-12-15T00:00:00Z",
        },
    }


def test_healthz_needs_no_token(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_missing_token_is_refused(client: TestClient) -> None:
    response = client.post("/v1/recall", json={"query": "billing"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"] == "missing bearer token"


def test_wrong_token_is_refused(client: TestClient) -> None:
    response = client.post(
        "/v1/recall",
        json={"query": "billing"},
        headers={"Authorization": "Bearer not-a-real-token-at-all"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid bearer token"


def test_tenant_header_must_match_the_principal(client: TestClient) -> None:
    response = client.get("/v1/stats", headers=_headers(TOKEN_A, TENANT_B))

    assert response.status_code == 403
    assert response.json()["detail"] == "tenant does not match the principal"


def test_tenant_header_is_accepted_when_it_matches(client: TestClient) -> None:
    response = client.get("/v1/stats", headers=_headers(TOKEN_A, TENANT_A))

    assert response.status_code == 200
    assert response.json()["total"] == 0


def test_remember_then_read_and_recall(client: TestClient) -> None:
    created = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_A))

    assert created.status_code == 201
    memory = created.json()
    assert memory["content"] == "Billing deploys on Fridays"
    assert memory["tenant_id"] == TENANT_A

    fetched = client.get(f"/v1/memories/{memory['id']}", headers=_headers(TOKEN_A))
    assert fetched.status_code == 200
    assert fetched.json()["id"] == memory["id"]

    recalled = client.post("/v1/recall", json={"query": "billing"}, headers=_headers(TOKEN_A))
    assert recalled.status_code == 200
    assert [item["memory"]["id"] for item in recalled.json()["results"]] == [memory["id"]]


def test_other_tenant_cannot_read_the_memory(client: TestClient) -> None:
    created = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_A))
    memory_id = created.json()["id"]

    fetched = client.get(f"/v1/memories/{memory_id}", headers=_headers(TOKEN_B))
    assert fetched.status_code == 404

    recalled = client.post("/v1/recall", json={"query": "billing"}, headers=_headers(TOKEN_B))
    assert recalled.json()["results"] == []


def test_body_tenant_cannot_override_the_principal(client: TestClient) -> None:
    payload = {**_payload(), "tenant_id": TENANT_B}

    response = client.post("/v1/memories", json=payload, headers=_headers(TOKEN_A))

    assert response.status_code == 422


def test_read_only_token_cannot_write(client: TestClient) -> None:
    response = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_READ_ONLY))

    assert response.status_code == 403
    assert response.json()["detail"] == "missing write scope"


def test_read_only_recall_does_not_move_access_counters(client: TestClient, engram: Engram) -> None:
    created = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_A))
    memory_id = created.json()["id"]

    recalled = client.post(
        "/v1/recall", json={"query": "billing"}, headers=_headers(TOKEN_READ_ONLY)
    )
    assert recalled.status_code == 200
    assert engram.get(TENANT_A, memory_id).access_count == 0

    denied = client.post(
        "/v1/recall",
        json={"query": "billing", "track_access": True},
        headers=_headers(TOKEN_READ_ONLY),
    )
    assert denied.status_code == 403
    assert denied.json()["detail"] == "missing write scope"
    assert engram.get(TENANT_A, memory_id).access_count == 0


def test_recall_tracks_access_when_the_caller_has_write_scope(
    client: TestClient, engram: Engram
) -> None:
    created = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_A))
    memory_id = created.json()["id"]

    response = client.post(
        "/v1/recall",
        json={"query": "billing", "track_access": True},
        headers=_headers(TOKEN_A),
    )

    assert response.status_code == 200
    assert engram.get(TENANT_A, memory_id).access_count == 1


def test_server_errors_do_not_echo_internal_details(
    client: TestClient, engram: Engram, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(tenant_id: str) -> None:
        raise StorageError("sqlite failed at /private/secret.db")

    monkeypatch.setattr(engram, "stats", boom)

    response = client.get("/v1/stats", headers=_headers(TOKEN_A))

    assert response.status_code == 503
    assert response.json() == {"error": "StorageError", "detail": "internal error"}
    assert "secret.db" not in response.text


def test_forget_needs_confirmation_and_scope(client: TestClient) -> None:
    created = client.post("/v1/memories", json=_payload(), headers=_headers(TOKEN_A))
    memory_id = created.json()["id"]

    unconfirmed = client.post(
        f"/v1/memories/{memory_id}/forget",
        json={"confirm": "yes"},
        headers=_headers(TOKEN_NO_FORGET),
    )
    assert unconfirmed.status_code == 422

    no_scope = client.post(
        f"/v1/memories/{memory_id}/forget",
        json={"confirm": "DELETE"},
        headers=_headers(TOKEN_NO_FORGET),
    )
    assert no_scope.status_code == 403
    assert no_scope.json()["detail"] == "missing forget scope"

    deleted = client.post(
        f"/v1/memories/{memory_id}/forget",
        json={"confirm": "DELETE"},
        headers=_headers(TOKEN_A),
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"memory_id": memory_id, "deleted": True}

    assert client.get(f"/v1/memories/{memory_id}", headers=_headers(TOKEN_A)).status_code == 404


def test_errors_are_structured_not_tracebacks(client: TestClient) -> None:
    response = client.get("/v1/memories/mem_missing", headers=_headers(TOKEN_A))

    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "NotFoundError"
    assert "mem_missing" in body["detail"]
    assert "Traceback" not in response.text


def test_context_budget_is_enforced_over_http(client: TestClient) -> None:
    client.post(
        "/v1/memories",
        json=_payload("The billing database is in eu-west-1 and replicates nightly"),
        headers=_headers(TOKEN_A),
    )

    response = client.post(
        "/v1/context",
        json={"query": "billing", "budget": 200, "counter": "whitespace"},
        headers=_headers(TOKEN_A),
    )

    assert response.status_code == 200
    package = response.json()
    assert package["exact_counting"] is False
    assert package["tokens_used"] <= package["token_budget"]
    assert "eu-west-1" in package["text"]


def test_oversized_body_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/recall",
        content=b"{}",
        headers={**_headers(TOKEN_A), "Content-Length": "10000000"},
    )

    assert response.status_code == 413


def test_maintenance_apply_without_forget_scope_is_refused(client: TestClient) -> None:
    response = client.post(
        "/v1/maintenance",
        json={
            "policy": {"allow_hard_delete": True, "forget_after_days": 1},
            "apply": True,
        },
        headers=_headers(TOKEN_NO_FORGET),
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "missing forget scope"


def test_maintenance_defaults_to_a_dry_run(client: TestClient) -> None:
    response = client.post("/v1/maintenance", json={}, headers=_headers(TOKEN_A))

    assert response.status_code == 200
    assert response.json()["dry_run"] is True


def test_chunked_body_over_the_limit_is_refused(client: TestClient) -> None:
    response = client.post(
        "/v1/recall",
        content=iter([b"x" * 200_000, b"x" * 200_000]),
        headers={**_headers(TOKEN_A), "Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "request body too large"}


def test_body_at_the_limit_is_still_accepted(client: TestClient) -> None:
    body = b'{"query":"billing"}'
    padded = body + b" " * (256_000 - len(body))

    response = client.post(
        "/v1/recall",
        content=padded,
        headers={**_headers(TOKEN_A), "Content-Type": "application/json"},
    )

    assert response.status_code == 200


def _scope(*, headers: list[tuple[bytes, bytes]] | None = None, kind: str = "http") -> dict:
    return {
        "type": kind,
        "method": "POST",
        "path": "/echo",
        "headers": headers or [],
    }


def _run_middleware(scope: dict, messages: list[dict], *, max_bytes: int = 8) -> list[dict]:
    from engram.api import BodyLimitMiddleware

    sent: list[dict] = []

    async def app(scope: dict, receive: Any, send: Any) -> None:
        message = await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": message["body"]})

    async def receive() -> dict:
        return messages.pop(0)

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(BodyLimitMiddleware(app, max_bytes=max_bytes)(scope, receive, send))
    return sent


def test_middleware_counts_chunked_bytes_and_replays_them() -> None:
    scope = _scope()
    messages = [
        {"type": "http.request", "body": b"abcd", "more_body": True},
        {"type": "http.request", "body": b"efgh", "more_body": False},
    ]

    sent = _run_middleware(scope, messages, max_bytes=8)

    assert sent[0]["status"] == 200
    assert sent[1]["body"] == b"abcdefgh"


def test_middleware_refuses_chunks_that_exceed_the_limit() -> None:
    scope = _scope()
    messages = [
        {"type": "http.request", "body": b"abcd", "more_body": True},
        {"type": "http.request", "body": b"efghi", "more_body": False},
    ]

    sent = _run_middleware(scope, messages)

    assert sent[0]["status"] == 413


def test_middleware_refuses_a_bad_content_length() -> None:
    scope = _scope(headers=[(b"content-length", b"not-a-number")])

    sent = _run_middleware(scope, [])

    assert sent[0]["status"] == 400


def test_middleware_drops_an_interrupted_request() -> None:
    scope = _scope()
    messages = [{"type": "http.disconnect"}]

    sent = _run_middleware(scope, messages)

    assert sent == []


def test_middleware_ignores_non_http_scopes() -> None:
    sent: list[dict] = []

    async def app(scope: dict, receive: Any, send: Any) -> None:
        await send({"type": "lifespan.startup.complete"})

    async def receive() -> dict:
        return {"type": "lifespan.startup"}

    async def send(message: dict) -> None:
        sent.append(message)

    from engram.api import BodyLimitMiddleware

    asyncio.run(BodyLimitMiddleware(app)(_scope(kind="lifespan"), receive, send))
    assert sent == [{"type": "lifespan.startup.complete"}]


def test_readyz_reports_a_working_engine(client: TestClient) -> None:
    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_readyz_fails_when_the_engine_is_missing(client: TestClient) -> None:
    client.app.state.engram = None

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"status": "not ready"}


def test_readyz_reports_draining(client: TestClient) -> None:
    client.app.state.draining = True

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"status": "draining"}


def test_server_limits_are_bounded() -> None:
    with pytest.raises(ValidationError):
        ServerLimits(max_body_bytes=1)
    with pytest.raises(ValidationError):
        ServerLimits(max_concurrent_requests=0)
    with pytest.raises(ValidationError):
        ServerLimits(rate_limit_burst=0)


def test_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGRAM_MAX_BODY_BYTES", "4096")
    monkeypatch.setenv("ENGRAM_MAX_CONCURRENT_REQUESTS", "3")
    monkeypatch.setenv("ENGRAM_RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("ENGRAM_RATE_LIMIT_BURST", "5")

    limits = _limits_from_env()

    assert limits.max_body_bytes == 4096
    assert limits.max_concurrent_requests == 3
    assert limits.rate_limit_per_minute == 0
    assert limits.rate_limit_burst == 5


def test_bad_limit_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGRAM_MAX_BODY_BYTES", "plenty")

    with pytest.raises(RuntimeError, match="integer"):
        _limits_from_env()


def test_a_principal_is_rate_limited(engram: Engram) -> None:
    authenticator = StaticTokenAuthenticator(
        {TOKEN_A: Principal(subject="alice", tenant_id=TENANT_A, scopes=frozenset({"read"}))}
    )
    app = create_app(
        engram,
        authenticator,
        limits=ServerLimits(rate_limit_per_minute=1, rate_limit_burst=1),
    )

    with TestClient(app) as limited:
        first = limited.get("/v1/stats", headers=_headers(TOKEN_A))
        second = limited.get("/v1/stats", headers=_headers(TOKEN_A))

    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1
    assert second.json()["detail"] == "rate limit exceeded"


def test_the_rate_limiter_refills_tokens() -> None:
    now = 0.0

    def clock() -> float:
        return now

    limiter = InMemoryRateLimiter(per_minute=60, burst=1, clock=clock)

    assert limiter.check("alice") == 0
    assert limiter.check("alice") >= 1
    now = 1.0
    assert limiter.check("alice") == 0


def test_the_rate_limiter_keeps_its_key_table_bounded() -> None:
    limiter = InMemoryRateLimiter(per_minute=60, burst=1, max_keys=8)

    for index in range(100):
        assert limiter.check(f"client-{index}") == 0

    assert len(limiter._buckets) <= 8


def test_concurrency_saturation_returns_503_not_a_queue() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def app(scope: dict, receive: Any, send: Any) -> None:
        started.set()
        await release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = ConcurrencyLimitMiddleware(app, max_concurrent=1)
    statuses: list[int] = []

    async def one() -> None:
        async def receive() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict) -> None:
            if message["type"] == "http.response.start":
                statuses.append(message["status"])

        await middleware(_scope(), receive, send)

    async def scenario() -> None:
        first = asyncio.create_task(one())
        await started.wait()
        await one()
        release.set()
        await first

    asyncio.run(scenario())
    assert statuses == [503, 200]


def test_repeated_authentication_failures_are_rate_limited(engram: Engram) -> None:
    app = create_app(
        engram,
        StaticTokenAuthenticator(
            {TOKEN_A: Principal(subject="alice", tenant_id=TENANT_A, scopes=frozenset({"read"}))}
        ),
        limits=ServerLimits(rate_limit_per_minute=1, rate_limit_burst=1),
    )

    with TestClient(app) as limited:
        first = limited.get("/v1/stats", headers=_headers("wrong-token-value"))
        second = limited.get("/v1/stats", headers=_headers("wrong-token-value"))
        good = limited.get("/v1/stats", headers=_headers(TOKEN_A))

    assert first.status_code == 401
    assert second.status_code == 429
    assert second.json()["detail"] == "too many failed authentication attempts"
    assert good.status_code == 200
