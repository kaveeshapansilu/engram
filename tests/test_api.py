from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engram.api import Principal, StaticTokenAuthenticator, create_app
from engram.engine import Engram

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
