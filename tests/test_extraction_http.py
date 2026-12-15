from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

from engram import (
    Engram,
    ExtractionError,
    ExtractionRequest,
    HttpExtractionProvider,
)
from engram.extraction_http import _urllib_transport


def _request(text: str = "Alice deploys billing.") -> ExtractionRequest:
    return ExtractionRequest(
        tenant_id="tenant-a",
        source_kind="document",
        source_id="doc-1",
        text=text,
    )


def _candidate(content: str, quote: str | None = None) -> dict[str, object]:
    return {"content": content, "quote": quote or content}


def test_http_provider_posts_a_configured_payload() -> None:
    seen: list[tuple[urllib.request.Request, float, int]] = []

    def transport(request: urllib.request.Request, timeout: float, max_bytes: int) -> bytes:
        seen.append((request, timeout, max_bytes))
        return json.dumps({"candidates": [_candidate("Alice deploys billing")]}).encode()

    provider = HttpExtractionProvider(
        "https://llm.example/engram/extract",
        model="my-model-v1",
        api_key="secret-token",
        headers={"X-Tenant-Route": "eu"},
        timeout=3.5,
        max_response_bytes=4096,
        transport=transport,
    )
    result = provider.extract(_request())
    assert [item["content"] for item in result] == ["Alice deploys billing"]  # type: ignore[index]

    (request, timeout, max_bytes) = seen[0]
    assert request.full_url == "https://llm.example/engram/extract"
    assert request.get_method() == "POST"
    assert timeout == 3.5
    assert max_bytes == 4096
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Authorization") == "Bearer secret-token"
    assert request.get_header("X-tenant-route") == "eu"
    payload = json.loads(request.data or b"{}")
    assert payload == {
        "tenant_id": "tenant-a",
        "source_kind": "document",
        "source_id": "doc-1",
        "text": "Alice deploys billing.",
        "chunk_index": 0,
        "chunk_count": 1,
        "max_candidates": 20,
    }


def test_http_provider_accepts_a_bare_list() -> None:
    provider = HttpExtractionProvider(
        "http://localhost:8080/extract",
        model="m",
        transport=lambda request, timeout, max_bytes: json.dumps(
            [_candidate("Alice deploys billing")]
        ).encode(),
    )
    assert len(provider.extract(_request())) == 1


def test_http_provider_rejects_oversized_responses() -> None:
    provider = HttpExtractionProvider(
        "http://localhost:8080/extract",
        model="m",
        max_response_bytes=1024,
        transport=lambda request, timeout, max_bytes: b"x" * 1025,
    )
    with pytest.raises(ExtractionError, match="exceeds"):
        provider.extract(_request())


def test_http_provider_rejects_malformed_json() -> None:
    provider = HttpExtractionProvider(
        "http://localhost:8080/extract",
        model="m",
        transport=lambda request, timeout, max_bytes: b"not json",
    )
    with pytest.raises(ExtractionError, match="invalid JSON"):
        provider.extract(_request())


def test_http_provider_rejects_the_wrong_shape() -> None:
    provider = HttpExtractionProvider(
        "http://localhost:8080/extract",
        model="m",
        transport=lambda request, timeout, max_bytes: b'{"items": []}',
    )
    with pytest.raises(ExtractionError, match="missing"):
        provider.extract(_request())


def test_http_provider_rejects_more_candidates_than_requested() -> None:
    provider = HttpExtractionProvider(
        "http://localhost:8080/extract",
        model="m",
        transport=lambda request, timeout, max_bytes: json.dumps(
            [_candidate(f"fact {index}") for index in range(21)]
        ).encode(),
    )
    with pytest.raises(ExtractionError, match="the limit is 20"):
        provider.extract(_request())


def test_http_provider_rejects_non_http_endpoints() -> None:
    with pytest.raises(ValueError, match="http"):
        HttpExtractionProvider("file:///tmp/extract", model="m")
    with pytest.raises(ValueError, match="http"):
        HttpExtractionProvider("extract", model="m")


def test_http_provider_rejects_bad_options() -> None:
    with pytest.raises(ValueError, match="timeout"):
        HttpExtractionProvider("http://localhost/x", model="m", timeout=0)
    with pytest.raises(ValueError, match="max_response_bytes"):
        HttpExtractionProvider("http://localhost/x", model="m", max_response_bytes=1)
    with pytest.raises(ValueError, match="api_key"):
        HttpExtractionProvider("http://localhost/x", model="m", api_key=" ")


def test_urllib_transport_maps_http_errors_without_leaking_a_body() -> None:
    error = urllib.error.HTTPError(
        "http://localhost/x",
        401,
        "Unauthorized",
        None,
        None,
    )
    with (
        patch("urllib.request.urlopen", side_effect=error),
        pytest.raises(ExtractionError, match="HTTP 401") as caught,
    ):
        _urllib_transport(
            urllib.request.Request("http://localhost/x", method="POST"),
            1.0,
            4096,
        )
    assert "secret" not in str(caught.value)


def test_http_provider_ingests_through_the_normal_pipeline(tmp_path: Path) -> None:
    def transport(request: urllib.request.Request, timeout: float, max_bytes: int) -> bytes:
        return json.dumps(
            {"candidates": [_candidate("Alice deploys billing", "Alice deploys billing")]}
        ).encode()

    provider = HttpExtractionProvider(
        "http://localhost:8080/extract", model="m", transport=transport
    )
    with Engram(tmp_path / "memory.db", extractor=provider) as instance:
        report = instance.ingest(
            "tenant-a",
            "Alice deploys billing.",
            source_kind="document",
            source_id="doc-1",
        )
        assert report.stored == 1
        assert report.provider == "http-json"
        assert report.model == "m"
        (memory_id,) = report.memory_ids
        assert instance.get("tenant-a", memory_id).metadata["extractor"] == "http-json"


def test_http_provider_failure_is_a_chunk_error(tmp_path: Path) -> None:
    def transport(request: urllib.request.Request, timeout: float, max_bytes: int) -> bytes:
        raise ExtractionError("endpoint timed out")

    provider = HttpExtractionProvider(
        "http://localhost:8080/extract", model="m", transport=transport
    )
    with Engram(tmp_path / "memory.db", extractor=provider) as instance:
        report = instance.ingest(
            "tenant-a",
            "Alice deploys billing.",
            source_kind="document",
            source_id="doc-1",
        )
        assert report.stored == 0
        assert report.ok is False
        assert report.chunk_errors
        assert "endpoint timed out" in report.chunk_errors[0]
