"""Optional HTTP extraction adapter with no vendor SDK.

Engram does not ship a prompt or a hosted client. This adapter is for callers who
already have an endpoint that accepts a chunk and returns a JSON list of
candidates. It uses the standard library, sends only the fields below, and makes
no request until an instance is constructed and ``extract`` is called.

The transport is injectable so applications can plug in their own HTTP client or
an authenticated proxy without Engram taking a dependency on it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from engram.errors import ExtractionError
from engram.models import (
    ExtractedCandidate,
    ExtractionRequest,
    validate_model_id,
    validate_provider_id,
)

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 1_000_000
MAX_TIMEOUT_SECONDS = 120.0
Transport = Callable[[urllib.request.Request, float, int], bytes]


def _urllib_transport(request: urllib.request.Request, timeout: float, max_bytes: int) -> bytes:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = cast(bytes, response.read(max_bytes + 1))
    except urllib.error.HTTPError as exc:
        # The body can contain tenant data or a provider trace. Keep the status
        # and the reason, not the response.
        raise ExtractionError(
            f"extraction endpoint returned HTTP {exc.code} {exc.reason}".strip()
        ) from exc
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        raise ExtractionError(f"extraction endpoint request failed: {exc}") from exc
    if len(body) > max_bytes:
        raise ExtractionError(f"extraction response exceeds {max_bytes} bytes")
    return body


class HttpExtractionProvider:
    """POST chunks to a caller-configured JSON endpoint.

    The endpoint must accept ``POST`` with a JSON object containing ``text`` and
    return either a JSON list of candidates or an object with a ``candidates``
    list. Candidate shape is validated by the ingestion pipeline, so a broken
    response becomes a visible chunk error instead of a stored memory.

    ``api_key`` is sent as an ``Authorization: Bearer`` header by default. Pass
    ``headers`` for a different scheme. Do not put credentials in ``endpoint``;
    query strings end up in proxy logs.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        model: str,
        provider: str = "http-json",
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        transport: Transport | None = None,
        candidates_key: str = "candidates",
    ) -> None:
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an absolute http or https URL")
        if not isinstance(model, str):
            raise ValueError("model must be a string")
        self._endpoint = endpoint
        self._model = validate_model_id(model)
        self._provider = validate_provider_id(provider)
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ValueError("api_key must be a non-empty string or None")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise ValueError("timeout must be a number")
        if not 0.1 <= float(timeout) <= MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 0.1 and {MAX_TIMEOUT_SECONDS} seconds")
        if (
            not isinstance(max_response_bytes, int)
            or isinstance(max_response_bytes, bool)
            or max_response_bytes < 1_024
        ):
            raise ValueError("max_response_bytes must be an integer of at least 1024")
        if transport is not None and not callable(transport):
            raise ValueError("transport must be callable")
        if not isinstance(candidates_key, str) or not candidates_key.strip():
            raise ValueError("candidates_key must be a non-empty string")
        self._api_key = api_key
        self._headers = dict(headers or {})
        self._timeout = float(timeout)
        self._max_response_bytes = max_response_bytes
        self._transport = transport or _urllib_transport
        self._candidates_key = candidates_key

    @property
    def name(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    def extract(
        self, request: ExtractionRequest
    ) -> Sequence[ExtractedCandidate | Mapping[str, Any]]:
        payload = {
            "tenant_id": request.tenant_id,
            "source_kind": request.source_kind.value,
            "source_id": request.source_id,
            "text": request.text,
            "chunk_index": request.chunk_index,
            "chunk_count": request.chunk_count,
            "max_candidates": request.max_candidates,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._headers,
        }
        if self._api_key is not None:
            headers.setdefault("Authorization", f"Bearer {self._api_key}")
        http_request = urllib.request.Request(  # noqa: S310 - scheme is validated above
            self._endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        body = self._transport(http_request, self._timeout, self._max_response_bytes)
        if not isinstance(body, (bytes, bytearray)):
            raise ExtractionError("extraction transport returned a non-bytes response")
        if len(body) > self._max_response_bytes:
            raise ExtractionError(f"extraction response exceeds {self._max_response_bytes} bytes")
        try:
            decoded = json.loads(bytes(body).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExtractionError("extraction endpoint returned invalid JSON") from exc

        if isinstance(decoded, list):
            items: object = decoded
        elif isinstance(decoded, dict):
            items = decoded.get(self._candidates_key)
        else:
            raise ExtractionError("extraction endpoint must return a list or an object")
        if not isinstance(items, list):
            raise ExtractionError(f"extraction response is missing a {self._candidates_key!r} list")
        if len(items) > request.max_candidates:
            raise ExtractionError(
                f"extraction endpoint returned {len(items)} candidates; "
                f"the limit is {request.max_candidates}"
            )
        return items
