"""HTTP service for Engram.

The service is deliberately thin. It authenticates a bearer token, resolves the
tenant from that principal, validates a bounded request model and calls the
engine. A tenant id supplied by the caller is never trusted: if the optional
``X-Engram-Tenant`` header disagrees with the principal, the request is refused.

FastAPI and uvicorn are optional dependencies. Importing this module without the
``server`` extra installed raises a clear error at app construction time.
"""

import asyncio
import hmac
import json
import math
import os
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from engram.context import (
    CallableTokenCounter,
    ContextFormat,
    ContextPackage,
    ContextPolicy,
    EstimatedTokenCounter,
)
from engram.engine import Engram
from engram.errors import (
    ConflictError,
    CycleError,
    EmbeddingError,
    EngramError,
    IdempotencyConflictError,
    InvalidInputError,
    InvalidQueryError,
    InvalidStateError,
    NotFoundError,
    StorageError,
)
from engram.maintenance import MaintenanceReport, MemoryHealth, RetentionPolicy
from engram.models import (
    MAX_CONTENT_CHARS,
    Memory,
    MemoryExplanation,
    MemoryKind,
    MemoryStats,
    RecallResponse,
    RelevancePolicy,
    Source,
    validate_tenant_id,
)

MAX_QUERY_CHARS = 10_000
MAX_REQUEST_BYTES = 256_000
MIN_TOKEN_CHARS = 16
KNOWN_SCOPES = frozenset({"read", "write", "maintain", "forget"})
RATE_LIMIT_KEYS = 10_000


class ServerLimits(BaseModel):
    """Process-local limits. Every value can be set from the environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_body_bytes: int = Field(default=MAX_REQUEST_BYTES, ge=1_024, le=16_000_000)
    max_concurrent_requests: int = Field(default=32, ge=1, le=1_000)
    rate_limit_per_minute: int = Field(default=600, ge=0, le=1_000_000)
    rate_limit_burst: int = Field(default=60, ge=1, le=100_000)


class InMemoryRateLimiter:
    """A token bucket per principal, scoped to one process.

    Multi-process deployments get one bucket per worker. That is a real limit,
    documented in SECURITY.md, not something a dict pretends to solve.
    """

    def __init__(
        self,
        *,
        per_minute: int,
        burst: int,
        max_keys: int = RATE_LIMIT_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if per_minute < 0:
            raise ValueError("per_minute must be non-negative")
        if burst < 1:
            raise ValueError("burst must be positive")
        if max_keys < 1:
            raise ValueError("max_keys must be positive")
        self._rate = per_minute / 60.0
        self._capacity = float(burst)
        self._max_keys = max_keys
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> int:
        """Return 0 when allowed, otherwise the seconds to wait."""
        if self._rate <= 0:
            return 0
        with self._lock:
            now = self._clock()
            bucket = self._buckets.pop(key, None)
            if bucket is None:
                # A new key starts full, so it never reaches the deny branch
                # below. Evict here or a caller can grow the table without
                # bound while every request is still allowed.
                while len(self._buckets) >= self._max_keys:
                    self._buckets.pop(next(iter(self._buckets)))
                tokens, last = self._capacity, now
            else:
                tokens, last = bucket
                tokens = min(self._capacity, tokens + max(0.0, now - last) * self._rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return 0
            self._buckets[key] = (tokens, now)
            return max(1, math.ceil((1.0 - tokens) / self._rate))


class Principal(BaseModel):
    """The authenticated caller. The tenant comes from here, not the request body."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    scopes: frozenset[str] = frozenset({"read"})

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant(cls, value: str) -> str:
        return validate_tenant_id(value)

    @field_validator("scopes")
    @classmethod
    def _validate_scopes(cls, value: frozenset[str]) -> frozenset[str]:
        unknown = set(value) - KNOWN_SCOPES
        if unknown:
            raise ValueError(f"unknown scopes: {', '.join(sorted(unknown))}")
        return value


class StaticTokenAuthenticator:
    """A small bearer-token table, suitable for local and single-tenant deploys.

    Tokens are compared with ``hmac.compare_digest`` and never logged. This is
    not a user database; put a real identity provider in front of the service if
    you need rotation, revocation, audit or per-user accounts.
    """

    def __init__(self, tokens: Mapping[str, Principal]) -> None:
        if not tokens:
            raise ValueError("at least one token is required")
        prepared: list[tuple[str, Principal]] = []
        for token, principal in tokens.items():
            if not isinstance(token, str) or len(token) < MIN_TOKEN_CHARS:
                raise ValueError(f"tokens must be at least {MIN_TOKEN_CHARS} characters")
            if not isinstance(principal, Principal):
                raise ValueError("token values must be Principal instances")
            prepared.append((token, principal))
        self._tokens = tuple(prepared)

    def authenticate(self, token: str) -> Principal | None:
        if not isinstance(token, str) or not token:
            return None
        found: Principal | None = None
        for candidate, principal in self._tokens:
            if hmac.compare_digest(candidate, token):
                found = principal
        return found

    @classmethod
    def from_file(cls, path: Path) -> "StaticTokenAuthenticator":
        raw = json.loads(path.expanduser().read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("tokens"), dict):
            raise ValueError("auth file must contain a 'tokens' object")
        tokens: dict[str, Principal] = {}
        for token, payload in raw["tokens"].items():
            if not isinstance(token, str):
                raise ValueError("auth file token keys must be strings")
            tokens[token] = Principal.model_validate(payload)
        return cls(tokens)


class RememberRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)
    source: Source
    kind: MemoryKind = MemoryKind.SEMANTIC
    tags: tuple[str, ...] = ()
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    occurred_at: AwareDatetime | None = None
    valid_from: AwareDatetime | None = None
    valid_to: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None
    idempotency_key: str | None = Field(default=None, max_length=200)


class RecallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    limit: int = Field(default=10, ge=1, le=50)
    kinds: tuple[MemoryKind, ...] | None = None
    tags: tuple[str, ...] = ()
    mode: Literal["any", "all"] = "any"
    retrieval: Literal["lexical", "hybrid", "semantic"] = "hybrid"
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    relevance: RelevancePolicy | None = None
    include_inactive: bool = False
    include_expired: bool = False
    as_of: AwareDatetime | None = None
    exclude_conflicted: bool = False
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    # Access tracking is a write. It stays off unless the principal has the
    # write scope, so a read-only token cannot move counters through recall.
    track_access: bool = False


class ContextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    budget: int = Field(default=1_200, ge=32, le=200_000)
    reserve: int = Field(default=0, ge=0)
    max_items: int = Field(default=32, ge=1, le=500)
    style: Literal["plain", "markdown"] = "plain"
    counter: Literal["estimate", "whitespace"] = "estimate"
    candidates: int = Field(default=50, ge=1, le=100)
    retrieval: Literal["lexical", "hybrid", "semantic"] = "hybrid"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    budget: int = Field(default=1_200, ge=32, le=200_000)
    max_items: int = Field(default=32, ge=1, le=500)
    style: Literal["plain", "markdown"] = "plain"


class MaintenanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: RetentionPolicy = Field(default_factory=RetentionPolicy)
    apply: bool = False


class ForgetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: Literal["DELETE"]
    reason: str = Field(default="api request", min_length=1, max_length=500)


class DeletedResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_id: str
    deleted: bool = True


def _engine(request: Request) -> Engram:
    instance: Engram | None = getattr(request.app.state, "engram", None)
    if instance is None:
        raise HTTPException(status_code=503, detail="engine is not ready")
    return instance


def _authenticator(request: Request) -> StaticTokenAuthenticator:
    authenticator: StaticTokenAuthenticator | None = getattr(
        request.app.state, "authenticator", None
    )
    if authenticator is None:
        raise HTTPException(status_code=503, detail="authentication is not configured")
    return authenticator


def _principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> Principal:
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="expected Authorization: Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )
    limiter: InMemoryRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    principal = _authenticator(request).authenticate(token.strip())
    if principal is None:
        # Only failed attempts consume this bucket, so a valid client is not
        # penalized and a guessing loop hits a wall before it becomes a load test.
        client = request.client.host if request.client is not None else "unknown"
        if limiter is not None:
            retry_after = limiter.check(f"auth-failure:{client}")
            if retry_after:
                raise HTTPException(
                    status_code=429,
                    detail="too many failed authentication attempts",
                    headers={"Retry-After": str(retry_after)},
                )
        raise HTTPException(
            status_code=401,
            detail="invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if limiter is not None:
        retry_after = limiter.check(f"{principal.tenant_id}:{principal.subject}")
        if retry_after:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )
    return principal


def _tenant(
    principal: Annotated[Principal, Depends(_principal)],
    x_engram_tenant: Annotated[str | None, Header(alias="X-Engram-Tenant")] = None,
) -> str:
    if x_engram_tenant is not None and x_engram_tenant != principal.tenant_id:
        raise HTTPException(status_code=403, detail="tenant does not match the principal")
    return principal.tenant_id


def _require(principal: Principal, scope: str) -> None:
    if scope not in principal.scopes:
        raise HTTPException(status_code=403, detail=f"missing {scope} scope")


def _install_error_handlers(app: FastAPI) -> None:
    status_by_type: tuple[tuple[type[EngramError], int], ...] = (
        (NotFoundError, 404),
        (InvalidQueryError, 400),
        (InvalidInputError, 400),
        (IdempotencyConflictError, 409),
        (ConflictError, 409),
        (CycleError, 409),
        (InvalidStateError, 409),
        (EmbeddingError, 503),
        (StorageError, 503),
    )

    @app.exception_handler(EngramError)
    async def _handle(_request: Any, exc: EngramError) -> JSONResponse:
        status_code = 400
        for error_type, mapped in status_by_type:
            if isinstance(exc, error_type):
                status_code = mapped
                break
        # A 503 can carry a SQLite message or a provider URL. Keep the error
        # class for logs and clients, drop the text at the boundary.
        detail = "internal error" if status_code >= 500 else str(exc)
        return JSONResponse(
            status_code=status_code,
            content={"error": type(exc).__name__, "detail": detail},
        )


def _install_routes(app: FastAPI) -> None:
    PrincipalDep = Annotated[Principal, Depends(_principal)]
    TenantDep = Annotated[str, Depends(_tenant)]
    EngineDep = Annotated[Engram, Depends(_engine)]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        from engram import __version__

        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        if getattr(request.app.state, "draining", False):
            return JSONResponse(status_code=503, content={"status": "draining"})
        instance: Engram | None = getattr(request.app.state, "engram", None)
        if instance is None:
            return JSONResponse(status_code=503, content={"status": "not ready"})
        try:
            ready = instance.ping()
        except EngramError:
            ready = False
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not ready"},
        )

    @app.get("/v1/stats", response_model=MemoryStats)
    def stats(
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> MemoryStats:
        _require(principal, "read")
        return engram.stats(tenant)

    @app.get("/v1/health", response_model=MemoryHealth)
    def health(
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> MemoryHealth:
        _require(principal, "read")
        return engram.health(tenant)

    @app.post("/v1/memories", response_model=Memory, status_code=status.HTTP_201_CREATED)
    def remember(
        payload: RememberRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> Memory:
        _require(principal, "write")
        return engram.remember(
            tenant,
            payload.content,
            source=payload.source,
            kind=payload.kind,
            tags=payload.tags,
            importance=payload.importance,
            confidence=payload.confidence,
            occurred_at=payload.occurred_at,
            valid_from=payload.valid_from,
            valid_to=payload.valid_to,
            expires_at=payload.expires_at,
            idempotency_key=payload.idempotency_key,
            actor=f"api:{principal.subject}",
        )

    @app.get("/v1/memories/{memory_id}", response_model=Memory)
    def get_memory(
        memory_id: str,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> Memory:
        _require(principal, "read")
        return engram.get(tenant, memory_id)

    @app.get("/v1/memories/{memory_id}/explain", response_model=MemoryExplanation)
    def explain_memory(
        memory_id: str,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> MemoryExplanation:
        _require(principal, "read")
        return engram.explain(tenant, memory_id)

    @app.post("/v1/memories/{memory_id}/forget", response_model=DeletedResponse)
    def forget_memory(
        memory_id: str,
        payload: ForgetRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> DeletedResponse:
        _require(principal, "forget")
        engram.forget(tenant, memory_id, reason=payload.reason, actor=f"api:{principal.subject}")
        return DeletedResponse(memory_id=memory_id)

    @app.post("/v1/recall", response_model=RecallResponse)
    def recall(
        payload: RecallRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> RecallResponse:
        _require(principal, "read")
        if payload.track_access:
            _require(principal, "write")
        return engram.recall_with_diagnostics(
            tenant,
            payload.query,
            limit=payload.limit,
            kinds=payload.kinds,
            tags=payload.tags,
            mode=payload.mode,
            retrieval=payload.retrieval,
            min_similarity=payload.min_similarity,
            relevance=payload.relevance,
            include_inactive=payload.include_inactive,
            include_expired=payload.include_expired,
            as_of=payload.as_of,
            exclude_conflicted=payload.exclude_conflicted,
            since=payload.since,
            until=payload.until,
            track_access=payload.track_access,
        )

    @app.post("/v1/context", response_model=ContextPackage)
    def context(
        payload: ContextRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> ContextPackage:
        _require(principal, "read")
        counter = (
            CallableTokenCounter(
                lambda text: len(text.split()), name="estimate:whitespace", exact=False
            )
            if payload.counter == "whitespace"
            else EstimatedTokenCounter()
        )
        return engram.assemble_context(
            tenant,
            payload.query,
            policy=ContextPolicy(
                max_tokens=payload.budget,
                reserve_tokens=payload.reserve,
                max_items=payload.max_items,
            ),
            format=ContextFormat(style=payload.style),
            counter=counter,
            limit=payload.candidates,
            retrieval=payload.retrieval,
        )

    @app.post("/v1/predict", response_model=ContextPackage)
    def predict(
        payload: PredictRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> ContextPackage:
        _require(principal, "read")
        return engram.predict_context(
            tenant,
            payload.task,
            policy=ContextPolicy(max_tokens=payload.budget, max_items=payload.max_items),
            format=ContextFormat(style=payload.style),
        )

    @app.post("/v1/maintenance", response_model=MaintenanceReport)
    def maintenance(
        payload: MaintenanceRequest,
        engram: EngineDep,
        principal: PrincipalDep,
        tenant: TenantDep,
    ) -> MaintenanceReport:
        _require(principal, "maintain")
        if payload.apply and payload.policy.allow_hard_delete:
            _require(principal, "forget")
        return engram.run_maintenance(
            tenant,
            policy=payload.policy,
            dry_run=not payload.apply,
            actor=f"api:{principal.subject}",
        )


class BodyLimitMiddleware:
    """Refuse oversized bodies based on the bytes actually received.

    ``Content-Length`` is a hint, and a chunked request does not have one. This
    middleware buffers the body up to the limit and replays it to the app, so a
    lying or absent header cannot smuggle a larger body past the limit. It also
    runs before authentication, which means an unauthenticated peer can make the
    process buffer at most ``max_bytes`` and nothing more.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _declared_length(scope)
        if declared is _INVALID_LENGTH:
            await _plain_response(scope, receive, send, 400, "invalid content-length")
            return
        if declared is not None and declared > self.max_bytes:
            await _plain_response(scope, receive, send, 413, "request body too large")
            return

        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body = message.get("body", b"")
            total += len(body)
            if total > self.max_bytes:
                await _plain_response(scope, receive, send, 413, "request body too large")
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break

        buffered = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


_INVALID_LENGTH = -1


def _declared_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", ()):
        if name.lower() == b"content-length":
            try:
                declared = int(value)
            except (TypeError, ValueError):
                return _INVALID_LENGTH
            if declared < 0:
                return _INVALID_LENGTH
            return declared
    return None


async def _plain_response(
    scope: Scope,
    receive: Receive,
    send: Send,
    status_code: int,
    detail: str,
    headers: Mapping[str, str] | None = None,
) -> None:
    response = JSONResponse(
        status_code=status_code, content={"detail": detail}, headers=dict(headers or {})
    )
    await response(scope, receive, send)


class ConcurrencyLimitMiddleware:
    """Reject new requests instead of queueing them without bound."""

    def __init__(self, app: ASGIApp, *, max_concurrent: int = 32) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        self.app = app
        self._slots = asyncio.Semaphore(max_concurrent)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if self._slots.locked():
            await _plain_response(
                scope,
                receive,
                send,
                503,
                "server is at capacity",
                headers={"Retry-After": "1"},
            )
            return
        await self._slots.acquire()
        try:
            await self.app(scope, receive, send)
        finally:
            self._slots.release()


def _install_middleware(app: FastAPI, limits: ServerLimits) -> None:
    app.add_middleware(BodyLimitMiddleware, max_bytes=limits.max_body_bytes)
    app.add_middleware(ConcurrencyLimitMiddleware, max_concurrent=limits.max_concurrent_requests)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Cache-Control", "no-store")
        return response


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not low <= value <= high:
        raise RuntimeError(f"{name} must be between {low} and {high}")
    return value


def _limits_from_env() -> ServerLimits:
    try:
        return ServerLimits(
            max_body_bytes=_env_int("ENGRAM_MAX_BODY_BYTES", MAX_REQUEST_BYTES, 1_024, 16_000_000),
            max_concurrent_requests=_env_int("ENGRAM_MAX_CONCURRENT_REQUESTS", 32, 1, 1_000),
            rate_limit_per_minute=_env_int("ENGRAM_RATE_LIMIT_PER_MINUTE", 600, 0, 1_000_000),
            rate_limit_burst=_env_int("ENGRAM_RATE_LIMIT_BURST", 60, 1, 100_000),
        )
    except ValueError as exc:  # pragma: no cover - _env_int already checks ranges
        raise RuntimeError(f"invalid server limits: {exc}") from exc


def _configure(app: FastAPI, limits: ServerLimits) -> None:
    app.state.limits = limits
    app.state.rate_limiter = InMemoryRateLimiter(
        per_minute=limits.rate_limit_per_minute,
        burst=limits.rate_limit_burst,
    )
    _install_middleware(app, limits)
    _install_error_handlers(app)
    _install_routes(app)


def create_app(
    engram: Engram,
    authenticator: StaticTokenAuthenticator,
    *,
    title: str = "Engram API",
    limits: ServerLimits | None = None,
) -> FastAPI:
    if not isinstance(engram, Engram):
        raise TypeError("engram must be an Engram instance")
    if not isinstance(authenticator, StaticTokenAuthenticator):
        raise TypeError("authenticator must be a StaticTokenAuthenticator")
    resolved = limits if limits is not None else ServerLimits()
    if not isinstance(resolved, ServerLimits):
        raise TypeError("limits must be a ServerLimits instance")
    from engram import __version__

    app = FastAPI(title=title, version=__version__)
    app.state.engram = engram
    app.state.authenticator = authenticator
    _configure(app, resolved)
    return app


def create_app_from_env() -> FastAPI:
    """Factory for ``uvicorn --factory engram.api:create_app_from_env``.

    Reads ``ENGRAM_DB`` and ``ENGRAM_AUTH_FILE``. The auth file is the JSON
    mapping described by ``StaticTokenAuthenticator.from_file``. It is read once
    at startup and never logged.
    """
    db_path = Path(os.environ.get("ENGRAM_DB", "engram.db")).expanduser()
    auth_file = os.environ.get("ENGRAM_AUTH_FILE")
    if not auth_file:
        raise RuntimeError("ENGRAM_AUTH_FILE is required")
    authenticator = StaticTokenAuthenticator.from_file(Path(auth_file))
    limits = _limits_from_env()
    from engram import __version__

    @asynccontextmanager
    async def lifespan(application: Any) -> AsyncIterator[None]:
        with Engram(db_path) as engram:
            application.state.engram = engram
            application.state.draining = False
            try:
                yield
            finally:
                application.state.draining = True

    app = FastAPI(title="Engram API", version=__version__, lifespan=lifespan)
    app.state.authenticator = authenticator
    _configure(app, limits)
    return app
