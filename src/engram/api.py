"""HTTP service for Engram.

The service is deliberately thin. It authenticates a bearer token, resolves the
tenant from that principal, validates a bounded request model and calls the
engine. A tenant id supplied by the caller is never trusted: if the optional
``X-Engram-Tenant`` header disagrees with the principal, the request is refused.

FastAPI and uvicorn are optional dependencies. Importing this module without the
``server`` extra installed raises a clear error at app construction time.
"""

import hmac
import json
import os
from collections.abc import AsyncIterator, Mapping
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
    track_access: bool = True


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
    principal = _authenticator(request).authenticate(token.strip())
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail="invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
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
        return JSONResponse(
            status_code=status_code,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )


def _install_routes(app: FastAPI) -> None:
    PrincipalDep = Annotated[Principal, Depends(_principal)]
    TenantDep = Annotated[str, Depends(_tenant)]
    EngineDep = Annotated[Engram, Depends(_engine)]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        from engram import __version__

        return {"status": "ok", "version": __version__}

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
    scope: Scope, receive: Receive, send: Send, status_code: int, detail: str
) -> None:
    response = JSONResponse(status_code=status_code, content={"detail": detail})
    await response(scope, receive, send)


def _install_middleware(app: FastAPI) -> None:
    app.add_middleware(BodyLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Cache-Control", "no-store")
        return response


def create_app(
    engram: Engram,
    authenticator: StaticTokenAuthenticator,
    *,
    title: str = "Engram API",
) -> FastAPI:
    if not isinstance(engram, Engram):
        raise TypeError("engram must be an Engram instance")
    if not isinstance(authenticator, StaticTokenAuthenticator):
        raise TypeError("authenticator must be a StaticTokenAuthenticator")
    from engram import __version__

    app = FastAPI(title=title, version=__version__)
    app.state.engram = engram
    app.state.authenticator = authenticator
    _install_middleware(app)
    _install_error_handlers(app)
    _install_routes(app)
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
    from engram import __version__

    @asynccontextmanager
    async def lifespan(application: Any) -> AsyncIterator[None]:
        with Engram(db_path) as engram:
            application.state.engram = engram
            yield

    app = FastAPI(title="Engram API", version=__version__, lifespan=lifespan)
    app.state.authenticator = authenticator
    _install_middleware(app)
    _install_error_handlers(app)
    _install_routes(app)
    return app
