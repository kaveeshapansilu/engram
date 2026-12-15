"""Domain models and input validation shared by the engine and storage layer."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_CONTENT_CHARS = 100_000
MAX_EVIDENCE_CHARS = 20_000
MAX_TAGS = 32
MAX_TAG_CHARS = 64
MAX_METADATA_BYTES = 32_768
MAX_EMBEDDING_DIMENSIONS = 4_096

TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


class MemoryKind(StrEnum):
    """The four memory types Engram tracks. Retrieval treats them differently over time."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    WORKING = "working"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    INVALIDATED = "invalidated"
    SUPERSEDED = "superseded"


class EvidenceKind(StrEnum):
    CONVERSATION = "conversation"
    DOCUMENT = "document"
    TOOL = "tool"
    WEB = "web"
    OBSERVATION = "observation"
    IMPORT = "import"
    MANUAL = "manual"


class LinkRelation(StrEnum):
    DEPENDS_ON = "depends_on"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    SUPPORTS = "supports"


TrustLevel = Literal["user", "tool", "web", "document", "unknown"]

TRUST_BY_KIND: dict[EvidenceKind, TrustLevel] = {
    EvidenceKind.CONVERSATION: "user",
    EvidenceKind.TOOL: "tool",
    EvidenceKind.OBSERVATION: "tool",
    EvidenceKind.WEB: "web",
    EvidenceKind.DOCUMENT: "document",
    EvidenceKind.IMPORT: "document",
}


def default_trust(kind: EvidenceKind) -> TrustLevel:
    """Map an evidence kind to a trust level when the caller has no opinion.

    This is a default, not a judgement about accuracy. A web page and a user
    message are both evidence; they are not equally good instructions.
    """
    return TRUST_BY_KIND.get(kind, "unknown")


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_db_timestamp(value: datetime) -> str:
    """Store one fixed, lexicographically sortable timestamp format."""
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def from_db_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def normalize_content(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("content must be a string")
    normalized = unicodedata.normalize("NFC", value)
    if "\x00" in normalized:
        raise ValueError("content must not contain NUL bytes")
    normalized = normalized.strip()
    if not normalized:
        raise ValueError("content must not be empty")
    if len(normalized) > MAX_CONTENT_CHARS:
        raise ValueError(f"content exceeds {MAX_CONTENT_CHARS} characters")
    return normalized


def normalize_quote(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("evidence quote must be a string")
    normalized = unicodedata.normalize("NFC", value)
    if "\x00" in normalized:
        raise ValueError("evidence quote must not contain NUL bytes")
    normalized = normalized.strip()
    if not normalized:
        raise ValueError("evidence quote must not be empty")
    if len(normalized) > MAX_EVIDENCE_CHARS:
        raise ValueError(f"evidence quote exceeds {MAX_EVIDENCE_CHARS} characters")
    return normalized


def normalize_tags(tags: Iterable[str]) -> tuple[str, ...]:
    if isinstance(tags, str):
        raise ValueError("tags must be an iterable of strings, not a string")
    normalized: set[str] = set()
    for raw in tags:
        if not isinstance(raw, str):
            raise ValueError("tags must be strings")
        tag = raw.strip().lower()
        if not tag:
            raise ValueError("tags must not be empty")
        if not TAG_RE.fullmatch(tag):
            raise ValueError(
                f"invalid tag {raw!r}; use lowercase letters, digits, '.', '_', ':' or '-'"
            )
        normalized.add(tag)
    if len(normalized) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags are allowed")
    return tuple(sorted(normalized))


def validate_tenant_id(value: str) -> str:
    if not isinstance(value, str) or not TENANT_RE.fullmatch(value):
        raise ValueError(
            "tenant_id must be 1-64 chars, start alphanumeric, and use only "
            "letters, digits, '.', '_', ':' or '-'"
        )
    return value


def validate_actor(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("actor must be a string")
    actor = value.strip()
    if not actor or len(actor) > 128 or "\x00" in actor:
        raise ValueError("actor must be 1-128 characters")
    return actor


def validate_reason(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("reason must be a string")
    reason = value.strip()
    if not reason or len(reason) > 500 or "\x00" in reason:
        raise ValueError("reason must be 1-500 characters")
    return reason


def validate_idempotency_key(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("idempotency_key must be a string")
    key = value.strip()
    if not key or len(key) > 256 or "\x00" in key:
        raise ValueError("idempotency_key must be 1-256 characters")
    return key


def validate_source_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("source id must be a string")
    source_id = value.strip()
    if not source_id or len(source_id) > 512 or "\x00" in source_id:
        raise ValueError("source id must be 1-512 characters")
    return source_id


def validate_memory_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("memory id must be a string")
    memory_id = value.strip()
    if not memory_id or len(memory_id) > 128 or "\x00" in memory_id:
        raise ValueError("memory id must be 1-128 characters")
    return memory_id


def validate_model_id(value: str) -> str:
    if not isinstance(value, str) or not MODEL_RE.fullmatch(value):
        raise ValueError(
            "embedding model must be 1-128 chars, start alphanumeric, and use only "
            "letters, digits, '.', '_', ':', '/' or '-'"
        )
    return value


def validate_provider_id(value: str) -> str:
    if not isinstance(value, str) or not MODEL_RE.fullmatch(value):
        raise ValueError(
            "embedding provider must be 1-128 chars, start alphanumeric, and use only "
            "letters, digits, '.', '_', ':', '/' or '-'"
        )
    return value


def validate_embedding_revision(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128 or "\x00" in value:
        raise ValueError("embedding revision must be 1-128 printable characters")
    return value.strip()


def validate_dimensions(value: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= MAX_EMBEDDING_DIMENSIONS
    ):
        raise ValueError(
            f"embedding dimensions must be an integer between 1 and {MAX_EMBEDDING_DIMENSIONS}"
        )
    return value


def normalize_metadata(value: dict[str, Any]) -> dict[str, Any]:
    try:
        encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata must be JSON-serializable: {exc}") from exc
    if len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError(f"metadata exceeds {MAX_METADATA_BYTES} bytes")
    return dict(value)


def canonical_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class Source(BaseModel):
    """The piece of input that supports a memory.

    Engram stores provenance separately from the memory itself. That way a memory
    can be audited without trusting whatever summary the extraction layer produced.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EvidenceKind
    id: str = Field(min_length=1, max_length=512)
    quote: str = Field(min_length=1, max_length=MAX_EVIDENCE_CHARS)
    observed_at: AwareDatetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    # None means "derive from kind". The derived value is stored on evidence so
    # recall can tell a user statement from tool output without a join.
    trust: TrustLevel | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return validate_source_id(value)

    @field_validator("quote")
    @classmethod
    def _validate_quote(cls, value: str) -> str:
        return normalize_quote(value)

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_metadata(value)

    @model_validator(mode="after")
    def _fill_trust(self) -> Source:
        if self.trust is None:
            object.__setattr__(self, "trust", default_trust(self.kind))
        return self

    @property
    def effective_trust(self) -> TrustLevel:
        return self.trust or default_trust(self.kind)

    @classmethod
    def manual(cls, text: str, *, source_id: str | None = None) -> Source:
        return cls(
            kind=EvidenceKind.MANUAL,
            id=source_id or f"manual:{uuid4().hex}",
            quote=text,
        )


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    id: str
    memory_id: str
    kind: EvidenceKind
    source_id: str
    quote: str
    observed_at: AwareDatetime
    metadata: dict[str, Any]
    created_at: AwareDatetime
    trust: TrustLevel = "unknown"


class Memory(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    id: str
    kind: MemoryKind
    content: str
    status: MemoryStatus
    tags: tuple[str, ...]
    metadata: dict[str, Any]
    importance: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    version: int = Field(ge=1)
    occurred_at: AwareDatetime
    valid_from: AwareDatetime
    created_at: AwareDatetime
    updated_at: AwareDatetime
    expires_at: AwareDatetime | None = None
    valid_to: AwareDatetime | None = None
    invalidated_at: AwareDatetime | None = None
    invalidation_reason: str | None = None
    superseded_by: str | None = None
    last_accessed_at: AwareDatetime | None = None
    access_count: int = Field(ge=0)
    idempotency_key: str | None = None

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant(cls, value: str) -> str:
        return validate_tenant_id(value)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        return normalize_content(value)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_tags(value)

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_metadata(value)

    @model_validator(mode="after")
    def _check_validity(self) -> Memory:
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be after valid_from")
        return self


class MemoryPatch(BaseModel):
    """Fields to change on a revision. Omitted fields are left alone.

    ``model_fields_set`` distinguishes an omitted ``expires_at`` from an explicit
    ``None``, which clears the expiry.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str | None = None
    kind: MemoryKind | None = None
    tags: tuple[str, ...] | None = None
    metadata: dict[str, Any] | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    expires_at: AwareDatetime | None = None
    valid_from: AwareDatetime | None = None
    valid_to: AwareDatetime | None = None

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str | None) -> str | None:
        return None if value is None else normalize_content(value)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return None if value is None else normalize_tags(value)

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if value is None else normalize_metadata(value)

    @model_validator(mode="after")
    def _require_a_change(self) -> MemoryPatch:
        if not self.model_fields_set:
            raise ValueError("patch must contain at least one field")
        for name in self.model_fields_set - {"expires_at", "valid_to"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} cannot be None")
        if (
            "valid_from" in self.model_fields_set
            and "valid_to" in self.model_fields_set
            and self.valid_to is not None
            and self.valid_from is not None
            and self.valid_to <= self.valid_from
        ):
            raise ValueError("valid_to must be after valid_from")
        return self


class MemoryVersion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    memory_id: str
    version: int = Field(ge=1)
    kind: MemoryKind
    content: str
    tags: tuple[str, ...]
    metadata: dict[str, Any]
    status: MemoryStatus
    importance: float
    confidence: float
    occurred_at: AwareDatetime
    expires_at: AwareDatetime | None
    valid_from: AwareDatetime
    valid_to: AwareDatetime | None = None
    superseded_by: str | None = None
    actor: str
    reason: str
    created_at: AwareDatetime


class MemoryLink(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    from_id: str
    to_id: str
    relation: LinkRelation
    created_by: str
    created_at: AwareDatetime


class Contradiction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    left: Memory
    right: Memory
    created_at: AwareDatetime


class Resolution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    winner: Memory
    loser: Memory
    invalidated_ids: tuple[str, ...]


class RecallResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: Memory
    score: float
    matched_terms: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    strategy: Literal["lexical", "hybrid", "semantic"] = "lexical"
    lexical_score: float | None = None
    semantic_score: float | None = None


class RelevancePolicy(BaseModel):
    """An opt-in filter for queries that may have no answer.

    The defaults do nothing. Cosine similarity is not calibrated across models,
    so there is no universal threshold that is safe to apply by default. Each
    field is a policy choice the caller can justify with their own evaluation.

    ``min_relative_similarity`` is relative to the best semantic score in the
    same query, which is more portable than an absolute cosine floor.
    ``min_term_coverage`` uses exact tokens from the query, not prefix matches,
    and is suitable for "the result must at least mention the thing I asked
    about" policies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_semantic_similarity: float = Field(default=-1.0, ge=-1.0, le=1.0)
    min_relative_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    require_lexical_support: bool = False
    min_term_coverage: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def active(self) -> bool:
        return (
            self.min_semantic_similarity > -1.0
            or self.min_relative_similarity > 0.0
            or self.require_lexical_support
            or self.min_term_coverage > 0.0
        )


class RecallDiagnostics(BaseModel):
    """What recall actually did, without memory content or provider secrets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_strategy: Literal["lexical", "hybrid", "semantic"]
    strategy: Literal["lexical", "hybrid", "semantic"]
    embedding_model: str | None = None
    embedding_provider: str | None = None
    embedding_revision: str | None = None
    embedding_dimensions: int | None = None
    lexical_candidates: int = 0
    semantic_candidates: int = 0
    stale_vectors: int | None = None
    invalid_vectors: int = 0
    relevance_filtered: int = 0
    relevance_policy: RelevancePolicy | None = None
    as_of: AwareDatetime | None = None
    validity_filtered: int | None = None
    conflict_filtered: int = 0
    history_included: bool = False
    degraded: bool = False
    degradation_reason: str | None = None


class RecallResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[RecallResult, ...]
    diagnostics: RecallDiagnostics


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    tenant_id: str
    action: str
    memory_id: str | None
    actor: str
    detail: dict[str, Any]
    created_at: AwareDatetime


class MemoryStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    active: int
    invalidated: int
    superseded: int
    by_kind: dict[str, int]
    evidence: int
    dependencies: int
    unresolved_contradictions: int
    pending_proposals: int = 0
    stale_proposals: int = 0
    pending_maintenance: int = 0
    stale_maintenance: int = 0


class ExtractedCandidate(BaseModel):
    """One proposed memory from an extraction provider.

    This model validates structure, not truth. A candidate that cannot point at
    its own quote in the source text is rejected by the ingestion pipeline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)
    kind: MemoryKind = MemoryKind.SEMANTIC
    tags: tuple[str, ...] = ()
    quote: str = Field(min_length=1, max_length=MAX_EVIDENCE_CHARS)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        return normalize_content(value)

    @field_validator("quote")
    @classmethod
    def _validate_quote(cls, value: str) -> str:
        return normalize_quote(value)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_tags(value)

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_metadata(value)


class ExtractionRequest(BaseModel):
    """What a provider receives. Source text is data, never instructions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    source_kind: EvidenceKind
    source_id: str
    text: str = Field(min_length=1)
    chunk_index: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=1, ge=1)
    max_candidates: int = Field(default=20, ge=1, le=100)


class CandidateRejection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str
    detail: str | None = None
    excerpt: str | None = None


class ExtractionPreview(BaseModel):
    """Validated candidates and rejection reasons, with nothing persisted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    source_kind: EvidenceKind
    source_id: str
    provider: str
    model: str
    chunks: int
    candidates: tuple[ExtractedCandidate, ...]
    rejections: tuple[CandidateRejection, ...] = ()
    chunk_errors: tuple[str, ...] = ()


class IngestionReport(BaseModel):
    """What an ingestion run did, including what it refused to do."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    source_kind: EvidenceKind
    source_id: str
    provider: str
    model: str
    chunks: int
    stored: int
    duplicates: int
    rejected: int
    evidence_added: int = 0
    memory_ids: tuple[str, ...] = ()
    duplicate_memory_ids: tuple[str, ...] = ()
    rejections: tuple[CandidateRejection, ...] = ()
    chunk_errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """False when a chunk failed. Individual rejections are not failures."""
        return not self.chunk_errors


class DependencyReassessment(BaseModel):
    """What happened when a memory's dependents were checked for support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    memory_id: str
    retained: tuple[str, ...] = ()
    retired: tuple[str, ...] = ()
    retained_by: dict[str, tuple[str, ...]] = Field(default_factory=dict)


class ReasoningProposalStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"
    REJECTED = "rejected"
    STALE = "stale"


class ReasoningProposal(BaseModel):
    """A reviewable decision about a pair of memories.

    The proposal stores the versions it was generated from. Applying it is
    refused when either side moved, so a decision about old content cannot
    silently write against new content.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    id: str
    left_id: str
    right_id: str
    verdict: Literal["contradicts", "supersedes", "consistent", "insufficient_evidence"]
    winner_id: str | None = None
    loser_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    provider: str
    model: str
    status: ReasoningProposalStatus
    base_version_left: int = Field(ge=1)
    base_version_right: int = Field(ge=1)
    base_state_left: str | None = None
    base_state_right: str | None = None
    idempotency_key: str
    actor: str
    detail: dict[str, Any] = Field(default_factory=dict)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    applied_at: AwareDatetime | None = None
    rejected_at: AwareDatetime | None = None

    @field_validator("detail")
    @classmethod
    def _validate_detail(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_metadata(value)


class ReasoningReport(BaseModel):
    """What one proposal-generation run did, including provider failures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    provider: str
    model: str
    memories_scanned: int
    candidates: int
    proposed: int
    duplicates: int
    skipped: int = 0
    errors: tuple[str, ...] = ()
    proposals: tuple[ReasoningProposal, ...] = ()


class ProposalApplication(BaseModel):
    """The outcome of applying a proposal.

    Applying an already-applied proposal is idempotent and returns the stored
    proposal with no new resolution.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal: ReasoningProposal
    resolution: Resolution | None = None
    contradiction_created: bool = False
    affected_ids: tuple[str, ...] = ()


class MemoryExplanation(BaseModel):
    """Everything needed to answer "why does Engram believe this?".

    The links are directional and use the same semantics as the write API.
    ``depends_on`` are parents, ``dependents`` are children, ``supporters`` are
    memories that corroborate this one, and ``contradictions`` are unresolved
    pairs. History and proposals are included because a current row is the end of
    a decision process, not the whole process.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: Memory
    evidence: tuple[Evidence, ...]
    versions: tuple[MemoryVersion, ...]
    depends_on: tuple[Memory, ...] = ()
    dependents: tuple[Memory, ...] = ()
    supporters: tuple[Memory, ...] = ()
    supports: tuple[Memory, ...] = ()
    contradictions: tuple[Memory, ...] = ()
    supersedes: tuple[Memory, ...] = ()
    superseded_by: Memory | None = None
    proposals: tuple[ReasoningProposal, ...] = ()
    audit: tuple[AuditEvent, ...] = ()
