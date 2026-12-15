"""The public Engram engine.

Everything a caller can do goes through this class. SQL lives here on purpose:
the schema is small enough that splitting it into repositories would add seams
without making the invariants easier to see.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any, cast

from engram.context import (
    MAX_SUGGESTED_QUERIES,
    MAX_SUGGESTION_CHARS,
    ContextCandidate,
    ContextFormat,
    ContextPackage,
    ContextPolicy,
    ContextPredictionProvider,
    TokenCounter,
    pack_context,
    resolve_counter,
    score_memory,
)
from engram.db import Database
from engram.embeddings import (
    DEFAULT_RRF_K,
    VECTOR_SCORE_ERROR_BOUND,
    EmbeddingProvider,
    batch_dot_scores,
    normalize_vector,
    numpy_available,
    pack_vector,
    reciprocal_rank_fusion,
    stored_vector_similarity,
)
from engram.errors import (
    ConflictError,
    CycleError,
    EmbeddingError,
    IdempotencyConflictError,
    InvalidInputError,
    InvalidStateError,
    NotFoundError,
    StorageError,
)
from engram.extraction import (
    DEFAULT_MAX_CANDIDATES,
    MAX_CHUNKS,
    ExtractionProvider,
    TextChunk,
    chunk_text,
    locate_quote,
    normalize_source_text,
    validate_candidates,
)
from engram.maintenance import (
    MAX_SUMMARY_CHARS,
    MaintenanceAction,
    MaintenanceApplication,
    MaintenanceItem,
    MaintenanceProposal,
    MaintenanceProposalStatus,
    MaintenanceReport,
    MemoryAssessment,
    MemoryHealth,
    RetentionPolicy,
    content_key,
    maintenance_idempotency_key,
)
from engram.models import (
    AuditEvent,
    CandidateRejection,
    Contradiction,
    DependencyReassessment,
    Evidence,
    EvidenceKind,
    ExtractedCandidate,
    ExtractionPreview,
    ExtractionRequest,
    IngestionReport,
    LinkRelation,
    Memory,
    MemoryExplanation,
    MemoryKind,
    MemoryPatch,
    MemoryStats,
    MemoryStatus,
    MemoryVersion,
    ProposalApplication,
    ReasoningProposal,
    ReasoningProposalStatus,
    ReasoningReport,
    RecallDiagnostics,
    RecallResponse,
    RecallResult,
    RelevancePolicy,
    Resolution,
    Source,
    TrustLevel,
    canonical_json,
    content_sha256,
    from_db_timestamp,
    new_id,
    normalize_content,
    normalize_metadata,
    normalize_tags,
    to_db_timestamp,
    utc_now,
    validate_actor,
    validate_dimensions,
    validate_embedding_revision,
    validate_idempotency_key,
    validate_memory_id,
    validate_model_id,
    validate_provider_id,
    validate_reason,
    validate_source_id,
    validate_tenant_id,
)
from engram.reasoning import (
    ContradictionCandidate,
    ReasoningDecision,
    ReasoningProvider,
    ReasoningRequest,
    candidate_idempotency_key,
    generate_candidates,
    snapshot_with_evidence,
    validate_decision,
    validate_provider_config,
)
from engram.retrieval import (
    QueryMode,
    RetrievalStrategy,
    build_match_query,
    exact_term_coverage,
    extract_terms,
    query_terms,
    relevance_score,
    term_matches,
)

DEFAULT_RECALL_LIMIT = 10
MAX_RECALL_LIMIT = 100
MAX_FETCH_MULTIPLIER = 4
MAX_FETCH_ROWS = 400
RRF_CANDIDATE_FLOOR = 25
VECTOR_POOL_FLOOR = 128
VECTOR_SCAN_BATCH = 2_048
DEFAULT_MIN_SIMILARITY = 0.0
MAX_EMBED_BATCH = 256
MAX_REVISION_RETRIES = 3
LEXICAL_EXACT_BOOST = 0.15
RRF_SEMANTIC_WEIGHT = 0.6
EXACT_FUSION_BONUS = 0.6


@dataclass(frozen=True)
class _ScoredMemory:
    memory: Memory
    score: float
    lexical_score: float | None = None
    semantic_score: float | None = None


@dataclass(frozen=True)
class _ChunkExtraction:
    chunk: TextChunk
    source_id: str
    accepted: tuple[ExtractedCandidate, ...]
    rejections: tuple[CandidateRejection, ...]
    error: str | None


@dataclass(frozen=True)
class _CandidateWrite:
    """One validated candidate, ready to be persisted.

    The source and metadata are built once so the same object can be written by
    the per-memory path or the atomic document path without re-deriving offsets.
    """

    result: _ChunkExtraction
    candidate: ExtractedCandidate
    digest: str
    metadata: dict[str, Any]
    source: Source
    idempotency_key: str


TRUST_LEVELS = frozenset({"user", "tool", "web", "document", "unknown"})
MAX_EXTRACTION_CANDIDATES = 100
MAX_ATOMIC_CANDIDATES = 1_000
MAX_REASONING_MEMORIES = 500
MAX_REASONING_CANDIDATES = 50
MAX_MAINTENANCE_MEMORIES = 5_000
MAX_CONTEXT_DEPENDENCIES = 100
PREDICTION_RRF_K = 60
TRUST_RANK: dict[str, int] = {"unknown": 0, "web": 1, "document": 2, "tool": 3, "user": 4}


class _RevisionRace(Exception):
    """Internal signal: the observed row version moved before the write."""


class Engram:
    """A local-first memory store with tenant isolation and evidence-backed provenance.

    Pass a file path for a persistent database, or ``":memory:"`` for tests and
    short-lived processes.
    """

    def __init__(
        self,
        path: str | Path = "engram.db",
        *,
        busy_timeout_ms: int = 5_000,
        embedder: EmbeddingProvider | None = None,
        extractor: ExtractionProvider | None = None,
        reasoner: ReasoningProvider | None = None,
    ) -> None:
        self._embed_lock = RLock()
        self._embedder = embedder
        self._embedding_model: str | None = None
        self._embedding_provider: str | None = None
        self._embedding_revision: str | None = None
        self._embedding_dimensions: int | None = None
        if embedder is not None:
            (
                self._embedding_model,
                self._embedding_provider,
                self._embedding_revision,
                self._embedding_dimensions,
            ) = self._embedder_config(embedder)
        self._extractor = extractor
        self._extraction_provider: str | None = None
        self._extraction_model: str | None = None
        if extractor is not None:
            self._extraction_provider, self._extraction_model = self._extractor_config(extractor)
        self._reasoner = reasoner
        self._reasoning_provider: str | None = None
        self._reasoning_model: str | None = None
        if reasoner is not None:
            self._reasoning_provider, self._reasoning_model = validate_provider_config(reasoner)
        self._db = Database(path, busy_timeout_ms=busy_timeout_ms)

    @property
    def path(self) -> str:
        return self._db.path

    @property
    def schema_version(self) -> int:
        return self._db.schema_version()

    @property
    def embedding_model(self) -> str | None:
        """The model name vectors are stored under, or None for lexical only."""
        return self._embedding_model

    @property
    def embedding_provider(self) -> str | None:
        return self._embedding_provider

    @property
    def embedding_revision(self) -> str | None:
        return self._embedding_revision

    @property
    def extraction_provider(self) -> str | None:
        return self._extraction_provider

    @property
    def extraction_model(self) -> str | None:
        return self._extraction_model

    @property
    def reasoning_provider(self) -> str | None:
        return self._reasoning_provider

    @property
    def reasoning_model(self) -> str | None:
        return self._reasoning_model

    def ping(self) -> bool:
        """Check that the database connection still answers a query."""
        return self._db.ping()

    def backup(self, destination: str | Path) -> Path:
        """Write a consistent snapshot with SQLite's online backup API.

        The snapshot includes committed WAL content and does not need writers to
        stop. The destination must not exist, so a typo cannot clobber a file.
        Restoring is a file swap while no process has the database open.
        """
        target_path = Path(destination).expanduser()
        if self._db.path != ":memory:":
            source_path = Path(self._db.path)
            if target_path.resolve() == source_path.resolve():
                raise InvalidInputError("backup destination is the live database")
        if target_path.exists():
            raise InvalidInputError(f"backup destination already exists: {target_path}")
        if target_path.is_dir():
            raise InvalidInputError(f"backup destination is a directory: {target_path}")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Create the file ourselves so it is private from the first byte and
        # O_EXCL closes the race between the exists check and SQLite's connect.
        try:
            descriptor = os.open(target_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
        except FileExistsError as exc:
            raise InvalidInputError(f"backup destination already exists: {target_path}") from exc
        except OSError as exc:
            raise StorageError(f"could not create backup destination: {exc}") from exc
        try:
            target = sqlite3.connect(str(target_path))
        except sqlite3.Error as exc:
            target_path.unlink(missing_ok=True)
            raise StorageError(f"could not open backup destination: {exc}") from exc
        try:
            with self._db.read() as conn:
                conn.backup(target)
        except sqlite3.Error as exc:
            target.close()
            target_path.unlink(missing_ok=True)
            raise StorageError(f"backup failed: {exc}") from exc
        except BaseException:
            target.close()
            target_path.unlink(missing_ok=True)
            raise
        target.close()
        return target_path

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Engram:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def remember(
        self,
        tenant_id: str,
        content: str,
        *,
        source: Source,
        kind: MemoryKind | str = MemoryKind.SEMANTIC,
        tags: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
        importance: float = 0.5,
        confidence: float = 1.0,
        occurred_at: datetime | None = None,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
        expires_at: datetime | None = None,
        idempotency_key: str | None = None,
        actor: str = "api",
    ) -> Memory:
        """Store one memory with at least one piece of evidence.

        ``occurred_at`` is when the fact happened. ``valid_from`` and ``valid_to``
        are the interval in which the claim is true. A missing ``valid_to`` means
        the interval is open, not that it was invented. Reusing an
        ``idempotency_key`` with the same content returns the original memory.
        """
        tenant = self._tenant(tenant_id)
        text = self._content(content)
        source = self._source(source)
        memory_kind = self._kind(kind)
        tag_tuple = self._tags(tags)
        meta = self._metadata(metadata)
        importance = self._probability(importance, "importance")
        confidence = self._probability(confidence, "confidence")
        actor = self._actor(actor)
        observed = self._aware(occurred_at, "occurred_at") if occurred_at else None
        occurrence = observed or source.observed_at.astimezone(UTC)
        starts = self._aware(valid_from, "valid_from") if valid_from else occurrence
        ends = self._aware(valid_to, "valid_to") if valid_to else None
        self._validate_validity(starts, ends)
        expiry = self._aware(expires_at, "expires_at") if expires_at else None
        key = self._idempotency_key(idempotency_key)
        digest = content_sha256(text)

        # Check before embedding so replaying an ingestion key does not call the
        # provider again.
        if key is not None:
            with self._db.read() as conn:
                existing = conn.execute(
                    "SELECT * FROM memories WHERE tenant_id = ? AND idempotency_key = ?",
                    (tenant, key),
                ).fetchone()
            if existing is not None:
                if existing["content_sha256"] != digest:
                    raise IdempotencyConflictError(
                        f"idempotency key {key!r} was already used for different content"
                    )
                return self._memory_from_row(existing)

        # Embed before the write transaction. A provider failure must not leave a
        # memory without its vector, and the write lock should not cover a network
        # call. A concurrent writer with the same key is handled inside the
        # transaction below.
        vector = self._embed_texts([text])[0] if self._embedder is not None else None
        now = utc_now()
        memory = self._build_memory(
            tenant=tenant,
            text=text,
            source=source,
            kind=memory_kind,
            tags=tag_tuple,
            metadata=meta,
            importance=importance,
            confidence=confidence,
            occurred_at=occurrence,
            valid_from=starts,
            valid_to=ends,
            expires_at=expiry,
            idempotency_key=key,
            now=now,
        )

        with self._db.write() as conn:
            if key is not None:
                existing = conn.execute(
                    "SELECT * FROM memories WHERE tenant_id = ? AND idempotency_key = ?",
                    (tenant, key),
                ).fetchone()
                if existing is not None:
                    if existing["content_sha256"] != content_sha256(text):
                        raise IdempotencyConflictError(
                            f"idempotency key {key!r} was already used for different content"
                        )
                    return self._memory_from_row(existing)

            self._insert_memory_row(
                conn,
                memory=memory,
                source=source,
                actor=actor,
                now=now,
                digest=digest,
                vector=vector,
            )
        return memory

    def revise(
        self,
        tenant_id: str,
        memory_id: str,
        patch: MemoryPatch,
        *,
        source: Source | None = None,
        expected_version: int | None = None,
        reason: str = "revised",
        actor: str = "api",
        cascade: bool = False,
    ) -> Memory:
        """Apply a patch and keep the previous version in history.

        A content change requires new evidence. If ``cascade`` is true, active
        memories that depend on this one are invalidated.

        Inference never runs while the write lock is held. If another writer
        changes the row after we embed, the transaction rolls back and we retry
        against the new version. When the caller pins ``expected_version``, losing
        that race is their conflict, not an invitation to retry silently.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        if not isinstance(patch, MemoryPatch):
            raise InvalidInputError("patch must be a MemoryPatch")
        actor = self._actor(actor)
        reason = self._reason(reason)
        if expected_version is not None and (
            not isinstance(expected_version, int)
            or isinstance(expected_version, bool)
            or expected_version < 1
        ):
            raise InvalidInputError("expected_version must be a positive integer")
        if source is not None:
            source = self._source(source)

        fields = patch.model_fields_set
        patched_content = (
            self._content(patch.content)
            if "content" in fields and patch.content is not None
            else None
        )
        vector: tuple[float, ...] | None = None

        for _ in range(MAX_REVISION_RETRIES):
            with self._db.read() as conn:
                probe_row = self._fetch_memory_row(conn, tenant, memory_id)
                if probe_row is None:
                    raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
                probe = self._memory_from_row(probe_row)
                if probe.status is not MemoryStatus.ACTIVE:
                    raise InvalidStateError(
                        f"memory {memory_id!r} is {probe.status.value} and cannot be revised"
                    )
                if expected_version is not None and probe.version != expected_version:
                    raise ConflictError(
                        f"expected version {expected_version}, found {probe.version}"
                    )

            content_changes = patched_content is not None and patched_content != probe.content
            if content_changes and source is None:
                raise InvalidInputError("a content change needs evidence from a new source")
            # The vector depends on the patched content, not on the row version:
            # if a retry sees different metadata but the same text, reuse it.
            if content_changes and self._embedder is not None and vector is None:
                vector = self._embed_texts([cast(str, patched_content)])[0]

            try:
                return self._apply_revision(
                    tenant=tenant,
                    memory_id=memory_id,
                    patch=patch,
                    fields=fields,
                    patched_content=patched_content,
                    source=source,
                    expected_version=expected_version,
                    actor=actor,
                    reason=reason,
                    cascade=cascade,
                    vector=vector,
                    observed_version=probe.version,
                )
            except _RevisionRace:
                if expected_version is not None:
                    raise ConflictError(
                        f"memory {memory_id!r} changed while the revision was being applied"
                    ) from None
                continue

        raise ConflictError(
            f"memory {memory_id!r} kept changing during {MAX_REVISION_RETRIES} revision attempts"
        )

    def _apply_revision(
        self,
        *,
        tenant: str,
        memory_id: str,
        patch: MemoryPatch,
        fields: set[str],
        patched_content: str | None,
        source: Source | None,
        expected_version: int | None,
        actor: str,
        reason: str,
        cascade: bool,
        vector: tuple[float, ...] | None,
        observed_version: int,
    ) -> Memory:
        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            current = self._memory_from_row(row)
            if current.version != observed_version:
                # Another writer got here first. Roll back and let revise() decide
                # whether to retry or report the caller's version conflict.
                raise _RevisionRace
            if current.status is not MemoryStatus.ACTIVE:
                raise InvalidStateError(
                    f"memory {memory_id!r} is {current.status.value} and cannot be revised"
                )
            if expected_version is not None and current.version != expected_version:
                raise ConflictError(f"expected version {expected_version}, found {current.version}")

            new_content = current.content
            if "content" in fields:
                if patched_content is None:
                    raise InvalidInputError("content cannot be None")
                new_content = patched_content
            new_kind = current.kind
            if "kind" in fields:
                if patch.kind is None:
                    raise InvalidInputError("kind cannot be None")
                new_kind = self._kind(patch.kind)
            new_tags = current.tags
            if "tags" in fields:
                if patch.tags is None:
                    raise InvalidInputError("tags cannot be None")
                new_tags = self._tags(patch.tags)
            new_metadata = current.metadata
            if "metadata" in fields:
                if patch.metadata is None:
                    raise InvalidInputError("metadata cannot be None")
                new_metadata = self._metadata(patch.metadata)
            new_importance = current.importance
            if "importance" in fields:
                if patch.importance is None:
                    raise InvalidInputError("importance cannot be None")
                new_importance = self._probability(patch.importance, "importance")
            new_confidence = current.confidence
            if "confidence" in fields:
                if patch.confidence is None:
                    raise InvalidInputError("confidence cannot be None")
                new_confidence = self._probability(patch.confidence, "confidence")
            new_expiry = current.expires_at
            if "expires_at" in fields:
                new_expiry = (
                    self._aware(patch.expires_at, "expires_at")
                    if patch.expires_at is not None
                    else None
                )
            new_valid_from = current.valid_from
            if "valid_from" in fields:
                if patch.valid_from is None:
                    raise InvalidInputError("valid_from cannot be None")
                new_valid_from = self._aware(patch.valid_from, "valid_from")
            new_valid_to = current.valid_to
            if "valid_to" in fields:
                new_valid_to = (
                    self._aware(patch.valid_to, "valid_to") if patch.valid_to is not None else None
                )
            self._validate_validity(new_valid_from, new_valid_to)

            changed: list[str] = []
            if new_content != current.content:
                changed.append("content")
            if new_kind is not current.kind:
                changed.append("kind")
            if new_tags != current.tags:
                changed.append("tags")
            if new_metadata != current.metadata:
                changed.append("metadata")
            if new_importance != current.importance:
                changed.append("importance")
            if new_confidence != current.confidence:
                changed.append("confidence")
            if new_expiry != current.expires_at:
                changed.append("expires_at")
            if new_valid_from != current.valid_from:
                changed.append("valid_from")
            if new_valid_to != current.valid_to:
                changed.append("valid_to")

            if not changed:
                if source is not None:
                    inserted = self._insert_evidence(conn, current, source, now)
                    if inserted is not None:
                        self._audit(
                            conn,
                            tenant=tenant,
                            action="memory.evidence_added",
                            memory_id=memory_id,
                            actor=actor,
                            detail={"source_id": source.id},
                            created_at=now,
                        )
                return current

            if "content" in changed and source is None:
                raise InvalidInputError("a content change needs evidence from a new source")
            if "content" in changed and self._embedder is not None and vector is None:
                # The text was unchanged when we probed and changed before this
                # transaction. Retry with a vector for the new text; never call the
                # provider while the write transaction is open.
                raise _RevisionRace

            revised = current.model_copy(
                update={
                    "content": new_content,
                    "kind": new_kind,
                    "tags": new_tags,
                    "metadata": new_metadata,
                    "importance": new_importance,
                    "confidence": new_confidence,
                    "expires_at": new_expiry,
                    "valid_from": new_valid_from,
                    "valid_to": new_valid_to,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            conn.execute(
                """
                UPDATE memories
                SET kind = ?, content = ?, content_sha256 = ?, tags = ?, tags_text = ?,
                    metadata = ?, importance = ?, confidence = ?, version = ?,
                    updated_at = ?, expires_at = ?, valid_from = ?, valid_to = ?
                WHERE tenant_id = ? AND id = ? AND version = ?
                """,
                (
                    revised.kind.value,
                    revised.content,
                    content_sha256(revised.content),
                    canonical_json(list(revised.tags)),
                    " ".join(revised.tags),
                    canonical_json(revised.metadata),
                    revised.importance,
                    revised.confidence,
                    revised.version,
                    to_db_timestamp(revised.updated_at),
                    to_db_timestamp(revised.expires_at) if revised.expires_at else None,
                    to_db_timestamp(revised.valid_from),
                    to_db_timestamp(revised.valid_to) if revised.valid_to else None,
                    tenant,
                    memory_id,
                    observed_version,
                ),
            )
            if source is not None:
                self._insert_evidence(conn, revised, source, now)
            self._insert_version(conn, revised, actor=actor, reason=reason, created_at=now)
            if "content" in changed and vector is not None:
                self._store_embedding(
                    conn,
                    tenant=tenant,
                    memory_id=memory_id,
                    content_hash=content_sha256(revised.content),
                    vector=vector,
                    now=now,
                )
            invalidated: list[str] = []
            if cascade:
                invalidated = self._cascade_invalidate(
                    conn,
                    tenant=tenant,
                    source_id=memory_id,
                    reason=f"dependency {memory_id} revised",
                    actor=actor,
                    now=now,
                )
            self._audit(
                conn,
                tenant=tenant,
                action="memory.revised",
                memory_id=memory_id,
                actor=actor,
                detail={
                    "changed": changed,
                    "version": revised.version,
                    "content_sha256": content_sha256(revised.content),
                    "cascade_invalidated": invalidated,
                },
                created_at=now,
            )
        return revised

    def invalidate(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        reason: str = "invalidated",
        actor: str = "api",
        cascade: bool = True,
    ) -> Memory:
        """Retire a memory. By default its active dependents are retired too."""
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        if not isinstance(cascade, bool):
            raise InvalidInputError("cascade must be a boolean")

        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            current = self._memory_from_row(row)
            if current.status is MemoryStatus.INVALIDATED:
                return current
            if current.status is MemoryStatus.SUPERSEDED:
                raise InvalidStateError("a superseded memory cannot be invalidated")
            invalidated = self._cascade_invalidate(
                conn,
                tenant=tenant,
                source_id=memory_id,
                reason=reason,
                actor=actor,
                now=now,
                include_source=True,
                cascade=cascade,
            )
            updated = self._fetch_memory_row(conn, tenant, memory_id)
            if updated is None:
                raise NotFoundError(f"memory {memory_id!r} disappeared during invalidation")
            self._audit(
                conn,
                tenant=tenant,
                action="memory.invalidated",
                memory_id=memory_id,
                actor=actor,
                detail={"reason": reason, "invalidated": invalidated},
                created_at=now,
            )
            return self._memory_from_row(updated)

    def forget(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        reason: str = "user request",
        actor: str = "api",
    ) -> None:
        """Hard-delete a memory, its evidence and its version history.

        Active dependents are invalidated first rather than left pointing at a row
        that no longer exists. The audit event keeps only identifiers and a hash.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        reason = self._reason(reason)
        actor = self._actor(actor)

        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            memory = self._memory_from_row(row)
            deleted_summaries = self._delete_derived_summaries(
                conn,
                tenant=tenant,
                memory_id=memory_id,
                actor=actor,
                now=now,
            )
            invalidated = self._cascade_invalidate(
                conn,
                tenant=tenant,
                source_id=memory_id,
                reason=f"dependency {memory_id} was deleted",
                actor=actor,
                now=now,
                include_source=False,
                cascade=True,
            )
            conn.execute("DELETE FROM memories WHERE tenant_id = ? AND id = ?", (tenant, memory_id))
            self._audit(
                conn,
                tenant=tenant,
                action="memory.forgotten",
                memory_id=memory_id,
                actor=actor,
                detail={
                    "reason": reason,
                    "content_sha256": content_sha256(memory.content),
                    "invalidated_dependents": invalidated,
                    "derived_summaries": deleted_summaries,
                },
                created_at=now,
            )

    def embed_pending(
        self,
        tenant_id: str,
        *,
        batch_size: int = 32,
        include_inactive: bool = False,
        actor: str = "api",
    ) -> int:
        """Embed memories that lack a current vector for the configured model.

        Batches commit independently. If the provider fails halfway, earlier
        batches stay indexed, memory rows are untouched, and the caller can run
        the method again to continue. Returns the number of vectors written.
        """
        tenant = self._tenant(tenant_id)
        if self._embedder is None:
            raise InvalidStateError("no embedding provider is configured")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= MAX_EMBED_BATCH
        ):
            raise InvalidInputError(
                f"batch_size must be an integer between 1 and {MAX_EMBED_BATCH}"
            )
        if not isinstance(include_inactive, bool):
            raise InvalidInputError("include_inactive must be a boolean")
        actor = self._actor(actor)
        model = cast(str, self._embedding_model)
        provider = cast(str, self._embedding_provider)
        revision = cast(str, self._embedding_revision)
        dimensions = cast(int, self._embedding_dimensions)
        status_clause = "" if include_inactive else "AND m.status = 'active'"
        query = f"""
            SELECT m.id, m.content, m.content_sha256, m.created_at
            FROM memories AS m
            WHERE m.tenant_id = ?
              {status_clause}
              AND (m.created_at > ? OR (m.created_at = ? AND m.id > ?))
              AND NOT EXISTS (
                  SELECT 1 FROM memory_embeddings AS e
                  WHERE e.tenant_id = m.tenant_id
                    AND e.memory_id = m.id
                    AND e.model = ?
                    AND e.provider = ?
                    AND e.revision = ?
                    AND e.dimensions = ?
                    AND e.content_sha256 = m.content_sha256
              )
            ORDER BY m.created_at ASC, m.id ASC
            LIMIT ?
            """  # noqa: S608 - status_clause is a fixed internal string

        embedded = 0
        cursor_created = ""
        cursor_id = ""
        while True:
            with self._db.read() as conn:
                rows = conn.execute(
                    query,
                    (
                        tenant,
                        cursor_created,
                        cursor_created,
                        cursor_id,
                        model,
                        provider,
                        revision,
                        dimensions,
                        batch_size,
                    ),
                ).fetchall()
            if not rows:
                break

            vectors = self._embed_texts([str(row["content"]) for row in rows])
            now = utc_now()
            with self._db.write() as conn:
                for row, vector in zip(rows, vectors, strict=True):
                    current = conn.execute(
                        """
                        SELECT content_sha256 FROM memories
                        WHERE tenant_id = ? AND id = ?
                        """,
                        (tenant, str(row["id"])),
                    ).fetchone()
                    if current is None or current["content_sha256"] != row["content_sha256"]:
                        continue
                    self._store_embedding(
                        conn,
                        tenant=tenant,
                        memory_id=str(row["id"]),
                        content_hash=str(row["content_sha256"]),
                        vector=vector,
                        now=now,
                    )
                    embedded += 1

            last = rows[-1]
            cursor_created = str(last["created_at"])
            cursor_id = str(last["id"])

        if embedded:
            with self._db.write() as conn:
                self._audit(
                    conn,
                    tenant=tenant,
                    action="embeddings.backfilled",
                    memory_id=None,
                    actor=actor,
                    detail={
                        "model": model,
                        "count": embedded,
                        "include_inactive": include_inactive,
                    },
                    created_at=utc_now(),
                )
        return embedded

    def extract_candidates(
        self,
        tenant_id: str,
        text: str,
        *,
        source_kind: EvidenceKind | str,
        source_id: str,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
    ) -> ExtractionPreview:
        """Run extraction and validation without writing anything.

        Useful for inspecting what a provider would store, and for wiring a
        confirmation step in front of ingestion. Rejections are returned, not
        raised: a single bad candidate should not hide the good ones.
        """
        tenant = self._tenant(tenant_id)
        kind = self._evidence_kind(source_kind)
        source = self._source_id(source_id)
        body = self._ingest_text(text)
        limit = self._candidate_limit(max_candidates)
        results = self._extract_chunks(
            tenant=tenant,
            text=body,
            kind=kind,
            source_id=source,
            max_candidates=limit,
        )
        _, provider, model = self._extraction_identity()
        return ExtractionPreview(
            tenant_id=tenant,
            source_kind=kind,
            source_id=source,
            provider=provider,
            model=model,
            chunks=len(results),
            candidates=tuple(candidate for result in results for candidate in result.accepted),
            rejections=tuple(rejection for result in results for rejection in result.rejections),
            chunk_errors=tuple(result.error for result in results if result.error is not None),
        )

    def ingest(
        self,
        tenant_id: str,
        text: str,
        *,
        source_kind: EvidenceKind | str,
        source_id: str,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
        trust: TrustLevel | None = None,
        atomic: bool = False,
        actor: str = "ingestion",
    ) -> IngestionReport:
        """Extract candidates from a document and store the ones that survive.

        Every stored memory carries the quote that supports it and the offsets of
        that quote in the chunk. Chunks that fail extraction are reported and do
        not stop the rest of the document.

        By default writes commit per memory. A crash can leave a replay-safe
        prefix of the document, because the idempotency keys are derived from the
        source and content. Pass ``atomic=True`` to persist the whole document in
        one transaction; extraction, validation and embedding still happen before
        the transaction starts. Atomic ingestion is bounded so one bad document
        cannot hold the write lock for an unbounded time.

        Exact duplicate content in the tenant is skipped rather than merged. A
        second source with the same quote is independent evidence and is attached
        to the existing memory. Repeating the same source and quote is a replay
        and writes nothing.
        """
        tenant = self._tenant(tenant_id)
        kind = self._evidence_kind(source_kind)
        source = self._source_id(source_id)
        body = self._ingest_text(text)
        limit = self._candidate_limit(max_candidates)
        trust_value = self._trust(trust)
        actor = self._actor(actor)
        if not isinstance(atomic, bool):
            raise InvalidInputError("atomic must be a boolean")
        results = self._extract_chunks(
            tenant=tenant,
            text=body,
            kind=kind,
            source_id=source,
            max_candidates=limit,
        )
        _, provider, model = self._extraction_identity()

        writes = self._candidate_writes(
            results,
            kind=kind,
            trust=trust_value,
            provider=provider,
            model=model,
            source_id=source,
        )
        if atomic and len(writes) > MAX_ATOMIC_CANDIDATES:
            raise InvalidInputError(
                f"atomic ingestion is limited to {MAX_ATOMIC_CANDIDATES} candidates; "
                "split the source or use atomic=False"
            )

        if not atomic:
            # Skip the provider call for candidates that are already stored. The
            # transaction re-checks, so a race can only add an extra embedding
            # call, never a duplicate row.
            known = self._existing_active_memories(tenant, [write.digest for write in writes])
            stored = 0
            duplicates = 0
            evidence_added = 0
            memory_ids: list[str] = []
            duplicate_ids: list[str] = []
            for write in writes:
                vector = None
                if self._embedder is not None and write.digest not in known:
                    vector = self._embed_texts([write.candidate.content])[0]
                memory_id, was_stored, added = self._persist_candidate(
                    tenant=tenant,
                    write=write,
                    vector=vector,
                    actor=actor,
                )
                if was_stored:
                    stored += 1
                    memory_ids.append(memory_id)
                else:
                    duplicates += 1
                    if memory_id not in duplicate_ids:
                        duplicate_ids.append(memory_id)
                    if added:
                        evidence_added += 1
        else:
            # One bounded transaction. The provider has already run, so the lock
            # covers SQLite writes only. A failure rolls the whole document back.
            vectors: list[tuple[float, ...] | None] = []
            if self._embedder is not None and writes:
                embedded = self._embed_texts([write.candidate.content for write in writes])
                vectors = list(embedded)
            else:
                vectors = [None] * len(writes)
            stored = 0
            duplicates = 0
            evidence_added = 0
            memory_ids = []
            duplicate_ids = []
            now = utc_now()
            with self._db.write() as conn:
                for write, vector in zip(writes, vectors, strict=True):
                    memory_id, was_stored, added = self._persist_candidate_in_conn(
                        conn,
                        tenant=tenant,
                        write=write,
                        vector=vector,
                        actor=actor,
                        now=now,
                    )
                    if was_stored:
                        stored += 1
                        memory_ids.append(memory_id)
                    else:
                        duplicates += 1
                        if memory_id not in duplicate_ids:
                            duplicate_ids.append(memory_id)
                        if added:
                            evidence_added += 1

        rejections = tuple(rejection for result in results for rejection in result.rejections)
        return IngestionReport(
            tenant_id=tenant,
            source_kind=kind,
            source_id=source,
            provider=provider,
            model=model,
            chunks=len(results),
            stored=stored,
            duplicates=duplicates,
            rejected=len(rejections),
            evidence_added=evidence_added,
            memory_ids=tuple(memory_ids),
            duplicate_memory_ids=tuple(duplicate_ids),
            rejections=rejections,
            chunk_errors=tuple(result.error for result in results if result.error is not None),
        )

    def link(
        self,
        tenant_id: str,
        from_id: str,
        to_id: str,
        *,
        relation: LinkRelation | str = LinkRelation.DEPENDS_ON,
        actor: str = "api",
    ) -> bool:
        """Create a dependency or contradiction link. Returns False if it existed.

        Dependency links are checked for cycles before insertion. A memory cannot
        depend, directly or transitively, on something that already depends on it.
        """
        tenant = self._tenant(tenant_id)
        from_id = self._memory_id(from_id)
        to_id = self._memory_id(to_id)
        actor = self._actor(actor)
        try:
            link_relation = LinkRelation(relation)
        except ValueError as exc:
            raise InvalidInputError(f"unknown link relation: {relation!r}") from exc
        if from_id == to_id:
            raise CycleError("a memory cannot link to itself")

        now = utc_now()
        with self._db.write() as conn:
            if self._fetch_memory_row(conn, tenant, from_id) is None:
                raise NotFoundError(f"memory {from_id!r} does not exist in tenant {tenant!r}")
            if self._fetch_memory_row(conn, tenant, to_id) is None:
                raise NotFoundError(f"memory {to_id!r} does not exist in tenant {tenant!r}")

            left, right = from_id, to_id
            if link_relation is LinkRelation.CONTRADICTS:
                left, right = sorted((from_id, to_id))
            elif link_relation is LinkRelation.DEPENDS_ON and self._would_cycle(
                conn, tenant, from_id, to_id
            ):
                raise CycleError(f"linking {from_id!r} to {to_id!r} would create a cycle")

            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO memory_links
                    (tenant_id, from_id, to_id, relation, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (tenant, left, right, link_relation.value, actor, to_db_timestamp(now)),
            )
            created = cursor.rowcount == 1
            if created:
                self._audit(
                    conn,
                    tenant=tenant,
                    action="memory.linked",
                    memory_id=left,
                    actor=actor,
                    detail={"from_id": left, "to_id": right, "relation": link_relation.value},
                    created_at=now,
                )
            return created

    def unlink(
        self,
        tenant_id: str,
        from_id: str,
        to_id: str,
        *,
        relation: LinkRelation | str = LinkRelation.DEPENDS_ON,
        actor: str = "api",
    ) -> bool:
        tenant = self._tenant(tenant_id)
        from_id = self._memory_id(from_id)
        to_id = self._memory_id(to_id)
        actor = self._actor(actor)
        try:
            link_relation = LinkRelation(relation)
        except ValueError as exc:
            raise InvalidInputError(f"unknown link relation: {relation!r}") from exc

        left, right = from_id, to_id
        if link_relation is LinkRelation.CONTRADICTS:
            left, right = sorted((from_id, to_id))

        now = utc_now()
        with self._db.write() as conn:
            cursor = conn.execute(
                """
                DELETE FROM memory_links
                WHERE tenant_id = ? AND from_id = ? AND to_id = ? AND relation = ?
                """,
                (tenant, left, right, link_relation.value),
            )
            removed = cursor.rowcount == 1
            if removed:
                self._audit(
                    conn,
                    tenant=tenant,
                    action="memory.unlinked",
                    memory_id=left,
                    actor=actor,
                    detail={"from_id": left, "to_id": right, "relation": link_relation.value},
                    created_at=now,
                )
            return removed

    def resolve_contradiction(
        self,
        tenant_id: str,
        left_id: str,
        right_id: str,
        *,
        winner_id: str,
        reason: str = "contradiction resolved",
        actor: str = "api",
        cascade: bool = True,
    ) -> Resolution:
        """Mark one side of a contradiction as superseded and retire its dependents."""
        tenant = self._tenant(tenant_id)
        left_id = self._memory_id(left_id)
        right_id = self._memory_id(right_id)
        winner_id = self._memory_id(winner_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        if left_id == right_id:
            raise InvalidInputError("a contradiction needs two different memories")
        if winner_id not in {left_id, right_id}:
            raise InvalidInputError("winner_id must be one of the two contradictory memories")
        loser_id = right_id if winner_id == left_id else left_id

        now = utc_now()
        with self._db.write() as conn:
            match = conn.execute(
                """
                SELECT 1 FROM memory_links
                WHERE tenant_id = ? AND relation = 'contradicts'
                  AND ((from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?))
                """,
                (tenant, left_id, right_id, right_id, left_id),
            ).fetchone()
            if match is None:
                raise NotFoundError("those memories are not linked as a contradiction")

            winner_row = self._fetch_memory_row(conn, tenant, winner_id)
            loser_row = self._fetch_memory_row(conn, tenant, loser_id)
            if winner_row is None or loser_row is None:
                raise NotFoundError("one side of the contradiction no longer exists")
            winner = self._memory_from_row(winner_row)
            loser = self._memory_from_row(loser_row)
            if winner.status is not MemoryStatus.ACTIVE or loser.status is not MemoryStatus.ACTIVE:
                raise InvalidStateError("both sides must be active to resolve a contradiction")

            retired, invalidated = self._apply_supersession(
                conn,
                tenant=tenant,
                winner_id=winner_id,
                loser_id=loser_id,
                reason=reason,
                actor=actor,
                now=now,
                cascade=cascade,
            )
            self._audit(
                conn,
                tenant=tenant,
                action="contradiction.resolved",
                memory_id=winner_id,
                actor=actor,
                detail={
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "reason": reason,
                    "invalidated": invalidated,
                },
                created_at=now,
            )
            return Resolution(
                winner=winner,
                loser=retired,
                invalidated_ids=(loser_id, *invalidated),
            )

    def supersede(
        self,
        tenant_id: str,
        winner_id: str,
        loser_id: str,
        *,
        reason: str = "superseded",
        actor: str = "api",
        cascade: bool = True,
    ) -> Resolution:
        """Replace one memory with another while keeping both in history.

        This is the explicit form of a truth-maintenance decision. It refuses to
        let an older claim replace a newer one: the winner's validity must start
        at or after the loser's. Ambiguous cases belong in a reasoning proposal,
        not in a write that silently picks a side.
        """
        tenant = self._tenant(tenant_id)
        winner_id = self._memory_id(winner_id)
        loser_id = self._memory_id(loser_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        if not isinstance(cascade, bool):
            raise InvalidInputError("cascade must be a boolean")
        if winner_id == loser_id:
            raise InvalidInputError("a memory cannot supersede itself")

        now = utc_now()
        with self._db.write() as conn:
            winner_row = self._fetch_memory_row(conn, tenant, winner_id)
            loser_row = self._fetch_memory_row(conn, tenant, loser_id)
            if winner_row is None or loser_row is None:
                raise NotFoundError("one side of the supersession no longer exists")
            winner = self._memory_from_row(winner_row)
            loser = self._memory_from_row(loser_row)
            if winner.status is not MemoryStatus.ACTIVE or loser.status is not MemoryStatus.ACTIVE:
                raise InvalidStateError("both sides must be active to supersede")
            if winner.valid_from < loser.valid_from:
                raise InvalidStateError(
                    "the winning memory starts earlier than the memory it would replace"
                )

            retired, invalidated = self._apply_supersession(
                conn,
                tenant=tenant,
                winner_id=winner_id,
                loser_id=loser_id,
                reason=reason,
                actor=actor,
                now=now,
                cascade=cascade,
            )
            self._audit(
                conn,
                tenant=tenant,
                action="memory.superseded",
                memory_id=winner_id,
                actor=actor,
                detail={
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "reason": reason,
                    "invalidated": invalidated,
                },
                created_at=now,
            )
            return Resolution(
                winner=winner,
                loser=retired,
                invalidated_ids=(loser_id, *invalidated),
            )

    # ------------------------------------------------------------------
    # Reasoning proposals
    # ------------------------------------------------------------------

    def generate_reasoning_proposals(
        self,
        tenant_id: str,
        *,
        provider: ReasoningProvider | None = None,
        limit: int = MAX_REASONING_MEMORIES,
        max_candidates: int = MAX_REASONING_CANDIDATES,
        actor: str = "api",
    ) -> ReasoningReport:
        """Generate reviewable proposals for suspicious memory pairs.

        Candidate generation and provider calls happen outside any write
        transaction. The write at the end only stores proposals, and it refuses
        to store a proposal whose snapshot moved before the insert. Nothing is
        resolved here. ``apply_proposal()`` is the separate, explicit step.
        """
        tenant = self._tenant(tenant_id)
        actor = self._actor(actor)
        selected = provider if provider is not None else self._reasoner
        if selected is None:
            raise InvalidStateError("no reasoning provider is configured")
        provider_name, model = validate_provider_config(selected)
        limit = self._limit(limit, maximum=MAX_REASONING_MEMORIES)
        if (
            not isinstance(max_candidates, int)
            or isinstance(max_candidates, bool)
            or not 1 <= max_candidates <= MAX_REASONING_CANDIDATES
        ):
            raise InvalidInputError(
                f"max_candidates must be between 1 and {MAX_REASONING_CANDIDATES}"
            )

        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE tenant_id = ? AND status = 'active' AND kind = 'semantic'
                ORDER BY created_at ASC, id ASC
                LIMIT ?
                """,
                (tenant, limit),
            ).fetchall()
            memories = [self._memory_from_row(row) for row in rows]
            evidence = self._evidence_map(conn, tenant, [memory.id for memory in memories])
            states = {
                memory.id: self._memory_state_digest(conn, tenant, memory.id) for memory in memories
            }

        candidates = generate_candidates(memories, max_candidates=max_candidates)
        by_id = {memory.id: memory for memory in memories}
        decisions: list[tuple[ContradictionCandidate, ReasoningDecision]] = []
        errors: list[str] = []
        for candidate in candidates:
            left_memory = by_id[candidate.left.id]
            right_memory = by_id[candidate.right.id]
            enriched = candidate.model_copy(
                update={
                    "left": snapshot_with_evidence(left_memory, evidence.get(left_memory.id, ())),
                    "right": snapshot_with_evidence(
                        right_memory, evidence.get(right_memory.id, ())
                    ),
                }
            )
            request = ReasoningRequest(
                tenant_id=tenant,
                left=enriched.left,
                right=enriched.right,
                candidate_reasons=enriched.reasons,
            )
            try:
                decision = validate_decision(request, selected.propose(request))
            except Exception as exc:
                # Do not put provider output, prompts or quotes in the error.
                errors.append(f"{enriched.left.id}/{enriched.right.id}: {type(exc).__name__}")
                continue
            decisions.append((enriched, decision))

        now = utc_now()
        proposals: list[ReasoningProposal] = []
        duplicates = 0
        skipped = 0
        with self._db.write() as conn:
            for candidate, decision in decisions:
                left_row = self._fetch_memory_row(conn, tenant, candidate.left.id)
                right_row = self._fetch_memory_row(conn, tenant, candidate.right.id)
                if left_row is None or right_row is None:
                    skipped += 1
                    continue
                left_memory = self._memory_from_row(left_row)
                right_memory = self._memory_from_row(right_row)
                if (
                    left_memory.status is not MemoryStatus.ACTIVE
                    or right_memory.status is not MemoryStatus.ACTIVE
                    or left_memory.version != candidate.left.version
                    or right_memory.version != candidate.right.version
                    or self._memory_state_digest(conn, tenant, left_memory.id)
                    != states[left_memory.id]
                    or self._memory_state_digest(conn, tenant, right_memory.id)
                    != states[right_memory.id]
                ):
                    skipped += 1
                    continue
                key = candidate_idempotency_key(
                    tenant_id=tenant,
                    provider=provider_name,
                    model=model,
                    candidate=candidate,
                    decision=decision,
                    left_version=left_memory.version,
                    right_version=right_memory.version,
                    left_state=states[left_memory.id],
                    right_state=states[right_memory.id],
                )
                existing = conn.execute(
                    """
                    SELECT id FROM reasoning_proposals
                    WHERE tenant_id = ? AND idempotency_key = ?
                    """,
                    (tenant, key),
                ).fetchone()
                if existing is not None:
                    duplicates += 1
                    continue
                proposal = ReasoningProposal(
                    tenant_id=tenant,
                    id=new_id("prop"),
                    left_id=left_memory.id,
                    right_id=right_memory.id,
                    verdict=decision.verdict,
                    winner_id=decision.winner_id,
                    loser_id=decision.loser_id,
                    confidence=decision.confidence,
                    rationale=decision.rationale,
                    provider=provider_name,
                    model=model,
                    status=ReasoningProposalStatus.PENDING,
                    base_version_left=left_memory.version,
                    base_version_right=right_memory.version,
                    base_state_left=states[left_memory.id],
                    base_state_right=states[right_memory.id],
                    idempotency_key=key,
                    actor=actor,
                    detail={
                        "candidate_score": candidate.score,
                        "shared_terms": list(candidate.shared_terms),
                        "differing_terms": list(candidate.differing_terms),
                        "reasons": list(candidate.reasons),
                    },
                    created_at=now,
                    updated_at=now,
                )
                self._insert_proposal_row(conn, proposal)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="reasoning.proposed",
                    memory_id=proposal.left_id,
                    actor=actor,
                    detail={
                        "proposal_id": proposal.id,
                        "right_id": proposal.right_id,
                        "verdict": proposal.verdict,
                        "winner_id": proposal.winner_id,
                        "confidence": proposal.confidence,
                    },
                    created_at=now,
                )
                proposals.append(proposal)

        return ReasoningReport(
            tenant_id=tenant,
            provider=provider_name,
            model=model,
            memories_scanned=len(memories),
            candidates=len(candidates),
            proposed=len(proposals),
            duplicates=duplicates,
            skipped=skipped,
            errors=tuple(errors),
            proposals=tuple(proposals),
        )

    def proposals(
        self,
        tenant_id: str,
        *,
        status: ReasoningProposalStatus | str | None = None,
        limit: int = 100,
    ) -> list[ReasoningProposal]:
        tenant = self._tenant(tenant_id)
        limit = self._limit(limit, maximum=500)
        status_value: str | None = None
        if status is not None:
            try:
                status_value = ReasoningProposalStatus(status).value
            except ValueError as exc:
                raise InvalidInputError(f"unknown proposal status: {status!r}") from exc
        clause = "" if status_value is None else "AND status = ?"
        params: list[Any] = [tenant]
        if status_value is not None:
            params.append(status_value)
        params.append(limit)
        with self._db.read() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM reasoning_proposals
                WHERE tenant_id = ? {clause}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,  # noqa: S608 - clause is a fixed internal string
                params,
            ).fetchall()
        return [self._proposal_from_row(row) for row in rows]

    def get_proposal(self, tenant_id: str, proposal_id: str) -> ReasoningProposal:
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        with self._db.read() as conn:
            row = self._fetch_proposal_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(f"proposal {proposal_id!r} does not exist in tenant {tenant!r}")
            return self._proposal_from_row(row)

    def apply_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        *,
        actor: str = "api",
    ) -> ProposalApplication:
        """Apply a pending proposal in one transaction.

        A stale proposal is marked stale and rejected. Applying an applied
        proposal is a no-op. A proposal that would supersede with weaker support,
        or with an earlier validity start, stays pending and raises.
        """
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        actor = self._actor(actor)
        now = utc_now()
        stale = False
        with self._db.write() as conn:
            row = self._fetch_proposal_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(f"proposal {proposal_id!r} does not exist in tenant {tenant!r}")
            proposal = self._proposal_from_row(row)
            if proposal.status is ReasoningProposalStatus.APPLIED:
                return ProposalApplication(proposal=proposal)
            if proposal.status is ReasoningProposalStatus.REJECTED:
                raise InvalidStateError("a rejected proposal cannot be applied")
            if proposal.status is ReasoningProposalStatus.STALE:
                raise ConflictError("a stale proposal cannot be applied")

            left_row = self._fetch_memory_row(conn, tenant, proposal.left_id)
            right_row = self._fetch_memory_row(conn, tenant, proposal.right_id)
            version_moved = (
                left_row is None
                or right_row is None
                or int(left_row["version"]) != proposal.base_version_left
                or int(right_row["version"]) != proposal.base_version_right
            )
            state_moved = (
                proposal.base_state_left is not None
                and self._memory_state_digest(conn, tenant, proposal.left_id)
                != proposal.base_state_left
            ) or (
                proposal.base_state_right is not None
                and self._memory_state_digest(conn, tenant, proposal.right_id)
                != proposal.base_state_right
            )
            if version_moved or state_moved:
                reason = (
                    "a memory version changed after the proposal"
                    if version_moved
                    else "evidence or links changed after the proposal"
                )
                updated = proposal.model_copy(
                    update={
                        "status": ReasoningProposalStatus.STALE,
                        "updated_at": now,
                        "detail": {
                            **proposal.detail,
                            "stale_reason": reason,
                        },
                    }
                )
                self._update_proposal_row(conn, updated)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="reasoning.stale",
                    memory_id=proposal.left_id,
                    actor=actor,
                    detail={"proposal_id": proposal.id},
                    created_at=now,
                )
                stale = True
                application = ProposalApplication(proposal=updated)
            else:
                left = self._memory_from_row(cast(sqlite3.Row, left_row))
                right = self._memory_from_row(cast(sqlite3.Row, right_row))
                resolution, contradiction_created, affected = self._apply_decision_in_conn(
                    conn,
                    tenant=tenant,
                    proposal=proposal,
                    left=left,
                    right=right,
                    actor=actor,
                    now=now,
                )
                updated = proposal.model_copy(
                    update={
                        "status": ReasoningProposalStatus.APPLIED,
                        "updated_at": now,
                        "applied_at": now,
                    }
                )
                self._update_proposal_row(conn, updated)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="reasoning.applied",
                    memory_id=proposal.left_id,
                    actor=actor,
                    detail={
                        "proposal_id": proposal.id,
                        "verdict": proposal.verdict,
                        "winner_id": proposal.winner_id,
                        "affected_ids": list(affected),
                    },
                    created_at=now,
                )
                application = ProposalApplication(
                    proposal=updated,
                    resolution=resolution,
                    contradiction_created=contradiction_created,
                    affected_ids=tuple(affected),
                )
        if stale:
            raise ConflictError(
                "proposal is stale; one of the memories changed after it was generated"
            )
        return application

    def reject_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        *,
        reason: str = "rejected",
        actor: str = "api",
    ) -> ReasoningProposal:
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_proposal_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(f"proposal {proposal_id!r} does not exist in tenant {tenant!r}")
            proposal = self._proposal_from_row(row)
            if proposal.status is ReasoningProposalStatus.REJECTED:
                return proposal
            if proposal.status is not ReasoningProposalStatus.PENDING:
                raise InvalidStateError(f"a {proposal.status.value} proposal cannot be rejected")
            updated = proposal.model_copy(
                update={
                    "status": ReasoningProposalStatus.REJECTED,
                    "updated_at": now,
                    "rejected_at": now,
                    "detail": {**proposal.detail, "rejection_reason": reason},
                }
            )
            self._update_proposal_row(conn, updated)
            self._audit(
                conn,
                tenant=tenant,
                action="reasoning.rejected",
                memory_id=proposal.left_id,
                actor=actor,
                detail={"proposal_id": proposal.id, "reason": reason},
                created_at=now,
            )
        return updated

    def generate_maintenance_proposals(
        self,
        tenant_id: str,
        *,
        policy: RetentionPolicy | None = None,
        dry_run: bool = False,
        actor: str = "api",
    ) -> MaintenanceReport:
        """Generate reviewable maintenance items. Nothing changes unless applied."""
        tenant = self._tenant(tenant_id)
        selected = self._retention_policy(policy)
        if not isinstance(dry_run, bool):
            raise InvalidInputError("dry_run must be a boolean")
        actor = self._actor(actor)
        now = utc_now()
        grace = timedelta(days=selected.expiry_grace_days)

        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE tenant_id = ?
                ORDER BY created_at ASC, id ASC
                LIMIT ?
                """,
                (tenant, MAX_MAINTENANCE_MEMORIES),
            ).fetchall()
            memories = [self._memory_from_row(row) for row in rows]
            states = {
                memory.id: self._memory_state_digest(conn, tenant, memory.id) for memory in memories
            }
            evidence_counts = {
                str(row["memory_id"]): int(row["count"])
                for row in conn.execute(
                    """
                    SELECT memory_id, COUNT(*) AS count FROM evidence
                    WHERE tenant_id = ? GROUP BY memory_id
                    """,
                    (tenant,),
                ).fetchall()
            }
            contradiction_pairs = {
                frozenset({str(row["from_id"]), str(row["to_id"])})
                for row in conn.execute(
                    """
                    SELECT from_id, to_id FROM memory_links
                    WHERE tenant_id = ? AND relation = 'contradicts'
                    """,
                    (tenant,),
                ).fetchall()
            }
            summarized_ids = {
                str(row["to_id"])
                for row in conn.execute(
                    """
                    SELECT DISTINCT l.to_id
                    FROM memory_links AS l
                    JOIN memories AS s
                      ON s.tenant_id = l.tenant_id AND s.id = l.from_id
                    WHERE l.tenant_id = ? AND l.relation = 'depends_on'
                      AND json_extract(s.metadata, '$.derived') = 'summary'
                    """,
                    (tenant,),
                ).fetchall()
            }

        items: list[MaintenanceItem] = []
        protected = 0
        for memory in memories:
            if memory.status is MemoryStatus.ACTIVE:
                if memory.expires_at is not None and memory.expires_at <= now - grace:
                    items.append(
                        MaintenanceItem(
                            action=MaintenanceAction.EXPIRE,
                            memory_ids=(memory.id,),
                            reason="expired",
                            detail={"expires_at": to_db_timestamp(memory.expires_at)},
                        )
                    )
                    continue
                if selected.archive_after_days is not None:
                    anchor = memory.last_accessed_at or memory.occurred_at
                    if anchor <= now - timedelta(days=selected.archive_after_days):
                        is_protected, _ = selected.protection(memory)
                        if is_protected:
                            protected += 1
                        else:
                            items.append(
                                MaintenanceItem(
                                    action=MaintenanceAction.ARCHIVE,
                                    memory_ids=(memory.id,),
                                    reason="not accessed recently",
                                    detail={
                                        "age_days": round(
                                            (now - anchor).total_seconds() / 86_400.0, 3
                                        ),
                                        "half_life_days": selected.freshness_half_life_days,
                                    },
                                )
                            )
            elif (
                memory.status is MemoryStatus.INVALIDATED
                and selected.allow_hard_delete
                and selected.forget_after_days is not None
            ):
                anchor = memory.invalidated_at or memory.updated_at
                if anchor <= now - timedelta(days=selected.forget_after_days):
                    is_protected, _ = selected.protection(memory)
                    if is_protected:
                        protected += 1
                    else:
                        items.append(
                            MaintenanceItem(
                                action=MaintenanceAction.FORGET,
                                memory_ids=(memory.id,),
                                reason="retired and past the forget window",
                                detail={
                                    "protect_importance": selected.protect_importance,
                                    "protect_kinds": [
                                        kind.value for kind in selected.protect_kinds
                                    ],
                                    "protect_tags": list(selected.protect_tags),
                                },
                            )
                        )
        if selected.allow_merges:
            groups: dict[tuple[str, str], list[Memory]] = {}
            for memory in memories:
                if memory.status is not MemoryStatus.ACTIVE:
                    continue
                is_protected, _ = selected.protection(memory)
                if is_protected:
                    continue
                groups.setdefault((memory.kind.value, content_key(memory.content)), []).append(
                    memory
                )
            for (_, _), group in sorted(groups.items()):
                if len(group) < 2:
                    continue
                if any(
                    frozenset({left.id, right.id}) in contradiction_pairs
                    for index, left in enumerate(group)
                    for right in group[index + 1 :]
                ):
                    continue
                group.sort(
                    key=lambda memory: (
                        -evidence_counts.get(memory.id, 0),
                        -memory.importance,
                        memory.created_at,
                        memory.id,
                    )
                )
                survivor, *losers = group
                items.append(
                    MaintenanceItem(
                        action=MaintenanceAction.MERGE,
                        memory_ids=(survivor.id, *(loser.id for loser in losers)),
                        reason="duplicate content",
                        detail={
                            "survivor_id": survivor.id,
                            "evidence_counts": {
                                memory.id: evidence_counts.get(memory.id, 0) for memory in group
                            },
                        },
                    )
                )
                if len(items) >= selected.max_actions:
                    break
        if selected.allow_summaries:
            tag_groups: dict[str, list[Memory]] = {}
            for memory in memories:
                if (
                    memory.status is MemoryStatus.ACTIVE
                    and memory.kind is MemoryKind.SEMANTIC
                    and memory.metadata.get("derived") != "summary"
                    and memory.id not in summarized_ids
                ):
                    for tag in memory.tags:
                        tag_groups.setdefault(tag, []).append(memory)
            used: set[str] = set()
            for tag in sorted(tag_groups):
                group = sorted(tag_groups[tag], key=lambda memory: (memory.created_at, memory.id))
                if len(group) < selected.summary_min_memories:
                    continue
                if any(memory.id in used for memory in group):
                    continue
                used.update(memory.id for memory in group)
                items.append(
                    MaintenanceItem(
                        action=MaintenanceAction.SUMMARIZE,
                        memory_ids=tuple(memory.id for memory in group),
                        reason=f"tag {tag!r} has enough memories to summarize",
                        detail={
                            "tag": tag,
                            "verified": False,
                            "source_memory_ids": [memory.id for memory in group],
                        },
                    )
                )
                if len(items) >= selected.max_actions:
                    break
        items = items[: selected.max_actions]
        if dry_run:
            return MaintenanceReport(
                tenant_id=tenant,
                dry_run=True,
                generated=len(items),
                duplicates=0,
                skipped=0,
                protected=protected,
                items=tuple(items),
            )

        proposals: list[MaintenanceProposal] = []
        duplicates = 0
        skipped = 0
        with self._db.write() as conn:
            for item in items:
                base_states: dict[str, str] = {}
                moved = False
                for memory_id in item.memory_ids:
                    row = self._fetch_memory_row(conn, tenant, memory_id)
                    if row is None:
                        moved = True
                        break
                    current = self._memory_from_row(row)
                    base_states[memory_id] = self._memory_state_digest(conn, tenant, memory_id)
                    if base_states[memory_id] != states.get(memory_id):
                        moved = True
                    if item.action in {
                        MaintenanceAction.EXPIRE,
                        MaintenanceAction.ARCHIVE,
                    } and (current.status is not MemoryStatus.ACTIVE):
                        moved = True
                    if item.action is MaintenanceAction.FORGET and (
                        current.status is not MemoryStatus.INVALIDATED
                    ):
                        moved = True
                    if moved:
                        break
                if moved:
                    skipped += 1
                    continue
                key = maintenance_idempotency_key(
                    tenant_id=tenant,
                    action=item.action,
                    memory_ids=item.memory_ids,
                    base_states=base_states,
                )
                existing = conn.execute(
                    """
                    SELECT id FROM maintenance_proposals
                    WHERE tenant_id = ? AND idempotency_key = ?
                    """,
                    (tenant, key),
                ).fetchone()
                if existing is not None:
                    duplicates += 1
                    continue
                proposal = MaintenanceProposal(
                    tenant_id=tenant,
                    id=new_id("maint"),
                    action=item.action,
                    status=MaintenanceProposalStatus.PENDING,
                    memory_ids=item.memory_ids,
                    reason=item.reason,
                    idempotency_key=key,
                    base_states=base_states,
                    detail=item.detail,
                    created_at=now,
                    updated_at=now,
                )
                self._insert_maintenance_row(conn, proposal)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="maintenance.proposed",
                    memory_id=item.memory_ids[0],
                    actor=actor,
                    detail={
                        "proposal_id": proposal.id,
                        "action": item.action.value,
                        "memory_ids": list(item.memory_ids),
                    },
                    created_at=now,
                )
                proposals.append(proposal)

        return MaintenanceReport(
            tenant_id=tenant,
            dry_run=False,
            generated=len(items),
            duplicates=duplicates,
            skipped=skipped,
            protected=protected,
            items=tuple(items),
            proposals=tuple(proposals),
        )

    def apply_maintenance_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        *,
        actor: str = "api",
    ) -> MaintenanceApplication:
        """Apply one maintenance item in a single transaction."""
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        actor = self._actor(actor)
        now = utc_now()
        stale = False
        with self._db.write() as conn:
            row = self._fetch_maintenance_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(
                    f"maintenance proposal {proposal_id!r} does not exist in tenant {tenant!r}"
                )
            proposal = self._maintenance_from_row(row)
            if proposal.status is MaintenanceProposalStatus.APPLIED:
                return MaintenanceApplication(proposal=proposal)
            if proposal.status is MaintenanceProposalStatus.REJECTED:
                raise InvalidStateError("a rejected maintenance proposal cannot be applied")
            if proposal.status is MaintenanceProposalStatus.STALE:
                raise ConflictError("a stale maintenance proposal cannot be applied")

            moved = False
            for memory_id, digest in proposal.base_states.items():
                if (
                    self._fetch_memory_row(conn, tenant, memory_id) is None
                    or self._memory_state_digest(conn, tenant, memory_id) != digest
                ):
                    moved = True
                    break
            if moved:
                updated = proposal.model_copy(
                    update={
                        "status": MaintenanceProposalStatus.STALE,
                        "updated_at": now,
                        "detail": {
                            **proposal.detail,
                            "stale_reason": "a memory changed after the proposal",
                        },
                    }
                )
                self._update_maintenance_row(conn, updated)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="maintenance.stale",
                    memory_id=proposal.memory_ids[0],
                    actor=actor,
                    detail={"proposal_id": proposal.id},
                    created_at=now,
                )
                stale = True
                application = MaintenanceApplication(proposal=updated)
            else:
                applied = self._apply_maintenance_in_conn(
                    conn,
                    tenant=tenant,
                    proposal=proposal,
                    actor=actor,
                    now=now,
                )
                updated = proposal.model_copy(
                    update={
                        "status": MaintenanceProposalStatus.APPLIED,
                        "updated_at": now,
                        "applied_at": now,
                    }
                )
                self._update_maintenance_row(conn, updated)
                self._audit(
                    conn,
                    tenant=tenant,
                    action="maintenance.applied",
                    memory_id=proposal.memory_ids[0],
                    actor=actor,
                    detail={
                        "proposal_id": proposal.id,
                        "action": proposal.action.value,
                        "memory_ids": list(proposal.memory_ids),
                    },
                    created_at=now,
                )
                application = MaintenanceApplication(
                    proposal=updated,
                    invalidated_ids=applied.invalidated_ids,
                    merged_ids=applied.merged_ids,
                    created_id=applied.created_id,
                )
        if stale:
            raise ConflictError(
                "maintenance proposal is stale; a memory changed after it was generated"
            )
        return application

    def reject_maintenance_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        *,
        reason: str = "rejected",
        actor: str = "api",
    ) -> MaintenanceProposal:
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_maintenance_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(
                    f"maintenance proposal {proposal_id!r} does not exist in tenant {tenant!r}"
                )
            proposal = self._maintenance_from_row(row)
            if proposal.status is MaintenanceProposalStatus.REJECTED:
                return proposal
            if proposal.status is not MaintenanceProposalStatus.PENDING:
                raise InvalidStateError(
                    f"a {proposal.status.value} maintenance proposal cannot be rejected"
                )
            updated = proposal.model_copy(
                update={
                    "status": MaintenanceProposalStatus.REJECTED,
                    "updated_at": now,
                    "rejected_at": now,
                    "detail": {**proposal.detail, "rejection_reason": reason},
                }
            )
            self._update_maintenance_row(conn, updated)
            self._audit(
                conn,
                tenant=tenant,
                action="maintenance.rejected",
                memory_id=proposal.memory_ids[0],
                actor=actor,
                detail={"proposal_id": proposal.id, "reason": reason},
                created_at=now,
            )
        return updated

    def maintenance_proposals(
        self,
        tenant_id: str,
        *,
        status: MaintenanceProposalStatus | str | None = None,
        limit: int = 100,
    ) -> list[MaintenanceProposal]:
        tenant = self._tenant(tenant_id)
        limit = self._limit(limit, maximum=500)
        status_value: str | None = None
        if status is not None:
            try:
                status_value = MaintenanceProposalStatus(status).value
            except ValueError as exc:
                raise InvalidInputError(f"unknown maintenance status {status!r}") from exc
        with self._db.read() as conn:
            if status_value is None:
                rows = conn.execute(
                    """
                    SELECT * FROM maintenance_proposals
                    WHERE tenant_id = ?
                    ORDER BY created_at DESC, id ASC
                    LIMIT ?
                    """,
                    (tenant, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM maintenance_proposals
                    WHERE tenant_id = ? AND status = ?
                    ORDER BY created_at DESC, id ASC
                    LIMIT ?
                    """,
                    (tenant, status_value, limit),
                ).fetchall()
        return [self._maintenance_from_row(row) for row in rows]

    def get_maintenance_proposal(self, tenant_id: str, proposal_id: str) -> MaintenanceProposal:
        tenant = self._tenant(tenant_id)
        proposal_id = self._memory_id(proposal_id)
        with self._db.read() as conn:
            row = self._fetch_maintenance_row(conn, tenant, proposal_id)
            if row is None:
                raise NotFoundError(
                    f"maintenance proposal {proposal_id!r} does not exist in tenant {tenant!r}"
                )
            return self._maintenance_from_row(row)

    def restore(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        reason: str = "restored",
        actor: str = "api",
    ) -> Memory:
        """Bring an invalidated memory back to active.

        This is the counterpart to archival. It does not resurrect a superseded
        claim and it does not repair dependents that were retired.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        reason = self._reason(reason)
        actor = self._actor(actor)
        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            current = self._memory_from_row(row)
            if current.status is MemoryStatus.ACTIVE:
                return current
            if current.status is not MemoryStatus.INVALIDATED:
                raise InvalidStateError("only an invalidated memory can be restored")
            restored = current.model_copy(
                update={
                    "status": MemoryStatus.ACTIVE,
                    "version": current.version + 1,
                    "updated_at": now,
                    "invalidated_at": None,
                    "invalidation_reason": None,
                    "superseded_by": None,
                }
            )
            conn.execute(
                """
                UPDATE memories
                SET status = ?, version = ?, updated_at = ?, invalidated_at = NULL,
                    invalidation_reason = NULL, superseded_by = NULL
                WHERE tenant_id = ? AND id = ?
                """,
                (
                    restored.status.value,
                    restored.version,
                    to_db_timestamp(now),
                    tenant,
                    memory_id,
                ),
            )
            self._insert_version(conn, restored, actor=actor, reason=reason, created_at=now)
            self._audit(
                conn,
                tenant=tenant,
                action="memory.restored",
                memory_id=memory_id,
                actor=actor,
                detail={"reason": reason, "version": restored.version},
                created_at=now,
            )
        return restored

    def assess(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        policy: RetentionPolicy | None = None,
    ) -> MemoryAssessment:
        """Score importance, freshness and support for one memory."""
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        selected = self._retention_policy(policy)
        with self._db.read() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            memory = self._memory_from_row(row)
            evidence = conn.execute(
                "SELECT trust FROM evidence WHERE tenant_id = ? AND memory_id = ?",
                (tenant, memory_id),
            ).fetchall()
        best_trust = "unknown"
        if evidence:
            best_trust = max(
                (str(item["trust"]) for item in evidence),
                key=lambda trust: TRUST_RANK.get(trust, 0),
            )
        protected, reasons = selected.protection(memory)
        return MemoryAssessment(
            memory_id=memory.id,
            importance=memory.importance,
            freshness=selected.freshness(memory, now=utc_now()),
            evidence_count=len(evidence),
            best_trust=best_trust,
            access_count=memory.access_count,
            protected=protected,
            protection_reasons=reasons,
        )

    def health(
        self,
        tenant_id: str,
        *,
        policy: RetentionPolicy | None = None,
    ) -> MemoryHealth:
        """Cheap counts for the states maintenance is supposed to notice."""
        tenant = self._tenant(tenant_id)
        selected = self._retention_policy(policy)
        now = utc_now()
        with self._db.read() as conn:
            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM memories "
                "WHERE tenant_id = ? GROUP BY status",
                (tenant,),
            ).fetchall()
            expired = conn.execute(
                """
                SELECT COUNT(*) AS count FROM memories
                WHERE tenant_id = ? AND status = 'active'
                  AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (tenant, to_db_timestamp(now)),
            ).fetchone()["count"]
            stale = conn.execute(
                """
                SELECT COUNT(*) AS count FROM memories AS m
                WHERE m.tenant_id = ? AND m.status = 'active'
                  AND EXISTS (
                    SELECT 1 FROM memory_links AS l
                    WHERE l.tenant_id = m.tenant_id AND l.from_id = m.id
                      AND l.relation = 'depends_on'
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM memory_links AS l
                    JOIN memories AS p
                      ON p.tenant_id = l.tenant_id AND p.id = l.to_id
                    WHERE l.tenant_id = m.tenant_id AND l.from_id = m.id
                      AND l.relation = 'depends_on' AND p.status = 'active'
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM memory_links AS l
                    JOIN memories AS s
                      ON s.tenant_id = l.tenant_id AND s.id = l.from_id
                    WHERE l.tenant_id = m.tenant_id AND l.to_id = m.id
                      AND l.relation = 'supports' AND s.status = 'active'
                  )
                """,
                (tenant,),
            ).fetchone()["count"]
            duplicate_groups = conn.execute(
                """
                SELECT COUNT(*) AS count FROM (
                    SELECT content_sha256, kind FROM memories
                    WHERE tenant_id = ? AND status = 'active'
                    GROUP BY content_sha256, kind HAVING COUNT(*) > 1
                )
                """,
                (tenant,),
            ).fetchone()["count"]
            contradictions = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM memory_links AS l
                JOIN memories AS a ON a.tenant_id = l.tenant_id AND a.id = l.from_id
                JOIN memories AS b ON b.tenant_id = l.tenant_id AND b.id = l.to_id
                WHERE l.tenant_id = ? AND l.relation = 'contradicts'
                  AND a.status = 'active' AND b.status = 'active'
                """,
                (tenant,),
            ).fetchone()["count"]
            maintenance_rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM maintenance_proposals "
                "WHERE tenant_id = ? GROUP BY status",
                (tenant,),
            ).fetchall()
            active_rows = conn.execute(
                "SELECT * FROM memories WHERE tenant_id = ? AND status = 'active'",
                (tenant,),
            ).fetchall()
        statuses = {str(row["status"]): int(row["count"]) for row in status_rows}
        maintenance_statuses = {str(row["status"]): int(row["count"]) for row in maintenance_rows}
        protected_active = sum(
            1 for row in active_rows if selected.protection(self._memory_from_row(row))[0]
        )
        return MemoryHealth(
            total=sum(statuses.values()),
            active=statuses.get(MemoryStatus.ACTIVE.value, 0),
            expired_active=int(expired),
            stale_dependents=int(stale),
            duplicate_groups=int(duplicate_groups),
            protected_active=protected_active,
            pending_maintenance=maintenance_statuses.get(
                MaintenanceProposalStatus.PENDING.value, 0
            ),
            stale_maintenance=maintenance_statuses.get(MaintenanceProposalStatus.STALE.value, 0),
            unresolved_contradictions=int(contradictions),
        )

    def run_maintenance(
        self,
        tenant_id: str,
        *,
        policy: RetentionPolicy | None = None,
        dry_run: bool = True,
        actor: str = "api",
    ) -> MaintenanceReport:
        """One bounded maintenance pass. Dry run unless the caller opts out.

        There is no scheduler and no background thread. A caller that wants
        periodic maintenance runs this method on its own schedule.
        """
        selected = self._retention_policy(policy)
        report = self.generate_maintenance_proposals(
            tenant_id,
            policy=selected,
            dry_run=dry_run,
            actor=actor,
        )
        if dry_run:
            return report
        applied: list[MaintenanceProposal] = []
        errors: list[str] = []
        for proposal in report.proposals[: selected.max_actions]:
            try:
                application = self.apply_maintenance_proposal(tenant_id, proposal.id, actor=actor)
            except (ConflictError, InvalidStateError) as exc:
                errors.append(f"{proposal.id}: {type(exc).__name__}")
                continue
            applied.append(application.proposal)
        return report.model_copy(update={"applied": tuple(applied), "errors": tuple(errors)})

    def _retention_policy(self, policy: RetentionPolicy | None) -> RetentionPolicy:
        if policy is None:
            return RetentionPolicy()
        if not isinstance(policy, RetentionPolicy):
            raise InvalidInputError("policy must be a RetentionPolicy")
        return policy

    def _apply_decision_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        proposal: ReasoningProposal,
        left: Memory,
        right: Memory,
        actor: str,
        now: datetime,
    ) -> tuple[Resolution | None, bool, list[str]]:
        if proposal.verdict == "consistent" or proposal.verdict == "insufficient_evidence":
            return None, False, []

        if proposal.verdict == "contradicts":
            if left.status is not MemoryStatus.ACTIVE or right.status is not MemoryStatus.ACTIVE:
                raise InvalidStateError("both sides must be active to record a contradiction")
            first, second = sorted((left.id, right.id))
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO memory_links
                    (tenant_id, from_id, to_id, relation, created_by, created_at)
                VALUES (?, ?, ?, 'contradicts', ?, ?)
                """,
                (tenant, first, second, actor, to_db_timestamp(now)),
            )
            return None, cursor.rowcount == 1, [first, second]

        if proposal.verdict != "supersedes":
            raise InvalidStateError(f"unknown proposal verdict: {proposal.verdict!r}")
        if proposal.winner_id is None or proposal.loser_id is None:
            raise InvalidStateError("a supersession proposal needs a winner and a loser")
        winner = left if left.id == proposal.winner_id else right
        loser = left if left.id == proposal.loser_id else right
        if winner.id != proposal.winner_id or loser.id != proposal.loser_id:
            raise InvalidStateError("the proposal does not name the supplied pair")
        if winner.status is not MemoryStatus.ACTIVE or loser.status is not MemoryStatus.ACTIVE:
            raise InvalidStateError("both sides must be active to apply a supersession")
        if winner.valid_from < loser.valid_from:
            raise InvalidStateError(
                "the proposed winner starts earlier than the memory it would replace"
            )
        if self._support_profile(conn, tenant, winner.id) < self._support_profile(
            conn, tenant, loser.id
        ):
            raise InvalidStateError(
                "the proposed winner is not at least as well supported as the loser"
            )
        retired, invalidated = self._apply_supersession(
            conn,
            tenant=tenant,
            winner_id=winner.id,
            loser_id=loser.id,
            reason=f"reasoning proposal {proposal.id}: {proposal.rationale}",
            actor=actor,
            now=now,
            cascade=True,
        )
        return (
            Resolution(
                winner=winner,
                loser=retired,
                invalidated_ids=(loser.id, *invalidated),
            ),
            False,
            [loser.id, *invalidated],
        )

    def _support_profile(
        self, conn: sqlite3.Connection, tenant: str, memory_id: str
    ) -> tuple[int, int]:
        rows = conn.execute(
            """
            SELECT trust FROM evidence
            WHERE tenant_id = ? AND memory_id = ?
            """,
            (tenant, memory_id),
        ).fetchall()
        if not rows:
            return (0, 0)
        best = max(TRUST_RANK.get(str(row["trust"]), 0) for row in rows)
        return (best, len(rows))

    def _memory_state_digest(self, conn: sqlite3.Connection, tenant: str, memory_id: str) -> str:
        """Digest the state a reasoning decision was based on.

        The content version misses two things that matter: evidence can be
        attached without a content change, and dependency or support links can
        be added or removed. A proposal is only valid for the snapshot it was
        shown, so apply compares this digest instead of trusting the counter.
        """
        row = conn.execute(
            "SELECT status, version FROM memories WHERE tenant_id = ? AND id = ?",
            (tenant, memory_id),
        ).fetchone()
        if row is None:
            return "missing"
        evidence = conn.execute(
            """
            SELECT id, quote_sha256, observed_at
            FROM evidence
            WHERE tenant_id = ? AND memory_id = ?
            ORDER BY id
            """,
            (tenant, memory_id),
        ).fetchall()
        links = conn.execute(
            """
            SELECT from_id, to_id, relation
            FROM memory_links
            WHERE tenant_id = ? AND (from_id = ? OR to_id = ?)
            ORDER BY from_id, to_id, relation
            """,
            (tenant, memory_id, memory_id),
        ).fetchall()
        payload = {
            "status": str(row["status"]),
            "version": int(row["version"]),
            "evidence": [
                [str(item["id"]), str(item["quote_sha256"]), str(item["observed_at"])]
                for item in evidence
            ],
            "links": [
                [str(link["from_id"]), str(link["to_id"]), str(link["relation"])] for link in links
            ],
        }
        return content_sha256(canonical_json(payload))

    def _apply_maintenance_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        proposal: MaintenanceProposal,
        actor: str,
        now: datetime,
    ) -> MaintenanceApplication:
        invalidated: list[str] = []
        merged: list[str] = []
        created_id: str | None = None
        if proposal.action in {MaintenanceAction.EXPIRE, MaintenanceAction.ARCHIVE}:
            reason = "expired" if proposal.action is MaintenanceAction.EXPIRE else "archived"
            for memory_id in proposal.memory_ids:
                row = self._fetch_memory_row(conn, tenant, memory_id)
                if row is None:
                    continue
                if self._memory_from_row(row).status is not MemoryStatus.ACTIVE:
                    continue
                invalidated.extend(
                    self._cascade_invalidate(
                        conn,
                        tenant=tenant,
                        source_id=memory_id,
                        reason=reason,
                        actor=actor,
                        now=now,
                        include_source=True,
                    )
                )
        elif proposal.action is MaintenanceAction.FORGET:
            for memory_id in proposal.memory_ids:
                row = self._fetch_memory_row(conn, tenant, memory_id)
                if row is None:
                    continue
                memory = self._memory_from_row(row)
                threshold = float(proposal.detail.get("protect_importance", 1.0))
                kinds = {MemoryKind(kind) for kind in proposal.detail.get("protect_kinds", [])}
                tags = set(proposal.detail.get("protect_tags", []))
                if (
                    memory.importance >= threshold
                    or memory.kind in kinds
                    or set(memory.tags) & tags
                ):
                    raise InvalidStateError("a protected memory cannot be forgotten")
                deleted_summaries = self._delete_derived_summaries(
                    conn,
                    tenant=tenant,
                    memory_id=memory_id,
                    actor=actor,
                    now=now,
                )
                invalidated.extend(
                    self._cascade_invalidate(
                        conn,
                        tenant=tenant,
                        source_id=memory_id,
                        reason=f"dependency {memory_id} was deleted",
                        actor=actor,
                        now=now,
                    )
                )
                # The proposal audit keeps ids, not content. Record the same
                # hash a direct forget() leaves behind so deletion remains
                # provable after the row and its evidence are gone.
                self._audit(
                    conn,
                    tenant=tenant,
                    action="memory.forgotten",
                    memory_id=memory_id,
                    actor=actor,
                    detail={
                        "reason": "maintenance hard delete",
                        "content_sha256": content_sha256(memory.content),
                        "proposal_id": proposal.id,
                        "derived_summaries": deleted_summaries,
                    },
                    created_at=now,
                )
                conn.execute(
                    "DELETE FROM memories WHERE tenant_id = ? AND id = ?", (tenant, memory_id)
                )
        elif proposal.action is MaintenanceAction.MERGE:
            survivor_id = str(proposal.detail.get("survivor_id") or proposal.memory_ids[0])
            if self._fetch_memory_row(conn, tenant, survivor_id) is None:
                raise InvalidStateError("the merge survivor no longer exists")
            for loser_id in proposal.memory_ids:
                if loser_id == survivor_id:
                    continue
                row = self._fetch_memory_row(conn, tenant, loser_id)
                if row is None:
                    continue
                merged.append(loser_id)
                invalidated.extend(
                    self._merge_memory_in_conn(
                        conn,
                        tenant=tenant,
                        survivor_id=survivor_id,
                        loser_id=loser_id,
                        actor=actor,
                        now=now,
                    )
                )
        elif proposal.action is MaintenanceAction.SUMMARIZE:
            created_id = self._summarize_memories_in_conn(
                conn,
                tenant=tenant,
                memory_ids=proposal.memory_ids,
                actor=actor,
                now=now,
            )
        else:
            raise InvalidStateError(f"unsupported maintenance action {proposal.action.value!r}")
        return MaintenanceApplication(
            proposal=proposal,
            invalidated_ids=tuple(invalidated),
            merged_ids=tuple(merged),
            created_id=created_id,
        )

    def _merge_memory_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        survivor_id: str,
        loser_id: str,
        actor: str,
        now: datetime,
    ) -> list[str]:
        """Fold one exact duplicate into a survivor without losing provenance.

        Evidence is copied, dependency edges are repointed when that cannot
        create a cycle, and the loser is retired rather than deleted. The caller
        can restore it, and the supersession link records where it went.
        """
        for evidence in conn.execute(
            """
            SELECT kind, source_id, quote, quote_sha256, observed_at, metadata, trust, created_at
            FROM evidence WHERE tenant_id = ? AND memory_id = ?
            """,
            (tenant, loser_id),
        ).fetchall():
            conn.execute(
                """
                INSERT OR IGNORE INTO evidence (
                    tenant_id, id, memory_id, kind, source_id, quote, quote_sha256,
                    observed_at, metadata, trust, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant,
                    new_id("ev"),
                    survivor_id,
                    str(evidence["kind"]),
                    str(evidence["source_id"]),
                    str(evidence["quote"]),
                    str(evidence["quote_sha256"]),
                    str(evidence["observed_at"]),
                    str(evidence["metadata"]),
                    str(evidence["trust"]),
                    str(evidence["created_at"]),
                ),
            )
        for link in conn.execute(
            """
            SELECT from_id FROM memory_links
            WHERE tenant_id = ? AND to_id = ? AND relation = 'supports'
            """,
            (tenant, loser_id),
        ).fetchall():
            supporter = str(link["from_id"])
            if supporter == survivor_id:
                continue
            conn.execute(
                """
                INSERT OR IGNORE INTO memory_links
                    (tenant_id, from_id, to_id, relation, created_by, created_at)
                VALUES (?, ?, ?, 'supports', ?, ?)
                """,
                (tenant, supporter, survivor_id, actor, to_db_timestamp(now)),
            )
        for link in conn.execute(
            """
            SELECT to_id FROM memory_links
            WHERE tenant_id = ? AND from_id = ? AND relation = 'depends_on'
            """,
            (tenant, loser_id),
        ).fetchall():
            target = str(link["to_id"])
            if target != survivor_id and not self._would_cycle(conn, tenant, survivor_id, target):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO memory_links
                        (tenant_id, from_id, to_id, relation, created_by, created_at)
                    VALUES (?, ?, ?, 'depends_on', ?, ?)
                    """,
                    (tenant, survivor_id, target, actor, to_db_timestamp(now)),
                )
        for link in conn.execute(
            """
            SELECT from_id FROM memory_links
            WHERE tenant_id = ? AND to_id = ? AND relation = 'depends_on'
            """,
            (tenant, loser_id),
        ).fetchall():
            dependent = str(link["from_id"])
            if dependent != survivor_id and not self._would_cycle(
                conn, tenant, dependent, survivor_id
            ):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO memory_links
                        (tenant_id, from_id, to_id, relation, created_by, created_at)
                    VALUES (?, ?, ?, 'depends_on', ?, ?)
                    """,
                    (tenant, dependent, survivor_id, actor, to_db_timestamp(now)),
                )
        conn.execute(
            """
            INSERT OR IGNORE INTO memory_links
                (tenant_id, from_id, to_id, relation, created_by, created_at)
            VALUES (?, ?, ?, 'supersedes', ?, ?)
            """,
            (tenant, survivor_id, loser_id, actor, to_db_timestamp(now)),
        )
        retired = self._retire_memory(
            conn,
            tenant=tenant,
            memory_id=loser_id,
            status=MemoryStatus.INVALIDATED,
            reason=f"merged into {survivor_id}",
            actor=actor,
            now=now,
            superseded_by=survivor_id,
        )
        if retired is None:
            return []
        return self._cascade_invalidate(
            conn,
            tenant=tenant,
            source_id=loser_id,
            reason=f"dependency {loser_id} was merged",
            actor=actor,
            now=now,
        )

    def _summarize_memories_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_ids: tuple[str, ...],
        actor: str,
        now: datetime,
    ) -> str | None:
        """Create an extractive summary that keeps the original quotes.

        The summary content is a bounded join of existing evidence quotes, not a
        paraphrase. Every quote remains attached as evidence, and the result is
        linked to its inputs and marked unverified.
        """
        placeholders = ",".join("?" for _ in memory_ids)
        rows = conn.execute(
            f"""
            SELECT memory_id, kind, source_id, quote, quote_sha256, observed_at,
                   metadata, trust
            FROM evidence
            WHERE tenant_id = ? AND memory_id IN ({placeholders})
            ORDER BY source_id ASC, quote_sha256 ASC
            """,  # noqa: S608 - placeholders are generated, ids are bound
            (tenant, *memory_ids),
        ).fetchall()
        sources: list[Source] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            identity = (str(row["source_id"]), str(row["quote_sha256"]))
            if identity in seen:
                continue
            seen.add(identity)
            sources.append(
                Source(
                    kind=EvidenceKind(str(row["kind"])),
                    id=str(row["source_id"]),
                    quote=str(row["quote"]),
                    observed_at=from_db_timestamp(str(row["observed_at"])),
                    metadata=cast(dict[str, Any], json.loads(str(row["metadata"]))),
                    trust=cast(TrustLevel, str(row["trust"])),
                )
            )
        if not sources:
            return None
        content = ""
        for source in sources:
            piece = source.quote if not content else f" {source.quote}"
            if len(content) + len(piece) > MAX_SUMMARY_CHARS:
                continue
            content += piece
        if not content:
            content = sources[0].quote[:MAX_SUMMARY_CHARS]
        if not content:
            return None
        inputs = conn.execute(
            f"SELECT * FROM memories WHERE tenant_id = ? AND id IN ({placeholders})",  # noqa: S608
            (tenant, *memory_ids),
        ).fetchall()
        memories = [self._memory_from_row(row) for row in inputs]
        if not memories:
            return None
        tags = normalize_tags(tag for memory in memories for tag in memory.tags)
        summary_key = "summary:" + content_sha256(
            canonical_json(
                {
                    "tenant_id": tenant,
                    "source_memory_ids": sorted(memory_ids),
                    "content": content,
                }
            )
        )
        existing = conn.execute(
            "SELECT id FROM memories WHERE tenant_id = ? AND idempotency_key = ?",
            (tenant, summary_key),
        ).fetchone()
        if existing is not None:
            return str(existing["id"])
        occurred_at = min(memory.occurred_at for memory in memories)
        summary = self._build_memory(
            tenant=tenant,
            text=content,
            source=sources[0],
            kind=MemoryKind.SEMANTIC,
            tags=tags,
            metadata={
                "derived": "summary",
                "verified": False,
                "source_memory_ids": list(memory_ids),
            },
            importance=max(memory.importance for memory in memories),
            confidence=0.0,
            occurred_at=occurred_at,
            valid_from=occurred_at,
            valid_to=None,
            expires_at=None,
            idempotency_key=summary_key,
            now=now,
        )
        self._insert_memory_row(
            conn,
            memory=summary,
            source=sources[0],
            actor=actor,
            now=now,
            digest=content_sha256(content),
            vector=None,
        )
        for source in sources[1:]:
            self._insert_evidence_row(
                conn,
                tenant=tenant,
                memory_id=summary.id,
                source=source,
                now=now,
            )
        for memory_id in memory_ids:
            conn.execute(
                """
                INSERT OR IGNORE INTO memory_links
                    (tenant_id, from_id, to_id, relation, created_by, created_at)
                VALUES (?, ?, ?, 'depends_on', ?, ?)
                """,
                (tenant, summary.id, memory_id, actor, to_db_timestamp(now)),
            )
        self._audit(
            conn,
            tenant=tenant,
            action="maintenance.summarized",
            memory_id=summary.id,
            actor=actor,
            detail={
                "source_memory_ids": list(memory_ids),
                "evidence_count": len(sources),
                "verified": False,
            },
            created_at=now,
        )
        return summary.id

    def _insert_maintenance_row(
        self, conn: sqlite3.Connection, proposal: MaintenanceProposal
    ) -> None:
        conn.execute(
            """
            INSERT INTO maintenance_proposals (
                tenant_id, id, action, status, memory_ids, reason, idempotency_key,
                base_states, detail, created_at, updated_at, applied_at, rejected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal.tenant_id,
                proposal.id,
                proposal.action.value,
                proposal.status.value,
                canonical_json(list(proposal.memory_ids)),
                proposal.reason,
                proposal.idempotency_key,
                canonical_json(proposal.base_states),
                canonical_json(proposal.detail),
                to_db_timestamp(proposal.created_at),
                to_db_timestamp(proposal.updated_at),
                to_db_timestamp(proposal.applied_at) if proposal.applied_at else None,
                to_db_timestamp(proposal.rejected_at) if proposal.rejected_at else None,
            ),
        )

    def _update_maintenance_row(
        self, conn: sqlite3.Connection, proposal: MaintenanceProposal
    ) -> None:
        conn.execute(
            """
            UPDATE maintenance_proposals
            SET status = ?, detail = ?, updated_at = ?, applied_at = ?, rejected_at = ?
            WHERE tenant_id = ? AND id = ?
            """,
            (
                proposal.status.value,
                canonical_json(proposal.detail),
                to_db_timestamp(proposal.updated_at),
                to_db_timestamp(proposal.applied_at) if proposal.applied_at else None,
                to_db_timestamp(proposal.rejected_at) if proposal.rejected_at else None,
                proposal.tenant_id,
                proposal.id,
            ),
        )

    def _fetch_maintenance_row(
        self, conn: sqlite3.Connection, tenant: str, proposal_id: str
    ) -> sqlite3.Row | None:
        return cast(
            sqlite3.Row | None,
            conn.execute(
                "SELECT * FROM maintenance_proposals WHERE tenant_id = ? AND id = ?",
                (tenant, proposal_id),
            ).fetchone(),
        )

    def _maintenance_from_row(self, row: sqlite3.Row) -> MaintenanceProposal:
        return MaintenanceProposal(
            tenant_id=str(row["tenant_id"]),
            id=str(row["id"]),
            action=MaintenanceAction(str(row["action"])),
            status=MaintenanceProposalStatus(str(row["status"])),
            memory_ids=tuple(str(item) for item in json.loads(str(row["memory_ids"]))),
            reason=str(row["reason"]),
            idempotency_key=str(row["idempotency_key"]),
            base_states=cast(dict[str, str], json.loads(str(row["base_states"]))),
            detail=cast(dict[str, Any], json.loads(str(row["detail"]))),
            created_at=from_db_timestamp(str(row["created_at"])),
            updated_at=from_db_timestamp(str(row["updated_at"])),
            applied_at=self._optional_timestamp(row["applied_at"]),
            rejected_at=self._optional_timestamp(row["rejected_at"]),
        )

    def _insert_proposal_row(self, conn: sqlite3.Connection, proposal: ReasoningProposal) -> None:
        conn.execute(
            """
            INSERT INTO reasoning_proposals (
                tenant_id, id, left_id, right_id, verdict, winner_id, loser_id,
                confidence, rationale, provider, model, status, base_version_left,
                base_version_right, base_state_left, base_state_right,
                idempotency_key, actor, detail, created_at,
                updated_at, applied_at, rejected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal.tenant_id,
                proposal.id,
                proposal.left_id,
                proposal.right_id,
                proposal.verdict,
                proposal.winner_id,
                proposal.loser_id,
                proposal.confidence,
                proposal.rationale,
                proposal.provider,
                proposal.model,
                proposal.status.value,
                proposal.base_version_left,
                proposal.base_version_right,
                proposal.base_state_left,
                proposal.base_state_right,
                proposal.idempotency_key,
                proposal.actor,
                canonical_json(proposal.detail),
                to_db_timestamp(proposal.created_at),
                to_db_timestamp(proposal.updated_at),
                to_db_timestamp(proposal.applied_at) if proposal.applied_at else None,
                to_db_timestamp(proposal.rejected_at) if proposal.rejected_at else None,
            ),
        )

    def _update_proposal_row(self, conn: sqlite3.Connection, proposal: ReasoningProposal) -> None:
        conn.execute(
            """
            UPDATE reasoning_proposals
            SET status = ?, detail = ?, updated_at = ?, applied_at = ?, rejected_at = ?
            WHERE tenant_id = ? AND id = ?
            """,
            (
                proposal.status.value,
                canonical_json(proposal.detail),
                to_db_timestamp(proposal.updated_at),
                to_db_timestamp(proposal.applied_at) if proposal.applied_at else None,
                to_db_timestamp(proposal.rejected_at) if proposal.rejected_at else None,
                proposal.tenant_id,
                proposal.id,
            ),
        )

    def _fetch_proposal_row(
        self, conn: sqlite3.Connection, tenant: str, proposal_id: str
    ) -> sqlite3.Row | None:
        return cast(
            sqlite3.Row | None,
            conn.execute(
                "SELECT * FROM reasoning_proposals WHERE tenant_id = ? AND id = ?",
                (tenant, proposal_id),
            ).fetchone(),
        )

    def _proposal_from_row(self, row: sqlite3.Row) -> ReasoningProposal:
        return ReasoningProposal(
            tenant_id=str(row["tenant_id"]),
            id=str(row["id"]),
            left_id=str(row["left_id"]),
            right_id=str(row["right_id"]),
            verdict=cast(Any, str(row["verdict"])),
            winner_id=cast(str | None, row["winner_id"]),
            loser_id=cast(str | None, row["loser_id"]),
            confidence=float(row["confidence"]),
            rationale=str(row["rationale"]),
            provider=str(row["provider"]),
            model=str(row["model"]),
            status=ReasoningProposalStatus(str(row["status"])),
            base_version_left=int(row["base_version_left"]),
            base_version_right=int(row["base_version_right"]),
            base_state_left=cast(str | None, row["base_state_left"]),
            base_state_right=cast(str | None, row["base_state_right"]),
            idempotency_key=str(row["idempotency_key"]),
            actor=str(row["actor"]),
            detail=cast(dict[str, Any], json.loads(str(row["detail"]))),
            created_at=from_db_timestamp(str(row["created_at"])),
            updated_at=from_db_timestamp(str(row["updated_at"])),
            applied_at=self._optional_timestamp(row["applied_at"]),
            rejected_at=self._optional_timestamp(row["rejected_at"]),
        )

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def get(self, tenant_id: str, memory_id: str) -> Memory:
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        with self._db.read() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            return self._memory_from_row(row)

    def explain(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        audit_limit: int = 20,
    ) -> MemoryExplanation:
        """Return the evidence, history, links, proposals and audit for a memory.

        This is an inspection API, not a second source of truth. It reads the
        same rows the write path wrote and performs no inference.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        audit_limit = self._limit(audit_limit, maximum=200)
        with self._db.read() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            memory = self._memory_from_row(row)
            evidence = self._evidence_for(conn, tenant, memory_id)
            version_rows = conn.execute(
                """
                SELECT * FROM memory_versions
                WHERE tenant_id = ? AND memory_id = ?
                ORDER BY version ASC
                """,
                (tenant, memory_id),
            ).fetchall()
            link_rows = conn.execute(
                """
                SELECT * FROM memory_links
                WHERE tenant_id = ? AND (from_id = ? OR to_id = ?)
                ORDER BY relation ASC, from_id ASC, to_id ASC
                """,
                (tenant, memory_id, memory_id),
            ).fetchall()
            counterpart_ids = {
                str(link["to_id"]) if str(link["from_id"]) == memory_id else str(link["from_id"])
                for link in link_rows
            }
            related = self._fetch_memory_rows(conn, tenant, sorted(counterpart_ids))
            proposal_rows = conn.execute(
                """
                SELECT * FROM reasoning_proposals
                WHERE tenant_id = ? AND (left_id = ? OR right_id = ?)
                ORDER BY created_at DESC, id DESC
                LIMIT 50
                """,
                (tenant, memory_id, memory_id),
            ).fetchall()
            audit_rows = conn.execute(
                """
                SELECT * FROM audit_events
                WHERE tenant_id = ? AND memory_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (tenant, memory_id, audit_limit),
            ).fetchall()

        groups: dict[str, list[Memory]] = {
            "depends_on": [],
            "dependents": [],
            "supporters": [],
            "supports": [],
            "contradictions": [],
            "supersedes": [],
            "superseded_by": [],
        }
        for link in link_rows:
            from_id = str(link["from_id"])
            to_id = str(link["to_id"])
            other_id = to_id if from_id == memory_id else from_id
            other = related.get(other_id)
            if other is None:
                continue
            relation = str(link["relation"])
            if relation == LinkRelation.DEPENDS_ON.value:
                groups["depends_on" if from_id == memory_id else "dependents"].append(other)
            elif relation == LinkRelation.SUPPORTS.value:
                groups["supports" if from_id == memory_id else "supporters"].append(other)
            elif relation == LinkRelation.SUPERSEDES.value:
                groups["supersedes" if from_id == memory_id else "superseded_by"].append(other)
            elif relation == LinkRelation.CONTRADICTS.value:
                groups["contradictions"].append(other)

        superseded_by = groups["superseded_by"][0] if groups["superseded_by"] else None
        return MemoryExplanation(
            memory=memory,
            evidence=evidence,
            versions=tuple(self._version_from_row(item) for item in version_rows),
            depends_on=tuple(groups["depends_on"]),
            dependents=tuple(groups["dependents"]),
            supporters=tuple(groups["supporters"]),
            supports=tuple(groups["supports"]),
            contradictions=tuple(groups["contradictions"]),
            supersedes=tuple(groups["supersedes"]),
            superseded_by=superseded_by,
            proposals=tuple(self._proposal_from_row(item) for item in proposal_rows),
            audit=tuple(self._audit_from_row(item) for item in audit_rows),
        )

    def recall(
        self,
        tenant_id: str,
        query: str,
        *,
        limit: int = DEFAULT_RECALL_LIMIT,
        kinds: Iterable[MemoryKind | str] | None = None,
        tags: Iterable[str] = (),
        mode: QueryMode = "any",
        retrieval: RetrievalStrategy = "hybrid",
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        relevance: RelevancePolicy | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
        as_of: datetime | None = None,
        exclude_conflicted: bool = False,
        since: datetime | None = None,
        until: datetime | None = None,
        track_access: bool = True,
    ) -> list[RecallResult]:
        """Search memories with FTS5, optionally fused with vector candidates.

        Hybrid retrieval needs an embedder. Without one, with
        ``retrieval="lexical"``, or when the provider fails at query time, this
        falls back to the lexical path instead of refusing to answer.

        ``relevance`` is an opt-in policy for queries that may have no answer. It
        filters the ranked candidates and reports the count in diagnostics.
        ``as_of`` filters on the validity interval at that instant. It asks what
        was true in the world, not what the store believed then; use
        ``include_inactive=True`` to see retired memories that still cover it.
        """
        response = self.recall_with_diagnostics(
            tenant_id,
            query,
            limit=limit,
            kinds=kinds,
            tags=tags,
            mode=mode,
            retrieval=retrieval,
            min_similarity=min_similarity,
            relevance=relevance,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=exclude_conflicted,
            since=since,
            until=until,
            track_access=track_access,
            _collect_stale=False,
        )
        return list(response.results)

    def recall_with_diagnostics(
        self,
        tenant_id: str,
        query: str,
        *,
        limit: int = DEFAULT_RECALL_LIMIT,
        kinds: Iterable[MemoryKind | str] | None = None,
        tags: Iterable[str] = (),
        mode: QueryMode = "any",
        retrieval: RetrievalStrategy = "hybrid",
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        relevance: RelevancePolicy | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
        as_of: datetime | None = None,
        exclude_conflicted: bool = False,
        since: datetime | None = None,
        until: datetime | None = None,
        track_access: bool = True,
        _collect_stale: bool = True,
    ) -> RecallResponse:
        """Run recall and return the ranking plus degradation diagnostics.

        Query embedding happens before the read transaction. If inference fails,
        recall degrades to lexical search and says so in ``diagnostics``. Stored
        vectors with the wrong identity, stale content hash or unusable bytes are
        skipped rather than trusted.
        """
        tenant = self._tenant(tenant_id)
        terms = query_terms(query)
        if mode not in ("any", "all"):
            raise InvalidInputError("mode must be 'any' or 'all'")
        if retrieval not in ("lexical", "hybrid", "semantic"):
            raise InvalidInputError("retrieval must be 'lexical', 'hybrid' or 'semantic'")
        limit = self._limit(limit)
        kind_values = self._kind_filter(kinds)
        tag_values = self._tags(tags)
        policy = self._relevance_policy(relevance)
        if not isinstance(include_inactive, bool):
            raise InvalidInputError("include_inactive must be a boolean")
        if not isinstance(include_expired, bool):
            raise InvalidInputError("include_expired must be a boolean")
        if not isinstance(exclude_conflicted, bool):
            raise InvalidInputError("exclude_conflicted must be a boolean")
        if not isinstance(track_access, bool):
            raise InvalidInputError("track_access must be a boolean")
        min_similarity = self._similarity(min_similarity)
        as_of_dt = self._aware(as_of, "as_of") if as_of else None
        since_dt = self._aware(since, "since") if since else None
        until_dt = self._aware(until, "until") if until else None
        if since_dt is not None and until_dt is not None and since_dt > until_dt:
            raise InvalidInputError("since must not be after until")

        use_hybrid = retrieval in ("hybrid", "semantic") and self._embedder is not None
        use_lexical = retrieval != "semantic"
        if retrieval == "semantic" and self._embedder is None:
            raise InvalidStateError("semantic retrieval needs an embedding provider")
        degraded = False
        degradation_reason: str | None = None
        query_vector: tuple[float, ...] | None = None
        if use_hybrid:
            try:
                query_vector = self._embed_texts([query])[0]
            except EmbeddingError:
                if retrieval == "semantic":
                    raise
                # Retrieval is read-only. A provider outage should not take the
                # lexical index down with it. Writes still fail loudly.
                use_hybrid = False
                degraded = True
                degradation_reason = "embedding provider unavailable; used lexical retrieval"

        strategy: RetrievalStrategy = "hybrid" if use_hybrid else "lexical"
        if use_hybrid and retrieval == "semantic":
            strategy = "semantic"

        now = utc_now()
        match = build_match_query(terms, mode=mode)
        fetch_limit = min(limit * MAX_FETCH_MULTIPLIER, MAX_FETCH_ROWS)
        candidate_limit = min(
            max(limit * MAX_FETCH_MULTIPLIER, RRF_CANDIDATE_FLOOR),
            MAX_FETCH_ROWS,
        )
        semantic_candidates = 0
        invalid_vectors = 0
        stale_vectors: int | None = None
        validity_filtered: int | None = None
        conflict_filtered = 0

        with self._db.read() as conn:
            if as_of_dt is not None:
                validity_filtered = self._count_outside_validity(
                    conn,
                    tenant=tenant,
                    kinds=kind_values,
                    tags=tag_values,
                    include_inactive=include_inactive,
                    include_expired=include_expired,
                    as_of=as_of_dt,
                    now=now,
                )
            if exclude_conflicted:
                conflict_filtered = self._count_conflicted(
                    conn,
                    tenant=tenant,
                    kinds=kind_values,
                    tags=tag_values,
                    include_inactive=include_inactive,
                    include_expired=include_expired,
                    as_of=as_of_dt,
                    since=since_dt,
                    until=until_dt,
                    now=now,
                )
            lexical = (
                self._lexical_candidates(
                    conn,
                    tenant=tenant,
                    match=match,
                    terms=terms,
                    limit=candidate_limit if use_hybrid else fetch_limit,
                    kinds=kind_values,
                    tags=tag_values,
                    include_inactive=include_inactive,
                    include_expired=include_expired,
                    as_of=as_of_dt,
                    exclude_conflicted=exclude_conflicted,
                    since=since_dt,
                    until=until_dt,
                    now=now,
                )
                if use_lexical
                else []
            )
            if use_hybrid:
                semantic, invalid_vectors = self._semantic_candidates(
                    conn,
                    tenant=tenant,
                    query_vector=cast(tuple[float, ...], query_vector),
                    limit=candidate_limit,
                    min_similarity=min_similarity,
                    kinds=kind_values,
                    tags=tag_values,
                    include_inactive=include_inactive,
                    include_expired=include_expired,
                    as_of=as_of_dt,
                    exclude_conflicted=exclude_conflicted,
                    since=since_dt,
                    until=until_dt,
                    now=now,
                )
                semantic_candidates = len(semantic)
                if _collect_stale:
                    stale_vectors = self._count_stale_vectors(
                        conn,
                        tenant=tenant,
                        kinds=kind_values,
                        tags=tag_values,
                        include_inactive=include_inactive,
                        include_expired=include_expired,
                        as_of=as_of_dt,
                        exclude_conflicted=exclude_conflicted,
                        since=since_dt,
                        until=until_dt,
                        now=now,
                    )
                if retrieval == "semantic":
                    ranked = semantic
                else:
                    ranked = self._fuse(lexical, semantic, candidate_limit, terms)
            else:
                ranked = lexical[:fetch_limit]
            filtered, relevance_filtered = self._apply_relevance(ranked, terms, policy)
            candidates = filtered[:limit]
            evidence = self._evidence_map(
                conn, tenant, [candidate.memory.id for candidate in candidates]
            )

        if track_access and candidates:
            with self._db.write() as conn:
                conn.executemany(
                    """
                    UPDATE memories
                    SET access_count = access_count + 1, last_accessed_at = ?
                    WHERE tenant_id = ? AND id = ?
                    """,
                    [
                        (to_db_timestamp(now), tenant, candidate.memory.id)
                        for candidate in candidates
                    ],
                )
            candidates = [
                _ScoredMemory(
                    memory=candidate.memory.model_copy(
                        update={
                            "access_count": candidate.memory.access_count + 1,
                            "last_accessed_at": now,
                        }
                    ),
                    score=candidate.score,
                    lexical_score=candidate.lexical_score,
                    semantic_score=candidate.semantic_score,
                )
                for candidate in candidates
            ]

        results = tuple(
            RecallResult(
                memory=candidate.memory,
                score=candidate.score,
                matched_terms=self._matched_terms(candidate.memory, terms),
                evidence=evidence.get(candidate.memory.id, ()),
                strategy=strategy,
                lexical_score=candidate.lexical_score,
                semantic_score=candidate.semantic_score,
            )
            for candidate in candidates
        )
        diagnostics = RecallDiagnostics(
            requested_strategy=retrieval,
            strategy=strategy,
            embedding_model=self._embedding_model,
            embedding_provider=self._embedding_provider,
            embedding_revision=self._embedding_revision,
            embedding_dimensions=self._embedding_dimensions,
            lexical_candidates=len(lexical),
            semantic_candidates=semantic_candidates,
            stale_vectors=stale_vectors,
            invalid_vectors=invalid_vectors,
            relevance_filtered=relevance_filtered,
            relevance_policy=policy if policy is not None and policy.active else None,
            as_of=as_of_dt,
            validity_filtered=validity_filtered,
            conflict_filtered=conflict_filtered,
            history_included=any(
                candidate.memory.status is not MemoryStatus.ACTIVE for candidate in candidates
            ),
            degraded=degraded,
            degradation_reason=degradation_reason,
        )
        return RecallResponse(results=results, diagnostics=diagnostics)

    def assemble_context(
        self,
        tenant_id: str,
        query: str,
        *,
        policy: ContextPolicy | None = None,
        format: ContextFormat | None = None,
        counter: TokenCounter | None = None,
        limit: int = 50,
        kinds: Iterable[MemoryKind | str] | None = None,
        tags: Iterable[str] = (),
        mode: QueryMode = "any",
        retrieval: RetrievalStrategy = "hybrid",
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        relevance: RelevancePolicy | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
        as_of: datetime | None = None,
        exclude_conflicted: bool = False,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> ContextPackage:
        """Recall candidates and pack them into a token-budgeted context block.

        The budget applies to the rendered text, including the header, item
        separators and provenance lines. Items are selected in score order;
        near-duplicates are dropped and active ``depends_on`` parents are added
        as supporting context when the budget allows. Every exclusion is
        recorded with a reason.

        Retrieval never mutates access counters here. If the caller wants the
        access signal to move, it should use ``recall()`` or update deliberately.
        """
        tenant = self._tenant(tenant_id)
        selected = self._context_policy(policy)
        selected_format = self._context_format(format)
        selected_counter = resolve_counter(counter)
        limit = self._limit(limit, maximum=MAX_RECALL_LIMIT)
        response = self.recall_with_diagnostics(
            tenant_id,
            query,
            limit=limit,
            kinds=kinds,
            tags=tags,
            mode=mode,
            retrieval=retrieval,
            min_similarity=min_similarity,
            relevance=relevance,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=exclude_conflicted,
            since=since,
            until=until,
            track_access=False,
        )
        now = utc_now()
        candidates = self._context_candidates_from_results(
            response.results,
            relevance={result.memory.id: result.score for result in response.results},
            coverage=self._query_coverage(query, response.results),
            policy=selected,
            now=now,
        )
        return self._pack_with_dependencies(
            tenant=tenant,
            query=query,
            candidates=candidates,
            policy=selected,
            format=selected_format,
            counter=selected_counter,
            now=now,
        )

    def predict_context(
        self,
        tenant_id: str,
        task: str,
        *,
        provider: ContextPredictionProvider | None = None,
        policy: ContextPolicy | None = None,
        format: ContextFormat | None = None,
        counter: TokenCounter | None = None,
        limit: int = 50,
        kinds: Iterable[MemoryKind | str] | None = None,
        tags: Iterable[str] = (),
        mode: QueryMode = "any",
        retrieval: RetrievalStrategy = "hybrid",
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        relevance: RelevancePolicy | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
        as_of: datetime | None = None,
        exclude_conflicted: bool = False,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> ContextPackage:
        """Pack context for a task using deterministic predictive recall.

        The task itself is the first query. An optional provider may suggest up
        to four extra query strings, but it is never required and cannot choose
        memories. Candidates are fused by reciprocal rank across queries and
        scored with an access-frequency weight, so a memory the agent keeps
        using can surface without a model call.
        """
        tenant = self._tenant(tenant_id)
        query_terms(task)
        selected = self._context_policy(
            policy if policy is not None else ContextPolicy(access_weight=0.25)
        )
        selected_format = self._context_format(format)
        selected_counter = resolve_counter(counter)
        limit = self._limit(limit, maximum=MAX_RECALL_LIMIT)
        queries = self._prediction_queries(task, provider)

        merged_scores: dict[str, float] = {}
        merged_results: dict[str, RecallResult] = {}
        for query in queries:
            response = self.recall_with_diagnostics(
                tenant_id,
                query,
                limit=limit,
                kinds=kinds,
                tags=tags,
                mode=mode,
                retrieval=retrieval,
                min_similarity=min_similarity,
                relevance=relevance,
                include_inactive=include_inactive,
                include_expired=include_expired,
                as_of=as_of,
                exclude_conflicted=exclude_conflicted,
                since=since,
                until=until,
                track_access=False,
            )
            for rank, result in enumerate(response.results):
                memory_id = result.memory.id
                merged_scores[memory_id] = merged_scores.get(memory_id, 0.0) + (
                    1.0 / (PREDICTION_RRF_K + rank)
                )
                merged_results.setdefault(memory_id, result)

        results = tuple(merged_results.values())
        now = utc_now()
        candidates = self._context_candidates_from_results(
            results,
            relevance=merged_scores,
            coverage=self._query_coverage(task, results),
            policy=selected,
            now=now,
        )
        return self._pack_with_dependencies(
            tenant=tenant,
            query=task,
            candidates=candidates,
            policy=selected,
            format=selected_format,
            counter=selected_counter,
            now=now,
        )

    def _context_candidates_from_results(
        self,
        results: Sequence[RecallResult],
        *,
        relevance: dict[str, float],
        policy: ContextPolicy,
        now: datetime,
        coverage: dict[str, float] | None = None,
    ) -> list[ContextCandidate]:
        max_relevance = max(relevance.values(), default=0.0)
        return [
            ContextCandidate(
                memory=result.memory,
                score=score_memory(
                    result.memory,
                    relevance_raw=relevance.get(result.memory.id, 0.0),
                    max_relevance=max_relevance,
                    evidence=result.evidence,
                    policy=policy,
                    now=now,
                    coverage=(coverage or {}).get(result.memory.id, 1.0),
                ),
                evidence=result.evidence,
            )
            for result in results
        ]

    def _query_coverage(self, query: str, results: Sequence[RecallResult]) -> dict[str, float]:
        terms = query_terms(query)
        return {
            result.memory.id: exact_term_coverage(
                terms, f"{result.memory.content} {' '.join(result.memory.tags)}"
            )
            for result in results
        }

    def _pack_with_dependencies(
        self,
        *,
        tenant: str,
        query: str,
        candidates: list[ContextCandidate],
        policy: ContextPolicy,
        format: ContextFormat,
        counter: TokenCounter,
        now: datetime,
    ) -> ContextPackage:
        package = pack_context(
            tenant_id=tenant,
            query=query,
            candidates=candidates,
            policy=policy,
            format=format,
            counter=counter,
        )
        if not policy.include_dependencies or policy.dependency_depth <= 0:
            return package
        if not package.items:
            return package
        dependencies = self._context_dependencies(
            tenant,
            [item.memory.id for item in package.items],
            depth=policy.dependency_depth,
            now=now,
        )
        # A parent that was recalled but lost the relevance or budget race still
        # belongs in the block as support. Only a parent already selected as a
        # recall item is a duplicate.
        selected = {item.memory.id for item in package.items}
        dependencies = [
            (memory, parent_id) for memory, parent_id in dependencies if memory.id not in selected
        ]
        if not dependencies:
            return package
        dependency_ids = {memory.id for memory, _ in dependencies}
        candidates = [
            candidate for candidate in candidates if candidate.memory.id not in dependency_ids
        ]
        with self._db.read() as conn:
            evidence_map = self._evidence_map(
                conn, tenant, [memory.id for memory, _ in dependencies]
            )
        dependency_candidates = [
            ContextCandidate(
                memory=memory,
                score=score_memory(
                    memory,
                    relevance_raw=0.0,
                    max_relevance=1.0,
                    evidence=evidence_map.get(memory.id, ()),
                    policy=policy,
                    now=now,
                ),
                evidence=evidence_map.get(memory.id, ()),
                role="dependency",
                dependency_of=parent_id,
            )
            for memory, parent_id in dependencies
        ]
        return pack_context(
            tenant_id=tenant,
            query=query,
            candidates=[*candidates, *dependency_candidates],
            policy=policy,
            format=format,
            counter=counter,
        )

    def _context_dependencies(
        self,
        tenant: str,
        roots: list[str],
        *,
        depth: int,
        now: datetime,
    ) -> list[tuple[Memory, str]]:
        seen = set(roots)
        frontier = list(dict.fromkeys(roots))
        found: list[tuple[Memory, str]] = []
        with self._db.read() as conn:
            for _ in range(depth):
                if not frontier or len(found) >= MAX_CONTEXT_DEPENDENCIES:
                    break
                placeholders = ",".join("?" for _ in frontier)
                rows = conn.execute(
                    f"""
                    SELECT m.*, l.from_id AS parent_id
                    FROM memory_links AS l
                    JOIN memories AS m
                      ON m.tenant_id = l.tenant_id AND m.id = l.to_id
                    WHERE l.tenant_id = ? AND l.relation = 'depends_on'
                      AND l.from_id IN ({placeholders})
                      AND m.status = 'active'
                      AND (m.expires_at IS NULL OR m.expires_at > ?)
                    ORDER BY l.from_id ASC, m.id ASC
                    """,  # noqa: S608 - placeholders are generated, ids are bound
                    (tenant, *frontier, to_db_timestamp(now)),
                ).fetchall()
                next_frontier: list[str] = []
                for row in rows:
                    memory = self._memory_from_row(row)
                    if memory.id in seen:
                        continue
                    seen.add(memory.id)
                    found.append((memory, str(row["parent_id"])))
                    next_frontier.append(memory.id)
                    if len(found) >= MAX_CONTEXT_DEPENDENCIES:
                        break
                frontier = next_frontier
        return found

    @staticmethod
    def _prediction_queries(
        task: str, provider: ContextPredictionProvider | None
    ) -> tuple[str, ...]:
        queries = [task]
        if provider is None:
            return tuple(queries)
        if not isinstance(provider, ContextPredictionProvider):
            raise InvalidInputError("provider must implement suggest_queries(task)")
        suggestions = provider.suggest_queries(task)
        if isinstance(suggestions, str) or not isinstance(suggestions, Sequence):
            raise InvalidInputError("provider suggestions must be a sequence of strings")
        for index, suggestion in enumerate(suggestions):
            if index >= MAX_SUGGESTED_QUERIES:
                break
            if not isinstance(suggestion, str):
                raise InvalidInputError("provider suggestions must be strings")
            if len(suggestion) > MAX_SUGGESTION_CHARS:
                raise InvalidInputError("provider suggestion is too long")
            query_terms(suggestion)
            queries.append(suggestion)
        return tuple(queries)

    @staticmethod
    def _context_policy(value: ContextPolicy | None) -> ContextPolicy:
        if value is None:
            return ContextPolicy()
        if not isinstance(value, ContextPolicy):
            raise InvalidInputError("policy must be a ContextPolicy")
        return value

    @staticmethod
    def _context_format(value: ContextFormat | None) -> ContextFormat:
        if value is None:
            return ContextFormat()
        if not isinstance(value, ContextFormat):
            raise InvalidInputError("format must be a ContextFormat")
        return value

    def evidence(self, tenant_id: str, memory_id: str) -> tuple[Evidence, ...]:
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        with self._db.read() as conn:
            if self._fetch_memory_row(conn, tenant, memory_id) is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            return self._evidence_for(conn, tenant, memory_id)

    def attach_evidence(
        self,
        tenant_id: str,
        memory_id: str,
        source: Source,
        *,
        actor: str = "api",
    ) -> tuple[Evidence, bool]:
        """Attach another piece of evidence to an existing memory.

        Repeated ingestion of the same source and quote is a no-op: the unique
        constraint is part of the identity, not an error. A different source with
        the same quote is independent evidence and is kept. The boolean is True
        when a new row was written.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        source = self._source(source)
        actor = self._actor(actor)
        now = utc_now()
        with self._db.write() as conn:
            if self._fetch_memory_row(conn, tenant, memory_id) is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            inserted = self._insert_evidence_row(
                conn,
                tenant=tenant,
                memory_id=memory_id,
                source=source,
                now=now,
            )
            if inserted is not None:
                self._audit(
                    conn,
                    tenant=tenant,
                    action="evidence.attached",
                    memory_id=memory_id,
                    actor=actor,
                    detail={
                        "source_id": source.id,
                        "kind": source.kind.value,
                        "trust": source.effective_trust,
                        "quote_sha256": content_sha256(source.quote),
                    },
                    created_at=now,
                )
                return inserted, True
            existing = conn.execute(
                """
                SELECT * FROM evidence
                WHERE tenant_id = ? AND memory_id = ? AND source_id = ? AND quote_sha256 = ?
                """,
                (tenant, memory_id, source.id, content_sha256(source.quote)),
            ).fetchone()
        if existing is None:
            raise StorageError("evidence insert was ignored but no matching row exists")
        return self._evidence_from_row(existing), False

    def history(self, tenant_id: str, memory_id: str) -> list[MemoryVersion]:
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        with self._db.read() as conn:
            if self._fetch_memory_row(conn, tenant, memory_id) is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            rows = conn.execute(
                """
                SELECT * FROM memory_versions
                WHERE tenant_id = ? AND memory_id = ?
                ORDER BY version ASC
                """,
                (tenant, memory_id),
            ).fetchall()
        return [self._version_from_row(row) for row in rows]

    def audit(
        self,
        tenant_id: str,
        *,
        memory_id: str | None = None,
        limit: int = 50,
    ) -> list[AuditEvent]:
        tenant = self._tenant(tenant_id)
        limit = self._limit(limit, maximum=500)
        with self._db.read() as conn:
            if memory_id is None:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_events
                    WHERE tenant_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (tenant, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_events
                    WHERE tenant_id = ? AND memory_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (tenant, self._memory_id(memory_id), limit),
                ).fetchall()
        return [self._audit_from_row(row) for row in rows]

    def contradictions(
        self,
        tenant_id: str,
        *,
        include_resolved: bool = False,
        limit: int = 100,
    ) -> list[Contradiction]:
        tenant = self._tenant(tenant_id)
        limit = self._limit(limit)
        if not isinstance(include_resolved, bool):
            raise InvalidInputError("include_resolved must be a boolean")
        status_clause = (
            "" if include_resolved else "AND a.status = 'active' AND b.status = 'active'"
        )
        query = f"""
            SELECT l.from_id, l.to_id, l.created_at
            FROM memory_links AS l
            JOIN memories AS a ON a.tenant_id = l.tenant_id AND a.id = l.from_id
            JOIN memories AS b ON b.tenant_id = l.tenant_id AND b.id = l.to_id
            WHERE l.tenant_id = ? AND l.relation = 'contradicts' {status_clause}
            ORDER BY l.created_at DESC
            LIMIT ?
            """  # noqa: S608 - status_clause is a fixed internal string
        with self._db.read() as conn:
            rows = conn.execute(query, (tenant, limit)).fetchall()
            contradictions: list[Contradiction] = []
            for row in rows:
                left_row = self._fetch_memory_row(conn, tenant, row["from_id"])
                right_row = self._fetch_memory_row(conn, tenant, row["to_id"])
                if left_row is None or right_row is None:
                    continue
                contradictions.append(
                    Contradiction(
                        left=self._memory_from_row(left_row),
                        right=self._memory_from_row(right_row),
                        created_at=from_db_timestamp(row["created_at"]),
                    )
                )
        return contradictions

    def stats(self, tenant_id: str) -> MemoryStats:
        tenant = self._tenant(tenant_id)
        with self._db.read() as conn:
            status_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count FROM memories
                WHERE tenant_id = ? GROUP BY status
                """,
                (tenant,),
            ).fetchall()
            kind_rows = conn.execute(
                "SELECT kind, COUNT(*) AS count FROM memories WHERE tenant_id = ? GROUP BY kind",
                (tenant,),
            ).fetchall()
            evidence_count = conn.execute(
                "SELECT COUNT(*) AS count FROM evidence WHERE tenant_id = ?", (tenant,)
            ).fetchone()["count"]
            dependency_count = conn.execute(
                """
                SELECT COUNT(*) AS count FROM memory_links
                WHERE tenant_id = ? AND relation = 'depends_on'
                """,
                (tenant,),
            ).fetchone()["count"]
            contradiction_count = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM memory_links AS l
                JOIN memories AS a ON a.tenant_id = l.tenant_id AND a.id = l.from_id
                JOIN memories AS b ON b.tenant_id = l.tenant_id AND b.id = l.to_id
                WHERE l.tenant_id = ? AND l.relation = 'contradicts'
                  AND a.status = 'active' AND b.status = 'active'
                """,
                (tenant,),
            ).fetchone()["count"]
            proposal_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count FROM reasoning_proposals
                WHERE tenant_id = ? GROUP BY status
                """,
                (tenant,),
            ).fetchall()
            maintenance_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count FROM maintenance_proposals
                WHERE tenant_id = ? GROUP BY status
                """,
                (tenant,),
            ).fetchall()

        proposal_statuses = {str(row["status"]): int(row["count"]) for row in proposal_rows}
        maintenance_statuses = {str(row["status"]): int(row["count"]) for row in maintenance_rows}
        statuses = {str(row["status"]): int(row["count"]) for row in status_rows}
        by_kind = {kind.value: 0 for kind in MemoryKind}
        by_kind.update({str(row["kind"]): int(row["count"]) for row in kind_rows})
        return MemoryStats(
            total=sum(statuses.values()),
            active=statuses.get(MemoryStatus.ACTIVE.value, 0),
            invalidated=statuses.get(MemoryStatus.INVALIDATED.value, 0),
            superseded=statuses.get(MemoryStatus.SUPERSEDED.value, 0),
            by_kind=by_kind,
            evidence=int(evidence_count),
            dependencies=int(dependency_count),
            unresolved_contradictions=int(contradiction_count),
            pending_proposals=proposal_statuses.get(ReasoningProposalStatus.PENDING.value, 0),
            stale_proposals=proposal_statuses.get(ReasoningProposalStatus.STALE.value, 0),
            pending_maintenance=maintenance_statuses.get(
                MaintenanceProposalStatus.PENDING.value, 0
            ),
            stale_maintenance=maintenance_statuses.get(MaintenanceProposalStatus.STALE.value, 0),
        )

    # ------------------------------------------------------------------
    # Internal SQL helpers
    # ------------------------------------------------------------------

    def _recall_filters(
        self,
        *,
        tenant: str,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime | None,
        exclude_conflicted: bool,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
        apply_validity: bool = True,
    ) -> tuple[list[str], list[Any]]:
        clauses = ["m.tenant_id = ?"]
        params: list[Any] = [tenant]
        if not include_inactive:
            clauses.append("m.status = 'active'")
        if not include_expired:
            clauses.append("(m.expires_at IS NULL OR m.expires_at > ?)")
            params.append(to_db_timestamp(now))
        if kinds:
            placeholders = ", ".join("?" for _ in kinds)
            clauses.append(f"m.kind IN ({placeholders})")
            params.extend(kind.value for kind in kinds)
        for tag in tags:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(m.tags) AS tag_value WHERE tag_value.value = ?)"
            )
            params.append(tag)
        if since is not None:
            clauses.append("m.occurred_at >= ?")
            params.append(to_db_timestamp(since))
        if until is not None:
            clauses.append("m.occurred_at <= ?")
            params.append(to_db_timestamp(until))
        if apply_validity:
            instant = to_db_timestamp(as_of or now)
            clauses.append("m.valid_from <= ?")
            clauses.append("(m.valid_to IS NULL OR m.valid_to > ?)")
            params.extend([instant, instant])
        if exclude_conflicted:
            clauses.append(
                """
                NOT EXISTS (
                    SELECT 1 FROM memory_links AS l
                    JOIN memories AS other
                      ON other.tenant_id = l.tenant_id
                     AND other.id = CASE WHEN l.from_id = m.id THEN l.to_id ELSE l.from_id END
                    WHERE l.tenant_id = m.tenant_id
                      AND l.relation = 'contradicts'
                      AND (l.from_id = m.id OR l.to_id = m.id)
                      AND other.status = 'active'
                )
                """
            )
        return clauses, params

    def _count_outside_validity(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime,
        now: datetime,
    ) -> int:
        clauses, params = self._recall_filters(
            tenant=tenant,
            kinds=kinds,
            tags=tags,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=False,
            since=None,
            until=None,
            now=now,
            apply_validity=False,
        )
        instant = to_db_timestamp(as_of)
        clauses.append("(m.valid_from > ? OR (m.valid_to IS NOT NULL AND m.valid_to <= ?))")
        params.extend([instant, instant])
        row = conn.execute(
            f"SELECT COUNT(*) AS count FROM memories AS m WHERE {' AND '.join(clauses)}",  # noqa: S608
            params,
        ).fetchone()
        return int(row["count"])

    def _count_conflicted(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime | None,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
    ) -> int:
        clauses, params = self._recall_filters(
            tenant=tenant,
            kinds=kinds,
            tags=tags,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=False,
            since=since,
            until=until,
            now=now,
        )
        clauses.append(
            """
            EXISTS (
                SELECT 1 FROM memory_links AS l
                JOIN memories AS other
                  ON other.tenant_id = l.tenant_id
                 AND other.id = CASE WHEN l.from_id = m.id THEN l.to_id ELSE l.from_id END
                WHERE l.tenant_id = m.tenant_id
                  AND l.relation = 'contradicts'
                  AND (l.from_id = m.id OR l.to_id = m.id)
                  AND other.status = 'active'
            )
            """
        )
        row = conn.execute(
            f"SELECT COUNT(*) AS count FROM memories AS m WHERE {' AND '.join(clauses)}",  # noqa: S608
            params,
        ).fetchone()
        return int(row["count"])

    def _lexical_candidates(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        match: str,
        terms: tuple[str, ...],
        limit: int,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime | None,
        exclude_conflicted: bool,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
    ) -> list[_ScoredMemory]:
        clauses, params = self._recall_filters(
            tenant=tenant,
            kinds=kinds,
            tags=tags,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=exclude_conflicted,
            since=since,
            until=until,
            now=now,
        )
        where = ["memory_fts MATCH ?", *clauses]
        # CROSS JOIN pins the FTS table first. With a plain JOIN, SQLite can
        # decide to scan memories through the tenant/validity index before it
        # consults MATCH, which turns a selective query into a full tenant scan.
        rows = conn.execute(
            f"""
            SELECT m.*, bm25(memory_fts, 1.0, 0.5) AS bm25_rank
            FROM memory_fts
            CROSS JOIN memories AS m ON m.rowid = memory_fts.rowid
            WHERE {" AND ".join(where)}
            ORDER BY bm25_rank ASC
            LIMIT ?
            """,  # noqa: S608 - where holds fixed fragments with bound parameters
            [match, *params, limit],
        ).fetchall()

        candidates: list[_ScoredMemory] = []
        for row in rows:
            memory = self._memory_from_row(row)
            score = relevance_score(
                float(row["bm25_rank"]),
                importance=memory.importance,
                occurred_at=memory.occurred_at,
                now=now,
            )
            coverage = exact_term_coverage(terms, f"{memory.content} {' '.join(memory.tags)}")
            score *= 1.0 + LEXICAL_EXACT_BOOST * coverage
            candidates.append(_ScoredMemory(memory=memory, score=score, lexical_score=score))
        candidates.sort(key=lambda candidate: (-candidate.score, candidate.memory.id))
        return candidates

    def _semantic_candidates(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        query_vector: Sequence[float],
        limit: int,
        min_similarity: float,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime | None,
        exclude_conflicted: bool,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
    ) -> tuple[list[_ScoredMemory], int]:
        if (
            self._embedding_model is None
            or self._embedding_provider is None
            or self._embedding_revision is None
            or self._embedding_dimensions is None
        ):
            return [], 0
        clauses, params = self._recall_filters(
            tenant=tenant,
            kinds=kinds,
            tags=tags,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=exclude_conflicted,
            since=since,
            until=until,
            now=now,
        )
        where = [
            "e.model = ?",
            "e.provider = ?",
            "e.revision = ?",
            "e.dimensions = ?",
            "e.content_sha256 = m.content_sha256",
            *clauses,
        ]
        # Exact scan for now. The heap keeps memory bounded, and vectors carry
        # their own provider, revision and dimensions so a config change cannot
        # mix incompatible spaces.
        query = f"""
            SELECT e.memory_id AS memory_id, e.vector AS vector
            FROM memory_embeddings AS e
            JOIN memories AS m ON m.tenant_id = e.tenant_id AND m.id = e.memory_id
            WHERE {" AND ".join(where)}
            """  # noqa: S608 - where holds fixed fragments with bound parameters
        parameters = [
            self._embedding_model,
            self._embedding_provider,
            self._embedding_revision,
            self._embedding_dimensions,
            *params,
        ]
        approximate = (
            self._approximate_vector_scan(
                conn,
                query=query,
                parameters=parameters,
                query_vector=query_vector,
                dimensions=self._embedding_dimensions,
                limit=limit,
                min_similarity=min_similarity,
            )
            if numpy_available()
            else None
        )
        if approximate is not None:
            nearest, invalid = approximate
        else:
            nearest, invalid = self._exact_vector_scan(
                conn.execute(query, parameters),
                query_vector=query_vector,
                dimensions=self._embedding_dimensions,
                limit=limit,
                min_similarity=min_similarity,
            )

        selected = sorted(nearest, key=lambda item: (-item[0], item[1]))
        memories = self._fetch_memory_rows(conn, tenant, [memory_id for _, memory_id in selected])
        candidates: list[_ScoredMemory] = []
        for score, memory_id in selected:
            memory = memories.get(memory_id)
            if memory is None:
                continue
            candidates.append(_ScoredMemory(memory=memory, score=score, semantic_score=score))
        return candidates, invalid

    @staticmethod
    def _exact_vector_scan(
        rows: Iterable[sqlite3.Row],
        *,
        query_vector: Sequence[float],
        dimensions: int,
        limit: int,
        min_similarity: float,
    ) -> tuple[list[tuple[float, str]], int]:
        """Score every vector with the canonical scalar dot product."""
        nearest: list[tuple[float, str]] = []
        invalid = 0
        for row in rows:
            score = stored_vector_similarity(query_vector, row[1], dimensions)
            if score is None:
                invalid += 1
                continue
            if score <= min_similarity:
                continue
            item = (score, str(row[0]))
            if len(nearest) < limit:
                heapq.heappush(nearest, item)
            elif item > nearest[0]:
                heapq.heapreplace(nearest, item)
        return nearest, invalid

    def _approximate_vector_scan(
        self,
        conn: sqlite3.Connection,
        *,
        query: str,
        parameters: Sequence[Any],
        query_vector: Sequence[float],
        dimensions: int,
        limit: int,
        min_similarity: float,
    ) -> tuple[list[tuple[float, str]], int] | None:
        """Shortlist vectors with numpy, then rank the shortlist exactly.

        This is not an index. It still reads every stored vector, but scores them
        in one float32 matrix-vector product per batch instead of a Python loop.
        Only the shortlist gets a canonical float64 score, and the scan falls back
        to the exact Python path when float32 error could have affected the cutoff.
        Returns None when the caller should use that path.
        """
        pool_size = min(MAX_FETCH_ROWS, max(limit * 8, VECTOR_POOL_FLOOR))
        cursor = conn.execute(query, parameters)
        approximate: list[tuple[float, str]] = []
        blobs: dict[str, bytes] = {}
        discarded_max = -math.inf
        discarded = 0
        invalid = 0
        while True:
            batch = cursor.fetchmany(VECTOR_SCAN_BATCH)
            if not batch:
                break
            ids: list[str] = []
            batch_blobs: list[bytes] = []
            for row in batch:
                blob = row[1]
                if not isinstance(blob, (bytes, bytearray)) or len(blob) != dimensions * 4:
                    invalid += 1
                    continue
                ids.append(str(row[0]))
                batch_blobs.append(bytes(blob))
            if not batch_blobs:
                continue
            scores = batch_dot_scores(query_vector, batch_blobs, dimensions)
            if scores is None:
                return None
            for memory_id, blob, score in zip(ids, batch_blobs, scores, strict=True):
                item = (score, memory_id)
                if len(approximate) < pool_size:
                    heapq.heappush(approximate, item)
                    blobs[memory_id] = blob
                elif item > approximate[0]:
                    evicted_score, evicted_id = heapq.heapreplace(approximate, item)
                    blobs.pop(evicted_id, None)
                    blobs[memory_id] = blob
                    discarded_max = max(discarded_max, evicted_score)
                    discarded += 1
                else:
                    discarded_max = max(discarded_max, score)
                    discarded += 1

        exact: list[tuple[float, str]] = []
        for _, memory_id in approximate:
            canonical = stored_vector_similarity(query_vector, blobs[memory_id], dimensions)
            if canonical is None:
                invalid += 1
                continue
            if canonical <= min_similarity:
                continue
            item = (canonical, memory_id)
            if len(exact) < limit:
                heapq.heappush(exact, item)
            elif item > exact[0]:
                heapq.heapreplace(exact, item)

        if discarded:
            # A dropped row can only change the answer if its canonical score is
            # within float32 error of the current cutoff. When it might, the
            # caller rescans every vector the slow, exact way.
            cutoff = exact[-1][0] if len(exact) == limit else -math.inf
            if discarded_max + VECTOR_SCORE_ERROR_BOUND >= cutoff:
                return None
        return exact, invalid

    def _count_stale_vectors(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        as_of: datetime | None,
        exclude_conflicted: bool,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
    ) -> int:
        if (
            self._embedding_model is None
            or self._embedding_provider is None
            or self._embedding_revision is None
            or self._embedding_dimensions is None
        ):
            return 0
        clauses, params = self._recall_filters(
            tenant=tenant,
            kinds=kinds,
            tags=tags,
            include_inactive=include_inactive,
            include_expired=include_expired,
            as_of=as_of,
            exclude_conflicted=exclude_conflicted,
            since=since,
            until=until,
            now=now,
        )
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS count
            FROM memory_embeddings AS e
            JOIN memories AS m ON m.tenant_id = e.tenant_id AND m.id = e.memory_id
            WHERE e.model = ? AND e.provider = ? AND e.revision = ?
              AND e.dimensions = ? AND e.content_sha256 <> m.content_sha256
              AND {" AND ".join(clauses)}
            """,  # noqa: S608 - clauses hold fixed fragments with bound parameters
            [
                self._embedding_model,
                self._embedding_provider,
                self._embedding_revision,
                self._embedding_dimensions,
                *params,
            ],
        ).fetchone()
        return int(row["count"])

    @staticmethod
    def _fuse(
        lexical: list[_ScoredMemory],
        semantic: list[_ScoredMemory],
        limit: int,
        terms: tuple[str, ...],
    ) -> list[_ScoredMemory]:
        if not lexical and not semantic:
            return []
        scores = reciprocal_rank_fusion(
            [
                [candidate.memory.id for candidate in lexical],
                [candidate.memory.id for candidate in semantic],
            ],
            weights=[1.0, RRF_SEMANTIC_WEIGHT],
        )
        by_id: dict[str, _ScoredMemory] = {candidate.memory.id: candidate for candidate in lexical}
        for candidate in semantic:
            existing = by_id.get(candidate.memory.id)
            if existing is None:
                by_id[candidate.memory.id] = candidate
            else:
                by_id[candidate.memory.id] = _ScoredMemory(
                    memory=existing.memory,
                    score=existing.score,
                    lexical_score=existing.lexical_score,
                    semantic_score=candidate.semantic_score,
                )
        fused = []
        for candidate in by_id.values():
            coverage = exact_term_coverage(
                terms,
                f"{candidate.memory.content} {' '.join(candidate.memory.tags)}",
            )
            fused.append(
                _ScoredMemory(
                    memory=candidate.memory,
                    score=scores[candidate.memory.id]
                    + EXACT_FUSION_BONUS * coverage * coverage / (DEFAULT_RRF_K + 1),
                    lexical_score=candidate.lexical_score,
                    semantic_score=candidate.semantic_score,
                )
            )
        fused.sort(key=lambda candidate: (-candidate.score, candidate.memory.id))
        return fused[:limit]

    @staticmethod
    def _apply_relevance(
        candidates: Sequence[_ScoredMemory],
        terms: tuple[str, ...],
        policy: RelevancePolicy | None,
    ) -> tuple[list[_ScoredMemory], int]:
        """Drop candidates that fail an explicit relevance policy.

        Semantic floors compare against the stored similarity for the same
        query. A candidate without a semantic score cannot satisfy one, which is
        deliberate: a caller asking for vector confidence should not silently
        receive lexical-only results after a provider outage.
        """
        if policy is None or not policy.active or not candidates:
            return list(candidates), 0
        semantic_scores = [
            candidate.semantic_score
            for candidate in candidates
            if candidate.semantic_score is not None
        ]
        best = max(semantic_scores) if semantic_scores else None

        def passes(candidate: _ScoredMemory) -> bool:
            semantic = candidate.semantic_score
            if policy.min_semantic_similarity > -1.0 and (
                semantic is None or semantic < policy.min_semantic_similarity
            ):
                return False
            if policy.min_relative_similarity > 0.0:
                if semantic is None or best is None or best <= 0.0:
                    return False
                if semantic / best < policy.min_relative_similarity:
                    return False
            if policy.require_lexical_support and not Engram._matched_terms(
                candidate.memory, terms
            ):
                return False
            if policy.min_term_coverage > 0.0:
                coverage = exact_term_coverage(
                    terms,
                    f"{candidate.memory.content} {' '.join(candidate.memory.tags)}",
                )
                if coverage < policy.min_term_coverage:
                    return False
            return True

        kept = [candidate for candidate in candidates if passes(candidate)]
        return kept, len(candidates) - len(kept)

    @staticmethod
    def _matched_terms(memory: Memory, terms: Sequence[str]) -> tuple[str, ...]:
        content_terms = set(extract_terms(memory.content, limit=10_000))
        tag_terms = set(extract_terms(" ".join(memory.tags)))
        return tuple(
            term
            for term in terms
            if any(term_matches(term, candidate) for candidate in content_terms | tag_terms)
        )

    def _fetch_memory_rows(
        self,
        conn: sqlite3.Connection,
        tenant: str,
        memory_ids: Sequence[str],
    ) -> dict[str, Memory]:
        if not memory_ids:
            return {}
        rows = conn.execute(
            """
            SELECT * FROM memories
            WHERE tenant_id = ?
              AND id IN (SELECT value FROM json_each(?))
            """,
            (tenant, canonical_json(list(memory_ids))),
        ).fetchall()
        return {str(row["id"]): self._memory_from_row(row) for row in rows}

    def _store_embedding(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_id: str,
        content_hash: str,
        vector: Sequence[float],
        now: datetime,
    ) -> None:
        model = cast(str, self._embedding_model)
        provider = cast(str, self._embedding_provider)
        revision = cast(str, self._embedding_revision)
        dimensions = cast(int, self._embedding_dimensions)
        timestamp = to_db_timestamp(now)
        conn.execute(
            """
            INSERT INTO memory_embeddings (
                tenant_id, memory_id, model, provider, revision, dimensions, vector,
                content_sha256, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant_id, memory_id, model) DO UPDATE SET
                provider = excluded.provider,
                revision = excluded.revision,
                dimensions = excluded.dimensions,
                vector = excluded.vector,
                content_sha256 = excluded.content_sha256,
                updated_at = excluded.updated_at
            """,
            (
                tenant,
                memory_id,
                model,
                provider,
                revision,
                dimensions,
                pack_vector(vector),
                content_hash,
                timestamp,
                timestamp,
            ),
        )

    def _embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if (
            self._embedder is None
            or self._embedding_model is None
            or self._embedding_dimensions is None
        ):
            raise InvalidStateError("no embedding provider is configured")
        model = self._embedding_model
        dimensions = self._embedding_dimensions
        try:
            with self._embed_lock:
                raw = list(self._embedder.embed(list(texts)))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"embedding provider {model!r} failed: {exc}") from exc

        if len(raw) != len(texts):
            raise EmbeddingError(
                f"embedding provider {model!r} returned {len(raw)} vectors for {len(texts)} inputs"
            )
        vectors: list[tuple[float, ...]] = []
        for index, vector in enumerate(raw):
            try:
                vectors.append(normalize_vector(vector, dimensions))
            except EmbeddingError as exc:
                raise EmbeddingError(
                    f"embedding provider {model!r} returned a bad vector at index {index}: {exc}"
                ) from exc
        return vectors

    def _evidence_map(
        self, conn: sqlite3.Connection, tenant: str, memory_ids: list[str]
    ) -> dict[str, tuple[Evidence, ...]]:
        if not memory_ids:
            return {}
        rows = conn.execute(
            """
            SELECT * FROM evidence
            WHERE tenant_id = ?
              AND memory_id IN (SELECT value FROM json_each(?))
            ORDER BY observed_at ASC, id ASC
            """,
            (tenant, canonical_json(memory_ids)),
        ).fetchall()
        grouped: dict[str, list[Evidence]] = {}
        for row in rows:
            item = self._evidence_from_row(row)
            grouped.setdefault(item.memory_id, []).append(item)
        return {memory_id: tuple(items) for memory_id, items in grouped.items()}

    def _evidence_for(
        self, conn: sqlite3.Connection, tenant: str, memory_id: str
    ) -> tuple[Evidence, ...]:
        rows = conn.execute(
            """
            SELECT * FROM evidence
            WHERE tenant_id = ? AND memory_id = ?
            ORDER BY observed_at ASC, id ASC
            """,
            (tenant, memory_id),
        ).fetchall()
        return tuple(self._evidence_from_row(row) for row in rows)

    def _insert_evidence(
        self,
        conn: sqlite3.Connection,
        memory: Memory,
        source: Source,
        now: datetime,
    ) -> Evidence | None:
        return self._insert_evidence_row(
            conn,
            tenant=memory.tenant_id,
            memory_id=memory.id,
            source=source,
            now=now,
        )

    def _insert_evidence_row(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_id: str,
        source: Source,
        now: datetime,
    ) -> Evidence | None:
        evidence = Evidence(
            tenant_id=tenant,
            id=new_id("ev"),
            memory_id=memory_id,
            kind=source.kind,
            source_id=source.id,
            quote=source.quote,
            observed_at=source.observed_at.astimezone(UTC),
            metadata=source.metadata,
            created_at=now,
            trust=source.effective_trust,
        )
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO evidence (
                tenant_id, id, memory_id, kind, source_id, quote, quote_sha256,
                observed_at, metadata, created_at, trust
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence.tenant_id,
                evidence.id,
                evidence.memory_id,
                evidence.kind.value,
                evidence.source_id,
                evidence.quote,
                content_sha256(evidence.quote),
                to_db_timestamp(evidence.observed_at),
                canonical_json(evidence.metadata),
                to_db_timestamp(evidence.created_at),
                evidence.trust,
            ),
        )
        return evidence if cursor.rowcount == 1 else None

    def _insert_version(
        self,
        conn: sqlite3.Connection,
        memory: Memory,
        *,
        actor: str,
        reason: str,
        created_at: datetime,
    ) -> None:
        conn.execute(
            """
            INSERT INTO memory_versions (
                tenant_id, memory_id, version, kind, content, tags, metadata,
                status, importance, confidence, occurred_at, expires_at,
                valid_from, valid_to, superseded_by, actor, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.tenant_id,
                memory.id,
                memory.version,
                memory.kind.value,
                memory.content,
                canonical_json(list(memory.tags)),
                canonical_json(memory.metadata),
                memory.status.value,
                memory.importance,
                memory.confidence,
                to_db_timestamp(memory.occurred_at),
                to_db_timestamp(memory.expires_at) if memory.expires_at else None,
                to_db_timestamp(memory.valid_from),
                to_db_timestamp(memory.valid_to) if memory.valid_to else None,
                memory.superseded_by,
                actor,
                reason,
                to_db_timestamp(created_at),
            ),
        )

    def _audit(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        action: str,
        memory_id: str | None,
        actor: str,
        detail: dict[str, Any],
        created_at: datetime,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_events (id, tenant_id, action, memory_id, actor, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id("aud"),
                tenant,
                action,
                memory_id,
                actor,
                canonical_json(detail),
                to_db_timestamp(created_at),
            ),
        )

    def _fetch_memory_row(
        self, conn: sqlite3.Connection, tenant: str, memory_id: str
    ) -> sqlite3.Row | None:
        return cast(
            sqlite3.Row | None,
            conn.execute(
                "SELECT * FROM memories WHERE tenant_id = ? AND id = ?",
                (tenant, memory_id),
            ).fetchone(),
        )

    def _transitive_dependents(
        self, conn: sqlite3.Connection, tenant: str, memory_id: str
    ) -> set[str]:
        rows = conn.execute(
            """
            WITH RECURSIVE dependents(id) AS (
                SELECT from_id FROM memory_links
                WHERE tenant_id = ? AND to_id = ? AND relation = 'depends_on'
                UNION
                SELECT l.from_id FROM memory_links AS l
                JOIN dependents AS d ON l.to_id = d.id
                WHERE l.tenant_id = ? AND l.relation = 'depends_on'
            )
            SELECT id FROM dependents
            """,
            (tenant, memory_id, tenant),
        ).fetchall()
        return {str(row["id"]) for row in rows}

    def _would_cycle(self, conn: sqlite3.Connection, tenant: str, from_id: str, to_id: str) -> bool:
        if from_id == to_id:
            return True
        # A cycle needs a path from `to_id` back to `from_id`. If nothing
        # depends on `from_id` yet, no such path can end there, so the
        # recursive walk is unnecessary. This is the common case when a new
        # memory is linked to an existing graph: building a chain one edge at a
        # time used to walk the whole remaining chain for every insert.
        incoming = conn.execute(
            """
            SELECT 1 FROM memory_links
            WHERE tenant_id = ? AND to_id = ? AND relation = 'depends_on'
            LIMIT 1
            """,
            (tenant, from_id),
        ).fetchone()
        if incoming is None:
            return False
        outgoing = conn.execute(
            """
            SELECT 1 FROM memory_links
            WHERE tenant_id = ? AND from_id = ? AND relation = 'depends_on'
            LIMIT 1
            """,
            (tenant, to_id),
        ).fetchone()
        if outgoing is None:
            return False
        row = conn.execute(
            """
            WITH RECURSIVE reachable(id) AS (
                SELECT to_id FROM memory_links
                WHERE tenant_id = ? AND from_id = ? AND relation = 'depends_on'
                UNION
                SELECT l.to_id FROM memory_links AS l
                JOIN reachable AS r ON l.from_id = r.id
                WHERE l.tenant_id = ? AND l.relation = 'depends_on'
            )
            SELECT 1 FROM reachable WHERE id = ? LIMIT 1
            """,
            (tenant, to_id, tenant, from_id),
        ).fetchone()
        return row is not None

    def _retire_memory(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_id: str,
        status: MemoryStatus,
        reason: str,
        actor: str,
        now: datetime,
        superseded_by: str | None = None,
    ) -> Memory | None:
        row = self._fetch_memory_row(conn, tenant, memory_id)
        if row is None:
            return None
        current = self._memory_from_row(row)
        if current.status is not MemoryStatus.ACTIVE:
            return None
        retired = current.model_copy(
            update={
                "status": status,
                "version": current.version + 1,
                "updated_at": now,
                "invalidated_at": now,
                "invalidation_reason": reason,
                "superseded_by": superseded_by,
            }
        )
        conn.execute(
            """
            UPDATE memories
            SET status = ?, version = ?, updated_at = ?, invalidated_at = ?,
                invalidation_reason = ?, superseded_by = ?
            WHERE tenant_id = ? AND id = ?
            """,
            (
                retired.status.value,
                retired.version,
                to_db_timestamp(retired.updated_at),
                to_db_timestamp(now),
                reason,
                superseded_by,
                tenant,
                memory_id,
            ),
        )
        self._insert_version(conn, retired, actor=actor, reason=reason, created_at=now)
        return retired

    def _apply_supersession(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        winner_id: str,
        loser_id: str,
        reason: str,
        actor: str,
        now: datetime,
        cascade: bool,
    ) -> tuple[Memory, list[str]]:
        conn.execute(
            """
            INSERT OR IGNORE INTO memory_links
                (tenant_id, from_id, to_id, relation, created_by, created_at)
            VALUES (?, ?, ?, 'supersedes', ?, ?)
            """,
            (tenant, winner_id, loser_id, actor, to_db_timestamp(now)),
        )
        retired = self._retire_memory(
            conn,
            tenant=tenant,
            memory_id=loser_id,
            status=MemoryStatus.SUPERSEDED,
            reason=reason,
            actor=actor,
            now=now,
            superseded_by=winner_id,
        )
        if retired is None:
            raise ConflictError("the losing memory changed during supersession")
        invalidated = self._cascade_invalidate(
            conn,
            tenant=tenant,
            source_id=loser_id,
            reason=f"superseded by {winner_id}",
            actor=actor,
            now=now,
            include_source=False,
            cascade=cascade,
        )
        return retired, invalidated

    def _delete_derived_summaries(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_id: str,
        actor: str,
        now: datetime,
    ) -> list[str]:
        """Hard-delete summaries that copied a memory that is being forgotten.

        A summary stores verbatim evidence quotes. Invalidating it would leave
        the source text on disk and still visible through ``explain`` or an
        inactive recall, so deletion takes the derived copy with it. The loop
        covers a chain of summaries, which the generator does not create but a
        direct caller can.
        """
        deleted: list[str] = []
        pending = [memory_id]
        seen = {memory_id}
        while pending:
            current = pending.pop()
            rows = conn.execute(
                """
                SELECT DISTINCT m.id, m.content
                FROM memories AS m
                JOIN memory_links AS l
                  ON l.tenant_id = m.tenant_id AND l.from_id = m.id
                WHERE l.tenant_id = ? AND l.to_id = ? AND l.relation = 'depends_on'
                  AND json_extract(m.metadata, '$.derived') = 'summary'
                """,
                (tenant, current),
            ).fetchall()
            for row in rows:
                summary_id = str(row["id"])
                if summary_id in seen:
                    continue
                seen.add(summary_id)
                self._cascade_invalidate(
                    conn,
                    tenant=tenant,
                    source_id=summary_id,
                    reason=f"derived summary of {current} was deleted",
                    actor=actor,
                    now=now,
                )
                self._audit(
                    conn,
                    tenant=tenant,
                    action="memory.forgotten",
                    memory_id=summary_id,
                    actor=actor,
                    detail={
                        "reason": "derived summary of a forgotten memory",
                        "content_sha256": content_sha256(str(row["content"])),
                        "derived_from": current,
                    },
                    created_at=now,
                )
                conn.execute(
                    "DELETE FROM memories WHERE tenant_id = ? AND id = ?",
                    (tenant, summary_id),
                )
                deleted.append(summary_id)
                pending.append(summary_id)
        return deleted

    def _cascade_invalidate(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        source_id: str,
        reason: str,
        actor: str,
        now: datetime,
        include_source: bool = False,
        cascade: bool = True,
    ) -> list[str]:
        targets = self._transitive_dependents(conn, tenant, source_id) if cascade else set()
        if include_source:
            targets.add(source_id)
        dying, retained = self._surviving_dependents(
            conn,
            tenant=tenant,
            source_id=source_id,
            candidates=targets,
        )
        for memory_id, supporting_ids in retained.items():
            self._audit(
                conn,
                tenant=tenant,
                action="dependency.retained",
                memory_id=memory_id,
                actor=actor,
                detail={
                    "source_id": source_id,
                    "supporting_ids": list(supporting_ids),
                    "reason": reason,
                },
                created_at=now,
            )
        invalidated: list[str] = []
        for memory_id in sorted(dying):
            retired = self._retire_memory(
                conn,
                tenant=tenant,
                memory_id=memory_id,
                status=MemoryStatus.INVALIDATED,
                reason=reason,
                actor=actor,
                now=now,
            )
            if retired is not None:
                invalidated.append(memory_id)
        return invalidated

    def _surviving_dependents(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        source_id: str,
        candidates: set[str],
    ) -> tuple[set[str], dict[str, tuple[str, ...]]]:
        """Work out which dependents keep an independent justification.

        Start with every candidate dead and remove the ones that have an active
        parent or supporter outside the dead set. Removing a survivor can make a
        child survivable too, so repeat until the set stops changing. The source
        itself never survives; it is the thing being retired or deleted.
        """
        dying = set(candidates)
        dead = {source_id, *dying}
        retained: dict[str, tuple[str, ...]] = {}
        changed = True
        while changed:
            changed = False
            for memory_id in sorted(dying):
                if memory_id == source_id:
                    continue
                support = self._alternative_support(conn, tenant, memory_id, dead)
                if not support:
                    continue
                dying.discard(memory_id)
                dead.discard(memory_id)
                retained[memory_id] = tuple(support)
                changed = True
        return dying, retained

    def _alternative_support(
        self,
        conn: sqlite3.Connection,
        tenant: str,
        memory_id: str,
        dead: set[str],
    ) -> list[str]:
        rows = conn.execute(
            """
            SELECT l.to_id AS supporter
            FROM memory_links AS l
            JOIN memories AS parent
              ON parent.tenant_id = l.tenant_id AND parent.id = l.to_id
            WHERE l.tenant_id = ? AND l.from_id = ? AND l.relation = 'depends_on'
              AND parent.status = 'active'
              AND l.to_id NOT IN (SELECT value FROM json_each(?))
            UNION
            SELECT l.from_id AS supporter
            FROM memory_links AS l
            JOIN memories AS source
              ON source.tenant_id = l.tenant_id AND source.id = l.from_id
            WHERE l.tenant_id = ? AND l.to_id = ? AND l.relation = 'supports'
              AND source.status = 'active'
              AND l.from_id NOT IN (SELECT value FROM json_each(?))
            ORDER BY supporter ASC
            """,
            (
                tenant,
                memory_id,
                canonical_json(sorted(dead)),
                tenant,
                memory_id,
                canonical_json(sorted(dead)),
            ),
        ).fetchall()
        return [str(row["supporter"]) for row in rows]

    def reassess_dependents(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        actor: str = "api",
        cascade: bool = True,
    ) -> DependencyReassessment:
        """Retire dependents that lost every justification, keep the rest.

        This is the repair operation for a graph that was changed with
        ``cascade=False``, or for a source that was retired before alternative
        support was considered. Retained memories are audited, not rewritten.
        """
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        actor = self._actor(actor)
        if not isinstance(cascade, bool):
            raise InvalidInputError("cascade must be a boolean")
        now = utc_now()
        with self._db.write() as conn:
            if self._fetch_memory_row(conn, tenant, memory_id) is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            candidates = self._transitive_dependents(conn, tenant, memory_id) if cascade else set()
            dying, retained = self._surviving_dependents(
                conn,
                tenant=tenant,
                source_id=memory_id,
                candidates=candidates,
            )
            retired: list[str] = []
            for dependent_id in sorted(dying - {memory_id}):
                row = conn.execute(
                    "SELECT status FROM memories WHERE tenant_id = ? AND id = ?",
                    (tenant, dependent_id),
                ).fetchone()
                if row is None or str(row["status"]) != MemoryStatus.ACTIVE.value:
                    continue
                retired_memory = self._retire_memory(
                    conn,
                    tenant=tenant,
                    memory_id=dependent_id,
                    status=MemoryStatus.INVALIDATED,
                    reason=f"dependency {memory_id} has no surviving support",
                    actor=actor,
                    now=now,
                )
                if retired_memory is not None:
                    retired.append(dependent_id)
            self._audit(
                conn,
                tenant=tenant,
                action="dependency.reassessed",
                memory_id=memory_id,
                actor=actor,
                detail={
                    "retained": sorted(retained),
                    "retired": retired,
                    "retained_by": {key: list(value) for key, value in retained.items()},
                },
                created_at=now,
            )
        return DependencyReassessment(
            tenant_id=tenant,
            memory_id=memory_id,
            retained=tuple(sorted(retained)),
            retired=tuple(retired),
            retained_by={key: tuple(value) for key, value in retained.items()},
        )

    def _memory_from_row(self, row: sqlite3.Row) -> Memory:
        return Memory(
            tenant_id=str(row["tenant_id"]),
            id=str(row["id"]),
            kind=MemoryKind(str(row["kind"])),
            content=str(row["content"]),
            status=MemoryStatus(str(row["status"])),
            tags=tuple(cast(list[str], json.loads(str(row["tags"])))),
            metadata=cast(dict[str, Any], json.loads(str(row["metadata"]))),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            version=int(row["version"]),
            occurred_at=from_db_timestamp(str(row["occurred_at"])),
            valid_from=from_db_timestamp(str(row["valid_from"])),
            valid_to=self._optional_timestamp(row["valid_to"]),
            created_at=from_db_timestamp(str(row["created_at"])),
            updated_at=from_db_timestamp(str(row["updated_at"])),
            expires_at=self._optional_timestamp(row["expires_at"]),
            invalidated_at=self._optional_timestamp(row["invalidated_at"]),
            invalidation_reason=cast(str | None, row["invalidation_reason"]),
            superseded_by=cast(str | None, row["superseded_by"]),
            last_accessed_at=self._optional_timestamp(row["last_accessed_at"]),
            access_count=int(row["access_count"]),
            idempotency_key=cast(str | None, row["idempotency_key"]),
        )

    def _evidence_from_row(self, row: sqlite3.Row) -> Evidence:
        return Evidence(
            tenant_id=str(row["tenant_id"]),
            id=str(row["id"]),
            memory_id=str(row["memory_id"]),
            kind=EvidenceKind(str(row["kind"])),
            source_id=str(row["source_id"]),
            quote=str(row["quote"]),
            observed_at=from_db_timestamp(str(row["observed_at"])),
            metadata=cast(dict[str, Any], json.loads(str(row["metadata"]))),
            created_at=from_db_timestamp(str(row["created_at"])),
            trust=cast(TrustLevel, str(row["trust"])),
        )

    def _version_from_row(self, row: sqlite3.Row) -> MemoryVersion:
        return MemoryVersion(
            tenant_id=str(row["tenant_id"]),
            memory_id=str(row["memory_id"]),
            version=int(row["version"]),
            kind=MemoryKind(str(row["kind"])),
            content=str(row["content"]),
            tags=tuple(cast(list[str], json.loads(str(row["tags"])))),
            metadata=cast(dict[str, Any], json.loads(str(row["metadata"]))),
            status=MemoryStatus(str(row["status"])),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            occurred_at=from_db_timestamp(str(row["occurred_at"])),
            expires_at=self._optional_timestamp(row["expires_at"]),
            valid_from=from_db_timestamp(str(row["valid_from"])),
            valid_to=self._optional_timestamp(row["valid_to"]),
            superseded_by=cast(str | None, row["superseded_by"]),
            actor=str(row["actor"]),
            reason=str(row["reason"]),
            created_at=from_db_timestamp(str(row["created_at"])),
        )

    def _audit_from_row(self, row: sqlite3.Row) -> AuditEvent:
        return AuditEvent(
            id=str(row["id"]),
            tenant_id=str(row["tenant_id"]),
            action=str(row["action"]),
            memory_id=cast(str | None, row["memory_id"]),
            actor=str(row["actor"]),
            detail=cast(dict[str, Any], json.loads(str(row["detail"]))),
            created_at=from_db_timestamp(str(row["created_at"])),
        )

    @staticmethod
    def _optional_timestamp(value: Any) -> datetime | None:
        return None if value is None else from_db_timestamp(str(value))

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    @staticmethod
    def _tenant(value: str) -> str:
        try:
            return validate_tenant_id(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _memory_id(value: str) -> str:
        try:
            return validate_memory_id(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _content(value: str) -> str:
        try:
            return normalize_content(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _tags(values: Iterable[str]) -> tuple[str, ...]:
        try:
            return normalize_tags(values)
        except (TypeError, ValueError) as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _metadata(value: dict[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise InvalidInputError("metadata must be a dictionary")
        try:
            return normalize_metadata(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _actor(value: str) -> str:
        try:
            return validate_actor(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _reason(value: str) -> str:
        try:
            return validate_reason(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _idempotency_key(value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return validate_idempotency_key(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _source(value: Source) -> Source:
        if not isinstance(value, Source):
            raise InvalidInputError("source must be an engram.Source")
        return value

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extractor_config(value: ExtractionProvider) -> tuple[str, str]:
        try:
            name = validate_provider_id(value.name)
            model = validate_model_id(value.model)
        except (AttributeError, TypeError, ValueError) as exc:
            raise InvalidInputError(f"invalid extraction provider: {exc}") from exc
        if not callable(getattr(value, "extract", None)):
            raise InvalidInputError("extraction provider must define extract(request)")
        return name, model

    def _extraction_identity(self) -> tuple[ExtractionProvider, str, str]:
        if (
            self._extractor is None
            or self._extraction_provider is None
            or self._extraction_model is None
        ):
            raise InvalidStateError("no extraction provider is configured")
        return self._extractor, self._extraction_provider, self._extraction_model

    def _extract_chunks(
        self,
        *,
        tenant: str,
        text: str,
        kind: EvidenceKind,
        source_id: str,
        max_candidates: int,
    ) -> list[_ChunkExtraction]:
        extractor, _, _ = self._extraction_identity()
        try:
            chunks = chunk_text(text, max_chunks=MAX_CHUNKS)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
        results: list[_ChunkExtraction] = []
        for chunk in chunks:
            chunk_source = self._chunk_source_id(source_id, chunk.index)
            request = ExtractionRequest(
                tenant_id=tenant,
                source_kind=kind,
                source_id=chunk_source,
                text=chunk.text,
                chunk_index=chunk.index,
                chunk_count=len(chunks),
                max_candidates=max_candidates,
            )
            try:
                raw = extractor.extract(request)
                accepted, rejections = validate_candidates(
                    raw,
                    source_text=chunk.text,
                    max_candidates=max_candidates,
                )
            except Exception as exc:  # provider boundary: record, do not guess
                results.append(
                    _ChunkExtraction(
                        chunk=chunk,
                        source_id=chunk_source,
                        accepted=(),
                        rejections=(),
                        error=(
                            f"chunk {chunk.index}: {type(exc).__name__}: {self._safe_error(exc)}"
                        ),
                    )
                )
                continue
            results.append(
                _ChunkExtraction(
                    chunk=chunk,
                    source_id=chunk_source,
                    accepted=accepted,
                    rejections=rejections,
                    error=None,
                )
            )
        return results

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        message = " ".join(str(exc).split())
        return message[:300] or "no message"

    @staticmethod
    def _evidence_kind(value: EvidenceKind | str) -> EvidenceKind:
        try:
            return EvidenceKind(value)
        except ValueError as exc:
            raise InvalidInputError(f"unknown evidence kind: {value!r}") from exc

    @staticmethod
    def _source_id(value: str) -> str:
        try:
            return validate_source_id(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _ingest_text(value: str) -> str:
        try:
            return normalize_source_text(value)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

    @staticmethod
    def _candidate_limit(value: int) -> int:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 1 <= value <= MAX_EXTRACTION_CANDIDATES
        ):
            raise InvalidInputError(
                f"max_candidates must be an integer between 1 and {MAX_EXTRACTION_CANDIDATES}"
            )
        return value

    @staticmethod
    def _trust(value: TrustLevel | None) -> TrustLevel | None:
        if value is None:
            return None
        if value not in TRUST_LEVELS:
            raise InvalidInputError("trust must be one of user, tool, web, document or unknown")
        return value

    @staticmethod
    def _chunk_source_id(source_id: str, index: int) -> str:
        suffix = f"#chunk-{index}"
        if len(source_id) + len(suffix) <= 512:
            return source_id + suffix
        return f"{source_id[:480]}#{content_sha256(source_id)[:16]}-{index}"

    @staticmethod
    def _ingest_key(source_id: str, index: int, digest: str) -> str:
        # Derived from the source and content, so a replay of the same document
        # hits the existing memory instead of creating a second copy.
        return f"ingest:{content_sha256(source_id)[:16]}:{index}:{digest[:16]}"

    def _existing_active_memories(self, tenant: str, hashes: Sequence[str]) -> dict[str, str]:
        unique = sorted(set(hashes))
        if not unique:
            return {}
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT content_sha256, id FROM memories
                WHERE tenant_id = ? AND status = 'active'
                  AND content_sha256 IN (SELECT value FROM json_each(?))
                ORDER BY created_at ASC, id ASC
                """,
                (tenant, canonical_json(unique)),
            ).fetchall()
        found: dict[str, str] = {}
        for row in rows:
            found.setdefault(str(row["content_sha256"]), str(row["id"]))
        return found

    @staticmethod
    def _ingestion_metadata(
        result: _ChunkExtraction,
        candidate: ExtractedCandidate,
        provider: str,
        model: str,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            **candidate.metadata,
            "extractor": provider,
            "extractor_model": model,
            "chunk_index": result.chunk.index,
            "chunk_start": result.chunk.start,
            "chunk_end": result.chunk.end,
        }
        span = locate_quote(candidate.quote, result.chunk.text)
        if span is not None:
            metadata["span_start"], metadata["span_end"] = span
        return metadata

    @staticmethod
    def _ingestion_source(
        kind: EvidenceKind,
        result: _ChunkExtraction,
        candidate: ExtractedCandidate,
        trust: TrustLevel | None,
        metadata: dict[str, Any],
    ) -> Source:
        return Source(
            kind=kind,
            id=result.source_id,
            quote=candidate.quote,
            trust=trust,
            metadata={
                "chunk_index": result.chunk.index,
                "span_start": metadata.get("span_start"),
                "span_end": metadata.get("span_end"),
            },
        )

    def _candidate_writes(
        self,
        results: Sequence[_ChunkExtraction],
        *,
        kind: EvidenceKind,
        trust: TrustLevel | None,
        provider: str,
        model: str,
        source_id: str,
    ) -> list[_CandidateWrite]:
        writes: list[_CandidateWrite] = []
        for result in results:
            for candidate in result.accepted:
                digest = content_sha256(candidate.content)
                metadata = self._ingestion_metadata(result, candidate, provider, model)
                writes.append(
                    _CandidateWrite(
                        result=result,
                        candidate=candidate,
                        digest=digest,
                        metadata=metadata,
                        source=self._ingestion_source(kind, result, candidate, trust, metadata),
                        idempotency_key=self._ingest_key(source_id, result.chunk.index, digest),
                    )
                )
        return writes

    def _build_memory(
        self,
        *,
        tenant: str,
        text: str,
        source: Source,
        kind: MemoryKind,
        tags: tuple[str, ...],
        metadata: dict[str, Any],
        importance: float,
        confidence: float,
        occurred_at: datetime,
        valid_from: datetime,
        valid_to: datetime | None,
        expires_at: datetime | None,
        idempotency_key: str | None,
        now: datetime,
    ) -> Memory:
        return Memory(
            tenant_id=tenant,
            id=new_id("mem"),
            kind=kind,
            content=text,
            status=MemoryStatus.ACTIVE,
            tags=tags,
            metadata=metadata,
            importance=importance,
            confidence=confidence,
            version=1,
            occurred_at=occurred_at,
            valid_from=valid_from,
            valid_to=valid_to,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
            access_count=0,
            idempotency_key=idempotency_key,
        )

    def _insert_memory_row(
        self,
        conn: sqlite3.Connection,
        *,
        memory: Memory,
        source: Source,
        actor: str,
        now: datetime,
        digest: str,
        vector: Sequence[float] | None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO memories (
                tenant_id, id, kind, content, content_sha256, tags, tags_text,
                metadata, status, importance, confidence, version, occurred_at,
                valid_from, valid_to, created_at, updated_at, expires_at,
                invalidated_at, invalidation_reason, superseded_by,
                last_accessed_at, access_count, idempotency_key
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                memory.tenant_id,
                memory.id,
                memory.kind.value,
                memory.content,
                content_sha256(memory.content),
                canonical_json(list(memory.tags)),
                " ".join(memory.tags),
                canonical_json(memory.metadata),
                memory.status.value,
                memory.importance,
                memory.confidence,
                memory.version,
                to_db_timestamp(memory.occurred_at),
                to_db_timestamp(memory.valid_from),
                to_db_timestamp(memory.valid_to) if memory.valid_to else None,
                to_db_timestamp(memory.created_at),
                to_db_timestamp(memory.updated_at),
                to_db_timestamp(memory.expires_at) if memory.expires_at else None,
                None,
                None,
                None,
                None,
                0,
                memory.idempotency_key,
            ),
        )
        self._insert_evidence(conn, memory, source, now)
        self._insert_version(conn, memory, actor=actor, reason="created", created_at=now)
        self._audit(
            conn,
            tenant=memory.tenant_id,
            action="memory.created",
            memory_id=memory.id,
            actor=actor,
            detail={
                "kind": memory.kind.value,
                "content_sha256": content_sha256(memory.content),
                "source_id": source.id,
            },
            created_at=now,
        )
        if vector is not None:
            self._store_embedding(
                conn,
                tenant=memory.tenant_id,
                memory_id=memory.id,
                content_hash=digest,
                vector=vector,
                now=now,
            )

    def _attach_evidence_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        memory_id: str,
        source: Source,
        actor: str,
        now: datetime,
    ) -> bool:
        inserted = self._insert_evidence_row(
            conn,
            tenant=tenant,
            memory_id=memory_id,
            source=source,
            now=now,
        )
        if inserted is None:
            return False
        self._audit(
            conn,
            tenant=tenant,
            action="evidence.attached",
            memory_id=memory_id,
            actor=actor,
            detail={
                "source_id": source.id,
                "kind": source.kind.value,
                "trust": source.effective_trust,
                "quote_sha256": content_sha256(source.quote),
            },
            created_at=now,
        )
        return True

    def _persist_candidate(
        self,
        *,
        tenant: str,
        write: _CandidateWrite,
        vector: Sequence[float] | None,
        actor: str,
    ) -> tuple[str, bool, bool]:
        now = utc_now()
        with self._db.write() as conn:
            return self._persist_candidate_in_conn(
                conn,
                tenant=tenant,
                write=write,
                vector=vector,
                actor=actor,
                now=now,
            )

    def _persist_candidate_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        write: _CandidateWrite,
        vector: Sequence[float] | None,
        actor: str,
        now: datetime,
    ) -> tuple[str, bool, bool]:
        """Store a candidate or attach its evidence to an existing memory.

        Returns ``(memory_id, stored, evidence_added)``. The duplicate check runs
        inside the write transaction, so two concurrent ingestions of the same
        content cannot both insert a row.
        """
        duplicate = conn.execute(
            """
            SELECT id FROM memories
            WHERE tenant_id = ? AND status = 'active' AND content_sha256 = ?
            ORDER BY created_at ASC, id ASC
            LIMIT 1
            """,
            (tenant, write.digest),
        ).fetchone()
        if duplicate is not None:
            memory_id = str(duplicate["id"])
            added = self._attach_evidence_in_conn(
                conn,
                tenant=tenant,
                memory_id=memory_id,
                source=write.source,
                actor=actor,
                now=now,
            )
            return memory_id, False, added

        existing_key = conn.execute(
            "SELECT id, content_sha256 FROM memories WHERE tenant_id = ? AND idempotency_key = ?",
            (tenant, write.idempotency_key),
        ).fetchone()
        if existing_key is not None:
            if str(existing_key["content_sha256"]) != write.digest:
                raise IdempotencyConflictError(
                    f"idempotency key {write.idempotency_key!r} was used for different content"
                )
            return str(existing_key["id"]), False, False

        memory = self._build_memory(
            tenant=tenant,
            text=write.candidate.content,
            source=write.source,
            kind=write.candidate.kind,
            tags=write.candidate.tags,
            metadata=write.metadata,
            importance=0.5,
            confidence=write.candidate.confidence,
            occurred_at=write.source.observed_at.astimezone(UTC),
            valid_from=write.source.observed_at.astimezone(UTC),
            valid_to=None,
            expires_at=None,
            idempotency_key=write.idempotency_key,
            now=now,
        )
        self._insert_memory_row(
            conn,
            memory=memory,
            source=write.source,
            actor=actor,
            now=now,
            digest=write.digest,
            vector=vector,
        )
        return memory.id, True, False

    @staticmethod
    def _embedder_config(value: EmbeddingProvider) -> tuple[str, str, str, int]:
        try:
            model = validate_model_id(value.model)
            provider = validate_provider_id(getattr(value, "provider", model))
            revision = validate_embedding_revision(getattr(value, "revision", "1"))
            dimensions = validate_dimensions(value.dimensions)
        except (AttributeError, TypeError, ValueError) as exc:
            raise InvalidInputError(f"invalid embedding provider: {exc}") from exc
        if not callable(getattr(value, "embed", None)):
            raise InvalidInputError("embedding provider must define embed(texts)")
        return model, provider, revision, dimensions

    @staticmethod
    def _probability(value: float, name: str) -> float:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise InvalidInputError(f"{name} must be a number between 0 and 1")
        return float(value)

    @staticmethod
    def _similarity(value: float) -> float:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not -1.0 <= float(value) <= 1.0
        ):
            raise InvalidInputError("min_similarity must be a number between -1 and 1")
        return float(value)

    @staticmethod
    def _relevance_policy(value: RelevancePolicy | None) -> RelevancePolicy | None:
        if value is None:
            return None
        if not isinstance(value, RelevancePolicy):
            raise InvalidInputError("relevance must be a RelevancePolicy or None")
        return value

    @staticmethod
    def _aware(value: datetime, name: str) -> datetime:
        if not isinstance(value, datetime):
            raise InvalidInputError(f"{name} must be a datetime")
        if value.tzinfo is None or value.utcoffset() is None:
            raise InvalidInputError(f"{name} must include a timezone")
        return value.astimezone(UTC)

    @staticmethod
    def _validate_validity(starts: datetime, ends: datetime | None) -> None:
        if ends is not None and ends <= starts:
            raise InvalidInputError("valid_to must be after valid_from")

    @staticmethod
    def _kind(value: MemoryKind | str) -> MemoryKind:
        try:
            return MemoryKind(value)
        except ValueError as exc:
            raise InvalidInputError(f"unknown memory kind: {value!r}") from exc

    @staticmethod
    def _kind_filter(
        values: Iterable[MemoryKind | str] | None,
    ) -> tuple[MemoryKind, ...] | None:
        if values is None:
            return None
        if isinstance(values, (str, MemoryKind)):
            raise InvalidInputError("kinds must be an iterable of memory kinds")
        return tuple(Engram._kind(value) for value in values)

    @staticmethod
    def _limit(value: int, *, maximum: int = MAX_RECALL_LIMIT) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
            raise InvalidInputError(f"limit must be an integer between 1 and {maximum}")
        return value
