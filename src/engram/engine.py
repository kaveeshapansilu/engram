"""The public Engram engine.

Everything a caller can do goes through this class. SQL lives here on purpose:
the schema is small enough that splitting it into repositories would add seams
without making the invariants easier to see.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from engram.db import Database
from engram.errors import (
    ConflictError,
    CycleError,
    IdempotencyConflictError,
    InvalidInputError,
    InvalidStateError,
    NotFoundError,
)
from engram.models import (
    AuditEvent,
    Contradiction,
    Evidence,
    EvidenceKind,
    LinkRelation,
    Memory,
    MemoryKind,
    MemoryPatch,
    MemoryStats,
    MemoryStatus,
    MemoryVersion,
    RecallResult,
    Resolution,
    Source,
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
    validate_idempotency_key,
    validate_memory_id,
    validate_reason,
    validate_tenant_id,
)
from engram.retrieval import (
    QueryMode,
    build_match_query,
    extract_terms,
    query_terms,
    relevance_score,
    term_matches,
)

DEFAULT_RECALL_LIMIT = 10
MAX_RECALL_LIMIT = 100
MAX_FETCH_MULTIPLIER = 4
MAX_FETCH_ROWS = 400


class Engram:
    """A local-first memory store with tenant isolation and evidence-backed provenance.

    Pass a file path for a persistent database, or ``":memory:"`` for tests and
    short-lived processes.
    """

    def __init__(self, path: str | Path = "engram.db", *, busy_timeout_ms: int = 5_000) -> None:
        self._db = Database(path, busy_timeout_ms=busy_timeout_ms)

    @property
    def path(self) -> str:
        return self._db.path

    @property
    def schema_version(self) -> int:
        return self._db.schema_version()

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
        expires_at: datetime | None = None,
        idempotency_key: str | None = None,
        actor: str = "api",
    ) -> Memory:
        """Store one memory with at least one piece of evidence.

        Reusing an ``idempotency_key`` with the same content returns the original
        memory. Reusing it with different content raises ``IdempotencyConflictError``.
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
        expiry = self._aware(expires_at, "expires_at") if expires_at else None
        key = self._idempotency_key(idempotency_key)

        now = utc_now()
        memory = Memory(
            tenant_id=tenant,
            id=new_id("mem"),
            kind=memory_kind,
            content=text,
            status=MemoryStatus.ACTIVE,
            tags=tag_tuple,
            metadata=meta,
            importance=importance,
            confidence=confidence,
            version=1,
            occurred_at=occurrence,
            created_at=now,
            updated_at=now,
            expires_at=expiry,
            access_count=0,
            idempotency_key=key,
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

            conn.execute(
                """
                INSERT INTO memories (
                    tenant_id, id, kind, content, content_sha256, tags, tags_text,
                    metadata, status, importance, confidence, version, occurred_at,
                    created_at, updated_at, expires_at, invalidated_at,
                    invalidation_reason, last_accessed_at, access_count, idempotency_key
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
                    to_db_timestamp(memory.created_at),
                    to_db_timestamp(memory.updated_at),
                    to_db_timestamp(memory.expires_at) if memory.expires_at else None,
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
                tenant=tenant,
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

        now = utc_now()
        with self._db.write() as conn:
            row = self._fetch_memory_row(conn, tenant, memory_id)
            if row is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            current = self._memory_from_row(row)
            if current.status is not MemoryStatus.ACTIVE:
                raise InvalidStateError(
                    f"memory {memory_id!r} is {current.status.value} and cannot be revised"
                )
            if expected_version is not None and current.version != expected_version:
                raise ConflictError(f"expected version {expected_version}, found {current.version}")

            fields = patch.model_fields_set
            new_content = current.content
            if "content" in fields:
                if patch.content is None:
                    raise InvalidInputError("content cannot be None")
                new_content = self._content(patch.content)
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

            revised = current.model_copy(
                update={
                    "content": new_content,
                    "kind": new_kind,
                    "tags": new_tags,
                    "metadata": new_metadata,
                    "importance": new_importance,
                    "confidence": new_confidence,
                    "expires_at": new_expiry,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            conn.execute(
                """
                UPDATE memories
                SET kind = ?, content = ?, content_sha256 = ?, tags = ?, tags_text = ?,
                    metadata = ?, importance = ?, confidence = ?, version = ?,
                    updated_at = ?, expires_at = ?
                WHERE tenant_id = ? AND id = ?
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
                    tenant,
                    memory_id,
                ),
            )
            if source is not None:
                self._insert_evidence(conn, revised, source, now)
            self._insert_version(conn, revised, actor=actor, reason=reason, created_at=now)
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
                },
                created_at=now,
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
            elif self._would_cycle(conn, tenant, from_id, to_id):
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

            retired = self._retire_memory(
                conn,
                tenant=tenant,
                memory_id=loser_id,
                status=MemoryStatus.SUPERSEDED,
                reason=reason,
                actor=actor,
                now=now,
            )
            if retired is None:
                raise ConflictError("the losing memory changed during resolution")
            invalidated = self._cascade_invalidate(
                conn,
                tenant=tenant,
                source_id=loser_id,
                reason=f"contradiction resolved in favor of {winner_id}",
                actor=actor,
                now=now,
                include_source=False,
                cascade=cascade,
            )
            retired_row = self._fetch_memory_row(conn, tenant, loser_id)
            if retired_row is None:
                raise ConflictError("the losing memory disappeared during resolution")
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
                loser=self._memory_from_row(retired_row),
                invalidated_ids=(loser_id, *invalidated),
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

    def recall(
        self,
        tenant_id: str,
        query: str,
        *,
        limit: int = DEFAULT_RECALL_LIMIT,
        kinds: Iterable[MemoryKind | str] | None = None,
        tags: Iterable[str] = (),
        mode: QueryMode = "any",
        include_inactive: bool = False,
        include_expired: bool = False,
        since: datetime | None = None,
        until: datetime | None = None,
        track_access: bool = True,
    ) -> list[RecallResult]:
        """Search active memories using SQLite FTS5, then apply small recency and
        importance boosts.

        ``mode="all"`` requires every query term. ``mode="any"`` is the default.
        """
        tenant = self._tenant(tenant_id)
        terms = query_terms(query)
        if mode not in ("any", "all"):
            raise InvalidInputError("mode must be 'any' or 'all'")
        limit = self._limit(limit)
        kind_values = self._kind_filter(kinds)
        tag_values = self._tags(tags)
        if not isinstance(include_inactive, bool):
            raise InvalidInputError("include_inactive must be a boolean")
        if not isinstance(include_expired, bool):
            raise InvalidInputError("include_expired must be a boolean")
        if not isinstance(track_access, bool):
            raise InvalidInputError("track_access must be a boolean")
        since_dt = self._aware(since, "since") if since else None
        until_dt = self._aware(until, "until") if until else None
        if since_dt is not None and until_dt is not None and since_dt > until_dt:
            raise InvalidInputError("since must not be after until")

        now = utc_now()
        match = build_match_query(terms, mode=mode)
        fetch_limit = min(limit * MAX_FETCH_MULTIPLIER, MAX_FETCH_ROWS)

        with self._db.read() as conn:
            rows, evidence = self._collect_recall(
                conn,
                tenant=tenant,
                match=match,
                fetch_limit=fetch_limit,
                kinds=kind_values,
                tags=tag_values,
                include_inactive=include_inactive,
                include_expired=include_expired,
                since=since_dt,
                until=until_dt,
                now=now,
            )

        candidates: list[tuple[Memory, float, tuple[str, ...]]] = []
        for row in rows:
            memory = self._memory_from_row(row)
            content_terms = set(extract_terms(memory.content, limit=10_000))
            tag_terms = set(extract_terms(" ".join(memory.tags)))
            matched = tuple(
                term
                for term in terms
                if any(term_matches(term, candidate) for candidate in content_terms | tag_terms)
            )
            candidates.append(
                (
                    memory,
                    relevance_score(
                        float(row["bm25_rank"]),
                        importance=memory.importance,
                        occurred_at=memory.occurred_at,
                        now=now,
                    ),
                    matched,
                )
            )
        candidates.sort(key=lambda item: item[1], reverse=True)
        candidates = candidates[:limit]

        if track_access and candidates:
            with self._db.write() as conn:
                conn.executemany(
                    """
                    UPDATE memories
                    SET access_count = access_count + 1, last_accessed_at = ?
                    WHERE tenant_id = ? AND id = ?
                    """,
                    [(to_db_timestamp(now), tenant, memory.id) for memory, _, _ in candidates],
                )
            candidates = [
                (
                    memory.model_copy(
                        update={
                            "access_count": memory.access_count + 1,
                            "last_accessed_at": now,
                        }
                    ),
                    score,
                    matched,
                )
                for memory, score, matched in candidates
            ]

        return [
            RecallResult(
                memory=memory,
                score=score,
                matched_terms=matched,
                evidence=evidence.get(memory.id, ()),
            )
            for memory, score, matched in candidates
        ]

    def evidence(self, tenant_id: str, memory_id: str) -> tuple[Evidence, ...]:
        tenant = self._tenant(tenant_id)
        memory_id = self._memory_id(memory_id)
        with self._db.read() as conn:
            if self._fetch_memory_row(conn, tenant, memory_id) is None:
                raise NotFoundError(f"memory {memory_id!r} does not exist in tenant {tenant!r}")
            return self._evidence_for(conn, tenant, memory_id)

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
        )

    # ------------------------------------------------------------------
    # Internal SQL helpers
    # ------------------------------------------------------------------

    def _collect_recall(
        self,
        conn: sqlite3.Connection,
        *,
        tenant: str,
        match: str,
        fetch_limit: int,
        kinds: tuple[MemoryKind, ...] | None,
        tags: tuple[str, ...],
        include_inactive: bool,
        include_expired: bool,
        since: datetime | None,
        until: datetime | None,
        now: datetime,
    ) -> tuple[list[sqlite3.Row], dict[str, tuple[Evidence, ...]]]:
        where = ["memory_fts MATCH ?", "m.tenant_id = ?"]
        params: list[Any] = [match, tenant]
        if not include_inactive:
            where.append("m.status = 'active'")
        if not include_expired:
            where.append("(m.expires_at IS NULL OR m.expires_at > ?)")
            params.append(to_db_timestamp(now))
        if kinds:
            placeholders = ", ".join("?" for _ in kinds)
            where.append(f"m.kind IN ({placeholders})")
            params.extend(kind.value for kind in kinds)
        for tag in tags:
            where.append(
                "EXISTS (SELECT 1 FROM json_each(m.tags) AS tag_value WHERE tag_value.value = ?)"
            )
            params.append(tag)
        if since is not None:
            where.append("m.occurred_at >= ?")
            params.append(to_db_timestamp(since))
        if until is not None:
            where.append("m.occurred_at <= ?")
            params.append(to_db_timestamp(until))
        params.append(fetch_limit)

        rows = conn.execute(
            f"""
            SELECT m.*, bm25(memory_fts, 1.0, 0.5) AS bm25_rank
            FROM memory_fts
            JOIN memories AS m ON m.rowid = memory_fts.rowid
            WHERE {" AND ".join(where)}
            ORDER BY bm25_rank ASC
            LIMIT ?
            """,  # noqa: S608 - where holds fixed fragments with bound parameters
            params,
        ).fetchall()

        memory_ids = [str(row["id"]) for row in rows]
        evidence = self._evidence_map(conn, tenant, memory_ids)
        return rows, evidence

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
        evidence = Evidence(
            tenant_id=memory.tenant_id,
            id=new_id("ev"),
            memory_id=memory.id,
            kind=source.kind,
            source_id=source.id,
            quote=source.quote,
            observed_at=source.observed_at.astimezone(UTC),
            metadata=source.metadata,
            created_at=now,
        )
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO evidence (
                tenant_id, id, memory_id, kind, source_id, quote, quote_sha256,
                observed_at, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                status, importance, confidence, occurred_at, expires_at, actor,
                reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            }
        )
        conn.execute(
            """
            UPDATE memories
            SET status = ?, version = ?, updated_at = ?, invalidated_at = ?,
                invalidation_reason = ?
            WHERE tenant_id = ? AND id = ?
            """,
            (
                retired.status.value,
                retired.version,
                to_db_timestamp(retired.updated_at),
                to_db_timestamp(now),
                reason,
                tenant,
                memory_id,
            ),
        )
        self._insert_version(conn, retired, actor=actor, reason=reason, created_at=now)
        return retired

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
        invalidated: list[str] = []
        for memory_id in sorted(targets):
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
            created_at=from_db_timestamp(str(row["created_at"])),
            updated_at=from_db_timestamp(str(row["updated_at"])),
            expires_at=self._optional_timestamp(row["expires_at"]),
            invalidated_at=self._optional_timestamp(row["invalidated_at"]),
            invalidation_reason=cast(str | None, row["invalidation_reason"]),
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
    def _aware(value: datetime, name: str) -> datetime:
        if not isinstance(value, datetime):
            raise InvalidInputError(f"{name} must be a datetime")
        if value.tzinfo is None or value.utcoffset() is None:
            raise InvalidInputError(f"{name} must include a timezone")
        return value.astimezone(UTC)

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
