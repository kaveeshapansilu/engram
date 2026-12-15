"""Conservative maintenance policy, proposals and health models.

Maintenance is not a second reasoning engine. It generates deterministic items
from stored rows, stores them as reviewable proposals, and applies them in one
transaction with the same stale-state guard as reasoning proposals. Nothing here
calls a model or runs in the background.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from engram.models import (
    Memory,
    MemoryKind,
    canonical_json,
    normalize_tags,
)

MAX_SUMMARY_CHARS = 2000


class MaintenanceAction(StrEnum):
    EXPIRE = "expire"
    ARCHIVE = "archive"
    FORGET = "forget"
    MERGE = "merge"
    SUMMARIZE = "summarize"


class MaintenanceProposalStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"
    REJECTED = "rejected"
    STALE = "stale"


class RetentionPolicy(BaseModel):
    """What maintenance may do, and what it must leave alone.

    The defaults only clean up memories whose caller supplied an expiry. Age
    based archiving, merges, summaries and hard deletion are opt in. Protection
    is a veto for every action except honouring an explicit ``expires_at``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expiry_grace_days: float = Field(default=0.0, ge=0.0, le=3650.0)
    archive_after_days: float | None = Field(default=None, ge=1.0, le=36500.0)
    forget_after_days: float | None = Field(default=None, ge=0.0, le=36500.0)
    freshness_half_life_days: float = Field(default=30.0, gt=0.0, le=3650.0)
    protect_importance: float = Field(default=0.7, ge=0.0, le=1.0)
    protect_tags: tuple[str, ...] = ()
    protect_kinds: tuple[MemoryKind, ...] = (MemoryKind.PROCEDURAL,)
    allow_hard_delete: bool = False
    allow_merges: bool = False
    allow_summaries: bool = False
    summary_min_memories: int = Field(default=3, ge=2, le=50)
    max_actions: int = Field(default=50, ge=1, le=1000)

    @field_validator("protect_tags")
    @classmethod
    def _validate_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_tags(value)

    @field_validator("protect_kinds")
    @classmethod
    def _validate_kinds(cls, value: tuple[MemoryKind, ...]) -> tuple[MemoryKind, ...]:
        return tuple(MemoryKind(kind) for kind in value)

    def protection(self, memory: Memory) -> tuple[bool, tuple[str, ...]]:
        """Return whether the policy protects this memory, and why."""
        reasons: list[str] = []
        if memory.importance >= self.protect_importance:
            reasons.append("importance")
        if memory.kind in self.protect_kinds:
            reasons.append("kind")
        if set(memory.tags) & set(self.protect_tags):
            reasons.append("tag")
        return bool(reasons), tuple(reasons)

    def freshness(self, memory: Memory, *, now: datetime) -> float:
        """An exponential freshness score from last access, falling back to occurrence.

        This is a policy score, not a probability. A memory that is never
        accessed decays from its occurrence time.
        """
        anchor = memory.last_accessed_at or memory.occurred_at
        age_days = max(0.0, (now - anchor).total_seconds() / 86_400.0)
        return float(0.5 ** (age_days / self.freshness_half_life_days))


class MaintenanceItem(BaseModel):
    """One proposed maintenance action, before it is stored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: MaintenanceAction
    memory_ids: tuple[str, ...]
    reason: str = Field(min_length=1)
    detail: dict[str, Any] = Field(default_factory=dict)


class MaintenanceProposal(BaseModel):
    """A stored, reviewable maintenance item.

    ``base_states`` digests the memories the item was generated from. Applying
    it after one of them moves is refused, the same way a stale reasoning
    proposal is refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    id: str
    action: MaintenanceAction
    status: MaintenanceProposalStatus
    memory_ids: tuple[str, ...]
    reason: str
    idempotency_key: str
    base_states: dict[str, str]
    detail: dict[str, Any] = Field(default_factory=dict)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    applied_at: AwareDatetime | None = None
    rejected_at: AwareDatetime | None = None


class MaintenanceReport(BaseModel):
    """What one maintenance run generated, skipped or applied."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    dry_run: bool
    generated: int
    duplicates: int
    skipped: int
    protected: int
    items: tuple[MaintenanceItem, ...] = ()
    proposals: tuple[MaintenanceProposal, ...] = ()
    applied: tuple[MaintenanceProposal, ...] = ()
    errors: tuple[str, ...] = ()


class MaintenanceApplication(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal: MaintenanceProposal
    invalidated_ids: tuple[str, ...] = ()
    merged_ids: tuple[str, ...] = ()
    created_id: str | None = None


class MemoryAssessment(BaseModel):
    """Importance, freshness and support for one memory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_id: str
    importance: float
    freshness: float
    evidence_count: int
    best_trust: str
    access_count: int
    protected: bool
    protection_reasons: tuple[str, ...] = ()


class MemoryHealth(BaseModel):
    """Cheap diagnostic counts. No score is a truth claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    active: int
    expired_active: int
    stale_dependents: int
    duplicate_groups: int
    protected_active: int
    pending_maintenance: int
    stale_maintenance: int
    unresolved_contradictions: int


def content_key(content: str) -> str:
    """Normalized key for exact duplicate detection across whitespace and case."""
    return " ".join(content.casefold().split())


def maintenance_idempotency_key(
    *,
    tenant_id: str,
    action: MaintenanceAction,
    memory_ids: tuple[str, ...],
    base_states: dict[str, str],
) -> str:
    payload = {
        "tenant_id": tenant_id,
        "action": action.value,
        "memory_ids": list(memory_ids),
        "base_states": base_states,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"maint:{digest}"
