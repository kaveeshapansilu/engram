"""Engram: local-first memory for AI agents."""

from engram.engine import Engram
from engram.errors import (
    ConflictError,
    CycleError,
    EngramError,
    IdempotencyConflictError,
    InvalidInputError,
    InvalidQueryError,
    InvalidStateError,
    NotFoundError,
    StorageError,
)
from engram.models import (
    AuditEvent,
    Contradiction,
    Evidence,
    EvidenceKind,
    LinkRelation,
    Memory,
    MemoryKind,
    MemoryLink,
    MemoryPatch,
    MemoryStats,
    MemoryStatus,
    MemoryVersion,
    RecallResult,
    Resolution,
    Source,
)

__version__ = "0.1.0"

__all__ = [
    "AuditEvent",
    "ConflictError",
    "Contradiction",
    "CycleError",
    "Engram",
    "EngramError",
    "Evidence",
    "EvidenceKind",
    "IdempotencyConflictError",
    "InvalidInputError",
    "InvalidQueryError",
    "InvalidStateError",
    "LinkRelation",
    "Memory",
    "MemoryKind",
    "MemoryLink",
    "MemoryPatch",
    "MemoryStats",
    "MemoryStatus",
    "MemoryVersion",
    "NotFoundError",
    "RecallResult",
    "Resolution",
    "Source",
    "StorageError",
]
