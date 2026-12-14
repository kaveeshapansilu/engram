"""Engram: local-first memory for AI agents."""

from engram.embeddings import (
    CallableEmbeddingProvider,
    EmbeddingProvider,
    HashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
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
    RecallDiagnostics,
    RecallResponse,
    RecallResult,
    Resolution,
    Source,
)
from engram.retrieval import RetrievalStrategy

__version__ = "0.2.0"

__all__ = [
    "AuditEvent",
    "CallableEmbeddingProvider",
    "ConflictError",
    "Contradiction",
    "CycleError",
    "EmbeddingError",
    "EmbeddingProvider",
    "Engram",
    "EngramError",
    "Evidence",
    "EvidenceKind",
    "HashingEmbeddingProvider",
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
    "RecallDiagnostics",
    "RecallResponse",
    "RecallResult",
    "Resolution",
    "RetrievalStrategy",
    "SentenceTransformerEmbeddingProvider",
    "Source",
    "StorageError",
]
