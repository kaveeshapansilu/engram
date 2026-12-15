"""Public exception hierarchy.

Callers should be able to handle every expected failure without knowing that
SQLite is underneath.
"""

from __future__ import annotations


class EngramError(Exception):
    """Base class for errors raised by Engram."""


class InvalidInputError(EngramError, ValueError):
    """The caller supplied something Engram will not store or interpret."""


class InvalidQueryError(InvalidInputError):
    """The recall query cannot be turned into a safe lexical query."""


class EmbeddingError(EngramError):
    """An embedding provider failed or returned an unusable vector."""


class ExtractionError(EngramError):
    """An extraction provider failed or returned unusable output."""


class ReasoningError(EngramError):
    """A reasoning provider failed or returned a decision that cannot be trusted."""


class NotFoundError(EngramError):
    """The requested memory does not exist in this tenant."""


class ConflictError(EngramError):
    """The operation conflicts with the current stored state."""


class IdempotencyConflictError(ConflictError):
    """An idempotency key was reused for different content."""


class InvalidStateError(ConflictError):
    """The memory is not in a state where this operation makes sense."""


class CycleError(ConflictError):
    """The operation would create a dependency cycle."""


class StorageError(EngramError):
    """The storage layer failed. This is not the caller's fault."""
