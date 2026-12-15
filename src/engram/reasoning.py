"""Contradiction candidates and typed reasoning decisions.

Candidate generation is deterministic and separate from classification. A
candidate says "these two memories share a subject and disagree in a small,
inspectable way". It does not say they contradict each other. A reasoning
provider classifies the pair and returns a typed decision; Engram validates that
decision against the snapshot it was given before storing a proposal.

The provider never writes SQL and never chooses ids that were not in the
request. That boundary is the point. A model is useful for judgement and
untrusted for state changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol, cast, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from engram.errors import ReasoningError
from engram.models import (
    EvidenceKind,
    Memory,
    MemoryKind,
    MemoryStatus,
    TrustLevel,
    canonical_json,
    validate_model_id,
    validate_provider_id,
    validate_tenant_id,
)
from engram.retrieval import extract_terms

ReasoningVerdict = Literal["contradicts", "supersedes", "consistent", "insufficient_evidence"]

MIN_SHARED_TERMS = 2
MAX_CANDIDATES = 50
MAX_SNAPSHOT_EVIDENCE = 8
MAX_RATIONALE_CHARS = 1_000

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "will",
        "with",
        "you",
        "your",
    }
)
NEGATIONS = frozenset(
    {
        "cannot",
        "deprecated",
        "disabled",
        "doesn",
        "don",
        "isn",
        "never",
        "no",
        "none",
        "not",
        "removed",
        "stopped",
        "without",
        "won",
    }
)


class EvidenceSummary(BaseModel):
    """The part of an evidence row a reasoning provider is allowed to see."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EvidenceKind
    source_id: str
    quote: str
    observed_at: AwareDatetime
    trust: TrustLevel


class MemorySnapshot(BaseModel):
    """A memory at the moment a decision is proposed.

    Metadata is deliberately absent. It can contain caller-specific data, and a
    reasoning model does not need it to compare two claims.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    version: int = Field(ge=1)
    content: str
    kind: MemoryKind
    tags: tuple[str, ...]
    confidence: float = Field(ge=0.0, le=1.0)
    occurred_at: AwareDatetime
    valid_from: AwareDatetime
    valid_to: AwareDatetime | None
    evidence: tuple[EvidenceSummary, ...] = ()


class ContradictionCandidate(BaseModel):
    """Two memories worth classifying, plus why they were paired."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    left: MemorySnapshot
    right: MemorySnapshot
    shared_terms: tuple[str, ...]
    differing_terms: tuple[str, ...]
    reasons: tuple[str, ...]
    score: float = Field(ge=0.0, le=1.0)


class ReasoningRequest(BaseModel):
    """What a provider receives. There is no free-form instruction channel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    left: MemorySnapshot
    right: MemorySnapshot
    candidate_reasons: tuple[str, ...] = ()

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant(cls, value: str) -> str:
        return validate_tenant_id(value)


class ReasoningDecision(BaseModel):
    """A typed proposal from a provider.

    ``contradicts`` records a conflict without picking a side. ``supersedes``
    names a winner and a loser. ``consistent`` and ``insufficient_evidence`` are
    honest no-op answers; the latter cannot be applied to change anything.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: ReasoningVerdict
    winner_id: str | None = None
    loser_id: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=MAX_RATIONALE_CHARS)

    @field_validator("rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        rationale = value.strip()
        if not rationale or "\x00" in rationale:
            raise ValueError("rationale must be a non-empty string")
        return rationale

    @model_validator(mode="after")
    def _check_winner(self) -> ReasoningDecision:
        if self.verdict == "supersedes":
            if self.winner_id is None or self.loser_id is None:
                raise ValueError("a supersession decision needs a winner and a loser")
            if self.winner_id == self.loser_id:
                raise ValueError("a memory cannot supersede itself")
        elif self.winner_id is not None or self.loser_id is not None:
            raise ValueError(f"{self.verdict} does not name a winner or loser")
        return self


@runtime_checkable
class ReasoningProvider(Protocol):
    """The smallest interface that can classify a candidate pair.

    A provider returns a decision, not SQL. It may return a mapping; the engine
    parses it with the same strict model as an object, so an extra field or a
    missing rationale is an explicit error rather than a silent write.
    """

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def propose(self, request: ReasoningRequest) -> ReasoningDecision | Mapping[str, Any]: ...


class CallableReasoningProvider:
    """Adapter for a function, typically one that calls an LLM client."""

    def __init__(
        self,
        *,
        name: str,
        model: str,
        propose: Callable[[ReasoningRequest], ReasoningDecision | Mapping[str, Any]],
    ) -> None:
        self._name = validate_provider_id(name)
        self._model = validate_model_id(model)
        if not callable(propose):
            raise ReasoningError("propose must be callable")
        self._propose = propose

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def propose(self, request: ReasoningRequest) -> ReasoningDecision | Mapping[str, Any]:
        return self._propose(request)


class HeuristicReasoningProvider:
    """A deterministic, deliberately conservative offline classifier.

    It only calls a conflict when a negation cue or a differing number sits on
    top of shared terms. Otherwise it says the evidence is insufficient. It never
    proposes a supersession, because that requires a temporal argument it cannot
    make from content alone.
    """

    name = "heuristic"
    model = "overlap-v1"

    def propose(self, request: ReasoningRequest) -> ReasoningDecision:
        left_tokens = _tokens(request.left.content)
        right_tokens = _tokens(request.right.content)
        left_negations = left_tokens & NEGATIONS
        right_negations = right_tokens & NEGATIONS
        if bool(left_negations) != bool(right_negations):
            return ReasoningDecision(
                verdict="contradicts",
                confidence=0.6,
                rationale="one claim contains a negation cue and the other does not",
            )
        left_numbers = {token for token in left_tokens if token.isdigit()}
        right_numbers = {token for token in right_tokens if token.isdigit()}
        if left_numbers and right_numbers and left_numbers != right_numbers:
            return ReasoningDecision(
                verdict="contradicts",
                confidence=0.55,
                rationale="the claims share a subject but name different numbers",
            )
        return ReasoningDecision(
            verdict="insufficient_evidence",
            confidence=0.5,
            rationale="shared terms alone do not establish a contradiction",
        )


def validate_decision(
    request: ReasoningRequest,
    raw: ReasoningDecision | Mapping[str, Any],
) -> ReasoningDecision:
    """Parse and check a provider decision against the request it answered.

    The identifiers are the security boundary: a decision may only name the two
    memories it was shown. A provider cannot smuggle in a third id and retire it.
    """
    try:
        decision = (
            raw if isinstance(raw, ReasoningDecision) else ReasoningDecision.model_validate(raw)
        )
    except ValueError as exc:
        raise ReasoningError(f"reasoning provider returned an invalid decision: {exc}") from exc

    allowed = {request.left.id, request.right.id}
    if decision.verdict == "supersedes" and (
        decision.winner_id not in allowed or decision.loser_id not in allowed
    ):
        raise ReasoningError("a supersession decision must name the two supplied memories")
    return decision


def generate_candidates(
    memories: Sequence[Memory],
    *,
    min_shared_terms: int = MIN_SHARED_TERMS,
    max_candidates: int = MAX_CANDIDATES,
    min_score: float = 0.2,
) -> list[ContradictionCandidate]:
    """Pair active memories that share a subject and disagree somewhere.

    This is a precision-first filter, not a contradiction detector. Paraphrases
    are missed on purpose. A false candidate costs a provider call; a false
    contradiction can retire a true memory.
    """
    if min_shared_terms < 1:
        raise ValueError("min_shared_terms must be at least 1")
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1")

    active = [
        memory
        for memory in memories
        if memory.status is MemoryStatus.ACTIVE and memory.kind is MemoryKind.SEMANTIC
    ]
    tokens = {memory.id: _tokens(memory.content) for memory in active}
    candidates: list[ContradictionCandidate] = []
    for index, left in enumerate(active):
        for right in active[index + 1 :]:
            if left.id == right.id:
                continue
            left_tokens = tokens[left.id]
            right_tokens = tokens[right.id]
            shared = left_tokens & right_tokens
            if len(shared) < min_shared_terms:
                continue
            differing = (left_tokens ^ right_tokens) - STOPWORDS
            reasons = _candidate_reasons(left_tokens, right_tokens, shared, differing)
            if not reasons:
                continue
            union = left_tokens | right_tokens
            coverage = len(shared) / len(union) if union else 0.0
            boost = 0.2 if "negation differs" in reasons else 0.0
            score = min(1.0, coverage + boost)
            if score < min_score:
                continue
            candidates.append(
                ContradictionCandidate(
                    left=_snapshot(left),
                    right=_snapshot(right),
                    shared_terms=tuple(sorted(shared)),
                    differing_terms=tuple(sorted(differing)),
                    reasons=tuple(reasons),
                    score=round(score, 4),
                )
            )
    candidates.sort(key=lambda item: (-item.score, item.left.id, item.right.id))
    return candidates[:max_candidates]


def candidate_idempotency_key(
    *,
    tenant_id: str,
    provider: str,
    model: str,
    candidate: ContradictionCandidate,
    decision: ReasoningDecision,
    left_version: int,
    right_version: int,
    left_state: str | None = None,
    right_state: str | None = None,
) -> str:
    """Stable key for a decision about one pair at one snapshot version.

    The rationale and confidence are excluded. A model that words the same
    decision differently should not create a second pending proposal.
    """
    payload = {
        "tenant_id": tenant_id,
        "provider": provider,
        "model": model,
        "left_id": candidate.left.id,
        "right_id": candidate.right.id,
        "verdict": decision.verdict,
        "winner_id": decision.winner_id,
        "loser_id": decision.loser_id,
        "left_version": left_version,
        "right_version": right_version,
        "left_state": left_state,
        "right_state": right_state,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"reason:{digest}"


def _tokens(text: str) -> frozenset[str]:
    return frozenset(term for term in extract_terms(text, limit=256) if term not in STOPWORDS)


def _candidate_reasons(
    left: frozenset[str],
    right: frozenset[str],
    shared: frozenset[str],
    differing: frozenset[str],
) -> list[str]:
    reasons: list[str] = []
    if (left & NEGATIONS) != (right & NEGATIONS):
        reasons.append("negation differs")
    left_numbers = {token for token in left if token.isdigit()}
    right_numbers = {token for token in right if token.isdigit()}
    if left_numbers and right_numbers and left_numbers != right_numbers:
        reasons.append("numeric value differs")
    # A short differing span on a shared frame is the cheap signal for "same
    # subject, different value". Longer differences are more likely paraphrase or
    # two unrelated claims that happen to mention the same noun.
    if 1 <= len(differing) <= 3 and len(shared) >= 2:
        reasons.append("small differing span")
    return reasons


def _snapshot(memory: Memory) -> MemorySnapshot:
    return MemorySnapshot(
        id=memory.id,
        version=memory.version,
        content=memory.content,
        kind=memory.kind,
        tags=memory.tags,
        confidence=memory.confidence,
        occurred_at=memory.occurred_at,
        valid_from=memory.valid_from,
        valid_to=memory.valid_to,
    )


def snapshot_with_evidence(memory: Memory, evidence: Sequence[Any]) -> MemorySnapshot:
    """Build a snapshot with the evidence a provider may inspect."""
    summaries: list[EvidenceSummary] = []
    ordered = sorted(evidence, key=lambda item: (item.observed_at, item.id))
    for item in ordered[:MAX_SNAPSHOT_EVIDENCE]:
        summaries.append(
            EvidenceSummary(
                kind=item.kind,
                source_id=item.source_id,
                quote=item.quote,
                observed_at=item.observed_at,
                trust=item.trust,
            )
        )
    return _snapshot(memory).model_copy(update={"evidence": tuple(summaries)})


def validate_provider_config(provider: ReasoningProvider) -> tuple[str, str]:
    name = validate_provider_id(cast(str, getattr(provider, "name", "")))
    model = validate_model_id(cast(str, getattr(provider, "model", "")))
    if not callable(getattr(provider, "propose", None)):
        raise ReasoningError("reasoning provider must have a propose method")
    return name, model
