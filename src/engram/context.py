"""Budget-aware context packing.

Retrieval answers "what matches this query". Context assembly answers "what
fits in the model's window, in what order, and why". The two are deliberately
separate: recall ranks candidates, this module scores, deduplicates, packs them
under a hard token budget and renders provenance into the text.

Nothing here calls a model. A real tokenizer can be plugged in; without one the
counter says it is an estimate rather than pretending to be exact.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from engram.errors import InvalidInputError
from engram.models import Evidence, Memory, canonical_json
from engram.retrieval import extract_terms

TRUST_WEIGHT: dict[str, float] = {
    "unknown": 0.0,
    "web": 0.25,
    "document": 0.5,
    "tool": 0.75,
    "user": 1.0,
}
MAX_SUGGESTED_QUERIES = 4
MAX_SUGGESTION_CHARS = 2_000


@runtime_checkable
class TokenCounter(Protocol):
    """A tokenizer the caller trusts.

    ``exact`` means "this is the tokenizer the target model uses". A local
    approximation should set it to ``False`` so the packed result says so.
    """

    @property
    def name(self) -> str: ...

    @property
    def exact(self) -> bool: ...

    def count(self, text: str) -> int: ...


class EstimatedTokenCounter(BaseModel):
    """The explicit fallback. It is approximate and labels itself that way."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chars_per_token: float = Field(default=4.0, ge=1.0, le=8.0)
    name: str = "estimate:chars-per-token"
    exact: bool = False

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))


class CallableTokenCounter:
    """Wrap a real tokenizer without taking a dependency on it."""

    def __init__(
        self,
        counter: Callable[[str], int],
        *,
        name: str,
        exact: bool = True,
    ) -> None:
        if not callable(counter):
            raise InvalidInputError("counter must be callable")
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("counter name must be a non-empty string")
        if not isinstance(exact, bool):
            raise InvalidInputError("exact must be a boolean")
        self._counter = counter
        self.name = name
        self.exact = exact

    def count(self, text: str) -> int:
        value = self._counter(text)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise InvalidInputError("token counter must return a non-negative integer")
        return value


def resolve_counter(counter: TokenCounter | None) -> TokenCounter:
    if counter is None:
        return EstimatedTokenCounter()
    if not isinstance(counter, TokenCounter):
        raise InvalidInputError("counter must implement name, exact and count(text)")
    if not isinstance(counter.name, str) or not counter.name.strip():
        raise InvalidInputError("counter name must be a non-empty string")
    if not isinstance(counter.exact, bool):
        raise InvalidInputError("counter exact must be a boolean")
    return counter


class Encoder(Protocol):
    """The slice of a tokenizer API this adapter needs (tiktoken, HF, etc.)."""

    def encode(self, text: str) -> Sequence[int]: ...


class EncoderTokenCounter:
    """Count tokens with an object that exposes ``encode(text) -> ids``.

    This is the adapter for a real tokenizer: ``tiktoken`` encodings,
    HuggingFace tokenizers, and most model SDKs all fit. Keeping it structural
    means the core does not depend on any of them. ``exact`` is True because the
    caller supplied the encoder the model uses; that claim is only as good as
    the encoder.
    """

    def __init__(self, encoder: Encoder, *, name: str) -> None:
        if not callable(getattr(encoder, "encode", None)):
            raise InvalidInputError("encoder must expose encode(text)")
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("counter name must be a non-empty string")
        self._encoder = encoder
        self.name = name
        self.exact = True

    def count(self, text: str) -> int:
        encoded = self._encoder.encode(text)
        count = len(encoded)
        if count < 0:
            raise InvalidInputError("token encoder returned a negative length")
        return count


@runtime_checkable
class ContextPredictionProvider(Protocol):
    """Optional source of extra queries for predictive recall.

    The engine works without one. A provider only suggests query strings; it
    cannot read rows, choose ids or bypass scoring.
    """

    def suggest_queries(self, task: str) -> Sequence[str]: ...


class ContextFormat(BaseModel):
    """How a package is rendered, including the framing the budget must pay for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    style: Literal["plain", "markdown"] = "plain"
    header: str | None = Field(default=None, max_length=2_000)
    footer: str | None = Field(default=None, max_length=2_000)
    item_separator: str | None = Field(default=None, max_length=16)
    include_index: bool = True
    include_kind: bool = True
    include_confidence: bool = True
    include_tags: bool = True
    include_provenance: bool = True
    max_provenance_quotes: int = Field(default=2, ge=0, le=10)
    max_quote_chars: int = Field(default=160, ge=16, le=2_000)

    @classmethod
    def plain(cls, **kwargs: Any) -> ContextFormat:
        return cls(style="plain", **kwargs)

    @classmethod
    def markdown(cls, **kwargs: Any) -> ContextFormat:
        return cls(style="markdown", **kwargs)

    def resolved_header(self) -> str:
        if self.header is not None:
            return self.header
        return "# Context\n\n" if self.style == "markdown" else ""

    def resolved_footer(self) -> str:
        return self.footer or ""

    def resolved_separator(self) -> str:
        if self.item_separator is not None:
            return self.item_separator
        return "\n\n" if self.style == "markdown" else "\n"

    def render_item(self, item: ContextItem, index: int) -> str:
        lines: list[str] = []
        marker = f"{index}." if self.include_index else "-"
        if self.style == "markdown" and self.include_index:
            marker = f"**{index}.**"
        lines.append(f"{marker} {item.memory.content}")
        meta: list[str] = []
        if self.include_kind:
            meta.append(item.memory.kind.value)
        if self.include_confidence:
            meta.append(f"confidence {item.memory.confidence:.2f}")
        if self.include_tags and item.memory.tags:
            meta.append("tags " + ", ".join(item.memory.tags))
        if item.role == "dependency" and item.dependency_of is not None:
            meta.append(f"supporting context for {item.dependency_of}")
        if meta:
            lines.append("   " + " | ".join(meta))
        if self.include_provenance and item.evidence:
            quotes: list[str] = []
            for evidence in item.evidence[: self.max_provenance_quotes]:
                quote = evidence.quote
                if len(quote) > self.max_quote_chars:
                    quote = quote[: self.max_quote_chars - 3] + "..."
                quotes.append(f'{evidence.trust}:{evidence.source_id} "{quote}"')
            lines.append("   evidence: " + "; ".join(quotes))
        return "\n".join(lines)


class ContextPolicy(BaseModel):
    """Weights, budget and redundancy limits for one assembly.

    The budget is a hard ceiling on the rendered text, including headers,
    separators and provenance. ``reserve_tokens`` leaves room for something the
    caller appends later, such as a question.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tokens: int = Field(default=1_200, ge=32, le=200_000)
    reserve_tokens: int = Field(default=0, ge=0)
    max_items: int = Field(default=32, ge=1, le=500)
    relevance_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    importance_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    freshness_weight: float = Field(default=0.2, ge=0.0, le=5.0)
    evidence_weight: float = Field(default=0.2, ge=0.0, le=5.0)
    access_weight: float = Field(default=0.0, ge=0.0, le=5.0)
    freshness_half_life_days: float = Field(default=30.0, gt=0.0, le=3_650.0)
    redundancy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    reduce_redundancy: bool = True
    include_dependencies: bool = True
    dependency_depth: int = Field(default=1, ge=0, le=3)
    min_score: float = Field(default=0.0, ge=0.0, le=100.0)
    min_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    # A BM25 score does not punish a result for matching only the common words
    # in a query. Coverage discounts the normalized score by the fraction of
    # query terms the memory actually contains. The square root keeps a partial
    # but useful memory competitive; 0.0 disables the discount.
    coverage_exponent: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_policy(self) -> ContextPolicy:
        if self.reserve_tokens >= self.max_tokens:
            raise ValueError("reserve_tokens must be smaller than max_tokens")
        total = (
            self.relevance_weight
            + self.importance_weight
            + self.freshness_weight
            + self.evidence_weight
            + self.access_weight
        )
        if total <= 0.0:
            raise ValueError("at least one scoring weight must be positive")
        return self

    def available_tokens(self) -> int:
        return self.max_tokens - self.reserve_tokens


class ContextScore(BaseModel):
    """The components behind one ranking decision. None of these are truths."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    relevance: float
    importance: float
    freshness: float
    evidence: float
    access: float = 0.0
    total: float


class ContextCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: Memory
    score: ContextScore
    evidence: tuple[Evidence, ...] = ()
    role: Literal["recall", "dependency"] = "recall"
    dependency_of: str | None = None


class ContextItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: Memory
    rank: int
    score: ContextScore
    tokens: int
    evidence: tuple[Evidence, ...] = ()
    role: Literal["recall", "dependency"] = "recall"
    dependency_of: str | None = None


class ContextExclusionReason(StrEnum):
    BELOW_SCORE = "below_score"
    LOW_RELEVANCE = "low_relevance"
    REDUNDANT = "redundant"
    BUDGET = "budget"
    OVERSIZED = "oversized"
    MAX_ITEMS = "max_items"


class ContextExclusion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_id: str
    reason: ContextExclusionReason
    score: ContextScore | None = None


class ContextPackage(BaseModel):
    """A rendered context block plus the decisions that produced it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    query: str
    text: str
    items: tuple[ContextItem, ...]
    excluded: tuple[ContextExclusion, ...]
    tokens_used: int
    token_budget: int
    reserved_tokens: int
    counter_name: str
    exact_counting: bool
    estimated_counting: bool
    truncated: bool
    candidate_count: int
    dependency_items: int


def freshness(memory: Memory, *, policy: ContextPolicy, now: datetime) -> float:
    anchor = memory.last_accessed_at or memory.occurred_at
    age_days = max(0.0, (now - anchor).total_seconds() / 86_400.0)
    return float(0.5 ** (age_days / policy.freshness_half_life_days))


def evidence_support(evidence: Sequence[Evidence]) -> float:
    if not evidence:
        return 0.0
    breadth = min(1.0, math.log1p(len(evidence)) / math.log1p(5.0))
    quality = max(TRUST_WEIGHT.get(item.trust, 0.0) for item in evidence)
    return breadth * (0.5 + 0.5 * quality)


def score_memory(
    memory: Memory,
    *,
    relevance_raw: float,
    max_relevance: float,
    evidence: Sequence[Evidence],
    policy: ContextPolicy,
    now: datetime,
    coverage: float = 1.0,
) -> ContextScore:
    relevance = max(0.0, relevance_raw) / max_relevance if max_relevance > 0.0 else 0.0
    relevance = min(1.0, relevance)
    if policy.coverage_exponent > 0.0:
        bounded = min(1.0, max(0.0, coverage))
        relevance *= bounded**policy.coverage_exponent
    fresh = freshness(memory, policy=policy, now=now)
    support = evidence_support(evidence)
    access = min(1.0, math.log1p(memory.access_count) / math.log1p(10.0))
    total_weight = (
        policy.relevance_weight
        + policy.importance_weight
        + policy.freshness_weight
        + policy.evidence_weight
        + policy.access_weight
    )
    total = (
        policy.relevance_weight * relevance
        + policy.importance_weight * memory.importance
        + policy.freshness_weight * fresh
        + policy.evidence_weight * support
        + policy.access_weight * access
    ) / total_weight
    return ContextScore(
        relevance=relevance,
        importance=memory.importance,
        freshness=fresh,
        evidence=support,
        access=access,
        total=total,
    )


def _terms(text: str) -> frozenset[str]:
    return frozenset(extract_terms(text, limit=10_000))


def redundancy_ratio(left: Memory, right: Memory) -> float:
    if " ".join(left.content.casefold().split()) == " ".join(right.content.casefold().split()):
        return 1.0
    left_terms = _terms(left.content)
    right_terms = _terms(right.content)
    if not left_terms and not right_terms:
        return 1.0
    union = left_terms | right_terms
    if not union:
        return 1.0
    return len(left_terms & right_terms) / len(union)


def _render_text(
    *,
    format: ContextFormat,
    items: Sequence[ContextItem],
) -> str:
    header = format.resolved_header()
    footer = format.resolved_footer()
    if not items:
        return header + footer
    body = format.resolved_separator().join(
        format.render_item(item, index + 1) for index, item in enumerate(items)
    )
    return header + body + footer


def pack_context(
    *,
    tenant_id: str,
    query: str,
    candidates: Sequence[ContextCandidate],
    policy: ContextPolicy,
    format: ContextFormat,
    counter: TokenCounter,
) -> ContextPackage:
    """Select and render candidates under a hard token ceiling.

    Candidates are consumed in score order, recall before dependencies. An item
    is only committed when re-rendering the whole block stays inside the budget,
    so headers, separators and provenance are all counted.
    """
    available = policy.available_tokens()
    empty_text = _render_text(format=format, items=())
    base_tokens = counter.count(empty_text)
    if base_tokens > available:
        raise InvalidInputError("token budget is too small for the context header and footer")

    ordered = sorted(
        candidates,
        key=lambda candidate: (
            0 if candidate.role == "recall" else 1,
            -candidate.score.total,
            candidate.memory.id,
        ),
    )
    items: list[ContextItem] = []
    excluded: list[ContextExclusion] = []

    for candidate in ordered:
        # Dependencies have no direct lexical relevance by design; only the
        # query-facing candidates are filtered on it.
        if candidate.role == "recall" and candidate.score.relevance < policy.min_relevance:
            excluded.append(
                ContextExclusion(
                    memory_id=candidate.memory.id,
                    reason=ContextExclusionReason.LOW_RELEVANCE,
                    score=candidate.score,
                )
            )
            continue
        if candidate.score.total < policy.min_score:
            excluded.append(
                ContextExclusion(
                    memory_id=candidate.memory.id,
                    reason=ContextExclusionReason.BELOW_SCORE,
                    score=candidate.score,
                )
            )
            continue
        if len(items) >= policy.max_items:
            excluded.append(
                ContextExclusion(
                    memory_id=candidate.memory.id,
                    reason=ContextExclusionReason.MAX_ITEMS,
                    score=candidate.score,
                )
            )
            continue
        if policy.reduce_redundancy and any(
            redundancy_ratio(candidate.memory, item.memory) >= policy.redundancy_threshold
            for item in items
        ):
            excluded.append(
                ContextExclusion(
                    memory_id=candidate.memory.id,
                    reason=ContextExclusionReason.REDUNDANT,
                    score=candidate.score,
                )
            )
            continue
        item = ContextItem(
            memory=candidate.memory,
            rank=len(items) + 1,
            score=candidate.score,
            tokens=0,
            evidence=candidate.evidence,
            role=candidate.role,
            dependency_of=candidate.dependency_of,
        )
        trial = [*items, item]
        trial_text = _render_text(format=format, items=trial)
        if counter.count(trial_text) > available:
            reason = (
                ContextExclusionReason.OVERSIZED if not items else ContextExclusionReason.BUDGET
            )
            excluded.append(
                ContextExclusion(
                    memory_id=candidate.memory.id,
                    reason=reason,
                    score=candidate.score,
                )
            )
            continue
        rendered = format.render_item(item, len(items) + 1)
        item = item.model_copy(update={"tokens": counter.count(rendered)})
        items.append(item)

    text = _render_text(format=format, items=items)
    used = counter.count(text)
    if used > available:
        # Defensive: a counter that is not additive (or changes its answer for
        # the same text) must not produce an over-budget package.
        raise InvalidInputError("token counter exceeded the budget after packing")
    truncated = any(
        exclusion.reason
        in {
            ContextExclusionReason.BUDGET,
            ContextExclusionReason.OVERSIZED,
            ContextExclusionReason.MAX_ITEMS,
        }
        for exclusion in excluded
    )
    return ContextPackage(
        tenant_id=tenant_id,
        query=query,
        text=text,
        items=tuple(items),
        excluded=tuple(excluded),
        tokens_used=used,
        token_budget=policy.max_tokens,
        reserved_tokens=policy.reserve_tokens,
        counter_name=counter.name,
        exact_counting=counter.exact,
        estimated_counting=not counter.exact,
        truncated=truncated,
        candidate_count=len(candidates),
        dependency_items=sum(1 for item in items if item.role == "dependency"),
    )


def context_digest(package: ContextPackage) -> str:
    """Stable digest of the selected ids and text, useful for caching and tests."""
    payload = {
        "tenant_id": package.tenant_id,
        "query": package.query,
        "items": [item.memory.id for item in package.items],
        "text": package.text,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
