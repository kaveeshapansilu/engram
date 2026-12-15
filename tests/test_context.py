from __future__ import annotations

from datetime import UTC, datetime

import pytest

from engram.context import (
    CallableTokenCounter,
    ContextCandidate,
    ContextExclusionReason,
    ContextFormat,
    ContextPackage,
    ContextPolicy,
    EstimatedTokenCounter,
    context_digest,
    pack_context,
    redundancy_ratio,
    resolve_counter,
    score_memory,
)
from engram.errors import InvalidInputError
from engram.models import Evidence, EvidenceKind, Memory, MemoryKind, MemoryStatus

NOW = datetime(2026, 6, 1, tzinfo=UTC)


def _memory(
    memory_id: str,
    content: str,
    *,
    importance: float = 0.5,
    confidence: float = 0.8,
    tags: tuple[str, ...] = (),
    access_count: int = 0,
    occurred_at: datetime = NOW,
) -> Memory:
    return Memory(
        tenant_id="tenant-a",
        id=memory_id,
        kind=MemoryKind.SEMANTIC,
        content=content,
        status=MemoryStatus.ACTIVE,
        tags=tags,
        metadata={},
        importance=importance,
        confidence=confidence,
        version=1,
        occurred_at=occurred_at,
        valid_from=occurred_at,
        created_at=NOW,
        updated_at=NOW,
        access_count=access_count,
    )


def _evidence(memory_id: str, quote: str, *, trust: str = "user") -> Evidence:
    return Evidence(
        tenant_id="tenant-a",
        id="ev-" + quote,
        memory_id=memory_id,
        kind=EvidenceKind.CONVERSATION,
        source_id="src-" + quote,
        quote=quote,
        observed_at=NOW,
        metadata={},
        created_at=NOW,
        trust=trust,  # type: ignore[arg-type]
    )


def _candidate(
    memory: Memory,
    *,
    relevance: float = 1.0,
    max_relevance: float = 1.0,
    evidence: tuple[Evidence, ...] = (),
    role: str = "recall",
    dependency_of: str | None = None,
) -> ContextCandidate:
    return ContextCandidate(
        memory=memory,
        score=score_memory(
            memory,
            relevance_raw=relevance,
            max_relevance=max_relevance,
            evidence=evidence,
            policy=ContextPolicy(),
            now=NOW,
        ),
        evidence=evidence,
        role=role,  # type: ignore[arg-type]
        dependency_of=dependency_of,
    )


def _words(text: str) -> int:
    return len(text.split())


def test_the_default_counter_is_an_estimate_and_says_so() -> None:
    counter = resolve_counter(None)

    assert isinstance(counter, EstimatedTokenCounter)
    assert counter.exact is False
    assert counter.count("") == 0
    assert counter.count("one two three four") >= 1


def test_a_plugged_in_counter_can_claim_exactness() -> None:
    counter = CallableTokenCounter(_words, name="words", exact=True)

    assert counter.exact is True
    assert counter.count("one two three") == 3


def test_a_counter_must_return_a_non_negative_integer() -> None:
    counter = CallableTokenCounter(lambda _text: -1, name="broken")

    with pytest.raises(InvalidInputError, match="non-negative"):
        counter.count("text")


def test_packing_counts_the_header_and_provenance_against_the_budget() -> None:
    item = _candidate(
        _memory("mem-1", "The billing database is in eu-west-1"),
        evidence=(_evidence("mem-1", "billing is eu-west-1"),),
    )
    counter = CallableTokenCounter(_words, name="words")
    policy = ContextPolicy(max_tokens=36, reserve_tokens=2)

    package = pack_context(
        tenant_id="tenant-a",
        query="billing",
        candidates=[item],
        policy=policy,
        format=ContextFormat.plain(header="Context words here\n", footer="\nend"),
        counter=counter,
    )

    assert package.tokens_used <= 34
    assert package.tokens_used == counter.count(package.text)
    assert package.token_budget == 36
    assert package.exact_counting is True
    assert package.estimated_counting is False


def test_an_item_that_cannot_fit_is_excluded_with_a_reason() -> None:
    big = _candidate(_memory("mem-big", "word " * 200))
    small = _candidate(_memory("mem-small", "tiny fact"))
    counter = CallableTokenCounter(_words, name="words")

    package = pack_context(
        tenant_id="tenant-a",
        query="fact",
        candidates=[big, small],
        policy=ContextPolicy(max_tokens=40),
        format=ContextFormat.plain(),
        counter=counter,
    )

    excluded = {item.memory_id: item.reason for item in package.excluded}
    assert excluded["mem-big"] is ContextExclusionReason.OVERSIZED
    assert [item.memory.id for item in package.items] == ["mem-small"]
    assert package.truncated is True


def test_redundancy_is_detected_from_shared_terms() -> None:
    left = _memory("mem-1", "The deploy runs on Friday")
    right = _memory("mem-2", "The deploy runs on Friday evening")

    assert redundancy_ratio(left, right) >= 0.7


def test_redundant_candidates_are_dropped_in_favour_of_the_stronger_one() -> None:
    strong = _candidate(_memory("mem-strong", "The deploy runs on Friday"), relevance=1.0)
    weak = _candidate(_memory("mem-weak", "The deploy runs on Friday evening"), relevance=0.5)
    counter = CallableTokenCounter(_words, name="words")

    package = pack_context(
        tenant_id="tenant-a",
        query="deploy",
        candidates=[weak, strong],
        policy=ContextPolicy(max_tokens=100, redundancy_threshold=0.7),
        format=ContextFormat.plain(),
        counter=counter,
    )

    assert [item.memory.id for item in package.items] == ["mem-strong"]
    reasons = {item.memory_id: item.reason for item in package.excluded}
    assert reasons["mem-weak"] is ContextExclusionReason.REDUNDANT


def test_ranking_prefers_relevance_then_importance() -> None:
    relevant = _candidate(_memory("mem-relevant", "billing"), relevance=1.0)
    important = _candidate(
        _memory("mem-important", "unrelated but critical", importance=0.95), relevance=0.1
    )
    counter = CallableTokenCounter(_words, name="words")

    package = pack_context(
        tenant_id="tenant-a",
        query="billing",
        candidates=[important, relevant],
        policy=ContextPolicy(max_tokens=100),
        format=ContextFormat.plain(),
        counter=counter,
    )

    assert [item.memory.id for item in package.items] == ["mem-relevant", "mem-important"]


def test_rendering_keeps_confidence_and_evidence_visible() -> None:
    item = _candidate(
        _memory("mem-1", "The billing database is in eu-west-1", confidence=0.62),
        evidence=(_evidence("mem-1", "billing is eu-west-1", trust="tool"),),
    )
    counter = CallableTokenCounter(_words, name="words")

    package = pack_context(
        tenant_id="tenant-a",
        query="billing",
        candidates=[item],
        policy=ContextPolicy(max_tokens=100),
        format=ContextFormat.markdown(),
        counter=counter,
    )

    assert "confidence 0.62" in package.text
    assert 'tool:src-billing is eu-west-1 "billing is eu-west-1"' in package.text
    assert package.text.startswith("# Context")


def test_a_header_larger_than_the_budget_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="too small"):
        pack_context(
            tenant_id="tenant-a",
            query="q",
            candidates=[],
            policy=ContextPolicy(max_tokens=40),
            format=ContextFormat.plain(header="word " * 100),
            counter=CallableTokenCounter(_words, name="words"),
        )


def test_packing_is_deterministic() -> None:
    candidates = [_candidate(_memory(f"mem-{index}", f"fact {index}")) for index in range(5)]

    def run() -> ContextPackage:
        return pack_context(
            tenant_id="tenant-a",
            query="fact",
            candidates=candidates,
            policy=ContextPolicy(max_tokens=80),
            format=ContextFormat.plain(),
            counter=CallableTokenCounter(_words, name="words"),
        )

    first = run()
    second = run()

    assert context_digest(first) == context_digest(second)
