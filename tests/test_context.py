from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from engram import Engram, Source
from engram.context import (
    CallableTokenCounter,
    ContextCandidate,
    ContextExclusionReason,
    ContextFormat,
    ContextPackage,
    ContextPolicy,
    EncoderTokenCounter,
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
    assert package.reserved_tokens == 2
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


def test_assemble_context_packs_recall_with_provenance(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing is eu-west-1"),
    )

    package = engram.assemble_context(
        "tenant-a",
        "billing",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=200),
    )

    assert len(package.items) == 1
    assert "eu-west-1" in package.text
    assert "evidence:" in package.text
    assert "confidence 1.00" in package.text
    assert package.exact_counting is True
    assert package.tokens_used <= 200


def test_assemble_context_marks_the_default_counter_as_an_estimate(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember("tenant-a", "Billing is weekly", source=source("billing is weekly"))

    package = engram.assemble_context("tenant-a", "billing")

    assert package.exact_counting is False
    assert package.estimated_counting is True
    assert package.counter_name == "estimate:chars-per-token"


def test_assemble_context_respects_max_items(engram: Engram, source: Callable[..., Source]) -> None:
    for word in ("alpha", "beta", "gamma", "delta"):
        engram.remember(
            "tenant-a",
            f"Deploy fact {word}",
            source=source(f"deploy fact {word}", source_id=f"deploy-{word}"),
        )

    package = engram.assemble_context(
        "tenant-a",
        "deploy",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=400, max_items=2),
    )

    assert len(package.items) == 2
    assert package.truncated is True
    assert {item.reason for item in package.excluded} == {ContextExclusionReason.MAX_ITEMS}


def test_assemble_context_drops_redundant_memories(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "The deploy runs on friday",
        source=source("deploy friday", source_id="one"),
    )
    engram.remember(
        "tenant-a",
        "The deploy runs on friday evening",
        source=source("deploy friday evening", source_id="two"),
    )

    package = engram.assemble_context(
        "tenant-a",
        "deploy",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=200, redundancy_threshold=0.7),
    )

    assert len(package.items) == 1
    assert package.excluded[0].reason is ContextExclusionReason.REDUNDANT


def test_assemble_context_adds_active_dependencies_as_support(
    engram: Engram, source: Callable[..., Source]
) -> None:
    parent = engram.remember(
        "tenant-a",
        "The old vendor API is retired",
        source=source("vendor retired", source_id="parent"),
    )
    child = engram.remember(
        "tenant-a",
        "The importer still calls the old vendor API every night",
        source=source("importer calls vendor", source_id="child"),
    )
    engram.link("tenant-a", child.id, parent.id, relation="depends_on")

    package = engram.assemble_context(
        "tenant-a",
        "importer",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300, include_dependencies=True),
    )

    assert [item.memory.id for item in package.items] == [child.id, parent.id]
    assert package.items[1].role == "dependency"
    assert package.items[1].dependency_of == child.id
    assert package.dependency_items == 1


def test_dependencies_are_dropped_when_the_budget_is_tight(
    engram: Engram, source: Callable[..., Source]
) -> None:
    parent = engram.remember(
        "tenant-a",
        "The old vendor API is retired and no longer supported by anyone",
        source=source("vendor retired", source_id="parent"),
    )
    child = engram.remember(
        "tenant-a",
        "The importer still calls the old vendor API every single night without fail",
        source=source("importer calls vendor", source_id="child"),
    )
    engram.link("tenant-a", child.id, parent.id, relation="depends_on")
    counter = CallableTokenCounter(_words, name="words")

    full = engram.assemble_context(
        "tenant-a",
        "importer",
        counter=counter,
        policy=ContextPolicy(max_tokens=400),
    )
    assert full.dependency_items == 1
    tight_budget = max(32, full.tokens_used - 1)
    tight = engram.assemble_context(
        "tenant-a",
        "importer",
        counter=counter,
        policy=ContextPolicy(max_tokens=tight_budget),
    )

    assert tight.dependency_items == 0
    assert ContextExclusionReason.BUDGET in {item.reason for item in tight.excluded}


def test_inactive_dependencies_are_not_pulled_into_context(
    engram: Engram, source: Callable[..., Source]
) -> None:
    parent = engram.remember(
        "tenant-a",
        "The vendor API is retired",
        source=source("vendor retired", source_id="parent"),
    )
    child = engram.remember(
        "tenant-a",
        "The importer calls the vendor",
        source=source("importer calls vendor", source_id="child"),
    )
    engram.link("tenant-a", child.id, parent.id, relation="depends_on")
    engram.invalidate("tenant-a", parent.id, reason="gone", cascade=False)

    package = engram.assemble_context(
        "tenant-a",
        "importer",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300),
    )

    assert [item.memory.id for item in package.items] == [child.id]


def test_context_does_not_move_access_counters(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "Billing is weekly", source=source("billing is weekly"))

    engram.assemble_context("tenant-a", "billing")

    assert engram.get("tenant-a", memory.id).access_count == 0


def test_context_respects_tenant_isolation(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember("tenant-a", "Billing is weekly", source=source("billing is weekly"))

    package = engram.assemble_context("tenant-b", "billing")

    assert package.items == ()
    assert package.text == ""


def test_predict_context_uses_an_optional_provider_for_extra_queries(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "The importer runs nightly",
        source=source("importer nightly", source_id="importer"),
    )
    engram.remember(
        "tenant-a",
        "Release approval happens on wednesdays",
        source=source("release approval", source_id="release"),
    )

    class Provider:
        def suggest_queries(self, task: str) -> tuple[str, ...]:
            assert task == "how does the importer work"
            return ("release approval",)

    baseline = engram.predict_context(
        "tenant-a",
        "how does the importer work",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=200, access_weight=0.0),
    )
    predicted = engram.predict_context(
        "tenant-a",
        "how does the importer work",
        provider=Provider(),
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=200, access_weight=0.0),
    )

    assert {item.memory.content for item in baseline.items} == {"The importer runs nightly"}
    assert {item.memory.content for item in predicted.items} >= {
        "The importer runs nightly",
        "Release approval happens on wednesdays",
    }


def test_predict_context_prefers_memories_the_agent_keeps_using(
    engram: Engram, source: Callable[..., Source]
) -> None:
    used = engram.remember(
        "tenant-a",
        "Deploy plan alpha",
        source=source("deploy alpha", source_id="alpha"),
    )
    engram.remember(
        "tenant-a",
        "Deploy plan beta",
        source=source("deploy beta", source_id="beta"),
    )
    for _ in range(3):
        engram.recall("tenant-a", "alpha")

    package = engram.predict_context(
        "tenant-a",
        "deploy plan",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=200, access_weight=0.5),
    )

    assert package.items[0].memory.id == used.id


def test_a_bad_prediction_provider_is_rejected(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember("tenant-a", "Billing is weekly", source=source("billing is weekly"))

    class BrokenProvider:
        def suggest_queries(self, task: str) -> str:
            return "not a sequence"

    with pytest.raises(InvalidInputError, match="sequence"):
        engram.predict_context("tenant-a", "billing", provider=BrokenProvider())


class _WordEncoder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.seen.append(text)
        return list(range(len(text.split())))


def test_an_encoder_token_counter_counts_encoded_ids() -> None:
    encoder = _WordEncoder()
    counter = EncoderTokenCounter(encoder, name="word-encoder")

    assert counter.exact is True
    assert counter.count("one two three") == 3


def test_an_encoder_must_expose_encode() -> None:
    with pytest.raises(InvalidInputError, match="encode"):
        EncoderTokenCounter(object(), name="broken")  # type: ignore[arg-type]


def test_rendered_context_accounting_matches_the_encoder() -> None:
    encoder = _WordEncoder()
    counter = EncoderTokenCounter(encoder, name="word-encoder")
    candidates = [
        _candidate(_memory("mem-1", "The deploy runs on Friday"), relevance=1.0),
        _candidate(_memory("mem-2", "The deploy is owned by the platform team"), relevance=0.5),
    ]

    package = pack_context(
        tenant_id="tenant-a",
        query="deploy",
        candidates=candidates,
        policy=ContextPolicy(max_tokens=200),
        format=ContextFormat.plain(),
        counter=counter,
    )

    assert package.tokens_used == len(encoder.encode(package.text))
    assert package.tokens_used <= package.token_budget
    assert package.exact_counting is True
    assert sum(item.tokens for item in package.items) <= package.tokens_used


def test_low_relevance_candidates_are_excluded_with_a_reason() -> None:
    strong = _candidate(_memory("mem-strong", "billing deploys on Friday"), relevance=1.0)
    weak = _candidate(_memory("mem-weak", "the analytics database is elsewhere"), relevance=0.3)

    package = pack_context(
        tenant_id="tenant-a",
        query="billing deploy",
        candidates=[strong, weak],
        policy=ContextPolicy(max_tokens=200, min_relevance=0.5),
        format=ContextFormat.plain(),
        counter=CallableTokenCounter(_words, name="words"),
    )

    assert [item.memory.id for item in package.items] == ["mem-strong"]
    assert package.excluded[0].memory_id == "mem-weak"
    assert package.excluded[0].reason is ContextExclusionReason.LOW_RELEVANCE


def test_the_relevance_floor_does_not_drop_dependency_context() -> None:
    strong = _candidate(_memory("mem-strong", "billing deploys on Friday"), relevance=1.0)
    parent = _candidate(
        _memory("mem-parent", "the legacy integration is retired"),
        relevance=0.0,
        role="dependency",
        dependency_of="mem-strong",
    )

    package = pack_context(
        tenant_id="tenant-a",
        query="billing deploy",
        candidates=[strong, parent],
        policy=ContextPolicy(max_tokens=200, min_relevance=0.5),
        format=ContextFormat.plain(),
        counter=CallableTokenCounter(_words, name="words"),
    )

    assert [item.memory.id for item in package.items] == ["mem-strong", "mem-parent"]
    assert package.dependency_items == 1


def test_a_recalled_low_relevance_parent_still_joins_as_support(
    engram: Engram, source: Callable[..., Source]
) -> None:
    parent = engram.remember(
        "tenant-a",
        "Data team reviews night runs weekly",
        source=source("data team review", source_id="parent"),
    )
    child = engram.remember(
        "tenant-a",
        "Importer ownership sits with the data team",
        source=source("importer owner", source_id="child"),
    )
    engram.link("tenant-a", child.id, parent.id, relation="depends_on")

    package = engram.assemble_context(
        "tenant-a",
        "importer data",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300, min_relevance=1.0),
    )

    assert [item.memory.id for item in package.items] == [child.id, parent.id]
    assert package.items[1].role == "dependency"
    assert package.items[1].dependency_of == child.id
    assert all(exclusion.memory_id != parent.id for exclusion in package.excluded)


def test_query_coverage_drops_a_same_attribute_distractor(
    engram: Engram, source: Callable[..., Source]
) -> None:
    gold = engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing database region", source_id="gold"),
        tags=("billing", "database"),
    )
    distractor = engram.remember(
        "tenant-a",
        "The analytics database is in us-east-1",
        source=source("analytics database region", source_id="distractor"),
        tags=("analytics", "database"),
    )

    package = engram.assemble_context(
        "tenant-a",
        "which region hosts the billing database",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300, min_relevance=0.5),
    )

    selected = {item.memory.id for item in package.items}
    assert gold.id in selected
    assert distractor.id not in selected


def test_a_partial_but_relevant_match_survives_the_coverage_discount(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing database", source_id="partial"),
        tags=("billing", "database"),
    )

    package = engram.assemble_context(
        "tenant-a",
        "billing database region",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300, min_relevance=0.5),
    )

    assert memory.id in {item.memory.id for item in package.items}


def test_coverage_discount_can_be_disabled(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing database region", source_id="gold"),
        tags=("billing", "database"),
    )
    distractor = engram.remember(
        "tenant-a",
        "The analytics database is in us-east-1",
        source=source("analytics database region", source_id="distractor"),
        tags=("analytics", "database"),
    )

    package = engram.assemble_context(
        "tenant-a",
        "which region hosts the billing database",
        counter=CallableTokenCounter(_words, name="words"),
        policy=ContextPolicy(max_tokens=300, min_relevance=0.5, coverage_exponent=0.0),
    )

    assert distractor.id in {item.memory.id for item in package.items}
