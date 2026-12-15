from __future__ import annotations

from collections.abc import Callable

import pytest

from engram import (
    CallableReasoningProvider,
    Engram,
    InvalidInputError,
    LinkRelation,
    MemoryStatus,
    NotFoundError,
    ReasoningDecision,
    Source,
)


def _contradiction() -> CallableReasoningProvider:
    return CallableReasoningProvider(
        name="scripted",
        model="v1",
        propose=lambda request: ReasoningDecision(
            verdict="contradicts",
            confidence=0.7,
            rationale="different city",
        ),
    )


def test_explain_returns_evidence_history_links_and_proposals(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
    )
    new = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
    )
    dependent = engram.remember(
        "tenant-a",
        "Alice's timezone is Europe/London",
        source=source("timezone"),
    )
    supporter = engram.remember(
        "tenant-a",
        "The on-call rota is in London time",
        source=source("rota"),
    )

    engram.link("tenant-a", dependent.id, old.id)
    engram.link("tenant-a", supporter.id, dependent.id, relation=LinkRelation.SUPPORTS)
    engram.link("tenant-a", old.id, new.id, relation=LinkRelation.CONTRADICTS)
    report = engram.generate_reasoning_proposals("tenant-a", provider=_contradiction())
    engram.supersede("tenant-a", new.id, old.id, reason="Alice moved")

    explanation = engram.explain("tenant-a", old.id)

    assert explanation.memory.id == old.id
    assert explanation.memory.status is MemoryStatus.SUPERSEDED
    assert explanation.memory.superseded_by == new.id
    assert len(explanation.evidence) == 1
    assert len(explanation.versions) == 2
    assert [memory.id for memory in explanation.dependents] == [dependent.id]
    assert [memory.id for memory in explanation.contradictions] == [new.id]
    assert explanation.superseded_by is not None
    assert explanation.superseded_by.id == new.id
    assert [proposal.id for proposal in explanation.proposals] == [report.proposals[0].id]
    assert explanation.audit

    dependent_explanation = engram.explain("tenant-a", dependent.id)
    assert [memory.id for memory in dependent_explanation.depends_on] == [old.id]
    assert [memory.id for memory in dependent_explanation.supporters] == [supporter.id]
    # The dependency lost its parent but kept an independent supporter.
    assert dependent_explanation.memory.status is MemoryStatus.ACTIVE


def test_explain_reports_outgoing_support_and_supersession(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    new = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    supported = engram.remember("tenant-a", "The London office is open", source=source("office"))
    engram.link("tenant-a", new.id, old.id, relation=LinkRelation.SUPERSEDES)
    engram.link("tenant-a", new.id, supported.id, relation=LinkRelation.SUPPORTS)

    explanation = engram.explain("tenant-a", new.id)

    assert [memory.id for memory in explanation.supersedes] == [old.id]
    assert [memory.id for memory in explanation.supports] == [supported.id]


def test_explain_is_tenant_scoped(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    memory = engram.remember("tenant-a", "Alice lives in London", source=source("London"))

    with pytest.raises(NotFoundError):
        engram.explain("tenant-b", memory.id)


def test_explain_rejects_a_bad_audit_limit(engram: Engram) -> None:
    memory = engram.remember("tenant-a", "Alice lives in London", source=Source.manual("London"))
    with pytest.raises(InvalidInputError, match="limit"):
        engram.explain("tenant-a", memory.id, audit_limit=0)
