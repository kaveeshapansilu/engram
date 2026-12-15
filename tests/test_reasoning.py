from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from engram import (
    CallableReasoningProvider,
    ConflictError,
    Engram,
    HeuristicReasoningProvider,
    InvalidInputError,
    InvalidStateError,
    LinkRelation,
    MemoryKind,
    MemoryPatch,
    MemoryStatus,
    NotFoundError,
    ReasoningDecision,
    ReasoningError,
    ReasoningProposalStatus,
    Source,
    generate_candidates,
    validate_decision,
)


def _at(year: int) -> datetime:
    return datetime(year, 1, 1, tzinfo=UTC)


def _provider(
    decide: Callable[[object], ReasoningDecision],
) -> CallableReasoningProvider:
    return CallableReasoningProvider(name="scripted", model="v1", propose=decide)


def _always(decision: ReasoningDecision) -> CallableReasoningProvider:
    return _provider(lambda request: decision)


def test_candidates_pair_a_shared_subject_with_a_different_value(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    unrelated = engram.remember("tenant-a", "The build runs on Fridays", source=source("build"))

    candidates = generate_candidates([left, right, unrelated])

    assert len(candidates) == 1
    assert {candidates[0].left.id, candidates[0].right.id} == {left.id, right.id}
    assert "small differing span" in candidates[0].reasons
    assert candidates[0].score > 0.0


def test_candidates_ignore_non_semantic_memories(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        kind=MemoryKind.EPISODIC,
    )
    right = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        kind=MemoryKind.EPISODIC,
    )

    assert generate_candidates([left, right]) == []


def test_candidate_generation_rejects_bad_parameters(engram: Engram) -> None:
    with pytest.raises(ValueError, match="min_shared_terms"):
        generate_candidates([], min_shared_terms=0)
    with pytest.raises(ValueError, match="max_candidates"):
        generate_candidates([], max_candidates=0)
    with pytest.raises(ValueError, match="min_score"):
        generate_candidates([], min_score=2.0)


def test_decision_must_name_a_supplied_memory(engram: Engram) -> None:
    from engram import ReasoningRequest
    from engram.reasoning import snapshot_with_evidence

    left = engram.remember("tenant-a", "Alice lives in London", source=Source.manual("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=Source.manual("Berlin"))
    request = ReasoningRequest(
        tenant_id="tenant-a",
        left=snapshot_with_evidence(left, engram.evidence("tenant-a", left.id)),
        right=snapshot_with_evidence(right, engram.evidence("tenant-a", right.id)),
    )
    forged = ReasoningDecision(
        verdict="supersedes",
        winner_id=left.id,
        loser_id="mem_forged",
        rationale="forged",
    )

    with pytest.raises(ReasoningError, match="supplied memories"):
        validate_decision(request, forged)


def test_provider_output_is_strictly_typed(engram: Engram) -> None:
    from engram import ReasoningRequest
    from engram.reasoning import snapshot_with_evidence

    left = engram.remember("tenant-a", "Alice lives in London", source=Source.manual("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=Source.manual("Berlin"))
    request = ReasoningRequest(
        tenant_id="tenant-a",
        left=snapshot_with_evidence(left, engram.evidence("tenant-a", left.id)),
        right=snapshot_with_evidence(right, engram.evidence("tenant-a", right.id)),
    )
    with pytest.raises(ReasoningError, match="invalid decision"):
        validate_decision(
            request,
            {"verdict": "contradicts", "rationale": "ok", "unexpected": "field"},
        )
    with pytest.raises(ReasoningError, match="invalid decision"):
        validate_decision(request, {"verdict": "supersedes", "rationale": "no winner"})


def test_generation_stores_pending_proposals_and_is_idempotent(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    provider = _always(
        ReasoningDecision(
            verdict="contradicts",
            confidence=0.7,
            rationale="same subject, different city",
        )
    )

    report = engram.generate_reasoning_proposals("tenant-a", provider=provider)

    assert report.candidates == 1
    assert report.proposed == 1
    assert report.errors == ()
    proposal = report.proposals[0]
    assert proposal.status is ReasoningProposalStatus.PENDING
    assert {proposal.left_id, proposal.right_id} == {left.id, right.id}
    assert engram.stats("tenant-a").pending_proposals == 1

    again = engram.generate_reasoning_proposals("tenant-a", provider=provider)
    assert again.proposed == 0
    assert again.duplicates == 1
    assert len(engram.proposals("tenant-a")) == 1


def test_applying_a_contradiction_records_the_conflict(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.8, rationale="different city")
        ),
    )

    application = engram.apply_proposal("tenant-a", report.proposals[0].id)

    assert application.proposal.status is ReasoningProposalStatus.APPLIED
    assert application.contradiction_created is True
    assert len(engram.contradictions("tenant-a")) == 1
    assert engram.get("tenant-a", left.id).status is MemoryStatus.ACTIVE
    assert engram.stats("tenant-a").unresolved_contradictions == 1


def test_applying_a_supersession_keeps_history(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    old = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        valid_from=_at(2020),
    )
    new = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        valid_from=_at(2024),
    )
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_provider(
            lambda request: ReasoningDecision(
                verdict="supersedes",
                winner_id=new.id,
                loser_id=old.id,
                confidence=0.9,
                rationale="the later claim replaces the earlier one",
            )
        ),
    )

    application = engram.apply_proposal("tenant-a", report.proposals[0].id)

    assert application.resolution is not None
    assert application.resolution.winner.id == new.id
    assert engram.get("tenant-a", old.id).status is MemoryStatus.SUPERSEDED
    assert engram.get("tenant-a", old.id).superseded_by == new.id
    assert len(engram.history("tenant-a", old.id)) == 2

    # Applying again is a no-op, not a second supersession.
    again = engram.apply_proposal("tenant-a", report.proposals[0].id)
    assert again.resolution is None
    assert again.proposal.status is ReasoningProposalStatus.APPLIED


def test_a_weaker_supported_winner_cannot_be_applied(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    loser = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London", kind="conversation"),
        valid_from=_at(2020),
    )
    winner = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin", kind="web"),
        valid_from=_at(2024),
    )
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_provider(
            lambda request: ReasoningDecision(
                verdict="supersedes",
                winner_id=winner.id,
                loser_id=loser.id,
                rationale="a web page says so",
            )
        ),
    )

    with pytest.raises(InvalidStateError, match="well supported"):
        engram.apply_proposal("tenant-a", report.proposals[0].id)

    assert engram.get_proposal("tenant-a", report.proposals[0].id).status is (
        ReasoningProposalStatus.PENDING
    )
    assert engram.get("tenant-a", loser.id).status is MemoryStatus.ACTIVE


def test_an_older_winner_cannot_be_applied(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    older = engram.remember(
        "tenant-a",
        "Alice lives in London",
        source=source("London"),
        valid_from=_at(2020),
    )
    newer = engram.remember(
        "tenant-a",
        "Alice lives in Berlin",
        source=source("Berlin"),
        valid_from=_at(2024),
    )
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_provider(
            lambda request: ReasoningDecision(
                verdict="supersedes",
                winner_id=older.id,
                loser_id=newer.id,
                rationale="the older claim wins",
            )
        ),
    )

    with pytest.raises(InvalidStateError, match="starts earlier"):
        engram.apply_proposal("tenant-a", report.proposals[0].id)


def test_a_proposal_goes_stale_when_a_memory_changes(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    right = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )

    engram.revise("tenant-a", right.id, MemoryPatch(importance=0.9))

    with pytest.raises(ConflictError, match="stale"):
        engram.apply_proposal("tenant-a", report.proposals[0].id)

    stored = engram.get_proposal("tenant-a", report.proposals[0].id)
    assert stored.status is ReasoningProposalStatus.STALE
    assert engram.stats("tenant-a").stale_proposals == 1


def test_attaching_evidence_marks_a_proposal_stale(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )
    engram.attach_evidence("tenant-a", left.id, source("London again"))

    with pytest.raises(ConflictError, match="stale"):
        engram.apply_proposal("tenant-a", report.proposals[0].id)

    stored = engram.get_proposal("tenant-a", report.proposals[0].id)
    assert stored.status is ReasoningProposalStatus.STALE
    assert "evidence or links" in str(stored.detail.get("stale_reason"))


def test_a_new_dependency_marks_a_proposal_stale(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    context = engram.remember("tenant-a", "Alice moved in 2025", source=source("moved"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )
    engram.link("tenant-a", left.id, context.id)

    with pytest.raises(ConflictError, match="stale"):
        engram.apply_proposal("tenant-a", report.proposals[0].id)

    stored = engram.get_proposal("tenant-a", report.proposals[0].id)
    assert stored.status is ReasoningProposalStatus.STALE


def test_regeneration_after_a_state_change_is_not_a_duplicate(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    left = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    provider = _always(
        ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
    )
    first = engram.generate_reasoning_proposals("tenant-a", provider=provider)
    engram.attach_evidence("tenant-a", left.id, source("London again"))
    second = engram.generate_reasoning_proposals("tenant-a", provider=provider)

    assert second.proposed == 1
    assert second.duplicates == 0
    assert second.proposals[0].id != first.proposals[0].id


def test_rejected_proposals_cannot_be_applied(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )
    proposal = report.proposals[0]

    rejected = engram.reject_proposal("tenant-a", proposal.id, reason="not a real conflict")
    assert rejected.status is ReasoningProposalStatus.REJECTED
    assert engram.reject_proposal("tenant-a", proposal.id).status is (
        ReasoningProposalStatus.REJECTED
    )

    with pytest.raises(InvalidStateError, match="rejected"):
        engram.apply_proposal("tenant-a", proposal.id)


def test_provider_failures_are_reported_without_provider_output(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))

    def explode(request: object) -> ReasoningDecision:
        raise RuntimeError("secret prompt content and api-key")

    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_provider(explode),
    )

    assert report.proposed == 0
    assert len(report.errors) == 1
    assert "RuntimeError" in report.errors[0]
    assert "secret" not in report.errors[0]
    assert "api-key" not in report.errors[0]


def test_a_provider_cannot_name_a_third_memory(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))

    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(
                verdict="supersedes",
                winner_id="mem_forged",
                loser_id="mem_other",
                rationale="forged ids",
            )
        ),
    )

    assert report.proposed == 0
    assert len(report.errors) == 1


def test_generation_does_not_hold_a_write_transaction(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))

    def write_during_inference(request: object) -> ReasoningDecision:
        engram.remember("tenant-a", "Unrelated side fact", source=Source.manual("side effect"))
        return ReasoningDecision(
            verdict="insufficient_evidence",
            rationale="not enough information",
        )

    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_provider(write_during_inference),
    )

    assert report.errors == ()
    assert engram.recall("tenant-a", "side fact", track_access=False)


def test_heuristic_provider_is_conservative(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=HeuristicReasoningProvider(),
    )
    assert report.proposed == 1
    assert report.proposals[0].verdict == "insufficient_evidence"


def test_proposals_are_tenant_scoped(
    engram: Engram,
    source: Callable[..., Source],
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )

    assert engram.proposals("tenant-b") == []
    with pytest.raises(NotFoundError, match="does not exist in tenant"):
        engram.get_proposal("tenant-b", report.proposals[0].id)


def test_link_support_and_supersession_do_not_participate_in_cycle_checks(
    engram: Engram,
) -> None:
    a = engram.remember("tenant-a", "Fact A", source=Source.manual("a"))
    b = engram.remember("tenant-a", "Fact B", source=Source.manual("b"))

    assert engram.link("tenant-a", a.id, b.id, relation=LinkRelation.SUPPORTS)
    assert engram.link("tenant-a", b.id, a.id, relation=LinkRelation.SUPPORTS)
    assert engram.link("tenant-a", a.id, b.id, relation=LinkRelation.SUPERSEDES)
    assert engram.link("tenant-a", b.id, a.id, relation=LinkRelation.SUPERSEDES)


def test_invalid_limit_is_rejected(engram: Engram) -> None:
    with pytest.raises(InvalidInputError, match="limit"):
        engram.proposals("tenant-a", limit=0)
    with pytest.raises(InvalidInputError, match="unknown proposal status"):
        engram.proposals("tenant-a", status="maybe")


def test_a_failed_apply_leaves_no_partial_resolution(
    engram: Engram,
    source: Callable[..., Source],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    report = engram.generate_reasoning_proposals(
        "tenant-a",
        provider=_always(
            ReasoningDecision(verdict="contradicts", confidence=0.6, rationale="conflict")
        ),
    )
    proposal = report.proposals[0]

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected failure")

    monkeypatch.setattr(engram, "_update_proposal_row", explode)
    with pytest.raises(RuntimeError, match="injected failure"):
        engram.apply_proposal("tenant-a", proposal.id)

    assert engram.contradictions("tenant-a") == []
    assert engram.get_proposal("tenant-a", proposal.id).status is (ReasoningProposalStatus.PENDING)
