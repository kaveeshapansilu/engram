from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from engram import (
    ConflictError,
    Engram,
    InvalidStateError,
    MaintenanceAction,
    MaintenanceProposalStatus,
    MemoryKind,
    MemoryPatch,
    MemoryStatus,
    NotFoundError,
    RetentionPolicy,
    Source,
)


def _at(year: int) -> datetime:
    return datetime(year, 1, 1, tzinfo=UTC)


def test_default_policy_does_nothing_to_healthy_memories(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember("tenant-a", "The office is in Shoreditch", source=source("office"))

    report = engram.generate_maintenance_proposals("tenant-a", dry_run=True)

    assert report.generated == 0
    assert report.items == ()


def test_expiry_is_a_dry_run_until_applied(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember(
        "tenant-a",
        "The standup is at 09:30",
        source=source("standup"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )

    preview = engram.generate_maintenance_proposals("tenant-a", dry_run=True)

    assert preview.dry_run is True
    assert preview.generated == 1
    assert preview.items[0].action is MaintenanceAction.EXPIRE
    assert engram.get("tenant-a", memory.id).status is MemoryStatus.ACTIVE
    assert engram.maintenance_proposals("tenant-a") == []

    report = engram.generate_maintenance_proposals("tenant-a")
    application = engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    assert application.proposal.status is MaintenanceProposalStatus.APPLIED
    assert application.invalidated_ids == (memory.id,)
    retired = engram.get("tenant-a", memory.id)
    assert retired.status is MemoryStatus.INVALIDATED
    assert retired.version == 2


def test_a_protected_memory_is_not_archived(engram: Engram, source: Callable[..., Source]) -> None:
    engram.remember(
        "tenant-a",
        "The deploy key rotation runbook",
        source=source("runbook"),
        kind=MemoryKind.PROCEDURAL,
        occurred_at=_at(2020),
    )
    important = engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing"),
        importance=0.95,
        occurred_at=_at(2020),
    )

    report = engram.generate_maintenance_proposals(
        "tenant-a",
        policy=RetentionPolicy(archive_after_days=1),
        dry_run=True,
    )

    assert report.generated == 0
    assert report.protected == 2
    assert engram.get("tenant-a", important.id).status is MemoryStatus.ACTIVE


def test_archive_is_reversible(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember(
        "tenant-a",
        "Old release notes",
        source=source("notes"),
        occurred_at=_at(2020),
        importance=0.2,
    )
    policy = RetentionPolicy(archive_after_days=1)
    report = engram.generate_maintenance_proposals("tenant-a", policy=policy)
    engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    assert engram.get("tenant-a", memory.id).status is MemoryStatus.INVALIDATED

    restored = engram.restore("tenant-a", memory.id)

    assert restored.status is MemoryStatus.ACTIVE
    assert restored.version == 3
    assert restored.invalidation_reason is None
    assert len(engram.history("tenant-a", memory.id)) == 3


def test_hard_delete_requires_the_policy_and_invalidates_dependents(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember(
        "tenant-a",
        "The old vendor API is retired",
        source=source("vendor"),
        importance=0.2,
    )
    dependent = engram.remember(
        "tenant-a",
        "The importer still calls the vendor API",
        source=source("importer"),
        importance=0.2,
    )
    engram.link("tenant-a", dependent.id, root.id)
    engram.invalidate("tenant-a", root.id, reason="archived")

    without_delete = engram.generate_maintenance_proposals(
        "tenant-a",
        policy=RetentionPolicy(forget_after_days=0),
    )
    assert without_delete.generated == 0

    report = engram.generate_maintenance_proposals(
        "tenant-a",
        policy=RetentionPolicy(allow_hard_delete=True, forget_after_days=0),
    )
    engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    with pytest.raises(NotFoundError):
        engram.get("tenant-a", root.id)
    with pytest.raises(NotFoundError):
        engram.evidence("tenant-a", root.id)
    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.INVALIDATED


def test_hard_delete_refuses_a_memory_that_became_protected(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "A note", source=source("note"), importance=0.2)
    engram.invalidate("tenant-a", memory.id, reason="archived")
    report = engram.generate_maintenance_proposals(
        "tenant-a",
        policy=RetentionPolicy(allow_hard_delete=True, forget_after_days=0),
    )
    import sqlite3

    conn = sqlite3.connect(engram.path)
    try:
        conn.execute("UPDATE memories SET importance = 0.95 WHERE id = ?", (memory.id,))
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(InvalidStateError, match="protected"):
        engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    assert (
        engram.get_maintenance_proposal("tenant-a", report.proposals[0].id).status
        is MaintenanceProposalStatus.PENDING
    )


def test_a_changed_memory_makes_a_maintenance_proposal_stale(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "The standup is at 09:30",
        source=source("standup"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )
    report = engram.generate_maintenance_proposals("tenant-a")
    engram.revise("tenant-a", memory.id, MemoryPatch(importance=0.4))

    with pytest.raises(ConflictError, match="stale"):
        engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    assert (
        engram.get_maintenance_proposal("tenant-a", report.proposals[0].id).status
        is MaintenanceProposalStatus.STALE
    )


def test_maintenance_is_idempotent_and_rejectable(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "The standup is at 09:30",
        source=source("standup"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )
    first = engram.generate_maintenance_proposals("tenant-a")
    second = engram.generate_maintenance_proposals("tenant-a")

    assert first.generated == 1
    assert second.generated == 1
    assert second.duplicates == 1
    assert second.proposals == ()
    assert len(engram.maintenance_proposals("tenant-a")) == 1

    proposal = engram.reject_maintenance_proposal(
        "tenant-a", first.proposals[0].id, reason="not yet"
    )
    assert proposal.status is MaintenanceProposalStatus.REJECTED
    with pytest.raises(InvalidStateError):
        engram.apply_maintenance_proposal("tenant-a", first.proposals[0].id)


def test_duplicate_merge_keeps_every_piece_of_evidence(
    engram: Engram, source: Callable[..., Source]
) -> None:
    first = engram.remember(
        "tenant-a", "Billing deploys on Friday", source=source("one", source_id="s1")
    )
    engram.attach_evidence("tenant-a", first.id, source("two", source_id="s2"))
    second = engram.remember(
        "tenant-a", "billing  deploys on friday", source=source("three", source_id="s3")
    )

    report = engram.generate_maintenance_proposals(
        "tenant-a", policy=RetentionPolicy(allow_merges=True)
    )
    proposal = report.proposals[0]
    assert proposal.memory_ids == (first.id, second.id)

    application = engram.apply_maintenance_proposal("tenant-a", proposal.id)

    assert application.merged_ids == (second.id,)
    evidence = engram.evidence("tenant-a", first.id)
    assert {row.source_id for row in evidence} == {"s1", "s2", "s3"}
    retired = engram.get("tenant-a", second.id)
    assert retired.status is MemoryStatus.INVALIDATED
    assert retired.superseded_by == first.id
    assert engram.explain("tenant-a", first.id).supersedes[0].id == second.id


def test_merge_is_blocked_by_an_explicit_contradiction(
    engram: Engram, source: Callable[..., Source]
) -> None:
    first = engram.remember("tenant-a", "Billing deploys on Friday", source=source("one"))
    second = engram.remember("tenant-a", "Billing deploys on Friday", source=source("two"))
    engram.link("tenant-a", first.id, second.id, relation="contradicts")

    report = engram.generate_maintenance_proposals(
        "tenant-a", policy=RetentionPolicy(allow_merges=True)
    )

    assert report.generated == 0


def test_merge_repoints_dependents_to_the_survivor(
    engram: Engram, source: Callable[..., Source]
) -> None:
    survivor = engram.remember("tenant-a", "Billing deploys on Friday", source=source("one"))
    loser = engram.remember("tenant-a", "Billing deploys on Friday", source=source("two"))
    dependent = engram.remember("tenant-a", "The runbook mentions Friday", source=source("three"))
    engram.link("tenant-a", dependent.id, loser.id)

    report = engram.generate_maintenance_proposals(
        "tenant-a", policy=RetentionPolicy(allow_merges=True)
    )
    engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    explanation = engram.explain("tenant-a", dependent.id)
    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.ACTIVE
    assert survivor.id in {memory.id for memory in explanation.depends_on}


def test_summary_keeps_quotes_and_is_marked_unverified(
    engram: Engram, source: Callable[..., Source]
) -> None:
    for index in range(3):
        engram.remember(
            "tenant-a",
            f"Deploy step {index}",
            source=source(f"deploy quote {index}", source_id=f"runbook-{index}"),
            tags=("deploy",),
        )

    report = engram.generate_maintenance_proposals(
        "tenant-a", policy=RetentionPolicy(allow_summaries=True)
    )
    proposal = report.proposals[0]
    application = engram.apply_maintenance_proposal("tenant-a", proposal.id)

    assert application.created_id is not None
    summary = engram.get("tenant-a", application.created_id)
    assert summary.metadata["derived"] == "summary"
    assert summary.metadata["verified"] is False
    assert summary.confidence == 0.0
    assert {row.quote for row in engram.evidence("tenant-a", summary.id)} == {
        "deploy quote 0",
        "deploy quote 1",
        "deploy quote 2",
    }
    explanation = engram.explain("tenant-a", summary.id)
    assert {memory.id for memory in explanation.depends_on} == set(proposal.memory_ids)


def test_forgetting_a_source_removes_the_derived_summary(
    engram: Engram, source: Callable[..., Source]
) -> None:
    for index in range(3):
        engram.remember(
            "tenant-a",
            f"Deploy step {index}",
            source=source(f"deploy quote {index}", source_id=f"runbook-{index}"),
            tags=("deploy",),
        )
    report = engram.generate_maintenance_proposals(
        "tenant-a", policy=RetentionPolicy(allow_summaries=True)
    )
    application = engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)
    assert application.created_id is not None
    summary_id = application.created_id
    source_id = report.proposals[0].memory_ids[0]

    engram.forget("tenant-a", source_id, reason="source withdrawn")

    with pytest.raises(NotFoundError):
        engram.get("tenant-a", summary_id)
    forgotten = [
        event
        for event in engram.audit("tenant-a")
        if event.action == "memory.forgotten" and event.memory_id == source_id
    ]
    assert len(forgotten) == 1
    assert summary_id in forgotten[0].detail["derived_summaries"]


def test_summaries_are_not_summarized_again(engram: Engram, source: Callable[..., Source]) -> None:
    for index in range(3):
        engram.remember(
            "tenant-a",
            f"Deploy step {index}",
            source=source(f"deploy quote {index}", source_id=f"runbook-{index}"),
            tags=("deploy",),
        )
    policy = RetentionPolicy(allow_summaries=True)
    report = engram.generate_maintenance_proposals("tenant-a", policy=policy)
    engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    again = engram.generate_maintenance_proposals("tenant-a", policy=policy)

    assert again.generated == 0


def test_health_reports_the_states_maintenance_cares_about(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "Expired note",
        source=source("expired"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )
    engram.remember("tenant-a", "Duplicate fact", source=source("dup-one"))
    engram.remember("tenant-a", "Duplicate fact", source=source("dup-two"))
    parent = engram.remember("tenant-a", "Parent", source=source("parent"))
    child = engram.remember("tenant-a", "Child", source=source("child"))
    engram.link("tenant-a", child.id, parent.id)
    engram.invalidate("tenant-a", parent.id, reason="gone", cascade=False)
    engram.remember("tenant-a", "Important fact", source=source("important"), importance=0.9)

    health = engram.health("tenant-a")

    assert health.expired_active == 1
    assert health.duplicate_groups == 1
    assert health.stale_dependents == 1
    assert health.protected_active == 1
    assert health.active == 5


def test_assess_reports_support_and_protection(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "The billing database is in eu-west-1",
        source=source("billing", kind="tool"),
        importance=0.9,
        occurred_at=datetime.now(UTC) - timedelta(days=10),
    )
    engram.attach_evidence("tenant-a", memory.id, source("billing again", kind="web"))

    assessment = engram.assess("tenant-a", memory.id)

    assert assessment.importance == 0.9
    assert 0.0 < assessment.freshness < 1.0
    assert assessment.evidence_count == 2
    assert assessment.best_trust == "tool"
    assert assessment.protected is True
    assert "importance" in assessment.protection_reasons


def test_run_maintenance_is_a_dry_run_by_default(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "Expired note",
        source=source("expired"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )

    preview = engram.run_maintenance("tenant-a")

    assert preview.dry_run is True
    assert preview.generated == 1
    assert engram.maintenance_proposals("tenant-a") == []

    applied = engram.run_maintenance("tenant-a", dry_run=False)

    assert len(applied.applied) == 1
    assert applied.errors == ()
    assert engram.run_maintenance("tenant-a").generated == 0


def test_maintenance_is_bounded_by_the_policy(
    engram: Engram, source: Callable[..., Source]
) -> None:
    for index in range(3):
        engram.remember(
            "tenant-a",
            f"Expired note {index}",
            source=source(f"expired {index}"),
            expires_at=datetime.now(UTC) - timedelta(days=1),
        )

    preview = engram.run_maintenance("tenant-a", policy=RetentionPolicy(max_actions=2))

    assert preview.generated == 2


def test_concurrent_maintenance_generation_keeps_one_proposal(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from engram import Engram as Instance

    path = tmp_path / "memory.db"
    first = Instance(path)
    second = Instance(path)
    barrier = Barrier(2)
    try:
        seed = first.remember(
            "tenant-a",
            "Expired note",
            source=Source(kind="conversation", id="note", quote="Expired note"),
            expires_at=datetime.now(UTC) - timedelta(days=1),
        )
        assert seed.status is MemoryStatus.ACTIVE

        def worker(instance: Instance) -> int:
            barrier.wait()
            return instance.generate_maintenance_proposals("tenant-a").proposals.__len__()

        with ThreadPoolExecutor(max_workers=2) as executor:
            created = list(executor.map(worker, (first, second)))
    finally:
        first.close()
        second.close()

    with Instance(path) as instance:
        proposals = instance.maintenance_proposals("tenant-a")
        assert len(proposals) == 1
        assert sum(created) == 1


def test_maintenance_respects_tenant_isolation(
    engram: Engram, source: Callable[..., Source]
) -> None:
    engram.remember(
        "tenant-a",
        "The standup is at 09:30",
        source=source("standup"),
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )
    proposal = engram.generate_maintenance_proposals("tenant-a").proposals[0]

    assert engram.maintenance_proposals("tenant-b") == []
    with pytest.raises(NotFoundError):
        engram.get_maintenance_proposal("tenant-b", proposal.id)
    with pytest.raises(NotFoundError):
        engram.apply_maintenance_proposal("tenant-b", proposal.id)


def test_maintenance_hard_delete_leaves_a_content_hash_in_the_audit(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember(
        "tenant-a",
        "The retired vendor key ends in 4242",
        source=source("vendor key ends 4242"),
        importance=0.2,
    )
    engram.invalidate("tenant-a", memory.id, reason="archived")
    report = engram.generate_maintenance_proposals(
        "tenant-a",
        policy=RetentionPolicy(allow_hard_delete=True, forget_after_days=0),
    )

    engram.apply_maintenance_proposal("tenant-a", report.proposals[0].id)

    forgotten = [
        event
        for event in engram.audit("tenant-a")
        if event.action == "memory.forgotten" and event.memory_id == memory.id
    ]
    assert len(forgotten) == 1
    assert forgotten[0].detail["content_sha256"]
    assert "4242" not in json.dumps(forgotten[0].detail)
