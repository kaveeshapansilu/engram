from __future__ import annotations

from collections.abc import Callable

import pytest

from engram import (
    CycleError,
    Engram,
    InvalidInputError,
    LinkRelation,
    MemoryStatus,
    NotFoundError,
    Source,
)


def test_dependency_cascade_invalidation(engram: Engram, source: Callable[..., Source]) -> None:
    root = engram.remember("tenant-a", "The API uses Postgres 15", source=source("pg15"))
    middle = engram.remember(
        "tenant-a",
        "The billing service needs JSONB support",
        source=source("jsonb"),
    )
    leaf = engram.remember(
        "tenant-a",
        "Billing queries use the JSONB index",
        source=source("index"),
    )

    assert engram.link("tenant-a", middle.id, root.id) is True
    assert engram.link("tenant-a", leaf.id, middle.id) is True
    assert engram.link("tenant-a", leaf.id, middle.id) is False

    engram.invalidate("tenant-a", root.id, reason="Postgres 16 upgrade removed the assumption")

    assert engram.get("tenant-a", root.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", middle.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", leaf.id).status is MemoryStatus.INVALIDATED
    assert "Postgres" in (engram.get("tenant-a", middle.id).invalidation_reason or "")

    stats = engram.stats("tenant-a")
    assert stats.invalidated == 3
    assert stats.dependencies == 2


def test_invalidation_can_skip_dependents(engram: Engram, source: Callable[..., Source]) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    child = engram.remember("tenant-a", "Child fact", source=source("child"))
    engram.link("tenant-a", child.id, root.id)

    engram.invalidate("tenant-a", root.id, reason="stale", cascade=False)

    assert engram.get("tenant-a", root.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", child.id).status is MemoryStatus.ACTIVE
    assert engram.recall("tenant-a", "child")[0].memory.id == child.id


def test_dependency_cycles_are_rejected(engram: Engram, source: Callable[..., Source]) -> None:
    a = engram.remember("tenant-a", "Fact A", source=source("a"))
    b = engram.remember("tenant-a", "Fact B", source=source("b"))
    c = engram.remember("tenant-a", "Fact C", source=source("c"))

    engram.link("tenant-a", a.id, b.id)
    engram.link("tenant-a", b.id, c.id)

    with pytest.raises(CycleError):
        engram.link("tenant-a", c.id, a.id)

    assert engram.stats("tenant-a").dependencies == 2
    assert engram.link("tenant-a", a.id, c.id) is True


def test_cycle_check_still_sees_paths_into_existing_dependents(
    engram: Engram, source: Callable[..., Source]
) -> None:
    a = engram.remember("tenant-a", "Fact A", source=source("a"))
    b = engram.remember("tenant-a", "Fact B", source=source("b"))
    c = engram.remember("tenant-a", "Fact C", source=source("c"))
    engram.link("tenant-a", a.id, b.id)
    engram.link("tenant-a", b.id, c.id)

    with pytest.raises(CycleError):
        engram.link("tenant-a", c.id, b.id)


def test_self_link_is_rejected(engram: Engram, source: Callable[..., Source]) -> None:
    memory = engram.remember("tenant-a", "Fact", source=source("fact"))
    with pytest.raises(CycleError):
        engram.link("tenant-a", memory.id, memory.id)


def test_missing_link_endpoints_are_not_found(
    engram: Engram, source: Callable[..., Source]
) -> None:
    memory = engram.remember("tenant-a", "Fact", source=source("fact"))
    with pytest.raises(NotFoundError):
        engram.link("tenant-a", memory.id, "mem_missing")
    with pytest.raises(NotFoundError):
        engram.link("tenant-a", "mem_missing", memory.id)


def test_forget_invalidates_dependents_instead_of_leaving_dangling_links(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    child = engram.remember("tenant-a", "Child fact", source=source("child"))
    engram.link("tenant-a", child.id, root.id)

    engram.forget("tenant-a", root.id, reason="user request")

    with pytest.raises(NotFoundError):
        engram.get("tenant-a", root.id)
    loaded = engram.get("tenant-a", child.id)
    assert loaded.status is MemoryStatus.INVALIDATED
    assert root.id in (loaded.invalidation_reason or "")
    assert engram.stats("tenant-a").dependencies == 0
    assert engram.stats("tenant-a").invalidated == 1


def test_unlink(engram: Engram, source: Callable[..., Source]) -> None:
    parent = engram.remember("tenant-a", "Parent", source=source("parent"))
    child = engram.remember("tenant-a", "Child", source=source("child"))
    assert engram.link("tenant-a", child.id, parent.id) is True
    assert engram.unlink("tenant-a", child.id, parent.id) is True
    assert engram.unlink("tenant-a", child.id, parent.id) is False
    assert engram.stats("tenant-a").dependencies == 0

    engram.invalidate("tenant-a", parent.id, reason="stale")
    assert engram.get("tenant-a", child.id).status is MemoryStatus.ACTIVE


def test_contradiction_resolution(engram: Engram, source: Callable[..., Source]) -> None:
    old = engram.remember("tenant-a", "Alice lives in London", source=source("London"))
    new = engram.remember("tenant-a", "Alice lives in Berlin", source=source("Berlin"))
    dependent = engram.remember(
        "tenant-a", "Alice's timezone is Europe/London", source=source("timezone")
    )
    engram.link("tenant-a", dependent.id, old.id)
    assert engram.link("tenant-a", old.id, new.id, relation=LinkRelation.CONTRADICTS)

    contradictions = engram.contradictions("tenant-a")
    assert len(contradictions) == 1
    assert {contradictions[0].left.id, contradictions[0].right.id} == {old.id, new.id}
    assert engram.stats("tenant-a").unresolved_contradictions == 1

    resolution = engram.resolve_contradiction(
        "tenant-a",
        old.id,
        new.id,
        winner_id=new.id,
        reason="Alice moved in 2026",
    )

    assert resolution.winner.id == new.id
    assert resolution.loser.id == old.id
    assert resolution.loser.status is MemoryStatus.SUPERSEDED
    assert old.id in resolution.invalidated_ids
    assert dependent.id in resolution.invalidated_ids
    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", new.id).status is MemoryStatus.ACTIVE
    assert engram.contradictions("tenant-a") == []
    assert len(engram.contradictions("tenant-a", include_resolved=True)) == 1
    assert engram.stats("tenant-a").unresolved_contradictions == 0


def test_contradiction_requires_link_and_active_sides(
    engram: Engram, source: Callable[..., Source]
) -> None:
    a = engram.remember("tenant-a", "Fact A", source=source("a"))
    b = engram.remember("tenant-a", "Fact B", source=source("b"))

    with pytest.raises(NotFoundError):
        engram.resolve_contradiction("tenant-a", a.id, b.id, winner_id=a.id)

    engram.link("tenant-a", a.id, b.id, relation="contradicts")
    engram.invalidate("tenant-a", b.id, reason="stale")
    from engram import InvalidStateError

    with pytest.raises(InvalidStateError, match="active"):
        engram.resolve_contradiction("tenant-a", a.id, b.id, winner_id=a.id)


def test_winner_must_be_one_of_the_pair(engram: Engram, source: Callable[..., Source]) -> None:
    a = engram.remember("tenant-a", "Fact A", source=source("a"))
    b = engram.remember("tenant-a", "Fact B", source=source("b"))
    c = engram.remember("tenant-a", "Fact C", source=source("c"))
    engram.link("tenant-a", a.id, b.id, relation="contradicts")

    with pytest.raises(InvalidInputError):
        engram.resolve_contradiction("tenant-a", a.id, b.id, winner_id=c.id)


def test_dependent_survives_when_another_parent_is_still_active(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    left = engram.remember("tenant-a", "Left branch", source=source("left"))
    right = engram.remember("tenant-a", "Right branch", source=source("right"))
    leaf = engram.remember("tenant-a", "Leaf fact", source=source("leaf"))
    engram.link("tenant-a", left.id, root.id)
    engram.link("tenant-a", leaf.id, left.id)
    engram.link("tenant-a", leaf.id, right.id)

    engram.invalidate("tenant-a", root.id, reason="root is stale")

    assert engram.get("tenant-a", left.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", right.id).status is MemoryStatus.ACTIVE
    assert engram.get("tenant-a", leaf.id).status is MemoryStatus.ACTIVE
    audit = engram.audit("tenant-a", memory_id=leaf.id)
    assert any(event.action == "dependency.retained" for event in audit)


def test_support_edge_is_an_alternative_justification(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    dependent = engram.remember("tenant-a", "Dependent fact", source=source("dependent"))
    supporter = engram.remember("tenant-a", "Independent support", source=source("support"))
    engram.link("tenant-a", dependent.id, root.id)
    engram.link("tenant-a", supporter.id, dependent.id, relation=LinkRelation.SUPPORTS)

    engram.invalidate("tenant-a", root.id, reason="root is stale")

    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.ACTIVE
    assert engram.get("tenant-a", supporter.id).status is MemoryStatus.ACTIVE


def test_an_inactive_supporter_does_not_keep_a_dependent(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    dependent = engram.remember("tenant-a", "Dependent fact", source=source("dependent"))
    supporter = engram.remember("tenant-a", "Support", source=source("support"))
    engram.link("tenant-a", dependent.id, root.id)
    engram.link("tenant-a", supporter.id, dependent.id, relation=LinkRelation.SUPPORTS)
    engram.invalidate("tenant-a", supporter.id, reason="support withdrawn")

    engram.invalidate("tenant-a", root.id, reason="root is stale")

    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.INVALIDATED


def test_retention_propagates_to_dependents_of_a_retained_memory(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    child = engram.remember("tenant-a", "Child fact", source=source("child"))
    grandchild = engram.remember("tenant-a", "Grandchild fact", source=source("grandchild"))
    other = engram.remember("tenant-a", "Other parent", source=source("other"))
    engram.link("tenant-a", child.id, root.id)
    engram.link("tenant-a", child.id, other.id)
    engram.link("tenant-a", grandchild.id, child.id)

    engram.invalidate("tenant-a", root.id, reason="root is stale")

    assert engram.get("tenant-a", child.id).status is MemoryStatus.ACTIVE
    assert engram.get("tenant-a", grandchild.id).status is MemoryStatus.ACTIVE
    assert any(
        event.action == "dependency.retained"
        for event in engram.audit("tenant-a", memory_id=grandchild.id)
    )


def test_removing_the_last_support_retires_the_dependent_on_reassessment(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    dependent = engram.remember("tenant-a", "Dependent fact", source=source("dependent"))
    supporter = engram.remember("tenant-a", "Support", source=source("support"))
    engram.link("tenant-a", dependent.id, root.id)
    engram.link("tenant-a", supporter.id, dependent.id, relation=LinkRelation.SUPPORTS)
    engram.invalidate("tenant-a", root.id, reason="root is stale", cascade=False)

    assert engram.unlink("tenant-a", supporter.id, dependent.id, relation=LinkRelation.SUPPORTS)
    report = engram.reassess_dependents("tenant-a", root.id)

    assert report.retired == (dependent.id,)
    assert engram.get("tenant-a", dependent.id).status is MemoryStatus.INVALIDATED


def test_reassess_dependents_repairs_a_skipped_cascade(
    engram: Engram, source: Callable[..., Source]
) -> None:
    root = engram.remember("tenant-a", "Root fact", source=source("root"))
    unsupported = engram.remember("tenant-a", "Unsupported child", source=source("child"))
    supported = engram.remember("tenant-a", "Supported child", source=source("child2"))
    other = engram.remember("tenant-a", "Other parent", source=source("other"))
    engram.link("tenant-a", unsupported.id, root.id)
    engram.link("tenant-a", supported.id, root.id)
    engram.link("tenant-a", supported.id, other.id)

    engram.invalidate("tenant-a", root.id, reason="root is stale", cascade=False)
    assert engram.get("tenant-a", unsupported.id).status is MemoryStatus.ACTIVE

    report = engram.reassess_dependents("tenant-a", root.id)

    assert report.retired == (unsupported.id,)
    assert report.retained == (supported.id,)
    assert report.retained_by[supported.id] == (other.id,)
    assert engram.get("tenant-a", unsupported.id).status is MemoryStatus.INVALIDATED
    assert engram.get("tenant-a", supported.id).status is MemoryStatus.ACTIVE
