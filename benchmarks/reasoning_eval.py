"""Synthetic evaluation of contradiction candidates, decisions and supersession.

The fixture is small and labelled by hand. It measures four separate things, and
keeps them separate on purpose:

- candidate generation: which pairs of memories are even shown to a provider
- decision quality of the deterministic heuristic provider
- an oracle upper bound that exercises the proposal and apply pipeline
- retrieval behaviour before and after an explicit supersession

The oracle is not a model and is not evidence that a model works. It exists to
show that a correct decision, once made, is applied without corrupting history.
No threshold here was tuned after seeing these numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from engram import (
    CallableReasoningProvider,
    ConflictError,
    Engram,
    HeuristicReasoningProvider,
    ReasoningDecision,
    ReasoningProposalStatus,
    ReasoningRequest,
    Source,
    __version__,
    generate_candidates,
)
from engram.models import Memory

CONFLICT = "conflict"
CONSISTENT = "consistent"


@dataclass(frozen=True)
class EvalMemory:
    key: str
    content: str
    occurred_at: datetime
    valid_from: datetime | None = None
    valid_to: datetime | None = None


@dataclass(frozen=True)
class LabeledPair:
    left: str
    right: str
    label: str
    note: str = ""
    candidate_expected: bool = False


def _at(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _memories() -> list[EvalMemory]:
    return [
        EvalMemory(
            "alice-london",
            "Alice lives in London",
            _at(2024),
            valid_from=_at(2024),
        ),
        EvalMemory(
            "alice-berlin",
            "Alice lives in Berlin",
            _at(2025),
            valid_from=_at(2025),
        ),
        EvalMemory(
            "rate-100",
            "The API rate limit is 100 requests per minute",
            _at(2024),
            valid_from=_at(2024),
        ),
        EvalMemory(
            "rate-500",
            "The API rate limit is 500 requests per minute",
            _at(2025),
            valid_from=_at(2025),
        ),
        EvalMemory(
            "rate-100-reworded",
            "The API rate limit is 100 requests each minute",
            _at(2024),
            valid_from=_at(2024),
        ),
        EvalMemory(
            "service-on",
            "The billing service is enabled",
            _at(2024),
            valid_from=_at(2024),
        ),
        EvalMemory(
            "service-off",
            "The billing service is disabled",
            _at(2025),
            valid_from=_at(2025),
        ),
        EvalMemory(
            "deploy-thursday",
            "The production deploy window is Thursday at 16:00 UTC",
            _at(2024),
            valid_from=_at(2024),
        ),
        EvalMemory(
            "deploy-friday",
            "The production deploy window is Friday at 14:00 UTC",
            _at(2025),
            valid_from=_at(2025),
        ),
        EvalMemory(
            "office-old",
            "The office is in Shoreditch",
            _at(2024),
            valid_from=_at(2024),
            valid_to=_at(2026),
        ),
        EvalMemory(
            "office-new",
            "The office moved to Camden in 2026",
            _at(2026),
            valid_from=_at(2026),
        ),
        EvalMemory("k8s", "The Kubernetes cluster runs in eu-west-1", _at(2024)),
        EvalMemory("oncall", "The on-call rotation hands over every Monday", _at(2024)),
        EvalMemory(
            "dashboard",
            "The billing dashboard is a Grafana board owned by observability",
            _at(2024),
        ),
        EvalMemory(
            "staging",
            "The staging billing service deploys to Render for preview builds",
            _at(2024),
        ),
    ]


def _pairs() -> list[LabeledPair]:
    return [
        LabeledPair(
            "alice-london",
            "alice-berlin",
            CONFLICT,
            "same subject, different city, different validity start",
            candidate_expected=True,
        ),
        LabeledPair(
            "rate-100", "rate-500", CONFLICT, "numeric value differs", candidate_expected=True
        ),
        LabeledPair(
            "rate-100",
            "rate-100-reworded",
            CONSISTENT,
            "paraphrase of the same claim",
            candidate_expected=True,
        ),
        LabeledPair(
            "rate-500",
            "rate-100-reworded",
            CONSISTENT,
            "paraphrase plus a numeric difference",
            candidate_expected=True,
        ),
        LabeledPair(
            "service-on", "service-off", CONFLICT, "negation differs", candidate_expected=True
        ),
        LabeledPair(
            "deploy-thursday",
            "deploy-friday",
            CONFLICT,
            "same subject, different day and time",
            candidate_expected=True,
        ),
    ]


def _key_by_id(ids: dict[str, Memory]) -> dict[str, str]:
    return {memory.id: key for key, memory in ids.items()}


def _pair_key(left_id: str, right_id: str, ids: dict[str, Memory]) -> tuple[str, str]:
    keys = _key_by_id(ids)
    return cast(tuple[str, str], tuple(sorted((keys[left_id], keys[right_id]))))


def _pair_index() -> dict[tuple[str, str], LabeledPair]:
    return {
        cast(tuple[str, str], tuple(sorted((pair.left, pair.right)))): pair for pair in _pairs()
    }


def _insert(engram: Engram, memories: Sequence[EvalMemory]) -> dict[str, Memory]:
    inserted: dict[str, Memory] = {}
    for item in memories:
        inserted[item.key] = engram.remember(
            "eval",
            item.content,
            source=Source(kind="import", id=f"eval:{item.key}", quote=item.content),
            occurred_at=item.occurred_at,
            valid_from=item.valid_from,
            valid_to=item.valid_to,
        )
    return inserted


def _candidate_report(
    memories: Sequence[Memory],
    ids: dict[str, Memory],
    *,
    max_candidates: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    candidates = generate_candidates(memories, max_candidates=max_candidates)
    elapsed_ms = (time.perf_counter() - started) * 1_000
    labelled = {tuple(sorted((pair.left, pair.right))): pair for pair in _pairs()}
    generated = [_pair_key(item.left.id, item.right.id, ids) for item in candidates]
    generated_set = set(generated)
    conflicts = {key for key, pair in labelled.items() if pair.label == CONFLICT}
    expected_generated = {key for key, pair in labelled.items() if pair.candidate_expected}
    true_positives = len(generated_set & expected_generated)
    precision = true_positives / len(generated_set) if generated_set else 0.0
    recall = true_positives / len(expected_generated) if expected_generated else 0.0
    rows = []
    for candidate, key in zip(candidates, generated, strict=True):
        label = labelled.get(key)
        rows.append(
            {
                "pair": list(key),
                "label": label.label if label else "unlabelled",
                "score": candidate.score,
                "shared_terms": list(candidate.shared_terms),
                "differing_terms": list(candidate.differing_terms),
                "reasons": list(candidate.reasons),
            }
        )
    return {
        "generated": len(candidates),
        "expected": len(expected_generated),
        "conflict_pairs": len(conflicts),
        "conflict_pairs_found": len(generated_set & conflicts),
        "true_positives": true_positives,
        "false_positives": sorted(generated_set - expected_generated),
        "false_negatives": sorted(expected_generated - generated_set),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "latency_ms": round(elapsed_ms, 3),
        "rows": rows,
    }


def _heuristic_report(
    memories: Sequence[Memory],
    ids: dict[str, Memory],
) -> dict[str, Any]:
    provider = HeuristicReasoningProvider()
    labelled = {tuple(sorted((pair.left, pair.right))): pair for pair in _pairs()}
    rows: list[dict[str, Any]] = []
    true_positive = false_positive = false_negative = true_negative = 0
    for candidate in generate_candidates(memories):
        request = ReasoningRequest(
            tenant_id="eval",
            left=candidate.left,
            right=candidate.right,
            candidate_reasons=candidate.reasons,
        )
        decision = provider.propose(request)
        key = _pair_key(candidate.left.id, candidate.right.id, ids)
        pair = labelled.get(key)
        expected = pair.label if pair else "unlabelled"
        predicted = CONFLICT if decision.verdict in ("contradicts", "supersedes") else CONSISTENT
        if expected == CONFLICT and predicted == CONFLICT:
            true_positive += 1
        elif expected == CONSISTENT and predicted == CONFLICT:
            false_positive += 1
        elif expected == CONFLICT and predicted == CONSISTENT:
            false_negative += 1
        elif expected == CONSISTENT:
            true_negative += 1
        rows.append(
            {
                "pair": list(key),
                "expected": expected,
                "predicted": predicted,
                "verdict": decision.verdict,
                "rationale": decision.rationale,
            }
        )
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    return {
        "provider": provider.name,
        "model": provider.model,
        "conflicts_expected": true_positive + false_negative,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "true_negatives": true_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "rows": rows,
    }


def _oracle_provider(
    ids: dict[str, Memory], labelled: dict[tuple[str, str], LabeledPair]
) -> CallableReasoningProvider:
    def propose(request: ReasoningRequest) -> ReasoningDecision:
        key = _pair_key(request.left.id, request.right.id, ids)
        pair = labelled.get(key)
        if pair is None or pair.label == CONSISTENT:
            return ReasoningDecision(
                verdict="consistent",
                rationale="the labelled pair makes the same claim",
            )
        if key == ("deploy-friday", "deploy-thursday"):
            winner_key, loser_key = key
            return ReasoningDecision(
                verdict="supersedes",
                winner_id=ids[winner_key].id,
                loser_id=ids[loser_key].id,
                confidence=1.0,
                rationale="oracle label: the newer deploy window replaces the older one",
            )
        return ReasoningDecision(
            verdict="contradicts",
            confidence=1.0,
            rationale="oracle label: the pair disagrees",
        )

    return CallableReasoningProvider(name="oracle", model="labels-v1", propose=propose)


def _office_ids(engram: Engram, **kwargs: Any) -> list[str]:
    return [
        result.memory.id for result in engram.recall("eval", "office", track_access=False, **kwargs)
    ]


def _temporal_report(engram: Engram, ids: dict[str, Memory]) -> dict[str, Any]:
    current = _office_ids(engram)
    historical = _office_ids(engram, as_of=_at(2025), include_inactive=True)
    diagnostics = engram.recall_with_diagnostics(
        "eval", "office", as_of=_at(2025), include_inactive=True
    ).diagnostics
    return {
        "current_ids": current,
        "current_forbidden_old": ids["office-old"].id in current,
        "current_relevant_new": ids["office-new"].id in current,
        "as_of_2025_ids": historical,
        "as_of_2025_old_only": historical == [ids["office-old"].id],
        "old_versions": len(engram.history("eval", ids["office-old"].id)),
        "diagnostics": {
            "as_of": diagnostics.as_of.isoformat() if diagnostics.as_of else None,
        },
    }


def _no_validity_report() -> dict[str, Any]:
    """The pre-M3 case: two active claims with no validity window."""
    with (
        tempfile.TemporaryDirectory(prefix="engram-reasoning-") as directory,
        Engram(Path(directory) / "novalidity.db") as engram,
    ):
        old = engram.remember(
            "eval",
            "The office is in Shoreditch",
            source=Source.manual("legacy office note"),
            occurred_at=_at(2024),
        )
        new = engram.remember(
            "eval",
            "The office moved to Camden",
            source=Source.manual("new office note"),
            occurred_at=_at(2026),
        )
        before = _office_ids(engram)
        engram.supersede("eval", new.id, old.id, reason="the office moved")
        after = _office_ids(engram)
        historical = _office_ids(engram, as_of=_at(2024), include_inactive=True)
        return {
            "forbidden_old_before": old.id in before,
            "returned_before": len(before),
            "forbidden_old_after": old.id in after,
            "returned_after": len(after),
            "historical_is_old": historical == [old.id],
            "old_status": engram.get("eval", old.id).status.value,
            "old_superseded_by": engram.get("eval", old.id).superseded_by == new.id,
        }


def _run_proposals(
    engram: Engram, provider: CallableReasoningProvider, ids: dict[str, str]
) -> dict[str, Any]:
    started = time.perf_counter()
    report = engram.generate_reasoning_proposals("eval", provider=provider)
    generated_ms = (time.perf_counter() - started) * 1_000
    applied = 0
    stale = 0
    supersessions = 0
    contradictions = 0
    started = time.perf_counter()
    # Candidate generation walks a set of ids, and proposal ids are random
    # UUIDs. Applying in that order makes the stale count depend on the hash
    # seed. Sort by the fixture key so the benchmark output is reproducible.
    key_by_id = {memory.id: key for key, memory in ids.items()}
    ordered = sorted(
        report.proposals,
        key=lambda proposal: (
            key_by_id.get(proposal.left_id, proposal.left_id),
            key_by_id.get(proposal.right_id, proposal.right_id),
        ),
    )
    for proposal in ordered:
        try:
            application = engram.apply_proposal("eval", proposal.id)
        except ConflictError:
            # Applying an earlier proposal can legitimately move a memory that a
            # later proposal was generated from. Count it instead of hiding it.
            stale += 1
            continue
        applied += 1
        if application.resolution is not None:
            supersessions += 1
        if application.contradiction_created:
            contradictions += 1
    apply_ms = (time.perf_counter() - started) * 1_000
    pending = len(engram.proposals("eval", status=ReasoningProposalStatus.PENDING))
    return {
        "memories_scanned": report.memories_scanned,
        "candidates": report.candidates,
        "proposed": report.proposed,
        "errors": list(report.errors),
        "applied": applied,
        "stale": stale,
        "supersessions": supersessions,
        "contradictions_created": contradictions,
        "pending_after_apply": pending,
        "stored_contradictions": len(engram.contradictions("eval")),
        "generated_ms": round(generated_ms, 3),
        "apply_ms": round(apply_ms, 3),
    }


def run() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="engram-reasoning-") as directory:
        database = Path(directory) / "reasoning.db"
        with Engram(database) as engram:
            ids = _insert(engram, _memories())
            memories = [engram.get("eval", ids[item.key].id) for item in _memories()]
            candidates = _candidate_report(memories, ids, max_candidates=50)
            heuristic = _heuristic_report(memories, ids)
            proposals = _run_proposals(engram, _oracle_provider(ids, _pair_index()), ids)
            temporal = _temporal_report(engram, ids)
            stats = engram.stats("eval").model_dump(mode="json")

    return {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "config": {
            "memories": len(_memories()),
            "labelled_pairs": len(_pairs()),
        },
        "candidates": candidates,
        "heuristic": heuristic,
        "proposals": proposals,
        "temporal": temporal,
        "no_validity": _no_validity_report(),
        "stats": stats,
    }


def _print_report(report: dict[str, Any]) -> None:
    environment = report["environment"]
    print(
        f"Engram {environment['engram']} on Python {environment['python']}, "
        f"{environment['platform']}"
    )
    candidates = report["candidates"]
    print(
        f"candidates: generated {candidates['generated']}, expected {candidates['expected']}, "
        f"TP {candidates['true_positives']}, precision {candidates['precision']:.1%}, "
        f"recall {candidates['recall']:.1%}, {candidates['latency_ms']:.3f} ms"
    )
    print(f"  conflict pairs: {candidates['conflict_pairs_found']}/{candidates['conflict_pairs']}")
    for key in candidates["false_positives"]:
        print(f"  candidate false positive: {key}")
    for key in candidates["false_negatives"]:
        print(f"  candidate false negative: {key}")
    heuristic = report["heuristic"]
    print(
        f"heuristic decision: precision {heuristic['precision']:.1%}, "
        f"recall {heuristic['recall']:.1%}, "
        f"{heuristic['true_positives']} TP / {heuristic['false_positives']} FP / "
        f"{heuristic['false_negatives']} FN"
    )
    proposals = report["proposals"]
    print(
        f"oracle pipeline: {proposals['proposed']} proposals, {proposals['applied']} applied, "
        f"{proposals['supersessions']} supersessions, "
        f"{proposals['contradictions_created']} contradictions, "
        f"pending {proposals['pending_after_apply']}, errors {len(proposals['errors'])}"
    )
    print(f"  candidate {proposals['generated_ms']:.3f} ms, apply {proposals['apply_ms']:.3f} ms")
    temporal = report["temporal"]
    print(
        "explicit validity: current old returned "
        f"{temporal['current_forbidden_old']}, current new returned "
        f"{temporal['current_relevant_new']}, as_of 2025 old only "
        f"{temporal['as_of_2025_old_only']}, old versions {temporal['old_versions']}"
    )
    legacy = report["no_validity"]
    print(
        "without validity: old returned before "
        f"{legacy['forbidden_old_before']} -> after supersede "
        f"{legacy['forbidden_old_after']}, historical old "
        f"{legacy['historical_is_old']}, status {legacy['old_status']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("repeats must be at least 1")
    runs = [run() for _ in range(args.repeats)]
    report = runs[0]
    if args.repeats > 1:
        report["repeats"] = [
            {
                "candidate_ms": item["candidates"]["latency_ms"],
                "generated_ms": item["proposals"]["generated_ms"],
                "apply_ms": item["proposals"]["apply_ms"],
            }
            for item in runs
        ]
        for key, values in (
            ("candidate_ms", [item["candidates"]["latency_ms"] for item in runs]),
            ("generated_ms", [item["proposals"]["generated_ms"] for item in runs]),
            ("apply_ms", [item["proposals"]["apply_ms"] for item in runs]),
        ):
            report.setdefault("latency", {})[key] = {
                "median": round(statistics.median(values), 3),
                "max": round(max(values), 3),
            }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()
