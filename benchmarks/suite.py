"""Reproducible evaluation suite for the capabilities that exist today.

This is one command over the existing benchmarks plus a set of deterministic
capability checks. The checks are not a quality score: they assert that a
documented behaviour still happens, so a regression shows up beside the numbers.
The named benchmarks remain the source of the metrics.

Everything here runs offline with the base install. Real-model evaluation is a
separate command documented in benchmarks/README.md; it is not run by default.
"""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import bench as write_bench
import context_eval
import graph_bench
import reasoning_eval
import retrieval_eval

from engram import (
    CallableTokenCounter,
    ContextPolicy,
    Engram,
    MemoryPatch,
    MemoryStatus,
    NotFoundError,
    RetentionPolicy,
    Source,
    __version__,
)

TENANT = "eval"
OTHER = "eval-other"


def _source(quote: str, source_id: str, when: datetime | None = None) -> Source:
    return Source(
        kind="conversation",
        id=source_id,
        quote=quote,
        observed_at=when or datetime.now(UTC),
    )


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str = "") -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def capability_checks() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    now = datetime.now(UTC)
    with (
        tempfile.TemporaryDirectory(prefix="engram-suite-") as directory,
        Engram(Path(directory) / "capabilities.db") as engram,
    ):
        stale = engram.remember(
            TENANT,
            "The deploy window was Friday at 09:00 UTC.",
            source=_source("deploy was Friday", "temporal-old", now - timedelta(days=500)),
            occurred_at=now - timedelta(days=500),
            valid_from=now - timedelta(days=500),
            valid_to=now - timedelta(days=400),
        )
        current = engram.remember(
            TENANT,
            "The deploy window is Friday at 14:00 UTC.",
            source=_source("deploy is Friday", "temporal-new", now),
            occurred_at=now - timedelta(days=2),
            valid_from=now - timedelta(days=2),
        )
        hits = engram.recall(TENANT, "deploy window Friday")
        hit_ids = {result.memory.id for result in hits}
        _check(checks, "stale fact excluded", stale.id not in hit_ids)
        _check(checks, "current fact recalled", current.id in hit_ids)
        history = engram.recall(TENANT, "deploy window Friday", as_of=now - timedelta(days=450))
        _check(
            checks,
            "as_of recall includes the old fact",
            stale.id in {result.memory.id for result in history},
        )

        friday = engram.remember(
            TENANT,
            "The release window is Friday.",
            source=_source("release Friday", "contradiction-a", now),
        )
        monday = engram.remember(
            TENANT,
            "The release window is Monday.",
            source=_source("release Monday", "contradiction-b", now),
        )
        engram.link(TENANT, friday.id, monday.id, relation="contradicts")
        engram.resolve_contradiction(
            TENANT, friday.id, monday.id, winner_id=friday.id, reason="suite"
        )
        loser = engram.get(TENANT, monday.id)
        _check(
            checks,
            "contradiction loser is superseded",
            loser.status is MemoryStatus.SUPERSEDED and loser.superseded_by == friday.id,
        )
        _check(
            checks,
            "contradiction loser keeps evidence",
            len(engram.evidence(TENANT, monday.id)) == 1,
        )
        _check(
            checks,
            "resolved contradiction is recorded",
            bool(engram.contradictions(TENANT, include_resolved=True)),
        )

        parent = engram.remember(
            TENANT,
            "The legacy vendor was retired in 2024.",
            source=_source("vendor retired", "dependency-parent", now),
        )
        child = engram.remember(
            TENANT,
            "The importer calls the legacy vendor nightly.",
            source=_source("importer calls vendor", "dependency-child", now),
        )
        engram.link(TENANT, child.id, parent.id, relation="depends_on")
        engram.invalidate(TENANT, parent.id, reason="suite invalidation")
        _check(
            checks,
            "unsupported dependent is retired",
            engram.get(TENANT, child.id).status is MemoryStatus.INVALIDATED,
        )
        _check(
            checks,
            "retired dependent keeps evidence",
            len(engram.evidence(TENANT, child.id)) == 1,
        )

        revised = engram.remember(
            TENANT,
            "The importer runs at 02:00 UTC.",
            source=_source("importer runs at 02:00", "evidence-a", now),
        )
        engram.revise(
            TENANT,
            revised.id,
            MemoryPatch(content="The importer runs at 03:00 UTC."),
            source=_source("importer moved to 03:00", "evidence-b", now),
        )
        quotes = {item.quote for item in engram.evidence(TENANT, revised.id)}
        _check(
            checks,
            "revision preserves both evidence quotes",
            quotes == {"importer runs at 02:00", "importer moved to 03:00"},
            repr(sorted(quotes)),
        )
        versions = [version.content for version in engram.history(TENANT, revised.id)]
        _check(
            checks,
            "revision keeps the old version",
            versions == ["The importer runs at 02:00 UTC.", "The importer runs at 03:00 UTC."],
            repr(versions),
        )

        expiring = engram.remember(
            TENANT,
            "The temporary maintenance window expires today.",
            source=_source("temporary window", "expiry", now),
            expires_at=now - timedelta(hours=1),
        )
        report = engram.generate_maintenance_proposals(TENANT, policy=RetentionPolicy())
        expiry = [proposal for proposal in report.proposals if expiring.id in proposal.memory_ids]
        _check(checks, "expiry is proposed", bool(expiry))
        if expiry:
            engram.apply_maintenance_proposal(TENANT, expiry[0].id)
            _check(
                checks,
                "expiry invalidates the memory",
                engram.get(TENANT, expiring.id).status is MemoryStatus.INVALIDATED,
            )
            _check(
                checks,
                "expiry keeps content and evidence",
                len(engram.evidence(TENANT, expiring.id)) == 1,
            )

        archived = engram.remember(
            TENANT,
            "An old note about the retired dashboard.",
            source=_source("old note", "archive", now),
        )
        engram.invalidate(TENANT, archived.id, reason="archived")
        restored = engram.restore(TENANT, archived.id)
        _check(
            checks,
            "archive is reversible",
            restored.status is MemoryStatus.ACTIVE,
        )

        doomed = engram.remember(
            TENANT,
            "The old key ends in 4242.",
            source=_source("old key 4242", "forget", now),
        )
        dependent = engram.remember(
            TENANT,
            "The nightly job uses the old key.",
            source=_source("job uses old key", "forget-child", now),
        )
        engram.link(TENANT, dependent.id, doomed.id, relation="depends_on")
        engram.forget(TENANT, doomed.id, reason="suite deletion")
        deleted = False
        try:
            engram.get(TENANT, doomed.id)
        except NotFoundError:
            deleted = True
        _check(checks, "hard delete removes the memory", deleted)
        _check(
            checks,
            "hard delete retires dependents",
            engram.get(TENANT, dependent.id).status is MemoryStatus.INVALIDATED,
        )
        forgotten = [event for event in engram.audit(TENANT) if event.action == "memory.forgotten"]
        serialized = json.dumps(forgotten[0].detail if forgotten else {})
        _check(
            checks,
            "deletion audit has no content",
            "4242" not in serialized and "key" not in serialized,
        )

        support_parent = engram.remember(
            TENANT,
            "Billing deploys are approved by finance.",
            source=_source("finance approves deploys", "context-parent", now),
        )
        support_child = engram.remember(
            TENANT,
            "The billing deploy runs on Fridays.",
            source=_source("billing deploys Friday", "context-child", now),
        )
        engram.link(TENANT, support_child.id, support_parent.id, relation="depends_on")
        counter = CallableTokenCounter(
            lambda text: len(text.split()), name="suite:whitespace", exact=False
        )
        package = engram.assemble_context(
            TENANT,
            "when does billing deploy",
            policy=ContextPolicy(max_tokens=120),
            counter=counter,
        )
        _check(
            checks,
            "context stays inside the budget",
            package.tokens_used <= package.token_budget,
            f"{package.tokens_used}/{package.token_budget}",
        )
        _check(
            checks,
            "context keeps the dependency",
            support_parent.id in {item.memory.id for item in package.items},
        )
        _check(
            checks,
            "context keeps provenance",
            all(item.evidence for item in package.items),
        )
        _check(
            checks,
            "context reports estimated counting",
            package.estimated_counting and not package.exact_counting,
        )

        nonsense = "qzxvbnm plorbtastic"
        _check(checks, "unanswerable recall is empty", engram.recall(TENANT, nonsense) == [])
        empty = engram.assemble_context(
            TENANT,
            nonsense,
            policy=ContextPolicy(max_tokens=120),
            counter=counter,
        )
        _check(checks, "unanswerable context is empty", empty.items == ())

        engram.remember(
            OTHER,
            "The billing deploy is handled by tenant other.",
            source=_source("other tenant", "isolation", now),
        )
        leaked = [
            result
            for result in engram.recall(TENANT, "billing deploy", limit=50)
            if result.memory.tenant_id != TENANT
        ]
        _check(checks, "tenant isolation holds", leaked == [])
        _check(
            checks,
            "tenant stats stay separate",
            engram.stats(OTHER).total == 1
            and engram.stats(TENANT).total != engram.stats(OTHER).total,
        )

    passed = sum(1 for check in checks if check["ok"])
    return {
        "checks": checks,
        "passed": passed,
        "failed": len(checks) - passed,
    }


def run(*, quick: bool = False) -> dict[str, Any]:
    count = 200 if quick else 1_000
    queries = 20 if quick else 100
    repeats = 2 if quick else 3
    report: dict[str, Any] = {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
        },
        "config": {
            "quick": quick,
            "write_count": count,
            "write_queries": queries,
            "repeats": repeats,
        },
        "capabilities": capability_checks(),
        "write_path": write_bench.run(
            count=count, queries=queries, repeats=repeats, dimensions=256
        ),
        "retrieval": retrieval_eval.run(
            model="hashing-256",
            k=5,
            providers=("lexical", "hashing"),
            allow_download=False,
        ),
        "reasoning": reasoning_eval.run(),
        "context": context_eval.run(),
        "graph": graph_bench.run(
            sizes=[100, 500],
            shapes=["chain"],
            operations=["invalidate", "reassess"],
            repeats=repeats,
        ),
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print(f"Engram evaluation suite ({env['engram']}, python {env['python']})")
    capabilities = report["capabilities"]
    print(f"capability checks: {capabilities['passed']} passed, {capabilities['failed']} failed")
    for check in capabilities["checks"]:
        if not check["ok"]:
            print(f"  FAIL {check['name']} {check['detail']}")
    write = report["write_path"]
    lexical = write["results"]["lexical"]
    hybrid = write["results"]["hybrid"]
    print(
        f"write path: {write['config']['memories']} memories, "
        f"lexical p50 {lexical['recall_p50_ms']:.2f} ms, "
        f"p95 {lexical['recall_p95_ms']:.2f} ms, "
        f"{lexical['storage_bytes_per_memory']:.0f} bytes/memory, "
        f"hybrid hit@1 {hybrid['quality']['overall']['hit_at_1']:.3f}"
    )
    for provider, row in report["retrieval"]["results"].items():
        mode = next(iter(row["modes"]))
        quality = row["modes"][mode]["quality"]
        print(
            f"retrieval {provider}/{mode}: "
            f"hit@{report['retrieval']['config']['k']} {quality['hit_at_k']:.3f}, "
            f"MRR {quality['mrr']:.3f}, "
            f"forbidden {quality['forbidden_violations']}, "
            f"no-answer false positives {quality['no_answer_false_positives']}"
        )
    context = report["context"]
    print(
        "context filtered: "
        f"gold recall {context['filtered']['gold_recall']:.3f}, "
        f"precision {context['filtered']['gold_precision']:.3f}, "
        f"forbidden {context['filtered']['forbidden_included']}"
    )
    reasoning = report["reasoning"]
    print(
        f"reasoning pairs: {reasoning['config']['labelled_pairs']}, "
        f"heuristic precision {reasoning['heuristic']['precision']:.3f}, "
        f"recall {reasoning['heuristic']['recall']:.3f}, "
        f"proposals applied {reasoning['proposals']['applied']} "
        f"(stale {reasoning['proposals']['stale']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller write workload")
    parser.add_argument("--json", action="store_true", help="full machine-readable report")
    args = parser.parse_args()
    report = run(quick=args.quick)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    _print_summary(report)


if __name__ == "__main__":
    main()
