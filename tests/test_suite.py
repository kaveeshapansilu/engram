from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from suite import capability_checks  # noqa: E402


def test_capability_checks_still_pass() -> None:
    report = capability_checks()

    failed = [check for check in report["checks"] if not check["ok"]]
    assert failed == []
    assert report["failed"] == 0
