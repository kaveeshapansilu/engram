from __future__ import annotations

from importlib.metadata import version

import engram


def test_version_matches_installed_metadata() -> None:
    assert version("engram-local") == engram.__version__
