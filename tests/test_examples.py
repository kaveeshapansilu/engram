from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from engram.api import StaticTokenAuthenticator

ROOT = Path(__file__).resolve().parent.parent


def test_quickstart_runs_offline(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(ROOT / "examples" / "quickstart.py"),
            "--db",
            str(tmp_path / "quickstart.db"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "stored mem_" in result.stdout
    assert "billing service deploys" in result.stdout.lower()
    assert "tokens" in result.stdout


def test_example_auth_file_is_loadable() -> None:
    authenticator = StaticTokenAuthenticator.from_file(ROOT / "examples" / "auth.example.json")

    principal = authenticator.authenticate("replace-this-with-a-long-random-token")

    assert principal is not None
    assert principal.tenant_id == "user:alice"
    assert "write" in principal.scopes


def test_mcp_example_config_is_valid_json() -> None:
    config = json.loads((ROOT / "examples" / "mcp_config.json").read_text())

    server = config["mcpServers"]["engram"]
    assert server["command"] == "engram-mcp"
    assert "--read-only" in server["args"]
