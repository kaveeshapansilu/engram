from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import UnexpectedToolError

from engram.engine import Engram
from engram.mcp_server import create_mcp_server


def _run(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    return asyncio.run(server.call_tool(name, arguments))


def _names(server: Any) -> list[str]:
    return [tool.name for tool in asyncio.run(server.list_tools())]


@pytest.fixture
def engram(tmp_path: Path) -> Iterator[Engram]:
    with Engram(tmp_path / "mcp.db") as instance:
        yield instance


def _remember(server: Any, content: str, source_id: str = "note-1") -> dict[str, Any]:
    result = _run(
        server,
        "remember_memory",
        {"content": content, "source_id": source_id, "quote": content},
    )
    assert not result.is_error
    return result.structured_content


def test_read_tools_are_always_exposed(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")

    names = _names(server)

    assert names == [
        "recall_memory",
        "read_memory",
        "assemble_context",
        "memory_health",
        "remember_memory",
    ]


def test_destructive_tool_needs_an_explicit_opt_in(engram: Engram) -> None:
    assert "forget_memory" not in _names(create_mcp_server(engram, "tenant-a"))
    assert "forget_memory" in _names(create_mcp_server(engram, "tenant-a", allow_forget=True))


def test_writes_can_be_disabled(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a", allow_writes=False)

    assert "remember_memory" not in _names(server)


def test_remember_and_recall_carry_evidence(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")
    stored = _remember(server, "Billing deploys on Fridays")

    result = _run(server, "recall_memory", {"query": "billing deploys"})

    assert not result.is_error
    payload = result.structured_content
    assert [item["id"] for item in payload["results"]] == [stored["id"]]
    evidence = payload["results"][0]["evidence"]
    assert evidence[0]["quote"] == "Billing deploys on Fridays"
    assert evidence[0]["trust"] == "user"


def test_read_memory_reports_the_validity_window(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")
    stored = _remember(server, "Billing deploys on Fridays")

    result = _run(server, "read_memory", {"memory_id": stored["id"]})

    assert not result.is_error
    assert result.structured_content["valid_from"] is not None
    assert result.structured_content["valid_to"] is None
    assert result.structured_content["evidence"][0]["quote"] == "Billing deploys on Fridays"
    assert result.structured_content["evidence"][0]["trust"] == "user"


def test_server_is_bound_to_one_tenant(engram: Engram) -> None:
    _remember(create_mcp_server(engram, "tenant-a"), "Billing deploys on Fridays")
    other = create_mcp_server(engram, "tenant-b")

    result = _run(other, "recall_memory", {"query": "billing"})

    assert result.structured_content["results"] == []


def test_context_respects_the_budget(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")
    _remember(server, "The billing database is in eu-west-1 and replicates nightly")

    result = _run(server, "assemble_context", {"query": "billing", "budget": 200})

    assert not result.is_error
    payload = result.structured_content
    assert payload["tokens_used"] <= payload["token_budget"]
    assert payload["exact_counting"] is False
    assert "eu-west-1" in payload["text"]


def test_budget_bounds_are_enforced(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")

    with pytest.raises(UnexpectedToolError):
        _run(server, "assemble_context", {"query": "billing", "budget": 1})


def test_forget_refuses_a_wrong_confirmation(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a", allow_forget=True)
    stored = _remember(server, "Billing deploys on Fridays")

    with pytest.raises(UnexpectedToolError):
        _run(server, "forget_memory", {"memory_id": stored["id"], "confirm": "yes"})

    assert engram.get("tenant-a", stored["id"]).id == stored["id"]


def test_forget_with_confirmation_deletes(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a", allow_forget=True)
    stored = _remember(server, "Billing deploys on Fridays")

    result = _run(server, "forget_memory", {"memory_id": stored["id"], "confirm": "DELETE"})

    assert not result.is_error
    assert result.structured_content == {"memory_id": stored["id"], "deleted": True}
    result = _run(server, "recall_memory", {"query": "billing"})
    assert result.structured_content["results"] == []


def test_health_reports_counts(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a")
    _remember(server, "Billing deploys on Fridays")

    result = _run(server, "memory_health", {})

    assert not result.is_error
    assert result.structured_content["stats"]["total"] == 1
    assert result.structured_content["health"]["active"] == 1


def test_tool_metadata_states_the_capability_boundaries(engram: Engram) -> None:
    server = create_mcp_server(engram, "tenant-a", allow_forget=True)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

    assert tools["recall_memory"].annotations.read_only_hint is True
    assert tools["assemble_context"].annotations.read_only_hint is True
    assert tools["remember_memory"].annotations.read_only_hint is False
    assert tools["forget_memory"].annotations.destructive_hint is True
    assert tools["forget_memory"].annotations.idempotent_hint is False
    for tool in tools.values():
        assert tool.description
        assert "tenant" not in tool.input_schema.get("properties", {})
