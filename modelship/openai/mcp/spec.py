"""Parsing the Responses ``mcp`` tool type: no I/O here, just turning a request's
``tools[]`` dicts into :class:`~modelship.openai.mcp.servers.McpServer` objects,
and refusing a malformed one; :func:`wants_mcp` and :func:`mcp_labels` are what
the gateway reads of them.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from modelship.openai.mcp.entry import ResponsesMcpEntry
from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol import ResponsesRequest
from modelship.openai.utils.openai_errors import InvalidRequestError
from modelship.openai.utils.validation_errors import to_invalid_request

# the members of `allowed_tools`' and `require_approval`'s unions, which pydantic names in an error's location
_POLICY_MEMBERS = frozenset({"names", "object", "mode"})


def split_mcp_tools(tools: list[dict[str, Any]] | None) -> tuple[list[McpServer], list[dict[str, Any]]]:
    """Partition ``type: "mcp"`` tool dicts from the rest. Client ``function`` (and any
    other) tools pass through untouched in the second element. Raises :class:`InvalidRequestError` for a malformed
    ``mcp`` one."""
    servers: dict[str, McpServer] = {}
    other: list[dict[str, Any]] = []
    for index, tool in enumerate(tools or []):
        if tool.get("type") != "mcp":
            other.append(tool)
            continue
        server = _server(tool, f"tools[{index}]")
        if server.label in servers:
            message = f"Duplicate MCP server_label {server.label!r} found in 'tools' parameter."
            raise InvalidRequestError(message, param="tools")
        servers[server.label] = server
    return list(servers.values()), other


def _server(tool: dict[str, Any], param: str) -> McpServer:
    """The server the ``mcp`` *tool* at the param path *param* names."""
    try:
        entry = ResponsesMcpEntry.model_validate(tool)
    except ValidationError as exc:
        raise to_invalid_request(exc.errors(), parent=param, union_members=_POLICY_MEMBERS) from exc
    entry.check_keys(param, needs_server=True)
    assert entry.server_url is not None
    return entry.server(entry.server_url)


def wants_mcp(request: ResponsesRequest) -> bool:
    """Whether *request* declares at least one ``mcp`` tool."""
    return any(isinstance(t, dict) and t.get("type") == "mcp" for t in (request.tools or []))


def mcp_labels(request: ResponsesRequest) -> set[str]:
    """The ``server_label`` of every ``mcp`` tool *request* declares."""
    return {
        t["server_label"]
        for t in (request.tools or [])
        if isinstance(t, dict) and t.get("type") == "mcp" and isinstance(t.get("server_label"), str)
    }


__all__ = ["mcp_labels", "split_mcp_tools", "wants_mcp"]
