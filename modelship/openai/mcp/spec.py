"""Parsing the Responses ``mcp`` tool type: no I/O here, just turning a request's
``tools[]`` dicts into :class:`~modelship.openai.mcp.servers.McpServer` objects,
refusing a malformed one with a 400, and checking the tool names they expose.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from pydantic import ValidationError

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer
from modelship.openai.protocol import create_error_response
from modelship.openai.protocol.base import OpenAIBaseModel
from modelship.openai.protocol.responses.schemas import McpListToolsTool
from modelship.openai.utils.responses import ResponsesApiError


class _RequestTool(OpenAIBaseModel):
    """An ``mcp`` tool's fields as a request sends them, typed."""

    server_label: str
    server_url: str
    headers: dict[str, str] | None = None
    authorization: str | None = None
    allowed_tools: Any | None = None
    require_approval: Any | None = None


def _mcp_error(message: str) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            message, err_type="invalid_request_error", status_code=HTTPStatus.BAD_REQUEST, param="tools"
        )
    )


def _headers(tool: _RequestTool) -> dict[str, str]:
    headers = dict(tool.headers or {})
    if tool.authorization and not any(k.lower() == "authorization" for k in headers):
        headers["Authorization"] = f"Bearer {tool.authorization}"
    return headers


def split_mcp_tools(tools: list[dict[str, Any]] | None) -> tuple[list[McpServer], list[dict[str, Any]]]:
    """Partition ``type: "mcp"`` tool dicts from the rest. Client ``function`` (and any
    other) tools pass through untouched in the second element."""
    if not tools:
        return [], []
    servers: list[McpServer] = []
    other: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for tool in tools:
        if tool.get("type") != "mcp":
            other.append(tool)
            continue
        if tool.get("connector_id"):
            raise _mcp_error("OpenAI-hosted MCP connectors ('connector_id') are not supported; supply 'server_url'.")
        server_url = tool.get("server_url")
        if not server_url:
            raise _mcp_error("mcp tool requires a non-empty 'server_url'.")
        server_label = tool.get("server_label")
        if not server_label:
            raise _mcp_error("mcp tool requires a non-empty 'server_label'.")
        if server_label in seen_labels:
            raise _mcp_error(f"duplicate mcp server_label {server_label!r}.")
        seen_labels.add(server_label)
        try:
            parsed = _RequestTool(
                server_label=server_label,
                server_url=server_url,
                headers=tool.get("headers"),
                authorization=tool.get("authorization"),
                allowed_tools=tool.get("allowed_tools"),
                require_approval=tool.get("require_approval"),
            )
        except ValidationError as exc:
            raise _mcp_error(f"invalid mcp tool {server_label!r}: {exc}") from exc
        try:
            policy = ToolPolicy.parse(parsed.allowed_tools, parsed.require_approval)
        except ValueError as exc:
            raise _mcp_error(f"{exc} for server {server_label!r}.") from exc
        servers.append(
            McpServer(label=server_label, target=ClientTarget(parsed.server_url, _headers(parsed)), policy=policy)
        )
    return servers, other


@dataclass(frozen=True)
class Collision:
    """Two tools of one name, which the model's flat tool namespace can't tell apart. ``operator`` is set when both
    come from configured servers, which only the operator can fix."""

    message: str
    operator: bool = False


def find_collision(
    servers: list[McpServer], discovered: dict[str, list[McpListToolsTool]], client_tools: list[dict[str, Any]]
) -> Collision | None:
    """The first tool name reachable from two servers, or from a server and a client ``function`` tool. A client
    tool never shadows a configured one: the clash names both."""
    owners: dict[str, McpServer | None] = {
        t["name"]: None for t in client_tools if t.get("type") == "function" and isinstance(t.get("name"), str)
    }
    for server in servers:
        for tool in discovered.get(server.label, []):
            if tool.name not in owners:
                owners[tool.name] = server
                continue
            owner = owners[tool.name]
            if owner is not None and owner.label == server.label:
                continue
            return _collision(tool.name, owner, server)
    return None


def _collision(name: str, first: McpServer | None, second: McpServer) -> Collision:
    if first is not None and first.configured is not None and second.configured is not None:
        message = (
            f"tool name {name!r} is offered by both configured servers {first.label!r} and {second.label!r}; "
            "decline it on one of them with declined_tools."
        )
        return Collision(message, operator=True)
    if second.configured is None:
        if first is None:
            return Collision(f"tool name {name!r} from server {second.label!r} collides with a client tool.")
        return Collision(f"tool name {name!r} is exposed by both {first.label!r} and {second.label!r}.")
    other = "a client function tool" if first is None else f"client server {first.label!r}"
    return Collision(f"tool name {name!r} of configured server {second.label!r} collides with {other} of that name.")


__all__ = ["Collision", "find_collision", "split_mcp_tools"]
