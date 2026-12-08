"""Listing an MCP server's tools and calling one, each over a connection of its
own: no session outlives the request it was opened for. A listing returns the
server's :class:`Handshake`, and a call given one sends only ``tools/call``: on the
pinned version, with no listing after it and no check against the tool's
``outputSchema``, as OpenAI's client does. Failures come back as values, never
raised, so they cross a process boundary as they are. The local executor
(``mcp/executor.py``) uses it. This module is the only place that imports ``mcp``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, DiscoverResult

from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from modelship.logging import get_logger
from modelship.openai.mcp.servers import ClientTarget
from modelship.openai.protocol.responses.schemas import McpListToolsTool

logger = get_logger("openai.mcp.client")

# The listing's timeout covers every page.
LIST_TOOLS_TIMEOUT_S = 30
CALL_TOOL_TIMEOUT_S = 60

_MAX_OUTPUT_BYTES = 1024 * 1024  # 1 MiB


@dataclass(frozen=True)
class Handshake:
    """What a server answered when first reached: the protocol version agreed and
    its ``server/discover`` result, which later connections adopt without a probe.
    ``discover`` is None for a server on the older protocol, which then gets the
    ``initialize`` handshake on every connection."""

    version: str
    discover: DiscoverResult | None

    @property
    def mode(self) -> str:
        """The SDK ``Client`` mode that reconnects on this handshake."""
        return "legacy" if self.discover is None else self.version


@dataclass
class ListOutcome:
    """A server's tools, every page of them, and its handshake; or why they
    couldn't be listed, and whether the server refused the credentials."""

    tools: list[McpListToolsTool] = field(default_factory=list)
    handshake: Handshake | None = None
    error: str | None = None
    unauthorized: bool = False


@dataclass
class CallOutcome:
    """A tool call's flattened output, or why it failed, whether the server
    refused the credentials, and the handshake the call made when it was given none."""

    output: str = ""
    handshake: Handshake | None = None
    error: str | None = None
    unauthorized: bool = False


class _Refusals:
    """Records an HTTP 401 or 403 from a connection's server, which the SDK turns into a generic error."""

    def __init__(self) -> None:
        self.status: int | None = None

    async def __call__(self, response: httpx2.Response) -> None:
        if response.status_code in (401, 403):
            self.status = response.status_code


@asynccontextmanager
async def _connect(target: ClientTarget, handshake: Handshake | None, refusals: _Refusals) -> AsyncIterator[Client]:
    """A connection to *target*: pinned to *handshake*, or probing the server when there is none."""
    mode = "auto" if handshake is None else handshake.mode
    prior = handshake.discover if handshake is not None else None
    # The caller's asyncio.timeout bounds the whole connection; an httpx timeout as
    # well would race it and turn a timeout into a bare failure.
    hooks = {"response": [refusals]}
    async with httpx2.AsyncClient(headers=target.headers, timeout=None, event_hooks=hooks) as http_client:
        transport = streamable_http_client(target.url, http_client=http_client)
        async with Client(transport, mode=mode, prior_discover=prior, cache=None) as client:
            yield client


def _handshake_of(client: Client) -> Handshake:
    return Handshake(version=client.protocol_version, discover=client.session.discover_result)


async def list_tools(label: str, target: ClientTarget) -> ListOutcome:
    """Every tool *target* offers, following ``nextCursor`` to the last page."""
    refusals = _Refusals()
    try:
        async with asyncio.timeout(LIST_TOOLS_TIMEOUT_S), _connect(target, None, refusals) as client:
            tools: list[McpListToolsTool] = []
            cursor: str | None = None
            while True:
                page = await client.list_tools(cursor=cursor)
                tools.extend(_listed(tool) for tool in page.tools)
                cursor = page.next_cursor
                if cursor is None:
                    return ListOutcome(tools=tools, handshake=_handshake_of(client))
    except TimeoutError:
        return ListOutcome(error=f"server {label!r}: tools/list timed out after {LIST_TOOLS_TIMEOUT_S}s.")
    except Exception as exc:
        _raise_if_cancelled()
        if refusals.status is not None:
            error = f"server {label!r}: tools/list refused: HTTP {refusals.status}."
            return ListOutcome(error=error, unauthorized=True)
        if isinstance(exc, MCPError):
            return ListOutcome(error=f"server {label!r}: tools/list failed: {exc.message}")
        logger.warning("server %r: tools/list failed: %r", label, exc)
        return ListOutcome(error=f"server {label!r}: tools/list failed.")


async def call_tool(
    label: str, target: ClientTarget, name: str, arguments_json: str, handshake: Handshake | None = None
) -> CallOutcome:
    """Call tool *name* on *target* with the JSON *arguments_json*. Without a
    *handshake* the call's own connection probes the server first and returns it."""
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return CallOutcome(error=f"tool {name!r} on server {label!r}: invalid arguments JSON: {exc}")

    refusals = _Refusals()
    try:
        async with asyncio.timeout(CALL_TOOL_TIMEOUT_S), _connect(target, handshake, refusals) as client:
            handshake = handshake or _handshake_of(client)
            request = CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
            result = await client.session.send_request(request, CallToolResult)
    except TimeoutError:
        return CallOutcome(error=f"tool {name!r} on server {label!r} timed out after {CALL_TOOL_TIMEOUT_S}s.")
    except Exception as exc:
        _raise_if_cancelled()
        if refusals.status is not None:
            error = f"tool {name!r} on server {label!r} refused: HTTP {refusals.status}."
            return CallOutcome(error=error, unauthorized=True)
        if isinstance(exc, MCPError):
            return CallOutcome(error=f"tool {name!r} on server {label!r} failed: {exc.message}")
        logger.warning("tool %r on server %r failed: %r", name, label, exc)
        return CallOutcome(error=f"tool {name!r} on server {label!r} failed.")

    output = _flatten_content(result.content)
    if result.is_error:
        return CallOutcome(error=f"tool {name!r} on server {label!r} returned an error: {output}", handshake=handshake)
    if len(output.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        error = f"tool {name!r} on server {label!r} output exceeds {_MAX_OUTPUT_BYTES} bytes."
        return CallOutcome(error=error, handshake=handshake)
    return CallOutcome(output=output, handshake=handshake)


def _raise_if_cancelled() -> None:
    """Raises CancelledError while the running task is being cancelled: a cancel that reaches the SDK's task group
    can come out of it as another exception, which would otherwise read as the server's failure."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


def _listed(tool: Any) -> McpListToolsTool:
    return McpListToolsTool(
        name=tool.name,
        input_schema=tool.input_schema,
        annotations=tool.annotations.model_dump(exclude_none=True) if tool.annotations else None,
        description=tool.description,
    )


def _flatten_content(content: list) -> str:
    parts: list[str] = []
    for part in content:
        if getattr(part, "type", None) == "text":
            parts.append(part.text)
        else:
            parts.append(part.model_dump_json(exclude_none=True))
    return "".join(parts)


__all__ = [
    "CALL_TOOL_TIMEOUT_S",
    "LIST_TOOLS_TIMEOUT_S",
    "CallOutcome",
    "Handshake",
    "ListOutcome",
    "call_tool",
    "list_tools",
]
