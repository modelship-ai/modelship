"""Listing an MCP server's tools and calling one, each over a connection of its
own: no session outlives the request it was opened for. Failures come back as
values, never raised, so they cross a process boundary as they are. The local
executor (``mcp/executor.py``) uses it. This module is the only place that imports
``mcp``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2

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


@dataclass
class ListOutcome:
    """A server's tools, every page of them, or why they couldn't be listed."""

    tools: list[McpListToolsTool] = field(default_factory=list)
    error: str | None = None


@dataclass
class CallOutcome:
    """A tool call's flattened output, or why it failed."""

    output: str = ""
    error: str | None = None


@asynccontextmanager
async def _connect(target: ClientTarget) -> AsyncIterator[Client]:
    async with (
        httpx2.AsyncClient(headers=target.headers, timeout=CALL_TOOL_TIMEOUT_S) as http_client,
        Client(streamable_http_client(target.url, http_client=http_client), mode="auto") as client,
    ):
        yield client


async def list_tools(label: str, target: ClientTarget) -> ListOutcome:
    """Every tool *target* offers, following ``nextCursor`` to the last page."""
    try:
        async with asyncio.timeout(LIST_TOOLS_TIMEOUT_S), _connect(target) as client:
            tools: list[McpListToolsTool] = []
            cursor: str | None = None
            while True:
                page = await client.list_tools(cursor=cursor)
                tools.extend(_listed(tool) for tool in page.tools)
                cursor = page.next_cursor
                if cursor is None:
                    return ListOutcome(tools=tools)
    except TimeoutError:
        return ListOutcome(error=f"server {label!r}: tools/list timed out after {LIST_TOOLS_TIMEOUT_S}s.")
    except MCPError as exc:
        return ListOutcome(error=f"server {label!r}: tools/list failed: {exc.message}")
    except Exception as exc:
        logger.warning("server %r: tools/list failed: %r", label, exc)
        return ListOutcome(error=f"server {label!r}: tools/list failed.")


async def call_tool(label: str, target: ClientTarget, name: str, arguments_json: str) -> CallOutcome:
    """Call tool *name* on *target* with the JSON *arguments_json*."""
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return CallOutcome(error=f"tool {name!r} on server {label!r}: invalid arguments JSON: {exc}")

    try:
        async with asyncio.timeout(CALL_TOOL_TIMEOUT_S), _connect(target) as client:
            result = await client.call_tool(name, arguments)
    except TimeoutError:
        return CallOutcome(error=f"tool {name!r} on server {label!r} timed out after {CALL_TOOL_TIMEOUT_S}s.")
    except MCPError as exc:
        return CallOutcome(error=f"tool {name!r} on server {label!r} failed: {exc.message}")
    except Exception as exc:
        logger.warning("tool %r on server %r failed: %r", name, label, exc)
        return CallOutcome(error=f"tool {name!r} on server {label!r} failed.")

    output = _flatten_content(result.content)
    if result.is_error:
        return CallOutcome(error=f"tool {name!r} on server {label!r} returned an error: {output}")
    if len(output.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        return CallOutcome(error=f"tool {name!r} on server {label!r} output exceeds {_MAX_OUTPUT_BYTES} bytes.")
    return CallOutcome(output=output)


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


__all__ = ["CALL_TOOL_TIMEOUT_S", "LIST_TOOLS_TIMEOUT_S", "CallOutcome", "ListOutcome", "call_tool", "list_tools"]
