"""Where a response's MCP requests run. The MCP loop (``mcp/loop.py``) lists
and calls through an :class:`McpExecutor` and never reaches a server itself;
:class:`LocalExecutor` runs them in this process.
"""

from __future__ import annotations

from typing import Protocol

from modelship.openai.mcp import client
from modelship.openai.mcp.client import CallOutcome, ListOutcome
from modelship.openai.mcp.servers import McpServer


class McpExecutor(Protocol):
    """Lists a server's tools and calls one; a failure is in the outcome, never raised."""

    async def list_tools(self, server: McpServer) -> ListOutcome: ...

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome: ...


class LocalExecutor:
    """Runs each request from this process, over a connection of its own."""

    async def list_tools(self, server: McpServer) -> ListOutcome:
        return await client.list_tools(server.label, server.target)

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome:
        return await client.call_tool(server.label, server.target, name, arguments)


__all__ = ["LocalExecutor", "McpExecutor"]
