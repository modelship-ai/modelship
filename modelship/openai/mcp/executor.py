"""Where a response's MCP requests run. The MCP loop (``mcp/loop.py``) lists
and calls through an :class:`McpExecutor` and never reaches a server itself;
:class:`LocalExecutor` runs them in this process.
"""

from __future__ import annotations

from typing import Protocol

from modelship.openai.mcp import client
from modelship.openai.mcp.client import CallOutcome, Handshake, ListOutcome
from modelship.openai.mcp.servers import McpServer


class McpExecutor(Protocol):
    """Lists a server's tools and calls one; a failure is in the outcome, never raised."""

    async def list_tools(self, server: McpServer) -> ListOutcome: ...

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome: ...


class LocalExecutor:
    """Runs each request from this process, over a connection of its own. One
    serves one response: it keeps each server's :class:`Handshake` from its listing
    or first call, so a later call sends only ``tools/call``."""

    def __init__(self) -> None:
        self._handshakes: dict[str, Handshake] = {}

    async def list_tools(self, server: McpServer) -> ListOutcome:
        outcome = await client.list_tools(server.label, server.target)
        self._remember(server, outcome.handshake)
        return outcome

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome:
        handshake = self._handshakes.get(server.label)
        outcome = await client.call_tool(server.label, server.target, name, arguments, handshake)
        self._remember(server, outcome.handshake)
        return outcome

    def _remember(self, server: McpServer, handshake: Handshake | None) -> None:
        if handshake is not None:
            self._handshakes[server.label] = handshake


__all__ = ["LocalExecutor", "McpExecutor"]
