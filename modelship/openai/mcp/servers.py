"""The MCP servers a response may call: where each one is and what policy its
tools follow. ``mcp/spec.py`` builds them from a request's ``mcp`` tools; the
executor (``mcp/executor.py``) and the client (``mcp/client.py``) reach them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from modelship.openai.mcp.policy import ToolPolicy


@dataclass(frozen=True)
class ClientTarget:
    """A server the client named in its request: its URL and the headers every
    request to it carries, the bearer from ``authorization`` included."""

    url: str
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class McpServer:
    """One MCP server of a response, under the ``server_label`` it answers to."""

    label: str
    target: ClientTarget
    policy: ToolPolicy = field(default_factory=ToolPolicy)


__all__ = ["ClientTarget", "McpServer"]
