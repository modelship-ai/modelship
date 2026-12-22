"""The MCP servers a response may call: where each one is and what policy its
tools follow. ``mcp/spec.py`` builds them from a request's ``mcp`` tools, and
:func:`configured_server` from the operator's ``mcp.servers``; the executor
(``mcp/executor.py``) and the client (``mcp/client.py``) reach them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.protocol.responses.schemas import McpListToolsTool


@dataclass(frozen=True)
class ClientTarget:
    """Where a server is: its URL and the headers every request to it carries, the
    bearer from ``authorization`` included."""

    url: str
    headers: dict[str, str] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """A digest of the URL and the headers, which hold the bearer: another token is another server."""
        return hashlib.sha256(json.dumps([self.url, self.headers], sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Configured:
    """What a configured server adds to one a client names: the secret its bearer
    comes from, the tools it never offers, and the fingerprint a stored listing of
    it must carry to be reused."""

    fingerprint: str
    secret: str | None = None
    declined: frozenset[str] = frozenset()


@dataclass(frozen=True)
class McpServer:
    """One MCP server of a response, under the ``server_label`` it answers to.
    ``configured`` is set for a server of the operator's ``mcp.servers``. ``description`` is what tells the model
    when to use the server: the client's ``server_description``, or the operator's ``description``. It stays
    outside the fingerprint, since it changes no listing."""

    label: str
    target: ClientTarget
    policy: ToolPolicy = field(default_factory=ToolPolicy)
    configured: Configured | None = None
    description: str | None = None

    @property
    def fingerprint(self) -> str:
        """What makes a server the same one across requests and sessions: a stored listing of it is reused only
        while this is unchanged. A configured server's own, else a digest of where a client's is and its credentials;
        ``allowed_tools`` stays outside it, since a listing is kept filtered or not as each API shows it."""
        if self.configured is not None:
            return self.configured.fingerprint
        return self.target.fingerprint()

    def offered(self, tools: list[McpListToolsTool]) -> list[McpListToolsTool]:
        """Those of *tools* the response may call: the policy's allowed ones, less the declined ones."""
        allowed = self.policy.filter(tools)
        if self.configured is None:
            return allowed
        return [tool for tool in allowed if tool.name not in self.configured.declined]


@dataclass(frozen=True)
class ClientServerRef:
    """How a caller outside the Responses app names a server a client gave: its label, where it is (credentials
    included) and the policy its tools follow."""

    label: str
    target: ClientTarget
    policy: ToolPolicy = field(default_factory=ToolPolicy)


@dataclass(frozen=True)
class ConfiguredServerRef:
    """How a caller outside the Responses app names a server of the operator's ``mcp.servers``: by name only; the app
    holds its URL, policy and secret."""

    name: str


ServerRef = ClientServerRef | ConfiguredServerRef


__all__ = ["ClientServerRef", "ClientTarget", "Configured", "ConfiguredServerRef", "McpServer", "ServerRef"]
