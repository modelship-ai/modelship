"""The MCP tools one response offers its model, and what becomes of a call the model makes. ``mcp/loop.py`` fills
an :class:`McpOffer` as it lists the response's servers; the model sees :meth:`~McpOffer.functions`, and
``mcp/queue.py`` asks :meth:`~McpOffer.decide` what to do with each call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol.responses.schemas import McpListToolsTool


@dataclass(frozen=True)
class Collision:
    """Two tools of one name, which the model's flat tool namespace can't tell apart. ``operator`` is set when both
    come from configured servers, which only the operator can fix."""

    message: str
    operator: bool = False


@dataclass(frozen=True)
class ForClient:
    """A name no MCP server offers: the client's own function."""


@dataclass(frozen=True)
class CutOff:
    """A call of *server*'s tool the model didn't finish writing."""

    server: McpServer


@dataclass(frozen=True)
class Ask:
    """A call of *server*'s tool that waits for the client's approval."""

    server: McpServer


@dataclass(frozen=True)
class Run:
    """A call of *server*'s tool that needs no approval."""

    server: McpServer


Decision = ForClient | CutOff | Ask | Run


class McpOffer:
    """The tools the response's servers offer, by name, in the order the servers were added. A name two servers
    offer belongs to the last one added; :meth:`collision` says whether that happened."""

    def __init__(self) -> None:
        self._servers: list[McpServer] = []
        self._listed: dict[str, list[McpListToolsTool]] = {}
        self._by_name: dict[str, tuple[McpServer, McpListToolsTool]] = {}

    def add(self, server: McpServer, tools: list[McpListToolsTool]) -> None:
        """Offer *tools*, the ones *server*'s policy lets through."""
        self._servers.append(server)
        self._listed[server.label] = tools
        for tool in tools:
            self._by_name[tool.name] = (server, tool)

    def functions(self) -> list[dict[str, Any]]:
        """The offered tools as the ``function`` tools the model is given."""
        return [
            {"type": "function", "name": name, "description": tool.description, "parameters": tool.input_schema}
            for name, (_server, tool) in self._by_name.items()
        ]

    def decide(self, name: str, *, complete: bool) -> Decision:
        """What a call of *name* becomes; *complete* is false for a call the model cut off."""
        entry = self._by_name.get(name)
        if entry is None:
            return ForClient()
        server, tool = entry
        if not complete:
            return CutOff(server)
        if server.policy.requires_approval(tool):
            return Ask(server)
        return Run(server)

    def approved(self, label: str, name: str, *, configured: bool) -> McpServer | None:
        """The server an approved call of *name* runs on: the one that asked, while it still offers the tool and is
        of the same kind (configured or the client's)."""
        entry = self._by_name.get(name)
        if entry is None:
            return None
        server = entry[0]
        return server if server.label == label and (server.configured is not None) == configured else None

    def collision(self, client_tools: list[dict[str, Any]]) -> Collision | None:
        """The first tool name reachable from two servers, or from a server and a client ``function`` tool. A client
        tool never shadows a configured one: the clash names both."""
        owners: dict[str, McpServer | None] = {
            t["name"]: None for t in client_tools if t.get("type") == "function" and isinstance(t.get("name"), str)
        }
        for server in self._servers:
            for tool in self._listed.get(server.label, []):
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


__all__ = ["Ask", "Collision", "CutOff", "Decision", "ForClient", "McpOffer", "Run"]
