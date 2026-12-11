"""The MCP tools one response offers its model, and what becomes of a call the model makes. ``mcp/loop.py`` fills
an :class:`McpOffer` as it lists the response's servers; the model sees :meth:`~McpOffer.functions`, and
``mcp/queue.py`` asks :meth:`~McpOffer.decide` what to do with each call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol.responses.adapter import mcp_function_name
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
    """A call of *server*'s tool *tool* the model didn't finish writing."""

    server: McpServer
    tool: str


@dataclass(frozen=True)
class Ask:
    """A call of *server*'s tool *tool* that waits for the client's approval."""

    server: McpServer
    tool: str


@dataclass(frozen=True)
class Run:
    """A call of *server*'s tool *tool* that needs no approval."""

    server: McpServer
    tool: str


Decision = ForClient | CutOff | Ask | Run


class McpOffer:
    """The tools the response's servers offer, by the function name the model calls them with
    (``mcp_<label>__<tool>``), in the order the servers were added. A function name two tools end up with belongs
    to the last one added; :meth:`collision` says whether that happened."""

    def __init__(self) -> None:
        self._servers: list[McpServer] = []
        self._listed: dict[str, list[McpListToolsTool]] = {}
        self._instructions: dict[str, str] = {}
        self._by_name: dict[str, tuple[McpServer, McpListToolsTool]] = {}

    def add(self, server: McpServer, tools: list[McpListToolsTool], instructions: str | None = None) -> None:
        """Offer *tools*, the ones *server*'s policy lets through; *instructions* are what the server itself said
        about using them."""
        self._servers.append(server)
        self._listed[server.label] = tools
        if instructions:
            self._instructions[server.label] = instructions
        for tool in tools:
            self._by_name[mcp_function_name(server.label, tool.name)] = (server, tool)

    def functions(self) -> list[dict[str, Any]]:
        """The offered tools as the ``function`` tools the model is given."""
        return [
            {"type": "function", "name": name, "description": tool.description, "parameters": tool.input_schema}
            for name, (_server, tool) in self._by_name.items()
        ]

    def instructions(self, base: str | None) -> str | None:
        """*base*, the response's instructions, followed by what each offered server says about itself: one block per
        server that offers a tool and has instructions of its own or a description, the instructions first, in the
        order the servers were added, so the text is the same from one request to the next. Both APIs append it after
        the instructions, so the part a cached prompt starts with doesn't change."""
        blocks = []
        for server in self._servers:
            about = [text for text in (self._instructions.get(server.label), server.description) if text]
            if about and self._listed.get(server.label):
                heading = f"[{server.label}] tools named {mcp_function_name(server.label, '*')}"
                blocks.append(f"{heading}\n" + "\n\n".join(about))
        if not blocks:
            return base
        servers = "About the MCP servers whose tools you can call:\n\n" + "\n\n".join(blocks)
        return f"{base}\n\n{servers}" if base else servers

    def decide(self, name: str, *, complete: bool) -> Decision:
        """What a call of the function *name* becomes; *complete* is false for a call the model cut off."""
        entry = self._by_name.get(name)
        if entry is None:
            return ForClient()
        server, tool = entry
        if not complete:
            return CutOff(server, tool.name)
        if server.policy.requires_approval(tool):
            return Ask(server, tool.name)
        return Run(server, tool.name)

    def approved(self, label: str, name: str, *, configured: bool) -> McpServer | None:
        """The server an approved call of tool *name* of the server *label* runs on: that server, while it still
        offers the tool and is of the same kind (configured or the client's)."""
        entry = self._by_name.get(mcp_function_name(label, name))
        if entry is None:
            return None
        server = entry[0]
        return server if server.label == label and (server.configured is not None) == configured else None

    def collision(self, client_tools: list[dict[str, Any]]) -> Collision | None:
        """The first function name reachable from two servers, or from a server and a client ``function`` tool. The
        label in a name keeps two servers apart unless their labels and tool names run together (``a__b`` with
        ``c`` and ``a`` with ``b__c``). A client tool never shadows a configured one: the clash names both."""
        owners: dict[str, McpServer | None] = {
            t["name"]: None for t in client_tools if t.get("type") == "function" and isinstance(t.get("name"), str)
        }
        for server in self._servers:
            for tool in self._listed.get(server.label, []):
                name = mcp_function_name(server.label, tool.name)
                if name not in owners:
                    owners[name] = server
                    continue
                owner = owners[name]
                if owner is not None and owner.label == server.label:
                    continue
                return _collision(name, owner, server)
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
