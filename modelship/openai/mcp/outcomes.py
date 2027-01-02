"""What an MCP server answered, as plain data: a handshake, a listing, a tool call's outcome and why one failed.
Kept apart from ``mcp/client.py`` so the gateway and pipeline replicas, which only pass these along, never import the
``mcp`` SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.protocol.responses.schemas import McpListToolsTool

if TYPE_CHECKING:
    from mcp_types import DiscoverResult

McpFailureKind = Literal["tool_execution_error", "protocol_error", "http_error"]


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
    """A server's tools, every page of them, its handshake and the ``instructions`` it gave when connected to (None
    when it gave none, or only blanks); or why the tools couldn't be listed, and whether the server refused the
    credentials."""

    tools: list[McpListToolsTool] = field(default_factory=list)
    handshake: Handshake | None = None
    error: str | None = None
    unauthorized: bool = False
    instructions: str | None = None


@dataclass(frozen=True)
class McpFailure:
    """Why a tool call failed, in the shape OpenAI's Realtime API reports it on an ``mcp_call`` item."""

    kind: McpFailureKind
    message: str
    code: int | None = None


@dataclass
class CallOutcome:
    """A tool call's output, the text of its result, with the ``attachments`` beside it (``mcp/attachments.py``), or why
    it failed (``error`` as text, ``failure`` typed), whether the server refused the credentials, and the handshake the
    call made when it was given none."""

    output: str = ""
    attachments: list[dict[str, Any]] = field(default_factory=list)
    handshake: Handshake | None = None
    error: str | None = None
    failure: McpFailure | None = None
    unauthorized: bool = False


@dataclass(frozen=True)
class ServerListing:
    """One listing of *server*: the tools it offers a response (its policy's allowed ones, less a configured
    server's declined ones) and the policy that decides which of them ask for approval; or why it couldn't be
    listed, in ``outcome``. ``description`` is the server's, which a caller outside the Responses app can't know for a
    configured server."""

    outcome: ListOutcome
    policy: ToolPolicy
    description: str | None = None


__all__ = ["CallOutcome", "Handshake", "ListOutcome", "McpFailure", "McpFailureKind", "ServerListing"]
