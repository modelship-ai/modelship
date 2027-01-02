"""What the gateway and the Responses app pass each other for a ``/v1/responses`` request: the conversation context it
brings in (:class:`McpLoopContext`) and what the app reports back just before the terminal event
(:class:`McpOutcome`). Kept apart from ``mcp/loop.py`` so the gateway never imports the ``mcp`` SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modelship.openai.mcp.approvals import Approval, McpState
from modelship.openai.mcp.attachments import CallAttachments


@dataclass
class McpLoopContext:
    """The conversation context a ``/v1/responses`` request carries: the stored
    tool listings it may reuse, its parent's approval ``state`` and the
    ``approvals`` its input answers, already checked. The gateway builds one for
    every request from ``resolve_previous``'s ``History`` or the WebSocket
    connection cache.

    The loop sets ``asked`` when the response ends with an approval request, and
    ``servers`` to the servers it had (label -> fingerprint), ``configured`` the labels of the operator's and
    ``instructions`` to what the servers said about themselves (label -> text); :meth:`next_state` is then the approval
    state the gateway stores with it. ``attachments`` are those the response's own MCP calls returned, stored with
    its items."""

    mcp_listings: dict[str, dict] = field(default_factory=dict)
    state: McpState = field(default_factory=McpState)
    approvals: list[Approval] = field(default_factory=list)
    asked: dict[str, Any] | None = None
    servers: dict[str, str] = field(default_factory=dict)
    configured: list[str] = field(default_factory=list)
    instructions: dict[str, str] = field(default_factory=dict)
    attachments: CallAttachments = field(default_factory=dict)

    def next_state(self) -> McpState:
        return self.state.after(self.approvals, self.asked, self.servers, self.configured, self.instructions)


@dataclass(frozen=True)
class McpOutcome:
    """What the gateway needs of a response the Responses app ran, streamed just before its terminal event and never
    sent to the client: the approval request it ended with, if any, and its servers, label -> fingerprint, with the
    labels of the configured ones, what the servers said about themselves and the attachments the calls returned,
    which the gateway stores with the response."""

    asked: dict[str, Any] | None
    servers: dict[str, str] = field(default_factory=dict)
    configured: list[str] = field(default_factory=list)
    instructions: dict[str, str] = field(default_factory=dict)
    attachments: CallAttachments = field(default_factory=dict)


__all__ = ["McpLoopContext", "McpOutcome"]
