"""The approvals a realtime session's MCP calls wait for: a call that needs the client's say waits here until its
`mcp_approval_response` answers the request, however long that takes."""

import asyncio
from dataclasses import dataclass

from modelship.openai.protocol.realtime import McpApprovalResponse, RealtimeError


@dataclass(frozen=True)
class Decision:
    """The client's answer to an approval request: *approved*, or rejected for *reason*."""

    approved: bool
    reason: str | None = None


class McpApprovals:
    """The approval requests waiting for an answer, by request id. A request is answered once: an id that was
    answered, dropped or never asked is unknown."""

    def __init__(self) -> None:
        self._waiting: dict[str, asyncio.Future[Decision | None]] = {}

    def ask(self, request_id: str) -> asyncio.Future[Decision | None]:
        """Starts waiting for *request_id*'s answer; the future's result is the decision, None once it was dropped."""
        waiting: asyncio.Future[Decision | None] = asyncio.get_running_loop().create_future()
        self._waiting[request_id] = waiting
        return waiting

    def check(self, request_id: str) -> RealtimeError | None:
        """The error for an answer to a request nobody waits for, or None."""
        if request_id in self._waiting:
            return None
        return RealtimeError(
            message=f"MCP approval request ID {request_id!r} not found.",
            code="mcp_approval_request_not_found",
            param="approval_request_id",
        )

    def answer(self, response: McpApprovalResponse) -> None:
        """Hands the client's *response* to the call waiting for it, which `check` found."""
        waiting = self._waiting.pop(response.approval_request_id)
        waiting.set_result(Decision(response.approve, response.reason))

    def drop(self, request_id: str) -> None:
        """Stops waiting for *request_id*: its call never runs, and an answer to it is unknown from now on."""
        waiting = self._waiting.pop(request_id, None)
        if waiting is not None and not waiting.done():
            waiting.set_result(None)
