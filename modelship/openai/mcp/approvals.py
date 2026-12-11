"""Approval state for the MCP tool loop: each stored response's :class:`McpState`
(the approval request it left pending and the approvals its chain answered), and
:func:`resolve_approvals`, which checks a continued request's answers against its
parent's state before anything runs.

The gateway resolves approvals where it resolves ``previous_response_id`` and
stores each response's state in its record (``state/responses.py``); ``mcp/loop.py``
runs the approved call. The module imports only the protocol layer.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from modelship.openai.protocol import ErrorResponse, create_error_response

_REQUEST_TYPE = "mcp_approval_request"
_RESPONSE_TYPE = "mcp_approval_response"


class ApprovalRejectionError(Exception):
    """A 400 ``invalid_request_error`` for a malformed approval interaction,
    raised by :func:`resolve_approvals` before anything runs. Carries the full
    ``ErrorResponse`` that every caller (HTTP, background, WebSocket) renders."""

    def __init__(self, err: ErrorResponse):
        self.err = err
        super().__init__(err.error.message)


@dataclass
class Approval:
    """One resolved approval: the stored request item it answers and how the
    client answered. The call's name, ``server_label`` and arguments come from
    the stored request, never from the client's response; ``configured`` is
    whether the server that asked was a configured one, which the call must run on
    again."""

    request: dict
    approve: bool
    reason: str | None
    configured: bool = False


@dataclass
class McpState:
    """A stored response's approval state, as the next request in its chain
    needs it: the ``mcp_approval_request`` it emitted and left pending (a
    response asks for at most one), the ids of every approval request its
    chain answered, and the servers it had, label -> fingerprint, which its
    ``mcp_list_tools`` items are reused by, with the labels of those that were
    configured and the ``instructions`` the servers gave (label -> text), which
    a reused listing brings back. Stored in the response's record, never in its
    output."""

    pending: dict | None = None
    answered: list[str] = field(default_factory=list)
    servers: dict[str, str] = field(default_factory=dict)
    configured: list[str] = field(default_factory=list)
    instructions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pending": self.pending,
            "answered": list(self.answered),
            "servers": dict(self.servers),
            "configured": list(self.configured),
            "instructions": dict(self.instructions),
        }

    @classmethod
    def from_dict(cls, value: Any) -> McpState:
        """The state stored as *value*; empty when there is none or it is malformed."""
        if not isinstance(value, dict):
            return cls()
        pending, answered = value.get("pending"), value.get("answered")
        if pending is not None and not (isinstance(pending, dict) and isinstance(pending.get("id"), str)):
            return cls()
        if not (isinstance(answered, list) and all(isinstance(rid, str) for rid in answered)):
            return cls()
        servers = value.get("servers") or {}
        if not (isinstance(servers, dict) and all(isinstance(v, str) for v in servers.values())):
            servers = {}
        configured = value.get("configured") or []
        if not (isinstance(configured, list) and all(isinstance(label, str) for label in configured)):
            configured = []
        instructions = value.get("instructions") or {}
        if not (isinstance(instructions, dict) and all(isinstance(v, str) for v in instructions.values())):
            instructions = {}
        return cls(
            pending=pending,
            answered=list(answered),
            servers=dict(servers),
            configured=list(configured),
            instructions=dict(instructions),
        )

    def after(
        self,
        approvals: list[Approval],
        asked: dict | None,
        servers: dict[str, str],
        configured: list[str],
        instructions: dict[str, str],
    ) -> McpState:
        """The state of a response that continues this one: it answered *approvals*, asked *asked*, if anything,
        and had the *servers*, *configured* of them the operator's, and the *instructions* those gave."""
        answered = [*self.answered, *(approval.request["id"] for approval in approvals)]
        return McpState(
            pending=asked,
            answered=answered,
            servers=dict(servers),
            configured=list(configured),
            instructions=dict(instructions),
        )


def _rejection(message: str, *, param: str | None = None) -> ApprovalRejectionError:
    return ApprovalRejectionError(create_error_response(message, err_type="invalid_request_error", param=param))


def _unknown_approval_rejection(request_id: Any) -> ApprovalRejectionError:
    return _rejection(
        f"The following MCP approval requests have approval responses but weren't passed as input: {request_id}"
    )


def resolve_approvals(state: McpState, turn_input: list[Any], mcp_labels: Collection[str]) -> list[Approval]:
    """Resolve the ``mcp_approval_response`` items of *turn_input* (a request's own
    new input) against its parent's *state*, empty for a request with no parent. *mcp_labels* are the
    ``server_label`` of every ``mcp`` tool the request sends.

    Raises :class:`ApprovalRejectionError` for an unknown request id, a
    duplicated approval, an input that repeats a stored approval-request item,
    an answer for a server the request doesn't enable, or a pending approval
    request left unanswered.
    """
    pending_id = state.pending["id"] if state.pending is not None else None
    stored_ids = {*state.answered, *([pending_id] if pending_id else [])}
    approvals: list[Approval] = []
    for item in turn_input:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == _REQUEST_TYPE:
            item_id = item.get("id")
            if isinstance(item_id, str) and item_id in stored_ids:
                raise _rejection(
                    f"Duplicate item found with id {item_id}. Remove duplicate items from your input and try again.",
                    param="input",
                )
        elif item_type == _RESPONSE_TYPE:
            request_id = item.get("approval_request_id")
            if not isinstance(request_id, str):
                raise _unknown_approval_rejection(request_id)
            if request_id in state.answered or any(a.request["id"] == request_id for a in approvals):
                raise _rejection(f"Duplicate MCP approval response for request ID {request_id}.")
            if request_id != pending_id or state.pending is None:
                raise _unknown_approval_rejection(request_id)
            approve = item.get("approve")
            if not isinstance(approve, bool):
                raise _rejection("mcp_approval_response requires a boolean 'approve' field.", param="input")
            server_label = state.pending.get("server_label")
            if server_label not in mcp_labels:
                raise _rejection(
                    f"Approval request {request_id} is for an MCP server that is not enabled "
                    f"(server_label={server_label})"
                )
            approvals.append(
                Approval(
                    request=state.pending,
                    approve=approve,
                    reason=item.get("reason"),
                    configured=server_label in state.configured,
                )
            )
    if pending_id is not None and not approvals:
        raise _rejection(f"The following MCP approval requests do not have an approval: {pending_id}")
    return approvals
