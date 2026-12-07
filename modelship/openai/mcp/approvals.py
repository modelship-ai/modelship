"""Approval state for the MCP tool loop: which ``mcp_approval_request`` items a
stored conversation chain emitted and which of them are already answered.

``state/responses.py`` builds an index from stored turns; ``mcp/loop.py``
resolves a request's own new input against it. The module imports only the
protocol layer; ``state/responses.py`` and ``mcp/loop.py`` both import it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modelship.openai.protocol import ErrorResponse, create_error_response

_REQUEST_TYPE = "mcp_approval_request"
_RESPONSE_TYPE = "mcp_approval_response"


class ApprovalRejectionError(Exception):
    """A 400 ``invalid_request_error`` for a malformed approval interaction,
    raised by :func:`resolve_approvals` before the loop emits anything. Carries
    the full ``ErrorResponse`` that every caller (HTTP, background, WebSocket)
    renders."""

    def __init__(self, err: ErrorResponse):
        self.err = err
        super().__init__(err.error.message)


@dataclass
class ApprovalIndex:
    """A keyed lookup over one stored conversation chain's items: the
    ``mcp_approval_request`` items its turns emitted as output and the ids its
    turns' inputs already answered. Only outputs count as requests; an input item
    is never one to answer. :func:`copy` gives each turn its own view."""

    requests: dict[str, dict] = field(default_factory=dict)
    answered: set[str] = field(default_factory=set)

    def record(self, inputs: list[Any], outputs: list[Any]) -> None:
        """Fold one stored turn in: the approval requests in its output become
        answerable and the approval responses in its input count as answered,
        including a turn that failed before the call ran."""
        for item in outputs:
            if isinstance(item, dict) and item.get("type") == _REQUEST_TYPE:
                item_id = item.get("id")
                if isinstance(item_id, str) and item_id:
                    self.requests[item_id] = item
        for item in inputs:
            if isinstance(item, dict) and item.get("type") == _RESPONSE_TYPE:
                request_id = item.get("approval_request_id")
                if isinstance(request_id, str) and request_id:
                    self.answered.add(request_id)

    def copy(self) -> ApprovalIndex:
        return ApprovalIndex(requests=dict(self.requests), answered=set(self.answered))


@dataclass
class Approval:
    """One resolved approval: the stored request item it answers and how the
    client answered. The call's name, ``server_label`` and arguments come from
    the stored request, never from the client's response."""

    request: dict
    approve: bool
    reason: str | None


def _unknown_approval_rejection(request_id: Any) -> ApprovalRejectionError:
    return ApprovalRejectionError(
        create_error_response(
            f"mcp_approval_response references unknown approval_request_id {request_id!r}.",
            err_type="invalid_request_error",
        )
    )


def resolve_approvals(index: ApprovalIndex, turn_input: list[Any]) -> list[Approval]:
    """Resolve the ``mcp_approval_response`` items of *turn_input* (this
    request's own new input) against *index*.

    Raises :class:`ApprovalRejectionError` for an unknown request id, a
    duplicated approval, or an input that repeats a stored approval-request item.
    """
    approvals: list[Approval] = []
    answered_here: set[str] = set()
    for item in turn_input:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == _REQUEST_TYPE:
            item_id = item.get("id")
            if isinstance(item_id, str) and item_id in index.requests:
                raise ApprovalRejectionError(
                    create_error_response(
                        f"Duplicate item found with id {item_id}. Remove duplicate items from your input and try again.",
                        err_type="invalid_request_error",
                        param="input",
                    )
                )
        elif item_type == _RESPONSE_TYPE:
            request_id = item.get("approval_request_id")
            if not isinstance(request_id, str):
                raise _unknown_approval_rejection(request_id)
            if request_id in answered_here or request_id in index.answered:
                raise ApprovalRejectionError(
                    create_error_response(
                        f"Duplicate MCP approval response for request ID {request_id}.",
                        err_type="invalid_request_error",
                    )
                )
            request = index.requests.get(request_id)
            if request is None:
                raise _unknown_approval_rejection(request_id)
            approve = item.get("approve")
            if not isinstance(approve, bool):
                raise ApprovalRejectionError(
                    create_error_response(
                        "mcp_approval_response requires a boolean 'approve' field.",
                        err_type="invalid_request_error",
                        param="input",
                    )
                )
            answered_here.add(request_id)
            approvals.append(Approval(request=request, approve=approve, reason=item.get("reason")))
    return approvals
