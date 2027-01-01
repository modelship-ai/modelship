"""One ``/v1/responses`` request with its conversation resolved, the same whichever transport took it: HTTP, the
WebSocket and background runs each prepare a :class:`ResponsesTurn`, run it on its
:class:`~modelship.openai.responses.targets.TurnTarget` and only frame, send or store its events their own way.
:class:`TurnOutcome` remembers how a turn's stream ended, for the transports that act on it afterwards."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Collection
from dataclasses import dataclass
from typing import Any, Literal

from modelship.openai.mcp.approvals import McpState
from modelship.openai.mcp.attachments import CallAttachments
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.protocol import ErrorResponse, ResponsesRequest
from modelship.openai.protocol.responses.streaming import ending
from modelship.openai.responses.history import HistorySource, resume_from
from modelship.openai.responses.input_items import client_input_items
from modelship.openai.responses.persistence import CreateRecord, TerminalWrite, persist_response
from modelship.openai.state import responses as responses_state
from modelship.openai.state.responses import mcp_listings_in
from modelship.state import StateStore


@dataclass
class ResponsesTurn:
    """A request with its conversation resolved: *input_items* its own input, *parent* the conversation it
    continues, if any, and *context* what the MCP loop carries in and out of it."""

    request: ResponsesRequest
    input_items: list[Any]
    parent: responses_state.History | None
    context: McpLoopContext

    @classmethod
    async def prepare(
        cls, request: ResponsesRequest, history: HistorySource, mcp_labels: Collection[str]
    ) -> ResponsesTurn:
        """*request* with its parent's conversation before its own input and the approvals that input answers
        resolved against the parent's state, which is empty for a request with no parent; *mcp_labels* are the MCP
        servers an approval may answer for. Raises ``ResponsesApiError`` before anything runs, for a malformed input
        item too."""
        input_items = client_input_items(request.input)
        parent = None
        if request.previous_response_id is not None:
            parent = await history.parent(request.previous_response_id)
            request.input = [*parent.model_items, *input_items]
        state = parent.mcp if parent is not None else McpState()
        context = McpLoopContext(
            mcp_listings=parent.mcp_listings if parent is not None else {},
            state=state,
            approvals=resume_from(state, input_items, mcp_labels),
        )
        return cls(request, input_items, parent, context)

    @property
    def stored_input(self) -> list[Any]:
        """The input stored with the response: its own, or the whole conversation when its parent isn't stored."""
        if self.parent is not None and self.parent.position is None:
            return [*self.parent.items, *self.input_items]
        return self.input_items

    def _attachments(self, *, unstored_only: bool) -> CallAttachments:
        """The attachments of the response's MCP calls, after those of its parent's conversation, which are left
        out with *unstored_only* when the store holds them already."""
        if self.parent is None or (unstored_only and self.parent.position is not None):
            return self.context.attachments
        return {**self.parent.attachments, **self.context.attachments}

    def persisted(
        self, events: AsyncIterator[Any], store: StateStore, identity: str, write: TerminalWrite | None = None
    ) -> AsyncGenerator[Any, None]:
        """*events*, storing the turn as its end passes with *write*, by default creating its whole record."""
        if write is None:
            write = CreateRecord(self.parent.position if self.parent is not None else None, self.stored_input)
        return persist_response(
            events,
            store,
            identity=identity,
            write=write,
            mcp_state=self.context.next_state,
            attachments=lambda: self._attachments(unstored_only=True),
        )

    def as_parent(self, response: dict[str, Any]) -> responses_state.History:
        """The conversation up to *response*, which this turn ended with, for a transport that keeps it itself."""
        fresh = mcp_listings_in(response, self.context.servers, self.context.instructions)
        listings = {**self.context.mcp_listings, **fresh}
        return responses_state.History(
            items=[*(self.parent.items if self.parent else []), *self.input_items, *(response.get("output") or [])],
            position=None,
            mcp_listings={label: listing for label, listing in listings.items() if listing is not None},
            mcp=self.context.next_state(),
            attachments=self._attachments(unstored_only=False),
        )


@dataclass
class TurnOutcome:
    """How a turn's stream ended, from each item it `observe`s: *end*, whether a terminal event finished or failed
    it, and the *response* that event carried; or the *error* it was refused or failed with. *error_type* names the
    failure for the request's metrics."""

    end: Literal["finished", "failed"] | None = None
    response: dict[str, Any] | None = None
    error: ErrorResponse | None = None
    error_type: str | None = None

    def observe(self, item: Any) -> None:
        if isinstance(item, ErrorResponse):
            self.fail(item, "inference_error")
            return
        end = ending(item)
        if end is None:
            return
        self.end, self.response = end, item.get("response")
        if end == "failed":
            self.error_type = "stream_error"

    def fail(self, error: ErrorResponse, error_type: str) -> None:
        self.error, self.error_type = error, error_type

    def metrics_status(self, left: bool) -> tuple[str, str | None]:
        """The status and error type the request's metrics record; *left* is whether the client went before it."""
        if self.error_type is not None:
            return "error", self.error_type
        return ("cancelled", None) if left else ("ok", None)


__all__ = ["ResponsesTurn", "TurnOutcome"]
