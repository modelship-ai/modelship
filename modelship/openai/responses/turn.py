"""One ``/v1/responses`` request on its way to its model or the MCP app, the same whichever transport took it: HTTP,
the WebSocket and background runs each prepare a :class:`ResponsesTurn`, read its events and only frame, send or
store them their own way. :class:`TurnTally` folds those events into how the turn ended."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Collection
from dataclasses import dataclass
from typing import Any, Literal, cast

from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.infer.infer_config import CallContext
from modelship.openai.mcp.approvals import McpState
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.relay import run_on_mcp_app
from modelship.openai.protocol import ErrorResponse, ResponseObject, ResponsesRequest
from modelship.openai.protocol.responses.streaming import ending
from modelship.openai.responses.history import HistorySource, as_input_items, resume_from
from modelship.openai.responses.persistence import persist_response
from modelship.openai.state import responses as responses_state
from modelship.openai.state.responses import mcp_listings_in
from modelship.openai.utils import affinity
from modelship.openai.utils.remote_stream import RemoteStream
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
        servers an approval may answer for. Raises ``ResponsesApiError`` before anything runs."""
        input_items = as_input_items(request.input)
        parent = None
        if request.previous_response_id is not None:
            parent = await history.parent(request.previous_response_id)
            request.input = [*parent.items, *input_items]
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
            return as_input_items(self.request.input)
        return self.input_items

    def events(
        self,
        model: DeploymentHandle,
        mcp_app: DeploymentHandle | None,
        call: CallContext,
        response_id: str | None = None,
    ) -> AsyncGenerator[Any, None]:
        """The turn's stream from the MCP app when *mcp_app* runs it, else from *model*. Closed before the
        response's end, it cancels the call behind it."""
        if mcp_app is not None:
            return run_on_mcp_app(mcp_app, model, self.request, self.context, call, response_id)
        # Ray's stub widens remote() to a union since it doesn't overload on the stream literal.
        stream = cast(
            "DeploymentResponseGenerator[Any]",
            model.respond.options(stream=True, session_id=affinity.responses_key(self.request, call.identity)).remote(
                self.request, call, response_id
            ),
        )
        return _model_events(stream)

    def persisted(
        self, events: AsyncIterator[Any], store: StateStore, identity: str, *, conditional: bool = False
    ) -> AsyncGenerator[Any, None]:
        """*events*, storing the turn as its end passes; *conditional* as ``persist_response`` takes it."""
        return persist_response(
            events,
            store,
            identity=identity,
            parent=self.parent.position if self.parent is not None else None,
            input_items=self.stored_input,
            conditional=conditional,
            mcp_state=self.context.next_state,
        )

    def as_parent(self, response: dict[str, Any]) -> responses_state.History:
        """The conversation up to *response*, which this turn ended with, for a transport that keeps it itself."""
        fresh = mcp_listings_in(response, self.context.servers, self.context.instructions)
        listings = {**self.context.mcp_listings, **fresh}
        return responses_state.History(
            items=[*as_input_items(self.request.input), *(response.get("output") or [])],
            position=None,
            mcp_listings={label: listing for label, listing in listings.items() if listing is not None},
            mcp=self.context.next_state(),
        )


async def _model_events(stream: DeploymentResponseGenerator[Any]) -> AsyncGenerator[Any, None]:
    """*stream*'s items; once the client has the response's end, a response sent whole or a refusal, the model call
    is left to run out."""
    answered = False
    async with RemoteStream(stream, ended=lambda: answered) as items:
        async for item in items:
            answered = answered or isinstance(item, ResponseObject | ErrorResponse) or ending(item) is not None
            yield item


@dataclass
class TurnTally:
    """How a turn's stream ended, folded from its items: *end* and the *response* it carried, or the *error* it was
    refused or failed with; *error_type* names the failure for the request's metrics."""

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

    def outcome(self, left: bool) -> tuple[str, str | None]:
        """The status and error type the request's metrics record; *left* is whether the client went before it."""
        if self.error_type is not None:
            return "error", self.error_type
        return ("cancelled", None) if left else ("ok", None)


__all__ = ["ResponsesTurn", "TurnTally"]
