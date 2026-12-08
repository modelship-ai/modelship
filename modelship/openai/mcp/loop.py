"""Server-side MCP tool execution for ``/v1/responses``, run by the gateway's MCP app
(``infer/mcp_deployment.py``).

Discovers a request's ``mcp`` tool servers and the operator's configured servers its
model selects, drives the tool-call loop against the
model's app, and stitches the resulting model turns into one logical outer response:
one ``response.created``, one monotonic ``sequence_number`` series, one
``output_index`` series, one terminal event. The loader never sees an ``mcp``
tool: it is expanded into plain ``function`` tools before each model call, so
this is loader-agnostic.

:class:`McpResponse` runs one response phase by phase; ``mcp/stitch.py``
renumbers a model turn's events, ``mcp/queue.py`` handles its calls in the
model's order, and ``mcp/output.py`` holds the response being built.

Public surface: :func:`wants_mcp` and :func:`mcp_labels`, which the gateway reads;
:class:`McpLoopContext` (what a request brings from its conversation, and the
approval state it leaves); :func:`stream_mcp_response`, what the app streams back:
event dicts, an :class:`McpOutcome` just before the terminal event, or an
``ErrorResponse`` first for a request it refuses. The gateway's relay
(``mcp/relay.py``) turns that into what a model's stream gives.
"""

from __future__ import annotations

import contextlib
import enum
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, cast

from pydantic import ValidationError
from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.logging import get_logger
from modelship.openai.mcp.approvals import Approval, McpState
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.executor import LocalExecutor, McpExecutor
from modelship.openai.mcp.output import EventStamper, ResponseOutput
from modelship.openai.mcp.queue import ApprovedCall, CallQueue, ToolIndex
from modelship.openai.mcp.servers import McpServer
from modelship.openai.mcp.spec import find_collision, split_mcp_tools
from modelship.openai.mcp.stitch import Stitcher, TurnResult
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.protocol.base import random_uuid
from modelship.openai.protocol.responses.schemas import McpListToolsItem, McpListToolsTool, ResponsesRequest
from modelship.openai.utils import affinity
from modelship.openai.utils.responses import ResponsesApiError, as_input_items

logger = get_logger("openai.mcp.loop")

# Loader turns per response; matches LocalAI's agent.max_iterations default.
DEFAULT_TURN_CAP = 10


def wants_mcp(request: ResponsesRequest) -> bool:
    """Whether *request* declares at least one ``mcp`` tool."""
    return any(isinstance(t, dict) and t.get("type") == "mcp" for t in (request.tools or []))


def mcp_labels(request: ResponsesRequest) -> set[str]:
    """The ``server_label`` of every ``mcp`` tool *request* declares."""
    return {
        t["server_label"]
        for t in (request.tools or [])
        if isinstance(t, dict) and t.get("type") == "mcp" and isinstance(t.get("server_label"), str)
    }


def _mcp_error(message: str) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            message, err_type="invalid_request_error", status_code=HTTPStatus.BAD_REQUEST, param="tools"
        )
    )


def _tools_as_functions(tools: ToolIndex) -> list[dict[str, Any]]:
    return [
        {"type": "function", "name": name, "description": tool.description, "parameters": tool.input_schema}
        for name, (_server, tool) in tools.items()
    ]


def _stored_tools(server: McpServer, listing: dict | None) -> list[McpListToolsTool] | None:
    """The tools of *listing*, a stored one of *server*'s label, while it still describes *server*: a configured
    server's by its fingerprint, a client's by its URL and ``allowed_tools``."""
    if listing is None:
        return None
    if server.configured is not None:
        if listing.get("fingerprint") != server.configured.fingerprint:
            return None
    elif listing.get("server_url") != server.target.url or not server.policy.same_allowed_tools(
        listing.get("allowed_tools")
    ):
        return None
    try:
        tools = [McpListToolsTool.model_validate(tool) for tool in listing["tools"]]
    except ValidationError:
        return None
    return server.offered(tools)


def _warn_declined_unknown(server: McpServer, tools: list[McpListToolsTool]) -> None:
    if server.configured is None:
        return
    if unknown := sorted(server.configured.declined - {tool.name for tool in tools}):
        logger.warning("mcp server %r offers no tool %s, which declined_tools names", server.label, ", ".join(unknown))


@dataclass
class McpLoopContext:
    """The conversation context a ``/v1/responses`` request carries: the stored
    tool listings it may reuse, its parent's approval ``state`` and the
    ``approvals`` its input answers, already checked. The gateway builds one for
    every request from ``resolve_previous``'s ``History`` or the WebSocket
    connection cache.

    The loop sets ``asked`` when the response ends with an approval request, and
    ``configured`` to the configured servers it had (label -> fingerprint);
    :meth:`next_state` is then the approval state the gateway stores with it."""

    mcp_listings: dict[str, dict] = field(default_factory=dict)
    state: McpState = field(default_factory=McpState)
    approvals: list[Approval] = field(default_factory=list)
    asked: dict[str, Any] | None = None
    configured: dict[str, str] = field(default_factory=dict)

    def next_state(self) -> McpState:
        return self.state.after(self.approvals, self.asked, self.configured)


@dataclass(frozen=True)
class McpOutcome:
    """What the gateway needs of a response the MCP app ran, streamed just before its terminal event and never sent
    to the client: the approval request it ended with, if any, and its configured servers, label -> fingerprint,
    which the gateway stores with the response."""

    asked: dict[str, Any] | None
    configured: dict[str, str] = field(default_factory=dict)


class TurnOutcome(enum.Enum):
    """How a model turn left the response."""

    CONTINUE = enum.auto()  # its MCP calls ran: the model goes again
    FOR_CLIENT = enum.auto()  # it ended at a call the client must answer
    DONE = enum.auto()  # it made no call
    INCOMPLETE = enum.auto()
    FAILED = enum.auto()


class McpResponse:
    """One ``/v1/responses`` request with ``mcp`` tools, run phase by phase:
    :meth:`check`, :meth:`discover`, :meth:`resume`, then :meth:`model_turn`
    until a turn ends the response, then :meth:`finish`. :meth:`run` drives
    them and owns the response's limits. *call_args* are what each model call
    passes after the request and before *identity*: the headers, the disconnect
    registry and the request id. *configured* are the configured servers the
    request's model selects, which follow the client's own."""

    def __init__(
        self,
        handle: DeploymentHandle,
        request: ResponsesRequest,
        call_args: tuple[Any, ...],
        identity: str,
        response_id: str,
        executor: McpExecutor,
        context: McpLoopContext,
        egress: EgressPolicy,
        configured: list[McpServer] | None = None,
    ) -> None:
        self._handle = handle
        self._configured = list(configured or [])
        self._egress = egress
        self._request = request
        self._call_args = (*call_args, identity)
        self._response_id = response_id
        self._context = context
        self._input = as_input_items(request.input)
        self._session_id = affinity.responses_key(request, identity)
        self._stamper = EventStamper()
        self._output = ResponseOutput(request, response_id)
        self._tools: ToolIndex = {}
        self._executor = executor
        self._queue = CallQueue(self._tools, executor, self._stamper, self._output)
        self._stitcher = Stitcher(self._stamper, self._output)
        self._servers: list[McpServer] = []
        self._other_tools: list[Any] = []
        self._failure: dict[str, Any] | ErrorResponse | None = None
        self._incomplete_reason: str | None = None
        self.outcome = TurnOutcome.FAILED  # set by each model_turn

    async def run(self) -> AsyncGenerator[dict[str, Any] | McpOutcome | ErrorResponse, None]:
        error = self.check()
        if error is not None:
            yield error
            return
        created = self._output.response("in_progress", with_output=False)
        yield self._stamper.stamp("response.created", response=created)
        yield self._stamper.stamp("response.in_progress", response=created)

        async for event in self.discover():
            yield event
        if self._failure is None:
            async for event in self.resume():
                yield event
            async for event in self._turns():
                yield event
        final = self._failure if self._failure is not None else self.finish()
        yield McpOutcome(asked=self._context.asked, configured=self._context.configured)
        yield final

    def check(self) -> ErrorResponse | None:
        """Refuse a request the loop can't run, before ``response.created``."""
        try:
            client_servers, self._other_tools = split_mcp_tools(self._request.tools)
            configured = {server.label for server in self._configured}
            for server in client_servers:
                if server.label in configured:
                    raise _mcp_error(f"server_label {server.label!r} is the name of a configured mcp server.")
                if (reason := self._egress.check(server.target.url)) is not None:
                    raise _mcp_error(reason)
            self._servers = [*client_servers, *self._configured]
            tool_choice = self._request.tool_choice
            if isinstance(tool_choice, dict) and tool_choice.get("type") == "mcp":
                raise _mcp_error("tool_choice forcing a specific mcp tool is not supported.")
            if self._request.previous_response_id is None and any(
                isinstance(item, dict) and item.get("type") == "mcp_approval_response" for item in self._input
            ):
                # An mcp_approval_request only ever exists as output from a prior, stored
                # response — without previous_response_id there is no genuine one to
                # resume, so a same-request approval_request/approval_response pair can
                # only be self-supplied, bypassing the require_approval pause entirely.
                raise ResponsesApiError(
                    create_error_response(
                        "mcp_approval_response requires previous_response_id: an approval can only be "
                        "resumed from a prior response's own mcp_approval_request, not supplied directly "
                        "on a fresh request.",
                        err_type="invalid_request_error",
                        status_code=HTTPStatus.BAD_REQUEST,
                        param="input",
                    )
                )
        except ResponsesApiError as exc:
            return exc.err
        return None

    async def discover(self) -> AsyncGenerator[dict[str, Any], None]:
        """List each server's tools, or reuse the listing the conversation holds. A client server that can't be
        listed fails the response; a configured one is left out of it."""
        discovered: dict[str, list[McpListToolsTool]] = {}
        stamp = self._stamper.stamp
        self._context.configured = {s.label: s.configured.fingerprint for s in self._configured if s.configured}
        for server in self._servers:
            tools = _stored_tools(server, self._context.mcp_listings.get(server.label))
            if tools is None:
                oi = self._output.claim()
                item = McpListToolsItem(id=f"mcpl_{random_uuid()}", server_label=server.label, tools=[])
                yield stamp("response.output_item.added", oi, item=item.model_dump(mode="json"))
                yield stamp("response.mcp_list_tools.in_progress", oi, item_id=item.id)
                listing = await self._executor.list_tools(server)
                if listing.error is not None:
                    item = item.model_copy(update={"error": listing.error})
                    self._output.put(oi, item.model_dump(mode="json"))
                    yield stamp("response.mcp_list_tools.failed", oi, item_id=item.id)
                    yield stamp("response.output_item.done", oi, item=item.model_dump(mode="json"))
                    if server.configured is not None:
                        continue
                    self._fail(f"mcp server {server.label!r} discovery failed: {listing.error}", "server_error")
                    return
                _warn_declined_unknown(server, listing.tools)
                tools = server.offered(listing.tools)
                item = item.model_copy(update={"tools": tools})
                self._output.put(oi, item.model_dump(mode="json"))
                yield stamp("response.mcp_list_tools.completed", oi, item_id=item.id)
                yield stamp("response.output_item.done", oi, item=item.model_dump(mode="json"))
            discovered[server.label] = tools
            for tool in tools:
                self._tools[tool.name] = (server, tool)
        collision = find_collision(self._servers, discovered, self._other_tools)
        if collision is not None:
            self._fail(collision.message, "server_error" if collision.operator else "invalid_prompt")

    async def resume(self) -> AsyncGenerator[dict[str, Any], None]:
        """Run the call the client approved; a denied one runs nothing (the
        model learns of it from the input)."""
        for approval in self._context.approvals:
            if not approval.approve:
                continue
            if self._cap_reached():
                return
            request = approval.request
            call = ApprovedCall(
                name=request.get("name", ""),
                server_label=request.get("server_label", ""),
                arguments=request.get("arguments", ""),
                approval_request_id=request["id"],
                configured=approval.configured,
            )
            async for event in self._queue.run_approved(call):
                yield event

    async def _turns(self) -> AsyncGenerator[dict[str, Any], None]:
        """Model turns until one ends the response, within the response's limits."""
        for turn in range(DEFAULT_TURN_CAP):
            if self._cap_reached():
                return
            budget = self._output_budget()
            if budget is not None and budget <= 0:
                self._incomplete_reason = "max_output_tokens"
                return
            async for event in self.model_turn(turn, budget):
                yield event
            if self.outcome is not TurnOutcome.CONTINUE:
                return
        self._incomplete_reason = "max_tool_calls"

    def _cap_reached(self) -> bool:
        """Whether the response ran ``max_tool_calls`` calls, approved ones
        included; checked before each call or turn, it ends the response."""
        max_tool_calls = self._request.max_tool_calls
        if max_tool_calls is None or self._queue.outcome.ran < max_tool_calls:
            return False
        self._incomplete_reason = "max_tool_calls"
        return True

    def _output_budget(self) -> int | None:
        budget = self._request.max_output_tokens
        if budget is not None and self._output.usage is not None:
            budget -= self._output.usage.output_tokens
        return budget

    async def model_turn(self, turn: int, budget: int | None) -> AsyncGenerator[dict[str, Any], None]:
        """One model turn and its calls; sets :attr:`outcome`."""
        self.outcome = TurnOutcome.FAILED
        inner_request = self._request.model_copy(
            update={
                "input": [*self._input, *self._output.items()],
                "tools": [*self._other_tools, *_tools_as_functions(self._tools)],
                # A forced tool_choice is a one-shot nudge, not a standing constraint —
                # reapplying it every turn would force tool calls forever.
                "tool_choice": self._request.tool_choice if turn == 0 else "auto",
                "stream": True,
                "previous_response_id": None,
                "background": False,
                "max_tool_calls": None,
                "max_output_tokens": budget,
            }
        )
        inner_gen = cast(
            "DeploymentResponseGenerator[Any]",
            self._handle.respond.options(stream=True, session_id=self._session_id).remote(
                inner_request, *self._call_args
            ),
        )
        result = TurnResult()
        try:
            async for event in self._stitcher.run_turn(inner_gen, result, self._queue):
                yield event
        finally:
            if not result.read_to_end:
                # Stopped at a call that ends the turn, or closed early: the model stops too.
                with contextlib.suppress(Exception):
                    inner_gen.cancel()

        if result.error is not None:
            self._failure = result.error
            return
        if result.failed is not None:
            failed = {**result.failed, "id": self._response_id}
            self._failure = self._stamper.stamp("response.failed", response=failed)
            return

        if result.incomplete is not None:
            self._incomplete_reason = result.incomplete.get("reason")
            self.outcome = TurnOutcome.INCOMPLETE
        elif self._queue.turn_over:
            self.outcome = TurnOutcome.FOR_CLIENT
        elif not result.calls:
            self.outcome = TurnOutcome.DONE
        else:
            self.outcome = TurnOutcome.CONTINUE

    def finish(self) -> dict[str, Any]:
        """The response's terminal event; records the approval it asked, if any."""
        self._context.asked = self._queue.outcome.asked
        if self._incomplete_reason is not None:
            response = self._output.response("incomplete", incomplete_reason=self._incomplete_reason)
            return self._stamper.stamp("response.incomplete", response=response)
        return self._stamper.stamp("response.completed", response=self._output.response("completed"))

    def _fail(self, message: str, code: str) -> None:
        response = self._output.response("failed", error={"code": code, "message": message})
        self._failure = self._stamper.stamp("response.failed", response=response)


async def stream_mcp_response(
    handle: DeploymentHandle,
    request: ResponsesRequest,
    call_args: tuple[Any, ...],
    identity: str,
    *,
    egress: EgressPolicy,
    context: McpLoopContext,
    response_id: str | None = None,
    executor: McpExecutor | None = None,
    configured: list[McpServer] | None = None,
) -> AsyncGenerator[dict[str, Any] | McpOutcome | ErrorResponse, None]:
    """The events of one MCP response against the model behind *handle*, streamed whatever ``request.stream`` says;
    *call_args* are the headers, the disconnect registry and the request id every model call passes, and
    *configured* the configured servers the model selects."""
    gen = McpResponse(
        handle,
        request,
        call_args,
        identity,
        response_id or f"resp_{random_uuid()}",
        executor if executor is not None else LocalExecutor(),
        context,
        egress,
        configured,
    ).run()
    try:
        async for item in gen:
            yield item
    finally:
        # Closed rather than left to GC, so a model turn's own finally (which cancels its model call) runs now.
        with contextlib.suppress(Exception):
            await gen.aclose()


__all__ = [
    "DEFAULT_TURN_CAP",
    "McpLoopContext",
    "McpOutcome",
    "McpResponse",
    "mcp_labels",
    "stream_mcp_response",
    "wants_mcp",
]
