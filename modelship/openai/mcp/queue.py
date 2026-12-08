"""The MCP loop's call queue: the calls of a model turn, handed over one by one
in the model's order, or the one call a client approved. A free MCP call runs;
one that needs approval asks for it and ends the turn; a client function call
goes to the client and ends the turn. ``mcp/loop.py`` makes one per response and
gives it to ``mcp/stitch.py`` as the turn's :class:`~modelship.openai.mcp.stitch.CallHandler`.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from modelship.openai.mcp.client import CallOutcome
from modelship.openai.mcp.executor import McpExecutor
from modelship.openai.mcp.output import EventStamper, ResponseOutput
from modelship.openai.mcp.servers import McpServer
from modelship.openai.mcp.stitch import ModelCall
from modelship.openai.protocol.base import random_uuid
from modelship.openai.protocol.responses.schemas import McpApprovalRequestItem, McpCallItem, McpListToolsTool

ToolIndex = dict[str, tuple[McpServer, McpListToolsTool]]


@dataclass
class ApprovedCall:
    """An MCP call the client approved: its stored request item's name,
    ``server_label`` and arguments, run under the request's id, on a configured
    server when the one that asked was configured."""

    name: str
    server_label: str
    arguments: str
    approval_request_id: str
    configured: bool = False


@dataclass
class QueueOutcome:
    """What the queue did in this response: how many calls ran, the approval
    request it asked, and whether a client call ended its turn."""

    ran: int = 0
    asked: dict[str, Any] | None = None
    client_call: bool = False


@dataclass
class CallQueue:
    """Handles calls in order, emitting each as it goes. ``outcome`` adds up over
    the response."""

    tools: ToolIndex
    executor: McpExecutor
    stamper: EventStamper
    output: ResponseOutput
    outcome: QueueOutcome = field(default_factory=QueueOutcome)

    @property
    def turn_over(self) -> bool:
        """Whether a call ended the model's turn: it asked for an approval or
        went to the client."""
        return self.outcome.asked is not None or self.outcome.client_call

    async def run_approved(self, call: ApprovedCall) -> AsyncGenerator[dict[str, Any], None]:
        """Run *call*, or fail it when its tool is no longer offered on its server, of the same kind."""
        server = entry[0] if (entry := self.tools.get(call.name)) is not None else None
        if (
            server is not None
            and server.label == call.server_label
            and (server.configured is not None) == call.configured
        ):
            invoke = partial(self.executor.call_tool, server, call.name, call.arguments)
        else:
            invoke = partial(_not_offered, call)
        async for event in self._run(call.server_label, call.name, call.arguments, call.approval_request_id, invoke):
            yield event

    async def handle(self, call: ModelCall) -> AsyncGenerator[dict[str, Any], None]:
        """Handle one call a model turn finished: a client function goes to the
        client and ends the turn; an MCP call that needs approval asks for it and
        ends the turn; a free one runs."""
        entry = self.tools.get(call.name)
        if entry is None:
            for event in self._to_client(call):
                yield event
            self.outcome.client_call = True
            return
        server, tool = entry
        if call.cut_off:
            for event in self._cut_off(server, call):
                yield event
        elif server.policy.requires_approval(tool):
            for event in self._ask(server, call):
                yield event
        else:
            invoke = partial(self.executor.call_tool, server, call.name, call.arguments)
            async for event in self._run(server.label, call.name, call.arguments, None, invoke):
                yield event

    async def _run(
        self,
        server_label: str,
        name: str,
        arguments: str,
        approval_request_id: str | None,
        invoke: Callable[[], Awaitable[CallOutcome]],
    ) -> AsyncGenerator[dict[str, Any], None]:
        """One ``mcp_call``, in OpenAI's event order: added, in progress, the
        whole arguments in one delta, *invoke* runs the call, arguments done,
        completed or failed, done."""
        oi = self.output.claim()
        item = McpCallItem(
            id=f"mcp_{random_uuid()}",
            name=name,
            server_label=server_label,
            approval_request_id=approval_request_id,
            status="in_progress",
        )
        stamp = self.stamper.stamp
        yield stamp("response.output_item.added", oi, item=item.model_dump(mode="json"))
        yield stamp("response.mcp_call.in_progress", oi, item_id=item.id)
        yield stamp("response.mcp_call_arguments.delta", oi, item_id=item.id, delta=arguments)
        result = await invoke()
        if result.error is None:
            item = item.model_copy(update={"arguments": arguments, "output": result.output, "status": "completed"})
            ended = "response.mcp_call.completed"
        else:
            item = item.model_copy(update={"arguments": arguments, "error": result.error, "status": "failed"})
            ended = "response.mcp_call.failed"
        self.outcome.ran += 1
        done = item.model_dump(mode="json")
        self.output.put(oi, done)
        yield stamp("response.mcp_call_arguments.done", oi, item_id=item.id, arguments=arguments)
        yield stamp(ended, oi, item_id=item.id)
        yield stamp("response.output_item.done", oi, item=done)

    def _cut_off(self, server: McpServer, call: ModelCall) -> list[dict[str, Any]]:
        """A call the model didn't finish: an incomplete ``mcp_call``, never run."""
        item = McpCallItem(name=call.name, arguments=call.arguments, server_label=server.label, status="incomplete")
        oi = self.output.add(item.model_dump(mode="json"))
        added = item.model_copy(update={"status": "in_progress"})
        return [
            self.stamper.stamp("response.output_item.added", oi, item=added.model_dump(mode="json")),
            self.stamper.stamp("response.output_item.done", oi, item=item.model_dump(mode="json")),
        ]

    def _ask(self, server: McpServer, call: ModelCall) -> list[dict[str, Any]]:
        item = McpApprovalRequestItem(name=call.name, arguments=call.arguments, server_label=server.label).model_dump(
            mode="json"
        )
        oi = self.output.add(item)
        self.outcome.asked = item
        return [
            self.stamper.stamp("response.output_item.added", oi, item=item),
            self.stamper.stamp("response.output_item.done", oi, item=item),
        ]

    def _to_client(self, call: ModelCall) -> list[dict[str, Any]]:
        """A client function call, its events as the model sent them."""
        oi = self.output.add(call.item)
        return [self.stamper.renumber(event, oi) for event in call.events]


async def _not_offered(call: ApprovedCall) -> CallOutcome:
    """The call of an approved tool its server no longer offers: it fails."""
    return CallOutcome(error=f"tool {call.name!r} is not available on mcp server {call.server_label!r}.")
