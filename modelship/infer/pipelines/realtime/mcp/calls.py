"""The calls the model made to MCP tools: each runs after the response that holds it is done, one at a time in the
order the model wrote them, and ends as `completed` or `failed` with the Realtime API's events."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from modelship.infer.pipelines.realtime.conversation import Conversation
from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.infer.pipelines.realtime.tasks import BackgroundTasks
from modelship.logging import get_logger
from modelship.openai.mcp.client import CallOutcome, Handshake, McpFailure
from modelship.openai.mcp.servers import ServerRef
from modelship.openai.protocol.realtime import McpCall, server_event

logger = get_logger("realtime")

Send = Callable[[dict], Awaitable[None]]


@dataclass(frozen=True)
class PendingCall:
    """One `mcp_call` item of a finished response, with where it runs: the server *ref* and the *handshake* its listing
    returned, taken when the response ended. A call with a *failure* is never sent to the server."""

    item: McpCall
    response_id: str
    output_index: int
    ref: ServerRef | None
    handshake: Handshake | None
    failure: McpFailure | None = None


def error_of(failure: McpFailure) -> dict[str, str | int]:
    """The `error` of an `mcp_call` item that failed, in OpenAI's shape."""
    error: dict[str, str | int] = {"type": failure.kind, "message": failure.message}
    if failure.code is not None:
        error["code"] = failure.code
    return error


class McpCallRunner:
    """Runs the calls of finished responses on *mcp*, in tasks held by *tasks*, which the session cancels when its
    client leaves: a call not started then never starts, and one running is dropped, its result unsent."""

    def __init__(self, mcp: McpCalls, conversation: Conversation, send: Send, tasks: BackgroundTasks):
        self._mcp = mcp
        self._conversation = conversation
        self._send = send
        self._tasks = tasks

    def spawn(self, calls: list[PendingCall]) -> None:
        """Runs *calls* in order, as a response's calls are, beside the session's event loop."""
        if calls:
            self._tasks.spawn(self._run(calls))

    async def _run(self, calls: list[PendingCall]) -> None:
        for call in calls:
            await self._one(call)

    async def _one(self, call: PendingCall) -> None:
        where = {"response_id": call.response_id, "item_id": call.item.id, "output_index": call.output_index}
        await self._send(server_event("response.mcp_call.in_progress", **where))
        outcome = await self._outcome(call)
        if outcome.error is None:
            call.item.output = outcome.output
            ended = "response.mcp_call.completed"
        else:
            failure = outcome.failure or McpFailure("tool_execution_error", outcome.error)
            call.item.error = error_of(failure)
            ended = "response.mcp_call.failed"
        call.item.status = "completed"
        await self._send(server_event(ended, **where))
        if self._conversation.get(call.item.id) is not None:
            before = self._conversation.before(call.item.id)
            await self._send(server_event("conversation.item.done", previous_item_id=before, item=call.item))
        await self._send(
            server_event(
                "response.output_item.done",
                response_id=call.response_id,
                output_index=call.output_index,
                item=call.item,
            )
        )

    async def _outcome(self, call: PendingCall) -> CallOutcome:
        if call.failure is not None:
            return CallOutcome(error=call.failure.message, failure=call.failure)
        assert call.ref is not None
        return await self._mcp.call_tool(call.ref, call.item.name, call.item.arguments, call.handshake)
