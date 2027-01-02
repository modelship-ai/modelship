"""The calls the model made to MCP tools: each runs after the response that holds it is done, one at a time in the
order the model wrote them, and ends as `completed` or `failed` with the Realtime API's events. A call whose tool needs
the client's approval asks for it first and runs only once it is approved; a rejected call ends with no more events."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from modelship.infer.pipelines.realtime.conversation import Conversation
from modelship.infer.pipelines.realtime.mcp.approvals import Decision, McpApprovals
from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.infer.pipelines.realtime.tasks import BackgroundTasks
from modelship.logging import get_logger
from modelship.openai.mcp.outcomes import CallOutcome, Handshake, McpFailure
from modelship.openai.mcp.result_budget import ResultBudget
from modelship.openai.mcp.servers import ServerRef
from modelship.openai.protocol.realtime import McpApprovalRequest, McpCall, server_event

logger = get_logger("realtime")

Send = Callable[[dict], Awaitable[None]]


@dataclass(frozen=True)
class PendingCall:
    """One `mcp_call` item of a finished response, with where it runs: the server *ref* and the *handshake* its listing
    returned, taken when the response ended. A call with a *failure* is never sent to the server; one with a *request*
    runs only once the client approves it."""

    item: McpCall
    response_id: str
    output_index: int
    ref: ServerRef | None
    handshake: Handshake | None
    failure: McpFailure | None = None
    request: McpApprovalRequest | None = None


def error_of(failure: McpFailure) -> dict[str, str | int]:
    """The `error` of an `mcp_call` item that failed, in OpenAI's shape."""
    error: dict[str, str | int] = {"type": failure.kind, "message": failure.message}
    if failure.code is not None:
        error["code"] = failure.code
    return error


class McpCallRunner:
    """Runs the calls of finished responses on *mcp*, in tasks held by *tasks*, which the session cancels when its
    client leaves: a call not started then never starts, and one running is dropped, its result unsent. The calls that
    need approval wait on *approvals*."""

    def __init__(
        self, mcp: McpCalls, approvals: McpApprovals, conversation: Conversation, send: Send, tasks: BackgroundTasks
    ):
        self._mcp = mcp
        self._approvals = approvals
        self._conversation = conversation
        self._send = send
        self._tasks = tasks
        # the approval request each call waits for, by the call's item id
        self._requests: dict[str, str] = {}
        # the calls not started yet; one the client deletes leaves it and never runs
        self._queued: set[str] = set()

    def spawn(self, calls: list[PendingCall]) -> None:
        """Runs *calls* in order, as a response's calls are, beside the session's event loop."""
        if calls:
            self._queued.update(call.item.id for call in calls)
            self._tasks.spawn(self._run(calls))

    def forget(self, item_id: str) -> None:
        """The client deleted the item *item_id*: a call of that id that hasn't started, one still waiting for approval
        included, never runs."""
        self._queued.discard(item_id)
        request_id = self._requests.pop(item_id, None)
        if request_id is not None:
            self._approvals.drop(request_id)

    async def _run(self, calls: list[PendingCall]) -> None:
        # every request goes out at once, so the client can answer them all; the calls still run in order
        # a call the client already deleted asks nothing; one deleted while its request goes out is dropped by `forget`
        decisions = {
            call.item.id: await self._ask(call.request, call.item.id)
            for call in calls
            if call.request and call.item.id in self._queued
        }
        budget = ResultBudget()
        for call in calls:
            try:
                decision = decisions.get(call.item.id)
                approved = decision is None or await self._wait_for_approval(call, decision)
                if approved and call.item.id in self._queued:
                    await self._run_call(call, budget)
            finally:
                self._queued.discard(call.item.id)

    async def _ask(self, request: McpApprovalRequest | None, call_id: str) -> asyncio.Future[Decision | None]:
        assert request is not None
        waiting = self._approvals.ask(request.id)
        self._requests[call_id] = request.id
        before = self._conversation.insert(request)
        await self._send(server_event("conversation.item.added", previous_item_id=before, item=request))
        await self._send(server_event("conversation.item.done", previous_item_id=before, item=request))
        return waiting

    async def _wait_for_approval(self, call: PendingCall, decision: asyncio.Future[Decision | None]) -> bool:
        """False when the client rejects the call, or deletes it instead of answering."""
        decided = await decision
        self._requests.pop(call.item.id, None)
        if decided is None:
            return False
        if not decided.approved:
            call.item.rejection = decided.reason or ""
        return decided.approved

    async def _run_call(self, call: PendingCall, budget: ResultBudget) -> None:
        where = {"response_id": call.response_id, "item_id": call.item.id, "output_index": call.output_index}
        await self._send(server_event("response.mcp_call.in_progress", **where))
        outcome = budget.cut_to_fit(await self._outcome(call))
        if outcome.error is None:
            call.item.output, call.item.attachments = outcome.output, outcome.attachments
            ended = "response.mcp_call.completed"
        else:
            failure = outcome.failure or McpFailure("tool_execution_error", outcome.error)
            call.item.error = error_of(failure)
            ended = "response.mcp_call.failed"
        call.item.status = "completed"
        await self._send(server_event(ended, **where))
        done = self._conversation.done_event(call.item.id)
        if done is not None:
            await self._send(done)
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
