"""`McpCallRunner` and the history of an `mcp_call`: what the model reads of a call that hasn't ended, and calls that
never start. No I/O; the Responses app is a fake."""

import asyncio

import pytest

from modelship.infer.pipelines.realtime.conversation import CALL_PENDING, Conversation, as_input
from modelship.infer.pipelines.realtime.mcp.approvals import McpApprovals
from modelship.infer.pipelines.realtime.mcp.calls import McpCallRunner, PendingCall
from modelship.infer.pipelines.realtime.tasks import BackgroundTasks
from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.mcp.servers import ConfiguredServerRef
from modelship.openai.protocol.realtime import McpApprovalRequest, McpApprovalResponse, McpCall
from tests.fake_mcp_app import FakeMcpApp


class _SlowApp(FakeMcpApp):
    """Answers a call once *release* is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def call_tool(self, ref, name, arguments, handshake) -> CallOutcome:
        self.called.append((ref, name, arguments, handshake))
        await self.release.wait()
        return CallOutcome(output="ok")


def _call(id: str = "mcp_1", **fields) -> McpCall:
    return McpCall(id=id, type="mcp_call", server_label="home", name="turn_on", arguments="{}", **fields)


def _pending(call: McpCall, index: int = 0, failure: McpFailure | None = None) -> PendingCall:
    return PendingCall(call, "resp_1", index, ConfiguredServerRef("home"), None, failure)


class TestHistory:
    def test_a_call_that_has_not_ended_reads_as_the_pending_placeholder(self):
        found = as_input([_call()])
        assert found[0]["name"] == "mcp_home__turn_on"
        assert found[1] == {"type": "function_call_output", "call_id": "mcp_1", "output": CALL_PENDING}

    def test_a_call_that_ended_reads_as_its_output_or_its_errors_message(self):
        ok = as_input([_call(output="on")])[1]["output"]
        failed = as_input([_call(error={"type": "http_error", "message": "Forbidden", "code": 403})])[1]["output"]
        assert (ok, failed) == ("on", "Forbidden")


class _Rig:
    def __init__(self, mcp: FakeMcpApp) -> None:
        self.mcp = mcp
        self.approvals = McpApprovals()
        self.sent: list[dict] = []
        self.tasks = BackgroundTasks()
        self.conversation = Conversation()
        self.runner = McpCallRunner(mcp, self.approvals, self.conversation, self._send, self.tasks)

    async def _send(self, event: dict) -> None:
        self.sent.append(event)


@pytest.mark.asyncio
async def test_a_call_whose_response_failed_never_goes_to_the_server():
    rig = _Rig(FakeMcpApp())
    failure = McpFailure("tool_execution_error", "The response failed before the call could run.")
    call = _call()
    rig.runner.spawn([_pending(call, failure=failure)])
    await rig.tasks.wait(1)
    assert rig.mcp.called == []
    assert [e["type"] for e in rig.sent] == [
        "response.mcp_call.in_progress",
        "response.mcp_call.failed",
        "response.output_item.done",
    ]
    assert call.error == {"type": "tool_execution_error", "message": failure.message}


@pytest.mark.asyncio
async def test_cancelling_the_tasks_drops_the_running_call_and_starts_no_later_one():
    app = _SlowApp()
    rig = _Rig(app)
    first, second = _call("mcp_1"), _call("mcp_2")
    rig.runner.spawn([_pending(first), _pending(second, 1)])
    await asyncio.sleep(0.05)
    rig.tasks.cancel()
    app.release.set()
    await asyncio.sleep(0.05)
    assert [name for _r, name, _a, _h in app.called] == ["turn_on"]
    assert [e["type"] for e in rig.sent] == ["response.mcp_call.in_progress"]
    assert first.output is None and second.output is None


@pytest.mark.asyncio
async def test_an_approved_call_deleted_while_an_earlier_one_runs_never_runs():
    app = _SlowApp()
    rig = _Rig(app)
    first, second = _call("mcp_1"), _call("mcp_2")
    request = McpApprovalRequest(server_label="home", name="turn_on", arguments="{}")
    rig.runner.spawn(
        [_pending(first), PendingCall(second, "resp_1", 1, ConfiguredServerRef("home"), None, None, request)]
    )
    await asyncio.sleep(0.05)
    answer = McpApprovalResponse(type="mcp_approval_response", approval_request_id=request.id, approve=True)
    rig.approvals.answer(answer)
    rig.runner.forget("mcp_2")
    app.release.set()
    await rig.tasks.wait(1)
    assert [name for _r, name, _a, _h in app.called] == ["turn_on"]
    assert first.output == "ok" and second.output is None


@pytest.mark.asyncio
async def test_a_call_deleted_before_its_request_went_out_asks_nothing_and_blocks_no_later_call():
    rig = _Rig(FakeMcpApp())
    first, second = _call("mcp_1"), _call("mcp_2")
    request = McpApprovalRequest(server_label="home", name="turn_on", arguments="{}")
    rig.runner.spawn(
        [PendingCall(first, "resp_1", 0, ConfiguredServerRef("home"), None, None, request), _pending(second, 1)]
    )
    rig.runner.forget("mcp_1")
    await rig.tasks.wait(1)
    assert [name for _r, name, _a, _h in rig.mcp.called] == ["turn_on"]
    assert second.output == "turn_on ran"
    assert all(e["type"] != "conversation.item.added" for e in rig.sent)
