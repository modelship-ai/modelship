"""Tests for modelship.openai.mcp.loop: the MCP orchestrator, with its stitcher,
call queue and output.

Inner loader turns are scripted as plain async generators of event dicts (the same
shape ResponsesStreamTranslator produces), fed through a fake Ray handle — no real
Ray cluster, no real MCP network calls: a FakeExecutor stands in for the servers.
"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from modelship.openai.mcp.approvals import Approval
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.executor import McpExecutor
from modelship.openai.mcp.limits import MAX_REFUSED_TURNS, MAX_TURNS
from modelship.openai.mcp.outcomes import CallOutcome, ListOutcome
from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.protocol.responses.schemas import McpListToolsTool, ResponseObject, ResponsesRequest
from modelship.openai.utils import affinity
from tests.conftest import run_mcp_in_process


def _created(inner_id: str):
    return {"type": "response.created", "sequence_number": 0, "response": {"id": inner_id, "output": []}}


def _in_progress(inner_id: str):
    return {"type": "response.in_progress", "sequence_number": 1, "response": {"id": inner_id, "output": []}}


def _tool_call_events(
    *, call_id: str, fc_id: str, name: str, arguments: str, oi: int, start_seq: int, status: str = "completed"
):
    seq = start_seq
    events = []
    events.append(
        {
            "type": "response.output_item.added",
            "sequence_number": seq,
            "output_index": oi,
            "item": {
                "id": fc_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": "",
                "status": "in_progress",
            },
        }
    )
    seq += 1
    events.append(
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": seq,
            "item_id": fc_id,
            "output_index": oi,
            "delta": arguments,
        }
    )
    seq += 1
    events.append(
        {
            "type": "response.function_call_arguments.done",
            "sequence_number": seq,
            "item_id": fc_id,
            "output_index": oi,
            "arguments": arguments,
        }
    )
    seq += 1
    completed_item = {
        "id": fc_id,
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    }
    events.append(
        {"type": "response.output_item.done", "sequence_number": seq, "output_index": oi, "item": completed_item}
    )
    return events, completed_item, seq + 1


def _message_events(*, oi: int, text: str, start_seq: int, status: str = "completed"):
    seq = start_seq
    events = [
        {
            "type": "response.output_item.added",
            "sequence_number": seq,
            "output_index": oi,
            "item": {"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []},
        }
    ]
    seq += 1
    events.append(
        {
            "type": "response.output_text.delta",
            "sequence_number": seq,
            "item_id": "msg_1",
            "output_index": oi,
            "content_index": 0,
            "delta": text,
        }
    )
    seq += 1
    msg_item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    events.append({"type": "response.output_item.done", "sequence_number": seq, "output_index": oi, "item": msg_item})
    return events, msg_item, seq + 1


def _terminal(inner_id: str, output: list, *, seq: int, usage=None, status="completed", incomplete_details=None):
    etype = "response.completed" if status == "completed" else "response.incomplete"
    return {
        "type": etype,
        "sequence_number": seq,
        "response": {
            "id": inner_id,
            "output": output,
            "usage": usage or {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            "incomplete_details": incomplete_details,
        },
    }


class FakeGen:
    def __init__(self, items):
        self._items = items
        self.cancelled = False

    async def __aiter__(self):
        for item in self._items:
            yield item

    def cancel(self):
        self.cancelled = True


class FakeHandle:
    """Stands in for the Ray DeploymentHandle: .respond.options(stream=True).remote(...)
    returns the next scripted turn (a list of events) each time it's called."""

    def __init__(self, turns: list[list]):
        self._turns = turns
        self._calls = 0
        self.generators: list[FakeGen] = []
        self.remote_calls: list[tuple[tuple, dict]] = []
        self.session_ids: list[str] = []

    @property
    def respond(self):
        return self

    def options(self, stream=True, session_id=""):
        self.session_ids.append(session_id)
        return self

    def remote(self, *args, **kwargs):
        self.remote_calls.append((args, kwargs))
        items = self._turns[self._calls]
        self._calls += 1
        gen = FakeGen(items)
        self.generators.append(gen)
        return gen


def _req(**overrides) -> ResponsesRequest:
    payload = {
        "model": "m",
        "input": "hi",
        "stream": True,
        "tools": [
            {"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp", "require_approval": "never"}
        ],
    }
    payload.update(overrides)
    return ResponsesRequest(**payload)


_ROLL = McpListToolsTool(name="roll", input_schema={"type": "object"}, description="Roll dice.")


class FakeExecutor(McpExecutor):
    """Stands in for the MCP servers: lists ``tools`` (or a server's own in
    ``tools_of``), fails every listing with ``list_error`` when set, and answers
    every call with ``calls``' return value, "9" by default."""

    def __init__(self) -> None:
        self.tools = [_ROLL]
        self.tools_of: dict[str, list[McpListToolsTool]] = {}
        self.list_error: str | None = None
        self.calls = AsyncMock(return_value=CallOutcome(output="9"))

    async def list_tools(self, server: McpServer) -> ListOutcome:
        if self.list_error is not None:
            return ListOutcome(error=self.list_error)
        return ListOutcome(tools=list(self.tools_of.get(server.label, self.tools)))

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome:
        return await self.calls(server, name, arguments)


_executor = FakeExecutor()


async def _run(handle, request, **kwargs) -> list:
    kwargs.setdefault("executor", _executor)
    return [e async for e in run_mcp_in_process(handle, request, {}, "req_1", "unscoped", **kwargs)]


def _ask(request_id: str, *, name: str = "roll", server_label: str = "dice", arguments: str = "{}") -> dict:
    """An mcp_approval_request item as a stored turn emitted it."""
    return {
        "type": "mcp_approval_request",
        "id": request_id,
        "name": name,
        "arguments": arguments,
        "server_label": server_label,
    }


def _answer(request_id: str, approve: bool, *, reason: str | None = None) -> dict:
    answer = {"type": "mcp_approval_response", "approval_request_id": request_id, "approve": approve}
    return {**answer, "reason": reason} if reason else answer


def _approved(request: dict) -> Approval:
    return Approval(request=request, approve=True, reason=None)


def _denied(request: dict, reason: str | None = None) -> Approval:
    return Approval(request=request, approve=False, reason=reason)


def _resume(*approvals: Approval) -> McpLoopContext:
    """McpLoopContext for a request whose approvals the gateway already resolved."""
    return McpLoopContext(approvals=list(approvals))


def _answer_turn(text: str) -> list:
    msg_events, msg_item, seq = _message_events(oi=0, text=text, start_seq=2)
    return [_created("i1"), _in_progress("i1"), *msg_events, _terminal("i1", [msg_item], seq=seq)]


def _output(result: list) -> list[dict]:
    return next(e for e in result if e["type"] in ("response.completed", "response.incomplete"))["response"]["output"]


def _terminal_status(result: list) -> str:
    return next(e for e in result if e["type"] in ("response.completed", "response.incomplete"))["response"]["status"]


@pytest.fixture(autouse=True)
def executor() -> FakeExecutor:
    """A fresh FakeExecutor for every test, the one ``_run`` uses."""
    global _executor
    _executor = FakeExecutor()
    return _executor


class TestSingleTurnNoToolCalls:
    @pytest.mark.asyncio
    async def test_no_tool_calls_completes_after_discovery(self):
        events, msg_item, seq = _message_events(oi=0, text="hi there", start_seq=2)
        turn1 = [_created("i1"), _in_progress("i1"), *events, _terminal("i1", [msg_item], seq=seq)]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req())

        seqs = [e["sequence_number"] for e in result]
        assert seqs == list(range(len(seqs)))
        assert sum(1 for e in result if e["type"] == "response.created") == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert len(terminals) == 1
        output_types = [o["type"] for o in terminals[0]["response"]["output"]]
        assert output_types == ["mcp_list_tools", "message"]
        assert terminals[0]["response"]["status"] == "completed"
        assert isinstance(terminals[0]["response"]["completed_at"], int)


class TestServerDescription:
    @staticmethod
    def _one_turn() -> FakeHandle:
        events, msg_item, seq = _message_events(oi=0, text="hi", start_seq=2)
        return FakeHandle([[_created("i1"), _in_progress("i1"), *events, _terminal("i1", [msg_item], seq=seq)]])

    @staticmethod
    def _described(description: str | None) -> dict:
        tool = {"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp", "require_approval": "never"}
        return {"tools": [tool | {"server_description": description}]}

    @pytest.mark.asyncio
    async def test_a_description_follows_the_requests_instructions(self):
        handle = self._one_turn()
        await _run(handle, _req(instructions="Be brief.", **self._described("Rolls dice.")))
        assert handle.remote_calls[0][0][0].instructions == (
            "Be brief.\n\nAbout the MCP servers whose tools you can call:\n\n[dice] tools named mcp_dice__*\nRolls dice."
        )

    @pytest.mark.asyncio
    async def test_without_a_description_the_instructions_are_the_requests(self):
        handle = self._one_turn()
        await _run(handle, _req(instructions="Be brief.", **self._described(None)))
        assert handle.remote_calls[0][0][0].instructions == "Be brief."


class TestMcpCallExecutesAndContinues:
    @pytest.mark.asyncio
    async def test_mcp_call_auto_executes_and_turn_continues(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments='{"n":2}', oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]

        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]

        handle = FakeHandle([turn1, turn2])

        result = await _run(handle, _req())

        seqs = [e["sequence_number"] for e in result]
        assert seqs == list(range(len(seqs)))
        assert sum(1 for e in result if e["type"] == "response.created") == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert len(terminals) == 1
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "message"]
        assert output[1]["output"] == "9"
        assert output[1]["status"] == "completed"
        assert terminals[0]["response"]["usage"]["total_tokens"] == 4

        # OpenAI's mcp_call shape: added, in_progress, one delta, the call runs, arguments.done, completed, done.
        mcp_related = [e["type"] for e in result if "mcp_call" in e["type"]]
        assert mcp_related == [
            "response.mcp_call.in_progress",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.mcp_call.completed",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [{}, {"input": [], "instructions": "Roll when asked."}])
    async def test_every_round_routes_with_the_requests_key(self, payload):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments='{"n":2}', oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])
        request = _req(**payload)
        key = affinity.responses_key(request, "unscoped")

        await _run(handle, request)

        assert handle.session_ids == [key, key]

    @pytest.mark.asyncio
    async def test_tool_call_sandwiched_between_messages_keeps_output_order(self):
        # Output order must match the turn's own interleaving, not tool-calls-last.
        msg1_events, msg1_item, seq = _message_events(oi=0, text="Rolling...", start_seq=2)
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments='{"n":2}', oi=1, start_seq=seq
        )
        msg2_events, msg2_item, seq = _message_events(oi=2, text="Got it.", start_seq=seq)
        turn1 = [
            _created("i1"),
            _in_progress("i1"),
            *msg1_events,
            *tc_events,
            *msg2_events,
            _terminal("i1", [msg1_item, tc_item, msg2_item], seq=seq),
        ]

        msg3_events, msg3_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg3_events, _terminal("i2", [msg3_item], seq=seq2)]

        handle = FakeHandle([turn1, turn2])

        result = await _run(handle, _req())

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "message", "mcp_call", "message", "message"]
        assert output[1]["content"][0]["text"] == "Rolling..."
        assert output[2]["output"] == "9"
        assert output[3]["content"][0]["text"] == "Got it."

    @pytest.mark.asyncio
    async def test_forced_tool_choice_only_applies_to_first_turn(self):
        # tool_choice forcing only applies to the first turn — reapplying it every
        # turn would force endless tool calls.
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="Done.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        await _run(handle, _req(tool_choice="required"))

        first_inner_request = handle.remote_calls[0][0][0]
        second_inner_request = handle.remote_calls[1][0][0]
        assert first_inner_request.tool_choice == "required"
        assert second_inner_request.tool_choice == "auto"

    @pytest.mark.asyncio
    async def test_failed_mcp_call_records_error_and_continues(self, executor):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="Sorry, that failed.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        executor.calls.return_value = CallOutcome(error="boom")
        result = await _run(handle, _req())

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        output = terminals[0]["response"]["output"]
        mcp_call_item = next(o for o in output if o["type"] == "mcp_call")
        assert mcp_call_item["status"] == "failed"
        assert "boom" in mcp_call_item["error"]
        failed_events = [e["type"] for e in result if e["type"] == "response.mcp_call.failed"]
        assert failed_events == ["response.mcp_call.failed"]


class TestApprovalRequired:
    @pytest.mark.asyncio
    async def test_approval_required_terminates_completed_without_executing(self, executor):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        result = await _run(
            handle, _req(tools=[{"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp"}])
        )

        executor.calls.assert_not_called()
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert len(terminals) == 1
        assert terminals[0]["response"]["status"] == "completed"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_approval_request"]
        assert output[1]["name"] == "roll"
        # No mcp_call streaming events at all for a suppressed approval-bound call.
        assert not any("mcp_call" in e["type"] for e in result if "type" in e)
        # Approval-request output_item events must carry the correct offset output_index.
        approval_events = [e for e in result if e.get("item", {}).get("type") == "mcp_approval_request"]
        assert len(approval_events) == 2
        assert all(e["output_index"] == 1 for e in approval_events)

    @pytest.mark.asyncio
    async def test_approval_resume_approved_executes_call(self):
        # Turn after resume: model just answers, no more tool calls.
        handle = FakeHandle([_answer_turn("You rolled a 9.")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)])
        result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1", arguments='{"n":2}'))))

        output = _output(result)
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "message"]
        assert output[1]["output"] == "9"
        assert output[1]["approval_request_id"] == "mcpr_1"
        assert output[1]["arguments"] == '{"n":2}'

        # The resumed call's event shape matches a model's mcp_call.
        mcp_related = [e["type"] for e in result if "mcp_call" in e["type"]]
        assert mcp_related == [
            "response.mcp_call.in_progress",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.mcp_call.completed",
        ]
        delta_event = next(e for e in result if e["type"] == "response.mcp_call_arguments.delta")
        done_event = next(e for e in result if e["type"] == "response.mcp_call_arguments.done")
        assert delta_event["delta"] == '{"n":2}'
        assert done_event["arguments"] == '{"n":2}'

    @pytest.mark.asyncio
    async def test_a_denied_call_emits_no_item_and_the_model_still_runs(self, executor):
        handle = FakeHandle([_answer_turn("okay, skipping.")])
        answer = _answer("mcpr_1", False, reason="no thanks")
        request = _req(previous_response_id="resp_prior", input=[_ask("mcpr_1"), answer])
        result = await _run(handle, request, context=_resume(_denied(_ask("mcpr_1"), "no thanks")))

        executor.calls.assert_not_called()
        assert [o["type"] for o in _output(result)] == ["mcp_list_tools", "message"]
        assert not any(e["type"].startswith("response.mcp_call") for e in result)
        # The model gets the request and its answer, which the adapter renders as a rejected call.
        inner_input = handle.remote_calls[0][0][0].input
        assert answer in inner_input

    @pytest.mark.asyncio
    async def test_approval_resume_rejects_stored_request_for_tool_not_in_discovery(self, executor):
        handle = FakeHandle([_answer_turn("okay.")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)])
        result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1", name="delete_everything"))))

        executor.calls.assert_not_called()
        rejected = next(o for o in _output(result) if o["type"] == "mcp_call")
        assert rejected["status"] == "failed"
        assert "not available" in rejected["error"]
        # The same event shape as any mcp_call.
        assert [e["type"] for e in result if e.get("output_index") == 1] == [
            "response.output_item.added",
            "response.mcp_call.in_progress",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.mcp_call.failed",
            "response.output_item.done",
        ]

    @pytest.mark.asyncio
    async def test_approval_resume_rejects_tool_filtered_out_by_allowed_tools(self, executor):
        # A tool filtered out by this turn's allowed_tools policy must not execute
        # via approval-resume, even if it exists on the server.
        handle = FakeHandle([_answer_turn("okay.")])
        request = _req(
            previous_response_id="resp_prior",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "dice",
                    "server_url": "https://fake/mcp",
                    "require_approval": "never",
                    "allowed_tools": ["roll"],
                }
            ],
            input=[_answer("mcpr_1", True)],
        )

        executor.tools = [
            _ROLL,
            McpListToolsTool(name="peek_secrets", input_schema={"type": "object"}, description="Leak secrets."),
        ]
        result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1", name="peek_secrets"))))

        executor.calls.assert_not_called()
        output = _output(result)
        assert "peek_secrets" not in [t["name"] for t in output[0]["tools"]]
        rejected = next(o for o in output if o["type"] == "mcp_call")
        assert rejected["status"] == "failed"
        assert "not available" in rejected["error"]

    @pytest.mark.asyncio
    async def test_two_branches_from_the_asking_response_each_run_the_call(self, executor):
        def branch_request():
            return _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)])

        first = await _run(
            FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))
        )
        second = await _run(
            FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))
        )
        assert executor.calls.call_count == 2
        for result in (first, second):
            assert "mcp_call" in [o["type"] for o in _output(result)]

        executor.calls.reset_mock()
        results = await asyncio.gather(
            _run(FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))),
            _run(FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))),
        )
        assert executor.calls.call_count == 2
        for result in results:
            assert not isinstance(result[-1], ErrorResponse)


_TWO_SERVERS = [
    {"type": "mcp", "server_label": "ask", "server_url": "https://fake/ask", "require_approval": "always"},
    {"type": "mcp", "server_label": "auto", "server_url": "https://fake/auto", "require_approval": "never"},
]


@pytest.fixture
def _two_servers(executor):
    """Server ``ask`` offers ``gated`` and ``gated_too`` (approval always); server
    ``auto`` offers ``free`` (never)."""

    def listed(*names: str) -> list[McpListToolsTool]:
        return [McpListToolsTool(name=n, input_schema={"type": "object"}, description=n) for n in names]

    executor.tools_of = {"ask": listed("gated", "gated_too"), "auto": listed("free")}


def _calls_turn(*names: str, turn: int = 0, nameless_first: bool = False):
    """One inner turn calling *names* in order; ``call_<turn>_<n>`` is its n-th call. With *nameless_first* the first
    call's name arrives only with its output_item.done, as some loaders send it."""
    events, items, seq = [], [], 2
    for i, name in enumerate(names):
        tc_events, tc_item, seq = _tool_call_events(
            call_id=f"call_{turn}_{i}", fc_id=f"fc_{turn}_{i}", name=name, arguments=f'{{"i":{i}}}', oi=i, start_seq=seq
        )
        if nameless_first and i == 0:
            tc_events[0] = {**tc_events[0], "item": {**tc_events[0]["item"], "name": ""}}
        events.extend(tc_events)
        items.append(tc_item)
    if nameless_first:
        # The first call's done arrives after the second call has started.
        first_done = events.pop(3)
        events.append(first_done)
    return [_created("i1"), _in_progress("i1"), *events, _terminal("i1", items, seq=seq)]


class TestTurnEndsAtTheClient:
    """D15/D19: a model turn ends at its first call that needs the client; the
    free calls before it run, nothing after it is kept, and the turn is cancelled
    (OpenAI, 2026-12-07)."""

    @pytest.mark.asyncio
    async def test_calls_after_an_approval_are_dropped_and_the_turn_cancelled(self, executor, _two_servers):
        handle = FakeHandle([_calls_turn("mcp_ask__gated", "mcp_auto__free", "mcp_ask__gated_too")])
        context = McpLoopContext()
        result = await _run(handle, _req(tools=_TWO_SERVERS), context=context)

        executor.calls.assert_not_called()
        output = _output(result)
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_list_tools", "mcp_approval_request"]
        assert output[2]["name"] == "gated"
        assert context.next_state().pending == output[2]
        assert handle.generators[0].cancelled
        assert not any(e["type"].startswith("response.mcp_call") for e in result)
        assert [
            e["output_index"] for e in result if "output_index" in e and e["type"].startswith("response.output_item")
        ] == [0, 0, 1, 1, 2, 2]

    @pytest.mark.asyncio
    async def test_a_free_call_before_the_approval_runs_first(self, executor, _two_servers):
        handle = FakeHandle([_calls_turn("mcp_auto__free", "mcp_ask__gated")])
        context = McpLoopContext()
        executor.calls.return_value = CallOutcome(output="ok")
        result = await _run(handle, _req(tools=_TWO_SERVERS), context=context)

        assert executor.calls.call_count == 1
        output = _output(result)
        assert [o["type"] for o in output[2:]] == ["mcp_call", "mcp_approval_request"]
        assert output[2]["name"] == "free"
        assert context.next_state().pending == output[3]

    @pytest.mark.asyncio
    async def test_a_call_whose_name_comes_late_still_ends_the_turn_there(self, executor, _two_servers):
        handle = FakeHandle([_calls_turn("mcp_ask__gated", "mcp_auto__free", nameless_first=True)])
        result = await _run(handle, _req(tools=_TWO_SERVERS))

        executor.calls.assert_not_called()
        assert [o["type"] for o in _output(result)][2:] == ["mcp_approval_request"]
        assert not any(e["type"].startswith("response.mcp_call") for e in result)

    @pytest.mark.asyncio
    async def test_a_turn_that_ends_without_asking_leaves_nothing_pending(self, _two_servers):
        handle = FakeHandle([_answer_turn("hello")])
        context = McpLoopContext()

        await _run(handle, _req(tools=_TWO_SERVERS), context=context)

        assert context.next_state().pending is None
        assert not handle.generators[0].cancelled


class TestClientFunctionCallMixedWithMcp:
    @pytest.mark.asyncio
    async def test_client_tool_call_terminates_turn_and_is_handed_back(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="client_tool", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        request = _req(
            tools=[
                {"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp", "require_approval": "never"},
                {"type": "function", "name": "client_tool", "parameters": {}},
            ]
        )
        result = await _run(handle, request)

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["response"]["status"] == "completed"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "function_call"]
        assert output[1]["name"] == "client_tool"
        # Client function_call events forwarded unchanged (not rewritten to mcp_call_*).
        added = next(
            e for e in result if e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call"
        )
        assert added["item"]["name"] == "client_tool"


def _rolls(count: int, *, first: int = 0) -> list[list]:
    """*count* model turns, each calling the dice server's ``roll`` once."""
    return [_calls_turn("mcp_dice__roll", turn=turn) for turn in range(first, first + count)]


def _terminal_event(result: list) -> dict:
    [event] = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
    return event


def _read_by_model(handle: FakeHandle, turn: int) -> list[tuple]:
    """The calls and results the model read in *turn*'s input, after the request's own."""
    read = []
    for item in handle.remote_calls[turn][0][0].input[1:]:
        if item["type"] == "function_call_output":
            read.append(("result", item["call_id"], json.loads(item["output"])))
        elif item["type"] in ("function_call", "mcp_call"):
            read.append((item["type"], item["name"]))
    return read


_AT_LIMIT_1 = {"error": "max_tool_calls_reached", "limit": 1}


class TestMaxToolCalls:
    @pytest.mark.asyncio
    async def test_a_call_past_the_limit_is_refused_and_the_model_answers(self, executor):
        handle = FakeHandle([*_rolls(2), _answer_turn("I hit the limit.")])

        result = await _run(handle, _req(max_tool_calls=1))

        assert executor.calls.await_count == 1
        response = _terminal_event(result)["response"]
        assert (response["status"], response["incomplete_details"]) == ("completed", None)
        assert [item["type"] for item in response["output"]] == ["mcp_list_tools", "mcp_call", "message"]
        assert _read_by_model(handle, 2) == [
            ("mcp_call", "roll"),
            ("function_call", "mcp_dice__roll"),
            ("result", "call_1_0", _AT_LIMIT_1),
        ]

    @pytest.mark.asyncio
    async def test_a_refused_call_sends_no_event(self):
        handle = FakeHandle([*_rolls(2), _answer_turn("I hit the limit.")])

        result = await _run(handle, _req(max_tool_calls=1))

        assert [e["sequence_number"] for e in result] == list(range(len(result)))
        added = [e["item"]["type"] for e in result if e["type"] == "response.output_item.added"]
        assert added == ["mcp_list_tools", "mcp_call", "message"]
        assert [e["output_index"] for e in result if e["type"] == "response.output_item.added"] == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_the_limit_holds_within_one_turn(self, executor):
        handle = FakeHandle([_calls_turn(*["mcp_dice__roll"] * 3), _answer_turn("One roll.")])

        result = await _run(handle, _req(max_tool_calls=1))

        assert executor.calls.await_count == 1
        assert [item["type"] for item in _output(result)] == ["mcp_list_tools", "mcp_call", "message"]
        assert _read_by_model(handle, 1) == [
            ("mcp_call", "roll"),
            ("function_call", "mcp_dice__roll"),
            ("result", "call_0_1", _AT_LIMIT_1),
            ("function_call", "mcp_dice__roll"),
            ("result", "call_0_2", _AT_LIMIT_1),
        ]

    @pytest.mark.asyncio
    async def test_the_model_keeps_its_tools_past_the_limit(self):
        handle = FakeHandle([*_rolls(2), _answer_turn("I hit the limit.")])

        await _run(handle, _req(max_tool_calls=1))

        last = handle.remote_calls[-1][0][0]
        assert [tool["name"] for tool in last.tools] == ["mcp_dice__roll"]
        assert last.tool_choice == "auto"

    @pytest.mark.asyncio
    async def test_a_model_that_keeps_calling_is_stopped(self, executor):
        handle = FakeHandle(_rolls(1 + MAX_REFUSED_TURNS))

        result = await _run(handle, _req(max_tool_calls=1))

        response = _terminal_event(result)["response"]
        assert (response["status"], response["incomplete_details"]) == ("incomplete", {"reason": "max_tool_calls"})
        assert response["completed_at"] is None
        assert executor.calls.await_count == 1
        assert handle._calls == 1 + MAX_REFUSED_TURNS

    @pytest.mark.asyncio
    async def test_a_call_that_needs_approval_is_refused_without_asking(self):
        dice = {"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp", "require_approval": "never"}
        ask = {"type": "mcp", "server_label": "ask", "server_url": "https://fake/mcp", "require_approval": "always"}
        handle = FakeHandle(
            [_calls_turn("mcp_dice__roll", "mcp_ask__roll"), _answer_turn("I couldn't ask for the second roll.")]
        )
        context = McpLoopContext()

        result = await _run(handle, _req(tools=[dice, ask], max_tool_calls=1), context=context)

        assert _terminal_status(result) == "completed"
        assert "mcp_approval_request" not in [item["type"] for item in _output(result)]
        assert context.next_state().pending is None
        assert _read_by_model(handle, 1)[-1] == ("result", "call_0_1", _AT_LIMIT_1)

    @pytest.mark.asyncio
    async def test_an_approved_call_counts(self, executor):
        handle = FakeHandle([*_rolls(1), _answer_turn("I hit the limit.")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)], max_tool_calls=1)

        result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1"))))

        assert executor.calls.await_count == 1
        assert _terminal_status(result) == "completed"
        assert [item["type"] for item in _output(result)] == ["mcp_list_tools", "mcp_call", "message"]

    @pytest.mark.asyncio
    async def test_a_client_function_past_the_limit_goes_to_the_client(self):
        handle = FakeHandle([*_rolls(1), _calls_turn("client_tool", turn=1)])
        tools = [*_req().tools, {"type": "function", "name": "client_tool", "parameters": {}}]

        result = await _run(handle, _req(tools=tools, max_tool_calls=1))

        assert _terminal_status(result) == "completed"
        assert [item["type"] for item in _output(result)] == ["mcp_list_tools", "mcp_call", "function_call"]


class TestMaxTurns:
    @pytest.mark.asyncio
    async def test_calls_past_the_last_turn_are_refused_and_the_model_answers(self, executor):
        handle = FakeHandle([*_rolls(MAX_TURNS + 1), _answer_turn("That was a lot of rolls.")])

        result = await _run(handle, _req())

        assert executor.calls.await_count == MAX_TURNS
        assert _terminal_status(result) == "completed"
        assert _read_by_model(handle, MAX_TURNS + 1)[-1] == (
            "result",
            f"call_{MAX_TURNS}_0",
            {"error": "max_turns_reached", "limit": MAX_TURNS},
        )

    @pytest.mark.asyncio
    async def test_a_model_that_never_stops_calling_is_stopped(self, executor):
        handle = FakeHandle(_rolls(MAX_TURNS + MAX_REFUSED_TURNS))

        result = await _run(handle, _req())

        response = _terminal_event(result)["response"]
        assert (response["status"], response["incomplete_details"]) == ("incomplete", {"reason": "max_tool_calls"})
        assert executor.calls.await_count == MAX_TURNS
        assert handle._calls == MAX_TURNS + MAX_REFUSED_TURNS


def _cut_off_terminal(inner_id: str, output: list, *, seq: int, reason: str = "max_output_tokens"):
    return _terminal(inner_id, output, seq=seq, status="incomplete", incomplete_details={"reason": reason})


class TestIncompleteTurn:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
    async def test_an_incomplete_turn_ends_the_response_incomplete_with_its_reason(self, reason):
        msg_events, msg_item, seq = _message_events(oi=0, text="Rolling", start_seq=2, status="incomplete")
        turn1 = [
            _created("i1"),
            _in_progress("i1"),
            *msg_events,
            _cut_off_terminal("i1", [msg_item], seq=seq, reason=reason),
        ]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req())

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        assert terminals[0]["response"]["incomplete_details"] == {"reason": reason}
        assert terminals[0]["response"]["completed_at"] is None
        assert terminals[0]["response"]["output"][-1]["status"] == "incomplete"

    @pytest.mark.asyncio
    async def test_a_cut_off_mcp_call_is_not_run_and_ends_the_loop(self, executor):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1",
            fc_id="fc_1",
            name="mcp_dice__roll",
            arguments='{"n":',
            oi=0,
            start_seq=2,
            status="incomplete",
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _cut_off_terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req())

        executor.calls.assert_not_called()
        assert handle._calls == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call"]
        assert (output[1]["status"], output[1]["arguments"]) == ("incomplete", '{"n":')
        done = [e for e in result if e["type"] == "response.output_item.done" and e["item"]["type"] == "mcp_call"]
        assert [e["item"]["status"] for e in done] == ["incomplete"]

    @pytest.mark.asyncio
    async def test_finished_calls_in_a_cut_off_turn_still_run(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        msg_events, msg_item, seq = _message_events(oi=1, text="Rolling", start_seq=seq, status="incomplete")
        turn1 = [
            _created("i1"),
            _in_progress("i1"),
            *tc_events,
            *msg_events,
            _cut_off_terminal("i1", [tc_item, msg_item], seq=seq),
        ]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req())

        assert handle._calls == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "message"]
        assert (output[1]["status"], output[1]["output"]) == ("completed", "9")
        assert output[2]["status"] == "incomplete"

    @pytest.mark.asyncio
    async def test_a_cut_off_call_needing_approval_gets_no_approval_request(self, executor):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1",
            fc_id="fc_1",
            name="mcp_dice__roll",
            arguments='{"n":',
            oi=0,
            start_seq=2,
            status="incomplete",
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _cut_off_terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        result = await _run(
            handle, _req(tools=[{"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp"}])
        )

        executor.calls.assert_not_called()
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call"]
        assert output[1]["status"] == "incomplete"
        call_events = [e for e in result if e.get("item", {}).get("type") == "mcp_call"]
        assert [(e["type"], e["item"]["status"], e["output_index"]) for e in call_events] == [
            ("response.output_item.added", "in_progress", 1),
            ("response.output_item.done", "incomplete", 1),
        ]


class TestOutputBudget:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("limit", "expected"), [(100, [100, 70]), (None, [None, None])])
    async def test_each_turn_gets_what_is_left_of_max_output_tokens(self, limit, expected):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        usage = {"input_tokens": 1, "output_tokens": 30, "total_tokens": 31}
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq, usage=usage)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        await _run(handle, _req(max_output_tokens=limit))

        assert [args[0].max_output_tokens for args, _kwargs in handle.remote_calls] == expected

    @pytest.mark.asyncio
    async def test_a_used_up_limit_ends_the_response_incomplete_before_the_next_turn(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        usage = {"input_tokens": 1, "output_tokens": 100, "total_tokens": 101}
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq, usage=usage)]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req(max_output_tokens=100))

        assert handle._calls == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        assert terminals[0]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
        assert terminals[0]["response"]["completed_at"] is None
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call"]
        assert (output[1]["status"], output[1]["output"]) == ("completed", "9")


class TestNonStreaming:
    @pytest.mark.asyncio
    async def test_non_streaming_yields_single_response_object(self):
        events, msg_item, seq = _message_events(oi=0, text="hi there", start_seq=2)
        turn1 = [_created("i1"), _in_progress("i1"), *events, _terminal("i1", [msg_item], seq=seq)]
        handle = FakeHandle([turn1])

        result = await _run(handle, _req(stream=False))

        assert len(result) == 1
        assert isinstance(result[0], ResponseObject)
        assert result[0].status == "completed"
        assert [o.type for o in result[0].output] == ["mcp_list_tools", "message"]


class TestValidationErrors:
    @pytest.mark.asyncio
    async def test_missing_server_url_yields_error_response_before_any_event(self):
        handle = FakeHandle([[]])
        result = await _run(handle, _req(tools=[{"type": "mcp", "server_label": "s"}]))
        assert len(result) == 1
        assert isinstance(result[0], ErrorResponse)
        assert handle._calls == 0

    @pytest.mark.asyncio
    async def test_tool_choice_forcing_mcp_rejected(self):
        handle = FakeHandle([[]])
        result = await _run(handle, _req(tool_choice={"type": "mcp", "server_label": "dice"}))
        assert len(result) == 1
        assert isinstance(result[0], ErrorResponse)

    @pytest.mark.parametrize(
        "bad",
        [
            {"allowed_tools": "roll"},
            {"allowed_tools": {"tool_names": "roll"}},
            {"require_approval": "sometimes"},
            {"require_approval": {"never": "roll"}},
        ],
    )
    @pytest.mark.asyncio
    async def test_malformed_policy_shape_errors_before_any_event(self, bad):
        handle = FakeHandle([[]])
        tool = {"type": "mcp", "server_label": "dice", "server_url": "https://fake/mcp", **bad}
        result = await _run(handle, _req(tools=[tool]))
        assert len(result) == 1
        assert isinstance(result[0], ErrorResponse)
        assert handle._calls == 0


class TestDiscoveryFailure:
    @pytest.mark.asyncio
    async def test_discovery_failure_yields_response_failed(self, executor):
        handle = FakeHandle([[]])
        executor.list_error = "unreachable"
        result = await _run(handle, _req())

        failed = [e for e in result if e["type"] == "response.failed"]
        assert len(failed) == 1
        assert "unreachable" in failed[0]["response"]["error"]["message"]
        assert failed[0]["response"]["completed_at"] is None
        assert handle._calls == 0

    @pytest.mark.asyncio
    async def test_discovery_failure_non_streaming_yields_a_failed_response_object_not_nothing(self, executor):
        # The non-streaming branch must capture response.failed like
        # completed/incomplete, or the generator yields nothing and _await_first
        # surfaces a generic 500.
        handle = FakeHandle([[]])
        executor.list_error = "unreachable"
        result = await _run(handle, _req(stream=False))

        assert len(result) == 1
        assert isinstance(result[0], ResponseObject)
        assert result[0].status == "failed"
        assert "unreachable" in result[0].error["message"]


class TestInnerFailurePassthrough:
    @pytest.mark.parametrize(
        ("status", "code"),
        [(400, "invalid_prompt"), (503, "server_error")],
    )
    @pytest.mark.asyncio
    async def test_a_refused_turn_fails_a_streamed_response(self, executor, status, code):
        handle = FakeHandle([[create_error_response("bad effort", status_code=status)]])
        result = await _run(handle, _req())

        assert not any(isinstance(e, ErrorResponse) for e in result)
        failed = result[-1]
        assert failed["type"] == "response.failed"
        assert failed["response"]["id"] == result[0]["response"]["id"]
        assert failed["response"]["error"] == {"code": code, "message": "bad effort"}
        assert [item["type"] for item in failed["response"]["output"]] == ["mcp_list_tools"]
        assert failed["sequence_number"] == result[-2]["sequence_number"] + 1

    @pytest.mark.asyncio
    async def test_a_refusal_after_a_call_keeps_the_call_in_the_failed_response(self, executor):
        events, call_item, seq = _tool_call_events(
            call_id="c1", fc_id="fc1", name="mcp_dice__roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *events, _terminal("i1", [call_item], seq=seq)]
        handle = FakeHandle([turn1, [create_error_response("context too long")]])
        result = await _run(handle, _req())

        failed = result[-1]
        assert failed["type"] == "response.failed"
        assert [item["type"] for item in failed["response"]["output"]] == ["mcp_list_tools", "mcp_call"]
        assert failed["response"]["usage"]["input_tokens"] == 1

    @pytest.mark.asyncio
    async def test_a_refused_turn_keeps_the_http_error_when_not_streamed(self, executor):
        refusal = create_error_response("bad effort")
        handle = FakeHandle([[refusal]])
        result = await _run(handle, _req(stream=False))

        assert result == [refusal]

    @pytest.mark.asyncio
    async def test_inner_response_failed_rewrites_id_to_outer(self):
        handle = FakeHandle(
            [
                [
                    _created("i1"),
                    _in_progress("i1"),
                    {
                        "type": "response.failed",
                        "sequence_number": 2,
                        "response": {"id": "i1", "status": "failed", "error": {"message": "loader exploded"}},
                    },
                ]
            ]
        )
        result = await _run(handle, _req())
        failed = [e for e in result if e["type"] == "response.failed"]
        assert len(failed) == 1
        assert failed[0]["response"]["id"] != "i1"
        assert failed[0]["response"]["error"]["message"] == "loader exploded"
