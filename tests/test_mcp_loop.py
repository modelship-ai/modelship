"""Tests for modelship.openai.mcp.loop: the MCP orchestrator, with its stitcher,
call queue and output.

Inner loader turns are scripted as plain async generators of event dicts (the same
shape ResponsesStreamTranslator produces), fed through a fake Ray handle — no real
Ray cluster, no real MCP network calls.
"""

import asyncio
from unittest.mock import patch

import pytest

from modelship.openai.mcp import loop as mcp_loop
from modelship.openai.mcp.approvals import Approval
from modelship.openai.mcp.client import McpCallError
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.protocol.responses.schemas import McpListToolsTool, ResponseObject, ResponsesRequest
from modelship.openai.utils import affinity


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
            {"type": "mcp", "server_label": "dice", "server_url": "http://fake/mcp", "require_approval": "never"}
        ],
    }
    payload.update(overrides)
    return ResponsesRequest(**payload)


async def _run(handle, request, **kwargs) -> list:
    return [e async for e in mcp_loop.run_mcp_response(handle, request, {}, None, "req_1", "unscoped", **kwargs)]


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


def _resume(*approvals: Approval) -> mcp_loop.McpLoopContext:
    """McpLoopContext for a request whose approvals the gateway already resolved."""
    return mcp_loop.McpLoopContext(approvals=list(approvals))


def _answer_turn(text: str) -> list:
    msg_events, msg_item, seq = _message_events(oi=0, text=text, start_seq=2)
    return [_created("i1"), _in_progress("i1"), *msg_events, _terminal("i1", [msg_item], seq=seq)]


def _output(result: list) -> list[dict]:
    return next(e for e in result if e["type"] in ("response.completed", "response.incomplete"))["response"]["output"]


def _terminal_status(result: list) -> str:
    return next(e for e in result if e["type"] in ("response.completed", "response.incomplete"))["response"]["status"]


@pytest.fixture(autouse=True)
def _mcp_tools():
    async def fake_list(_self, _spec):
        return [McpListToolsTool(name="roll", input_schema={"type": "object"}, description="Roll dice.")]

    with patch("modelship.openai.mcp.loop.McpConnections.list_tools", fake_list):
        yield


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


class TestMcpCallExecutesAndContinues:
    @pytest.mark.asyncio
    async def test_mcp_call_auto_executes_and_turn_continues(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments='{"n":2}', oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]

        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]

        handle = FakeHandle([turn1, turn2])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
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
            call_id="call_1", fc_id="fc_1", name="roll", arguments='{"n":2}', oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])
        request = _req(**payload)
        key = affinity.responses_key(request, "unscoped")

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            await _run(handle, request)

        assert handle.session_ids == [key, key]

    @pytest.mark.asyncio
    async def test_tool_call_sandwiched_between_messages_keeps_output_order(self):
        # Output order must match the turn's own interleaving, not tool-calls-last.
        msg1_events, msg1_item, seq = _message_events(oi=0, text="Rolling...", start_seq=2)
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments='{"n":2}', oi=1, start_seq=seq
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

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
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
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="Done.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            await _run(handle, _req(tool_choice="required"))

        first_inner_request = handle.remote_calls[0][0][0]
        second_inner_request = handle.remote_calls[1][0][0]
        assert first_inner_request.tool_choice == "required"
        assert second_inner_request.tool_choice == "auto"

    @pytest.mark.asyncio
    async def test_failed_mcp_call_records_error_and_continues(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="Sorry, that failed.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", side_effect=McpCallError("boom")):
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
    async def test_approval_required_terminates_completed_without_executing(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(
                handle, _req(tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://fake/mcp"}])
            )

        mock_call.assert_not_called()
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
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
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
    async def test_a_denied_call_emits_no_item_and_the_model_still_runs(self):
        handle = FakeHandle([_answer_turn("okay, skipping.")])
        answer = _answer("mcpr_1", False, reason="no thanks")
        request = _req(previous_response_id="resp_prior", input=[_ask("mcpr_1"), answer])
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, request, context=_resume(_denied(_ask("mcpr_1"), "no thanks")))

        mock_call.assert_not_called()
        assert [o["type"] for o in _output(result)] == ["mcp_list_tools", "message"]
        assert not any(e["type"].startswith("response.mcp_call") for e in result)
        # The model gets the request and its answer, which the adapter renders as a rejected call.
        inner_input = handle.remote_calls[0][0][0].input
        assert answer in inner_input

    @pytest.mark.asyncio
    async def test_approval_resume_rejects_stored_request_for_tool_not_in_discovery(self):
        handle = FakeHandle([_answer_turn("okay.")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)])
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1", name="delete_everything"))))

        mock_call.assert_not_called()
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
    async def test_approval_resume_rejects_tool_filtered_out_by_allowed_tools(self):
        # A tool filtered out by this turn's allowed_tools policy must not execute
        # via approval-resume, even if it exists on the server.
        handle = FakeHandle([_answer_turn("okay.")])
        request = _req(
            previous_response_id="resp_prior",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "dice",
                    "server_url": "http://fake/mcp",
                    "require_approval": "never",
                    "allowed_tools": ["roll"],
                }
            ],
            input=[_answer("mcpr_1", True)],
        )

        async def fake_list_two_tools(_self, _spec):
            return [
                McpListToolsTool(name="roll", input_schema={"type": "object"}, description="Roll dice."),
                McpListToolsTool(name="peek_secrets", input_schema={"type": "object"}, description="Leak secrets."),
            ]

        with (
            patch("modelship.openai.mcp.loop.McpConnections.list_tools", fake_list_two_tools),
            patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call,
        ):
            result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1", name="peek_secrets"))))

        mock_call.assert_not_called()
        output = _output(result)
        assert "peek_secrets" not in [t["name"] for t in output[0]["tools"]]
        rejected = next(o for o in output if o["type"] == "mcp_call")
        assert rejected["status"] == "failed"
        assert "not available" in rejected["error"]

    @pytest.mark.asyncio
    async def test_approval_response_without_previous_response_id_rejected(self):
        # mcp_approval_request only ever exists as output from a prior response;
        # without previous_response_id there's no genuine one to resume from, so a
        # client can't self-supply both items to bypass approval.
        handle = FakeHandle([[]])
        request = _req(previous_response_id=None, input=[_ask("mcpr_1"), _answer("mcpr_1", True)])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, request)

        mock_call.assert_not_called()
        assert len(result) == 1
        assert isinstance(result[0], ErrorResponse)
        assert "previous_response_id" in result[0].error.message
        assert handle._calls == 0

    @pytest.mark.asyncio
    async def test_two_branches_from_the_asking_response_each_run_the_call(self):
        def branch_request():
            return _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9") as mock_call:
            first = await _run(
                FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))
            )
            second = await _run(
                FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))
            )
        assert mock_call.call_count == 2
        for result in (first, second):
            assert "mcp_call" in [o["type"] for o in _output(result)]

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9") as mock_call:
            results = await asyncio.gather(
                _run(FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))),
                _run(FakeHandle([_answer_turn("9")]), branch_request(), context=_resume(_approved(_ask("mcpr_1")))),
            )
        assert mock_call.call_count == 2
        for result in results:
            assert not isinstance(result[-1], ErrorResponse)


_TWO_SERVERS = [
    {"type": "mcp", "server_label": "ask", "server_url": "http://fake/ask", "require_approval": "always"},
    {"type": "mcp", "server_label": "auto", "server_url": "http://fake/auto", "require_approval": "never"},
]


@pytest.fixture
def _two_servers():
    """Server ``ask`` offers ``gated`` and ``gated_too`` (approval always); server
    ``auto`` offers ``free`` (never)."""

    async def fake_list(_self, spec):
        names = ["gated", "gated_too"] if spec.server_label == "ask" else ["free"]
        return [McpListToolsTool(name=n, input_schema={"type": "object"}, description=n) for n in names]

    with patch("modelship.openai.mcp.loop.McpConnections.list_tools", fake_list):
        yield


def _calls_turn(*names: str, nameless_first: bool = False):
    """One inner turn calling *names* in order. With *nameless_first* the first
    call's name arrives only with its output_item.done, as some loaders send it."""
    events, items, seq = [], [], 2
    for i, name in enumerate(names):
        tc_events, tc_item, seq = _tool_call_events(
            call_id=f"call_{i}", fc_id=f"fc_{i}", name=name, arguments=f'{{"i":{i}}}', oi=i, start_seq=seq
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
    async def test_calls_after_an_approval_are_dropped_and_the_turn_cancelled(self, _two_servers):
        handle = FakeHandle([_calls_turn("gated", "free", "gated_too")])
        context = mcp_loop.McpLoopContext()
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, _req(tools=_TWO_SERVERS), context=context)

        mock_call.assert_not_called()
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
    async def test_a_free_call_before_the_approval_runs_first(self, _two_servers):
        handle = FakeHandle([_calls_turn("free", "gated")])
        context = mcp_loop.McpLoopContext()
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="ok") as mock_call:
            result = await _run(handle, _req(tools=_TWO_SERVERS), context=context)

        assert mock_call.call_count == 1
        output = _output(result)
        assert [o["type"] for o in output[2:]] == ["mcp_call", "mcp_approval_request"]
        assert output[2]["name"] == "free"
        assert context.next_state().pending == output[3]

    @pytest.mark.asyncio
    async def test_a_call_whose_name_comes_late_still_ends_the_turn_there(self, _two_servers):
        handle = FakeHandle([_calls_turn("gated", "free", nameless_first=True)])
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, _req(tools=_TWO_SERVERS))

        mock_call.assert_not_called()
        assert [o["type"] for o in _output(result)][2:] == ["mcp_approval_request"]
        assert not any(e["type"].startswith("response.mcp_call") for e in result)

    @pytest.mark.asyncio
    async def test_a_turn_that_ends_without_asking_leaves_nothing_pending(self, _two_servers):
        handle = FakeHandle([_answer_turn("hello")])
        context = mcp_loop.McpLoopContext()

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
                {"type": "mcp", "server_label": "dice", "server_url": "http://fake/mcp", "require_approval": "never"},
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


class TestCaps:
    @pytest.mark.asyncio
    async def test_turn_cap_hit_terminates_incomplete(self):
        turns = []
        for i in range(mcp_loop.DEFAULT_TURN_CAP):
            tc_events, tc_item, seq = _tool_call_events(
                call_id=f"call_{i}", fc_id=f"fc_{i}", name="roll", arguments="{}", oi=0, start_seq=2
            )
            turns.append([_created(f"i{i}"), _in_progress(f"i{i}"), *tc_events, _terminal(f"i{i}", [tc_item], seq=seq)])
        handle = FakeHandle(turns)

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            result = await _run(handle, _req())

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert len(terminals) == 1
        assert terminals[0]["type"] == "response.incomplete"
        assert terminals[0]["response"]["incomplete_details"]["reason"] == "max_tool_calls"
        assert handle._calls == mcp_loop.DEFAULT_TURN_CAP

    @pytest.mark.asyncio
    async def test_max_tool_calls_caps_before_turn_limit(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            result = await _run(handle, _req(max_tool_calls=1))

        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        assert terminals[0]["response"]["incomplete_details"]["reason"] == "max_tool_calls"
        assert terminals[0]["response"]["completed_at"] is None
        assert handle._calls == 1

    @pytest.mark.asyncio
    async def test_an_approved_call_counts_toward_max_tool_calls(self):
        handle = FakeHandle([_answer_turn("never asked")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)], max_tool_calls=1)
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1"))))

        assert [o["type"] for o in _output(result)] == ["mcp_list_tools", "mcp_call"]
        terminal = next(e for e in result if e["type"] == "response.incomplete")
        assert terminal["response"]["incomplete_details"]["reason"] == "max_tool_calls"
        assert handle._calls == 0

    @pytest.mark.asyncio
    async def test_an_approved_call_does_not_run_past_max_tool_calls(self):
        handle = FakeHandle([_answer_turn("never asked")])
        request = _req(previous_response_id="resp_prior", input=[_answer("mcpr_1", True)], max_tool_calls=0)
        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9") as mock_call:
            result = await _run(handle, request, context=_resume(_approved(_ask("mcpr_1"))))

        mock_call.assert_not_called()
        assert [o["type"] for o in _output(result)] == ["mcp_list_tools"]
        terminal = next(e for e in result if e["type"] == "response.incomplete")
        assert terminal["response"]["incomplete_details"]["reason"] == "max_tool_calls"
        assert handle._calls == 0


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
    async def test_a_cut_off_mcp_call_is_not_run_and_ends_the_loop(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments='{"n":', oi=0, start_seq=2, status="incomplete"
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _cut_off_terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(handle, _req())

        mock_call.assert_not_called()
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
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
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

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            result = await _run(handle, _req())

        assert handle._calls == 1
        terminals = [e for e in result if e["type"] in ("response.completed", "response.incomplete")]
        assert terminals[0]["type"] == "response.incomplete"
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "message"]
        assert (output[1]["status"], output[1]["output"]) == ("completed", "9")
        assert output[2]["status"] == "incomplete"

    @pytest.mark.asyncio
    async def test_a_cut_off_call_needing_approval_gets_no_approval_request(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments='{"n":', oi=0, start_seq=2, status="incomplete"
        )
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _cut_off_terminal("i1", [tc_item], seq=seq)]
        handle = FakeHandle([turn1])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool") as mock_call:
            result = await _run(
                handle, _req(tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://fake/mcp"}])
            )

        mock_call.assert_not_called()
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
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        usage = {"input_tokens": 1, "output_tokens": 30, "total_tokens": 31}
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq, usage=usage)]
        msg_events, msg_item, seq2 = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
        turn2 = [_created("i2"), _in_progress("i2"), *msg_events, _terminal("i2", [msg_item], seq=seq2)]
        handle = FakeHandle([turn1, turn2])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
            await _run(handle, _req(max_output_tokens=limit))

        assert [args[0].max_output_tokens for args, _kwargs in handle.remote_calls] == expected

    @pytest.mark.asyncio
    async def test_a_used_up_limit_ends_the_response_incomplete_before_the_next_turn(self):
        tc_events, tc_item, seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="roll", arguments="{}", oi=0, start_seq=2
        )
        usage = {"input_tokens": 1, "output_tokens": 100, "total_tokens": 101}
        turn1 = [_created("i1"), _in_progress("i1"), *tc_events, _terminal("i1", [tc_item], seq=seq, usage=usage)]
        handle = FakeHandle([turn1])

        with patch("modelship.openai.mcp.loop.McpConnections.call_tool", return_value="9"):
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
        tool = {"type": "mcp", "server_label": "dice", "server_url": "http://fake/mcp", **bad}
        result = await _run(handle, _req(tools=[tool]))
        assert len(result) == 1
        assert isinstance(result[0], ErrorResponse)
        assert handle._calls == 0


class TestDiscoveryFailure:
    @pytest.mark.asyncio
    async def test_discovery_failure_yields_response_failed(self):
        handle = FakeHandle([[]])
        with patch("modelship.openai.mcp.loop.McpConnections.list_tools", side_effect=McpCallError("unreachable")):
            result = await _run(handle, _req())

        failed = [e for e in result if e["type"] == "response.failed"]
        assert len(failed) == 1
        assert "unreachable" in failed[0]["response"]["error"]["message"]
        assert failed[0]["response"]["completed_at"] is None
        assert handle._calls == 0

    @pytest.mark.asyncio
    async def test_discovery_failure_non_streaming_yields_a_failed_response_object_not_nothing(self):
        # The non-streaming branch must capture response.failed like
        # completed/incomplete, or the generator yields nothing and _await_first
        # surfaces a generic 500.
        handle = FakeHandle([[]])
        with patch("modelship.openai.mcp.loop.McpConnections.list_tools", side_effect=McpCallError("unreachable")):
            result = await _run(handle, _req(stream=False))

        assert len(result) == 1
        assert isinstance(result[0], ResponseObject)
        assert result[0].status == "failed"
        assert "unreachable" in result[0].error["message"]

    @pytest.mark.asyncio
    async def test_discovery_failure_closes_the_connections(self):
        with (
            patch("modelship.openai.mcp.loop.McpConnections.list_tools", side_effect=McpCallError("unreachable")),
            patch("modelship.openai.mcp.loop.McpConnections.close") as close,
        ):
            await _run(FakeHandle([[]]), _req())

        close.assert_called_once_with()


class TestInnerFailurePassthrough:
    @pytest.mark.asyncio
    async def test_inner_error_response_passthrough(self):
        handle = FakeHandle([[create_error_response("bad request")]])
        result = await _run(handle, _req())
        assert isinstance(result[-1], ErrorResponse)
        # No terminal envelope follows an inner error: the loop stops right there.
        assert not any(
            isinstance(e, dict) and e["type"] in ("response.completed", "response.incomplete") for e in result
        )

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
