"""A realtime session's MCP calls that wait for the client's approval, through the gateway's relay to a pipeline held
in-process: the request, answering it, rejecting it, the order of several, and what deleting items does. The model and
the Responses app are fakes."""

from modelship.openai.protocol.responses.adapter import DENIED_CALL_RESULT
from tests.fake_mcp_app import FakeMcpApp
from tests.test_realtime_mcp_calls import (
    HOME,
    LIGHTS,
    TURN_OFF,
    TURN_ON,
    _answer,
    _calls,
    _kinds,
    _listing,
    _Llm,
    _open,
    _ran,
    _respond,
    _say,
    _session,
    _update,
)


def _asking(ws, setting="always") -> None:
    """The session open with `home` listed, its tools asking for approval as *setting* says."""
    _open(ws)
    _update(ws, tools=[{**HOME, "require_approval": setting}])
    _listing(ws)


def _requests(ws, count: int = 1) -> list[dict]:
    """The approval requests a finished response sent: each as its item added, then done."""
    found = []
    for _ in range(count):
        added, done = ws.receive_json(), ws.receive_json()
        assert (added["type"], done["type"]) == ("conversation.item.added", "conversation.item.done")
        assert added["item"] == done["item"]
        found.append(done["item"])
    return found


def _answer_with(ws, request_id: str, approve: bool = True, **fields) -> None:
    item = {"type": "mcp_approval_response", "approval_request_id": request_id, "approve": approve, **fields}
    ws.send_json({"type": "conversation.item.create", "item": item})


def _answered(ws) -> dict:
    """The answer's item, added and done."""
    added, done = ws.receive_json(), ws.receive_json()
    assert (added["type"], done["type"]) == ("conversation.item.added", "conversation.item.done")
    return done["item"]


class TestRequest:
    def test_a_call_whose_tool_needs_approval_asks_after_its_response_and_runs_when_approved(self):
        llm = _Llm(_calls((TURN_ON, '{"room": "kitchen"}')))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            events = _respond(ws)
            [request] = _requests(ws)
            assert mcp.called == []
            _answer_with(ws, request["id"])
            answer = _answered(ws)
            ran = _ran(ws)
        assert events[-1]["type"] == "response.done"
        assert request == {
            "id": request["id"],
            "type": "mcp_approval_request",
            "server_label": "home",
            "name": "turn_on",
            "arguments": '{"room": "kitchen"}',
        }
        assert request["id"].startswith("mcpr_")
        assert answer == {
            "id": answer["id"],
            "type": "mcp_approval_response",
            "approval_request_id": request["id"],
            "approve": True,
            "reason": None,
        }
        assert _kinds(ran) == [
            "response.mcp_call.in_progress",
            "response.mcp_call.completed",
            "conversation.item.done",
            "response.output_item.done",
        ]
        assert [(name, args) for _r, name, args, _h in mcp.called] == [("turn_on", '{"room": "kitchen"}')]

    def test_a_tool_the_filter_lets_through_runs_without_asking(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        setting = {"never": {"tool_names": ["turn_on"]}}
        with _session(llm, mcp) as ws:
            _asking(ws, setting)
            _respond(ws)
            ran = _ran(ws)
        assert ran[1]["type"] == "response.mcp_call.completed"

    def test_a_tool_the_filter_names_asks(self):
        llm = _Llm(_calls((TURN_OFF, "{}")))
        setting = {"always": {"tool_names": ["turn_off"]}}
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws, setting)
            _respond(ws)
            [request] = _requests(ws)
        assert request["name"] == "turn_off"

    def test_a_request_that_waits_blocks_no_response(self):
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("Fine."))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            _requests(ws)
            _say(ws, "Anything else?")
            done = _respond(ws)[-1]["response"]
        assert done["status"] == "completed"
        assert mcp.called == []

    def test_the_model_reads_a_call_waiting_for_approval_as_still_running(self):
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("Fine."))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws)
            _respond(ws)
            _requests(ws)
            _respond(ws)
        output = llm.requests[1].input[-1]
        assert output["type"] == "function_call_output"
        assert output["output"].startswith("Waiting for the tool result")


class TestRejection:
    def test_a_rejected_call_never_runs_and_ends_with_no_more_events(self):
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("Understood."))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            [request] = _requests(ws)
            _answer_with(ws, request["id"], False, reason="the codeword is PINEAPPLE")
            answer = _answered(ws)
            _say(ws, "What happened?")
            _respond(ws)
        assert (answer["approve"], answer["reason"]) == (False, "the codeword is PINEAPPLE")
        assert mcp.called == []
        assert llm.requests[1].input[-2]["output"] == f"{DENIED_CALL_RESULT} the codeword is PINEAPPLE"

    def test_a_rejection_without_a_reason_reads_as_the_plain_text(self):
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("Understood."))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws)
            _respond(ws)
            [request] = _requests(ws)
            _answer_with(ws, request["id"], False)
            _answered(ws)
            _respond(ws)
        assert llm.requests[1].input[-1]["output"] == DENIED_CALL_RESULT


class TestAnswers:
    def test_an_answer_to_an_unknown_request_is_refused(self):
        with _session(_Llm(), FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws)
            _answer_with(ws, "mcpr_nope")
            error = ws.receive_json()["error"]
        assert error["code"] == "mcp_approval_request_not_found"
        assert error["param"] == "approval_request_id"
        assert error["message"] == "MCP approval request ID 'mcpr_nope' not found."

    def test_a_request_is_answered_once(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws)
            _respond(ws)
            [request] = _requests(ws)
            _answer_with(ws, request["id"])
            _answered(ws)
            _ran(ws)
            _answer_with(ws, request["id"], False)
            error = ws.receive_json()["error"]
        assert error["code"] == "mcp_approval_request_not_found"

    def test_an_approval_that_isnt_a_boolean_is_refused_not_coerced(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            [request] = _requests(ws)
            for approve in (1, "yes", "true"):
                _answer_with(ws, request["id"], approve)
                error = ws.receive_json()["error"]
                assert error["param"] == "item.approve"
        assert mcp.called == []

    def test_the_client_cant_create_a_request(self):
        with _session(_Llm(), FakeMcpApp({"home": LIGHTS})) as ws:
            _asking(ws)
            item = {"type": "mcp_approval_request", "server_label": "home", "name": "turn_on", "arguments": "{}"}
            ws.send_json({"type": "conversation.item.create", "item": item})
            error = ws.receive_json()["error"]
        assert error["code"] == "invalid_value"
        assert "'mcp_approval_request'" in error["message"]


class TestSeveralCalls:
    def test_every_request_goes_out_at_once_and_the_calls_run_in_the_order_written(self):
        llm = _Llm(_calls((TURN_OFF, '{"a": 1}'), (TURN_ON, '{"b": 2}')))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            first, second = _requests(ws, 2)
            _answer_with(ws, second["id"])
            _answered(ws)
            assert mcp.called == []
            _answer_with(ws, first["id"])
            _answered(ws)
            ran_first, ran_second = _ran(ws), _ran(ws)
        assert (first["name"], second["name"]) == ("turn_off", "turn_on")
        assert [e["output_index"] for e in (ran_first[0], ran_second[0])] == [0, 1]
        assert [name for _r, name, _a, _h in mcp.called] == ["turn_off", "turn_on"]

    def test_a_rejected_call_lets_the_next_one_run(self):
        llm = _Llm(_calls((TURN_OFF, "{}"), (TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            first, second = _requests(ws, 2)
            _answer_with(ws, first["id"], False)
            _answered(ws)
            _answer_with(ws, second["id"])
            _answered(ws)
            _ran(ws)
        assert [name for _r, name, _a, _h in mcp.called] == ["turn_on"]


class TestDeleting:
    def test_deleting_the_request_item_changes_nothing(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            _respond(ws)
            [request] = _requests(ws)
            ws.send_json({"type": "conversation.item.delete", "item_id": request["id"]})
            assert ws.receive_json()["type"] == "conversation.item.deleted"
            _answer_with(ws, request["id"])
            _answered(ws)
            ran = _ran(ws)
        assert ran[1]["type"] == "response.mcp_call.completed"

    def test_deleting_the_call_item_while_it_waits_means_it_never_runs(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            events = _respond(ws)
            [request] = _requests(ws)
            call_id = events[1]["item"]["id"]
            ws.send_json({"type": "conversation.item.delete", "item_id": call_id})
            assert ws.receive_json()["type"] == "conversation.item.deleted"
            _answer_with(ws, request["id"])
            error = ws.receive_json()["error"]
        assert error["code"] == "mcp_approval_request_not_found"
        assert mcp.called == []


class TestOutsideTheConversation:
    def test_an_out_of_band_call_that_needs_approval_fails_without_asking(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _asking(ws)
            item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Lights on."}]}
            _respond(ws, conversation="none", input=[item])
            events = [ws.receive_json() for _ in range(3)]
        assert _kinds(events) == [
            "response.mcp_call.in_progress",
            "response.mcp_call.failed",
            "response.output_item.done",
        ]
        error = events[2]["item"]["error"]
        assert error["type"] == "tool_execution_error"
        assert "outside the conversation" in error["message"]
        assert mcp.called == []
