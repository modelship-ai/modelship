"""A realtime session's calls to MCP tools, through the gateway's relay to a pipeline held in-process: the tools a
response offers, a call's events and when it runs, what the model reads of it in the next response, and a forced
`tool_choice`. The model and the Responses app are fakes."""

from modelship.infer.pipelines.realtime.output.response import _Failure
from modelship.openai.mcp import result_budget
from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientServerRef, ConfiguredServerRef
from modelship.openai.protocol import DeltaFunctionCall, DeltaMessage, DeltaToolCall, create_error_response
from modelship.openai.protocol.realtime import RealtimeError
from modelship.openai.protocol.responses.adapter import mcp_function_name
from modelship.openai.protocol.responses.call_notices import IMAGE_DROPPED, tool_results_too_large
from modelship.openai.protocol.responses.schemas import ResponsesRequest
from tests.fake_mcp_app import FakeMcpApp
from tests.test_realtime_mcp_listing import HOME, LIGHTS, _listing, _update
from tests.test_realtime_session import (
    REALTIME,
    USAGE,
    ResponsesStreamTranslator,
    _answer,
    _chunk,
    _client,
    _Llm,
    _open,
    _route,
    _say,
    _until,
)

TURN_ON = mcp_function_name("home", "turn_on")
TURN_OFF = mcp_function_name("home", "turn_off")


def _calls(*calls: tuple[str, str]):
    """A script: the Responses events a loader streams for one call of each (name, arguments), the arguments in one
    piece."""

    def script(request: ResponsesRequest) -> list:
        translator = ResponsesStreamTranslator(request)
        events = [*translator.start()]
        for index, (name, arguments) in enumerate(calls):
            first = DeltaToolCall(index=index, id=f"call_{index}", function=DeltaFunctionCall(name=name, arguments=""))
            events += translator.process(_chunk(DeltaMessage(tool_calls=[first])))
            more = DeltaToolCall(index=index, function=DeltaFunctionCall(arguments=arguments))
            events += translator.process(_chunk(DeltaMessage(tool_calls=[more])))
        events += translator.process(_chunk(finish_reason="tool_calls", usage=USAGE))
        return events + list(translator.finish())

    return script


def _session(llm: _Llm, mcp: FakeMcpApp):
    return _client(_route(REALTIME), llm=llm, mcp=mcp).websocket_connect("/v1/realtime?model=assistant")


def _lamps() -> FakeMcpApp:
    """A Responses app whose configured server `lamps`, which the model selects, takes calls without approval."""
    return FakeMcpApp(
        {"lamps": LIGHTS}, configured={"qwen": ["lamps"]}, policies={"lamps": ToolPolicy(require_approval="never")}
    )


def _with_home(ws) -> None:
    """The session open with the `home` server listed."""
    _open(ws)
    _update(ws, tools=[HOME])
    _listing(ws)


def _respond(ws, **response) -> list[dict]:
    ws.send_json({"type": "response.create", "response": response} if response else {"type": "response.create"})
    return _until(ws, "response.done")


def _ran(ws) -> list[dict]:
    """The events of a call that ran after its response: in progress, completed or failed, its item done twice."""
    return [ws.receive_json() for _ in range(4)]


def _kinds(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


class TestOffer:
    def test_the_model_is_offered_the_listed_tools_as_prefixed_functions(self):
        llm = _Llm(_answer("Hi."))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            _respond(ws)
        (request,) = llm.requests
        assert [t["name"] for t in request.tools] == [TURN_ON, TURN_OFF]
        assert request.tools[0] == {
            "type": "function",
            "name": TURN_ON,
            "description": "Turn a light on.",
            "parameters": {"type": "object"},
        }

    def test_the_servers_entries_never_reach_the_model_as_tools(self):
        llm = _Llm(_answer("Hi."))
        function = {"type": "function", "name": "f", "description": "", "parameters": {"type": "object"}}
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _open(ws)
            _update(ws, tools=[HOME, function])
            _listing(ws)
            _respond(ws)
        (request,) = llm.requests
        assert [t["name"] for t in request.tools] == ["f", TURN_ON, TURN_OFF]

    def test_allowed_tools_limit_what_is_offered(self):
        llm = _Llm(_answer("Hi."))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _open(ws)
            _update(ws, tools=[{**HOME, "allowed_tools": ["turn_off"]}])
            _listing(ws)
            _respond(ws)
        assert [t["name"] for t in llm.requests[0].tools] == [TURN_OFF]

    def test_a_server_that_failed_to_list_offers_nothing(self):
        llm = _Llm(_answer("Hi."))
        with _session(llm, FakeMcpApp({"home": "connection refused"})) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            [ws.receive_json() for _ in range(3)]
            _respond(ws)
        assert llm.requests[0].tools is None

    def test_tools_a_response_gives_replace_the_sessions_and_the_servers(self):
        llm = _Llm(_answer("Hi."))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            _respond(ws, tools=[])
        assert llm.requests[0].tools is None

    def test_a_configured_servers_tools_are_offered_without_an_entry(self):
        llm = _Llm(_answer("Hi."))
        with _session(llm, _lamps()) as ws:
            _open(ws)
            _listing(ws)
            _respond(ws)
        assert [t["name"] for t in llm.requests[0].tools] == [
            mcp_function_name("lamps", "turn_on"),
            mcp_function_name("lamps", "turn_off"),
        ]

    def test_a_server_whose_tools_need_approval_offers_them_too(self):
        llm = _Llm(_answer("Hi."))
        mcp = FakeMcpApp({"lamps": LIGHTS}, configured={"qwen": ["lamps"]}, policies={"lamps": ToolPolicy()})
        with _session(llm, mcp) as ws:
            _open(ws)
            _listing(ws)
            _respond(ws)
        assert [t["name"] for t in llm.requests[0].tools] == [
            mcp_function_name("lamps", "turn_on"),
            mcp_function_name("lamps", "turn_off"),
        ]


class TestCollisions:
    def test_a_client_function_named_like_an_mcp_tool_is_refused_before_the_model_is_asked(self):
        llm = _Llm(_answer("Hi."))
        function = {"type": "function", "name": TURN_ON, "description": "", "parameters": {"type": "object"}}
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _open(ws)
            _update(ws, tools=[HOME, function])
            _listing(ws)
            ws.send_json({"type": "response.create"})
            error = ws.receive_json()
        assert error["type"] == "error"
        assert (error["error"]["code"], error["error"]["param"]) == ("mcp_tool_name_collision", "session.tools")
        assert llm.requests == []


class TestCall:
    def test_a_call_streams_its_arguments_and_runs_after_the_response_is_done(self):
        llm = _Llm(_calls((TURN_ON, '{"room": "kitchen"}')))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_on": CallOutcome(output="The kitchen light is on.")})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            events = _respond(ws)
            ran = _ran(ws)
        assert _kinds(events) == [
            "response.created",
            "response.output_item.added",
            "conversation.item.added",
            "response.mcp_call_arguments.delta",
            "response.mcp_call_arguments.done",
            "response.done",
        ]
        added = events[1]["item"]
        assert added == {
            "id": added["id"],
            "type": "mcp_call",
            "approval_request_id": None,
            "server_label": "home",
            "name": "turn_on",
            "arguments": "",
            "output": None,
            "error": None,
        }
        assert events[3]["delta"] == '{"room": "kitchen"}'
        assert events[4]["arguments"] == '{"room": "kitchen"}'
        assert _kinds(ran) == [
            "response.mcp_call.in_progress",
            "response.mcp_call.completed",
            "conversation.item.done",
            "response.output_item.done",
        ]
        done = ran[3]["item"]
        assert done["output"] == "The kitchen light is on."
        assert done["arguments"] == '{"room": "kitchen"}'
        assert done["error"] is None
        assert ran[2]["item"] == done
        assert {e["item_id"] for e in ran[:2]} == {added["id"]}
        [(ref, name, arguments, handshake)] = mcp.called
        assert isinstance(ref, ClientServerRef) and ref.label == "home"
        assert (name, arguments) == ("turn_on", '{"room": "kitchen"}')
        assert handshake is not None

    def test_the_response_lists_the_call_as_an_item(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            events = _respond(ws)
            _ran(ws)
        (item,) = events[-1]["response"]["output"]
        assert (item["type"], item["server_label"], item["name"]) == ("mcp_call", "home", "turn_on")

    def test_the_next_response_reads_the_call_and_its_output(self):
        llm = _Llm(_calls((TURN_ON, '{"room": "kitchen"}')), _answer("Done."))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_on": CallOutcome(output="on")})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _say(ws, "Lights on.")
            first = _respond(ws)
            _ran(ws)
            _respond(ws)
        call_id = first[1]["item"]["id"]
        assert llm.requests[1].input[1:] == [
            {"type": "function_call", "call_id": call_id, "name": TURN_ON, "arguments": '{"room": "kitchen"}'},
            {"type": "function_call_output", "call_id": call_id, "output": "on"},
        ]

    def test_a_call_that_failed_ends_failed_and_the_model_reads_the_error(self):
        failure = McpFailure("tool_execution_error", "The light is unreachable.")
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("Sorry."))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_on": CallOutcome(error=failure.message, failure=failure)})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            events = _respond(ws)
            ran = _ran(ws)
            _respond(ws)
        assert _kinds(ran) == [
            "response.mcp_call.in_progress",
            "response.mcp_call.failed",
            "conversation.item.done",
            "response.output_item.done",
        ]
        item = ran[3]["item"]
        assert item["output"] is None
        assert item["error"] == {"type": "tool_execution_error", "message": "The light is unreachable."}
        assert llm.requests[1].input[-1] == {
            "type": "function_call_output",
            "call_id": events[1]["item"]["id"],
            "output": "The light is unreachable.",
        }

    def test_a_protocol_failure_keeps_its_code(self):
        failure = McpFailure("http_error", "Forbidden", 403)
        llm = _Llm(_calls((TURN_ON, "{}")))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_on": CallOutcome(error="Forbidden", failure=failure)})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _respond(ws)
            ran = _ran(ws)
        assert ran[3]["item"]["error"] == {"type": "http_error", "message": "Forbidden", "code": 403}

    def test_calls_run_one_at_a_time_in_the_order_written_and_a_failure_stops_none(self):
        failure = McpFailure("tool_execution_error", "no")
        llm = _Llm(_calls((TURN_OFF, '{"a": 1}'), (TURN_ON, '{"b": 2}')))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_off": CallOutcome(error="no", failure=failure)})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _respond(ws)
            first, second = _ran(ws), _ran(ws)
        assert first[1]["type"] == "response.mcp_call.failed"
        assert second[1]["type"] == "response.mcp_call.completed"
        assert [(name, args) for _ref, name, args, _h in mcp.called] == [
            ("turn_off", '{"a": 1}'),
            ("turn_on", '{"b": 2}'),
        ]
        assert (first[0]["output_index"], second[0]["output_index"]) == (0, 1)

    def test_arguments_that_are_not_a_json_object_fail_the_call_unsent(self):
        llm = _Llm(_calls((TURN_ON, '{"room": ')))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _respond(ws)
            ran = _ran(ws)
        assert _kinds(ran)[:2] == ["response.mcp_call.in_progress", "response.mcp_call.failed"]
        assert ran[3]["item"]["error"]["type"] == "tool_execution_error"
        assert mcp.called == []

    def test_a_client_function_the_model_calls_stays_the_clients(self):
        function = {"type": "function", "name": "f", "description": "", "parameters": {"type": "object"}}
        llm = _Llm(_calls(("f", "{}")))
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(llm, mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME, function])
            _listing(ws)
            events = _respond(ws)
        assert "response.function_call_arguments.done" in _kinds(events)
        assert mcp.called == []

    def test_a_call_started_without_a_name_is_dropped(self):
        def script(request: ResponsesRequest) -> list:
            translator = ResponsesStreamTranslator(request)
            events = [*translator.start()]
            first = DeltaToolCall(index=0, id="call_0", function=DeltaFunctionCall(name=None, arguments=""))
            events += translator.process(_chunk(DeltaMessage(tool_calls=[first])))
            named = DeltaToolCall(index=0, function=DeltaFunctionCall(name=TURN_ON, arguments="{}"))
            events += translator.process(_chunk(DeltaMessage(tool_calls=[named])))
            events += translator.process(_chunk(finish_reason="tool_calls", usage=USAGE))
            return events + list(translator.finish())

        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(_Llm(script), mcp) as ws:
            _with_home(ws)
            events = _respond(ws)
        assert _kinds(events) == ["response.created", "response.done"]
        assert events[-1]["response"]["output"] == []
        assert mcp.called == []

    def test_a_configured_servers_call_runs_on_it_by_name(self):
        name = mcp_function_name("lamps", "turn_on")
        llm = _Llm(_calls((name, "{}")))
        mcp = _lamps()
        with _session(llm, mcp) as ws:
            _open(ws)
            _listing(ws)
            _respond(ws)
            ran = _ran(ws)
        assert ran[1]["type"] == "response.mcp_call.completed"
        [(ref, tool_name, _arguments, _handshake)] = mcp.called
        assert ref == ConfiguredServerRef("lamps") and tool_name == "turn_on"

    def test_a_call_that_ran_is_deleted_like_any_item(self):
        llm = _Llm(_calls((TURN_ON, "{}")))
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            events = _respond(ws)
            _ran(ws)
            ws.send_json({"type": "conversation.item.delete", "item_id": events[1]["item"]["id"]})
            deleted = ws.receive_json()
        assert deleted["type"] == "conversation.item.deleted"


class TestToolChoice:
    def test_a_forced_mcp_tool_becomes_the_function_the_model_is_given(self):
        llm = _Llm(_answer("Hi."))
        choice = {"type": "mcp", "server_label": "home", "name": "turn_on"}
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            _update(ws, tool_choice=choice)
            _respond(ws)
        assert llm.requests[0].tool_choice == {"type": "function", "name": TURN_ON}

    def test_a_tool_no_server_offers_cant_be_forced(self):
        llm = _Llm(_answer("Hi."))
        choice = {"type": "mcp", "server_label": "home", "name": "missing"}
        with _session(llm, FakeMcpApp({"home": LIGHTS})) as ws:
            _with_home(ws)
            ws.send_json({"type": "response.create", "response": {"tool_choice": choice}})
            error = ws.receive_json()["error"]
        assert (error["code"], error["param"]) == ("invalid_value", "response.tool_choice")
        assert error["message"] == "you cannot require a tool call for a tool that is not available"
        assert llm.requests == []


IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
SHOWN = [{"type": "input_text", "text": "camera 7"}, IMAGE]
DROPPED = [{"type": "input_text", "text": "camera 7"}, {"type": "input_text", "text": IMAGE_DROPPED}]


def _read(request: ResponsesRequest):
    """What the model read as the output of the one call in *request*."""
    (output,) = [item["output"] for item in request.input if item.get("type") == "function_call_output"]
    return output


def _refuses(_request: ResponsesRequest) -> list:
    return [create_error_response("Failed to load image or audio file")]


def _breaks(_request: ResponsesRequest) -> list:
    return [create_error_response("llama-server request failed", status_code=502)]


class TestImages:
    """A call whose tool returned an image: every later response reads it, until the LLM refuses one."""

    def _outputs(self, *scripts) -> tuple[list, list[dict]]:
        """What the model read as the call's output in each response after the call's own, and every event sent."""
        llm = _Llm(_calls((TURN_ON, "{}")), *scripts)
        mcp = FakeMcpApp(
            {"home": LIGHTS}, results={"turn_on": CallOutcome(output="camera 7", attachments=[dict(IMAGE)])}
        )
        with _session(llm, mcp) as ws:
            _with_home(ws)
            events = [*_respond(ws), *_ran(ws)]
            for _ in scripts:
                events += _respond(ws)
        return [_read(request) for request in llm.requests[1:]], events

    def test_every_later_response_reads_it_and_the_client_never_gets_it(self):
        llm_read, events = self._outputs(_answer("A garden."), _answer("Green."))
        assert llm_read == [SHOWN, SHOWN]
        assert "base64" not in str(events)

    def test_the_calls_of_one_response_share_one_limit_and_the_next_has_its_own(self, monkeypatch):
        monkeypatch.setattr(result_budget, "MAX_TURN_BYTES", 30)
        twice = _calls((TURN_ON, "{}"), (TURN_ON, "{}"))
        llm = _Llm(twice, _calls((TURN_ON, "{}")), _answer("Done."))
        mcp = FakeMcpApp({"home": LIGHTS}, results={"turn_on": CallOutcome(attachments=[dict(IMAGE)])})
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _respond(ws)
            _ran(ws)
            _ran(ws)
            _respond(ws)
            _ran(ws)
            _respond(ws)
        read = [item["output"] for item in llm.requests[-1].input if item.get("type") == "function_call_output"]
        too_large = {"type": "input_text", "text": tool_results_too_large(30)}
        assert read == [[IMAGE], [too_large], [IMAGE]]

    def test_a_notice_replaces_it_once_the_llm_refuses_a_response(self):
        llm_read, _ = self._outputs(_answer("A garden."), _refuses, _answer("I can't see it any more."))
        assert llm_read == [SHOWN, SHOWN, DROPPED]

    def test_it_stays_when_the_llm_breaks(self):
        llm_read, _ = self._outputs(_breaks, _answer("A garden."))
        assert llm_read == [SHOWN, SHOWN]

    def test_a_speech_model_that_refuses_its_text_refused_no_image(self):
        refusal = RealtimeError(message="Input too long.")
        assert _Failure(refusal, "inference_error").llm_refused_input
        assert not _Failure(refusal, "tts_error").llm_refused_input

    def test_an_interrupted_answer_keeps_it(self):
        llm = _Llm(_calls((TURN_ON, "{}")), _answer("A gar", finish=None), _answer("A garden."))
        mcp = FakeMcpApp(
            {"home": LIGHTS}, results={"turn_on": CallOutcome(output="camera 7", attachments=[dict(IMAGE)])}
        )
        with _session(llm, mcp) as ws:
            _with_home(ws)
            _respond(ws)
            _ran(ws)
            ws.send_json({"type": "response.create"})
            _until(ws, "response.output_text.delta")
            ws.send_json({"type": "response.cancel"})
            assert _until(ws, "response.done")[-1]["response"]["status"] == "cancelled"
            _respond(ws)
        assert [_read(request) for request in llm.requests[1:]] == [SHOWN, SHOWN]
