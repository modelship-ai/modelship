"""Tests for the `/v1/responses` WebSocket transport.

Drives `ModelshipAPI._run_ws_turn` directly with a fake `WebSocket` (records
`send_text` calls) and a mocked `handle.respond` generator — the same style
`test_responses_api.py` uses for the HTTP route, minus the FastAPI/Starlette
plumbing (`responses_ws` itself is a thin reader-task/auth wrapper around this).
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect
from ray.exceptions import RayTaskError
from starlette.websockets import WebSocketState

from modelship.openai.api import ModelshipAPI
from modelship.openai.mcp.client import CallOutcome, ListOutcome
from modelship.openai.mcp.loop import McpOutcome
from modelship.openai.protocol import create_error_response
from modelship.openai.protocol.responses.schemas import McpListToolsTool
from modelship.state import MemoryStoreActor
from tests.conftest import CancellableStream, InProcessMcpApp, build_gateway, route_models, wire_mcp_app
from tests.test_mcp_loop import _created, _in_progress, _message_events, _tool_call_events
from tests.test_mcp_loop import _terminal as _inner_terminal

_ModelshipAPI = ModelshipAPI.func_or_class
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


class _FakeWebSocket:
    """Records every frame sent — no real socket, no ASGI, no accept()/receive()."""

    def __init__(self):
        self.sent: list[str] = []
        self.client_state = WebSocketState.CONNECTED

    async def send_text(self, data: str) -> None:
        self.sent.append(data)

    @property
    def events(self) -> list[dict]:
        return [json.loads(s) for s in self.sent]

    @property
    def types(self) -> list[str]:
        return [e["type"] for e in self.events]


@pytest.fixture
def api():
    with (
        patch("modelship.openai.api.serve.get_replica_context") as mock_ctx,
        patch.dict(_ModelshipAPI._handle_response.__globals__, {"configure_logging": lambda: None}),
    ):
        mock_ctx.return_value.app_name = "test-gateway"
        inst = build_gateway("test-gateway")
        inst._state_store = _MemoryStore()
        return inst


def _wire(api, model: str, gen):
    handle = MagicMock()
    handle.respond.options.return_value.remote.return_value = CancellableStream(gen)
    route_models(api, {model: handle})
    wire_mcp_app(api, InProcessMcpApp(handle))
    return handle


def _frame(**overrides) -> str:
    payload = {"type": "response.create", "model": "m", "input": "hi"}
    payload.update(overrides)
    return json.dumps(payload)


async def _events(*items):
    for item in items:
        yield item


def _terminal(response_id: str, **response_overrides) -> dict:
    response = {"id": response_id, "object": "response", "status": "completed", "output": []}
    response.update(response_overrides)
    return {"type": "response.completed", "sequence_number": 1, "response": response}


class TestWsTurns:
    @pytest.mark.asyncio
    async def test_single_turn_happy_path(self, api):
        gen = _events({"type": "response.created", "sequence_number": 0}, _terminal("resp_1"))
        handle = _wire(api, "m", gen)
        ws = _FakeWebSocket()
        conn_cache: dict = {}

        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), conn_cache, MagicMock(), "req-1")

        assert ws.types == ["response.created", "response.completed"]
        assert all(s != "data: [DONE]\n\n" and s != "[DONE]" for s in ws.sent)
        # dispatched request was forced to stream=True regardless of the wire body
        dispatched = handle.respond.options.return_value.remote.call_args.args[0]
        assert dispatched.stream is True
        # store:false turn caches locally, not in the global store
        assert "resp_1" in conn_cache
        assert api._state_store.get("responses/unscoped/resp_1") is None

    @pytest.mark.asyncio
    async def test_a_turn_logs_the_events_it_sent(self, api, caplog):
        _wire(api, "m", _events({"type": "response.created", "sequence_number": 0}, _terminal("resp_1")))

        with caplog.at_level(logging.DEBUG, logger="modelship.metrics"):
            await api._run_ws_turn(_FakeWebSocket(), "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request finished")]
        assert line.endswith("chunks=2 last_chunk_final=True")

    @pytest.mark.asyncio
    async def test_a_failed_turn_counts_both_of_its_final_frames(self, api, caplog):
        failed = {"type": "response.failed", "sequence_number": 1, "response": {"status": "failed"}}
        _wire(api, "m", _events({"type": "response.created", "sequence_number": 0}, failed))

        with caplog.at_level(logging.DEBUG, logger="modelship.metrics"):
            await api._run_ws_turn(_FakeWebSocket(), "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request finished")]
        assert line.endswith("chunks=3 last_chunk_final=True")

    @pytest.mark.asyncio
    async def test_store_not_false_persists_to_global_store_not_conn_cache(self, api):
        gen = _events(_terminal("resp_2"))
        _wire(api, "m", gen)
        ws = _FakeWebSocket()
        conn_cache: dict = {}

        await api._run_ws_turn(ws, "unscoped", {}, _frame(), conn_cache, MagicMock(), "req-1")

        assert ws.types == ["response.completed"]
        assert "resp_2" not in conn_cache
        assert api._state_store.get("responses/unscoped/resp_2")["response"]["id"] == "resp_2"

    @pytest.mark.asyncio
    async def test_sequential_turns_are_independent(self, api):
        _wire(api, "m", _events(_terminal("resp_a")))
        ws = _FakeWebSocket()
        conn_cache: dict = {}
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), conn_cache, MagicMock(), "req-1")

        _wire(api, "m", _events(_terminal("resp_b")))
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), conn_cache, MagicMock(), "req-2")

        assert ws.types == ["response.completed", "response.completed"]
        assert set(conn_cache) == {"resp_a", "resp_b"}

    @pytest.mark.asyncio
    async def test_type_field_is_stripped_before_dispatch(self, api):
        # OpenAIBaseModel is extra="allow" — an un-popped "type" would otherwise
        # silently ride the Ray hop as a stray extra field.
        handle = _wire(api, "m", _events(_terminal("resp_1")))
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")
        dispatched = handle.respond.options.return_value.remote.call_args.args[0]
        assert not dispatched.model_extra

    @pytest.mark.asyncio
    async def test_compaction_input_item_passes_through_untouched(self, api):
        # The gateway does no input interpretation — a compaction-seeded turn is
        # dispatched exactly like any other.
        seed = [{"type": "compaction", "encrypted_content": "opaque-blob"}]
        handle = _wire(api, "m", _events(_terminal("resp_1")))
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(input=seed, store=False, tools=[]), {}, MagicMock(), "req-1")
        dispatched = handle.respond.options.return_value.remote.call_args.args[0]
        assert dispatched.input == seed
        assert ws.types == ["response.completed"]

    @pytest.mark.asyncio
    async def test_mcp_tool_routes_through_the_mcp_app_not_handle_respond(self, api):
        handle = _wire(api, "m", _events())  # unused if wiring is correct
        app = MagicMock()
        app.respond.options.return_value.remote.side_effect = lambda *args: _events(
            {"type": "response.created", "sequence_number": 0}, McpOutcome(asked=None), _terminal("resp_mcp")
        )
        wire_mcp_app(api, app)
        ws = _FakeWebSocket()

        frame = _frame(tools=[{"type": "mcp", "server_label": "s", "server_url": "https://x"}], store=False)
        await api._run_ws_turn(ws, "unscoped", {}, frame, {}, MagicMock(), "req-1")

        app.respond.options.return_value.remote.assert_called_once()
        handle.respond.options.return_value.remote.assert_not_called()
        assert ws.types == ["response.created", "response.completed"]

    @pytest.mark.asyncio
    async def test_mcp_tools_get_an_error_frame_while_the_app_isnt_ready(self, api):
        _wire(api, "m", _events())
        api.routes.mcp.update({"app": "gw.mcp", "ready": False})
        ws = _FakeWebSocket()

        frame = _frame(tools=[{"type": "mcp", "server_label": "s", "server_url": "https://x"}], store=False)
        await api._run_ws_turn(ws, "unscoped", {}, frame, {}, MagicMock(), "req-1")

        assert ws.types == ["error"]
        assert (ws.events[0]["status"], ws.events[0]["error"]["message"]) == (503, "mcp not ready")


class TestMcpRefusal:
    @pytest.mark.asyncio
    async def test_a_model_refusal_after_the_listing_is_a_response_failed_not_an_error_frame(self, api):
        _wire(api, "m", _events(create_error_response("bad effort")))
        ws = _FakeWebSocket()
        tool = {"type": "mcp", "server_label": "dice", "server_url": "https://dice/mcp"}

        async def fake_list(_self, _server):
            return ListOutcome(tools=[McpListToolsTool(name="roll", input_schema={"type": "object"})])

        with patch("modelship.openai.mcp.executor.LocalExecutor.list_tools", fake_list):
            await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False, tools=[tool]), {}, MagicMock(), "req-1")

        assert not any("status" in event for event in ws.events if event["type"] == "error")  # no error frame
        assert ws.types[-2:] == ["error", "response.failed"]
        failed = ws.events[-1]
        assert failed["type"] == "response.failed"
        assert failed["response"]["error"] == {"code": "invalid_prompt", "message": "bad effort"}
        assert [o["type"] for o in failed["response"]["output"]] == ["mcp_list_tools"]


class TestFrameValidation:
    @pytest.mark.asyncio
    async def test_invalid_json_yields_error_frame(self, api, request_outcomes):
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, "{not json", {}, MagicMock(), "req-1")
        assert ws.types == ["error"]
        assert ws.events[0]["status"] == 400
        assert request_outcomes() == [("", "create_response_ws", "error", "http_400")]

    @pytest.mark.asyncio
    async def test_wrong_type_field_yields_error_frame(self, api, request_outcomes):
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, json.dumps({"type": "ping"}), {}, MagicMock(), "req-1")
        assert ws.types == ["error"]
        assert request_outcomes() == [("", "create_response_ws", "error", "http_400")]

    @pytest.mark.asyncio
    async def test_invalid_request_body_yields_error_frame(self, api, request_outcomes):
        ws = _FakeWebSocket()
        raw = _frame(max_output_tokens="lots")
        await api._run_ws_turn(ws, "unscoped", {}, raw, {}, MagicMock(), "req-1")
        assert ws.types == ["error"]
        assert ws.events[0]["error"]["type"] == "invalid_request_error"
        assert request_outcomes() == [("", "create_response_ws", "error", "http_400")]

    @pytest.mark.asyncio
    async def test_unknown_model_yields_error_frame(self, api, request_outcomes):
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(model="nope"), {}, MagicMock(), "req-1")
        assert ws.types == ["error"]
        assert ws.events[0]["status"] == 404
        assert request_outcomes() == [("", "create_response_ws", "error", "model_not_found")]

    @pytest.mark.asyncio
    async def test_an_expected_model_with_nothing_routed_yields_a_503_frame(self, api):
        route_models(api, {}, expected=["m"])
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(model="m"), {}, MagicMock(), "req-1")
        assert ws.events[0]["status"] == 503
        assert ws.events[0]["error"]["type"] == "api_error"


class TestPreviousResponseIdResolution:
    @pytest.mark.asyncio
    async def test_unknown_previous_response_id_sends_not_found_error_frame(self, api, request_outcomes):
        handle = _wire(api, "m", _events(_terminal("resp_1")))
        ws = _FakeWebSocket()

        await api._run_ws_turn(ws, "unscoped", {}, _frame(previous_response_id="resp_nope"), {}, MagicMock(), "req-1")

        assert ws.types == ["error"]
        assert ws.events[0]["error"]["code"] == "previous_response_not_found"
        handle.respond.options.return_value.remote.assert_not_called()
        assert request_outcomes() == [("m", "create_response_ws", "error", "http_404")]

    @pytest.mark.asyncio
    async def test_continuation_resolves_from_connection_local_cache(self, api):
        _wire(
            api, "m", _events(_terminal("resp_1", output=[{"type": "message", "role": "assistant", "content": "hey"}]))
        )
        ws = _FakeWebSocket()
        conn_cache: dict = {}
        await api._run_ws_turn(
            ws, "unscoped", {}, _frame(input="turn one", store=False), conn_cache, MagicMock(), "req-1"
        )
        assert "resp_1" in conn_cache

        handle2 = _wire(api, "m", _events(_terminal("resp_2")))
        await api._run_ws_turn(
            ws,
            "unscoped",
            {},
            _frame(input="turn two", previous_response_id="resp_1", store=False),
            conn_cache,
            MagicMock(),
            "req-2",
        )

        dispatched = handle2.respond.options.return_value.remote.call_args.args[0]
        assert dispatched.input == [
            {"type": "message", "role": "user", "content": "turn one"},
            {"type": "message", "role": "assistant", "content": "hey"},
            {"type": "message", "role": "user", "content": "turn two"},
        ]
        assert ws.types == ["response.completed", "response.completed"]
        assert "resp_2" in conn_cache

    @pytest.mark.asyncio
    async def test_a_cached_continuation_routes_with_its_first_turns_key(self, api):
        first = _wire(
            api, "m", _events(_terminal("resp_1", output=[{"type": "message", "role": "assistant", "content": "hey"}]))
        )
        ws = _FakeWebSocket()
        conn_cache: dict = {}
        await api._run_ws_turn(
            ws, "unscoped", {}, _frame(input="turn one", store=False), conn_cache, MagicMock(), "req-1"
        )
        second = _wire(api, "m", _events(_terminal("resp_2")))
        await api._run_ws_turn(
            ws,
            "unscoped",
            {},
            _frame(input="turn two", previous_response_id="resp_1", store=False),
            conn_cache,
            MagicMock(),
            "req-2",
        )

        key = first.respond.options.call_args.kwargs["session_id"]
        assert key and second.respond.options.call_args.kwargs["session_id"] == key

    @pytest.mark.asyncio
    async def test_reconnect_on_a_fresh_socket_misses_a_store_false_response(self, api):
        # Socket B is a different connection with its own, empty, conn_cache — a miss
        # even though resp_1 is real on socket A.
        _wire(api, "m", _events(_terminal("resp_1")))
        ws_a = _FakeWebSocket()
        conn_cache_a: dict = {}
        await api._run_ws_turn(ws_a, "unscoped", {}, _frame(store=False), conn_cache_a, MagicMock(), "req-1")
        assert "resp_1" in conn_cache_a

        handle_b = _wire(api, "m", _events(_terminal("resp_2")))
        ws_b = _FakeWebSocket()
        conn_cache_b: dict = {}
        await api._run_ws_turn(
            ws_b, "unscoped", {}, _frame(previous_response_id="resp_1"), conn_cache_b, MagicMock(), "req-2"
        )

        assert ws_b.types == ["error"]
        assert ws_b.events[0]["error"]["code"] == "previous_response_not_found"
        handle_b.respond.options.return_value.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_continuation_evicts_the_cached_previous_response_id(self, api):
        _wire(api, "m", _events(_terminal("resp_1")))
        ws = _FakeWebSocket()
        conn_cache: dict = {}
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), conn_cache, MagicMock(), "req-1")
        assert "resp_1" in conn_cache

        # Turn 2 continues resp_1 (a cache hit) but the loader fails it.
        failing_gen = _events(create_error_response("orphaned function_call_output", status_code=400))
        _wire(api, "m", failing_gen)
        await api._run_ws_turn(
            ws,
            "unscoped",
            {},
            _frame(previous_response_id="resp_1", store=False),
            conn_cache,
            MagicMock(),
            "req-2",
        )
        assert ws.types == ["response.completed", "error"]
        assert "resp_1" not in conn_cache

        # Turn 3 retries the same previous_response_id — now a clean miss, not a
        # replay of whatever broke turn 2.
        handle3 = _wire(api, "m", _events(_terminal("resp_3")))
        await api._run_ws_turn(
            ws,
            "unscoped",
            {},
            _frame(previous_response_id="resp_1", store=False),
            conn_cache,
            MagicMock(),
            "req-3",
        )
        assert ws.types[-1] == "error"
        assert ws.events[-1]["error"]["code"] == "previous_response_not_found"
        handle3.respond.options.return_value.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_store_false_continuation_gets_the_mcp_tool_list_of_an_earlier_turn(self, api):
        tool = {"type": "mcp", "server_label": "dice", "server_url": "https://dice/mcp", "require_approval": "never"}
        listing = {"type": "mcp_list_tools", "server_label": "dice", "tools": [{"name": "roll", "input_schema": {}}]}
        received = []

        def respond(request, model_app, context, *args):
            received.append(context.mcp_listings)
            output = [listing] if len(received) == 1 else []
            return _events(
                McpOutcome(asked=None, servers={"dice": "fp1"}),
                _terminal(f"resp_{len(received)}", output=output, tools=[tool]),
            )

        _wire(api, "m", _events())
        app = MagicMock()
        app.respond.options.return_value.remote.side_effect = respond
        wire_mcp_app(api, app)
        ws = _FakeWebSocket()
        conn_cache: dict = {}
        for n, previous in enumerate([None, "resp_1", "resp_2"]):
            frame = _frame(store=False, tools=[tool], previous_response_id=previous)
            await api._run_ws_turn(ws, "unscoped", {}, frame, conn_cache, MagicMock(), f"req-{n}")

        stored = {"dice": {"fingerprint": "fp1", "allowed_tools": None, "tools": listing["tools"]}}
        assert received == [{}, stored, stored]

    @pytest.mark.asyncio
    async def test_two_branches_from_one_cached_parent_each_run_the_approved_call(self, api):
        tool = {"type": "mcp", "server_label": "dice", "server_url": "https://dice/mcp"}
        tc_events, tc_item, tc_seq = _tool_call_events(
            call_id="call_1", fc_id="fc_1", name="mcp_dice__roll", arguments='{"n":2}', oi=0, start_seq=2
        )
        asking_turn = [_created("i1"), _in_progress("i1"), *tc_events, _inner_terminal("i1", [tc_item], seq=tc_seq)]
        _wire(api, "m", _events(*asking_turn))
        ws = _FakeWebSocket()
        conn_cache: dict = {}

        async def fake_list(_self, _server):
            return ListOutcome(
                tools=[McpListToolsTool(name="roll", input_schema={"type": "object"}, description="Roll dice.")]
            )

        with (
            patch("modelship.openai.mcp.executor.LocalExecutor.list_tools", fake_list),
            patch(
                "modelship.openai.mcp.executor.LocalExecutor.call_tool", return_value=CallOutcome(output="9")
            ) as call_tool,
        ):
            await api._run_ws_turn(
                ws, "unscoped", {}, _frame(store=False, tools=[tool]), conn_cache, MagicMock(), "req-1"
            )
            asked = ws.events[-1]["response"]
            approval = next(o for o in asked["output"] if o["type"] == "mcp_approval_request")
            call_tool.assert_not_called()
            cached = conn_cache[asked["id"]]
            assert cached.mcp.pending == approval
            assert cached.mcp.answered == []

            for n, req_id in enumerate(("req-2", "req-3"), start=1):
                msg_events, msg_item, msg_seq = _message_events(oi=0, text="You rolled a 9.", start_seq=2)
                answer_turn = [
                    _created("i2"),
                    _in_progress("i2"),
                    *msg_events,
                    _inner_terminal("i2", [msg_item], seq=msg_seq),
                ]
                _wire(api, "m", _events(*answer_turn))
                answer = {"type": "mcp_approval_response", "approval_request_id": approval["id"], "approve": True}
                frame = _frame(input=[answer], previous_response_id=asked["id"], store=False, tools=[tool])
                await api._run_ws_turn(ws, "unscoped", {}, frame, conn_cache, MagicMock(), req_id)

                branch = ws.events[-1]["response"]
                assert branch["status"] == "completed"
                assert "mcp_call" in [o["type"] for o in branch["output"]]
                assert call_tool.call_count == n
                # The asking response's cached entry is never replaced or mutated.
                assert conn_cache[asked["id"]] is cached
                assert cached.mcp.answered == []


class TestMidStreamFailures:
    @pytest.mark.asyncio
    async def test_raytaskerror_with_value_error_cause_yields_400_error_frame(self, api, request_outcomes):
        class _FakeValidationError(ValueError):
            def __init__(self, message: str, parameter: str) -> None:
                super().__init__(message)
                self.parameter = parameter

        cause = _FakeValidationError("This model's maximum context length is 14512 tokens.", "input_tokens")
        err = RayTaskError(function_name="fn", traceback_str="tb", cause=cause)

        async def gen():
            if False:
                yield  # pragma: no cover
            raise err

        _wire(api, "m", gen())
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert ws.types == ["error"]
        assert ws.events[0]["error"]["param"] == "input_tokens"
        assert "maximum context length" in ws.events[0]["error"]["message"]
        assert request_outcomes() == [("m", "create_response_ws", "error", "validation_error")]

    @pytest.mark.asyncio
    async def test_error_response_mid_generator_yields_error_frame_and_does_not_raise(self, api, request_outcomes):
        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            yield create_error_response("boom", status_code=500, err_type="api_error")

        _wire(api, "m", gen())
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert ws.types == ["response.created", "error"]
        assert request_outcomes() == [("m", "create_response_ws", "error", "inference_error")]

    @pytest.mark.asyncio
    async def test_unhandled_exception_yields_generic_500_error_frame(self, api, request_outcomes):
        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            raise RuntimeError("engine blew up")

        _wire(api, "m", gen())
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert ws.types == ["response.created", "error"]
        assert ws.events[-1]["status"] == 500
        assert request_outcomes() == [("m", "create_response_ws", "error", "unhandled")]

    @pytest.mark.asyncio
    async def test_a_failed_event_is_recorded_as_a_stream_error(self, api, request_outcomes):
        _wire(api, "m", _events({"type": "response.failed", "sequence_number": 0, "response": {"status": "failed"}}))
        ws = _FakeWebSocket()
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert ws.types == ["error", "response.failed"]
        assert [event["sequence_number"] for event in ws.events] == [0, 1]
        assert ws.events[0]["error"] == {"type": "server_error", "code": "server_error", "message": "", "param": None}
        assert request_outcomes() == [("m", "create_response_ws", "error", "stream_error")]


class TestClientLeaving:
    @pytest.mark.asyncio
    async def test_a_turn_whose_client_left_is_recorded_once_as_cancelled(self, api, request_outcomes):
        ws = _FakeWebSocket()

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            ws.client_state = WebSocketState.DISCONNECTED

        _wire(api, "m", gen())
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert request_outcomes() == [("m", "create_response_ws", "cancelled", None)]

    @pytest.mark.asyncio
    async def test_a_turn_whose_send_fails_is_recorded_once_as_cancelled(self, api, request_outcomes):
        ws = _FakeWebSocket()
        ws.send_text = AsyncMock(side_effect=WebSocketDisconnect(code=1006))
        _wire(api, "m", _events({"type": "response.created", "sequence_number": 0}, _terminal("resp_1")))

        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert request_outcomes() == [("m", "create_response_ws", "cancelled", None)]

    @pytest.mark.asyncio
    async def test_a_turn_whose_client_left_after_its_final_event_is_recorded_as_ok(self, api, request_outcomes):
        ws = _FakeWebSocket()

        async def gen():
            yield _terminal("resp_1")
            ws.client_state = WebSocketState.DISCONNECTED

        _wire(api, "m", gen())
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert request_outcomes() == [("m", "create_response_ws", "ok", None)]

    @pytest.mark.asyncio
    async def test_a_client_leaving_after_a_failed_event_is_recorded_as_a_stream_error(self, api, request_outcomes):
        ws = _FakeWebSocket()

        async def gen():
            yield {"type": "response.failed", "sequence_number": 0, "response": {"status": "failed"}}
            ws.client_state = WebSocketState.DISCONNECTED

        _wire(api, "m", gen())
        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert request_outcomes() == [("m", "create_response_ws", "error", "stream_error")]

    @pytest.mark.asyncio
    async def test_a_send_failing_after_an_error_frame_is_recorded_as_an_inference_error(self, api, request_outcomes):
        ws = _FakeWebSocket()
        ws.send_text = AsyncMock(side_effect=[None, WebSocketDisconnect(code=1006)])
        _wire(
            api,
            "m",
            _events(
                create_error_response("boom", status_code=500, err_type="api_error"),
                {"type": "response.created", "sequence_number": 0},
            ),
        )

        await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert request_outcomes() == [("m", "create_response_ws", "error", "inference_error")]

    @pytest.mark.asyncio
    async def test_a_cancel_after_a_failed_event_is_recorded_as_a_stream_error(self, api, request_outcomes):
        async def gen():
            yield {"type": "response.failed", "sequence_number": 0, "response": {"status": "failed"}}
            raise asyncio.CancelledError

        _wire(api, "m", gen())
        ws = _FakeWebSocket()
        with pytest.raises(asyncio.CancelledError):
            await api._run_ws_turn(ws, "unscoped", {}, _frame(store=False), {}, MagicMock(), "req-1")

        assert ws.types == ["error", "response.failed"]
        assert request_outcomes() == [("m", "create_response_ws", "error", "stream_error")]


class _ScriptedSocket(_FakeWebSocket):
    """A socket `responses_ws` reads: the frames given, then whatever `leave()` sends, a disconnect."""

    def __init__(self, *frames: str):
        super().__init__()
        self.headers: dict[str, str] = {}
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        for frame in frames:
            self._incoming.put_nowait(frame)

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        frame = await self._incoming.get()
        if frame is None:
            self.client_state = WebSocketState.DISCONNECTED
            raise WebSocketDisconnect(code=1001)
        return frame

    def leave(self) -> None:
        self._incoming.put_nowait(None)


class TestASocketThatCloses:
    @pytest.mark.asyncio
    async def test_cancels_a_turn_that_sends_nothing_and_marks_its_request(self, api):
        stopped = asyncio.Event()

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            try:
                await asyncio.Event().wait()  # an MCP tool call that never answers
            finally:
                stopped.set()

        _wire(api, "m", gen())
        registry = MagicMock()
        registry.set.remote = AsyncMock()
        ws = _ScriptedSocket(_frame(store=False))
        with patch.dict(_ModelshipAPI.responses_ws.__globals__, {"get_disconnect_registry": lambda: registry}):
            session = asyncio.create_task(api.responses_ws(ws))
            async with asyncio.timeout(2):
                while not ws.sent:
                    await asyncio.sleep(0.01)
            ws.leave()
            await asyncio.wait_for(session, 2)

        assert stopped.is_set()
        registry.set.remote.assert_awaited_once()
