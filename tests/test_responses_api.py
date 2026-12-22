"""Route-level tests for /v1/responses, including conversation state.

The route hands `ResponsesRequest` straight to `handle.respond` with no
chat<->Responses translation, threading the result through `_handle_response`
like `create_chat_completion`'s route. Feature-support validation (e.g.
rejecting `background`) happens inside the deployment's `create_response`,
surfacing here as a leading `ErrorResponse` from the handle.

State is the exception: the gateway resolves `previous_response_id` into
`input` before the Ray hop and stores the result on the way out. GET/DELETE
carry no model, so they can't be routed to a deployment.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from modelship.openai.api import ModelshipAPI
from modelship.openai.mcp.context import McpOutcome
from modelship.openai.protocol import ResponsesRequest, create_error_response
from modelship.openai.protocol.responses import ResponseObject, ResponseOutputMessage, ResponseOutputText, ResponseUsage
from modelship.openai.replies import error_reply
from modelship.openai.responses.errors import ResponsesApiError
from modelship.state import MemoryStoreActor, StateStoreUnavailableError
from tests.conftest import build_gateway, route_models, wire_responses_app

_ModelshipAPI = ModelshipAPI.func_or_class

# The plain class behind @ray.remote — a real store with no cluster (the actor-backed
# MemoryStateStore the gateway builds by default needs an initialized Ray).
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


@pytest.fixture
def api():
    with (
        patch("modelship.openai.api.serve.get_replica_context") as mock_ctx,
        # See test_api.py's api fixture: stub configure_logging (via the cloudpickled
        # class's globals) so gateway instantiation doesn't leak global logging state.
        patch.dict(_ModelshipAPI.health.__globals__, {"configure_logging": lambda: None}),
    ):
        mock_ctx.return_value.app_name = "test-gateway"
        inst = build_gateway("test-gateway", store=_MemoryStore())
        return inst


def _raw_request():
    # headers={} resolves to the shared "unscoped" identity (auth.resolve_identity),
    # stable across requests — so two calls in one test share a conversation scope.
    raw = MagicMock()
    raw.headers = {}
    return raw


def _stored(
    api, response_id: str = "resp_1", identity: str = "unscoped", output=None, input_items=None, mcp: dict | None = None
):
    """Seed a stored response the way a completed turn would have left it, with
    the approval state *mcp* when given."""
    api._state_store.append(
        f"responses-log/{identity}/{response_id}",
        1,
        {"response_id": response_id, "input": input_items if input_items is not None else [], "output": output or []},
    )
    api._state_store.set(
        f"responses/{identity}/{response_id}",
        {
            "response": {"id": response_id, "object": "response", "status": "completed", "output": []},
            "log": response_id,
            "depth": 1,
            **({"mcp": mcp} if mcp is not None else {}),
        },
    )


def _without_ids(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in item.items() if k != "id"} for item in items]


class TestResponsesRoute:
    @pytest.mark.asyncio
    async def test_dispatches_original_request_to_respond(self, api):
        handle = MagicMock()
        remote = handle.respond.options.return_value.remote
        route_models(api, {"m": handle})

        request = ResponsesRequest(model="m", input="hi", instructions="be terse")

        hr = AsyncMock(return_value="OK")
        with patch.dict(_ModelshipAPI.health.__globals__, {"reply": hr}):
            result = await api.create_response(request, _raw_request())

        assert result == "OK"
        # No gateway-side translation: the original ResponsesRequest is handed
        # straight to the deployment, which owns chat<->Responses shaping now.
        assert remote.call_args.args[0] is request
        hr.assert_awaited_once()
        assert hr.call_args.args[1].operation == "create_response"

    @pytest.mark.asyncio
    async def test_stream_true_dispatches_and_returns_event_stream(self, api):
        # The deployment (BaseInfer.create_response) produces Responses event
        # dicts directly; the route SSE-frames them via streaming.frame_sse.
        handle = MagicMock()

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            yield {"type": "response.completed", "sequence_number": 1, "response": {}}

        handle.respond.options.return_value.remote.return_value = gen()
        route_models(api, {"m": handle})

        request = ResponsesRequest(model="m", input="hi", stream=True)
        result = await api.create_response(request, _raw_request())

        assert result.media_type == "text/event-stream"
        assert handle.respond.options.return_value.remote.call_args.args[0] is request

        body = "".join([chunk async for chunk in result.body_iterator])
        assert "event: response.created" in body
        assert "event: response.completed" in body

    @pytest.mark.asyncio
    async def test_a_failed_event_is_recorded_as_a_stream_error(self, api, request_outcomes):
        handle = MagicMock()

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            yield {"type": "response.failed", "sequence_number": 1, "response": {"status": "failed"}}

        handle.respond.options.return_value.remote.return_value = gen()
        route_models(api, {"m": handle})

        result = await api.create_response(ResponsesRequest(model="m", input="hi", stream=True), _raw_request())
        [chunk async for chunk in result.body_iterator]

        assert request_outcomes() == [("m", "create_response", "error", "stream_error")]

    @pytest.mark.asyncio
    async def test_invalid_param_returns_400_not_500(self, api):
        # reasoning.effort validation fails in the deployment as a pydantic
        # ValidationError; that must surface as 400, not 500.
        handle = MagicMock()

        async def gen():
            yield create_error_response("bad reasoning.effort value", err_type="invalid_request_error")

        handle.respond.options.return_value.remote.return_value = gen()
        route_models(api, {"m": handle})

        request = ResponsesRequest(model="m", input="hi", reasoning={"effort": "turbo"})
        result = await api.create_response(request, _raw_request())
        assert result.status_code == 400
        body = json.loads(bytes(result.body))
        assert body["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_end_to_end_through_handle_response(self, api):
        # Drives the real _handle_response with a mock generator yielding an
        # already-built ResponseObject.
        handle = MagicMock()

        async def gen():
            yield ResponseObject(
                model="m",
                output=[ResponseOutputMessage(content=[ResponseOutputText(text="hello!")])],
                usage=ResponseUsage(input_tokens=1, output_tokens=2, total_tokens=3),
            )

        handle.respond.options.return_value.remote.return_value = gen()
        route_models(api, {"m": handle})

        request = ResponsesRequest(model="m", input="hi")
        result = await api.create_response(request, _raw_request())

        body = json.loads(bytes(result.body))
        assert body["object"] == "response"
        assert body["output"][0]["type"] == "message"
        assert body["output"][0]["content"][0]["text"] == "hello!"
        assert body["usage"]["input_tokens"] == 1


def _mcp_app(*items):
    """A ready Responses app's handle whose stream gives *items*."""
    app = MagicMock()

    async def gen():
        for item in items:
            yield item

    app.respond.options.return_value.remote.side_effect = lambda *args: gen()
    return app


_COMPLETED = {
    "type": "response.completed",
    "response": ResponseObject(
        model="m", output=[ResponseOutputMessage(content=[ResponseOutputText(text="via the responses app")])]
    ).model_dump(mode="json"),
}
_MCP_TOOLS = [{"type": "mcp", "server_label": "s", "server_url": "http://x"}]


class TestMcpRouting:
    """Wiring only: a request with `mcp` tools goes to the gateway's Responses app, which runs the loop
    (test_mcp_loop.py, test_mcp_approvals_e2e.py); any other request goes to the model as before."""

    @pytest.mark.asyncio
    async def test_mcp_tools_go_to_the_responses_app_with_the_models_app_name(self, api):
        handle = MagicMock()
        handle.app_name = "m-a1b2c"
        route_models(api, {"m": handle})
        app = _mcp_app(McpOutcome(asked=None), _COMPLETED)
        wire_responses_app(api, app)

        result = await api.create_response(ResponsesRequest(model="m", input="hi", tools=_MCP_TOOLS), _raw_request())

        handle.respond.options.return_value.remote.assert_not_called()
        args = app.respond.options.return_value.remote.call_args.args
        assert args[1] == "m-a1b2c"
        body = json.loads(bytes(result.body))
        assert body["output"][0]["content"][0]["text"] == "via the responses app"

    @pytest.mark.asyncio
    async def test_no_mcp_tool_uses_handle_respond_as_before(self, api):
        handle = MagicMock()

        async def gen():
            yield ResponseObject(model="m", output=[])

        handle.respond.options.return_value.remote.return_value = gen()
        route_models(api, {"m": handle})
        app = _mcp_app()
        wire_responses_app(api, app)

        await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())

        app.respond.options.return_value.remote.assert_not_called()
        handle.respond.options.return_value.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_model_with_configured_servers_runs_on_the_responses_app_without_mcp_tools(self, api):
        handle = MagicMock()
        handle.app_name = "m-a1b2c"
        route_models(api, {"m": handle})
        app = _mcp_app(McpOutcome(asked=None, servers={"home": "fp1"}, configured=["home"]), _COMPLETED)
        wire_responses_app(api, app, servers={"m": ["home"]})

        result = await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())

        handle.respond.options.return_value.remote.assert_not_called()
        assert app.respond.options.return_value.remote.call_args.args[1] == "m-a1b2c"
        assert json.loads(bytes(result.body))["output"][0]["content"][0]["text"] == "via the responses app"

    @pytest.mark.asyncio
    async def test_another_models_configured_servers_change_nothing(self, api):
        handle = _wire(api, _response_gen())
        app = _mcp_app()
        wire_responses_app(api, app, servers={"other": ["home"]})

        await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())

        app.respond.options.return_value.remote.assert_not_called()
        handle.respond.options.return_value.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_an_approval_for_a_configured_server_is_accepted_without_mcp_tools(self, api):
        route_models(api, {"m": MagicMock()})
        app = _mcp_app(McpOutcome(asked=None), _COMPLETED)
        wire_responses_app(api, app, servers={"m": ["home"]})
        asked = {"type": "mcp_approval_request", "id": "mcpr_1", "name": "turn_on", "arguments": "{}"}
        asked["server_label"] = "home"
        state = {"pending": asked, "answered": [], "servers": {"home": "fp1"}, "configured": ["home"]}
        _stored(api, "resp_1", output=[asked], mcp=state)
        answer = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}

        request = ResponsesRequest(model="m", input=[answer], previous_response_id="resp_1")
        await api.create_response(request, _raw_request())

        context = app.respond.options.return_value.remote.call_args.args[2]
        assert [(a.request["id"], a.configured) for a in context.approvals] == [("mcpr_1", True)]

    @pytest.mark.asyncio
    async def test_a_request_without_mcp_tools_needs_no_responses_app(self, api):
        handle = _wire(api, _response_gen())
        api.routes.responses.update(None)

        await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())

        handle.respond.options.return_value.remote.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", [None, {"app": "gw.responses", "ready": False}])
    async def test_mcp_tools_get_503_while_the_app_isnt_ready(self, api, route):
        _wire(api, _response_gen())
        api.routes.responses.update(route)

        with pytest.raises(HTTPException) as exc:
            await api.create_response(ResponsesRequest(model="m", input="hi", tools=_MCP_TOOLS), _raw_request())

        assert (exc.value.status_code, exc.value.detail) == (503, "responses not ready")

    @pytest.mark.asyncio
    async def test_503_when_the_apps_handle_cant_be_had(self, api):
        _wire(api, _response_gen())
        api.routes.responses.update({"app": "gw.responses", "ready": True})

        with (
            patch("modelship.deploy.app_handles.serve.get_app_handle", side_effect=KeyError("gw.responses")),
            pytest.raises(HTTPException) as exc,
        ):
            await api.create_response(ResponsesRequest(model="m", input="hi", tools=_MCP_TOOLS), _raw_request())

        assert exc.value.status_code == 503

    @pytest.mark.asyncio
    async def test_the_loop_context_comes_from_the_stored_chain(self, api):
        handle = MagicMock()
        route_models(api, {"m": handle})
        app = _mcp_app(McpOutcome(asked=None), _COMPLETED)
        wire_responses_app(api, app)
        asked = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "name": "roll",
            "arguments": '{"n":2}',
            "server_label": "dice",
        }
        _stored(api, "resp_1", output=[asked], mcp={"pending": asked, "answered": []})
        answer = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}
        request = ResponsesRequest(
            model="m",
            input=[answer],
            previous_response_id="resp_1",
            tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://x"}],
        )

        await api.create_response(request, _raw_request())

        context = app.respond.options.return_value.remote.call_args.args[2]
        assert [(a.request["id"], a.approve) for a in context.approvals] == [("mcpr_1", True)]
        assert context.next_state().answered == ["mcpr_1"]


def _response_gen(response_id="resp_new", text="hello!"):
    async def gen():
        yield ResponseObject(
            id=response_id,
            model="m",
            output=[ResponseOutputMessage(content=[ResponseOutputText(text=text)])],
        )

    return gen()


def _wire(api, gen):
    handle = MagicMock()
    handle.respond.options.return_value.remote.return_value = gen
    route_models(api, {"m": handle})
    return handle


class TestPreviousResponseIdResolution:
    """History is resolved gateway-side, before the Ray hop — the loader only ever
    sees a flat `input`."""

    @pytest.mark.asyncio
    async def test_history_is_prepended_to_input_before_dispatch(self, api):
        _stored(
            api,
            "resp_1",
            output=[{"type": "message", "role": "assistant", "content": "your name is Alex"}],
            input_items=[{"type": "message", "role": "user", "content": "my name is Alex"}],
        )
        handle = _wire(api, _response_gen())

        request = ResponsesRequest(model="m", input="what is my name?", previous_response_id="resp_1")
        with patch.dict(_ModelshipAPI.health.__globals__, {"reply": AsyncMock(return_value="OK")}):
            await api.create_response(request, _raw_request())

        dispatched = handle.respond.options.return_value.remote.call_args.args[0]
        assert dispatched.input == [
            {"type": "message", "role": "user", "content": "my name is Alex"},
            {"type": "message", "role": "assistant", "content": "your name is Alex"},
            {"type": "message", "role": "user", "content": "what is my name?"},
        ]

    @pytest.mark.asyncio
    async def test_unknown_previous_response_id_is_404(self, api):
        _wire(api, _response_gen())
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_nope")

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 404
        # ResponsesApiError carries a machine-readable code; _error_response renders
        # the OpenAI envelope instead of FastAPI's default {"detail": ...} body.
        assert isinstance(exc.value, ResponsesApiError)
        assert exc.value.err.error.code == "previous_response_not_found"
        assert exc.value.err.error.param == "previous_response_id"
        body = json.loads(bytes(error_reply(exc.value.err).body))
        assert body["error"]["code"] == "previous_response_not_found"

    @pytest.mark.asyncio
    async def test_an_approval_without_previous_response_id_is_refused_before_any_call(self, api):
        handle = _wire(api, _response_gen())
        answer = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}
        request = ResponsesRequest(model="m", input=[answer])

        with pytest.raises(ResponsesApiError) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 400
        assert exc.value.err.error.message.endswith("weren't passed as input: mcpr_1")
        handle.respond.options.assert_not_called()

    @pytest.mark.asyncio
    async def test_malformed_previous_response_id_is_404(self, api):
        # Never a key we could have written, so it can't resolve — 404 before any lookup.
        _wire(api, _response_gen())
        request = ResponsesRequest(model="m", input="hi", previous_response_id="../../effective/test-gateway")

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_another_identity_cannot_continue_the_conversation(self, api):
        _stored(api, "resp_1", identity="someone-else")
        _wire(api, _response_gen())
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_1")

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_store_outage_is_503_not_404(self, api):
        # An outage must never look like a legitimately unknown id — that would tell a
        # client to start over and silently lose the conversation.
        _stored(api, "resp_1")
        _wire(api, _response_gen())
        api._state_store = MagicMock()
        api._state_store.get_async = AsyncMock(side_effect=StateStoreUnavailableError("down"))

        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_1")
        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 503

    @pytest.mark.asyncio
    async def test_no_previous_response_id_does_not_touch_the_store(self, api):
        api._state_store = MagicMock()
        api._state_store.get_async = AsyncMock(side_effect=AssertionError("store must not be read"))
        api._state_store.set_async = AsyncMock()
        _wire(api, _response_gen())

        request = ResponsesRequest(model="m", input="hi")
        with patch.dict(_ModelshipAPI.health.__globals__, {"reply": AsyncMock(return_value="OK")}):
            await api.create_response(request, _raw_request())


class TestPersistence:
    @pytest.mark.asyncio
    async def test_non_streaming_response_is_stored(self, api):
        _wire(api, _response_gen(response_id="resp_new"))
        request = ResponsesRequest(model="m", input="hi")

        await api.create_response(request, _raw_request())

        record = api._state_store.get("responses/unscoped/resp_new")
        assert record["response"]["id"] == "resp_new"
        [entry] = api._state_store.read_range(f"responses-log/unscoped/{record['log']}")
        assert _without_ids(entry["input"]) == [{"type": "message", "role": "user", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_store_defaults_to_true_when_unset(self, api):
        # A client following OpenAI's default flow never sends `store`, then expects
        # previous_response_id to work on the next turn.
        _wire(api, _response_gen(response_id="resp_default"))
        await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())
        assert api._state_store.get("responses/unscoped/resp_default") is not None

    @pytest.mark.asyncio
    async def test_explicit_store_false_is_not_stored(self, api):
        _wire(api, _response_gen(response_id="resp_nostore"))
        await api.create_response(ResponsesRequest(model="m", input="hi", store=False), _raw_request())
        assert api._state_store.get("responses/unscoped/resp_nostore") is None

    @pytest.mark.asyncio
    async def test_continued_turn_stores_only_its_own_input_after_its_parent(self, api):
        _stored(
            api,
            "resp_1",
            output=[{"type": "message", "role": "assistant", "content": "hi back"}],
            input_items=[{"type": "message", "role": "user", "content": "hi"}],
        )
        _wire(api, _response_gen(response_id="resp_2"))

        request = ResponsesRequest(model="m", input="again", previous_response_id="resp_1")
        await api.create_response(request, _raw_request())

        record = api._state_store.get("responses/unscoped/resp_2")
        assert (record["log"], record["depth"]) == ("resp_1", 2)
        entries = api._state_store.read_range("responses-log/unscoped/resp_1")
        assert _without_ids(entries[1]["input"]) == [{"type": "message", "role": "user", "content": "again"}]

    @pytest.mark.asyncio
    async def test_non_streaming_store_failure_is_503(self, api):
        _wire(api, _response_gen())
        api._state_store = MagicMock()
        api._state_store.append_and_set_async = AsyncMock(side_effect=StateStoreUnavailableError("down"))

        result = await api.create_response(ResponsesRequest(model="m", input="hi"), _raw_request())
        assert result.status_code == 503

    @pytest.mark.asyncio
    async def test_streaming_response_is_stored(self, api):
        completed = {
            "type": "response.completed",
            "sequence_number": 3,
            "response": {"id": "resp_stream", "object": "response", "status": "completed", "output": []},
        }

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            yield completed

        _wire(api, gen())
        result = await api.create_response(ResponsesRequest(model="m", input="hi", stream=True), _raw_request())
        body = "".join([chunk async for chunk in result.body_iterator])

        assert "event: response.completed" in body
        assert api._state_store.get("responses/unscoped/resp_stream")["response"]["id"] == "resp_stream"

    @pytest.mark.asyncio
    async def test_streaming_store_failure_reports_response_failed(self, api):
        # The 200 and response.created are already sent, so this can't be a 503. Telling
        # the client it completed would hand back an id that 404s on the next turn.
        completed = {
            "type": "response.completed",
            "sequence_number": 3,
            "response": {"id": "resp_stream", "object": "response", "status": "completed", "output": []},
        }

        async def gen():
            yield {"type": "response.created", "sequence_number": 0}
            yield completed

        _wire(api, gen())
        api._state_store = MagicMock()
        api._state_store.append_and_set_async = AsyncMock(side_effect=StateStoreUnavailableError("down"))

        result = await api.create_response(ResponsesRequest(model="m", input="hi", stream=True), _raw_request())
        body = "".join([chunk async for chunk in result.body_iterator])

        assert "event: response.failed" in body
        assert "event: response.completed" not in body
        # [DONE] still follows a store-write failure (streaming.frame_sse), so split
        # on the frame boundary rather than assuming failed is the last event.
        failed_frame = next(part for part in body.split("\n\n") if part.startswith("event: response.failed"))
        failed = json.loads(failed_frame.split("data: ", 1)[1])
        assert failed["response"]["status"] == "failed"
        # replaces the terminal event, after the error event that takes its number
        assert failed["sequence_number"] == 4
        error_frame = next(part for part in body.split("\n\n") if part.startswith("event: error"))
        assert json.loads(error_frame.split("data: ", 1)[1])["sequence_number"] == 3


class TestGetDeleteInputItems:
    @pytest.mark.asyncio
    async def test_get_returns_stored_response_verbatim(self, api):
        _stored(api, "resp_1", output=[{"type": "message", "role": "assistant", "content": "hi"}])
        result = await api.get_response("resp_1", _raw_request())
        body = json.loads(bytes(result.body))
        assert body["id"] == "resp_1"
        assert body["output"] == [{"type": "message", "role": "assistant", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_get_unknown_is_404(self, api):
        with pytest.raises(HTTPException) as exc:
            await api.get_response("resp_nope", _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_another_identity_is_404(self, api):
        _stored(api, "resp_1", identity="someone-else")
        with pytest.raises(HTTPException) as exc:
            await api.get_response("resp_1", _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_store_outage_is_503(self, api):
        api._state_store = MagicMock()
        api._state_store.get_async = AsyncMock(side_effect=StateStoreUnavailableError("down"))
        with pytest.raises(HTTPException) as exc:
            await api.get_response("resp_1", _raw_request())
        assert exc.value.status_code == 503

    @pytest.mark.asyncio
    async def test_delete_removes_and_reports(self, api):
        _stored(api, "resp_1")
        result = await api.delete_response("resp_1", _raw_request())
        body = json.loads(bytes(result.body))
        assert body == {"id": "resp_1", "object": "response", "deleted": True}
        assert api._state_store.get("responses/unscoped/resp_1") is None

    @pytest.mark.asyncio
    async def test_delete_unknown_is_404(self, api):
        with pytest.raises(HTTPException) as exc:
            await api.delete_response("resp_nope", _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_another_identity_is_404_and_leaves_it_intact(self, api):
        _stored(api, "resp_1", identity="someone-else")
        with pytest.raises(HTTPException) as exc:
            await api.delete_response("resp_1", _raw_request())
        assert exc.value.status_code == 404
        assert api._state_store.get("responses/someone-else/resp_1") is not None

    @pytest.mark.asyncio
    async def test_input_items_lists_stored_input(self, api):
        _stored(api, "resp_1", input_items=[{"id": "msg_1", "type": "message", "role": "user", "content": "hi"}])
        result = await api.get_response_input_items("resp_1", _raw_request())
        body = json.loads(bytes(result.body))
        assert body["object"] == "list"
        assert body["data"][0]["content"] == "hi"
        assert body["first_id"] == "msg_1"
        assert body["last_id"] == "msg_1"
        assert body["has_more"] is False

    @pytest.mark.asyncio
    async def test_input_items_empty(self, api):
        _stored(api, "resp_1", input_items=[])
        result = await api.get_response_input_items("resp_1", _raw_request())
        body = json.loads(bytes(result.body))
        assert body["data"] == []
        assert body["first_id"] is None

    @pytest.mark.asyncio
    async def test_input_items_unknown_is_404(self, api):
        with pytest.raises(HTTPException) as exc:
            await api.get_response_input_items("resp_nope", _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.parametrize("bad_id", ["../../effective/test-gateway", "a/b", "resp 1", "", "x" * 129])
    @pytest.mark.asyncio
    async def test_malformed_id_is_404(self, api, bad_id):
        # response_id becomes a state-key segment; enforce our own id shape rather than
        # letting arbitrary text through to the backend.
        with pytest.raises(HTTPException) as exc:
            await api.get_response(bad_id, _raw_request())
        assert exc.value.status_code == 404
