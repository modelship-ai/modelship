"""The gateway's relay of an MCP response the MCP app runs (`modelship/openai/mcp/relay.py`)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from modelship.infer import infer_config
from modelship.infer.infer_config import CallContext
from modelship.openai.mcp import relay
from modelship.openai.mcp.loop import McpLoopContext, McpOutcome
from modelship.openai.protocol import ErrorResponse, ResponseObject, ResponsesRequest, create_error_response

ASKED = {"type": "mcp_approval_request", "id": "mcpr_1", "name": "roll", "arguments": "{}", "server_label": "d"}
CREATED = {"type": "response.created", "sequence_number": 0}
COMPLETED = {
    "type": "response.completed",
    "sequence_number": 2,
    "response": {"id": "resp_1", "object": "response", "status": "completed", "model": "m", "output": [ASKED]},
}


class _Stream:
    """The app's stream as the gateway's handle gives it: items, an optional failure after them, `cancel()`."""

    def __init__(self, *items, fail: Exception | None = None, hang: bool = False):
        self.items, self.fail, self.hang = list(items), fail, hang
        self.cancelled = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.hang:
            await asyncio.sleep(60)
        if self.items:
            return self.items.pop(0)
        if self.fail is not None:
            raise self.fail
        raise StopAsyncIteration

    def cancel(self):
        self.cancelled = True


def _app(stream: _Stream) -> MagicMock:
    app = MagicMock()
    app.respond.options.return_value.remote.return_value = stream
    return app


def _model() -> MagicMock:
    model = MagicMock()
    model.app_name = "gw.m-0123456789"
    return model


def _registry() -> MagicMock:
    registry = MagicMock()
    registry.set.remote = AsyncMock()
    return registry


async def _run(stream: _Stream, *, stream_events=True, registry=None, context=None):
    context = context if context is not None else McpLoopContext()
    request = ResponsesRequest(model="m", input="hi", stream=stream_events)
    gen = relay.run_on_mcp_app(_app(stream), _model(), request, context, CallContext({}, registry, "req_1", "anon"))
    return [item async for item in gen], context


class TestRelay:
    @pytest.mark.asyncio
    async def test_events_pass_and_the_outcome_goes_into_the_context(self):
        items, context = await _run(_Stream(CREATED, McpOutcome(asked=ASKED), COMPLETED), registry=_registry())
        assert items == [CREATED, COMPLETED]
        assert context.asked == ASKED
        assert context.next_state().pending == ASKED

    @pytest.mark.asyncio
    async def test_a_non_streamed_request_gets_one_response_object(self):
        items, _ = await _run(_Stream(CREATED, McpOutcome(asked=None), COMPLETED), stream_events=False)
        assert len(items) == 1 and isinstance(items[0], ResponseObject)
        assert items[0].id == "resp_1"

    @pytest.mark.asyncio
    async def test_a_refusal_passes_through_as_the_first_item(self):
        refusal = create_error_response("no", err_type="invalid_request_error", param="tools")
        items, _ = await _run(_Stream(refusal), stream_events=False)
        assert items == [refusal]

    @pytest.mark.asyncio
    async def test_it_sends_the_models_app_name_and_the_shared_registry_when_none_is_given(self):
        stream, registry = _Stream(CREATED, McpOutcome(asked=None), COMPLETED), _registry()
        app = _app(stream)
        request = ResponsesRequest(model="m", input="hi", stream=True)
        with patch.object(infer_config, "get_disconnect_registry", return_value=registry):
            gen = relay.run_on_mcp_app(
                app, _model(), request, McpLoopContext(), CallContext({}, None, "req_1", "anon"), "resp_1"
            )
            [item async for item in gen]
        args = app.respond.options.return_value.remote.call_args.args
        assert (args[1], args[3].registry, args[3].request_id, args[4]) == (
            "gw.m-0123456789",
            registry,
            "req_1",
            "resp_1",
        )


class TestNoFirstItem:
    @pytest.mark.asyncio
    async def test_503_and_cancel_when_the_app_sends_nothing_in_time(self, monkeypatch):
        monkeypatch.setattr(relay, "FIRST_ITEM_TIMEOUT_S", 0.01)
        stream = _Stream(CREATED, hang=True)
        request = ResponsesRequest(model="m", input="hi", stream=True)
        gen = relay.run_on_mcp_app(
            _app(stream), _model(), request, McpLoopContext(), CallContext({}, _registry(), "r", "a")
        )
        # read as the HTTP caller does: it stops at the error and never resumes or closes the generator
        first = await gen.__anext__()
        assert isinstance(first, ErrorResponse)
        assert (first._http_status, first.error.message) == (503, "mcp not ready")
        assert stream.cancelled


class TestFailures:
    @pytest.mark.asyncio
    async def test_an_app_that_dies_mid_response_stops_its_model_call_through_the_registry(self):
        registry = _registry()
        stream = _Stream(CREATED, fail=RuntimeError("replica died"))
        with pytest.raises(RuntimeError, match="replica died"):
            await _run(stream, registry=registry)
        registry.set.remote.assert_awaited_once_with("req_1")
        assert stream.cancelled

    @pytest.mark.asyncio
    async def test_a_client_that_leaves_cancels_the_apps_stream(self):
        stream = _Stream(CREATED, COMPLETED)
        request = ResponsesRequest(model="m", input="hi", stream=True)
        gen = relay.run_on_mcp_app(
            _app(stream), _model(), request, McpLoopContext(), CallContext({}, _registry(), "r", "a")
        )
        assert await gen.__anext__() == CREATED
        await gen.aclose()
        assert stream.cancelled

    @pytest.mark.asyncio
    async def test_a_client_that_leaves_after_the_terminal_event_leaves_the_stream_alone(self):
        stream = _Stream(CREATED, COMPLETED)
        request = ResponsesRequest(model="m", input="hi", stream=True)
        gen = relay.run_on_mcp_app(
            _app(stream), _model(), request, McpLoopContext(), CallContext({}, _registry(), "r", "a")
        )
        assert [await gen.__anext__(), await gen.__anext__()] == [CREATED, COMPLETED]
        await gen.aclose()
        assert not stream.cancelled

    @pytest.mark.asyncio
    async def test_a_finished_stream_is_not_cancelled(self):
        stream = _Stream(CREATED, McpOutcome(asked=None), COMPLETED)
        await _run(stream, registry=_registry())
        assert not stream.cancelled
