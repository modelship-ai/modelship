"""A call stops when a replica it came through dies: a model call (`ModelDeployment._serve`), an MCP response
(`ResponsesDeployment.respond`), an MCP listing or tool call (`ResponsesDeployment.list_tools`, `call_tool`) and a
realtime session (`RealtimePipeline.realtime`), each through its `CallerGuard`; and the callers a call carries
(`CallContext.via`)."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from ray.exceptions import ActorDiedError

from modelship.infer import caller_guard, callers, responses_deployment
from modelship.infer.caller_watch import CallerWatch
from modelship.infer.callers import Caller, callers_from_here
from modelship.infer.infer_config import CallContext
from modelship.infer.model_deployment import ModelDeployment
from modelship.infer.pipelines.realtime import realtime_pipeline
from modelship.infer.pipelines.realtime.realtime_pipeline import RealtimePipeline
from modelship.infer.pipelines.relay import RealtimeOpened, RealtimeOpening
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.servers import ClientServerRef, ClientTarget
from modelship.openai.protocol import ResponsesRequest
from tests.conftest import responses_replica
from tests.test_pipeline_replica import CHAT as _CHAT
from tests.test_pipeline_replica import _Routes

_ModelDeployment = ModelDeployment.func_or_class
TICK = 0.01
GATEWAY = Caller("gateway-replica", "gateway-handle")  # type: ignore[arg-type]
PIPELINE = Caller("pipeline-replica", "pipeline-handle")  # type: ignore[arg-type]


class _Pings:
    """Answers a ping for each caller's handle, raising ActorDiedError for one in *dead*."""

    def __init__(self) -> None:
        self.dead: set[str] = set()

    async def __call__(self, handle) -> None:
        if handle in self.dead:
            raise ActorDiedError()


@pytest.fixture
def pings():
    """The caller watch every CallerGuard uses, pinging through a `_Pings`."""
    pings = _Pings()
    with patch.object(caller_guard, "shared_caller_watch", return_value=CallerWatch(ping=pings, interval_s=TICK)):
        yield pings


class _Held:
    """Work that runs until it's stopped, telling whether it started and stopped."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()

    async def result(self):
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.stopped.set()

    async def stream(self):
        yield "first"
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.stopped.set()


class TestCallContext:
    def test_each_replica_a_call_goes_through_is_added_after_those_before_it(self):
        call = CallContext({}, "req-1", "anon", (GATEWAY,))
        assert call.via(PIPELINE).callers == (GATEWAY, PIPELINE)
        assert call.callers == (GATEWAY,)

    def test_a_call_forwarded_outside_a_replica_is_unchanged(self):
        call = CallContext({}, "req-1", "anon", (GATEWAY,))
        assert call.via(None) is call

    def test_a_call_started_outside_a_replica_has_no_callers(self, monkeypatch):
        monkeypatch.setattr(callers, "_this", None)
        assert callers_from_here() == ()


def _deployment(infer):
    inst = _ModelDeployment.__new__(_ModelDeployment)
    inst.config = MagicMock()
    inst.config.name = "m"
    inst.infer = infer
    return inst


def _awaitable(value):
    async def wrapper():
        return value

    return wrapper()


class TestAModelCall:
    @pytest.mark.asyncio
    async def test_a_dead_caller_stops_a_single_result(self, pings):
        held = _Held()
        infer = MagicMock()
        infer.create_chat_completion = MagicMock(return_value=held.result())
        call = CallContext({}, "req-1", "anon", (GATEWAY, PIPELINE))

        items = asyncio.ensure_future(_collect(_deployment(infer).generate(MagicMock(), call)))
        await held.started.wait()
        pings.dead.add("pipeline-handle")

        assert await asyncio.wait_for(items, 2) == []
        assert held.stopped.is_set()

    @pytest.mark.asyncio
    async def test_a_dead_caller_stops_a_stream(self, pings):
        held = _Held()
        infer = MagicMock()
        infer.create_chat_completion = MagicMock(return_value=_awaitable(held.stream()))
        call = CallContext({}, "req-1", "anon", (GATEWAY,))

        items = asyncio.ensure_future(_collect(_deployment(infer).generate(MagicMock(), call)))
        await held.started.wait()
        pings.dead.add("gateway-handle")

        assert await asyncio.wait_for(items, 2) == ["first"]
        assert held.stopped.is_set()

    @pytest.mark.asyncio
    async def test_a_live_caller_leaves_the_call_alone(self, pings):
        async def answer():
            await asyncio.sleep(TICK * 5)
            return "done"

        infer = MagicMock()
        infer.create_chat_completion = MagicMock(return_value=answer())
        call = CallContext({}, "req-1", "anon", (GATEWAY,))

        assert await _collect(_deployment(infer).generate(MagicMock(), call)) == ["done"]


class TestAnMcpResponse:
    @pytest.mark.asyncio
    async def test_a_dead_caller_stops_the_response(self, pings, monkeypatch):
        held = _Held()
        monkeypatch.setattr(responses_deployment, "stream_mcp_response", lambda *args, **kwargs: held.stream())
        call = CallContext({}, "req-1", "anon", (GATEWAY,))
        request = ResponsesRequest(model="m", input="hi")

        with patch.object(responses_deployment.serve, "get_app_handle", return_value=MagicMock()):
            items = asyncio.ensure_future(
                _collect(responses_replica().respond(request, "gw.m-1", McpLoopContext(), call))
            )
            await held.started.wait()
            pings.dead.add("gateway-handle")
            assert await asyncio.wait_for(items, 2) == ["first"]
        assert held.stopped.is_set()

    @pytest.mark.asyncio
    async def test_the_app_forwards_the_call_as_a_caller_itself(self, pings, monkeypatch):
        forwarded: list[CallContext] = []

        async def respond(model, request, call, **kwargs):
            forwarded.append(call)
            yield "done"

        monkeypatch.setattr(responses_deployment, "stream_mcp_response", respond)
        monkeypatch.setattr(responses_deployment, "this_replica", lambda: PIPELINE)
        call = CallContext({}, "req-1", "anon", (GATEWAY,))

        with patch.object(responses_deployment.serve, "get_app_handle", return_value=MagicMock()):
            request = ResponsesRequest(model="m", input="hi")
            await _collect(responses_replica().respond(request, "gw.m-1", McpLoopContext(), call))
        assert forwarded[0].callers == (GATEWAY, PIPELINE)


REF = ClientServerRef("home", ClientTarget("https://ha.example/mcp"))


class TestAnMcpListingOrCall:
    @pytest.mark.asyncio
    async def test_a_dead_caller_stops_a_listing(self, pings, monkeypatch):
        held = _Held()
        monkeypatch.setattr(responses_deployment, "list_offered", lambda *args: held.result())
        listing = asyncio.ensure_future(responses_replica().list_tools(REF, callers=(GATEWAY, PIPELINE)))
        await held.started.wait()
        pings.dead.add("pipeline-handle")
        assert (await asyncio.wait_for(listing, 2)).outcome.error == "its caller replica pipeline-replica died"
        assert held.stopped.is_set()

    @pytest.mark.asyncio
    async def test_a_dead_caller_stops_a_tool_call(self, pings, monkeypatch):
        held = _Held()
        executor = MagicMock()
        executor.return_value.call_tool = lambda *args: held.result()
        monkeypatch.setattr(responses_deployment, "LocalExecutor", executor)
        outcome = asyncio.ensure_future(responses_replica().call_tool(REF, "roll", "{}", callers=(GATEWAY, PIPELINE)))
        await held.started.wait()
        pings.dead.add("gateway-handle")
        done = await asyncio.wait_for(outcome, 2)
        assert done.error == "its caller replica gateway-replica died"
        assert done.failure is not None and done.failure.kind == "tool_execution_error"
        assert held.stopped.is_set()


class TestARealtimeSession:
    @pytest.mark.asyncio
    async def test_a_dead_gateway_replica_ends_the_session_as_its_client_leaving(self, pings, monkeypatch):
        left = asyncio.Event()

        async def serve(channel, config, calls, mcp, vad, classifiers) -> None:
            await channel.receive()  # None once the client left
            left.set()

        monkeypatch.setattr(realtime_pipeline, "serve_session", serve)
        pipeline = RealtimePipeline(_CHAT, _Routes())  # type: ignore[arg-type]
        stream = pipeline.realtime(RealtimeOpening(key="k1", callers=(GATEWAY,)))
        assert await anext(stream) == RealtimeOpened()
        rest = asyncio.ensure_future(_collect(stream))

        pings.dead.add("gateway-handle")

        await asyncio.wait_for(left.wait(), 2)
        assert await asyncio.wait_for(rest, 2) == []
        assert await pipeline.realtime_event("k1", ["late"]) is False

    @pytest.mark.asyncio
    async def test_its_model_calls_come_through_the_gateway_and_the_pipeline(self, pings, monkeypatch):
        served: list = []

        async def serve(channel, config, calls, mcp, vad, classifiers) -> None:
            served.append(calls)

        monkeypatch.setattr(realtime_pipeline, "serve_session", serve)
        monkeypatch.setattr(realtime_pipeline, "callers_from_here", lambda: (PIPELINE,))
        pipeline = RealtimePipeline(_CHAT, _Routes())  # type: ignore[arg-type]
        await _collect(pipeline.realtime(RealtimeOpening(key="k1", callers=(GATEWAY,))))
        assert served[0]._callers == (GATEWAY, PIPELINE)

    @pytest.mark.asyncio
    async def test_its_mcp_calls_come_through_the_gateway_and_the_pipeline(self, pings, monkeypatch):
        served: list = []

        async def serve(channel, config, calls, mcp, vad, classifiers) -> None:
            served.append(mcp)

        monkeypatch.setattr(realtime_pipeline, "serve_session", serve)
        monkeypatch.setattr(realtime_pipeline, "callers_from_here", lambda: (PIPELINE,))
        pipeline = RealtimePipeline(_CHAT, _Routes())  # type: ignore[arg-type]
        await _collect(pipeline.realtime(RealtimeOpening(key="k1", callers=(GATEWAY,))))
        assert served[0]._callers == (GATEWAY, PIPELINE)


async def _collect(items) -> list:
    return [item async for item in items]
