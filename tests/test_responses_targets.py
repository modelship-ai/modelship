"""Where a `/v1/responses` turn runs (`modelship/openai/responses/targets.py`): its model or the Responses app, picked
from the gateway's routing table."""

from unittest.mock import MagicMock

import pytest

from modelship.deploy.routes import GatewayRoutes
from modelship.openai.gateway_call import GatewayError
from modelship.openai.mcp.context import McpOutcome
from modelship.openai.protocol import ResponseObject, ResponsesRequest, create_error_response
from modelship.openai.responses.background_start import BackgroundStarter, BackgroundTarget
from modelship.openai.responses.targets import McpLoopTarget, ModelTarget, ResponsesAppTarget, TurnTargets
from modelship.openai.responses.turn import ResponsesTurn
from tests.conftest import route_models, wire_responses_app
from tests.test_responses_turn import CALL, COMPLETED, CREATED, _history, _model

MCP_TOOL = {"type": "mcp", "server_label": "dice", "server_url": "https://dice/mcp"}


class TestTargetEvents:
    @pytest.mark.asyncio
    async def test_the_model_gets_the_request_and_the_call(self):
        request = ResponsesRequest(model="m", input="hi")
        turn = await ResponsesTurn.prepare(request, _history(), set())
        model, _ = _model(CREATED, COMPLETED)

        assert [item async for item in ModelTarget(model).events(turn, CALL, "resp_2")] == [CREATED, COMPLETED]
        model.respond.options.return_value.remote.assert_called_once_with(request, CALL, "resp_2")

    @pytest.mark.asyncio
    async def test_a_client_that_leaves_mid_stream_cancels_the_model_call(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi"), _history(), set())
        model, stream = _model(CREATED, COMPLETED)

        events = ModelTarget(model).events(turn, CALL)
        assert await anext(events) == CREATED
        await events.aclose()
        assert stream.cancelled

    @pytest.mark.parametrize(
        "end",
        [
            COMPLETED,
            ResponseObject.model_validate({"id": "resp_2", "created_at": 0, "model": "m", "status": "completed"}),
            create_error_response("bad input", err_type="invalid_request_error"),
        ],
        ids=["terminal event", "whole response", "refusal"],
    )
    @pytest.mark.asyncio
    async def test_a_client_with_the_responses_end_leaves_the_call_alone(self, end):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi"), _history(), set())
        model, stream = _model(end, {"type": "late"})

        events = ModelTarget(model).events(turn, CALL)
        assert await anext(events) == end
        await events.aclose()
        assert not stream.cancelled

    @pytest.mark.asyncio
    async def test_an_mcp_request_goes_to_the_app(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi", stream=True), _history(), set())
        model, _ = _model()
        model.app_name = "gw.m-1"
        app, _ = _model(CREATED, COMPLETED)

        assert [item async for item in ResponsesAppTarget(app, model).events(turn, CALL, "resp_2")] == [
            CREATED,
            COMPLETED,
        ]
        model.respond.options.assert_not_called()
        args = app.respond.options.return_value.remote.call_args.args
        assert (args[1], args[3], args[4]) == ("gw.m-1", CALL, "resp_2")

    @pytest.mark.asyncio
    async def test_the_apps_own_loop_leaves_its_outcome_on_the_turn(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi", stream=True), _history(), set())
        seen = []

        async def respond(*args):
            seen.append(args)
            yield CREATED
            yield McpOutcome(asked=None, servers={"dice": "f1"})
            yield COMPLETED

        events = [item async for item in McpLoopTarget(respond).events(turn, CALL, "resp_2")]
        assert events == [CREATED, COMPLETED]
        assert seen == [(turn.request, turn.context, CALL, "resp_2")]
        assert turn.context.servers == {"dice": "f1"}

    @pytest.mark.asyncio
    async def test_closing_the_apps_own_loop_early_closes_it_at_once(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi", stream=True), _history(), set())
        closed = []

        async def respond(*_args):
            try:
                yield CREATED
                yield COMPLETED
            finally:
                closed.append(True)

        events = McpLoopTarget(respond).events(turn, CALL)
        assert await anext(events) == CREATED
        await events.aclose()
        assert closed == [True]


def _targets(app=None, servers: dict[str, list[str]] | None = None) -> TurnTargets:
    routes = GatewayRoutes("gw", "replica-1")
    route_models(routes, {})
    gateway = MagicMock(routes=routes)
    if app is not None:
        wire_responses_app(gateway, app, servers=servers)
    return TurnTargets(routes)


class TestForRequest:
    def test_a_request_without_mcp_runs_on_its_model(self):
        model = MagicMock()
        target = _targets().for_request(ResponsesRequest(model="m", input="hi"), model)
        assert target == ModelTarget(model)

    def test_a_request_with_mcp_tools_runs_on_the_responses_app(self):
        model, app = MagicMock(), MagicMock()
        target = _targets(app).for_request(ResponsesRequest(model="m", input="hi", tools=[MCP_TOOL]), model)
        assert target == ResponsesAppTarget(app, model)

    def test_a_model_that_selects_configured_servers_runs_on_the_responses_app(self):
        model, app = MagicMock(), MagicMock()
        targets = _targets(app, servers={"m": ["dice"]})
        assert targets.for_request(ResponsesRequest(model="m", input="hi"), model) == ResponsesAppTarget(app, model)
        assert targets.mcp_labels(ResponsesRequest(model="m", input="hi")) == {"dice"}

    def test_mcp_tools_while_the_app_isnt_ready_are_503(self):
        targets = _targets()
        with pytest.raises(GatewayError) as exc:
            targets.for_request(ResponsesRequest(model="m", input="hi", tools=[MCP_TOOL]), MagicMock())
        assert (exc.value.status_code, exc.value.error_type) == (503, "responses_not_ready")


class TestForBackground:
    @pytest.mark.parametrize(
        ("tools", "servers", "mcp"),
        [([], None, False), ([MCP_TOOL], None, True), ([], {"m": ["dice"]}, True)],
        ids=["plain", "mcp tools", "configured servers"],
    )
    def test_every_run_goes_to_the_responses_app(self, tools, servers, mcp):
        model, app = MagicMock(app_name="gw.m-1"), MagicMock()
        request = ResponsesRequest(model="m", input="hi", background=True, tools=tools)
        starter = _targets(app, servers=servers).for_background(request, model)
        assert starter == BackgroundStarter(app, BackgroundTarget("gw.m-1", mcp=mcp))

    def test_a_run_while_the_app_isnt_ready_is_503(self):
        with pytest.raises(GatewayError) as exc:
            _targets().for_background(ResponsesRequest(model="m", input="hi", background=True), MagicMock())
        assert (exc.value.status_code, exc.value.error_type) == (503, "responses_not_ready")
