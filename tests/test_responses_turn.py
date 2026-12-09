"""`ResponsesTurn` (`modelship/openai/responses/turn.py`): the one path a `/v1/responses` request takes to its model
or the MCP app, `TurnTally`, and `CachedHistory`, the WebSocket's store:false turns over the store's."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from modelship.infer.infer_config import CallContext
from modelship.openai.mcp.approvals import McpState
from modelship.openai.protocol import ResponseObject, ResponsesRequest, create_error_response
from modelship.openai.responses.errors import ResponsesApiError
from modelship.openai.responses.history import CachedHistory
from modelship.openai.responses.turn import ResponsesTurn, TurnTally
from modelship.openai.state.responses import History
from tests.conftest import CancellableStream

CALL = CallContext({"x": "1"}, None, "req_1", "alice")
USER = {"type": "message", "role": "user", "content": "hi"}
ASKED = {"type": "mcp_approval_request", "id": "mcpr_1", "name": "roll", "arguments": "{}", "server_label": "dice"}
CREATED = {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_2"}}
COMPLETED = {"type": "response.completed", "sequence_number": 1, "response": {"id": "resp_2", "output": []}}


def _history(*parents: tuple[str, History]) -> MagicMock:
    history = MagicMock()
    by_id = dict(parents)
    history.parent = AsyncMock(side_effect=lambda response_id: by_id[response_id])
    return history


def _stored(items=(), *, in_store: bool = True, state: McpState | None = None) -> History:
    return History(
        items=list(items),
        position={"log": "resp_1", "depth": 1} if in_store else None,
        mcp_listings={},
        mcp=state if state is not None else McpState(),
    )


def _model(*items) -> tuple[MagicMock, CancellableStream]:
    async def gen():
        for item in items:
            yield item

    stream = CancellableStream(gen())
    model = MagicMock()
    model.respond.options.return_value.remote.return_value = stream
    return model, stream


class TestPrepare:
    @pytest.mark.asyncio
    async def test_a_request_without_a_parent_keeps_its_input(self):
        request = ResponsesRequest(model="m", input="hi")
        turn = await ResponsesTurn.prepare(request, _history(), set())
        assert (turn.input_items, turn.parent, turn.stored_input) == ([USER], None, [USER])
        assert request.input == "hi"

    @pytest.mark.asyncio
    async def test_a_continued_request_gets_its_parents_conversation_first(self):
        earlier = {"type": "message", "role": "user", "content": "before"}
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_1")
        turn = await ResponsesTurn.prepare(request, _history(("resp_1", _stored([earlier]))), set())
        assert request.input == [earlier, USER]
        assert turn.stored_input == [USER]

    @pytest.mark.asyncio
    async def test_a_parent_the_store_doesnt_hold_stores_the_whole_conversation(self):
        earlier = {"type": "message", "role": "user", "content": "before"}
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_1")
        turn = await ResponsesTurn.prepare(request, _history(("resp_1", _stored([earlier], in_store=False))), set())
        assert turn.stored_input == [earlier, USER]

    @pytest.mark.asyncio
    async def test_approvals_resolve_against_the_parents_state(self):
        answer = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}
        request = ResponsesRequest(model="m", input=[answer], previous_response_id="resp_1")
        parent = _stored([ASKED], state=McpState(pending=ASKED))
        turn = await ResponsesTurn.prepare(request, _history(("resp_1", parent)), {"dice"})
        assert [(a.request["id"], a.approve) for a in turn.context.approvals] == [("mcpr_1", True)]

    @pytest.mark.parametrize("tools", [[], [{"type": "mcp", "server_label": "dice", "server_url": "https://x"}]])
    @pytest.mark.asyncio
    async def test_an_approval_without_a_parent_is_refused_as_openai_refuses_it(self, tools):
        answer = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}
        request = ResponsesRequest(model="m", input=[ASKED, answer], tools=tools)
        with pytest.raises(ResponsesApiError) as exc:
            await ResponsesTurn.prepare(request, _history(), {"dice"})
        assert exc.value.status_code == 400
        assert exc.value.err.error.message == (
            "The following MCP approval requests have approval responses but weren't passed as input: mcpr_1"
        )


class TestEvents:
    @pytest.mark.asyncio
    async def test_the_model_gets_the_request_and_the_call(self):
        request = ResponsesRequest(model="m", input="hi")
        turn = await ResponsesTurn.prepare(request, _history(), set())
        model, _ = _model(CREATED, COMPLETED)

        assert [item async for item in turn.events(model, None, CALL, "resp_2")] == [CREATED, COMPLETED]
        model.respond.options.return_value.remote.assert_called_once_with(request, CALL, "resp_2")

    @pytest.mark.asyncio
    async def test_a_client_that_leaves_mid_stream_cancels_the_model_call(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi"), _history(), set())
        model, stream = _model(CREATED, COMPLETED)

        events = turn.events(model, None, CALL)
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

        events = turn.events(model, None, CALL)
        assert await anext(events) == end
        await events.aclose()
        assert not stream.cancelled

    @pytest.mark.asyncio
    async def test_an_mcp_request_goes_to_the_app(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi", stream=True), _history(), set())
        model, _ = _model()
        model.app_name = "gw.m-1"
        app, _ = _model(CREATED, COMPLETED)

        assert [item async for item in turn.events(model, app, CALL, "resp_2")] == [CREATED, COMPLETED]
        model.respond.options.assert_not_called()
        args = app.respond.options.return_value.remote.call_args.args
        # the relay gives a call without a registry the shared one
        assert (args[1], args[3].request_id, args[3].identity, args[4]) == ("gw.m-1", "req_1", "alice", "resp_2")


class TestAsParent:
    @pytest.mark.asyncio
    async def test_the_conversation_up_to_the_response_with_no_position(self):
        turn = await ResponsesTurn.prepare(ResponsesRequest(model="m", input="hi"), _history(), set())
        reply = {"type": "message", "role": "assistant", "content": []}

        parent = turn.as_parent({"id": "resp_2", "output": [reply]})

        assert (parent.items, parent.position, parent.mcp_listings) == ([USER, reply], None, {})
        assert parent.mcp == McpState()


class TestCachedHistory:
    @pytest.mark.asyncio
    async def test_a_cached_turn_comes_from_the_cache(self):
        cached, store = _stored([USER], in_store=False), _history()
        assert await CachedHistory({"resp_1": cached}, store).parent("resp_1") is cached
        store.parent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_any_other_comes_from_the_store(self):
        stored = _stored([USER])
        assert await CachedHistory({}, _history(("resp_1", stored))).parent("resp_1") is stored


class TestTurnTally:
    def test_a_finished_end_is_ok(self):
        tally = TurnTally()
        for item in (CREATED, COMPLETED):
            tally.observe(item)
        assert (tally.end, tally.response, tally.outcome(left=False)) == (
            "finished",
            COMPLETED["response"],
            ("ok", None),
        )

    def test_a_failed_end_is_a_stream_error(self):
        tally = TurnTally()
        tally.observe({"type": "response.failed", "response": {"id": "resp_2"}})
        assert (tally.end, tally.outcome(left=True)) == ("failed", ("error", "stream_error"))

    def test_a_refusal_is_an_inference_error(self):
        error = create_error_response("bad input", err_type="invalid_request_error")
        tally = TurnTally()
        tally.observe(error)
        assert (tally.error, tally.outcome(left=False)) == (error, ("error", "inference_error"))

    def test_a_client_that_left_without_an_error_cancelled(self):
        tally = TurnTally()
        tally.observe(CREATED)
        assert tally.outcome(left=True) == ("cancelled", None)
