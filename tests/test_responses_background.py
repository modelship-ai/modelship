"""Route-level tests for `background:true` on /v1/responses, the runs in an in-process Responses app. A run is
detached, so most tests call `_drain_background_tasks(api)` after triggering the
route before asserting on the stored snapshot."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from ray.exceptions import RayTaskError

from modelship.infer.callers import Caller
from modelship.openai.api import ModelshipAPI
from modelship.openai.mcp.context import McpOutcome
from modelship.openai.mcp.outcomes import ListOutcome
from modelship.openai.protocol import ResponsesRequest, create_error_response
from modelship.openai.protocol.responses.schemas import McpListToolsTool
from modelship.openai.responses import background, background_start, background_stream, stored_responses
from modelship.openai.responses.background_stream import EventBuffer, follow
from modelship.openai.state import responses as responses_state
from modelship.openai.utils import affinity
from modelship.state import MemoryStoreActor, StateStoreUnavailableError
from tests.conftest import (
    CancellableStream,
    InProcessResponse,
    InProcessResponsesApp,
    build_gateway,
    route_models,
    wire_responses_app,
)

_ModelshipAPI = ModelshipAPI.func_or_class
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


def _expire_heartbeat(api, response_id: str, identity: str = "unscoped") -> None:
    """Drops the run's heartbeat key, as its TTL does once the run stops writing it."""
    api._state_store.delete(f"responses-heartbeat/{identity}/{response_id}")


@pytest.fixture
def api():
    with (
        patch("modelship.openai.api.serve.get_replica_context") as mock_ctx,
        patch.dict(_ModelshipAPI.health.__globals__, {"configure_logging": lambda: None}),
    ):
        mock_ctx.return_value.app_name = "test-gateway"
        inst = build_gateway("test-gateway", store=_MemoryStore())
        return inst


def _raw_request():
    raw = MagicMock()
    raw.headers = {}
    return raw


def _stored(
    api, response_id="resp_1", identity="unscoped", status="completed", output=None, background=False, mcp=None
):
    response = {"id": response_id, "object": "response", "status": status, "output": [], "background": background}
    api._state_store.append(
        f"responses-log/{identity}/{response_id}", 1, {"response_id": response_id, "input": [], "output": output or []}
    )
    record = {"response": response, "log": response_id, "depth": 1}
    api._state_store.set(f"responses/{identity}/{response_id}", {**record, **({"mcp": mcp} if mcp else {})})


async def _stored_background(api, response_id="resp_1", identity="unscoped", status="in_progress", output=None):
    if status not in ("queued", "in_progress"):
        _stored(api, response_id, identity, status, output, background=True)
        return
    response = {"id": response_id, "object": "response", "status": status, "background": True, "output": []}
    api._state_store.set(f"responses/{identity}/{response_id}", {"response": response, "parent": None, "input": []})
    await responses_state.heartbeat(api._state_store, identity, response_id)


def _wire(api, side_effect):
    """Wire `handle.respond.options(...).remote(...)` to `side_effect`, its stream cancellable as a Serve one, and a
    ready Responses app to run it."""
    handle = MagicMock()
    if callable(side_effect):
        handle.respond.options.return_value.remote.side_effect = lambda *a, **k: CancellableStream(side_effect(*a, **k))
    else:
        handle.respond.options.return_value.remote.side_effect = side_effect
    route_models(api, {"m": handle})
    wire_responses_app(api, InProcessResponsesApp(handle, store=api._state_store))
    return handle


def _background_gen_factory(text="hello background!", status="completed"):
    """A fake `handle.respond` remote-call side effect: reads the injected
    `response_id` (positional arg 2) so the terminal event's id matches the placeholder's."""

    def _make_gen(*args, **kwargs):
        response_id = args[2] if len(args) > 2 else kwargs.get("response_id")

        async def gen():
            yield {"type": "response.created", "sequence_number": 0, "response": {"id": response_id}}
            yield {
                "type": f"response.{status}",
                "sequence_number": 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": status,
                    "background": True,
                    "output": [
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                    ],
                },
            }

        return gen()

    return _make_gen


def _completes_after_callback_factory(callback, text="hello background!"):
    """Like `_background_gen_factory`, but runs `callback()` between the `created`
    and `completed` events, racing it against the completion write."""

    def _make_gen(*args, **kwargs):
        response_id = args[2] if len(args) > 2 else kwargs.get("response_id")

        async def gen():
            yield {"type": "response.created", "sequence_number": 0, "response": {"id": response_id}}
            await callback(response_id)
            yield {
                "type": "response.completed",
                "sequence_number": 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "background": True,
                    "output": [
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                    ],
                },
            }

        return gen()

    return _make_gen


def _hanging_gen_factory(started: asyncio.Event, release: asyncio.Event):
    """A fake remote-call side effect that yields one event, signals `started`, then
    blocks on `release`, simulating a run still in flight."""

    def _make_gen(*args, **kwargs):
        response_id = args[2] if len(args) > 2 else kwargs.get("response_id")

        async def gen():
            yield {"type": "response.created", "sequence_number": 0, "response": {"id": response_id}}
            started.set()
            await release.wait()

        return gen()

    return _make_gen


async def _raises(exc: Exception):
    raise exc


async def _drain_background_tasks(api):
    await asyncio.gather(*api.routes.responses.handle().background_runs)


class TestBackgroundCreate:
    @pytest.mark.asyncio
    async def test_returns_queued_immediately(self, api):
        _wire(api, _background_gen_factory())
        request = ResponsesRequest(model="m", input="hi", background=True)

        result = await api.create_response(request, _raw_request())

        body = json.loads(bytes(result.body))
        assert body["status"] == "queued"
        assert body["id"].startswith("resp_")
        assert body["background"] is True
        assert "_mship" not in body

        # The drain task hasn't run yet (nothing has awaited it): an immediate GET
        # sees the same queued placeholder.
        get_result = await api.get_response(body["id"], _raw_request())
        assert json.loads(bytes(get_result.body))["status"] == "queued"

        await _drain_background_tasks(api)

    @pytest.mark.asyncio
    async def test_the_heartbeat_key_is_written_before_the_record(self, api):
        alive_at_write = []
        write_background = responses_state.write_background

        async def checked(store, identity, response_id, **fields):
            alive_at_write.append(await responses_state.is_alive(store, identity, response_id))
            await write_background(store, identity, response_id, **fields)

        _wire(api, _background_gen_factory())
        with patch.object(responses_state, "write_background", checked):
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())
        await _drain_background_tasks(api)

        assert alive_at_write == [True]

    @pytest.mark.asyncio
    async def test_a_heartbeat_key_that_cant_be_written_is_503_and_stores_no_record(self, api):
        _wire(api, _background_gen_factory())
        with (
            patch.object(responses_state, "heartbeat", AsyncMock(side_effect=StateStoreUnavailableError("down"))),
            pytest.raises(HTTPException) as exc,
        ):
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        assert exc.value.status_code == 503
        assert api._state_store.list("responses") == []

    @pytest.mark.asyncio
    async def test_drains_to_completed(self, api, request_outcomes):
        _wire(api, _background_gen_factory(text="hello background!"))
        request = ResponsesRequest(model="m", input="hi", background=True)

        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        assert request_outcomes() == [("m", "create_response", "ok", None)]

        await _drain_background_tasks(api)

        get_result = await api.get_response(response_id, _raw_request())
        body = json.loads(bytes(get_result.body))
        assert body["status"] == "completed"
        assert body["output"][0]["content"][0]["text"] == "hello background!"
        assert "_mship" not in body
        assert request_outcomes()[1:] == [("m", "background_response", "ok", None)]

    @pytest.mark.asyncio
    async def test_a_dispatch_failure_is_recorded_and_fails_the_response(self, api, request_outcomes):
        _wire(api, RuntimeError("no replica"))
        request = ResponsesRequest(model="m", input="hi", background=True)

        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        await _drain_background_tasks(api)

        get_result = await api.get_response(response_id, _raw_request())
        body = json.loads(bytes(get_result.body))
        assert body["status"] == "failed"
        assert body["error"]["code"] == "server_error"
        assert ("m", "background_response", "error", "unhandled") in request_outcomes()

    @pytest.mark.asyncio
    async def test_a_validation_error_is_recorded_and_stored_with_its_text(self, api, request_outcomes):
        async def rejects(*_args, **_kwargs):
            raise RayTaskError("respond", "Traceback", ValueError("bad input")).as_instanceof_cause()
            yield

        _wire(api, rejects)
        request = ResponsesRequest(model="m", input="hi", background=True)

        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        await _drain_background_tasks(api)

        get_result = await api.get_response(response_id, _raw_request())
        body = json.loads(bytes(get_result.body))
        assert body["error"] == {"code": "invalid_prompt", "message": "bad input"}
        assert request_outcomes()[1:] == [("m", "background_response", "error", "validation_error")]


def _mcp_loop(output: list, seen: dict):
    """Replaces the app's MCP loop with one that completes the response with *output*; *seen* gets its context and
    response id."""

    async def loop(_model, _request, _call, *, context, response_id, **_settings):
        seen.update(context=context, response_id=response_id)
        yield {"type": "response.created", "sequence_number": 0, "response": {"id": response_id}}
        yield McpOutcome(asked=None)
        yield {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": response_id,
                "object": "response",
                "status": "completed",
                "background": True,
                "output": output,
            },
        }

    return patch("modelship.infer.responses_deployment.stream_mcp_response", loop)


class TestMcpBackgroundWiring:
    """A background run with `mcp` tools goes through the Responses app's own MCP loop, and what it ends with is
    stored; the loop itself is covered by test_mcp_loop.py and test_mcp_approvals_e2e.py."""

    @pytest.mark.asyncio
    async def test_background_mcp_runs_the_loop_and_persists_its_output(self, api):
        handle = _wire(api, _background_gen_factory())
        asked = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "name": "roll",
            "arguments": "{}",
            "server_label": "dice",
        }
        seen: dict = {}
        request = ResponsesRequest(
            model="m",
            input="roll some dice",
            background=True,
            tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://x"}],
        )
        with _mcp_loop([asked], seen):
            result = await api.create_response(request, _raw_request())
            response_id = json.loads(bytes(result.body))["id"]
            await _drain_background_tasks(api)

        assert seen["response_id"] == response_id
        handle.respond.options.return_value.remote.assert_not_called()
        get_result = await api.get_response(response_id, _raw_request())
        body = json.loads(bytes(get_result.body))
        assert body["status"] == "completed"
        assert body["output"][0]["type"] == "mcp_approval_request"
        assert body["output"][0]["name"] == "roll"

    @pytest.mark.asyncio
    async def test_a_model_refusal_stores_a_failed_response_with_the_listing(self, api):
        handle = MagicMock()

        async def refuses(*_args, **_kwargs):
            yield create_error_response("bad effort")

        handle.respond.options.return_value.remote.return_value = CancellableStream(refuses())
        route_models(api, {"m": handle})
        wire_responses_app(api, InProcessResponsesApp(handle, store=api._state_store))

        async def fake_list(_self, _server):
            return ListOutcome(tools=[McpListToolsTool(name="roll", input_schema={"type": "object"})])

        request = ResponsesRequest(
            model="m",
            input="hi",
            background=True,
            tools=[{"type": "mcp", "server_label": "dice", "server_url": "https://dice/mcp"}],
        )
        with patch("modelship.openai.mcp.executor.LocalExecutor.list_tools", fake_list):
            result = await api.create_response(request, _raw_request())
            response_id = json.loads(bytes(result.body))["id"]
            await _drain_background_tasks(api)

        body = json.loads(bytes((await api.get_response(response_id, _raw_request())).body))
        assert body["status"] == "failed"
        assert body["error"] == {"code": "invalid_prompt", "message": "bad effort"}
        assert [o["type"] for o in body["output"]] == ["mcp_list_tools"]

    @pytest.mark.asyncio
    async def test_the_loop_context_comes_from_the_stored_chain(self, api):
        _wire(api, _background_gen_factory())
        seen: dict = {}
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
            background=True,
            tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://x"}],
        )

        with _mcp_loop([], seen):
            await api.create_response(request, _raw_request())
            await _drain_background_tasks(api)

        context = seen["context"]
        assert [(a.request["id"], a.approve) for a in context.approvals] == [("mcpr_1", True)]
        assert context.next_state().answered == ["mcpr_1"]

    @pytest.mark.asyncio
    async def test_503_before_anything_is_stored_while_the_app_isnt_ready(self, api):
        route_models(api, {"m": MagicMock()})
        api.routes.responses.update({"app": "gw.responses", "ready": False})
        request = ResponsesRequest(
            model="m",
            input="hi",
            background=True,
            tools=[{"type": "mcp", "server_label": "d", "server_url": "http://x"}],
        )

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())

        assert exc.value.status_code == 503
        assert api._state_store.list("responses") == []


class TestGuards:
    @pytest.mark.asyncio
    async def test_background_and_store_false_is_400_while_the_mcp_app_isnt_ready(self, api):
        route_models(api, {"m": MagicMock()})
        api.routes.responses.update({"app": "gw.responses", "ready": False})
        request = ResponsesRequest(
            model="m",
            input="hi",
            background=True,
            store=False,
            tools=[{"type": "mcp", "server_label": "d", "server_url": "http://x"}],
        )

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_background_and_store_false_is_400(self, api):
        _wire(api, _background_gen_factory())
        request = ResponsesRequest(model="m", input="hi", background=True, store=False)

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 400
        assert api.routes.responses.handle().background_runs == set()

    @pytest.mark.asyncio
    async def test_previous_response_id_in_progress_is_400(self, api):
        await _stored_background(api, "resp_running", status="in_progress")
        _wire(api, _background_gen_factory())
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_running")

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 400
        assert exc.value.err.error.param == "previous_response_id"

    @pytest.mark.asyncio
    async def test_previous_response_id_queued_is_400(self, api):
        await _stored_background(api, "resp_queued", status="queued")
        _wire(api, _background_gen_factory())
        request = ResponsesRequest(model="m", input="hi", previous_response_id="resp_queued")

        with pytest.raises(HTTPException) as exc:
            await api.create_response(request, _raw_request())
        assert exc.value.status_code == 400


class TestCancel:
    @pytest.mark.asyncio
    async def test_cancel_in_progress_marks_cancelled_and_survives_abnormal_end(self, api, request_outcomes):
        started = asyncio.Event()
        release = asyncio.Event()
        _wire(api, _hanging_gen_factory(started, release))

        request = ResponsesRequest(model="m", input="hi", background=True)
        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        await started.wait()

        cancel_result = await api.cancel_response(response_id, _raw_request())
        body = json.loads(bytes(cancel_result.body))
        assert body["status"] == "cancelled"
        assert body["completed_at"] is None

        # Let the "generation" end abnormally (no terminal event) — the drain task's
        # fallback-failure write must not regress an already-cancelled status.
        release.set()
        await _drain_background_tasks(api)

        get_result = await api.get_response(response_id, _raw_request())
        assert json.loads(bytes(get_result.body))["status"] == "cancelled"
        assert request_outcomes()[1:] == [("m", "background_response", "cancelled", None)]

    @pytest.mark.asyncio
    async def test_cancel_wins_race_against_a_genuine_completion(self, api):
        # A cancel that lands mid-flight must not be clobbered by the generation's
        # own later, unconditional completion write.
        async def _cancel_mid_stream(response_id):
            await api.cancel_response(response_id, _raw_request())

        _wire(api, _completes_after_callback_factory(_cancel_mid_stream))
        request = ResponsesRequest(model="m", input="hi", background=True)
        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]

        await _drain_background_tasks(api)

        get_result = await api.get_response(response_id, _raw_request())
        assert json.loads(bytes(get_result.body))["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_on_terminal_background_is_idempotent(self, api):
        await _stored_background(api, "resp_done", status="completed")

        result = await api.cancel_response("resp_done", _raw_request())

        assert json.loads(bytes(result.body))["status"] == "completed"

    @pytest.mark.asyncio
    async def test_cancel_on_non_background_response_is_400(self, api):
        _stored(api, "resp_chat", status="completed")

        with pytest.raises(HTTPException) as exc:
            await api.cancel_response("resp_chat", _raw_request())
        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_cancel_unknown_is_404(self, api):
        with pytest.raises(HTTPException) as exc:
            await api.cancel_response("resp_nope", _raw_request())
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_cancel_store_outage_writing_cancelled_snapshot_is_503(self, api):
        # A store outage writing the cancelled snapshot must surface as 503, not a
        # raw StateStoreUnavailableError.
        await _stored_background(api, "resp_1", status="in_progress")

        with (
            patch.object(
                api._state_store, "append_and_set_async", AsyncMock(side_effect=StateStoreUnavailableError("down"))
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await api.cancel_response("resp_1", _raw_request())
        assert exc.value.status_code == 503


class TestStartInTheResponsesApp:
    """The gateway hands a background run to the Responses app and answers what the app returns."""

    @pytest.mark.asyncio
    async def test_a_run_without_mcp_is_503_and_not_stored_while_the_app_isnt_ready(self, api, request_outcomes):
        _wire(api, _background_gen_factory())
        api.routes.responses.update({"app": "gw.responses", "ready": False})

        with pytest.raises(HTTPException) as exc:
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        assert exc.value.status_code == 503
        assert api._state_store.list("responses") == []
        assert request_outcomes() == [("m", "create_response", "error", "responses_not_ready")]

    @pytest.mark.asyncio
    async def test_an_app_that_doesnt_answer_in_time_is_503_and_its_call_cancelled(
        self, api, monkeypatch, request_outcomes
    ):
        monkeypatch.setattr(background_start, "START_TIMEOUT_S", 0.01)
        response = InProcessResponse(asyncio.sleep(60))
        app = MagicMock()
        app.start_background.remote.return_value = response
        _wire(api, _background_gen_factory())
        wire_responses_app(api, app)

        with pytest.raises(HTTPException) as exc:
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        assert exc.value.status_code == 503
        assert response._task.cancelled()
        assert request_outcomes() == [("m", "create_response", "error", "responses_not_ready")]

    @pytest.mark.asyncio
    async def test_a_start_that_fails_leaves_no_record(self, api, request_outcomes):
        _wire(api, _background_gen_factory())
        app = MagicMock()
        app.start_background.remote.side_effect = lambda *_: InProcessResponse(_raises(RuntimeError("replica died")))
        wire_responses_app(api, app)

        with pytest.raises(RuntimeError):
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        assert api._state_store.list("responses") == []
        assert request_outcomes() == [("m", "create_response", "error", "unhandled")]

    @pytest.mark.asyncio
    async def test_a_run_started_after_the_gateway_gave_up_stops_and_leaves_no_record(self, api, monkeypatch):
        monkeypatch.setattr(background_start, "START_TIMEOUT_S", 0.01)
        monkeypatch.setattr(responses_state, "HEARTBEAT_INTERVAL_S", 0.01)
        _wire(api, _hanging_gen_factory(asyncio.Event(), asyncio.Event()))
        app = api.routes.responses.handle()
        calls = []
        hangs = SimpleNamespace(remote=lambda *args: calls.append(args) or InProcessResponse(asyncio.sleep(60)))
        monkeypatch.setattr(app, "start_background", hangs)
        with pytest.raises(HTTPException):
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        await app.replica.start_background(*calls[0])
        await asyncio.wait_for(_drain_background_tasks(api), 2)
        assert api._state_store.list("responses") == []

    @pytest.mark.asyncio
    async def test_a_run_whose_start_was_answered_too_late_stops(self, api, monkeypatch):
        monkeypatch.setattr(background_start, "START_TIMEOUT_S", 0.05)
        monkeypatch.setattr(responses_state, "HEARTBEAT_INTERVAL_S", 0.01)
        started = asyncio.Event()
        _wire(api, _hanging_gen_factory(started, asyncio.Event()))
        app = api.routes.responses.handle()
        start = app.replica.start_background

        async def answers_late(*args):
            # detached from the starter's cancel, as a start that ended just before it
            answer = await asyncio.shield(asyncio.ensure_future(start(*args)))
            await asyncio.sleep(60)
            return answer

        app.replica.start_background = answers_late
        with pytest.raises(HTTPException) as exc:
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())

        assert exc.value.status_code == 503
        assert started.is_set()
        await asyncio.wait_for(_drain_background_tasks(api), 2)
        assert api._state_store.list("responses") == []

    @pytest.mark.asyncio
    async def test_the_model_call_keeps_the_conversations_key_and_drops_the_gateway_as_a_caller(self, api):
        gateway, app = Caller("gateway-replica", None), Caller("app-replica", None)  # type: ignore[arg-type]
        handle = _wire(api, _background_gen_factory())
        with (
            patch("modelship.openai.api.callers_from_here", return_value=(gateway,)),
            patch("modelship.infer.responses_deployment.callers_from_here", return_value=(app,)),
        ):
            await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())
            await _drain_background_tasks(api)

        key = affinity.responses_key(ResponsesRequest(model="m", input="hi"), "unscoped")
        handle.respond.options.assert_called_once_with(stream=True, session_id=key)
        assert handle.respond.options.return_value.remote.call_args.args[1].callers == (app,)


class TestReplicaShutdown:
    @pytest.mark.asyncio
    async def test_a_stopping_replica_waits_for_its_background_runs(self, api):
        started = asyncio.Event()
        release = asyncio.Event()

        async def hold(_response_id):
            started.set()
            await release.wait()

        _wire(api, _completes_after_callback_factory(hold))
        result = await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        await started.wait()

        with patch("modelship.infer.responses_deployment.report_stopping"):
            stopping = asyncio.create_task(api.routes.responses.handle().replica.__del__())
            await asyncio.sleep(0)
        _, pending = await asyncio.wait({stopping}, timeout=0.1)
        assert stopping in pending

        release.set()
        await stopping
        get_result = await api.get_response(response_id, _raw_request())
        assert json.loads(bytes(get_result.body))["status"] == "completed"


class TestDeleteImpliesCancel:
    @pytest.mark.asyncio
    async def test_delete_in_flight_signals_cancel_and_removes_snapshot(self, api):
        started = asyncio.Event()
        release = asyncio.Event()
        _wire(api, _hanging_gen_factory(started, release))

        request = ResponsesRequest(model="m", input="hi", background=True)
        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]
        await started.wait()

        delete_result = await api.delete_response(response_id, _raw_request())
        assert json.loads(bytes(delete_result.body))["deleted"] is True
        assert api._state_store.get(f"responses/unscoped/{response_id}") is None

        # The drain task finishes only after the delete; it must not resurrect what
        # was just removed.
        release.set()
        await _drain_background_tasks(api)

        assert api._state_store.get(f"responses/unscoped/{response_id}") is None

    @pytest.mark.asyncio
    async def test_delete_wins_race_against_a_genuine_completion(self, api):
        # A delete that lands mid-flight must not be resurrected by that generation's
        # own later, unconditional-looking completion write.
        async def _delete_mid_stream(response_id):
            await api.delete_response(response_id, _raw_request())

        _wire(api, _completes_after_callback_factory(_delete_mid_stream))
        request = ResponsesRequest(model="m", input="hi", background=True)
        result = await api.create_response(request, _raw_request())
        response_id = json.loads(bytes(result.body))["id"]

        await _drain_background_tasks(api)

        assert api._state_store.get(f"responses/unscoped/{response_id}") is None


class TestARunStopsOnItsRecord:
    """A background run stops by itself once its record says it was cancelled or is gone, whichever gateway replica
    changed it: its heartbeat reads the record, and closing the model's stream cancels the call behind it."""

    @pytest.fixture(autouse=True)
    def _fast_heartbeat(self, monkeypatch):
        monkeypatch.setattr(responses_state, "HEARTBEAT_INTERVAL_S", 0.01)

    @staticmethod
    async def _running(api) -> tuple[str, list[CancellableStream]]:
        started, streams = asyncio.Event(), []
        make = _hanging_gen_factory(started, asyncio.Event())  # never released: only a cancel ends it

        def remote(*args, **kwargs):
            streams.append(CancellableStream(make(*args, **kwargs)))
            return streams[-1]

        _wire(api, make).respond.options.return_value.remote.side_effect = remote
        result = await api.create_response(ResponsesRequest(model="m", input="hi", background=True), _raw_request())
        await started.wait()
        return json.loads(bytes(result.body))["id"], streams

    @pytest.mark.asyncio
    async def test_a_cancelled_run_stops_its_model_call(self, api):
        response_id, streams = await self._running(api)

        await api.cancel_response(response_id, _raw_request())
        await asyncio.wait_for(_drain_background_tasks(api), 2)

        assert streams[0].cancelled
        get_result = await api.get_response(response_id, _raw_request())
        assert json.loads(bytes(get_result.body))["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_a_deleted_run_stops_its_model_call(self, api):
        response_id, streams = await self._running(api)

        await api.delete_response(response_id, _raw_request())
        await asyncio.wait_for(_drain_background_tasks(api), 2)

        assert streams[0].cancelled
        assert api._state_store.get(f"responses/unscoped/{response_id}") is None

    @pytest.mark.asyncio
    async def test_a_record_that_cant_be_read_keeps_the_run_going(self, api, monkeypatch):
        _, streams = await self._running(api)
        cancelled = AsyncMock(side_effect=StateStoreUnavailableError("down"))
        monkeypatch.setattr(background, "_cancelled", cancelled)

        await asyncio.sleep(0.05)
        assert cancelled.await_count > 1
        assert not streams[0].cancelled

        cancelled.side_effect, cancelled.return_value = None, True
        await asyncio.wait_for(_drain_background_tasks(api), 2)
        assert streams[0].cancelled


class TestOrphanDetection:
    @pytest.fixture(autouse=True)
    def _no_recheck_wait(self, monkeypatch):
        monkeypatch.setattr(stored_responses, "_RECHECK_AFTER_S", 0)

    def test_the_recheck_waits_for_two_of_the_runs_writes(self, monkeypatch):
        monkeypatch.undo()
        assert stored_responses._RECHECK_AFTER_S == 2 * responses_state.HEARTBEAT_INTERVAL_S == 10.0

    @pytest.mark.asyncio
    async def test_a_key_the_run_writes_again_before_the_recheck_leaves_it_going(self, api, monkeypatch):
        # The key expired while the store was unreachable, and the store is back before the run's next write.
        monkeypatch.setattr(stored_responses, "_RECHECK_AFTER_S", 0.2)
        await _stored_background(api, "resp_back", status="in_progress")
        _expire_heartbeat(api, "resp_back")

        reading = asyncio.create_task(api.get_response("resp_back", _raw_request()))
        await asyncio.sleep(0.05)
        assert not reading.done()
        await responses_state.heartbeat(api._state_store, "unscoped", "resp_back")

        assert json.loads(bytes((await reading).body))["status"] == "in_progress"
        record = await responses_state.read_async(api._state_store, "unscoped", "resp_back")
        assert record["response"]["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_stale_heartbeat_reports_failed_on_get(self, api):
        await _stored_background(api, "resp_stale", status="in_progress")
        _expire_heartbeat(api, "resp_stale")

        result = await api.get_response("resp_stale", _raw_request())

        body = json.loads(bytes(result.body))
        assert body["status"] == "failed"
        assert "_mship" not in body

    @pytest.mark.asyncio
    async def test_a_follower_marks_a_run_with_no_heartbeat_failed(self, api):
        await _stored_background(api, "resp_stale", status="in_progress")
        _expire_heartbeat(api, "resp_stale")

        events = [event async for event in follow(api._state_store, "unscoped", "resp_stale")]

        assert events[-1]["type"] == "response.failed"
        record = await responses_state.read_async(api._state_store, "unscoped", "resp_stale")
        assert record["response"]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_a_follower_leaves_a_run_with_a_heartbeat_going(self, api, monkeypatch):
        monkeypatch.setattr(background_stream, "_POLL_INTERVAL_S", 0.01)
        await _stored_background(api, "resp_fresh", status="in_progress")
        tail = follow(api._state_store, "unscoped", "resp_fresh")

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(tail), 0.1)

        record = await responses_state.read_async(api._state_store, "unscoped", "resp_fresh")
        assert record["response"]["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_fresh_heartbeat_stays_in_progress(self, api):
        await _stored_background(api, "resp_fresh", status="in_progress")

        result = await api.get_response("resp_fresh", _raw_request())

        assert json.loads(bytes(result.body))["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_store_outage_writing_failed_snapshot_is_503(self, api):
        # A store outage in reconcile_staleness's snapshot write must surface as
        # the documented 503, not a raw StateStoreUnavailableError.
        await _stored_background(api, "resp_stale", status="in_progress")
        _expire_heartbeat(api, "resp_stale")

        with (
            patch.object(
                api._state_store, "append_and_set_async", AsyncMock(side_effect=StateStoreUnavailableError("down"))
            ),
            pytest.raises(HTTPException) as exc,
        ):
            await api.get_response("resp_stale", _raw_request())
        assert exc.value.status_code == 503

    @pytest.mark.asyncio
    async def test_store_outage_on_post_write_readback_is_503(self, api):
        # reconcile_staleness's final read-back after a successful write must also
        # surface a store outage as 503.
        await _stored_background(api, "resp_stale", status="in_progress")
        _expire_heartbeat(api, "resp_stale")

        real_get_async = api._state_store.get_async
        calls = 0

        async def flaky_get_async(key):
            # 1st call: get_response's own load_record. 2nd and 3rd: the heartbeat key and its re-check. 4th:
            # write_terminal_if_not_terminal's internal pre-write read. 5th: the final read-back — fail there.
            nonlocal calls
            calls += 1
            if calls > 4:
                raise StateStoreUnavailableError("down")
            return await real_get_async(key)

        with (
            patch.object(api._state_store, "get_async", flaky_get_async),
            pytest.raises(HTTPException) as exc,
        ):
            await api.get_response("resp_stale", _raw_request())
        assert exc.value.status_code == 503


def _parse_sse(body: str) -> list[dict]:
    events = []
    for frame in body.split("\n\n"):
        lines = [line for line in frame.split("\n") if line]
        if not lines:
            continue
        data_line = next((line for line in lines if line.startswith("data: ")), None)
        if data_line is None:
            continue
        data = data_line[len("data: ") :]
        if data == "[DONE]":
            continue
        events.append(json.loads(data))
    return events


async def _consume_body(result) -> str:
    chunks = await asyncio.wait_for(_collect(result), timeout=5.0)
    return "".join(chunks)


async def _collect(result):
    return [chunk async for chunk in result.body_iterator]


class TestBackgroundStream:
    @pytest.mark.asyncio
    async def test_background_and_stream_streams_live_and_completes(self, api):
        # A real gap between events so the tailer's poll observes `response.created`
        # while buffered, rather than racing a drain task that finishes first.
        def _slow_gen_factory(*args, **kwargs):
            response_id = args[2] if len(args) > 2 else kwargs.get("response_id")

            async def gen():
                yield {"type": "response.created", "sequence_number": 0, "response": {"id": response_id}}
                await asyncio.sleep(0.4)
                yield {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": {
                        "id": response_id,
                        "object": "response",
                        "status": "completed",
                        "background": True,
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "hello background!"}],
                            }
                        ],
                    },
                }

            return gen()

        _wire(api, _slow_gen_factory)
        request = ResponsesRequest(model="m", input="hi", background=True, stream=True)

        result = await api.create_response(request, _raw_request())
        assert result.media_type == "text/event-stream"

        body = await _consume_body(result)
        events = _parse_sse(body)

        assert events[0]["type"] == "response.created"
        assert events[-1]["type"] == "response.completed"
        assert events[-1]["response"]["status"] == "completed"
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "hello background!"

        await _drain_background_tasks(api)

    @pytest.mark.asyncio
    async def test_get_stream_resumes_from_buffered_events(self, api):
        response_id = "resp_1"
        await _stored_background(api, response_id, status="completed")
        key = f"responses-stream/unscoped/{response_id}"
        await api._state_store.append_async(key, 1, {"type": "response.created", "sequence_number": 0, "response": {}})
        await api._state_store.append_async(
            key, 2, {"type": "response.output_text.delta", "sequence_number": 1, "delta": "hi"}
        )
        await api._state_store.append_async(
            key,
            3,
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": {"id": response_id, "object": "response", "status": "completed"},
            },
        )

        result = await api.get_response(response_id, _raw_request(), stream=True, starting_after=0)
        body = await _consume_body(result)
        events = _parse_sse(body)

        # starting_after=0 excludes the seq-0 event that was already seen before disconnect.
        assert [e["sequence_number"] for e in events] == [1, 2]
        assert events[-1]["type"] == "response.completed"

    @pytest.mark.asyncio
    async def test_a_buffered_failure_is_sent_after_its_error_event(self, api):
        await _stored_background(api, "resp_1", status="failed")
        key = "responses-stream/unscoped/resp_1"
        await api._state_store.append_async(key, 1, {"type": "response.created", "sequence_number": 0, "response": {}})
        failed = {
            "type": "response.failed",
            "sequence_number": 1,
            "response": {"status": "failed", "error": {"code": "server_error", "message": "no"}},
        }
        await api._state_store.append_async(key, 2, failed)

        body = await _consume_body(await api.get_response("resp_1", _raw_request(), stream=True))

        assert [(e["type"], e["sequence_number"]) for e in _parse_sse(body)] == [
            ("response.created", 0),
            ("error", 1),
            ("response.failed", 2),
        ]

    @pytest.mark.asyncio
    async def test_a_fresh_tail_of_a_failed_response_gets_the_error_event_though_its_buffer_is_gone(self, api):
        await _stored_background(api, "resp_1", status="failed")

        body = await _consume_body(await api.get_response("resp_1", _raw_request(), stream=True))

        assert [(e["type"], e["sequence_number"]) for e in _parse_sse(body)] == [
            ("response.created", 0),
            ("error", 1),
            ("response.failed", 2),
        ]

    @pytest.mark.asyncio
    async def test_a_tail_that_read_some_events_before_the_buffer_went_still_gets_the_error_event(self, api):
        await _stored_background(api, "resp_1", status="failed")
        key = "responses-stream/unscoped/resp_1"
        await api._state_store.append_async(key, 1, {"type": "response.created", "sequence_number": 0, "response": {}})
        tail = follow(api._state_store, "unscoped", "resp_1")

        first = await anext(tail)
        await api._state_store.delete_async(key)  # the run ended and its buffer was discarded
        rest = [event async for event in tail]

        assert [(e["type"], e["sequence_number"]) for e in [first, *rest]] == [
            ("response.created", 0),
            ("error", 1),
            ("response.failed", 2),
        ]

    @pytest.mark.asyncio
    async def test_a_resume_after_the_error_event_is_sent_the_failure_once_more_without_another(self, api):
        # The buffer is gone once the terminal passed, so the failure is re-sent from the stored response; the client
        # that resumes after its error event (sequence 1) must not be sent a second one.
        await _stored_background(api, "resp_1", status="failed")

        body = await _consume_body(await api.get_response("resp_1", _raw_request(), stream=True, starting_after=1))

        assert [(e["type"], e["sequence_number"]) for e in _parse_sse(body)] == [("response.failed", 2)]

    @pytest.mark.asyncio
    async def test_get_stream_on_terminal_response_synthesizes_terminal_event(self, api):
        # A fresh stream (no starting_after) always gets a response.created first,
        # even when nothing was ever buffered for it.
        await _stored_background(api, "resp_done", status="completed")

        result = await api.get_response("resp_done", _raw_request(), stream=True)
        body = await _consume_body(result)
        events = _parse_sse(body)

        assert [e["type"] for e in events] == ["response.created", "response.completed"]
        assert events[-1]["response"]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_synthesized_created_for_fresh_tail_has_in_progress_envelope(self, api):
        # The synthesized response.created for a fresh tail must carry
        # status=in_progress, output=[] — not the terminal response's fields.
        response = {
            "id": "resp_done",
            "object": "response",
            "status": "completed",
            "background": True,
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
        api._state_store.append(
            "responses-log/unscoped/resp_done",
            1,
            {"response_id": "resp_done", "input": [], "output": response["output"]},
        )
        api._state_store.set(
            "responses/unscoped/resp_done", {"response": {**response, "output": []}, "log": "resp_done", "depth": 1}
        )

        result = await api.get_response("resp_done", _raw_request(), stream=True)
        body = await _consume_body(result)
        events = _parse_sse(body)

        assert [e["type"] for e in events] == ["response.created", "response.completed"]
        created = events[0]["response"]
        assert created["status"] == "in_progress"
        assert created["output"] == []
        assert created["usage"] is None
        # The terminal event, in contrast, must still carry the real final state.
        assert events[1]["response"]["status"] == "completed"
        assert events[1]["response"]["output"] == response["output"]

    @pytest.mark.asyncio
    async def test_get_stream_resume_from_a_real_cursor_skips_the_synthesized_created(self, api):
        # A genuine resume (a real starting_after, meaning the client already saw
        # response.created on its original connection) must not get a second one.
        await _stored_background(api, "resp_done", status="completed")

        result = await api.get_response("resp_done", _raw_request(), stream=True, starting_after=0)
        body = await _consume_body(result)
        events = _parse_sse(body)

        assert [e["type"] for e in events] == ["response.completed"]

    @pytest.mark.asyncio
    async def test_get_stream_ends_cleanly_on_buffer_read_outage(self, api):
        await _stored_background(api, "resp_1", status="in_progress")
        with patch.object(
            api._state_store, "read_range_async", AsyncMock(side_effect=StateStoreUnavailableError("down"))
        ):
            result = await api.get_response("resp_1", _raw_request(), stream=True)
            body = await _consume_body(result)

        # Ends the stream quietly rather than raising mid-response (headers already sent).
        assert _parse_sse(body) == []


class TestStreamBufferOrdering:
    @pytest.mark.asyncio
    async def test_events_queued_during_a_write_go_together_in_the_next_in_order(self):
        writes = []

        async def fake_append(store, identity, response_id, events):
            await asyncio.sleep(0.05 if not writes else 0)
            writes.append([event["sequence_number"] for event in events])

        with (
            patch("modelship.openai.responses.background_stream.responses_state.append_stream_events", fake_append),
            patch("modelship.openai.responses.background_stream.responses_state.discard_stream_buffer", AsyncMock()),
        ):
            buf = EventBuffer(MagicMock(), "u1", "resp_1")
            buf.append({"sequence_number": 0})
            await asyncio.sleep(0)
            for n in (1, 2, 3):
                buf.append({"sequence_number": n})
            await buf.flush_and_discard()

        assert writes == [[0], [1, 2, 3]]

    @pytest.mark.asyncio
    async def test_flush_and_discard_waits_for_the_pending_append_first(self):
        order = []

        async def fake_append(store, identity, response_id, events):
            await asyncio.sleep(0.05)
            order.append("append")

        async def fake_discard(store, identity, response_id):
            order.append("discard")

        with (
            patch("modelship.openai.responses.background_stream.responses_state.append_stream_events", fake_append),
            patch("modelship.openai.responses.background_stream.responses_state.discard_stream_buffer", fake_discard),
        ):
            buf = EventBuffer(MagicMock(), "u1", "resp_1")
            buf.append({"sequence_number": 0})
            await buf.flush_and_discard()

        assert order == ["append", "discard"]

    @pytest.mark.asyncio
    async def test_a_failed_write_does_not_stop_the_next(self):
        writes = []

        async def fake_append(store, identity, response_id, events):
            writes.append([event["sequence_number"] for event in events])
            if len(writes) == 1:
                await asyncio.sleep(0)
                raise StateStoreUnavailableError("down")

        with (
            patch("modelship.openai.responses.background_stream.responses_state.append_stream_events", fake_append),
            patch("modelship.openai.responses.background_stream.responses_state.discard_stream_buffer", AsyncMock()),
        ):
            buf = EventBuffer(MagicMock(), "u1", "resp_1")
            buf.append({"sequence_number": 0})
            await asyncio.sleep(0)
            buf.append({"sequence_number": 1})
            await buf.flush_and_discard()

        assert writes == [[0], [1]]
