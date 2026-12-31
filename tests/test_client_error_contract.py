import re
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.routing import APIRoute, APIWebSocketRoute, iter_route_contexts
from fastapi.testclient import TestClient
from ray.exceptions import ActorUnavailableError, RayTaskError

from modelship.infer.model_deployment import ModelDeployment
from modelship.openai.api import ModelshipAPI
from modelship.openai.app import app, max_body_bytes
from modelship.openai.protocol import ResponseObject, SpeechAudio, create_error_response, encode_error_sse
from modelship.state import MemoryStoreActor
from tests.conftest import CancellableStream, InProcessResponsesApp, build_gateway, route_models, wire_responses_app

MARKER = "secret-internal-detail-7f3a"
REQUEST_ID = re.compile(r"request id: [0-9a-f]+\)")

_ModelDeployment = ModelDeployment.func_or_class
_ModelshipAPI = ModelshipAPI.func_or_class
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class

_CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
_AUDIO = {"data": {"model": "m"}, "files": {"file": ("a.wav", b"RIFF", "audio/wav")}}
_IMAGE = {"image": ("a.png", b"PNG", "image/png")}
MODEL_ROUTES = {
    ("POST", "/v1/chat/completions"): {"json": _CHAT},
    ("POST", "/v1/responses"): {"json": {"model": "m", "input": "hi"}},
    ("POST", "/v1/responses/compact"): {"json": {"model": "m", "input": "hi"}},
    ("POST", "/v1/embeddings"): {"json": {"model": "m", "input": "hi"}},
    ("POST", "/v1/audio/transcriptions"): _AUDIO,
    ("POST", "/v1/audio/translations"): _AUDIO,
    ("POST", "/v1/audio/speech"): {"json": {"model": "m", "input": "hi", "voice": "alloy"}},
    ("POST", "/v1/images/generations"): {"json": {"model": "m", "prompt": "a cat"}},
    ("POST", "/v1/images/edits"): {"data": {"model": "m", "prompt": "a cat"}, "files": _IMAGE},
    ("POST", "/v1/images/variations"): {"data": {"model": "m"}, "files": _IMAGE},
}
OTHER_ROUTES = {
    ("GET", "/health"),
    ("GET", "/readyz"),
    ("GET", "/v1/models"),
    ("GET", "/v1/models/{model}"),
    ("GET", "/v1/responses/{response_id}"),
    ("POST", "/v1/responses/{response_id}/cancel"),
    ("DELETE", "/v1/responses/{response_id}"),
    ("GET", "/v1/responses/{response_id}/input_items"),
}
_ROUTE_IDS = [path for _, path in MODEL_ROUTES]


class _FakeInfer:
    result = None

    def __getattr__(self, name):
        async def create(*_args, **_kwargs):
            return self.result()

        return create


class _FakeHandle:
    app_name = "m-a1b2c"

    def __init__(self, deployment):
        self._deployment = deployment
        self.crash: Exception | None = None

    def __getattr__(self, name):
        return _FakeMethod(self, getattr(self._deployment, name))


class _FakeMethod:
    def __init__(self, handle, method):
        self._handle, self._method = handle, method

    def options(self, **_):
        return self

    def remote(self, *args):
        return CancellableStream(_relay(self._handle.crash, self._method(*args)))


async def _relay(crash, items):
    if crash is not None:
        raise crash
    try:
        async for item in items:
            yield item
    except Exception as exc:
        raise RayTaskError("method", f"Traceback: {exc!r}", exc).as_instanceof_cause() from exc


@pytest.fixture
def gateway():
    infer = _FakeInfer()
    deployment = _ModelDeployment.__new__(_ModelDeployment)
    deployment.config = MagicMock()
    deployment.config.name = "m"
    deployment.infer = infer
    handle = _FakeHandle(deployment)
    with (
        patch("modelship.openai.api.serve.get_replica_context") as ctx,
        patch.dict(_ModelshipAPI.health.__globals__, {"configure_logging": lambda: None}),
    ):
        ctx.return_value.app_name = "test-gateway"
        api = build_gateway("test-gateway", store=_MemoryStore())
        route_models(api, {"m": handle}, expected=["m"])
        wire_responses_app(api, InProcessResponsesApp(handle, store=api._state_store))
        ctx.return_value.servable_object = api
        with TestClient(app) as client:
            yield SimpleNamespace(client=client, infer=infer, handle=handle, api=api)


def _error(resp) -> tuple:
    """A refusal's status and the four fields of its OpenAI error body, which holds nothing else."""
    body = resp.json()
    assert body.keys() == {"error"}, body
    error = body["error"]
    return resp.status_code, error["message"], error["type"], error["param"], error["code"]


_MESSAGES = {"messages": [{"role": "user", "content": "hi"}]}


_RESPONSE = ResponseObject(id="resp_" + "a" * 32, model="m", created_at=1, status="completed", output=[])


class TestGatewayRefusalsHaveOpenAIsShape:
    @pytest.mark.parametrize(
        ("path", "body"),
        [
            ("/v1/chat/completions", _MESSAGES),
            ("/v1/responses", {"input": "hi"}),
            ("/v1/embeddings", {"input": "hi"}),
            ("/v1/responses/compact", {"input": "hi"}),
        ],
    )
    def test_an_unknown_model(self, gateway, path, body):
        message = "The model `nope` does not exist or you do not have access to it."
        assert _error(gateway.client.post(path, json={"model": "nope", **body})) == (
            404,
            message,
            "invalid_request_error",
            None,
            "model_not_found",
        )

    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            (
                {"response_format": "aac"},
                "Invalid value: 'aac'. Supported values are: 'mp3', 'opus', 'flac', 'wav' and 'pcm'.",
            ),
            (
                {"response_format": "mp3", "stream_format": "sse"},
                "Invalid value: 'mp3'. With 'stream_format' set to 'sse', the supported value is 'pcm'.",
            ),
        ],
        ids=["aac", "sse"],
    )
    def test_a_speech_format_it_cant_send(self, gateway, fields, message):
        resp = gateway.client.post("/v1/audio/speech", json={"model": "m", "input": "hi", **fields})
        assert _error(resp) == (400, message, "invalid_request_error", "response_format", "invalid_value")

    @pytest.mark.parametrize("fields", [{}, {"response_format": "pcm"}], ids=["unset", "pcm"])
    def test_an_sse_speech_in_pcm_is_taken(self, gateway, fields):
        gateway.infer.result = lambda: SpeechAudio(audio=b"\x00\x00", media_type="audio/pcm")
        body = {"model": "m", "input": "hi", "stream_format": "sse", **fields}
        resp = gateway.client.post("/v1/audio/speech", json=body)
        assert (resp.status_code, resp.headers["content-type"]) == (200, "audio/pcm")

    def test_an_unknown_model_card(self, gateway):
        expected = (404, "The model 'nope' does not exist", "invalid_request_error", "model", "model_not_found")
        assert _error(gateway.client.get("/v1/models/nope")) == expected

    def test_no_model(self, gateway):
        message = "Missing required parameter: 'model'."
        expected = (400, message, "invalid_request_error", "model", "missing_required_parameter")
        assert _error(gateway.client.post("/v1/responses", json={"input": "hi"})) == expected

    @pytest.mark.parametrize(
        ("method", "path", "sent", "param", "code"),
        [
            ("POST", "/v1/embeddings", {"json": {"model": "m", "input": 5}}, "input", "invalid_type"),
            ("POST", "/v1/embeddings", {"json": {"model": "m"}}, "input", "missing_required_parameter"),
            ("POST", "/v1/embeddings", {}, "body", "missing_required_parameter"),
            ("GET", "/v1/responses/r?starting_after=x", {}, "starting_after", "invalid_type"),
            ("POST", "/v1/images/variations", {"data": {"model": "m", "n": "x"}}, "n", "invalid_type"),
        ],
        ids=["json", "json-missing", "no-body", "query", "form"],
    )
    def test_an_invalid_field_is_named_wherever_the_request_holds_it(self, gateway, method, path, sent, param, code):
        status, _, _, *named = _error(gateway.client.request(method, path, **sent))
        assert (status, *named) == (400, param, code)

    def test_a_model_with_nothing_serving_yet(self, gateway):
        route_models(gateway.api, {}, expected=["m"])
        expected = (503, "model not ready", "api_error", None, None)
        assert _error(gateway.client.post("/v1/chat/completions", json={"model": "m", **_MESSAGES})) == expected

    def test_an_unknown_previous_response(self, gateway):
        body = {"model": "m", "input": "hi", "previous_response_id": "resp_nope"}
        assert _error(gateway.client.post("/v1/responses", json=body)) == (
            400,
            "Previous response with id 'resp_nope' not found.",
            "invalid_request_error",
            "previous_response_id",
            "previous_response_not_found",
        )

    @pytest.mark.parametrize("path", ["/v1/responses", "/v1/responses/compact"])
    def test_a_malformed_input_item_is_named_by_its_place_in_what_the_client_sent(self, gateway, path):
        gateway.infer.result = lambda: _RESPONSE
        first = gateway.client.post("/v1/responses", json={"model": "m", "input": "hi"}).json()
        body = {
            "model": "m",
            "input": [{"type": "function_call", "call_id": "c1"}],
            "previous_response_id": first["id"],
        }
        assert _error(gateway.client.post(path, json=body)) == (
            400,
            "Missing required parameter: 'input[0].name'.",
            "invalid_request_error",
            "input[0].name",
            "missing_required_parameter",
        )

    def test_a_malformed_input_item_refuses_a_background_response_at_once(self, gateway):
        body = {"model": "m", "input": [{"type": "smell"}], "background": True}
        status, _, _, param, code = _error(gateway.client.post("/v1/responses", json=body))
        assert (status, param, code) == (400, "input[0].type", "invalid_value")

    def test_an_empty_compaction(self, gateway):
        message = "Compaction requires either `input` items or a `previous_response_id`."
        expected = (400, message, "invalid_request_error", None, None)
        assert _error(gateway.client.post("/v1/responses/compact", json={"model": "m"})) == expected

    def test_an_unknown_path(self, gateway):
        expected = (404, "Not Found", "invalid_request_error", None, None)
        assert _error(gateway.client.post("/v1/nope")) == expected

    def test_a_wrong_method_keeps_the_allow_header(self, gateway):
        resp = gateway.client.get("/v1/embeddings")
        assert _error(resp) == (405, "Method Not Allowed", "invalid_request_error", None, None)
        assert resp.headers["allow"] == "POST"

    def test_a_body_too_large(self, gateway):
        resp = gateway.client.post("/v1/embeddings", content=b"", headers={"content-length": str(2**40)})
        message = f"Request body too large (limit: {max_body_bytes()} bytes)"
        assert _error(resp) == (413, message, "invalid_request_error", None, None)


def _reply(status):
    return lambda: create_error_response(MARKER, status_code=status)


def _raise(exc_type):
    def result():
        raise exc_type(MARKER)

    return result


def _stream(*items):
    async def gen():
        for item in items:
            yield item

    return gen


def _stream_then_raise(first):
    async def gen():
        yield first
        raise RuntimeError(MARKER)

    return gen


_CREATED = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {"id": "resp_1", "object": "response", "status": "in_progress", "output": []},
}


def _failed(**error):
    response = {"id": "resp_1", "object": "response", "status": "failed", "output": [], "error": error}
    return {"type": "response.failed", "sequence_number": 1, "response": response}


SERVER_FAILURES = {
    "5xx reply": _reply(502),
    "raises": _raise(RuntimeError),
    "raises TypeError": _raise(TypeError),
    "raises OverflowError": _raise(OverflowError),
}
CLIENT_FAILURES = {"4xx reply": _reply(400), "raises ValueError": _raise(ValueError)}
CHAT_STREAM_SERVER_FAILURES = {
    "error chunk": _stream("data: {}\n\n", encode_error_sse(create_error_response(MARKER, status_code=502))),
    "raises mid-stream": _stream_then_raise("data: {}\n\n"),
}
RESPONSES_STREAM_SERVER_FAILURES = {
    "failed without code": _stream(_CREATED, _failed(message=MARKER)),
    "failed with server_error": _stream(_CREATED, _failed(code="server_error", message=MARKER)),
    "raises mid-stream": _stream_then_raise(_CREATED),
}
BACKGROUND_SERVER_FAILURES = {
    "5xx reply": _reply(502),
    "raises": _raise(RuntimeError),
    "failed without code": _stream(_CREATED, _failed(message=MARKER)),
    "raises mid-stream": _stream_then_raise(_CREATED),
}


def _assert_hidden(text, caplog):
    assert MARKER not in text
    assert REQUEST_ID.search(text), text
    assert MARKER in caplog.text


def _background_record(client):
    started = client.post("/v1/responses", json={"model": "m", "input": "hi", "background": True})
    for _ in range(100):
        record = client.get(f"/v1/responses/{started.json()['id']}")
        if record.json()["status"] == "failed":
            return record
        time.sleep(0.05)
    raise AssertionError(record.text)


def _ws_frames(client):
    with client.websocket_connect("/v1/responses") as ws:
        ws.send_json({"type": "response.create", "model": "m", "input": "hi"})
        frames = []
        while not frames or frames[-1]["type"] not in ("error", "response.failed", "response.completed"):
            frames.append(ws.receive_json())
        return frames


def test_every_route_is_in_the_contract():
    routes = set()
    for context in iter_route_contexts(app.routes):
        if isinstance(context.original_route, APIRoute):
            routes |= {(method, context.path) for method in context.methods}
        elif isinstance(context.original_route, APIWebSocketRoute):
            routes.add(("WS", context.path))

    # /v1/realtime calls no model yet: its errors are the session's own
    assert routes == set(MODEL_ROUTES) | OTHER_ROUTES | {("WS", "/v1/responses"), ("WS", "/v1/realtime")}


@pytest.mark.parametrize("result", SERVER_FAILURES.values(), ids=SERVER_FAILURES.keys())
@pytest.mark.parametrize("route", MODEL_ROUTES, ids=_ROUTE_IDS)
def test_a_server_failure_reaches_the_client_without_its_text(gateway, route, result, caplog):
    gateway.infer.result = result

    resp = gateway.client.request(*route, **MODEL_ROUTES[route])

    assert resp.status_code >= 500
    assert resp.json()["error"]["type"] == "api_error"
    _assert_hidden(resp.text, caplog)


@pytest.mark.parametrize("route", MODEL_ROUTES, ids=_ROUTE_IDS)
def test_a_dead_model_reaches_the_client_without_its_text(gateway, route, caplog):
    gateway.handle.crash = ActorUnavailableError(MARKER, None)

    resp = gateway.client.request(*route, **MODEL_ROUTES[route])

    assert resp.status_code == 500
    _assert_hidden(resp.text, caplog)


@pytest.mark.parametrize("result", CLIENT_FAILURES.values(), ids=CLIENT_FAILURES.keys())
@pytest.mark.parametrize("route", MODEL_ROUTES, ids=_ROUTE_IDS)
def test_a_client_failure_keeps_its_text(gateway, route, result):
    gateway.infer.result = result

    resp = gateway.client.request(*route, **MODEL_ROUTES[route])

    assert resp.status_code == 400
    assert MARKER in resp.text


@pytest.mark.parametrize("result", CHAT_STREAM_SERVER_FAILURES.values(), ids=CHAT_STREAM_SERVER_FAILURES.keys())
def test_a_chat_stream_failure_reaches_the_client_without_its_text(gateway, result, caplog):
    gateway.infer.result = result

    resp = gateway.client.post("/v1/chat/completions", json={**_CHAT, "stream": True})

    _assert_hidden(resp.text, caplog)


def test_a_chat_stream_client_error_keeps_its_text(gateway):
    gateway.infer.result = _stream("data: {}\n\n", encode_error_sse(create_error_response(MARKER)))

    resp = gateway.client.post("/v1/chat/completions", json={**_CHAT, "stream": True})

    assert MARKER in resp.text


@pytest.mark.parametrize(
    "result", RESPONSES_STREAM_SERVER_FAILURES.values(), ids=RESPONSES_STREAM_SERVER_FAILURES.keys()
)
def test_a_responses_stream_failure_reaches_the_client_without_its_text(gateway, result, caplog):
    gateway.infer.result = result

    resp = gateway.client.post("/v1/responses", json={"model": "m", "input": "hi", "stream": True})

    _assert_hidden(resp.text, caplog)


def test_a_responses_stream_client_error_keeps_its_text(gateway):
    gateway.infer.result = _stream(_CREATED, _failed(code="invalid_prompt", message=MARKER))

    resp = gateway.client.post("/v1/responses", json={"model": "m", "input": "hi", "stream": True})

    assert MARKER in resp.text


@pytest.mark.parametrize(
    "result",
    [*SERVER_FAILURES.values(), *RESPONSES_STREAM_SERVER_FAILURES.values()],
    ids=[*SERVER_FAILURES.keys(), *RESPONSES_STREAM_SERVER_FAILURES.keys()],
)
def test_a_websocket_failure_reaches_the_client_without_its_text(gateway, result, caplog):
    gateway.infer.result = result

    frames = _ws_frames(gateway.client)

    _assert_hidden(str(frames), caplog)


def test_a_websocket_client_error_keeps_its_text(gateway):
    gateway.infer.result = _stream(_CREATED, _failed(code="invalid_prompt", message=MARKER))

    frames = _ws_frames(gateway.client)

    assert MARKER in str(frames)


@pytest.mark.parametrize("result", BACKGROUND_SERVER_FAILURES.values(), ids=BACKGROUND_SERVER_FAILURES.keys())
def test_a_background_failure_is_stored_without_its_text(gateway, result, caplog):
    gateway.infer.result = result

    record = _background_record(gateway.client)

    assert record.json()["error"]["code"] == "server_error"
    _assert_hidden(record.text, caplog)


def test_a_background_dispatch_failure_is_stored_without_its_text(gateway, caplog):
    with patch("modelship.openai.responses.targets.ModelTarget.events", side_effect=RuntimeError(MARKER)):
        record = _background_record(gateway.client)

    assert record.json()["error"]["code"] == "server_error"
    _assert_hidden(record.text, caplog)


@pytest.mark.parametrize("result", CLIENT_FAILURES.values(), ids=CLIENT_FAILURES.keys())
def test_a_background_client_failure_keeps_its_text(gateway, result):
    gateway.infer.result = result

    record = _background_record(gateway.client)

    assert record.json()["error"] == {"code": "invalid_prompt", "message": MARKER}


def test_an_mcp_server_failure_reaches_the_client_without_its_text(gateway, caplog):
    tool = {"type": "mcp", "server_label": "s", "server_url": "https://mcp.example.com/mcp"}
    with patch("modelship.openai.mcp.client._connect", side_effect=RuntimeError(MARKER)):
        resp = gateway.client.post("/v1/responses", json={"model": "m", "input": "hi", "tools": [tool]})

    assert resp.json()["error"]["code"] == "server_error"
    assert MARKER not in resp.text
    assert MARKER in caplog.text
