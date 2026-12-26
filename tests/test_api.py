"""Tests for ModelshipAPI model discovery and routing."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from modelship import metrics
from modelship.infer.pipelines.relay import RealtimeOpening
from modelship.metrics import RequestTracker
from modelship.openai.api import ModelshipAPI
from modelship.openai.app import build_app
from modelship.openai.gateway_call import model_handle, recorded
from modelship.openai.protocol import SpeechAudio
from modelship.openai.realtime_relay import ServePipelineSession
from modelship.openai.replies import reply, responses_failure_frames
from tests.conftest import build_gateway, route_models

# Access the underlying class, bypassing the @serve.deployment wrapper.
_ModelshipAPI = ModelshipAPI.func_or_class


@pytest.fixture
def api():
    """Creates a ModelshipAPI instance with mocked Ray Serve context and an empty routing table."""
    with (
        patch("modelship.openai.api.serve.get_replica_context") as mock_ctx,
        # Stubs configure_logging() so instantiating the gateway doesn't mutate the
        # global "modelship" logger and leak into other tests' caplog assertions.
        patch.dict(_ModelshipAPI.health.__globals__, {"configure_logging": lambda: None}),
    ):
        mock_ctx.return_value.app_name = "test-gateway"
        mock_ctx.return_value.replica_id.unique_id = "test-replica"
        inst = build_gateway("test-gateway")
        return inst


class TestRoutingStart:
    @pytest.mark.asyncio
    async def test_the_gateway_follows_its_routing_from_construction(self):
        from modelship.deploy.routes import GatewayRoutes

        with (
            patch("modelship.openai.api.serve.get_replica_context") as ctx,
            patch.dict(_ModelshipAPI.health.__globals__, {"configure_logging": lambda: None}),
            patch.object(GatewayRoutes, "start") as start,
        ):
            ctx.return_value.replica_id.unique_id = "r1"
            gateway = _ModelshipAPI.__new__(_ModelshipAPI)
            await _ModelshipAPI.__init__(gateway, "gw")
        start.assert_called_once_with()
        assert gateway.routes._replica_id == "r1"


class TestModelHandle:
    @pytest.mark.asyncio
    async def test_returns_the_models_handle(self, api):
        handle = MagicMock()
        route_models(api, {"qwen": handle})
        assert await model_handle(api.routes, "qwen", MagicMock()) is handle

    @pytest.mark.asyncio
    async def test_unknown_model_is_404(self, api, request_outcomes):
        route_models(api, {}, expected=["qwen"])
        tracker = RequestTracker("nonexistent", "create_chat_completion")
        with pytest.raises(HTTPException) as exc_info, recorded(tracker):
            await model_handle(api.routes, "nonexistent", tracker)
        assert exc_info.value.status_code == 404
        assert request_outcomes() == [("", "create_chat_completion", "error", "model_not_found")]

    @pytest.mark.asyncio
    async def test_no_model_is_400(self, api):
        with pytest.raises(HTTPException) as exc_info:
            await model_handle(api.routes, None, MagicMock())
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_an_expected_model_with_nothing_routed_is_503(self, api, request_outcomes):
        route_models(api, {}, expected=["qwen"])
        tracker = RequestTracker("qwen", "create_chat_completion")
        with pytest.raises(HTTPException) as exc_info, recorded(tracker):
            await model_handle(api.routes, "qwen", tracker)
        assert exc_info.value.status_code == 503
        assert request_outcomes() == [("qwen", "create_chat_completion", "error", "model_not_ready")]

    @pytest.mark.asyncio
    async def test_any_model_is_503_while_there_is_no_table(self, api, monkeypatch):
        monkeypatch.setattr(api.routes, "ready", AsyncMock(return_value=False))
        with pytest.raises(HTTPException) as exc_info:
            await model_handle(api.routes, "qwen", MagicMock())
        assert exc_info.value.status_code == 503


class TestModelList:
    @pytest.mark.asyncio
    async def test_the_models_are_listed_sorted(self, api):
        route_models(api, {"qwen": MagicMock(), "kokoro": MagicMock()})
        assert [card.id for card in (await api.list_models()).data] == ["kokoro", "qwen"]

    @pytest.mark.asyncio
    async def test_no_table_is_503(self, api, monkeypatch):
        monkeypatch.setattr(api.routes, "ready", AsyncMock(return_value=False))
        for call in (api.list_models(), api.model_info("qwen")):
            with pytest.raises(HTTPException) as exc_info:
                await call
            assert exc_info.value.status_code == 503


class TestReadyz:
    def test_ready_once_every_expected_model_is_served(self, api):
        route_models(api, {}, expected=["qwen"])
        body = api._readyz_body()
        assert (body["ready"], body["models_pending"], body["models_loaded"]) == (False, ["qwen"], [])
        route_models(api, {"qwen": MagicMock()}, expected=["qwen"], generation=2)
        body = api._readyz_body()
        assert (body["ready"], body["models_pending"], body["models_loaded"]) == (True, [], ["qwen"])


class TestImageEditRoutes:
    @pytest.mark.asyncio
    async def test_edit_reads_upload_before_ray_boundary(self, api):
        import io

        from fastapi import UploadFile

        from modelship.openai.protocol import ImageEditRequest

        handle = MagicMock()
        remote = handle.edit_image.options.return_value.remote
        route_models(api, {"sdxl": handle})

        request = ImageEditRequest(
            image=UploadFile(file=io.BytesIO(b"IMAGE_BYTES"), filename="i.png"),
            mask=UploadFile(file=io.BytesIO(b"MASK_BYTES"), filename="m.png"),
            prompt="add a hat",
            model="sdxl",
        )
        raw_request = MagicMock()
        raw_request.headers = {}

        reply_mock = AsyncMock(return_value="OK")
        with patch.dict(_ModelshipAPI.health.__globals__, {"reply": reply_mock}):
            result = await api.create_image_edit(request, raw_request)

        assert result == "OK"
        # The upload bytes must be read in the gateway, not handed to the actor as UploadFile.
        args, _ = remote.call_args
        image_data, mask_data, request_no_file = args[0], args[1], args[2]
        assert image_data == b"IMAGE_BYTES"
        assert mask_data == b"MASK_BYTES"
        # No UploadFile may cross the boundary: image/mask are dropped to None and the
        # bytes passed separately (image[] is exclude=True, so it never appears in the dump).
        dumped = request_no_file.model_dump()
        assert dumped.get("image") is None
        assert dumped.get("mask") is None
        assert "image[]" not in dumped and "image_array" not in dumped
        reply_mock.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_variation_reads_upload_and_omits_mask(self, api):
        import io

        from fastapi import UploadFile

        from modelship.openai.protocol import ImageVariationRequest

        handle = MagicMock()
        remote = handle.vary_image.options.return_value.remote
        route_models(api, {"sdxl": handle})

        request = ImageVariationRequest(
            image=UploadFile(file=io.BytesIO(b"IMAGE_BYTES"), filename="i.png"),
            model="sdxl",
        )
        raw_request = MagicMock()
        raw_request.headers = {}

        with patch.dict(_ModelshipAPI.health.__globals__, {"reply": AsyncMock(return_value="OK")}):
            await api.create_image_variation(request, raw_request)

        args, _ = remote.call_args
        assert args[0] == b"IMAGE_BYTES"


class TestImageFormDecomposition:
    """Exercises the request models through FastAPI's real multipart/form-data
    decomposition, where the `image[]` array field (used by Open WebUI) is picked up."""

    @staticmethod
    def _client():
        import io
        from typing import Annotated

        from fastapi import FastAPI, Form, Request
        from fastapi.testclient import TestClient

        from modelship.openai.protocol import ImageEditRequest, ImageVariationRequest

        app = FastAPI()

        @app.post("/v1/images/edits")
        async def edit(request: Annotated[ImageEditRequest, Form()], raw: Request):
            return {
                "image": request.image.filename if request.image else None,
                # The UploadFile must never survive into model_dump (it would
                # fail to serialize across the Ray process boundary).
                "image_keys_in_dump": [k for k in request.model_dump(exclude={"image", "mask"}) if "image" in k],
            }

        @app.post("/v1/images/variations")
        async def variation(request: Annotated[ImageVariationRequest, Form()], raw: Request):
            return {
                "image": request.image.filename if request.image else None,
                "image_keys_in_dump": [k for k in request.model_dump(exclude={"image"}) if "image" in k],
            }

        return TestClient(app), io

    def test_edit_accepts_bracketed_image_array_field(self):
        # Open WebUI (and OpenAI's gpt-image-1 form) send the upload as `image[]`.
        client, io = self._client()
        resp = client.post(
            "/v1/images/edits",
            data={"prompt": "add a sombrero", "model": "sdxl"},
            files={"image[]": ("goat.png", io.BytesIO(b"IMAGE_BYTES"), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["image"] == "goat.png"
        assert body["image_keys_in_dump"] == []

    def test_edit_accepts_singular_image_field(self):
        # The legacy DALL·E 2 singular `image` form must keep working.
        client, io = self._client()
        resp = client.post(
            "/v1/images/edits",
            data={"prompt": "add a sombrero", "model": "sdxl"},
            files={"image": ("goat.png", io.BytesIO(b"IMAGE_BYTES"), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["image"] == "goat.png"

    def test_edit_missing_image_is_422(self):
        client, _ = self._client()
        resp = client.post("/v1/images/edits", data={"prompt": "add a sombrero", "model": "sdxl"})
        assert resp.status_code == 422

    def test_variation_accepts_bracketed_image_array_field(self):
        client, io = self._client()
        resp = client.post(
            "/v1/images/variations",
            data={"model": "sdxl"},
            files={"image[]": ("goat.png", io.BytesIO(b"IMAGE_BYTES"), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["image"] == "goat.png"
        assert body["image_keys_in_dump"] == []


class TestHandleResponse:
    @pytest.mark.asyncio
    async def test_handle_json_response_directly(self, api):
        from fastapi.responses import JSONResponse

        async def mock_gen():
            yield JSONResponse(content={"data": "test"})

        result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))

        assert isinstance(result, JSONResponse)
        assert result.status_code == 200

    @pytest.mark.asyncio
    async def test_handle_embedding_response(self, api):
        from fastapi.responses import JSONResponse

        from modelship.openai.protocol import EmbeddingResponse, UsageInfo

        resp = EmbeddingResponse(
            model="test",
            data=[],
            usage=UsageInfo(prompt_tokens=10, total_tokens=10),
            created=123,
        )

        async def mock_gen():
            yield resp

        result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))

        assert isinstance(result, JSONResponse)
        assert b'"model":"test"' in result.body

    @pytest.mark.asyncio
    async def test_render_hook_replaces_the_json_body(self, api):
        from fastapi.responses import Response

        from modelship.openai.protocol import TranscriptionResponse, TranscriptionUsageAudio

        resp = TranscriptionResponse(text="hello", usage=TranscriptionUsageAudio(seconds=1))

        async def mock_gen():
            yield resp

        result = await reply(
            mock_gen(),
            RequestTracker("m", "create_transcriptions"),
            render=lambda r: Response(content=r.text, media_type="text/plain; charset=utf-8"),
        )

        assert isinstance(result, Response)
        assert result.body == b"hello"
        assert result.media_type == "text/plain; charset=utf-8"

    @pytest.mark.asyncio
    async def test_render_hook_error_becomes_a_400(self, api):
        from fastapi.responses import JSONResponse

        from modelship.openai.protocol import (
            TranscriptionResponseVerbose,
            create_error_response,
        )

        resp = TranscriptionResponseVerbose(language="en", duration=0.0, text="", segments=[])

        async def mock_gen():
            yield resp

        result = await reply(
            mock_gen(),
            RequestTracker("m", "create_transcriptions"),
            render=lambda r: create_error_response("no segments", err_type="invalid_request_error"),
        )

        assert isinstance(result, JSONResponse)
        assert result.status_code == 400

    @pytest.mark.asyncio
    async def test_handle_streaming_chat(self, api):
        from fastapi.responses import StreamingResponse

        async def mock_gen():
            yield "data: chunk1\n\n"
            yield "data: chunk2\n\n"
            yield "data: [DONE]\n\n"

        result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))

        assert isinstance(result, StreamingResponse)

    @pytest.mark.asyncio
    async def test_streaming_duration_observed_after_stream_drains(self, api):
        """Records REQUEST_DURATION_SECONDS only after the stream fully drains, not when
        reply returns the StreamingResponse."""
        import asyncio

        from fastapi.responses import StreamingResponse

        delay = 0.02

        async def mock_gen():
            for i in range(3):
                await asyncio.sleep(delay)
                yield f"data: chunk{i}\n\n"

        with patch.object(metrics, "REQUEST_DURATION_SECONDS") as dur:
            result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))
            assert isinstance(result, StreamingResponse)

            # Returning the StreamingResponse must not have timed the request yet.
            dur.observe.assert_not_called()

            # Drain the stream the way Starlette would.
            chunks = [chunk async for chunk in result.body_iterator]
            assert len(chunks) == 3

        # Now duration is observed exactly once, with at least the summed delay.
        dur.observe.assert_called_once()
        observed = dur.observe.call_args.args[0]
        assert observed >= delay * 3

    @pytest.mark.asyncio
    async def test_non_streaming_duration_observed_on_return(self, api):
        from fastapi.responses import JSONResponse

        async def mock_gen():
            yield JSONResponse(content={"data": "test"})

        with patch.object(metrics, "REQUEST_DURATION_SECONDS") as dur:
            result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))
            assert isinstance(result, JSONResponse)
            dur.observe.assert_called_once()

    @pytest.mark.asyncio
    async def test_raytaskerror_with_value_error_cause_returns_400(self, api):
        import json

        from fastapi.responses import JSONResponse
        from ray.exceptions import RayTaskError

        # .cause is a ValueError subclass with a `parameter` attribute, mirroring
        # VLLMValidationError after Ray transports it across process boundaries.
        class _FakeValidationError(ValueError):
            def __init__(self, message: str, parameter: str) -> None:
                super().__init__(message)
                self.parameter = parameter

        cause = _FakeValidationError("This model's maximum context length is 14512 tokens.", "input_tokens")
        err = RayTaskError(function_name="fn", traceback_str="tb", cause=cause)

        async def mock_gen():
            if False:
                yield  # pragma: no cover — make this an async generator
            raise err

        result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))

        assert isinstance(result, JSONResponse)
        assert result.status_code == 400
        body = json.loads(bytes(result.body))
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["param"] == "input_tokens"
        assert "maximum context length" in body["error"]["message"]

    @pytest.mark.asyncio
    async def test_raytaskerror_with_unknown_cause_returns_500(self, api):
        from fastapi.responses import JSONResponse
        from ray.exceptions import RayTaskError

        cause = RuntimeError("something exploded internally")
        err = RayTaskError(function_name="fn", traceback_str="tb", cause=cause)

        async def mock_gen():
            if False:
                yield  # pragma: no cover
            raise err

        result = await reply(mock_gen(), RequestTracker("test-model", "test-endpoint"))

        assert isinstance(result, JSONResponse)
        assert result.status_code == 500

    @pytest.mark.asyncio
    async def test_stream_error_after_first_chunk_yields_sse_error_not_raise(self, api):
        """Failure between chunks: raising after headers are committed just aborts the
        connection with no body, so it must yield a parseable SSE error chunk instead."""
        import json

        from fastapi.responses import StreamingResponse

        async def mock_gen():
            yield "data: chunk1\n\n"
            raise RuntimeError("boundary dropped")
            yield  # pragma: no cover — unreachable, keeps this an async generator

        result = await reply(mock_gen(), RequestTracker("test-model", "create_chat_completion"))
        assert isinstance(result, StreamingResponse)

        chunks = [chunk async for chunk in result.body_iterator]
        assert chunks[0] == "data: chunk1\n\n"
        assert chunks[-1] == "data: [DONE]\n\n"
        error_chunk = chunks[-2]
        assert error_chunk.startswith("data: ")
        body = json.loads(error_chunk[len("data: ") :])
        assert body["error"]["type"] == "api_error"

    @pytest.mark.asyncio
    async def test_a_stream_closed_after_its_final_chunk_logs_that_it_was_sent(self, api, caplog):
        import logging

        async def mock_gen():
            yield "data: chunk1\n\n"
            yield "data: [DONE]\n\n"

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))
        body = result.body_iterator
        assert [await anext(body), await anext(body)] == ["data: chunk1\n\n", "data: [DONE]\n\n"]

        with caplog.at_level(logging.DEBUG, logger="modelship.metrics"):
            await body.aclose()

        [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request finished")]
        assert "status=ok cause=GeneratorExit" in line
        assert line.endswith("chunks=2 last_chunk_final=True")

    @pytest.mark.asyncio
    async def test_a_stream_that_fails_mid_response_counts_its_error_frames(self, api, caplog):
        import logging

        async def mock_gen():
            yield "data: chunk1\n\n"
            raise RuntimeError("boundary dropped")
            yield  # pragma: no cover — unreachable, keeps this an async generator

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))
        with caplog.at_level(logging.DEBUG, logger="modelship.metrics"):
            chunks = [chunk async for chunk in result.body_iterator]

        [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request finished")]
        assert len(chunks) == 3
        assert "status=error error=stream_error cause=RuntimeError" in line
        assert line.endswith("chunks=3 last_chunk_final=True")

    @pytest.mark.asyncio
    async def test_stream_error_for_responses_endpoint_yields_response_failed_event(self, api):
        """Typed `event:` framing, and the events must continue the stream they terminate: same response id, next
        sequence numbers, an `error` event first as OpenAI sends it."""
        import json

        from fastapi.responses import StreamingResponse

        created = {
            "type": "response.created",
            "sequence_number": 0,
            "response": {"id": "resp_abc", "object": "response", "created_at": 1, "model": "m", "output": []},
        }
        delta = {"type": "response.output_text.delta", "sequence_number": 7, "delta": "hi"}

        async def mock_gen():
            yield f"event: {created['type']}\ndata: {json.dumps(created)}\n\n"
            yield f"event: {delta['type']}\ndata: {json.dumps(delta)}\n\n"
            raise RuntimeError("boundary dropped")
            yield  # pragma: no cover — unreachable, keeps this an async generator

        result = await reply(
            mock_gen(), RequestTracker("test-model", "create_response"), failure=responses_failure_frames
        )
        assert isinstance(result, StreamingResponse)

        chunks = [chunk async for chunk in result.body_iterator]
        assert chunks[-1] == "data: [DONE]\n\n"
        assert chunks[-3].startswith("event: error\n")
        error_event = json.loads(chunks[-3].split("data: ", 1)[1])
        assert error_event["sequence_number"] == 8
        assert error_event["error"]["code"] == "server_error"
        error_chunk = chunks[-2]
        assert error_chunk.startswith("event: response.failed\n")
        event = json.loads(error_chunk.split("data: ", 1)[1])
        assert event["sequence_number"] == 9
        assert event["response"]["id"] == "resp_abc"
        assert event["response"]["model"] == "m"
        assert event["response"]["created_at"] == 1
        assert event["response"]["status"] == "failed"
        assert event["response"]["error"]["message"]

    @pytest.mark.asyncio
    async def test_stream_error_for_responses_endpoint_without_parseable_frames(self, api):
        """Unparseable frames still have to produce a schema-complete event."""
        import json

        from fastapi.responses import StreamingResponse

        async def mock_gen():
            yield "data: [DONE]\n\n"
            raise RuntimeError("boundary dropped")
            yield  # pragma: no cover — unreachable, keeps this an async generator

        result = await reply(
            mock_gen(), RequestTracker("test-model", "create_response"), failure=responses_failure_frames
        )
        assert isinstance(result, StreamingResponse)

        chunks = [chunk async for chunk in result.body_iterator]
        assert json.loads(chunks[-3].split("data: ", 1)[1])["sequence_number"] == 0
        event = json.loads(chunks[-2].split("data: ", 1)[1])
        assert event["sequence_number"] == 1
        assert event["response"]["model"] == "test-model"
        assert event["response"]["id"].startswith("resp_")
        assert event["response"]["output"] == []
        assert event["response"]["status"] == "failed"


class TestSpeechAudio:
    """A speech's file, which the gateway sends on piece by piece."""

    @staticmethod
    async def _reply(*audio: bytes, then: Exception | None = None):
        async def pieces():
            for piece in audio:
                yield SpeechAudio(audio=piece, media_type="audio/mpeg")
            if then is not None:
                raise then

        return await reply(pieces(), RequestTracker("m", "create_speech"))

    @pytest.mark.asyncio
    async def test_each_piece_is_sent_on_under_the_files_content_type(self, api, request_outcomes):
        result = await self._reply(b"one", b"two")
        assert (result.status_code, result.media_type) == (200, "audio/mpeg")
        assert [chunk async for chunk in result.body_iterator] == [b"one", b"two"]
        assert request_outcomes() == [("m", "create_speech", "ok", None)]

    @pytest.mark.asyncio
    async def test_a_failure_before_the_first_piece_is_an_error_reply(self, api, request_outcomes):
        result = await self._reply(then=RuntimeError("no voice"))
        assert result.status_code == 500
        assert request_outcomes() == [("m", "create_speech", "error", "unhandled")]

    @pytest.mark.asyncio
    async def test_a_failure_after_the_first_piece_breaks_the_reply(self, api, request_outcomes):
        result = await self._reply(b"one", then=RuntimeError("no voice"))
        body = result.body_iterator
        assert await anext(body) == b"one"
        with pytest.raises(RuntimeError, match="no voice"):
            await anext(body)
        assert request_outcomes() == [("m", "create_speech", "error", "stream_error")]


def test_a_reply_that_breaks_halfway_is_not_ended():
    """The server drops the connection of a reply whose app raises, unless the app ended the body first."""
    app = build_app()

    async def broken():
        yield b"one"
        raise RuntimeError("no voice")

    @app.get("/broken")
    async def reply_with_broken():
        return StreamingResponse(broken(), media_type="audio/mpeg")

    bodies = []

    async def watched(scope, receive, send):
        async def record(message):
            if message["type"] == "http.response.body":
                bodies.append((message["body"], message["more_body"]))
            await send(message)

        await app(scope, receive, record)

    with pytest.raises(RuntimeError, match="no voice"):
        TestClient(watched).get("/broken")
    assert bodies == [(b"one", True)]


class TestRequestOutcomes:
    @pytest.mark.asyncio
    async def test_a_client_leaving_mid_stream_is_recorded_once_as_cancelled(self, api, request_outcomes):
        async def mock_gen():
            yield "data: chunk1\n\n"
            yield "data: chunk2\n\n"

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))
        body = result.body_iterator
        await anext(body)
        await body.aclose()

        assert request_outcomes() == [("m", "create_chat_completion", "cancelled", None)]

    @pytest.mark.asyncio
    async def test_a_client_leaving_after_the_final_chunk_is_recorded_as_ok(self, api, request_outcomes):
        waiting = asyncio.Event()

        async def mock_gen():
            yield "data: chunk1\n\n"
            yield "data: [DONE]\n\n"
            waiting.set()
            await asyncio.Event().wait()  # the model replica hasn't ended its stream yet

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))

        async def consume():
            async for _ in result.body_iterator:
                pass

        task = asyncio.create_task(consume())
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert request_outcomes() == [("m", "create_chat_completion", "ok", None)]

    @pytest.mark.asyncio
    async def test_an_error_chunk_mid_stream_is_recorded_as_a_stream_error(self, api, request_outcomes):
        from modelship.openai.protocol import create_error_response, encode_error_sse

        async def mock_gen():
            yield "data: chunk1\n\n"
            yield encode_error_sse(create_error_response("engine died", err_type="api_error", status_code=500))
            yield "data: [DONE]\n\n"

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))
        [chunk async for chunk in result.body_iterator]

        assert request_outcomes() == [("m", "create_chat_completion", "error", "stream_error")]

    @pytest.mark.asyncio
    async def test_a_client_leaving_after_an_error_chunk_is_recorded_as_a_stream_error(self, api, request_outcomes):
        from modelship.openai.protocol import create_error_response, encode_error_sse

        async def mock_gen():
            yield encode_error_sse(create_error_response("engine died", err_type="api_error", status_code=500))
            yield "data: [DONE]\n\n"

        result = await reply(mock_gen(), RequestTracker("m", "create_chat_completion"))
        body = result.body_iterator
        await anext(body)
        await body.aclose()

        assert request_outcomes() == [("m", "create_chat_completion", "error", "stream_error")]

    @pytest.mark.asyncio
    async def test_a_client_leaving_before_the_first_item_is_recorded_once_as_cancelled(self, api, request_outcomes):
        from modelship.openai.protocol import ChatCompletionRequest

        async def mock_gen():
            raise asyncio.CancelledError
            yield

        handle = MagicMock()
        handle.generate.options.return_value.remote.return_value = mock_gen()
        route_models(api, {"m": handle})
        request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}])

        with pytest.raises(asyncio.CancelledError):
            await api.create_chat_completion(request, MagicMock(headers={}))

        assert request_outcomes() == [("m", "create_chat_completion", "cancelled", None)]

    @pytest.mark.asyncio
    async def test_a_dispatch_failure_is_recorded_once_as_unhandled(self, api, request_outcomes):
        from modelship.openai.protocol import ChatCompletionRequest

        handle = MagicMock()
        handle.generate.options.return_value.remote.side_effect = RuntimeError("no replica")
        route_models(api, {"m": handle})
        request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}])

        with pytest.raises(RuntimeError):
            await api.create_chat_completion(request, MagicMock(headers={}))

        assert request_outcomes() == [("m", "create_chat_completion", "error", "unhandled")]


class TestPipelines:
    def _snapshot(self, api, ready: bool = True) -> None:
        route_models(
            api,
            {"qwen": MagicMock()},
            expected=["qwen"],
            pipelines={
                "assistant": {
                    "config": {"name": "assistant", "type": "realtime", "realtime_config": {"llm": "qwen"}},
                    "app": "gw.assistant-p0",
                    "ready": True,
                },
                "voice": {
                    "config": {"name": "voice", "type": "realtime", "realtime_config": {"stt": "qwen"}},
                    "app": "gw.voice-p0",
                    "ready": ready,
                },
            },
            generation=2,
        )

    @pytest.mark.asyncio
    async def test_models_lists_the_pipelines_that_can_serve(self, api):
        self._snapshot(api, ready=False)
        listed = await api.list_models()
        assert [(card.id, card.owned_by) for card in listed.data] == [
            ("qwen", "modelship"),
            ("assistant", "modelship-pipeline"),
        ]

    @pytest.mark.asyncio
    async def test_a_pipeline_has_a_model_card(self, api):
        self._snapshot(api)
        assert (await api.model_info("voice")).owned_by == "modelship-pipeline"

    @pytest.mark.asyncio
    async def test_a_realtime_session_is_relayed_with_the_connections_headers_and_identity(self, api):
        self._snapshot(api)
        websocket = MagicMock()
        websocket.headers = {"x-device": "kitchen"}
        relay = AsyncMock()
        set_identity = MagicMock(return_value="caller")
        with (
            patch.dict(_ModelshipAPI.realtime_ws.__globals__, {"serve_relay": relay}),
            patch.dict(_ModelshipAPI.realtime_ws.__globals__, {"bind_identity": set_identity}),
        ):
            await api.realtime_ws(websocket)
        set_identity.assert_called_once_with(websocket)
        (sent, pipelines, session_for, headers, identity), _ = relay.await_args
        assert (sent, pipelines, headers, identity) == (
            websocket,
            api.routes.pipelines,
            {"x-device": "kitchen"},
            "caller",
        )
        assert session_for == api._pipeline_session

    def test_a_session_opens_on_a_ready_pipelines_app(self, api):
        self._snapshot(api)
        with patch("modelship.deploy.app_handles.serve.get_app_handle", return_value=MagicMock()) as get_app:
            assert api._pipeline_session("voice") is not None
            assert api._pipeline_session("voice") is not None
            assert api._pipeline_session("nope") is None
        get_app.assert_called_once_with("gw.voice-p0")

    def test_a_pipeline_not_ready_or_not_reachable_opens_no_session(self, api):
        self._snapshot(api)
        with patch("modelship.deploy.app_handles.serve.get_app_handle", side_effect=RuntimeError("no app yet")):
            assert api._pipeline_session("voice") is None
        self._snapshot(api, ready=False)
        assert api._pipeline_session("voice") is None

    @pytest.mark.asyncio
    async def test_every_call_of_a_session_is_routed_on_its_key(self):
        handle = MagicMock()
        handle.realtime_event.options.return_value.remote = AsyncMock(return_value=True)
        handle.realtime_close.options.return_value.remote = AsyncMock()
        session = ServePipelineSession(handle)
        opening = RealtimeOpening(key="k1")
        stream = session.open(opening)
        handle.realtime.options.assert_called_once_with(stream=True, session_id="k1")
        handle.realtime.options.return_value.remote.assert_called_once_with(opening)
        assert await session.send("k1", ["a", b"b"]) is True
        handle.realtime_event.options.assert_called_once_with(session_id="k1")
        handle.realtime_event.options.return_value.remote.assert_awaited_once_with("k1", ["a", b"b"])
        await session.client_left("k1")
        handle.realtime_close.options.assert_called_once_with(session_id="k1")
        handle.realtime_close.options.return_value.remote.assert_awaited_once_with("k1")
        await session.cancel_stream()
        stream.cancel.assert_called_once_with()  # type: ignore[attr-defined]


class TestRequestValidationErrors:
    """A request FastAPI refuses answers 400 in OpenAI's error shape, through the gateway's own handler."""

    @staticmethod
    def _client():
        from typing import Annotated

        from fastapi import Form
        from fastapi.testclient import TestClient

        from modelship.openai.app import build_app
        from modelship.openai.protocol import ChatCompletionRequest, ImageEditRequest, ResponsesRequest

        app = build_app()

        @app.post("/v1/chat/completions")
        async def chat(request: ChatCompletionRequest):
            return {}

        @app.post("/v1/responses")
        async def respond(request: ResponsesRequest):
            return {}

        @app.post("/v1/images/edits")
        async def edit(request: Annotated[ImageEditRequest, Form()]):
            return {}

        return TestClient(app)

    @pytest.mark.parametrize(
        ("path", "body", "code", "param", "message"),
        [
            (
                "/v1/chat/completions",
                {"model": "m"},
                "missing_required_parameter",
                "messages",
                "Missing required parameter: 'messages'.",
            ),
            (
                "/v1/chat/completions",
                {"model": "m", "messages": "hi"},
                "invalid_type",
                "messages",
                "Invalid type for 'messages': expected an array, but got a string instead.",
            ),
            (
                "/v1/chat/completions",
                {"model": "m", "messages": [], "temperature": "hot"},
                "invalid_type",
                "temperature",
                "Invalid type for 'temperature': expected a number, but got a string instead.",
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "max_tool_calls": 0},
                "integer_below_min_value",
                "max_tool_calls",
                "Invalid 'max_tool_calls': integer below minimum value. Expected a value >= 1, but got 0 instead.",
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "max_tool_calls": -3},
                "integer_below_min_value",
                "max_tool_calls",
                "Invalid 'max_tool_calls': integer below minimum value. Expected a value >= 1, but got -3 instead.",
            ),
        ],
    )
    def test_a_bad_json_field_is_a_400_in_openais_shape(self, path, body, code, param, message):
        resp = self._client().post(path, json=body)
        assert resp.status_code == 400
        assert resp.json() == {
            "error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}
        }

    def test_a_body_that_is_not_json(self):
        resp = self._client().post(
            "/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"}
        )
        error = resp.json()["error"]
        assert resp.status_code == 400
        assert error["message"].startswith("We could not parse the JSON body of your request.")
        assert (error["type"], error["code"], error["param"]) == ("invalid_request_error", None, None)

    def test_a_check_on_the_whole_form_answers_in_its_own_words(self):
        resp = self._client().post("/v1/images/edits", data={"prompt": "add a sombrero", "model": "sdxl"})
        assert resp.status_code == 400
        assert resp.json()["error"] == {
            "message": "Field required: provide 'image' (or 'image[]')",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
