import contextlib
import time
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Annotated

from fastapi import Form, Request, Response, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from ray import serve

from modelship.deploy.routes import GatewayRoutes, RoutingObserver
from modelship.infer.callers import callers_from_here
from modelship.infer.infer_config import CallContext
from modelship.logging import TRACE, configure_logging, get_logger
from modelship.metrics import (
    GATEWAY_RECONCILES_TOTAL,
    GATEWAY_WATCH_ERRORS_TOTAL,
    RequestTracker,
    stamp_gateway,
)
from modelship.openai.app import app, max_body_bytes
from modelship.openai.gateway_call import (
    GatewayCall,
    GatewayError,
    bind_identity,
    bind_request_id,
    model_handle,
    recorded,
)
from modelship.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompactRequest,
    EmbeddingRequest,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageVariationRequest,
    OpenAiModelCard,
    OpenaiModelList,
    ResponsesRequest,
    SpeechRequest,
    TranscriptionRequest,
    TranslationRequest,
    create_error_response,
    frame_sse,
)
from modelship.openai.protocol.responses.streaming import with_error_events
from modelship.openai.realtime_relay import ServePipelineSession, serve_relay
from modelship.openai.replies import reply, responses_failure_frames
from modelship.openai.responses import stored_responses
from modelship.openai.responses.background_stream import follow
from modelship.openai.responses.errors import background_store_false_error
from modelship.openai.responses.history import StoreHistory, resolve_previous
from modelship.openai.responses.input_items import client_input_items
from modelship.openai.responses.targets import TurnTargets
from modelship.openai.responses.turn import ResponsesTurn
from modelship.openai.responses.websocket import ResponsesSocket
from modelship.openai.uploads import read_uploads
from modelship.openai.utils import affinity
from modelship.openai.utils.audio import transcript_render_plan
from modelship.openai.utils.openai_errors import InvalidRequestError
from modelship.openai.utils.responses import (
    build_compaction,
    build_summarization_request,
)
from modelship.state import get_state_store
from modelship.utils import random_uuid

logger = get_logger("api")

# Transcript formats that are whole documents, which a stream can't carry.
_UNSTREAMABLE_TRANSCRIPT_FORMATS = ("srt", "vtt", "verbose_json")


def _refuse_unstreamable(request: TranscriptionRequest | TranslationRequest) -> None:
    """Refuses a streamed transcript in a whole-document format."""
    if request.stream and request.response_format in _UNSTREAMABLE_TRANSCRIPT_FORMATS:
        raise GatewayError(
            create_error_response(
                f"response_format `{request.response_format}` cannot be streamed; "
                "drop `stream` to receive the document body",
                err_type="invalid_request_error",
            ),
            "http_400",
        )


def _refuse_encoded_speech_stream(request: SpeechRequest) -> None:
    """Refuses SSE speech in a format the client named other than the PCM its events carry."""
    named = "response_format" in request.model_fields_set
    if request.stream_format == "sse" and named and request.response_format != "pcm":
        message = (
            f"Invalid value: {request.response_format!r}. With 'stream_format' set to 'sse', the supported value is "
            "'pcm'."
        )
        refusal = InvalidRequestError(message, param="response_format", code="invalid_value")
        raise GatewayError(create_error_response(refusal), "http_400")


def _compaction(response: ChatCompletionResponse) -> JSONResponse:
    """The compaction resource for the summary *response* holds."""
    summary_items = [{"type": "message", "role": "assistant", "content": response.choices[0].message.content or ""}]
    resource = build_compaction(summary_items=summary_items, usage=response.usage)
    return JSONResponse(content=resource.model_dump(mode="json"))


class _GatewayRoutingMetrics(RoutingObserver):
    """Counts the gateway replica's routing applies and failed polls."""

    def applied(self) -> None:
        GATEWAY_RECONCILES_TOTAL.inc()

    def poll_failed(self) -> None:
        GATEWAY_WATCH_ERRORS_TOTAL.inc()


@serve.deployment
@serve.ingress(app)
class ModelshipAPI:
    async def __init__(self, gateway_name: str):
        # Set up modelship-formatted application loggers at the driver's level;
        # MSHIP_LOG_* are forwarded to this replica via runtime_env (see serve_utils).
        configure_logging()
        logger.info("Request body limit: %.4g MiB", max_body_bytes() / 1024**2)
        self._started_at = time.time()
        self._gateway_name = gateway_name
        # /v1/responses conversation state. Construction is inert (no Ray call, no
        # connection), so it costs nothing for a gateway that never serves a stateful
        # request. The gateway owns this rather than the loaders: GET/DELETE carry no
        # model, so they could not be routed to one.
        self._state_store = get_state_store()
        stamp_gateway(gateway_name)
        # The routing table comes from the gateway coordinator, which every replica follows, restarted and
        # autoscaled ones included; a push from the driver would reach only one replica.
        replica_id = serve.get_replica_context().replica_id.unique_id
        self.routes = GatewayRoutes(gateway_name, replica_id, _GatewayRoutingMetrics())
        self._targets = TurnTargets(self.routes)
        self.routes.start()

    async def __del__(self):
        if routes := getattr(self, "routes", None):
            await routes.close()

    @contextlib.asynccontextmanager
    async def _gateway_call(
        self, model: str | None, operation: str, raw_request: Request
    ) -> AsyncIterator[GatewayCall]:
        """Opens *operation*'s request for *model*: binds its request id and identity, finds the model's handle, and
        records the request's outcome when the block raises."""
        req_id = random_uuid()
        bind_request_id(req_id)
        identity = bind_identity(raw_request)
        tracker = RequestTracker(model or "", operation)
        with recorded(tracker):
            handle = await model_handle(self.routes, model, tracker)
            context = CallContext(dict(raw_request.headers), req_id, identity, callers_from_here())
            yield GatewayCall(handle, context, tracker)

    @app.get("/health")
    async def health(self):
        return {
            "status": "ok",
            "uptime_s": round(time.time() - self._started_at, 1),
        }

    def _readyz_body(self) -> dict:
        expected = self.routes.expected
        pending = [m for m in expected if self.routes.state(m) != "serving"]
        ready = bool(expected) and len(pending) == 0
        return {
            "status": "ok",
            "ready": ready,
            "uptime_s": round(time.time() - self._started_at, 1),
            "models_loaded": self.routes.models(),
            "models_expected": expected,
            "models_pending": pending,
        }

    @app.get("/readyz")
    async def readyz(self):
        body = self._readyz_body()
        if body["ready"]:
            return body
        return JSONResponse(status_code=503, content=body)

    @app.get("/v1/models", response_model=OpenaiModelList)
    async def list_models(self):
        await self._require_table()
        return OpenaiModelList(data=self._model_cards() + self._pipeline_cards())

    @app.get("/v1/models/{model}", response_model=OpenAiModelCard)
    async def model_info(self, model: str) -> OpenAiModelCard:
        await self._require_table()
        for card in self._model_cards() + self._pipeline_cards():
            if card.id == model:
                return card
        raise GatewayError(
            create_error_response(
                f"The model '{model}' does not exist",
                status_code=HTTPStatus.NOT_FOUND,
                param="model",
                code="model_not_found",
            ),
            "model_not_found",
        )

    async def _require_table(self) -> None:
        """Waits a while for this replica's first routing table; 503 when none comes."""
        if not await self.routes.ready():
            raise GatewayError(
                create_error_response("models not ready", status_code=HTTPStatus.SERVICE_UNAVAILABLE),
                "model_not_ready",
            )

    def _model_cards(self) -> list[OpenAiModelCard]:
        return [OpenAiModelCard(id=model) for model in self.routes.models()]

    def _pipeline_cards(self) -> list[OpenAiModelCard]:
        """A card for each pipeline whose app can serve; clients pass a realtime pipeline's name to /v1/realtime."""
        return [
            OpenAiModelCard(id=name, owned_by="modelship-pipeline")
            for name, pipeline in sorted(self.routes.pipelines.items())
            if pipeline["ready"]
        ]

    @app.websocket("/v1/realtime")
    async def realtime_ws(self, websocket: WebSocket):
        """OpenAI Realtime over WebSocket, relayed to a realtime pipeline: `/v1/realtime?model=<pipeline>`.
        Experimental."""
        await self.routes.ready()
        identity = bind_identity(websocket)
        await serve_relay(websocket, self.routes.pipelines, self._pipeline_session, dict(websocket.headers), identity)

    def _pipeline_session(self, pipeline: str) -> ServePipelineSession | None:
        """A new session on *pipeline*'s app, while the routing table has it ready."""
        handle = self.routes.pipeline_handle(pipeline)
        return ServePipelineSession(handle) if handle is not None else None

    @app.post("/v1/chat/completions")
    async def create_chat_completion(self, request: ChatCompletionRequest, raw_request: Request):
        async with self._gateway_call(request.model, "create_chat_completion", raw_request) as call:
            # Materialize any lazy pydantic ValidatorIterators (from Iterable-typed fields
            # like tool_calls) in place — they can't be pickled across the Ray boundary.
            # Do NOT re-validate via model_validate/model_validate_json as pydantic will
            # re-wrap Iterable fields in a new ValidatorIterator.
            for msg in request.messages:
                if isinstance(msg, dict) and "tool_calls" in msg:
                    tc = msg["tool_calls"]
                    if not isinstance(tc, list):
                        msg["tool_calls"] = list(tc)  # type: ignore[arg-type]
            logger.info(
                "chat_completion model=%s messages=%d stream=%s max_tokens=%s",
                request.model,
                len(request.messages),
                request.stream,
                request.max_tokens,
            )
            logger.log(TRACE, "chat_completion full request: %s", request.model_dump_json())
            session = affinity.chat_key(request, call.identity)
            stream = call.handle.generate.options(stream=True, session_id=session).remote(request, call.context)
            return await reply(stream, call.tracker)

    @app.post("/v1/responses")
    async def create_response(self, request: ResponsesRequest, raw_request: Request):
        async with self._gateway_call(request.model, "create_response", raw_request) as call:
            if request.background and request.store is False:
                raise background_store_false_error()

            # Resolve conversation history here, before the Ray hop: the loader only ever
            # sees a flat `input`, and a store outage fails the request before any GPU
            # work starts. Costs nothing when previous_response_id is unset.
            turn = await ResponsesTurn.prepare(
                request, StoreHistory(self._state_store, call.identity), self._targets.mcp_labels(request)
            )
            logger.info(
                "responses model=%s input_items=%s max_output_tokens=%s stream=%s store=%s previous_response_id=%s"
                " background=%s",
                request.model,
                1 if isinstance(request.input, str) else len(request.input),
                request.max_output_tokens,
                bool(request.stream),
                request.store is not False,
                request.previous_response_id,
                bool(request.background),
            )

            if request.background:
                return await self._start_background(turn, call)

            events = self._targets.for_request(request, call.handle).events(turn, call.context)
            if request.store is not False:
                events = turn.persisted(events, self._state_store, call.identity)
            # SSE-frame + [DONE] happen here, after persistence, so persist_response still sees plain event dicts.
            framed = frame_sse(with_error_events(events))
            return await reply(framed, call.tracker, failure=responses_failure_frames)

    async def _start_background(self, turn: ResponsesTurn, call: GatewayCall) -> Response:
        """Hands *turn* to the Responses app as a background run: its `queued` response, or its events followed from
        the store when the request streams. The app records the request's outcome when the run ends; the gateway
        records only a start that fails."""
        streamed = bool(turn.request.stream)
        starter = self._targets.for_background(turn.request, call.handle)
        queued = await starter.start(turn, call.context, self._state_store, buffered=streamed)
        if streamed:
            events = follow(self._state_store, call.identity, queued["id"])
            return StreamingResponse(frame_sse(events), media_type="text/event-stream")
        return JSONResponse(content=queued)

    @app.websocket("/v1/responses")
    async def responses_ws(self, websocket: WebSocket):
        await websocket.accept()
        identity = bind_identity(websocket)
        await ResponsesSocket(websocket, identity, self._state_store, self.routes, self._targets).run()

    @app.get("/v1/responses/{response_id}")
    async def get_response(
        self, response_id: str, raw_request: Request, stream: bool = False, starting_after: int = -1
    ):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        # Confirms existence/ownership up front, so an unknown id still 404s cleanly —
        # once a StreamingResponse starts, an in-loop miss can only end the stream quietly.
        record = await stored_responses.retrieve(self._state_store, identity, response_id)
        if stream:
            events = follow(self._state_store, identity, response_id, after_sequence=starting_after)
            return StreamingResponse(frame_sse(events), media_type="text/event-stream")
        # A run whose worker died surfaces as `failed` here rather than hanging forever.
        record = await stored_responses.fail_if_orphaned(self._state_store, identity, response_id, record)
        return JSONResponse(content=record["response"])

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        response = await stored_responses.cancel(self._state_store, identity, response_id)
        return JSONResponse(content=response)

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        await stored_responses.delete(self._state_store, identity, response_id)
        return JSONResponse(content={"id": response_id, "object": "response", "deleted": True})

    @app.get("/v1/responses/{response_id}/input_items")
    async def get_response_input_items(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        # Chronological; OpenAI defaults to order=desc, which we don't support yet.
        items = await stored_responses.input_items(self._state_store, identity, response_id)
        return JSONResponse(
            content={
                "object": "list",
                "data": items,
                "first_id": items[0].get("id") if items and isinstance(items[0], dict) else None,
                "last_id": items[-1].get("id") if items and isinstance(items[-1], dict) else None,
                "has_more": False,
            }
        )

    @app.post("/v1/responses/compact")
    async def compact_response(self, request: CompactRequest, raw_request: Request):
        async with self._gateway_call(request.model, "compact_response", raw_request) as call:
            items = client_input_items(request.input) if request.input is not None else []
            if request.previous_response_id is not None:
                history = await resolve_previous(self._state_store, call.identity, request.previous_response_id)
                items = [*history.model_items, *items]
            if not items:
                raise GatewayError(
                    create_error_response("Compaction requires either `input` items or a `previous_response_id`."),
                    "validation_error",
                )

            logger.info(
                "compact_response model=%s previous_response_id=%s items=%d",
                request.model,
                request.previous_response_id,
                len(items),
            )

            try:
                chat_request = build_summarization_request(request.model, items, request.instructions)
            except InvalidRequestError as e:
                raise GatewayError(create_error_response(e), "validation_error") from None

            session = affinity.chat_key(chat_request, call.identity)
            stream = call.handle.generate.options(stream=True, session_id=session).remote(chat_request, call.context)
            return await reply(stream, call.tracker, render=_compaction)

    @app.post("/v1/embeddings")
    async def create_embeddings(self, request: EmbeddingRequest, raw_request: Request):
        async with self._gateway_call(request.model, "create_embeddings", raw_request) as call:
            logger.info("embeddings model=%s", request.model)
            stream = call.handle.embed.options(stream=True).remote(request, call.context)
            return await reply(stream, call.tracker)

    @app.post("/v1/audio/transcriptions")
    async def create_transcriptions(self, request: Annotated[TranscriptionRequest, Form()], raw_request: Request):
        async with self._gateway_call(request.model, "create_transcriptions", raw_request) as call:
            logger.info("transcription model=%s", request.model)
            _refuse_unstreamable(request)
            response_format, render = transcript_render_plan(request.response_format, request.model or "")
            (audio,), bare = await read_uploads(request, "file", response_format=response_format)
            stream = call.handle.transcribe.options(stream=True).remote(audio, bare, call.context)
            return await reply(stream, call.tracker, render=render)

    @app.post("/v1/audio/translations")
    async def create_translations(self, request: Annotated[TranslationRequest, Form()], raw_request: Request):
        async with self._gateway_call(request.model, "create_translations", raw_request) as call:
            logger.info("translation model=%s", request.model)
            _refuse_unstreamable(request)
            response_format, render = transcript_render_plan(request.response_format, request.model or "")
            (audio,), bare = await read_uploads(request, "file", response_format=response_format)
            stream = call.handle.translate.options(stream=True).remote(audio, bare, call.context)
            return await reply(stream, call.tracker, render=render)

    @app.post("/v1/audio/speech")
    async def create_speech(self, request: SpeechRequest, raw_request: Request):
        async with self._gateway_call(request.model, "create_speech", raw_request) as call:
            logger.info("speech model=%s voice=%s format=%s", request.model, request.voice, request.response_format)
            logger.log(TRACE, "speech full request: %s", request.model_dump_json())
            _refuse_encoded_speech_stream(request)
            stream = call.handle.speak.options(stream=True).remote(request, call.context)
            return await reply(stream, call.tracker)

    @app.post("/v1/images/generations")
    async def create_image(self, request: ImageGenerationRequest, raw_request: Request):
        async with self._gateway_call(request.model, "create_image", raw_request) as call:
            logger.info(
                "image_generation model=%s prompt=%r n=%d size=%s",
                request.model,
                request.prompt,
                request.n,
                request.size,
            )
            stream = call.handle.imagine.options(stream=True).remote(request, call.context)
            return await reply(stream, call.tracker)

    @app.post("/v1/images/edits")
    async def create_image_edit(self, request: Annotated[ImageEditRequest, Form()], raw_request: Request):
        async with self._gateway_call(request.model, "create_image_edit", raw_request) as call:
            logger.info(
                "image_edit model=%s prompt=%r n=%d size=%s mask=%s",
                request.model,
                request.prompt,
                request.n,
                request.size,
                request.mask is not None,
            )
            (image, mask), bare = await read_uploads(request, "image", "mask")
            stream = call.handle.edit_image.options(stream=True).remote(image, mask, bare, call.context)
            return await reply(stream, call.tracker)

    @app.post("/v1/images/variations")
    async def create_image_variation(self, request: Annotated[ImageVariationRequest, Form()], raw_request: Request):
        async with self._gateway_call(request.model, "create_image_variation", raw_request) as call:
            logger.info("image_variation model=%s n=%d size=%s", request.model, request.n, request.size)
            (image,), bare = await read_uploads(request, "image")
            stream = call.handle.vary_image.options(stream=True).remote(image, bare, call.context)
            return await reply(stream, call.tracker)
