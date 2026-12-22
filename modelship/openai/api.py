import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Annotated

from fastapi import Form, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from ray import serve
from ray.serve.handle import DeploymentHandle
from starlette.websockets import WebSocketState

from modelship.deploy.routes import GatewayRoutes, RoutingObserver
from modelship.infer.callers import callers_from_here
from modelship.infer.infer_config import CallContext
from modelship.logging import TRACE, configure_logging, get_logger
from modelship.metrics import (
    GATEWAY_RECONCILES_TOTAL,
    GATEWAY_WATCH_ERRORS_TOTAL,
    STREAM_CHUNKS_TOTAL,
    RequestTracker,
    stamp_gateway,
)
from modelship.openai.app import app, max_body_bytes
from modelship.openai.gateway_call import GatewayCall, GatewayError, bind_identity, bind_request_id, recorded
from modelship.openai.mcp.spec import mcp_labels, wants_mcp
from modelship.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompactRequest,
    EmbeddingRequest,
    ErrorResponse,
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
    error_ws_frame,
    frame_sse,
    server_error,
)
from modelship.openai.protocol.responses.adapter import UnsupportedResponsesFeatureError
from modelship.openai.protocol.responses.streaming import ending, with_error_event, with_error_events
from modelship.openai.realtime_relay import ServePipelineSession, serve_relay
from modelship.openai.replies import as_error_response, reply, responses_failure_frames
from modelship.openai.responses import background, persistence
from modelship.openai.responses.errors import ResponsesApiError, background_store_false_error
from modelship.openai.responses.history import CachedHistory, StoreHistory, as_input_items, resolve_previous
from modelship.openai.responses.turn import ResponsesTurn, TurnTally
from modelship.openai.state import responses as responses_state
from modelship.openai.uploads import read_uploads
from modelship.openai.utils import affinity
from modelship.openai.utils.audio import transcript_render_plan
from modelship.openai.utils.remote_stream import validation_error_of
from modelship.openai.utils.responses import (
    build_compaction,
    build_summarization_request,
    responses_validation_error,
)
from modelship.state import get_state_store
from modelship.utils import random_uuid

logger = get_logger("api")

# Cap on a WS connection's local store:false turn cache; oldest entry evicted first.
_WS_CONN_CACHE_MAX = 16
# Transcript formats that are whole documents, which a stream can't carry.
_UNSTREAMABLE_TRANSCRIPT_FORMATS = ("srt", "vtt", "verbose_json")


def _refuse_unstreamable(request: TranscriptionRequest | TranslationRequest) -> None:
    """Refuses a streamed transcript in a whole-document format."""
    if request.stream and request.response_format in _UNSTREAMABLE_TRANSCRIPT_FORMATS:
        raise GatewayError.from_error(
            create_error_response(
                f"response_format `{request.response_format}` cannot be streamed; "
                "drop `stream` to receive the document body",
                err_type="invalid_request_error",
            ),
            "http_400",
        )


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
        # Detached background:true drain tasks; held so they aren't GC'd mid-run.
        self._background_tasks: set[asyncio.Task] = set()
        stamp_gateway(gateway_name)
        # The routing table comes from the gateway coordinator, which every replica follows, restarted and
        # autoscaled ones included; a push from the driver would reach only one replica.
        replica_id = serve.get_replica_context().replica_id.unique_id
        self.routes = GatewayRoutes(gateway_name, replica_id, _GatewayRoutingMetrics())
        self.routes.start()

    async def __del__(self):
        if routes := getattr(self, "routes", None):
            await routes.close()
        # Serve calls this once the replica's requests drain, and kills it after graceful_shutdown_timeout_s.
        if background := list(getattr(self, "_background_tasks", ())):
            logger.info("gateway: waiting for %d background response(s) before this replica stops", len(background))
            await asyncio.gather(*background, return_exceptions=True)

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
            handle = await self._get_handle(model, tracker)
            context = CallContext(dict(raw_request.headers), req_id, identity, callers_from_here())
            yield GatewayCall(handle, context, tracker)

    async def _get_handle(self, model_name: str | None, tracker: RequestTracker) -> DeploymentHandle:
        """*model_name*'s handle; before this replica's first table a request waits a while for it, and a model the
        gateway expects but nothing serves yet, or any model while there is no table, is 503. An unknown model's
        name is dropped from *tracker*, so its metrics don't keep it."""
        ready = await self.routes.ready()
        if model_name is not None:
            if (handle := self.routes.handle(model_name)) is not None:
                return handle
            if not ready or self.routes.state(model_name) == "starting":
                raise GatewayError(HTTPStatus.SERVICE_UNAVAILABLE, "model not ready", "model_not_ready")
        tracker.model = ""
        raise GatewayError(HTTPStatus.NOT_FOUND, "model not found", "model_not_found")

    def _configured_mcp(self, model: str | None) -> list[str]:
        """The configured MCP servers *model* selects, from the routing version."""
        return self.routes.mcp.servers(model)

    def _runs_on_mcp_app(self, request: ResponsesRequest) -> bool:
        """Whether the MCP app runs *request*: it has `mcp` tools, or its model selects configured servers."""
        return wants_mcp(request) or bool(self._configured_mcp(request.model))

    def _mcp_labels(self, request: ResponsesRequest) -> set[str]:
        """The MCP servers an approval in *request* may answer for: the client's and its model's configured ones."""
        return mcp_labels(request) | set(self._configured_mcp(request.model))

    def _turn_mcp_app(self, request: ResponsesRequest) -> DeploymentHandle | None:
        """The MCP app's handle when it runs *request*, else None. Called after every check of the request itself,
        so the MCP app's readiness never hides a request error."""
        return self._mcp_app() if self._runs_on_mcp_app(request) else None

    def _mcp_app(self) -> DeploymentHandle:
        """The handle of the gateway's MCP app, which runs every request with `mcp` tools; 503 while it isn't
        ready. Ready at zero replicas too: the request then waits for one to start."""
        handle = self.routes.mcp.handle()
        if handle is None:
            raise GatewayError(HTTPStatus.SERVICE_UNAVAILABLE, "mcp not ready", "mcp_not_ready")
        return handle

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
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND.value, detail="model not found")

    async def _require_table(self) -> None:
        """Waits a while for this replica's first routing table; 503 when none comes."""
        if not await self.routes.ready():
            raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="models not ready")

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
                request, StoreHistory(self._state_store, call.identity), self._mcp_labels(request)
            )
            mcp_app = self._turn_mcp_app(request)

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
                # Captured before run_background forces request.stream=True.
                wants_stream = bool(request.stream)
                response_dict = await background.start_background(self._state_store, call.identity, turn)
                task = asyncio.ensure_future(
                    background.run_background(
                        turn,
                        call.handle,
                        mcp_app,
                        call.context.headers,
                        call.context.request_id,
                        call.identity,
                        store=self._state_store,
                        response_id=response_dict["id"],
                        tracker=call.tracker,
                        stream_buffer=wants_stream,
                    )
                )
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
                if wants_stream:
                    tail = background.tail_background_events(self._state_store, call.identity, response_dict["id"])
                    return StreamingResponse(frame_sse(tail), media_type="text/event-stream")
                return JSONResponse(content=response_dict, status_code=200)

            response_gen = turn.events(call.handle, mcp_app, call.context)
            if request.store is not False:
                response_gen = turn.persisted(response_gen, self._state_store, call.identity)
            # SSE-frame + [DONE] happen here, after persistence, so persist_response still sees plain event dicts.
            framed = frame_sse(with_error_events(response_gen))
            return await reply(framed, call.tracker, failure=responses_failure_frames)

    @app.websocket("/v1/responses")
    async def responses_ws(self, websocket: WebSocket):
        """WebSocket transport for ``/v1/responses``: one socket, many sequential
        turns. Each frame in is a `{"type": "response.create", ...}` body; each
        frame out is one raw event dict (`json.dumps`d, no SSE framing, no `[DONE]`).
        """
        await websocket.accept()
        identity = bind_identity(websocket)
        headers = dict(websocket.headers)
        conn_cache: dict[str, responses_state.History] = {}
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        current_req_id: str | None = None
        turn: asyncio.Future[None] | None = None
        client_left = False

        async def _reader() -> None:
            # Only one coroutine may call websocket.receive() at a time, so a single
            # reader task queues frames — this also lets it catch a mid-turn disconnect.
            nonlocal client_left
            try:
                while True:
                    raw = await websocket.receive_text()
                    await queue.put(raw)
            except WebSocketDisconnect:
                client_left = True
                # cancelling the turn closes its stream, which cancels the call behind it
                if turn is not None:
                    turn.cancel()
                await queue.put(None)

        reader_task = asyncio.ensure_future(_reader())
        try:
            while True:
                raw = await queue.get()
                if raw is None:
                    return
                current_req_id = random_uuid()
                turn = asyncio.ensure_future(
                    self._run_ws_turn(websocket, identity, headers, raw, conn_cache, current_req_id)
                )
                try:
                    await turn
                except asyncio.CancelledError:
                    if not client_left:
                        raise
                    return
                finally:
                    current_req_id, turn = None, None
        finally:
            reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader_task

    async def _run_ws_turn(
        self,
        websocket: WebSocket,
        identity: str,
        headers: dict[str, str],
        raw: str,
        conn_cache: dict[str, responses_state.History],
        req_id: str,
    ) -> None:
        """Run one `response.create` turn to completion. Never raises back into the
        socket loop — any failure is sent as an error frame instead, so one bad turn
        never kills the connection."""
        bind_request_id(req_id)
        tracker = RequestTracker("", "create_response_ws")

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            tracker.finish("error", "http_400")
            await websocket.send_text(
                error_ws_frame(
                    create_error_response("WebSocket frame is not valid JSON.", err_type="invalid_request_error")
                )
            )
            return
        if not isinstance(msg, dict) or msg.get("type") != "response.create":
            tracker.finish("error", "http_400")
            await websocket.send_text(
                error_ws_frame(
                    create_error_response(
                        'WebSocket frame must be a JSON object with "type": "response.create".',
                        err_type="invalid_request_error",
                    )
                )
            )
            return

        body = {k: v for k, v in msg.items() if k != "type"}
        # Not meaningful on an always-streaming transport; drop them so extra="allow" doesn't pass them through.
        for unsupported in ("stream", "stream_options", "background"):
            body.pop(unsupported, None)
        try:
            request = ResponsesRequest(**body)
        except ValidationError as exc:
            tracker.finish("error", "http_400")
            await websocket.send_text(error_ws_frame(responses_validation_error(exc)))
            return
        request.stream = True
        model = request.model or ""
        tracker.model = model

        try:
            handle = await self._get_handle(request.model, tracker)
        except GatewayError as exc:
            tracker.finish("error", exc.error_type)
            await websocket.send_text(error_ws_frame(as_error_response(exc)))
            return

        prev_id = request.previous_response_id
        try:
            turn = await ResponsesTurn.prepare(
                request,
                CachedHistory(conn_cache, StoreHistory(self._state_store, identity)),
                self._mcp_labels(request),
            )
        except ResponsesApiError as exc:
            tracker.finish("error", exc.error_type)
            await websocket.send_text(error_ws_frame(exc.err))
            return
        # after every check of the request itself, so the MCP app's readiness never hides a request error
        try:
            mcp_app = self._turn_mcp_app(request)
        except GatewayError as exc:
            tracker.finish("error", exc.error_type)
            await websocket.send_text(error_ws_frame(as_error_response(exc)))
            return

        tally = TurnTally()
        left = False
        err: ErrorResponse | None = None
        try:
            response_gen = turn.events(handle, mcp_app, CallContext(headers, req_id, identity, callers_from_here()))
            if request.store is not False:
                # Same helper HTTP uses — persists before yielding, so a store
                # failure can still flip the terminal event to response.failed.
                response_gen = turn.persisted(response_gen, self._state_store, identity)
            async for item in response_gen:
                if isinstance(item, ErrorResponse):
                    STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                    tally.observe(item)
                    await websocket.send_text(error_ws_frame(item))
                    tracker.chunk_sent(final=False)
                    continue
                if not isinstance(item, dict):
                    continue  # pragma: no cover - ResponseObject is unreachable; WS always forces stream=True
                for event in with_error_event(item):
                    STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                    await websocket.send_text(json.dumps(event))
                    tracker.chunk_sent(ending(event) is not None)
                tally.observe(item)
        except WebSocketDisconnect:
            left = True
        except Exception as exc:
            err = validation_error_of(exc)
            if err is not None:
                tally.fail(err, "validation_error")
            else:
                logger.exception("responses request %s failed over websocket", req_id)
                err = server_error()
                tally.fail(err, "unhandled")
        except BaseException:
            left = True
            raise
        finally:
            left = left or websocket.client_state == WebSocketState.DISCONNECTED
            tracker.finish(*tally.outcome(left))

        if err is not None:
            await websocket.send_text(error_ws_frame(err))
        if tally.error_type is not None or left:
            # Evict so a retry of the same previous_response_id gets a clean 404, not a replay of what broke it.
            if prev_id is not None:
                conn_cache.pop(prev_id, None)
            return

        if request.store is False and tally.end == "finished" and tally.response is not None:
            response_id = tally.response.get("id")
            if response_id:
                conn_cache[response_id] = turn.as_parent(tally.response)
                while len(conn_cache) > _WS_CONN_CACHE_MAX:
                    conn_cache.pop(next(iter(conn_cache)))

    @app.get("/v1/responses/{response_id}")
    async def get_response(
        self, response_id: str, raw_request: Request, stream: bool = False, starting_after: int = -1
    ):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        # Confirms existence/ownership up front, so an unknown id still 404s cleanly —
        # once a StreamingResponse starts, an in-loop miss can only end the stream quietly.
        record = await persistence.load_record(self._state_store, identity, response_id)
        if stream:
            return StreamingResponse(
                frame_sse(
                    background.tail_background_events(
                        self._state_store, identity, response_id, after_sequence=starting_after
                    )
                ),
                media_type="text/event-stream",
            )
        # Orphan detection: a dead drain task surfaces as `failed` here rather than hanging forever.
        record = await background.reconcile_staleness(self._state_store, identity, response_id, record)
        return JSONResponse(content=record["response"])

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        response = await background.cancel_background(self._state_store, identity, response_id)
        return JSONResponse(content=response)

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        # Read first: delete is idempotent by contract, so it alone can't tell an
        # unknown id from a real removal.
        await persistence.load_record(self._state_store, identity, response_id)
        # DELETE on an in-flight background run implies cancel: the run stops once it finds its record gone.
        await persistence.delete_record(self._state_store, identity, response_id)
        return JSONResponse(content={"id": response_id, "object": "response", "deleted": True})

    @app.get("/v1/responses/{response_id}/input_items")
    async def get_response_input_items(self, response_id: str, raw_request: Request):
        bind_request_id(random_uuid())
        identity = bind_identity(raw_request)
        # Chronological; OpenAI defaults to order=desc, which we don't support yet.
        items = await persistence.load_input_items(self._state_store, identity, response_id)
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
            items = as_input_items(request.input) if request.input is not None else []
            if request.previous_response_id is not None:
                history = await resolve_previous(self._state_store, call.identity, request.previous_response_id)
                items = [*history.items, *items]
            if not items:
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value, detail="cannot compact an empty conversation."
                )

            logger.info(
                "compact_response model=%s previous_response_id=%s items=%d",
                request.model,
                request.previous_response_id,
                len(items),
            )

            try:
                chat_request = build_summarization_request(request.model, items, request.instructions)
            except UnsupportedResponsesFeatureError as e:
                raise GatewayError.from_error(
                    create_error_response(str(e), err_type="invalid_request_error"), "validation_error"
                ) from None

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
