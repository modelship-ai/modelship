import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Annotated, Any, cast

import ray
from fastapi import FastAPI, Form, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from ray import serve
from ray.exceptions import RayActorError, RayTaskError
from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
from starlette.websockets import WebSocketState

from modelship.deploy import gateway_coordinator
from modelship.infer.infer_config import get_disconnect_registry
from modelship.infer.pipelines.relay import RealtimeFrame, RealtimeOpening
from modelship.logging import TRACE, configure_logging, get_logger
from modelship.metrics import (
    GATEWAY_RECONCILES_TOTAL,
    GATEWAY_WATCH_ERRORS_TOTAL,
    STREAM_CHUNKS_TOTAL,
    RequestTracker,
    stamp_gateway,
)
from modelship.openai.auth import resolve_identity
from modelship.openai.mcp import loop as mcp_loop
from modelship.openai.mcp.approvals import McpState
from modelship.openai.mcp.relay import run_on_mcp_app
from modelship.openai.protocol import (
    ERROR_SSE_PREFIX,
    TERMINAL_EVENT_TYPES,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompactRequest,
    EmbeddingRequest,
    EmbeddingResponse,
    ErrorResponse,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageVariationRequest,
    RawSpeechResponse,
    ResponseObject,
    ResponsesRequest,
    SpeechRequest,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionResponseVerbose,
    TranslationRequest,
    TranslationResponse,
    TranslationResponseVerbose,
    create_error_response,
    encode_error_sse,
    encode_sse_event,
    error_ws_frame,
    failure_event_from_frames,
    frame_sse,
    server_error,
    validation_error_from_cause,
)
from modelship.openai.protocol.responses.adapter import UnsupportedResponsesFeatureError
from modelship.openai.protocol.responses.streaming import RESPONSE_FAILED_SSE_PREFIX
from modelship.openai.realtime_relay import serve_relay
from modelship.openai.state.responses import mcp_listings_in
from modelship.openai.utils import affinity
from modelship.openai.utils import responses as responses_utils
from modelship.openai.utils.audio import transcript_render_plan
from modelship.state import get_state_store
from modelship.utils import random_uuid

logger = get_logger("api")

_DEFAULT_MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB
# Backoff before retrying the gateway watch loop after a transient coordinator error.
_WATCH_RETRY_S = 5.0
# Cap on a WS connection's local store:false turn cache; oldest entry evicted first.
_WS_CONN_CACHE_MAX = 16


@dataclass
class _WsCachedTurn:
    """One entry of a WebSocket connection's store:false turn cache: the items,
    MCP tool listings and approval state a cached turn carries into its next turn.
    The global state store never sees a store:false turn; this cache is its only
    record."""

    items: list[Any]
    mcp_listings: dict[str, dict]
    mcp: McpState


class PayloadSizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, max_bytes: int = _DEFAULT_MAX_BODY_BYTES):
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None and int(content_length) > self.max_bytes:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body too large (limit: {self.max_bytes} bytes)"},
            )
        return await call_next(request)


def build_app():
    # Runs at import time in both the driver process (binding the deployment) and
    # each replica process — before ModelshipAPI.__init__'s configure_logging() call
    # — so it must stay logging-free; ModelshipAPI.__init__ logs the outcome below instead.
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    max_body_bytes = int(os.environ.get("MSHIP_MAX_REQUEST_BODY_BYTES", _DEFAULT_MAX_BODY_BYTES))
    app.add_middleware(PayloadSizeLimitMiddleware, max_bytes=max_body_bytes)

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, exc: RequestValidationError):
        logger.warning("%s %s -> 422 validation error: %s", request.method, request.url.path, exc.errors())
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})

    @app.exception_handler(responses_utils.ResponsesApiError)
    async def log_responses_api_error(request: Request, exc: responses_utils.ResponsesApiError):
        # MRO-based lookup means this wins over the plain-HTTPException handler
        # below, rendering the full OpenAI error envelope instead of {"detail": ...}.
        logger.warning("%s %s -> %s: %s", request.method, request.url.path, exc.err._http_status, exc.err.error.message)
        return _error_response(exc.err)

    @app.exception_handler(HTTPException)
    async def log_http_exception(request: Request, exc: HTTPException):
        logger.warning("%s %s -> %s: %s", request.method, request.url.path, exc.status_code, exc.detail)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def log_unhandled_exception(request: Request, exc: Exception):
        from modelship.logging import request_id_var

        request_id_var.set(request_id_var.get() or random_uuid())
        logger.exception("%s %s -> 500: %s", request.method, request.url.path, exc)
        return _error_response(server_error())

    return app


app = build_app()


class OpenAiModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "modelship"


class OpenaiModelList(BaseModel):
    object: str = "list"
    data: list[OpenAiModelCard] = []


def _error_response(result: ErrorResponse) -> JSONResponse:
    return JSONResponse(content=result.model_dump(mode="json"), status_code=result._http_status)


def _as_error_response(exc: HTTPException) -> ErrorResponse:
    """*exc* in OpenAI's error shape, for a transport that sends errors as frames."""
    if isinstance(exc, responses_utils.ResponsesApiError):
        return exc.err
    return create_error_response(
        str(exc.detail),
        err_type="invalid_request_error" if exc.status_code < 500 else "api_error",
        status_code=exc.status_code,
    )


def _stream_error_chunk(endpoint: str, model: str, created_frame: Any, last_frame: Any) -> str:
    """SSE-encode a failure between chunks, after headers are already committed to 200
    — raising would just abort the connection with no body. Message is generic; details
    go to the server log instead. /v1/responses needs a typed terminal event rebuilt from
    the frames already sent; every other endpoint takes the bare `data:` error object."""
    error = server_error()
    if endpoint == "create_response":
        return encode_sse_event(failure_event_from_frames(created_frame, last_frame, error.error.message, model=model))
    return encode_error_sse(error)


def _is_failure_chunk(chunk: Any) -> bool:
    return isinstance(chunk, str) and chunk.startswith((ERROR_SSE_PREFIX, RESPONSE_FAILED_SSE_PREFIX))


_FINAL_SSE_PREFIXES = (
    "data: [DONE]",
    RESPONSE_FAILED_SSE_PREFIX,
    *(f"event: {kind}\n" for kind in TERMINAL_EVENT_TYPES),
)


def _is_final_chunk(chunk: Any) -> bool:
    return isinstance(chunk, str) and chunk.startswith(_FINAL_SSE_PREFIXES)


@contextlib.contextmanager
def _recorded(tracker: RequestTracker):
    try:
        yield
    except HTTPException as exc:
        tracker.finish("error", f"http_{exc.status_code}")
        raise
    except asyncio.CancelledError as exc:
        tracker.finish("cancelled", cause=exc)
        raise
    except BaseException as exc:
        tracker.finish("error", "unhandled", cause=exc)
        raise


class _HandleLink:
    """A realtime session's calls to its pipeline's app, every one routed on the session's key, so `StickyRouter`
    keeps them on the replica that took the first."""

    def __init__(self, handle: DeploymentHandle):
        self._handle = handle
        self._stream: DeploymentResponseGenerator | None = None

    def open(self, opening: RealtimeOpening) -> AsyncIterator[RealtimeFrame]:
        self._stream = cast(
            "DeploymentResponseGenerator[Any]",
            self._handle.realtime.options(stream=True, session_id=opening.key).remote(opening),
        )
        return self._stream

    async def send(self, key: str, frames: list[str | bytes]) -> bool:
        return await self._handle.realtime_event.options(session_id=key).remote(key, frames)

    async def leave(self, key: str) -> None:
        await self._handle.realtime_close.options(session_id=key).remote(key)

    async def stop(self) -> None:
        if self._stream is not None:
            self._stream.cancel()


@serve.deployment
@serve.ingress(app)
class ModelshipAPI:
    def __init__(self, gateway_name: str):
        # Set up modelship-formatted application loggers at the driver's level;
        # MSHIP_LOG_* are forwarded to this replica via runtime_env (see serve_utils).
        configure_logging()
        max_body_bytes = int(os.environ.get("MSHIP_MAX_REQUEST_BODY_BYTES", _DEFAULT_MAX_BODY_BYTES))
        logger.info("Request body limit: %.4g MiB", max_body_bytes / 1024**2)
        # model_name -> (app_name -> handle), keyed by app_name so _drop_apps can drop one deployment.
        self.models: dict[str, dict[str, DeploymentHandle]] = {}
        self.model_list: list[OpenAiModelCard] = []
        self.expected_models: list[str] = []
        # pipeline name -> {"config": raw pipeline, "app": its app, "ready": whether it can serve}
        self.pipelines: dict[str, dict] = {}
        # {"app", "ready"} of the gateway's MCP app; None before the first routing snapshot
        self.mcp: dict | None = None
        # the MCP app's handle, with its name
        self._mcp_handle: tuple[str, DeploymentHandle] | None = None
        # pipeline app name -> its handle
        self._pipeline_apps: dict[str, DeploymentHandle] = {}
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
        # Routing state is reconciled from the coordinator, the cluster-wide source
        # of truth — not pushed by the driver (a push hits only one replica). Each
        # replica runs a watch loop (started lazily on first request) that pulls a
        # snapshot whenever the coordinator's per-gateway generation advances, so
        # every replica — including restarted / autoscaled ones — converges.
        self._gen = 0  # last coordinator generation this replica reconciled to
        # the routing seq that snapshot came from, reported back with this replica's id on every poll
        self._routing_seq: int | None = None
        self._replica_id = serve.get_replica_context().replica_id.unique_id
        self._watch_task: asyncio.Task | None = None
        self._gateway_coord = None  # cached gateway-coordinator handle

    def _register_deployment(self, app_name: str, model_name: str) -> None:
        """Wire one deployment handle into the routing table. Raises if the app handle
        isn't resolvable yet (e.g. controller lag / app not ready) so the caller can
        retry this generation instead of skipping the model. Sync so the reconcile
        applies atomically."""
        handle = serve.get_app_handle(app_name)
        if model_name not in self.models:
            self.models[model_name] = {}
            self.model_list.append(OpenAiModelCard(id=model_name))
        self.models[model_name][app_name] = handle
        logger.info("Registered deployment: %s (model: %s)", app_name, model_name)

    def _drop_apps(self, app_names: list[str]) -> list[str]:
        """Drop the given deployment app names from the routing tables. The owning
        model is found by reverse lookup. When a model loses its last deployment its
        model entry and card are also dropped. Returns the names of fully-removed
        models."""
        removed_models: list[str] = []
        for app_name in app_names:
            model_name = next((m for m, handles in self.models.items() if app_name in handles), None)
            if model_name is None:
                continue
            handles = self.models[model_name]
            del handles[app_name]
            logger.info("Unregistered deployment: %s (model: %s)", app_name, model_name)
            if not handles:
                del self.models[model_name]
                self.model_list = [c for c in self.model_list if c.id != model_name]
                removed_models.append(model_name)
        return removed_models

    def _apply_routing(self, desired: dict[str, str]) -> None:
        """Reconcile the routing table to `desired` ({app_name: model_name}): add
        handles for newly-present apps and drop apps no longer present. Sync /
        await-free → atomic w.r.t. in-flight requests.

        Applies every app that can be registered (and any removals), then raises if
        any could not be. The caller leaves `_gen` unadvanced so the watch loop
        retries — re-pulling the latest snapshot — instead of skipping a model until
        the next unrelated deploy."""
        routed = {app for handles in self.models.values() for app in handles}

        failed: list[str] = []
        for app_name, model_name in desired.items():
            if app_name in routed:
                continue
            try:
                self._register_deployment(app_name, model_name)
            except Exception:
                logger.warning("gateway: deferring registration of %s (not ready yet)", app_name, exc_info=True)
                failed.append(app_name)

        stale = [app for app in routed if app not in desired]
        if stale:
            self._drop_apps(stale)

        if failed:
            raise RuntimeError(f"deployments not yet registerable: {failed}")

    def _apply_snapshot(self, snapshot: dict) -> None:
        """Apply a gateway coordinator routing snapshot to this replica (atomic mutation)."""
        new_gen = snapshot.get("generation", self._gen)
        # before the routes, which raise when an app isn't resolvable yet
        self.expected_models = list(snapshot.get("expected", []))
        self.pipelines = dict(snapshot.get("pipelines", {}))
        self.mcp = snapshot.get("mcp")
        self._apply_routing(snapshot.get("models", {}))
        self._gen = new_gen
        self._routing_seq = snapshot.get("routing")
        GATEWAY_RECONCILES_TOTAL.inc()

    def _coord(self):
        if self._gateway_coord is None:
            self._gateway_coord = gateway_coordinator.get_or_create_gateway_coordinator()
        return self._gateway_coord

    async def _coord_async(self):
        """Resolve (and cache) the gateway-coordinator handle without blocking the event
        loop. Cached fast path is a no-op; only after a reset (coordinator restart) does
        this do work, and get_or_create's synchronous GCS lookup can stall on a
        recovering GCS — so hop it to a thread to keep concurrent requests flowing."""
        if self._gateway_coord is None:
            self._gateway_coord = await asyncio.to_thread(gateway_coordinator.get_or_create_gateway_coordinator)
        return self._gateway_coord

    def _ensure_watching(self) -> None:
        """First-request hook: do one synchronous sync so this request isn't blocked
        on the loop's first tick, then start the background watch loop (once)."""
        if self._watch_task is not None:
            return
        self._sync_routing_blocking()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no running loop yet; a later in-loop call starts it
        self._watch_task = loop.create_task(self._watch_loop())

    def _sync_routing_blocking(self) -> bool:
        """One-shot synchronous reconcile (first request). Blocking ray.get is fine
        here — it runs at most once per request until the loop is established."""
        try:
            snapshot = cast(dict, ray.get(self._coord().get_routing.remote(self._gateway_name)))
        except Exception:
            self._gateway_coord = None  # re-resolve next time in case the handle went stale
            logger.debug("gateway: initial routing sync deferred; coordinator unavailable", exc_info=True)
            return False
        try:
            self._apply_snapshot(snapshot)
        except Exception:
            # A deployment isn't handle-able yet; defer to the watch loop rather than
            # failing the first request. The replica stays not-ready until it retries.
            logger.debug("gateway: initial routing apply deferred; deployment not ready", exc_info=True)
            return False
        return True

    async def _watch_loop(self) -> None:
        """Long-poll the coordinator and reconcile on every generation change. The
        await happens on the actor call; the reconcile mutation is await-free so it
        stays atomic w.r.t. in-flight requests."""
        while True:
            try:
                coord = await self._coord_async()
                gen = await coord.wait_for_change.remote(
                    self._gateway_name, self._gen, replica_id=self._replica_id, routing=self._routing_seq
                )
                if gen != self._gen:
                    snapshot = await coord.get_routing.remote(self._gateway_name)
                    self._apply_snapshot(snapshot)
            except asyncio.CancelledError:
                return
            except Exception:
                self._gateway_coord = None
                GATEWAY_WATCH_ERRORS_TOTAL.inc()
                logger.debug("gateway: watch iteration failed; retrying", exc_info=True)
                await asyncio.sleep(_WATCH_RETRY_S)

    async def __del__(self):
        task = getattr(self, "_watch_task", None)
        if task is not None and not task.done():
            task.cancel()
        # Serve calls this once the replica's requests drain, and kills it after graceful_shutdown_timeout_s.
        if background := list(getattr(self, "_background_tasks", ())):
            logger.info("gateway: waiting for %d background response(s) before this replica stops", len(background))
            await asyncio.gather(*background, return_exceptions=True)

    async def list_deployments(self) -> dict[str, list[str]]:
        """Return model_name -> list of deployment app_names currently registered."""
        return {model_name: list(handles.keys()) for model_name, handles in self.models.items()}

    @staticmethod
    def _set_request_id(request_id: str) -> None:
        from modelship.logging import request_id_var

        request_id_var.set(request_id)

    @staticmethod
    def _set_identity(raw_request: Request | WebSocket) -> str:
        from modelship.logging import identity_tier_var, identity_var

        identity, tier = resolve_identity(raw_request)
        identity_var.set(identity)
        identity_tier_var.set(tier)
        return identity

    def _get_handle(self, model_name: str | None, tracker: RequestTracker) -> DeploymentHandle:
        self._ensure_watching()
        if model_name is None or model_name not in self.models:
            if model_name in self.expected_models:
                tracker.finish("error", "model_not_ready")
                raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="model not ready")
            tracker.model = ""
            tracker.finish("error", "model_not_found")
            raise HTTPException(status_code=HTTPStatus.NOT_FOUND.value, detail="model not found")
        # The gateway coordinator's table maps each model to one app.
        return next(reversed(self.models[model_name].values()))

    def _configured_mcp(self, model: str | None) -> list[str]:
        """The configured MCP servers *model* selects, from the routing version."""
        return list(((self.mcp or {}).get("servers") or {}).get(model or "", []))

    def _runs_on_mcp_app(self, request: ResponsesRequest) -> bool:
        """Whether the MCP app runs *request*: it has `mcp` tools, or its model selects configured servers."""
        return mcp_loop.wants_mcp(request) or bool(self._configured_mcp(request.model))

    def _mcp_labels(self, request: ResponsesRequest) -> set[str]:
        """The MCP servers an approval in *request* may answer for: the client's and its model's configured ones."""
        return mcp_loop.mcp_labels(request) | set(self._configured_mcp(request.model))

    def _mcp_app(self, tracker: RequestTracker) -> DeploymentHandle:
        """The handle of the gateway's MCP app, which runs every request with `mcp` tools; 503 while it isn't
        ready. Ready at zero replicas too: the request then waits for one to start."""
        route = self.mcp
        if route is None or not route["ready"]:
            tracker.finish("error", "mcp_not_ready")
            raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="mcp not ready")
        if self._mcp_handle is None or self._mcp_handle[0] != route["app"]:
            try:
                self._mcp_handle = (route["app"], serve.get_app_handle(route["app"]))
            except Exception:
                logger.warning("MCP app %s isn't reachable yet", route["app"], exc_info=True)
                tracker.finish("error", "mcp_not_ready")
                raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="mcp not ready") from None
        return self._mcp_handle[1]

    async def _await_first(self, response_gen, model: str) -> tuple[Any, str | None]:
        """Await *response_gen*'s first item, translating a Ray-boundary failure into
        a clean 4xx/5xx ``JSONResponse``. Shared by ``_handle_response`` and
        ``compact_response``."""
        try:
            return await response_gen.__anext__(), None
        except RayTaskError as e:
            cause = e.cause if isinstance(e.cause, BaseException) else None
            if isinstance(cause, ValueError):
                logger.info("Validation error for model=%s: %s", model, cause)
                return _error_response(validation_error_from_cause(cause)), "validation_error"
            logger.exception("Initial response generation failed for model=%s", model)
            return _error_response(server_error()), "unhandled"
        except Exception:
            # Catch failures during initial generator creation or the very first yield
            logger.exception("Initial response generation failed for model=%s", model)
            return _error_response(server_error()), "unhandled"

    async def _handle_response(
        self,
        response_gen,
        tracker: RequestTracker,
        stream_media_type: str = "text/event-stream",
        render: Callable[..., Response | ErrorResponse] | None = None,
    ):
        model, endpoint = tracker.model, tracker.operation
        first, error_type = await self._await_first(response_gen, model)
        if error_type is not None:
            tracker.finish("error", error_type)
            return first

        if isinstance(first, ErrorResponse):
            tracker.finish("error", "inference_error")
            logger.info(
                "Inference error endpoint=%s model=%s type=%s code=%s param=%s message=%.200s",
                endpoint,
                model,
                first.error.type,
                first.error.code,
                first.error.param,
                first.error.message,
            )
            return _error_response(first)

        if isinstance(first, Response):
            tracker.finish("ok")
            return first

        if isinstance(first, RawSpeechResponse):
            tracker.finish("ok")
            return Response(content=first.audio, media_type=first.media_type)

        if isinstance(
            first,
            ChatCompletionResponse
            | ResponseObject
            | EmbeddingResponse
            | TranscriptionResponse
            | TranscriptionResponseVerbose
            | TranslationResponse
            | TranslationResponseVerbose
            | ImageGenerationResponse,
        ):
            if render is not None:
                rendered = render(first)
                if isinstance(rendered, ErrorResponse):
                    tracker.finish("error", "invalid_request")
                    return _error_response(rendered)
                tracker.finish("ok")
                return rendered
            tracker.finish("ok")
            return JSONResponse(content=first.model_dump(mode="json"))

        # streaming — first chunk already consumed, chain it back
        async def _stream():
            # Held for _stream_error_chunk: opening frame carries the Responses
            # envelope, last one the sequence number. Parsed only on the error path.
            last = first
            status, error_type, cause = "ok", None, None
            try:
                STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                if _is_failure_chunk(first):
                    status, error_type = "error", "stream_error"
                tracker.chunk_sent(_is_final_chunk(first))
                yield first
                async for chunk in response_gen:
                    STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                    if _is_failure_chunk(chunk):
                        status, error_type = "error", "stream_error"
                    last = chunk
                    tracker.chunk_sent(_is_final_chunk(chunk))
                    yield chunk
            except Exception as exc:
                status, error_type, cause = "error", "stream_error", exc
                logger.exception("stream failed mid-response endpoint=%s model=%s", endpoint, model)
                error_chunk = _stream_error_chunk(endpoint, model, first, last)
                tracker.chunk_sent(_is_final_chunk(error_chunk))
                yield error_chunk
                tracker.chunk_sent(final=True)
                yield "data: [DONE]\n\n"
            except BaseException as exc:
                cause = exc
                if status == "ok":
                    status, error_type = "cancelled", None
                raise
            finally:
                tracker.finish(status, error_type, cause)

        return StreamingResponse(content=_stream(), media_type=stream_media_type)

    async def check_health(self) -> None:
        # Serve calls this periodically, so an idle replica still polls and reports its routing seq.
        self._ensure_watching()

    @app.get("/health")
    async def health(self):
        return {
            "status": "ok",
            "uptime_s": round(time.time() - self._started_at, 1),
        }

    def _readyz_body(self) -> dict:
        self._ensure_watching()
        expected = list(self.expected_models)
        pending = [m for m in expected if m not in self.models] if expected else []
        ready = bool(expected) and len(pending) == 0
        return {
            "status": "ok",
            "ready": ready,
            "uptime_s": round(time.time() - self._started_at, 1),
            "models_loaded": sorted(self.models.keys()),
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
        self._ensure_watching()
        return OpenaiModelList(data=self.model_list + self._pipeline_cards())

    @app.get("/v1/models/{model}", response_model=OpenAiModelCard)
    async def model_info(self, model: str) -> OpenAiModelCard:
        self._ensure_watching()
        for card in self.model_list + self._pipeline_cards():
            if card.id == model:
                return card
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND.value, detail="model not found")

    def _pipeline_cards(self) -> list[OpenAiModelCard]:
        """A card for each pipeline whose app can serve; clients pass an assistant's name to /v1/realtime."""
        return [
            OpenAiModelCard(id=name, owned_by="modelship-pipeline")
            for name, pipeline in sorted(self.pipelines.items())
            if pipeline["ready"]
        ]

    @app.websocket("/v1/realtime")
    async def realtime_ws(self, websocket: WebSocket):
        """OpenAI Realtime over WebSocket, relayed to an assistant pipeline: `/v1/realtime?model=<pipeline>`.
        Experimental."""
        self._ensure_watching()
        identity = self._set_identity(websocket)
        await serve_relay(websocket, self.pipelines, self._pipeline_link, dict(websocket.headers), identity)

    def _pipeline_link(self, pipeline: str) -> _HandleLink | None:
        """A session's link to *pipeline*'s app, while the routing table has it ready."""
        route = self.pipelines.get(pipeline)
        app_name = route["app"] if route is not None and route["ready"] else None
        if app_name is None:
            return None
        handle = self._pipeline_apps.get(app_name)
        if handle is None:
            try:
                handle = serve.get_app_handle(app_name)
            except Exception:
                logger.warning("Pipeline %s: app %s isn't reachable yet", pipeline, app_name, exc_info=True)
                return None
            # one handle per app the table names now
            live = {route["app"] for route in self.pipelines.values()}
            self._pipeline_apps = {name: kept for name, kept in self._pipeline_apps.items() if name in live}
            self._pipeline_apps[app_name] = handle
        return _HandleLink(handle)

    @app.post("/v1/chat/completions")
    async def create_chat_completion(self, request: ChatCompletionRequest, raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model or ""
        tracker = RequestTracker(model, "create_chat_completion")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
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
                model,
                len(request.messages),
                request.stream,
                request.max_tokens,
            )
            logger.log(TRACE, "chat_completion full request: %s", request.model_dump_json())
            response_gen = handle.generate.options(stream=True, session_id=affinity.chat_key(request, identity)).remote(
                request, headers, None, req_id, identity
            )
            return await self._handle_response(response_gen, tracker)

    @app.post("/v1/responses")
    async def create_response(self, request: ResponsesRequest, raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model or ""
        tracker = RequestTracker(model, "create_response")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)

            if request.background and request.store is False:
                raise responses_utils.background_store_false_error()

            # Resolve conversation history here, before the Ray hop: the loader only ever
            # sees a flat `input`, and a store outage fails the request before any GPU
            # work starts. Costs nothing when previous_response_id is unset.
            input_items_for_turn = responses_utils.as_input_items(request.input)
            parent = None
            context = mcp_loop.McpLoopContext()
            if request.previous_response_id is not None:
                history = await responses_utils.resolve_previous(
                    self._state_store, identity, request.previous_response_id
                )
                request.input = [*history.items, *input_items_for_turn]
                parent = history.position
                context = mcp_loop.McpLoopContext(
                    mcp_listings=history.mcp_listings,
                    state=history.mcp,
                    approvals=responses_utils.resume_from(history.mcp, input_items_for_turn, self._mcp_labels(request)),
                )
            # after every check of the request itself, so the MCP app's readiness never hides a request error
            mcp_app = self._mcp_app(tracker) if self._runs_on_mcp_app(request) else None

            logger.info(
                "responses model=%s input_items=%s max_output_tokens=%s stream=%s store=%s previous_response_id=%s"
                " background=%s",
                model,
                1 if isinstance(request.input, str) else len(request.input),
                request.max_output_tokens,
                bool(request.stream),
                request.store is not False,
                request.previous_response_id,
                bool(request.background),
            )

            if request.background:
                # Captured before run_background forces request.stream=True on its own copy.
                wants_stream = bool(request.stream)
                response_dict = await responses_utils.start_background(
                    self._state_store, identity, request, req_id, parent, input_items_for_turn, context.next_state()
                )
                task = asyncio.ensure_future(
                    responses_utils.run_background(
                        handle,
                        mcp_app,
                        request,
                        headers,
                        req_id,
                        identity,
                        store=self._state_store,
                        response_id=response_dict["id"],
                        tracker=tracker,
                        stream_buffer=wants_stream,
                        context=context,
                    )
                )
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
                if wants_stream:
                    return StreamingResponse(
                        frame_sse(
                            responses_utils.tail_background_events(self._state_store, identity, response_dict["id"])
                        ),
                        media_type="text/event-stream",
                    )
                return JSONResponse(content=response_dict, status_code=200)

            if mcp_app is not None:
                response_gen = run_on_mcp_app(mcp_app, handle, request, context, headers, None, req_id, identity)
            else:
                # Under stream=True the remote() result is an async-iterable
                # DeploymentResponseGenerator; Ray's stub widens it to a union because it
                # doesn't overload on the stream literal, so narrow it explicitly.
                response_gen = cast(
                    "DeploymentResponseGenerator[Any]",
                    handle.respond.options(stream=True, session_id=affinity.responses_key(request, identity)).remote(
                        request, headers, None, req_id, identity
                    ),
                )
            if request.store is not False:
                response_gen = responses_utils.persist_response(
                    response_gen,
                    self._state_store,
                    identity=identity,
                    parent=parent,
                    input_items=input_items_for_turn,
                    mcp_state=context.next_state,
                )
            # SSE-frame + [DONE] happen here, after persistence, so persist_response still sees plain event dicts.
            response_gen = frame_sse(response_gen)
            return await self._handle_response(response_gen, tracker)

    @app.websocket("/v1/responses")
    async def responses_ws(self, websocket: WebSocket):
        """WebSocket transport for ``/v1/responses``: one socket, many sequential
        turns. Each frame in is a `{"type": "response.create", ...}` body; each
        frame out is one raw event dict (`json.dumps`d, no SSE framing, no `[DONE]`).
        """
        await websocket.accept()
        identity = self._set_identity(websocket)
        headers = dict(websocket.headers)
        conn_cache: dict[str, _WsCachedTurn] = {}
        registry = get_disconnect_registry()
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
                if current_req_id is not None:
                    try:
                        await registry.set.remote(current_req_id)
                    except RayActorError:
                        logger.warning("Disconnect registry unavailable; lost WS disconnect for %s", current_req_id)
                # The registry stops a model call; a turn waiting on anything else, an MCP tool call, stops only
                # when cancelled.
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
                    self._run_ws_turn(websocket, identity, headers, raw, conn_cache, registry, current_req_id)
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
        conn_cache: dict[str, _WsCachedTurn],
        registry: Any,
        req_id: str,
    ) -> None:
        """Run one `response.create` turn to completion. Never raises back into the
        socket loop — any failure is sent as an error frame instead, so one bad turn
        never kills the connection."""
        self._set_request_id(req_id)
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
            await websocket.send_text(error_ws_frame(responses_utils.responses_validation_error(exc)))
            return
        request.stream = True
        model = request.model or ""
        tracker.model = model

        try:
            handle = self._get_handle(request.model, tracker)
        except HTTPException as exc:
            await websocket.send_text(error_ws_frame(_as_error_response(exc)))
            return

        prev_id = request.previous_response_id
        new_input_items = responses_utils.as_input_items(request.input) if request.input is not None else []
        parent = None
        mcp_listings: dict[str, dict] = {}
        state = McpState()
        # A cached store:false parent isn't in the global store; a turn continuing
        # from it stores the whole conversation.
        stored_input_items = new_input_items
        try:
            if prev_id is not None and prev_id in conn_cache:
                # A turn this socket itself produced with store:false.
                cached = conn_cache[prev_id]
                request.input = [*cached.items, *new_input_items]
                mcp_listings = cached.mcp_listings
                state = cached.mcp
                stored_input_items = request.input
            elif prev_id is not None:
                history = await responses_utils.resolve_previous(self._state_store, identity, prev_id)
                request.input = [*history.items, *new_input_items]
                parent = history.position
                mcp_listings = history.mcp_listings
                state = history.mcp
            context = mcp_loop.McpLoopContext(
                mcp_listings=mcp_listings,
                state=state,
                approvals=responses_utils.resume_from(state, new_input_items, self._mcp_labels(request)),
            )
        except responses_utils.ResponsesApiError as exc:
            tracker.finish("error", f"http_{exc.status_code}")
            await websocket.send_text(error_ws_frame(exc.err))
            return
        # after every check of the request itself, so the MCP app's readiness never hides a request error
        try:
            mcp_app = self._mcp_app(tracker) if self._runs_on_mcp_app(request) else None
        except HTTPException as exc:
            await websocket.send_text(error_ws_frame(_as_error_response(exc)))
            return

        status, error_type = "ok", None
        err: ErrorResponse | None = None
        terminal_response: dict[str, Any] | None = None
        try:
            if mcp_app is not None:
                response_gen = run_on_mcp_app(mcp_app, handle, request, context, headers, registry, req_id, identity)
            else:
                response_gen = cast(
                    "DeploymentResponseGenerator[Any]",
                    handle.respond.options(stream=True, session_id=affinity.responses_key(request, identity)).remote(
                        request, headers, registry, req_id, identity
                    ),
                )
            if request.store is not False:
                # Same helper HTTP uses — persists before yielding, so a store
                # failure can still flip the terminal event to response.failed.
                response_gen = responses_utils.persist_response(
                    response_gen,
                    self._state_store,
                    identity=identity,
                    parent=parent,
                    input_items=stored_input_items,
                    mcp_state=context.next_state,
                )
            async for item in response_gen:
                STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                if isinstance(item, ErrorResponse):
                    status, error_type = "error", "inference_error"
                    await websocket.send_text(error_ws_frame(item))
                    tracker.chunk_sent(final=False)
                    continue
                if not isinstance(item, dict):
                    continue  # pragma: no cover - ResponseObject is unreachable; WS always forces stream=True
                await websocket.send_text(json.dumps(item))
                event_type = item.get("type")
                tracker.chunk_sent(event_type == "response.failed" or event_type in TERMINAL_EVENT_TYPES)
                if event_type == "response.failed":
                    status, error_type = "error", "stream_error"
                elif event_type in TERMINAL_EVENT_TYPES:
                    terminal_response = item.get("response")
        except WebSocketDisconnect:
            if status == "ok":
                status, error_type = "cancelled", None
        except RayTaskError as exc:
            cause = exc.cause if isinstance(exc.cause, BaseException) else None
            if isinstance(cause, ValueError):
                status, error_type = "error", "validation_error"
                err = validation_error_from_cause(cause)
            else:
                logger.exception("responses request %s failed over websocket", req_id)
                status, error_type = "error", "unhandled"
                err = server_error()
        except Exception:
            logger.exception("responses request %s failed over websocket", req_id)
            status, error_type = "error", "unhandled"
            err = server_error()
        except BaseException:
            if status == "ok":
                status, error_type = "cancelled", None
            raise
        finally:
            if status == "ok" and websocket.client_state == WebSocketState.DISCONNECTED:
                status, error_type = "cancelled", None
            tracker.finish(status, error_type)

        if err is not None:
            await websocket.send_text(error_ws_frame(err))
        if status != "ok":
            # Evict so a retry of the same previous_response_id gets a clean 404, not a replay of what broke it.
            if prev_id is not None:
                conn_cache.pop(prev_id, None)
            return

        if request.store is False and terminal_response is not None:
            response_id = terminal_response.get("id")
            if response_id:
                conn_cache[response_id] = _WsCachedTurn(
                    items=[*responses_utils.as_input_items(request.input), *(terminal_response.get("output") or [])],
                    mcp_listings={
                        label: listing
                        for label, listing in {
                            **mcp_listings,
                            **mcp_listings_in(terminal_response, context.configured),
                        }.items()
                        if listing is not None
                    },
                    mcp=context.next_state(),
                )
                while len(conn_cache) > _WS_CONN_CACHE_MAX:
                    conn_cache.pop(next(iter(conn_cache)))

    @app.get("/v1/responses/{response_id}")
    async def get_response(
        self, response_id: str, raw_request: Request, stream: bool = False, starting_after: int = -1
    ):
        self._set_request_id(random_uuid())
        identity = self._set_identity(raw_request)
        # Confirms existence/ownership up front, so an unknown id still 404s cleanly —
        # once a StreamingResponse starts, an in-loop miss can only end the stream quietly.
        record = await responses_utils.load_record(self._state_store, identity, response_id)
        if stream:
            return StreamingResponse(
                frame_sse(
                    responses_utils.tail_background_events(
                        self._state_store, identity, response_id, after_sequence=starting_after
                    )
                ),
                media_type="text/event-stream",
            )
        # Orphan detection: a dead drain task surfaces as `failed` here rather than hanging forever.
        record = await responses_utils.reconcile_staleness(self._state_store, identity, response_id, record)
        return JSONResponse(content=record["response"])

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(self, response_id: str, raw_request: Request):
        self._set_request_id(random_uuid())
        identity = self._set_identity(raw_request)
        response = await responses_utils.cancel_background(self._state_store, identity, response_id)
        return JSONResponse(content=response)

    @app.delete("/v1/responses/{response_id}")
    async def delete_response(self, response_id: str, raw_request: Request):
        self._set_request_id(random_uuid())
        identity = self._set_identity(raw_request)
        # Read first: delete is idempotent by contract, so it alone can't tell an
        # unknown id from a real removal.
        record = await responses_utils.load_record(self._state_store, identity, response_id)
        # DELETE on an in-flight background run implies cancel.
        await responses_utils.signal_background_cancel_if_in_progress(identity, response_id, record)
        await responses_utils.delete_record(self._state_store, identity, response_id)
        return JSONResponse(content={"id": response_id, "object": "response", "deleted": True})

    @app.get("/v1/responses/{response_id}/input_items")
    async def get_response_input_items(self, response_id: str, raw_request: Request):
        self._set_request_id(random_uuid())
        identity = self._set_identity(raw_request)
        # Chronological; OpenAI defaults to order=desc, which we don't support yet.
        items = await responses_utils.load_input_items(self._state_store, identity, response_id)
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
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model
        tracker = RequestTracker(model, "compact_response")
        with _recorded(tracker):
            handle = self._get_handle(model, tracker)
            headers = dict(raw_request.headers)

            items = responses_utils.as_input_items(request.input) if request.input is not None else []
            if request.previous_response_id is not None:
                history = await responses_utils.resolve_previous(
                    self._state_store, identity, request.previous_response_id
                )
                items = [*history.items, *items]
            if not items:
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value, detail="cannot compact an empty conversation."
                )

            logger.info(
                "compact_response model=%s previous_response_id=%s items=%d",
                model,
                request.previous_response_id,
                len(items),
            )

            try:
                chat_request = responses_utils.build_summarization_request(model, items, request.instructions)
            except UnsupportedResponsesFeatureError as e:
                tracker.finish("error", "validation_error")
                return _error_response(create_error_response(str(e), err_type="invalid_request_error"))

            async def _summarize(chat_request: ChatCompletionRequest):
                response_gen = handle.generate.options(
                    stream=True, session_id=affinity.chat_key(chat_request, identity)
                ).remote(chat_request, headers, None, req_id, identity)
                first, error_type = await self._await_first(response_gen, model)
                if not isinstance(first, ErrorResponse):
                    return first, error_type
                logger.info(
                    "Inference error endpoint=%s model=%s type=%s code=%s param=%s message=%.200s",
                    tracker.operation,
                    model,
                    first.error.type,
                    first.error.code,
                    first.error.param,
                    first.error.message,
                )
                return _error_response(first), "inference_error"

            first, error_type = await _summarize(chat_request)
            if isinstance(first, JSONResponse) and first.status_code == HTTPStatus.BAD_REQUEST:
                first, error_type = await _summarize(chat_request.model_copy(update={"reasoning_effort": None}))
            if isinstance(first, JSONResponse):
                tracker.finish("error", error_type)
                return first

            assert isinstance(first, ChatCompletionResponse)
            summary_text = first.choices[0].message.content or ""
            summary_items = [{"type": "message", "role": "assistant", "content": summary_text}]
            resource = responses_utils.build_compaction(summary_items=summary_items, usage=first.usage)
            tracker.finish("ok")
            return JSONResponse(content=resource.model_dump(mode="json"))

    @app.post("/v1/embeddings")
    async def create_embeddings(self, request: EmbeddingRequest, raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model or ""
        tracker = RequestTracker(model, "create_embeddings")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            logger.info("embeddings model=%s", model)
            response_gen = handle.embed.options(stream=True).remote(request, headers, None, req_id, identity)
            return await self._handle_response(response_gen, tracker)

    @app.post("/v1/audio/transcriptions")
    async def create_transcriptions(self, request: Annotated[TranscriptionRequest, Form()], raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model or ""
        tracker = RequestTracker(model, "create_transcriptions")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            logger.info("transcription model=%s", model)
            if request.stream and request.response_format in ("srt", "vtt", "verbose_json"):
                tracker.finish("error", "http_400")
                return _error_response(
                    create_error_response(
                        f"response_format `{request.response_format}` cannot be streamed; "
                        "drop `stream` to receive the document body",
                        err_type="invalid_request_error",
                    )
                )
            internal_format, render = transcript_render_plan(request.response_format, model)
            # Read audio bytes before crossing process boundary — UploadFile is not serializable.
            # The bytes are passed separately; the request is reconstructed without the file field.
            try:
                audio_data = await request.file.read()
            finally:
                await request.file.close()
            dump = request.model_dump(exclude={"file"})
            dump["response_format"] = internal_format
            request_no_file = TranscriptionRequest.model_construct(**dump)
            response_gen = handle.transcribe.options(stream=True).remote(
                audio_data, request_no_file, headers, None, req_id, identity
            )
            return await self._handle_response(response_gen, tracker, render=render)

    @app.post("/v1/audio/translations")
    async def create_translations(self, request: Annotated[TranslationRequest, Form()], raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        model = request.model or ""
        tracker = RequestTracker(model, "create_translations")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            logger.info("translation model=%s", model)
            if request.stream and request.response_format in ("srt", "vtt", "verbose_json"):
                tracker.finish("error", "http_400")
                return _error_response(
                    create_error_response(
                        f"response_format `{request.response_format}` cannot be streamed; "
                        "drop `stream` to receive the document body",
                        err_type="invalid_request_error",
                    )
                )
            internal_format, render = transcript_render_plan(request.response_format, model)
            # Read audio bytes before crossing process boundary — UploadFile is not serializable.
            # The bytes are passed separately; the request is reconstructed without the file field.
            try:
                audio_data = await request.file.read()
            finally:
                await request.file.close()
            dump = request.model_dump(exclude={"file"})
            dump["response_format"] = internal_format
            request_no_file = TranslationRequest.model_construct(**dump)
            response_gen = handle.translate.options(stream=True).remote(
                audio_data, request_no_file, headers, None, req_id, identity
            )
            return await self._handle_response(response_gen, tracker, render=render)

    @app.post("/v1/audio/speech")
    async def create_speech(self, request: SpeechRequest, raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        logger.info("speech model=%s voice=%s format=%s", request.model, request.voice, request.response_format)
        logger.log(TRACE, "speech full request: %s", request.model_dump_json())
        tracker = RequestTracker(request.model, "create_speech")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            response_gen = handle.speak.options(stream=True).remote(request, headers, None, req_id, identity)
            return await self._handle_response(response_gen, tracker)

    @app.post("/v1/images/generations")
    async def create_image(self, request: ImageGenerationRequest, raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        logger.info(
            "image_generation model=%s prompt=%r n=%d size=%s", request.model, request.prompt, request.n, request.size
        )
        tracker = RequestTracker(request.model, "create_image")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            response_gen = handle.imagine.options(stream=True).remote(request, headers, None, req_id, identity)
            return await self._handle_response(response_gen, tracker)

    @app.post("/v1/images/edits")
    async def create_image_edit(self, request: Annotated[ImageEditRequest, Form()], raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        logger.info(
            "image_edit model=%s prompt=%r n=%d size=%s mask=%s",
            request.model,
            request.prompt,
            request.n,
            request.size,
            request.mask is not None,
        )
        tracker = RequestTracker(request.model, "create_image_edit")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            # Read image bytes before crossing the process boundary — UploadFile is not serializable.
            # The bytes are passed separately; the request is reconstructed without the file fields.
            # `image` is Optional on the model (to accept the `image[]` alias) but the validator
            # guarantees it is set post-validation.
            assert request.image is not None
            try:
                image_data = await request.image.read()
                mask_data = await request.mask.read() if request.mask is not None else None
            finally:
                await request.image.close()
                if request.mask is not None:
                    await request.mask.close()
            request_no_file = ImageEditRequest.model_construct(**request.model_dump(exclude={"image", "mask"}))
            response_gen = handle.edit_image.options(stream=True).remote(
                image_data, mask_data, request_no_file, headers, None, req_id, identity
            )
            return await self._handle_response(response_gen, tracker)

    @app.post("/v1/images/variations")
    async def create_image_variation(self, request: Annotated[ImageVariationRequest, Form()], raw_request: Request):
        req_id = random_uuid()
        self._set_request_id(req_id)
        identity = self._set_identity(raw_request)
        logger.info("image_variation model=%s n=%d size=%s", request.model, request.n, request.size)
        tracker = RequestTracker(request.model, "create_image_variation")
        with _recorded(tracker):
            handle = self._get_handle(request.model, tracker)
            headers = dict(raw_request.headers)
            # Read image bytes before crossing the process boundary — UploadFile is not serializable.
            # `image` is Optional on the model (to accept the `image[]` alias) but the validator
            # guarantees it is set post-validation.
            assert request.image is not None
            try:
                image_data = await request.image.read()
            finally:
                await request.image.close()
            request_no_file = ImageVariationRequest.model_construct(**request.model_dump(exclude={"image"}))
            response_gen = handle.vary_image.options(stream=True).remote(
                image_data, request_no_file, headers, None, req_id, identity
            )
            return await self._handle_response(response_gen, tracker)
