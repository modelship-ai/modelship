"""The ``/v1/responses`` WebSocket transport (:class:`ResponsesSocket`): one socket, many sequential turns. Each frame
in is a ``{"type": "response.create", ...}`` body; each frame out is one raw event dict, ``json.dumps``-ed with no SSE
framing and no ``[DONE]``. A turn's failure is sent as an error frame, so one bad turn never closes the socket."""

from __future__ import annotations

import asyncio
import contextlib
import json

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.websockets import WebSocketState

from modelship.deploy.routes import GatewayRoutes
from modelship.infer.callers import callers_from_here
from modelship.infer.infer_config import CallContext
from modelship.logging import get_logger
from modelship.metrics import STREAM_CHUNKS_TOTAL, RequestTracker
from modelship.openai.gateway_call import GatewayError, bind_request_id, model_handle, recorded
from modelship.openai.protocol import (
    ErrorResponse,
    ResponsesRequest,
    create_error_response,
    error_ws_frame,
    server_error,
)
from modelship.openai.protocol.responses.streaming import ending, with_error_event
from modelship.openai.replies import as_error_response
from modelship.openai.responses.history import CachedHistory, StoreHistory
from modelship.openai.responses.targets import TurnTarget, TurnTargets
from modelship.openai.responses.turn import ResponsesTurn, TurnOutcome
from modelship.openai.state import responses as responses_state
from modelship.openai.utils.openai_errors import first_problem
from modelship.openai.utils.remote_stream import validation_error_of
from modelship.state import StateStore
from modelship.utils import random_uuid

logger = get_logger("openai.responses.websocket")

# Cap on a connection's cache of its store:false turns; oldest entry evicted first.
_CACHE_MAX = 16

# Not meaningful on an always-streaming transport; dropped so extra="allow" doesn't pass them through.
_DROPPED_FIELDS = ("type", "stream", "stream_options", "background")


class ResponsesSocket:
    """One client's accepted ``/v1/responses`` WebSocket, from its first frame until it closes. A turn that isn't
    stored is cached here, so the connection's next turn can continue it."""

    def __init__(
        self, websocket: WebSocket, identity: str, store: StateStore, routes: GatewayRoutes, targets: TurnTargets
    ):
        self._websocket = websocket
        self._identity = identity
        self._headers = dict(websocket.headers)
        self._store = store
        self._routes = routes
        self._targets = targets
        # the conversations of this connection's store:false turns, by response id
        self.cache: dict[str, responses_state.History] = {}

    async def run(self) -> None:
        """Runs the client's turns one at a time until it closes the socket, which cancels the turn in progress."""
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        current: asyncio.Future[None] | None = None
        client_left = False

        async def read() -> None:
            # Only one coroutine may call websocket.receive() at a time, so a single
            # reader task queues frames — this also lets it catch a mid-turn disconnect.
            nonlocal client_left
            try:
                while True:
                    await queue.put(await self._websocket.receive_text())
            except WebSocketDisconnect:
                client_left = True
                # cancelling the turn closes its stream, which cancels the call behind it
                if current is not None:
                    current.cancel()
                await queue.put(None)

        reader = asyncio.ensure_future(read())
        try:
            while (raw := await queue.get()) is not None:
                current = asyncio.ensure_future(self.turn(raw, random_uuid()))
                try:
                    await current
                except asyncio.CancelledError:
                    if not client_left:
                        raise
                    return
                finally:
                    current = None
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader

    async def turn(self, raw: str, request_id: str) -> None:
        """Runs the `response.create` turn *raw* to its end, sending its events as they come."""
        bind_request_id(request_id)
        tracker = RequestTracker("", "create_response_ws")
        try:
            with recorded(tracker):
                request = _parse(raw)
                tracker.model = request.model or ""
                model = await model_handle(self._routes, request.model, tracker)
                turn = await ResponsesTurn.prepare(
                    request,
                    CachedHistory(self.cache, StoreHistory(self._store, self._identity)),
                    self._targets.mcp_labels(request),
                )
                target = self._targets.for_request(request, model)
        except GatewayError as exc:
            await self._websocket.send_text(error_ws_frame(as_error_response(exc)))
            return
        await self._stream(turn, target, tracker, request_id)

    async def _stream(self, turn: ResponsesTurn, target: TurnTarget, tracker: RequestTracker, request_id: str) -> None:
        """Sends *turn*'s events from *target*, records how it ended on *tracker*, and caches or evicts its
        conversation."""
        request = turn.request
        model = request.model or ""
        outcome = TurnOutcome()
        left = False
        err: ErrorResponse | None = None
        try:
            events = target.events(turn, CallContext(self._headers, request_id, self._identity, callers_from_here()))
            if request.store is not False:
                # Same helper HTTP uses — persists before yielding, so a store
                # failure can still flip the terminal event to response.failed.
                events = turn.persisted(events, self._store, self._identity)
            async for item in events:
                if isinstance(item, ErrorResponse):
                    STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                    outcome.observe(item)
                    await self._websocket.send_text(error_ws_frame(item))
                    tracker.chunk_sent(final=False)
                    continue
                if not isinstance(item, dict):
                    continue  # pragma: no cover - ResponseObject is unreachable; WS always forces stream=True
                for event in with_error_event(item):
                    STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
                    await self._websocket.send_text(json.dumps(event))
                    tracker.chunk_sent(ending(event) is not None)
                outcome.observe(item)
        except WebSocketDisconnect:
            left = True
        except Exception as exc:
            err = validation_error_of(exc)
            if err is not None:
                outcome.fail(err, "validation_error")
            else:
                logger.exception("responses request %s failed over websocket", request_id)
                err = server_error()
                outcome.fail(err, "unhandled")
        except BaseException:
            left = True
            raise
        finally:
            left = left or self._websocket.client_state == WebSocketState.DISCONNECTED
            tracker.finish(*outcome.metrics_status(left))

        if err is not None:
            await self._websocket.send_text(error_ws_frame(err))
        if outcome.error_type is not None or left:
            # Evict so a retry of the same previous_response_id gets a clean 404, not a replay of what broke it.
            if request.previous_response_id is not None:
                self.cache.pop(request.previous_response_id, None)
            return
        if request.store is False and outcome.end == "finished" and outcome.response is not None:
            self._remember(turn, outcome.response)

    def _remember(self, turn: ResponsesTurn, response: dict) -> None:
        """Caches the conversation up to *response*, which *turn* ended with, for the connection's next turn."""
        response_id = response.get("id")
        if not response_id:
            return
        self.cache[response_id] = turn.as_parent(response)
        while len(self.cache) > _CACHE_MAX:
            self.cache.pop(next(iter(self.cache)))


def _parse(raw: str) -> ResponsesRequest:
    """The request in frame *raw*, always streamed; a frame that isn't a valid `response.create` body is a 400."""
    try:
        frame = json.loads(raw)
    except json.JSONDecodeError:
        raise _bad_frame("WebSocket frame is not valid JSON.") from None
    if not isinstance(frame, dict) or frame.get("type") != "response.create":
        raise _bad_frame('WebSocket frame must be a JSON object with "type": "response.create".')
    body = {key: value for key, value in frame.items() if key not in _DROPPED_FIELDS}
    try:
        request = ResponsesRequest(**body)
    except ValidationError as exc:
        found = first_problem(exc.errors())
        raise _bad_frame(found.message, param=found.param, code=found.code) from None
    request.stream = True
    return request


def _bad_frame(message: str, *, param: str | None = None, code: str | None = None) -> GatewayError:
    err = create_error_response(message, err_type="invalid_request_error", param=param, code=code)
    return GatewayError.from_error(err, "http_400")


__all__ = ["ResponsesSocket"]
