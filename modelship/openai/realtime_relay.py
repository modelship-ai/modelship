"""`/v1/realtime` in the gateway: it finds the pipeline the client names, and relays the client's WebSocket to the
pipeline replica that holds the session. Frames that arrive while a hand-over is in flight go together in the next
one, so they keep their order, and the gateway stops reading once MAX_QUEUED_BYTES wait. Experimental."""

import asyncio
import contextlib
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any, cast

from fastapi import WebSocket
from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator
from starlette.websockets import WebSocketDisconnect

from modelship.infer.base_pipeline import CLOSE_REFUSED
from modelship.infer.callers import callers_from_here
from modelship.infer.pipelines.relay import (
    CLOSE_FAILED,
    FrameQueue,
    RealtimeClosed,
    RealtimeFrame,
    RealtimeOpened,
    RealtimeOpening,
)
from modelship.logging import get_logger
from modelship.openai.protocol.realtime import RealtimeError, error_event
from modelship.utils import random_uuid
from modelship.utils.config_schema import ModelUsecase, parse_pipeline

logger = get_logger("realtime")

# how long a session whose client left has to end before its stream is stopped
_WIND_DOWN_S = 10.0
# how long the calls that end a session at its replica may take, since that replica may be gone
_END_CALLS_S = 5.0


class PipelineSession(ABC):
    """One realtime session as the gateway sees it: the calls it makes to the pipeline replica that holds the
    session."""

    @abstractmethod
    def open(self, opening: RealtimeOpening) -> AsyncIterator[RealtimeFrame]:
        """Opens the session; its frames, while it lasts."""

    @abstractmethod
    async def send(self, key: str, frames: list[str | bytes]) -> bool:
        """Hands the client's *frames* to session *key*; False when its replica doesn't hold it."""

    @abstractmethod
    async def client_left(self, key: str) -> None:
        """Tells session *key* its client left."""

    @abstractmethod
    async def cancel_stream(self) -> None:
        """Stops the stream `open` returned."""


class ServePipelineSession(PipelineSession):
    """A :class:`PipelineSession` reached through the pipeline app's Serve handle: every call is routed on the
    session's key, so `StickyRouter` keeps them on the replica that took the first."""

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

    async def client_left(self, key: str) -> None:
        await self._handle.realtime_close.options(session_id=key).remote(key)

    async def cancel_stream(self) -> None:
        if self._stream is not None:
            self._stream.cancel()


def _refusal(name: str | None, pipelines: Mapping[str, dict]) -> RealtimeError | None:
    """Why the client can't open a session on pipeline *name*, or None; *pipelines* is the gateway's table."""
    if not name:
        return RealtimeError(
            message="Pass the pipeline to use as /v1/realtime?model=<name>.",
            code="missing_required_parameter",
            param="model",
        )
    route = pipelines.get(name)
    if route is None:
        return RealtimeError(message=f"No pipeline {name!r} on this gateway.", code="model_not_found", param="model")
    if parse_pipeline(route["config"]).USECASE is not ModelUsecase.realtime:
        return RealtimeError(
            message=f"Pipeline {name!r} doesn't serve /v1/realtime.", code="invalid_value", param="model"
        )
    if not route["ready"]:
        return RealtimeError(message=f"Pipeline {name!r} isn't ready yet.", type="server_error")
    return None


async def _refuse(websocket: WebSocket, error: RealtimeError) -> None:
    await websocket.send_text(json.dumps(error_event(error)))
    await websocket.close(code=CLOSE_REFUSED)


async def serve_relay(
    websocket: WebSocket,
    pipelines: Mapping[str, dict],
    session_for: Callable[[str], PipelineSession | None],
    headers: dict[str, str],
    identity: str,
) -> None:
    """Relays one client's session until it ends. *pipelines* is the gateway's pipeline table, and *session_for* opens
    one on a pipeline's app, None while it can't be reached."""
    await websocket.accept()
    name = websocket.query_params.get("model")
    refusal = _refusal(name, pipelines)
    session = None
    if refusal is None and name is not None:
        session = session_for(name)
        if session is None:
            refusal = RealtimeError(message=f"Pipeline {name!r} isn't ready yet.", type="server_error")
    if refusal is not None:
        await _refuse(websocket, refusal)
        return
    assert session is not None
    opening = RealtimeOpening(key=random_uuid(), headers=headers, identity=identity, callers=callers_from_here())
    await _Relay(websocket, session, opening).run()


class _Relay:
    def __init__(self, websocket: WebSocket, session: PipelineSession, opening: RealtimeOpening):
        self.websocket = websocket
        self.session = session
        self.key = opening.key
        self.opening = opening
        # the client's frames not handed over yet; closed once the client left
        self._waiting = FrameQueue()
        # the session heard that its client left
        self._left = False

    async def run(self) -> None:
        stream = self.session.open(self.opening)
        tasks: list[asyncio.Future] = []
        code = CLOSE_FAILED
        try:
            first = await anext(stream)
            if not isinstance(first, RealtimeOpened):
                raise RuntimeError(f"a session's stream began with {first!r}")
            pump = asyncio.ensure_future(self._pump(stream))
            forwarder = asyncio.ensure_future(self._forward())
            tasks = [pump, forwarder, asyncio.ensure_future(self._read())]
            await asyncio.wait({pump, forwarder}, return_when=asyncio.FIRST_COMPLETED)
            if pump.done():
                code = pump.result()
            elif forwarder.result():
                # the client left, and the session heard it: it ends on its own
                done, _ = await asyncio.wait({pump}, timeout=_WIND_DOWN_S)
                code = pump.result() if done else 1000
        except Exception:
            logger.exception("Realtime session %s: its pipeline replica failed", self.key)
        finally:
            for task in tasks:
                task.cancel()
            # The client is closed first: the calls below go to the session's replica, and a call to an app that was
            # deleted (a pipeline replaced or removed) never returns.
            with contextlib.suppress(Exception):
                await self.websocket.close(code=code)
            await self._end_at_replica()

    async def _end_at_replica(self) -> None:
        """Tells the session's replica its client left, unless it heard already, and stops the session's stream. Each
        call gets its own limit, and stopping the stream doesn't depend on the first call succeeding."""
        if not self._left:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._report_client_left(), _END_CALLS_S)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.session.cancel_stream(), _END_CALLS_S)

    async def _pump(self, stream: AsyncIterator[RealtimeFrame]) -> int:
        """Sends the session's frames to the client until the session ends; the close code it ended with."""
        try:
            async for frame in stream:
                if isinstance(frame, RealtimeClosed):
                    return frame.code
                if isinstance(frame, str):
                    try:
                        await self.websocket.send_text(frame)
                    except (WebSocketDisconnect, RuntimeError, OSError):
                        # the client left
                        return 1000
            return 1000
        except Exception:
            logger.exception("Realtime session %s: its pipeline replica failed", self.key)
            return CLOSE_FAILED

    async def _report_client_left(self) -> None:
        self._left = True
        await self.session.client_left(self.key)

    async def _read(self) -> None:
        """Takes the client's frames as they arrive, until MAX_QUEUED_BYTES wait to be handed over."""
        try:
            while True:
                message = await self.websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                frame = message.get("text")
                if frame is None:
                    frame = message.get("bytes") or b""
                await self._waiting.put([frame])
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            self._waiting.close()

    async def _forward(self) -> bool:
        """Hands the waiting frames to the session, all of them in one call, each time the last call returns. True
        once the client left and the session heard it; False when the session's replica no longer holds it."""
        while True:
            frames = await self._waiting.get_all()
            try:
                held = not frames or await self.session.send(self.key, frames)
            except Exception:
                logger.warning("Realtime session %s: its pipeline replica failed", self.key, exc_info=True)
                return False
            if not held:
                logger.warning("Realtime session %s: its pipeline replica doesn't hold it any more", self.key)
                return False
            if self._waiting.closed and self._waiting.empty:
                await self._report_client_left()
                return True
