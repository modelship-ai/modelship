"""The `realtime` pipeline in its replica: each `/v1/realtime` session it holds runs here, over a `RelayChannel`
the gateway feeds with the client's frames and drains of the session's."""

import asyncio
import contextlib
from collections.abc import AsyncIterator

from modelship.deploy.routes import GatewayRoutes
from modelship.infer.base_pipeline import BasePipeline
from modelship.infer.caller_guard import CallerGuard
from modelship.infer.callers import Caller, callers_from_here
from modelship.infer.pipelines.realtime.calls import PipelineCalls
from modelship.infer.pipelines.realtime.input.turns import VadStreamFactory
from modelship.infer.pipelines.realtime.mcp.app_calls import AppMcpCalls
from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.infer.pipelines.realtime.model_calls import ModelCalls
from modelship.infer.pipelines.realtime.session import Channel, refuse, serve_session
from modelship.infer.pipelines.relay import (
    CLOSE_FAILED,
    ClientFrame,
    FrameQueue,
    RealtimeClosed,
    RealtimeFrame,
    RealtimeOpened,
    RealtimeOpening,
)
from modelship.logging import get_logger
from modelship.openai.protocol.realtime import RealtimeError
from modelship.utils.config_schema import RealtimePipelineConfig
from modelship.utils.smart_turn import SmartTurnLoader, smart_turn_source
from modelship.utils.vad import SileroModel, silero_vad_source
from modelship.utils.voice import VoiceDetector
from modelship.utils.wake import WakeWords

logger = get_logger("realtime")

# how long a session that lost its client has to wind down
_WIND_DOWN_S = 5.0


class RelayChannel(Channel):
    """A session's `Channel`: the client's frames as the gateway hands them over, and the session's frames until the
    gateway takes them."""

    def __init__(self) -> None:
        self._inbound = FrameQueue()
        self._outbound: asyncio.Queue[RealtimeFrame] = asyncio.Queue()
        self._closed = False

    async def push(self, frames: list[ClientFrame]) -> None:
        """Queues the client's *frames*, returning once at most MAX_QUEUED_BYTES wait again."""
        await self._inbound.put(frames)

    def leave(self) -> None:
        """The client left: once its queued frames are read, `receive` answers None."""
        self._inbound.close()

    async def receive(self) -> ClientFrame | None:
        return await self._inbound.get()

    async def send(self, text: str) -> None:
        if not self._closed:
            self._outbound.put_nowait(text)

    async def close(self, code: int) -> None:
        if not self._closed:
            self._closed = True
            self._outbound.put_nowait(RealtimeClosed(code))

    async def frames(self, session: asyncio.Future) -> AsyncIterator[RealtimeFrame]:
        """The session's frames until it closes the WebSocket or ends; a session that failed ends them with a
        RealtimeClosed(CLOSE_FAILED)."""
        while True:
            taken = asyncio.ensure_future(self._outbound.get())
            try:
                await asyncio.wait({taken, session}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                got = taken.done() and not taken.cancelled()
                if not got:
                    taken.cancel()
            if got:
                frame = taken.result()
                yield frame
                if isinstance(frame, RealtimeClosed):
                    return
                continue
            while not self._outbound.empty():
                frame = self._outbound.get_nowait()
                yield frame
                if isinstance(frame, RealtimeClosed):
                    return
            if not session.cancelled() and session.exception() is not None:
                yield RealtimeClosed(CLOSE_FAILED)
            return


class RealtimePipeline(BasePipeline):
    config: RealtimePipelineConfig

    def __init__(self, config: RealtimePipelineConfig, routes: GatewayRoutes):
        super().__init__(config)
        self.routes = routes
        # Silero, shared by every session's server turn detection; None without an stt
        self._silero: SileroModel | None = None
        # Smart Turn, built for every session's semantic VAD when the first asks for it; None without an stt
        self._smart_turn: SmartTurnLoader | None = None
        # the wake words, checked once; None without
        self._wake: WakeWords | None = None
        # session key -> its channel
        self._channels: dict[str, RelayChannel] = {}

    async def start(self) -> None:
        realtime = self.config.realtime_config
        if realtime.stt is not None:
            from modelship.utils.downloads import locked_download

            path = await locked_download(silero_vad_source(), self.config.name)
            self._silero = await asyncio.to_thread(SileroModel, path)
            # fetched now, so a missing model fails the pipeline at start
            path = await locked_download(smart_turn_source(), self.config.name)
            self._smart_turn = SmartTurnLoader(path)
        if realtime.wake is not None:
            self._wake = await asyncio.to_thread(WakeWords, realtime.wake.words)

    def _vad_factory(self) -> VadStreamFactory | None:
        """How a session's server VAD opens a VoiceDetector, which hears the wake words too when asked; None
        without speech detection."""
        model, wake = self._silero, self._wake
        if model is None:
            return None

        def open_vad(rate: int, start_ms: float, wake_words: bool) -> VoiceDetector:
            words = wake.stream(start_ms) if wake_words and wake is not None else None
            return VoiceDetector(model, rate, start_ms, words)

        return open_vad

    async def realtime(self, opening: RealtimeOpening) -> AsyncIterator[RealtimeFrame]:
        channel = RelayChannel()
        self._channels[opening.key] = channel
        session = asyncio.ensure_future(self._serve(channel, opening))
        with CallerGuard(opening.callers) as guard:
            gone = asyncio.ensure_future(self._leave_when_a_caller_dies(guard, channel, opening.key))
            try:
                yield RealtimeOpened()
                async for frame in channel.frames(session):
                    yield frame
            finally:
                gone.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await gone
                self._channels.pop(opening.key, None)
                channel.leave()
                await self._wind_down(session)

    async def _leave_when_a_caller_dies(self, guard: CallerGuard, channel: RelayChannel, key: str) -> None:
        """Ends the session as when its client leaves, once a replica it came through dies: none is left to relay
        its frames, nor to tell it the client left."""
        await guard.caller_died.wait()
        logger.info(
            "Realtime session %s on pipeline %s: caller replica %s died", key, self.config.name, guard.dead_caller
        )
        channel.leave()

    async def _serve(self, channel: RelayChannel, opening: RealtimeOpening) -> None:
        if not await self.routes.ready():
            error = RealtimeError(message=f"Pipeline {self.config.name!r} isn't ready yet.", type="server_error")
            await refuse(channel, error)
            return
        await serve_session(
            channel, self.config, self._calls(opening), self._mcp(opening), self._vad_factory(), self._smart_turn
        )

    def _mcp(self, opening: RealtimeOpening) -> McpCalls:
        """How the session *opening* reaches MCP servers: through the gateway's Responses app."""
        return AppMcpCalls(self.routes.responses, self._callers(opening))

    def _calls(self, opening: RealtimeOpening) -> PipelineCalls:
        """How the session *opening* opens calls the pipeline's models."""
        return ModelCalls(self.routes, opening.headers, opening.identity, self._callers(opening))

    def _callers(self, opening: RealtimeOpening) -> tuple[Caller, ...]:
        """The callers of the calls the session *opening* starts: the replicas it came through, then this one."""
        return (*opening.callers, *callers_from_here())

    async def _wind_down(self, session: asyncio.Future) -> None:
        """Lets *session* finish once its client left, cancelling it after a while."""
        done, _ = await asyncio.wait({session}, timeout=_WIND_DOWN_S)
        if not done:
            session.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await session
        elif not session.cancelled() and (error := session.exception()) is not None:
            logger.error("Realtime session on pipeline %s failed", self.config.name, exc_info=error)

    async def realtime_event(self, key: str, frames: list[ClientFrame]) -> bool:
        channel = self._channels.get(key)
        if channel is None:
            return False
        await channel.push(frames)
        return True

    async def realtime_close(self, key: str) -> None:
        if (channel := self._channels.get(key)) is not None:
            channel.leave()
