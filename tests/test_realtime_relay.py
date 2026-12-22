"""The gateway's `/v1/realtime` relay: refusing what it can't open, handing the client's frames to the session in
order and together while a hand-over is in flight, stopping reading once enough wait, and closing the client's
WebSocket the way the session or its replica ended."""

import asyncio
import json

import pytest

from modelship.infer.pipelines import relay
from modelship.infer.pipelines.relay import RealtimeClosed, RealtimeOpened, RealtimeOpening
from modelship.openai import realtime_relay
from modelship.openai.realtime_relay import PipelineSession, serve_relay

VOICE = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "w"}}
READY = {"voice": {"config": VOICE, "app": "gw.voice-p0", "ready": True}}


class _WebSocket:
    """A client's WebSocket: the frames it sends wait in *inbound*, a None in it being the client leaving."""

    def __init__(self, model: str | None = "voice") -> None:
        self.query_params = {"model": model} if model is not None else {}
        self.inbound: asyncio.Queue = asyncio.Queue()
        self.sent: list[str] = []
        self.closed: int | None = None
        self.accepted = False

    async def accept(self) -> None:
        self.accepted = True

    async def receive(self) -> dict:
        frame = await self.inbound.get()
        if frame is None:
            return {"type": "websocket.disconnect"}
        if isinstance(frame, bytes):
            return {"type": "websocket.receive", "bytes": frame}
        return {"type": "websocket.receive", "text": frame}

    async def send_text(self, text: str) -> None:
        if self.closed is not None:
            raise RuntimeError("closed")
        self.sent.append(text)

    async def close(self, code: int = 1000) -> None:
        if self.closed is None:
            self.closed = code
        await self.inbound.put(None)


class _Session(PipelineSession):
    """A pipeline replica that streams *frames* after RealtimeOpened, then holds the stream open until the session
    ends; each hand-over waits for *gate* when it's set."""

    def __init__(self, *frames, held: bool = True) -> None:
        self.frames = list(frames)
        self.held = held
        self.openings: list[RealtimeOpening] = []
        self.batches: list[list] = []
        self.left: list[str] = []
        self.stopped = False
        self.gate: asyncio.Event | None = None
        self.ended = asyncio.Event()
        self.answer = True

    async def _stream(self):
        yield RealtimeOpened()
        for frame in self.frames:
            if isinstance(frame, Exception):
                raise frame
            yield frame
        if self.held:
            await self.ended.wait()

    def open(self, opening: RealtimeOpening):
        self.openings.append(opening)
        return self._stream()

    async def send(self, key: str, frames: list) -> bool:
        if self.gate is not None:
            await self.gate.wait()
        self.batches.append(frames)
        return self.answer

    async def client_left(self, key: str) -> None:
        self.left.append(key)
        self.ended.set()

    async def cancel_stream(self) -> None:
        self.stopped = True


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def _refusal(websocket: _WebSocket, pipelines: dict, session=None) -> dict:
    await serve_relay(websocket, pipelines, lambda name: session, {}, "")  # type: ignore[arg-type]
    assert websocket.closed == 1008
    [sent] = websocket.sent
    return json.loads(sent)["error"]


class TestRefusals:
    @pytest.mark.asyncio
    async def test_without_a_model_it_is_refused(self):
        error = await _refusal(_WebSocket(None), READY)
        assert (error["code"], error["param"]) == ("missing_required_parameter", "model")

    @pytest.mark.asyncio
    async def test_an_unknown_pipeline_is_refused(self):
        error = await _refusal(_WebSocket("nope"), READY)
        assert (error["code"], error["message"]) == ("model_not_found", "No pipeline 'nope' on this gateway.")

    @pytest.mark.asyncio
    async def test_a_pipeline_not_ready_is_refused(self):
        pipelines = {"voice": {**READY["voice"], "ready": False}}
        error = await _refusal(_WebSocket(), pipelines, _Session())
        assert (error["type"], error["code"]) == ("server_error", None)

    @pytest.mark.asyncio
    async def test_a_pipeline_whose_app_cant_be_reached_is_refused(self):
        error = await _refusal(_WebSocket(), READY, None)
        assert (error["type"], error["code"]) == ("server_error", None)


async def _relay(session: _Session, websocket: _WebSocket | None = None) -> tuple[asyncio.Task, _WebSocket]:
    websocket = websocket or _WebSocket()
    task = asyncio.ensure_future(
        serve_relay(websocket, READY, lambda name: session, {"x-device": "kitchen"}, "caller")  # type: ignore[arg-type]
    )
    await _settle()
    return task, websocket


class TestRelaying:
    @pytest.mark.asyncio
    async def test_a_session_opens_with_the_clients_headers_and_identity_under_its_own_key(self):
        session = _Session()
        task, websocket = await _relay(session)
        [opening] = session.openings
        assert (opening.headers, opening.identity) == ({"x-device": "kitchen"}, "caller")
        assert opening.key
        await websocket.inbound.put(None)
        await task
        assert session.left == [opening.key]

    @pytest.mark.asyncio
    async def test_the_sessions_frames_reach_the_client(self):
        session = _Session('{"type": "session.created"}', '{"type": "conversation.created"}')
        task, websocket = await _relay(session)
        assert websocket.sent == ['{"type": "session.created"}', '{"type": "conversation.created"}']
        await websocket.inbound.put(None)
        await task

    @pytest.mark.asyncio
    async def test_frames_arriving_during_a_hand_over_go_together_in_order(self):
        session = _Session()
        session.gate = asyncio.Event()
        task, websocket = await _relay(session)
        for n in range(5):
            await websocket.inbound.put(f"e{n}")
            await _settle()
        session.gate.set()
        await _settle()
        assert session.batches == [["e0"], ["e1", "e2", "e3", "e4"]]
        await websocket.inbound.put(None)
        await task

    @pytest.mark.asyncio
    async def test_binary_frames_go_through_as_bytes(self):
        session = _Session()
        task, websocket = await _relay(session)
        await websocket.inbound.put(b"\x00\x01")
        await _settle()
        assert session.batches == [[b"\x00\x01"]]
        await websocket.inbound.put(None)
        await task

    @pytest.mark.asyncio
    async def test_reading_stops_while_enough_waits_to_be_handed_over(self, monkeypatch):
        monkeypatch.setattr(relay, "MAX_QUEUED_BYTES", 250)
        session = _Session()
        session.gate = asyncio.Event()
        task, websocket = await _relay(session)
        await websocket.inbound.put("x" * 100)
        await _settle()
        for _ in range(10):
            await websocket.inbound.put("y" * 100)
        await _settle()
        # one frame in the stuck hand-over, three waiting, the rest unread
        assert websocket.inbound.qsize() == 7
        session.gate.set()
        await _settle()
        assert sum(len(batch) for batch in session.batches) == 11
        await websocket.inbound.put(None)
        await task

    @pytest.mark.asyncio
    async def test_a_client_that_leaves_has_its_last_frames_handed_over_first(self):
        session = _Session()
        session.gate = asyncio.Event()
        task, websocket = await _relay(session)
        await websocket.inbound.put("first")
        await _settle()
        await websocket.inbound.put("last")
        await websocket.inbound.put(None)
        await _settle()
        assert session.left == []
        session.gate.set()
        await task
        assert session.batches == [["first"], ["last"]]
        assert len(session.left) == 1
        assert session.stopped

    @pytest.mark.asyncio
    async def test_the_session_closing_closes_the_websocket_with_its_code(self):
        session = _Session('{"type": "error"}', RealtimeClosed(1008), held=False)
        task, websocket = await _relay(session)
        await task
        assert websocket.sent == ['{"type": "error"}']
        assert websocket.closed == 1008
        assert session.stopped

    @pytest.mark.asyncio
    async def test_a_replica_that_fails_closes_the_websocket_as_an_error(self):
        session = _Session(ConnectionError("replica died"), held=False)
        task, websocket = await _relay(session)
        await task
        assert websocket.closed == 1011

    @pytest.mark.asyncio
    async def test_a_replica_that_lost_the_session_closes_the_websocket_as_an_error(self):
        session = _Session()
        session.answer = False
        task, websocket = await _relay(session)
        await websocket.inbound.put("e0")
        await task
        assert websocket.closed == 1011


class _GoneSession(_Session):
    """A replica whose app was deleted: its stream fails, and a call to it never returns."""

    def __init__(self) -> None:
        super().__init__(ConnectionError("replica died"), held=False)
        self.calls = asyncio.Event()

    async def client_left(self, key: str) -> None:
        self.calls.set()
        await asyncio.Event().wait()

    async def cancel_stream(self) -> None:
        self.calls.set()
        await asyncio.Event().wait()


class TestEndingAtAGoneReplica:
    @pytest.mark.asyncio
    async def test_the_client_is_closed_before_the_replica_is_called(self, monkeypatch):
        monkeypatch.setattr(realtime_relay, "_END_CALLS_S", 30.0)
        session = _GoneSession()
        task, websocket = await _relay(session)
        await session.calls.wait()
        assert websocket.closed == 1011
        task.cancel()

    @pytest.mark.asyncio
    async def test_calls_to_a_replica_that_never_answers_end_after_their_limit(self, monkeypatch):
        monkeypatch.setattr(realtime_relay, "_END_CALLS_S", 0.05)
        session = _GoneSession()
        task, websocket = await _relay(session)
        await asyncio.wait_for(task, 5)
        assert websocket.closed == 1011

    @pytest.mark.asyncio
    async def test_the_stream_is_stopped_when_telling_the_replica_the_client_left_fails(self):
        class _FailingClientLeft(_Session):
            async def client_left(self, key: str) -> None:
                raise ConnectionError("replica unreachable")

        session = _FailingClientLeft(ConnectionError("replica died"), held=False)
        task, websocket = await _relay(session)
        await task
        assert websocket.closed == 1011
        assert session.stopped
