"""A realtime session's calls to its pipeline's models, from the pipeline replica: each through the model's Serve
handle with the client's headers, identity and the replicas the session came through, and a call left early
cancelled."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from modelship.infer.callers import Caller
from modelship.infer.pipelines.realtime.model_calls import ModelCalls
from modelship.openai.protocol import (
    SpeechAudio,
    SttCapabilities,
    SttStreamOptions,
    SttStreamText,
    create_error_response,
)


class _Routes:
    """The model table: "qwen" served by *handle*, "loading" not served yet."""

    def __init__(self) -> None:
        self.qwen = MagicMock()

    def handle(self, model: str):
        return self.qwen if model == "qwen" else None

    def state(self, model: str) -> str:
        return {"qwen": "serving", "loading": "starting"}.get(model, "unknown")


CALLERS = (Caller("gateway-replica", MagicMock()), Caller("pipeline-replica", MagicMock()))


def _calls() -> tuple[ModelCalls, MagicMock]:
    routes = _Routes()
    return ModelCalls(routes, {"x-device": "kitchen"}, "caller", CALLERS), routes.qwen  # type: ignore[arg-type]


class _Stream:
    """A model call's stream: *events*, then nothing until it's cancelled."""

    def __init__(self, *events) -> None:
        self.events = events
        self.cancelled = False

    async def __aiter__(self):
        for event in self.events:
            yield event
        await asyncio.Event().wait()

    def cancel(self) -> None:
        self.cancelled = True


class _Ended:
    """A model call's stream that ends after *items*."""

    def __init__(self, *items) -> None:
        self.items = items

    async def __aiter__(self):
        for item in self.items:
            yield item


def test_a_models_state_comes_from_the_table():
    calls, _ = _calls()
    assert [calls.model_state(m) for m in ("qwen", "loading", "nope")] == ["serving", "starting", "unknown"]


@pytest.mark.asyncio
async def test_an_answer_calls_the_model_with_the_connections_plumbing():
    calls, handle = _calls()
    assert calls.respond("nope", MagicMock(), "s1") is None
    handle.respond.options.return_value.remote.return_value = _Stream({"type": "response.created"})
    request = MagicMock()
    answer = calls.respond("qwen", request, "s1")
    assert answer is not None
    assert await answer.__anext__() == {"type": "response.created"}
    handle.respond.options.assert_called_once_with(stream=True, session_id="s1")
    (sent, call), _ = handle.respond.options.return_value.remote.call_args
    assert (sent, call.headers, call.identity, call.callers) == (request, {"x-device": "kitchen"}, "caller", CALLERS)
    await answer.aclose()


@pytest.mark.asyncio
async def test_closing_an_answer_early_cancels_the_call():
    calls, handle = _calls()
    stream = _Stream({"type": "response.created"})
    handle.respond.options.return_value.remote.return_value = stream
    answer = calls.respond("qwen", MagicMock(), "s1")
    assert answer is not None
    await answer.__anext__()
    await answer.aclose()
    assert stream.cancelled


@pytest.mark.asyncio
async def test_it_asks_a_model_what_it_can_do_as_speech_to_text():
    calls, handle = _calls()
    whisper = SttCapabilities(streaming=False, reports_language=True)
    handle.stt_capabilities.remote = AsyncMock(return_value=whisper)
    assert await calls.stt_capabilities("qwen") == whisper
    assert await calls.stt_capabilities("nope") is None


@pytest.mark.asyncio
async def test_it_asks_a_model_how_long_its_context_is():
    calls, handle = _calls()
    handle.context_length.remote = AsyncMock(return_value=4096)
    assert await calls.context_length("qwen") == 4096
    assert await calls.context_length("nope") is None


@pytest.mark.asyncio
async def test_a_turn_is_transcribed_with_the_connections_plumbing():
    calls, handle = _calls()
    transcript = MagicMock()
    handle.transcribe.options.return_value.remote.return_value = _Ended(transcript)
    request = MagicMock()
    assert await calls.transcribe("qwen", b"RIFF", request, "s1") is transcript
    handle.transcribe.options.assert_called_once_with(stream=True, session_id="s1")
    (audio, sent, call), _ = handle.transcribe.options.return_value.remote.call_args
    expected = (b"RIFF", request, {"x-device": "kitchen"}, "caller", CALLERS)
    assert (audio, sent, call.headers, call.identity, call.callers) == expected
    assert await calls.transcribe("nope", b"RIFF", request, "s1") is None


@pytest.mark.asyncio
async def test_a_transcription_cancelled_mid_call_stops_the_model():
    calls, handle = _calls()
    stream = _Stream()
    handle.transcribe.options.return_value.remote.return_value = stream
    task = asyncio.ensure_future(calls.transcribe("qwen", b"RIFF", MagicMock(), "s1"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.cancelled


@pytest.mark.asyncio
async def test_speech_is_asked_for_with_the_connections_plumbing():
    calls, handle = _calls()
    pieces = [SpeechAudio(audio=audio, media_type="audio/wav") for audio in (b"RIFF", b"rest")]
    handle.speak.options.return_value.remote.return_value = _Ended(*pieces)
    request = MagicMock()
    # the session gets the pieces as one file
    assert await calls.speak("qwen", request, "s1") == SpeechAudio(audio=b"RIFFrest", media_type="audio/wav")
    handle.speak.options.assert_called_once_with(stream=True, session_id="s1")
    (sent, call), _ = handle.speak.options.return_value.remote.call_args
    expected = (request, {"x-device": "kitchen"}, "caller", CALLERS)
    assert (sent, call.headers, call.identity, call.callers) == expected
    assert await calls.speak("nope", request, "s1") is None


@pytest.mark.asyncio
async def test_a_refused_speech_is_its_error():
    calls, handle = _calls()
    refusal = create_error_response("no such voice")
    handle.speak.options.return_value.remote.return_value = _Ended(refusal)
    assert await calls.speak("qwen", MagicMock(), "s1") is refusal


@pytest.mark.asyncio
async def test_speech_cancelled_mid_call_stops_the_model():
    calls, handle = _calls()
    stream = _Stream()
    handle.speak.options.return_value.remote.return_value = stream
    task = asyncio.ensure_future(calls.speak("qwen", MagicMock(), "s1"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.cancelled


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["transcribe_push", "transcribe_finish"])
async def test_a_streams_audio_goes_to_the_replica_its_key_pins(method):
    calls, handle = _calls()
    text = SttStreamText(text="hi", audio_ms=160.0)
    call = getattr(handle, method)
    call.options.return_value.remote = AsyncMock(return_value=text)
    options = SttStreamOptions(language="de")
    assert await getattr(calls, method)("nope", "s1:t1", b"\0\0", 24000, options) is None
    assert await getattr(calls, method)("qwen", "s1:t1", b"\0\0", 24000, options) == text
    call.options.assert_called_once_with(session_id="s1:t1")
    (key, pcm, rate, sent, _req_id, identity), _ = call.options.return_value.remote.call_args
    assert (key, pcm, rate, sent, identity) == ("s1:t1", b"\0\0", 24000, options, "caller")


@pytest.mark.asyncio
async def test_closing_a_stream_goes_to_the_replica_its_key_pins():
    calls, handle = _calls()
    handle.transcribe_close.options.return_value.remote = AsyncMock(return_value=None)
    await calls.transcribe_close("nope", "s1:t1")
    await calls.transcribe_close("qwen", "s1:t1")
    handle.transcribe_close.options.assert_called_once_with(session_id="s1:t1")
    handle.transcribe_close.options.return_value.remote.assert_awaited_once_with("s1:t1")
