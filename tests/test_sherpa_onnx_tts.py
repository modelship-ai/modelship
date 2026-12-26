"""Unit tests for the sherpa_onnx loader: voice->sid resolution, provider
derivation, config-builder setattr routing, num_speakers mismatch, frontend
wiring, and streaming — all against a stubbed `sherpa_onnx` module and a stubbed
frontend. Nothing here downloads a bundle or spawns a phonemizer."""

import asyncio
import io
import sys
import threading
import time
import types
import wave
from collections.abc import AsyncGenerator
from types import SimpleNamespace

import numpy as np
import pytest

from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig, ModelUsecase, RawRequestProxy
from modelship.infer.sherpa_onnx.family import kokoro
from modelship.infer.sherpa_onnx.registry import REGISTRY, SherpaOnnxRegistryEntry
from modelship.infer.sherpa_onnx.tts_infer import SherpaOnnxTtsInfer
from modelship.openai.protocol import SpeechAudio, SpeechRequest

_ENTRY: SherpaOnnxRegistryEntry = REGISTRY["kokoro-en-v0_19"]


class _FakeKokoroConfig:
    def __init__(self):
        self.model = ""
        self.voices = ""
        self.tokens = ""
        self.data_dir = ""
        self.lexicon = ""


class _FakeModelConfig:
    def __init__(self):
        self.kokoro = _FakeKokoroConfig()
        self.provider = ""
        self.num_threads = 0


class _FakeTtsConfig:
    def __init__(self):
        self.model = _FakeModelConfig()


class _FakeGenerationConfig:
    def __init__(self):
        self.sid = 0
        self.speed = 1.0
        self.phoneme_codepoints: list[list[int]] = []


class _FakeOfflineTts:
    """`chunks`, if given, is emitted one per `callback=` call, gated on the
    previous call's return value (0 aborts)."""

    def __init__(self, cfg, num_speakers, chunks: list[np.ndarray] | None = None):
        self.cfg = cfg
        self.num_speakers = num_speakers
        self.sample_rate = 24000
        self.generate_calls: list[tuple] = []
        self.chunks = chunks or [np.array([0.0, 0.1, -0.1], dtype=np.float32)]
        self.aborted_early = False
        self.started = threading.Event()

    def generate(self, text, gen_config=None, callback=None):
        self.generate_calls.append((text, gen_config.sid, gen_config.speed, gen_config.phoneme_codepoints))
        self.started.set()
        generated = []
        for i, chunk in enumerate(self.chunks):
            generated.append(chunk)
            if callback is not None and not callback(chunk, (i + 1) / len(self.chunks)):
                self.aborted_early = True
                break
            time.sleep(0.05)  # gives the consumer a window to aclose() mid-loop
        return SimpleNamespace(samples=np.concatenate(generated).tolist(), sample_rate=self.sample_rate)


class _FakeFrontend:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    def chunks(self, text: str, voice: str) -> list[list[int]]:
        self.calls.append((text, voice))
        return [[ord(c) for c in text]]

    def close(self):
        self.closed = True


def _fake_sherpa_onnx_module(num_speakers: int) -> types.ModuleType:
    mod = types.ModuleType("sherpa_onnx")
    mod.OfflineTtsConfig = _FakeTtsConfig
    mod.GenerationConfig = _FakeGenerationConfig
    mod.OfflineTts = lambda cfg: _FakeOfflineTts(cfg, num_speakers)
    return mod


@pytest.fixture(autouse=True)
def _stub_sherpa_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", _fake_sherpa_onnx_module(len(_ENTRY.voice_names)))


def _config(**overrides) -> ModelshipModelConfig:
    defaults = {
        "name": "tts",
        "model": "kokoro-en-v0_19",
        "usecase": ModelUsecase.tts,
        "loader": ModelLoader.sherpa_onnx,
        "num_cpus": 2,
    }
    return ModelshipModelConfig(**{**defaults, **overrides})


def _infer(entry: SherpaOnnxRegistryEntry = _ENTRY, tts: _FakeOfflineTts | None = None, **config) -> SherpaOnnxTtsInfer:
    infer = SherpaOnnxTtsInfer(_config(**config))
    infer.entry = entry
    infer.tts = tts or _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(entry.voice_names))
    infer.frontend = _FakeFrontend()
    return infer


class TestResolveSid:
    def test_known_voice_name(self):
        infer = _infer()
        assert infer._resolve_sid("af_bella") == _ENTRY.voice_names.index("af_bella")

    def test_numeric_sid_in_range(self):
        infer = _infer()
        assert infer._resolve_sid("3") == 3

    def test_numeric_sid_out_of_range_falls_back_to_the_first_voice(self):
        infer = _infer()
        assert infer._resolve_sid(str(len(_ENTRY.voice_names))) == 0

    def test_unknown_name_falls_back_to_the_first_voice(self):
        infer = _infer()
        assert infer._resolve_sid("alloy") == 0

    def test_no_voice_falls_back_to_the_first_voice(self):
        infer = _infer()
        assert infer._resolve_sid(None) == 0

    def test_unknown_name_falls_back_to_the_default_voice(self):
        infer = _infer(sherpa_onnx_config={"default_voice": "af_bella"})
        assert infer._resolve_sid("alloy") == _ENTRY.voice_names.index("af_bella")

    def test_no_voice_falls_back_to_the_default_voice(self):
        infer = _infer(sherpa_onnx_config={"default_voice": "af_bella"})
        assert infer._resolve_sid(None) == _ENTRY.voice_names.index("af_bella")

    def test_a_known_voice_wins_over_the_default_voice(self):
        infer = _infer(sherpa_onnx_config={"default_voice": "af_bella"})
        assert infer._resolve_sid(_ENTRY.voice_names[0]) == 0


class TestDefaultVoiceConfig:
    def test_accepts_a_voice_of_the_bundle(self):
        config = _config(sherpa_onnx_config={"default_voice": "af_bella"})
        assert config.sherpa_onnx_config is not None
        assert config.sherpa_onnx_config.default_voice == "af_bella"

    def test_rejects_a_voice_the_bundle_lacks(self):
        with pytest.raises(ValueError, match="default_voice 'af_heart' is not a voice of 'kokoro-en-v0_19'"):
            _config(sherpa_onnx_config={"default_voice": "af_heart"})

    def test_checks_the_bundle_a_local_dir_names(self):
        _config(model="/models/kokoro-multi-lang-v1_0", sherpa_onnx_config={"default_voice": "af_heart"})

    def test_rejects_unknown_keys(self):
        with pytest.raises(ValueError, match="voice"):
            _config(sherpa_onnx_config={"voice": "af_bella"})


def _resolved(config: ModelshipModelConfig, path: str = "/bundle") -> ModelshipModelConfig:
    config._resolved_path = path
    return config


def _stub_frontend(monkeypatch) -> list[tuple]:
    built: list[tuple] = []
    monkeypatch.setattr(kokoro.TokenTable, "load", staticmethod(lambda path: f"tokens@{path}"))
    monkeypatch.setattr(
        kokoro,
        "KokoroFrontend",
        lambda tokens, chinese_lexicon: built.append((tokens, chinese_lexicon)) or _FakeFrontend(),
    )
    return built


class TestLoad:
    def test_provider_threads_paths_and_no_lexicon_to_sherpa(self, monkeypatch):
        _stub_frontend(monkeypatch)
        infer = SherpaOnnxTtsInfer(_resolved(_config(num_cpus=3)))
        infer._load()
        tts = infer.tts
        assert infer.entry is _ENTRY
        assert tts.cfg.model.provider == "cpu"
        assert tts.cfg.model.num_threads == 3
        assert tts.cfg.model.kokoro.model == "/bundle/model.onnx"
        assert tts.cfg.model.kokoro.voices == "/bundle/voices.bin"
        assert tts.cfg.model.kokoro.tokens == "/bundle/tokens.txt"
        assert tts.cfg.model.kokoro.data_dir == ""
        assert tts.cfg.model.kokoro.lexicon == ""

    def test_english_bundle_frontend_has_no_lexicon(self, monkeypatch):
        built = _stub_frontend(monkeypatch)
        SherpaOnnxTtsInfer(_resolved(_config()))._load()
        assert built == [("tokens@/bundle/tokens.txt", None)]

    def test_multilang_frontend_gets_the_chinese_lexicon(self, monkeypatch):
        built = _stub_frontend(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "sherpa_onnx", _fake_sherpa_onnx_module(len(REGISTRY["kokoro-multi-lang-v1_0"].voice_names))
        )
        SherpaOnnxTtsInfer(_resolved(_config(model="kokoro-multi-lang-v1_0")))._load()
        assert built == [("tokens@/bundle/tokens.txt", "/bundle/lexicon-zh.txt")]

    def test_local_dir_uses_the_entry_its_basename_names(self, monkeypatch, tmp_path):
        _stub_frontend(monkeypatch)
        bundle = str(tmp_path / "kokoro-en-v0_19")
        infer = SherpaOnnxTtsInfer(_resolved(_config(model=f"{bundle}/"), bundle))
        infer._load()
        assert infer.entry is _ENTRY
        assert infer.tts.cfg.model.kokoro.model == f"{bundle}/model.onnx"

    def test_num_speakers_mismatch_raises(self, monkeypatch):
        _stub_frontend(monkeypatch)
        monkeypatch.setitem(sys.modules, "sherpa_onnx", _fake_sherpa_onnx_module(num_speakers=999))
        infer = SherpaOnnxTtsInfer(_resolved(_config()))
        with pytest.raises(ValueError, match="999"):
            infer._load()

    def test_rejects_a_config_without_a_resolved_path(self, monkeypatch):
        _stub_frontend(monkeypatch)
        infer = SherpaOnnxTtsInfer(_config())
        with pytest.raises(ValueError, match="no resolved bundle directory"):
            infer._load()


class TestShutdown:
    def test_shutdown_closes_the_frontend(self):
        infer = _infer()
        frontend = infer.frontend
        infer.shutdown()
        assert frontend.closed
        assert infer.frontend is None


async def _speak(infer: SherpaOnnxTtsInfer, **fields) -> list[SpeechAudio]:
    """The pieces *infer* sends for a speech request of *fields*."""
    pieces = await _started(infer, **fields)
    return [piece async for piece in pieces]


async def _started(infer: SherpaOnnxTtsInfer, **fields) -> AsyncGenerator:
    request = SpeechRequest(**{"input": "hi", "model": "tts", "voice": "af_bella", **fields})
    result = await infer.create_speech(request, RawRequestProxy({}))
    assert isinstance(result, AsyncGenerator)
    return result


class TestCreateSpeech:
    @pytest.mark.asyncio
    async def test_unknown_voice_speaks_with_the_default_voice(self):
        tts = _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names))
        infer = _infer(tts=tts, sherpa_onnx_config={"default_voice": "af_bella"})
        await _speak(infer, voice="alloy")
        assert tts.generate_calls[0][1] == _ENTRY.voice_names.index("af_bella")
        assert infer.frontend.calls == [("hi", "af_bella")]

    @pytest.mark.asyncio
    async def test_no_voice_speaks_with_the_first_voice(self):
        tts = _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names))
        await _speak(_infer(tts=tts), voice=None)
        assert tts.generate_calls[0][1] == 0

    @pytest.mark.asyncio
    async def test_generates_the_audio_and_passes_codepoints_sid_speed(self):
        tts = _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names))
        infer = _infer(tts=tts)
        pieces = await _speak(infer, input="hello world", speed=1.5, response_format="wav")
        with wave.open(io.BytesIO(b"".join(piece.audio for piece in pieces))) as wav:
            assert len(wav.readframes(wav.getnframes())) == 2 * 3
        assert infer.frontend.calls == [("hello world", "af_bella")]
        text, sid, speed, codepoints = tts.generate_calls[0]
        assert text == ""
        assert sid == _ENTRY.voice_names.index("af_bella")
        assert speed == 1.5
        assert codepoints == [[ord(c) for c in "hello world"]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fields", "media_type"),
        [({}, "audio/mpeg"), ({"response_format": "pcm"}, "audio/pcm"), ({"response_format": "opus"}, "audio/opus")],
    )
    async def test_the_audio_comes_in_the_requested_format_or_mp3(self, fields, media_type):
        assert {piece.media_type for piece in await _speak(_infer(), **fields)} == {media_type}

    @pytest.mark.asyncio
    async def test_numeric_voice_resolves_to_sid(self):
        tts = _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names))
        infer = _infer(tts=tts)
        await _speak(infer, voice="2")
        assert tts.generate_calls[0][1] == 2
        assert infer.frontend.calls == [("hi", _ENTRY.voice_names[2])]


def _tts_of(*chunks: list[float]) -> _FakeOfflineTts:
    samples = [np.array(chunk, dtype=np.float32) for chunk in chunks]
    return _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names), chunks=samples)


class TestStreaming:
    @pytest.mark.asyncio
    async def test_each_chunk_is_a_piece_of_the_file(self):
        pieces = await _speak(_infer(tts=_tts_of([0.0, 0.5], [-0.5])), response_format="pcm")
        assert [np.frombuffer(piece.audio, dtype="<i2").tolist() for piece in pieces] == [[0, 16384], [-16384]]

    @pytest.mark.asyncio
    async def test_the_first_piece_comes_while_the_rest_is_generated(self):
        tts = _tts_of(*[[0.0, 0.1]] * 5)
        rest = threading.Event()
        generate = tts.generate

        def held(text, gen_config=None, callback=None):
            def on_chunk(samples, progress):
                go_on = callback(samples, progress)
                rest.wait(5)
                return go_on

            return generate(text, gen_config, on_chunk)

        tts.generate = held
        pieces = await _started(_infer(tts=tts), response_format="wav")
        first = await asyncio.wait_for(pieces.__anext__(), 2)
        assert first.audio.startswith(b"RIFF")
        rest.set()
        assert len([piece async for piece in pieces]) == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("response_format", "audio"), [("pcm", b""), ("wav", b"RIFF")])
    async def test_a_text_with_nothing_to_say_is_one_empty_file(self, response_format, audio):
        tts = _tts_of([0.0])
        tts.generate = lambda *_args: SimpleNamespace(samples=[], sample_rate=0)
        (piece,) = await _speak(_infer(tts=tts), input="...", response_format=response_format)
        assert piece.audio[:4] == audio

    @pytest.mark.asyncio
    async def test_a_text_with_nothing_to_say_streams_no_delta(self):
        tts = _tts_of([0.0])
        tts.generate = lambda *_args: SimpleNamespace(samples=[], sample_rate=0)
        (event,) = [e async for e in await _started(_infer(tts=tts), input="...", stream_format="sse")]
        assert '"type":"speech.audio.done"' in event

    @pytest.mark.asyncio
    async def test_a_failure_reaches_the_reader(self):
        tts = _tts_of([0.0])

        def generate(_text, _config, callback):
            callback(np.zeros(2, dtype=np.float32), 0.5)
            raise RuntimeError("no more")

        tts.generate = generate
        pieces = await _started(_infer(tts=tts), response_format="pcm")
        assert (await pieces.__anext__()).audio == bytes(4)
        with pytest.raises(RuntimeError, match="no more"):
            await pieces.__anext__()

    @pytest.mark.asyncio
    async def test_sse_yields_delta_per_chunk_then_done(self):
        infer = _infer(tts=_tts_of([0.0, 0.1], [0.2, -0.2]))
        events = [e async for e in await _started(infer, stream_format="sse")]
        assert len(events) == 3  # 2 deltas + 1 done
        assert '"type":"speech.audio.delta"' in events[0]
        assert '"type":"speech.audio.delta"' in events[1]
        assert '"type":"speech.audio.done"' in events[2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream_format", ["audio", "sse"])
    async def test_early_aclose_stops_generation_before_all_chunks_sent(self, stream_format):
        tts = _tts_of(*[[0.0, 0.0]] * 5)
        pieces = await _started(_infer(tts=tts), stream_format=stream_format, response_format="pcm")
        await pieces.__anext__()
        await pieces.aclose()
        await _until(lambda: tts.aborted_early)


class TestCancellation:
    @pytest.mark.asyncio
    async def test_a_cancelled_speech_stops_its_thread(self):
        tts = _tts_of(*[[0.0, 0.0]] * 5)
        task = asyncio.ensure_future(_speak(_infer(tts=tts)))
        await asyncio.to_thread(tts.started.wait, 5)
        task.cancel()
        await _until(lambda: tts.aborted_early)

    @pytest.mark.asyncio
    async def test_speeches_overlap(self):
        both = threading.Barrier(2, timeout=5)

        def generate(*_args, **_kwargs):
            both.wait()
            return SimpleNamespace(samples=[], sample_rate=24000)

        tts = _FakeOfflineTts(_FakeTtsConfig(), num_speakers=len(_ENTRY.voice_names))
        tts.generate = generate
        infer = _infer(tts=tts)
        await asyncio.gather(*(_speak(infer) for _ in range(2)))


async def _until(condition) -> None:
    for _ in range(100):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition never held")
