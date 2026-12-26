import contextlib
import threading
from collections.abc import AsyncGenerator, Callable
from typing import Any

import numpy as np

from modelship.infer.infer_config import ModelshipModelConfig, RawRequestProxy
from modelship.infer.sherpa_onnx.family import kokoro
from modelship.infer.sherpa_onnx.family.kokoro import KokoroFrontend
from modelship.infer.sherpa_onnx.registry import SherpaOnnxRegistryEntry
from modelship.infer.sherpa_onnx.sherpa_onnx_infer import PROVIDER, SherpaOnnxInfer
from modelship.logging import get_logger
from modelship.openai.protocol import ErrorResponse, SpeechAudio, SpeechFormat, SpeechRequest
from modelship.openai.utils.audio import sse_stream_speech
from modelship.openai.utils.speech_formats import SpeechEncoder
from modelship.utils import base_request_id

logger = get_logger("infer.sherpa_onnx")


class SherpaOnnxTtsInfer(SherpaOnnxInfer):
    """sherpa-onnx text to speech. The registry curates Kokoro only."""

    def __init__(self, model_config: ModelshipModelConfig):
        super().__init__(model_config)
        assert isinstance(self.registry_entry, SherpaOnnxRegistryEntry)
        self.entry: SherpaOnnxRegistryEntry = self.registry_entry
        self.tts: Any = None
        self.frontend: KokoroFrontend | None = None

    def shutdown(self) -> None:
        self.tts = None
        if self.frontend is not None:
            self.frontend.close()
            self.frontend = None

    def __del__(self):
        self.shutdown()

    def _load(self) -> None:
        self.tts, self.frontend = kokoro.load(self.entry, self.bundle_dir(), self.threads, PROVIDER)

    def _resolve_sid(self, voice: str | None) -> int:
        names = self.entry.voice_names
        if voice in names:
            return names.index(voice)
        if voice is not None and voice.isdigit() and int(voice) < len(names):
            return int(voice)
        config = self.model_config.sherpa_onnx_config
        default = config.default_voice if config and config.default_voice else names[0]
        if voice is None:
            logger.info("no voice for '%s', using the default %r", self.model_config.name, default)
        else:
            logger.info("unknown voice %r for '%s', using the default %r", voice, self.model_config.name, default)
        return names.index(default)

    async def create_speech(
        self, request: SpeechRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | AsyncGenerator[SpeechAudio, None] | AsyncGenerator[str, None]:
        request_id = f"tts-{base_request_id(raw_request)}"
        sid = self._resolve_sid(request.voice)
        voice = self.entry.voice_names[sid]
        sse = request.stream_format == "sse"
        response_format = "pcm" if sse else request.response_format
        logger.info("%s: voice=%s sid=%d format=%s stream=%s", request_id, voice, sid, response_format, sse)
        pieces = self._speak(request.input, voice, sid, request.speed, response_format)
        return sse_stream_speech(pieces) if sse else pieces

    def _gen_config(self, text: str, voice: str, sid: int, speed: float) -> Any:
        import sherpa_onnx

        assert self.frontend is not None
        gen = sherpa_onnx.GenerationConfig()
        gen.sid = sid
        gen.speed = speed
        gen.phoneme_codepoints = self.frontend.chunks(text, voice)
        return gen

    async def _speak(
        self, text: str, voice: str, sid: int, speed: float, response_format: SpeechFormat
    ) -> AsyncGenerator[SpeechAudio, None]:
        """The pieces of the speech's file, each sent once its audio is generated; one empty piece for a text with
        nothing to say."""
        encoder = SpeechEncoder(self.tts.sample_rate, response_format)

        def run(emit: Callable[[bytes], None], stop: threading.Event) -> None:
            def on_chunk(samples: Any, _progress: float) -> int:
                emit(encoder.encode(np.asarray(samples, dtype=np.float32)))
                return 0 if stop.is_set() else 1

            self.tts.generate("", self._gen_config(text, voice, sid, speed), on_chunk)
            emit(encoder.finish())

        spoke = False
        async with contextlib.aclosing(self.stream_blocking(run, exclusive=False)) as pieces:
            async for audio in pieces:
                if audio:
                    spoke = True
                    yield SpeechAudio(audio=audio, media_type=encoder.media_type)
        if not spoke:
            yield SpeechAudio(audio=b"", media_type=encoder.media_type)
