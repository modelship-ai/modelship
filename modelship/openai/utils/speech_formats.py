"""The audio file a ``/v1/audio/speech`` request gets, in its ``response_format``. Used by the tts loaders; the gateway
doesn't import it, since the thin variant has no soundfile."""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from modelship.openai.protocol import RawSpeechResponse, SpeechFormat
from modelship.utils.audio import to_pcm16, to_wav


@dataclass(frozen=True)
class _Encoding:
    """How a format is sent: its content type, and the function that turns mono samples and their rate into its bytes."""

    media_type: str
    encode: Callable[[np.ndarray, int], bytes]


def _by_soundfile(container: str, subtype: str) -> Callable[[np.ndarray, int], bytes]:
    def encode(samples: np.ndarray, sample_rate: int) -> bytes:
        file = io.BytesIO()
        sf.write(file, np.clip(samples, -1.0, 1.0), sample_rate, format=container, subtype=subtype)
        return file.getvalue()

    return encode


_ENCODINGS: dict[SpeechFormat, _Encoding] = {
    "mp3": _Encoding("audio/mpeg", _by_soundfile("MP3", "MPEG_LAYER_III")),
    "opus": _Encoding("audio/opus", _by_soundfile("OGG", "OPUS")),
    "flac": _Encoding("audio/flac", _by_soundfile("FLAC", "PCM_16")),
    "wav": _Encoding("audio/wav", to_wav),
    "pcm": _Encoding("audio/pcm", lambda samples, _sample_rate: to_pcm16(samples)),
}


def encode_speech(samples: np.ndarray, sample_rate: int, response_format: SpeechFormat) -> RawSpeechResponse:
    """The reply for a whole speech: mono float *samples* at *sample_rate*, encoded as *response_format*."""
    encoding = _ENCODINGS[response_format]
    return RawSpeechResponse(audio=encoding.encode(samples, sample_rate), media_type=encoding.media_type)


__all__ = ["encode_speech"]
