"""The audio file a ``/v1/audio/speech`` request gets, in its ``response_format``. Used by the tts loaders; the gateway
doesn't import it, since the thin variant has no soundfile."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from modelship.openai.protocol import RawSpeechResponse, SpeechFormat


@dataclass(frozen=True)
class _Encoding:
    """How a format is sent: its content type, and the container and subtype soundfile writes it as."""

    media_type: str
    container: str
    subtype: str


_ENCODINGS: dict[SpeechFormat, _Encoding] = {
    "mp3": _Encoding("audio/mpeg", "MP3", "MPEG_LAYER_III"),
    "opus": _Encoding("audio/opus", "OGG", "OPUS"),
    "flac": _Encoding("audio/flac", "FLAC", "PCM_16"),
    "wav": _Encoding("audio/wav", "WAV", "PCM_16"),
    "pcm": _Encoding("audio/pcm", "RAW", "PCM_16"),
}


def encode_speech(samples: np.ndarray, sample_rate: int, response_format: SpeechFormat) -> RawSpeechResponse:
    """The reply for a whole speech: mono float *samples* at *sample_rate*, encoded as *response_format*."""
    encoding = _ENCODINGS[response_format]
    file = io.BytesIO()
    # mp3 and opus keep samples past full scale, which distort when played
    sf.write(file, np.clip(samples, -1.0, 1.0), sample_rate, format=encoding.container, subtype=encoding.subtype)
    return RawSpeechResponse(audio=file.getvalue(), media_type=encoding.media_type)


__all__ = ["encode_speech"]
