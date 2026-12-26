"""The audio file a ``/v1/audio/speech`` request gets, in its ``response_format``, encoded while the speech is
generated. Used by the tts loaders; the gateway doesn't import it, since the thin variant has no soundfile."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from modelship.openai.protocol import SpeechFormat

# what a WAV header states for a size that isn't known yet
_UNKNOWN_SIZE = b"\xff\xff\xff\xff"


@dataclass(frozen=True)
class _Encoding:
    """How a format is sent: its content type, and the container, subtype and settings soundfile writes it with."""

    media_type: str
    container: str
    subtype: str
    # soundfile ignores the bitrate mode unless the compression level is set too
    bitrate_mode: str | None = None
    compression_level: float | None = None
    # where the header states the file's sizes, which a stream doesn't know
    size_offsets: tuple[int, ...] = ()
    # sent only once it is complete
    whole: bool = False


_ENCODINGS: dict[SpeechFormat, _Encoding] = {
    # players work out a stream's length from its first frames, which is right only at a constant bitrate
    "mp3": _Encoding("audio/mpeg", "MP3", "MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.5),
    "opus": _Encoding("audio/opus", "OGG", "OPUS"),
    # libsndfile can't read a FLAC file whose header doesn't state its length
    "flac": _Encoding("audio/flac", "FLAC", "PCM_16", whole=True),
    "wav": _Encoding("audio/wav", "WAV", "PCM_16", size_offsets=(4, 40)),
    "pcm": _Encoding("audio/pcm", "RAW", "PCM_16"),
}


class SpeechEncoder:
    """One speech's audio file in *response_format*, encoded from its samples as they come: what `encode` and then
    `finish` return, joined, is the file. The samples are mono floats at *sample_rate*."""

    def __init__(self, sample_rate: int, response_format: SpeechFormat):
        self._encoding = _ENCODINGS[response_format]
        self.media_type = self._encoding.media_type
        self._file = io.BytesIO()
        self._sent = 0
        self._writer = sf.SoundFile(
            self._file,
            "w",
            samplerate=sample_rate,
            channels=1,
            format=self._encoding.container,
            subtype=self._encoding.subtype,
            bitrate_mode=self._encoding.bitrate_mode,
            compression_level=self._encoding.compression_level,
        )

    def encode(self, samples: np.ndarray) -> bytes:
        """The next bytes of the file, with *samples* added to it; none while the encoder holds them back."""
        # mp3 and opus keep samples past full scale, which distort when played
        self._writer.write(np.clip(samples, -1.0, 1.0))
        if self._encoding.whole:
            return b""
        if not self._sent:
            with self._file.getbuffer() as header:
                for offset in self._encoding.size_offsets:
                    header[offset : offset + len(_UNKNOWN_SIZE)] = _UNKNOWN_SIZE
        return self._unsent()

    def finish(self) -> bytes:
        """The rest of the file."""
        # closing also rewrites the header, which only a file that hasn't been sent yet gets
        self._writer.close()
        return self._unsent()

    def _unsent(self) -> bytes:
        with self._file.getbuffer() as file:
            unsent = bytes(file[self._sent :])
        self._sent += len(unsent)
        return unsent


__all__ = ["SpeechEncoder"]
