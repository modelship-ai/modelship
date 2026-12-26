"""Unit coverage for `modelship.openai.utils.speech_formats`: a speech encoded piece by piece as each
`response_format`."""

import io
import wave
from typing import get_args

import numpy as np
import pytest
import soundfile as sf

from modelship.openai.protocol import SpeechFormat
from modelship.openai.utils.speech_formats import SpeechEncoder

RATE = 24000
SECONDS = 4
FORMATS = get_args(SpeechFormat)
STREAMED = sorted(set(FORMATS) - {"flac"})
# the media type and the container soundfile reads back
FILES = {
    "mp3": ("audio/mpeg", "MP3"),
    "opus": ("audio/opus", "OGG"),
    "flac": ("audio/flac", "FLAC"),
    "wav": ("audio/wav", "WAV"),
}


def _tone(amplitude: float = 0.5) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * 440 * np.arange(SECONDS * RATE) / RATE)).astype(np.float32)


def _pieces(response_format: SpeechFormat, samples: np.ndarray, count: int = 4) -> list[bytes]:
    """What the encoder returns for *samples* given in *count* pieces, then for the end."""
    encoder = SpeechEncoder(RATE, response_format)
    return [*(encoder.encode(piece) for piece in np.array_split(samples, count)), encoder.finish()]


class TestSpeechEncoder:
    @pytest.mark.parametrize("response_format", sorted(FILES))
    def test_the_pieces_joined_are_a_file_that_holds_the_whole_speech(self, response_format):
        media_type, container = FILES[response_format]

        audio = b"".join(_pieces(response_format, _tone()))

        assert SpeechEncoder(RATE, response_format).media_type == media_type
        with sf.SoundFile(io.BytesIO(audio)) as file:
            assert (file.format, file.samplerate, file.channels) == (container, RATE, 1)
            samples = file.read(dtype="float32")
        # an mp3 starts with a silent frame and ends on a whole one
        assert len(samples) == pytest.approx(SECONDS * RATE, abs=3000)
        # past the edges, where mp3 and opus are least exact, the tone is as loud as the one encoded
        middle = samples[RATE : 3 * RATE]
        assert np.sqrt(np.mean(middle**2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)

    @pytest.mark.parametrize("response_format", STREAMED)
    def test_every_piece_of_the_speech_is_sent_as_it_comes(self, response_format):
        pieces = _pieces(response_format, _tone())
        assert all(pieces[:-1])

    def test_a_flac_is_sent_whole(self):
        *before, audio = _pieces("flac", _tone())
        assert not any(before)
        assert sf.info(io.BytesIO(audio)).frames == SECONDS * RATE

    def test_a_wav_says_its_length_is_unknown(self):
        audio = b"".join(_pieces("wav", _tone()))
        assert audio[4:8] == audio[40:44] == b"\xff\xff\xff\xff"
        with wave.open(io.BytesIO(audio)) as file:
            assert len(file.readframes(file.getnframes())) == 2 * SECONDS * RATE

    def test_pcm_is_the_samples_of_the_wav_without_its_header(self):
        pcm = b"".join(_pieces("pcm", _tone()))
        assert len(pcm) == 2 * SECONDS * RATE
        assert b"".join(_pieces("wav", _tone()))[44:] == pcm

    @pytest.mark.parametrize("response_format", FORMATS)
    @pytest.mark.parametrize("count", [0, 1], ids=["no-piece", "an-empty-piece"])
    def test_a_speech_with_no_samples_is_encoded(self, response_format, count):
        encoder = SpeechEncoder(RATE, response_format)
        for _ in range(count):
            encoder.encode(np.zeros(0, dtype=np.float32))
        encoder.finish()

    @pytest.mark.parametrize("response_format", ["flac", "wav"])
    def test_samples_past_full_scale_are_clipped(self, response_format):
        samples, _ = sf.read(io.BytesIO(b"".join(_pieces(response_format, _tone(amplitude=2.0)))))
        assert samples.max() == pytest.approx(1.0, abs=1e-3)
        assert samples.min() == pytest.approx(-1.0, abs=1e-3)
