"""Unit coverage for `modelship.openai.utils.speech_formats`: a speech encoded as each `response_format`."""

import io
from typing import get_args

import numpy as np
import pytest
import soundfile as sf

from modelship.openai.protocol import SpeechFormat
from modelship.openai.utils.speech_formats import encode_speech

RATE = 24000
FORMATS = get_args(SpeechFormat)
# the media type and the container soundfile reads back
FILES = {
    "mp3": ("audio/mpeg", "MP3"),
    "opus": ("audio/opus", "OGG"),
    "flac": ("audio/flac", "FLAC"),
    "wav": ("audio/wav", "WAV"),
}


def _tone(amplitude: float = 0.5) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)).astype(np.float32)


class TestEncodeSpeech:
    @pytest.mark.parametrize("response_format", sorted(FILES))
    def test_a_file_holds_the_speech_at_its_rate(self, response_format):
        media_type, container = FILES[response_format]

        speech = encode_speech(_tone(), RATE, response_format)

        assert speech.media_type == media_type
        with sf.SoundFile(io.BytesIO(speech.audio)) as file:
            assert (file.format, file.samplerate, file.channels) == (container, RATE, 1)
            samples = file.read(dtype="float32")
        assert len(samples) == RATE
        # mp3 and opus are lossy, most of all at the edges
        middle = slice(4000, 20000)
        np.testing.assert_allclose(samples[middle], _tone()[middle], atol=0.1)

    def test_pcm_is_the_samples_of_the_wav_without_its_header(self):
        pcm = encode_speech(_tone(), RATE, "pcm")

        assert pcm.media_type == "audio/pcm"
        assert len(pcm.audio) == 2 * RATE
        assert encode_speech(_tone(), RATE, "wav").audio[44:] == pcm.audio

    @pytest.mark.parametrize("response_format", FORMATS)
    def test_a_speech_with_no_samples_is_encoded(self, response_format):
        encode_speech(np.zeros(0, dtype=np.float32), RATE, response_format)

    @pytest.mark.parametrize("response_format", ["flac", "wav"])
    def test_samples_past_full_scale_are_clipped(self, response_format):
        speech = encode_speech(_tone(amplitude=2.0), RATE, response_format)

        samples, _ = sf.read(io.BytesIO(speech.audio))
        assert samples.max() == pytest.approx(1.0, abs=1e-3)
        assert samples.min() == pytest.approx(-1.0, abs=1e-3)
