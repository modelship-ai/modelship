"""Unit coverage for `modelship.utils.audio.decode_audio`, which the speech-to-text loaders read uploads with."""

import io

import numpy as np
import pytest
import soundfile as sf

from modelship.utils.audio import decode_audio

TARGET_RATE = 16000
TONE_HZ = 440


def _tone(rate: int, seconds: float = 1.0) -> np.ndarray:
    return (0.5 * np.sin(2 * np.pi * TONE_HZ * np.arange(int(rate * seconds)) / rate)).astype(np.float32)


def _wav(samples: np.ndarray, rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


class TestDecodeAudio:
    @pytest.mark.parametrize("rate", [8000, 22050, 24000, 44100, 48000])
    def test_resamples_to_the_target_rate(self, rate):
        samples, duration = decode_audio(_wav(_tone(rate), rate), TARGET_RATE)

        assert samples.dtype == np.float32
        assert duration == 1.0
        assert abs(len(samples) - TARGET_RATE) <= 1
        # the filter's edges ring, so only the middle is compared
        middle = slice(1000, 15000)
        np.testing.assert_allclose(samples[middle], _tone(TARGET_RATE)[middle], atol=1e-3)

    def test_audio_at_the_target_rate_is_unchanged(self):
        tone = _tone(TARGET_RATE)

        samples, duration = decode_audio(_wav(tone, TARGET_RATE), TARGET_RATE)

        np.testing.assert_array_equal(samples, tone)
        assert duration == 1.0

    def test_channels_are_averaged(self):
        tone = _tone(24000)

        samples, duration = decode_audio(_wav(np.stack([tone, np.zeros_like(tone)], axis=1), 24000), TARGET_RATE)

        assert samples.ndim == 1
        assert duration == 1.0
        middle = slice(1000, 15000)
        np.testing.assert_allclose(samples[middle], _tone(TARGET_RATE)[middle] / 2, atol=1e-3)

    @pytest.mark.parametrize("rate", [16000, 24000])
    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_samples_that_are_not_finite_are_refused(self, rate, value):
        tone = _tone(rate)
        tone[10] = value

        with pytest.raises(ValueError, match="NaN or infinite"):
            decode_audio(_wav(tone, rate), TARGET_RATE)
