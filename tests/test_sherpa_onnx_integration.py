"""End-to-end coverage for the sherpa_onnx loader against a real sherpa-onnx
binding and a real downloaded kokoro bundle. `test_sherpa_onnx_infer.py` covers
the same logic against a stub."""

import io
import itertools
import json
import time
import wave

import httpx
import numpy as np
import pytest
import soundfile as sf

from modelship.infer.sherpa_onnx.registry import REGISTRY
from tests.conftest import run_on_cluster, serve_apps

OPENAI_API_BASE = "http://localhost:8000/modelship/v1"
_VOICE_NAMES = REGISTRY["kokoro-en-v0_19"].voice_names


def _post_speech(**fields) -> httpx.Response:
    return httpx.post(f"{OPENAI_API_BASE}/audio/speech", json={"model": "tts-model", **fields}, timeout=120)


def _sse_events(body: str) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        for line in body.splitlines()
        if line.startswith("data: ") and line[len("data: ") :].strip() not in ("", "[DONE]")
    ]


def _wav_seconds(audio: bytes) -> float:
    # the header of a WAV sent as it is generated doesn't state its length
    with wave.open(io.BytesIO(audio)) as w:
        return len(w.readframes(w.getnframes())) / w.getsampwidth() / w.getframerate()


def _transcribe(client, audio: bytes, tmp_path) -> str:
    audio_file = tmp_path / "speech.wav"
    audio_file.write_bytes(audio)
    with open(audio_file, "rb") as f:
        return client.audio.transcriptions.create(model="stt-cpp-model", file=f).text.lower()


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestSherpaOnnx:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("tts-model", "stt-cpp-model")

    def test_multiple_voices_produce_distinct_audio(self, client):
        # A sample across the registry, not all 11 — enough to prove sid
        # resolution actually varies the speaker, not exhaustive coverage.
        sample = (_VOICE_NAMES[0], _VOICE_NAMES[len(_VOICE_NAMES) // 2], _VOICE_NAMES[-1])
        clips = [
            client.audio.speech.create(model="tts-model", voice=voice, input="The quick brown fox.").content
            for voice in sample
        ]
        assert len({clips[0], clips[1], clips[2]}) == len(sample)

    def test_speech_is_intelligible_via_transcription(self, client, tmp_path):
        # Round-trips the audio through a real STT model (whispercpp, CPU-only) to
        # confirm it's clean speech, not silence/noise shaped like a WAV file.
        audio = client.audio.speech.create(
            model="tts-model", voice="af_bella", input="The wizard counted seventeen purple bananas."
        ).content
        text = _transcribe(client, audio, tmp_path)
        assert "wizard" in text
        assert "banana" in text

    def test_different_voices_are_all_intelligible(self, client, tmp_path):
        sample = (_VOICE_NAMES[0], _VOICE_NAMES[len(_VOICE_NAMES) // 2], _VOICE_NAMES[-1])
        for voice in sample:
            audio = client.audio.speech.create(
                model="tts-model", voice=voice, input="Open the door and turn on the light."
            ).content
            text = _transcribe(client, audio, tmp_path)
            assert "door" in text or "light" in text, f"voice {voice!r} transcribed to unintelligible text: {text!r}"

    def test_numeric_voice_is_accepted(self, client, tmp_path):
        # The kokoro vocoder isn't byte-deterministic, so this only checks the digit
        # path round-trips to intelligible audio, not byte equality with the named voice.
        audio = client.audio.speech.create(model="tts-model", voice="0", input="Numeric voice selection.").content
        assert "numeric" in _transcribe(client, audio, tmp_path)

    def test_unknown_voice_speaks_with_the_default_voice(self, client, tmp_path):
        audio = client.audio.speech.create(model="tts-model", voice="alloy", input="Default voice selection.").content
        assert "default" in _transcribe(client, audio, tmp_path)

    def test_speed_parameter_changes_duration(self, client):
        def speak(speed: float) -> bytes:
            text = "This sentence has a normal speaking speed."
            return client.audio.speech.create(
                model="tts-model", voice="af_bella", input=text, speed=speed, response_format="wav"
            ).content

        assert _wav_seconds(speak(2.0)) < _wav_seconds(speak(1.0))

    def test_streaming_sse_speech(self):
        response = _post_speech(voice="af_bella", input="Streaming synthesis test.", stream_format="sse")
        assert response.status_code == 200
        events = _sse_events(response.text)
        assert events, "expected at least one SSE event"
        assert events[-1]["type"] == "speech.audio.done"
        deltas = [e for e in events[:-1] if e["type"] == "speech.audio.delta"]
        assert deltas, "expected at least one speech.audio.delta event"
        assert all(e["audio"] for e in deltas)

    @pytest.mark.parametrize(
        ("fields", "media_type", "container"),
        [
            ({}, "audio/mpeg", "MP3"),
            ({"response_format": "mp3"}, "audio/mpeg", "MP3"),
            ({"response_format": "opus"}, "audio/opus", "OGG"),
            ({"response_format": "flac"}, "audio/flac", "FLAC"),
            ({"response_format": "wav"}, "audio/wav", "WAV"),
        ],
        ids=["unset", "mp3", "opus", "flac", "wav"],
    )
    def test_the_audio_is_a_file_in_the_requested_format(self, client, tmp_path, fields, media_type, container):
        response = _post_speech(voice="af_bella", input="The wizard counted seventeen purple bananas.", **fields)
        assert response.status_code == 200
        assert response.headers["content-type"] == media_type
        with sf.SoundFile(io.BytesIO(response.content)) as file:
            assert (file.format, file.samplerate) == (container, 24000)
        assert "banana" in _transcribe(client, response.content, tmp_path)

    def test_pcm_is_bare_samples(self, client, tmp_path):
        text = "The wizard counted seventeen purple bananas."
        response = _post_speech(voice="af_bella", input=text, response_format="pcm")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/pcm"
        # a WAV header played as samples clicks; the speech itself starts near silence
        assert np.abs(np.frombuffer(response.content[:44], dtype="<i2")).max() < 1000
        assert "banana" in _transcribe(client, _wav(response.content, 24000), tmp_path)

    @pytest.mark.parametrize("response_format", ["mp3", "opus", "wav", "pcm"])
    def test_the_audio_is_sent_as_it_is_generated(self, client, tmp_path, response_format):
        text = " ".join(["The quick brown fox jumps over the lazy dog."] * 8 + ["The wizard counted purple bananas."])
        body = {"model": "tts-model", "voice": "af_bella", "input": text, "response_format": response_format}
        start = time.monotonic()
        with httpx.stream("POST", f"{OPENAI_API_BASE}/audio/speech", json=body, timeout=120) as response:
            assert response.status_code == 200
            pieces = [(time.monotonic() - start, piece) for piece in response.iter_raw()]
        first, last = pieces[0][0], pieces[-1][0]
        assert first < last / 2, f"first audio after {first:.2f} s of {last:.2f} s"
        audio = b"".join(piece for _, piece in pieces)
        # the last sentence is there: the file isn't cut short
        assert "banana" in _transcribe(client, _wav(audio, 24000) if response_format == "pcm" else audio, tmp_path)

    @pytest.mark.parametrize("response_format", ["mp3", "wav"])
    def test_a_text_with_nothing_to_say_is_an_empty_speech(self, response_format):
        assert _post_speech(voice="af_bella", input="...", response_format=response_format).status_code == 200

    @pytest.mark.parametrize(
        "fields", [{"response_format": "aac"}, {"response_format": "mp3", "stream_format": "sse"}], ids=["aac", "sse"]
    )
    def test_a_format_it_cant_send_is_refused(self, fields):
        response = _post_speech(voice="af_bella", input="Format check.", **fields)
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "response_format"


_RUN_ON = (
    "the river ran wide and slow past the mill and the orchard and the long line of willows that leaned over the "
    "water where the children of the village used to swim on summer afternoons while their parents worked the fields "
    "and the old men sat on the bench outside the inn telling the same stories they had told for fifty years about "
    "the winter the river froze solid and the year the bridge was washed away by the spring floods and rebuilt by hand"
)


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestSherpaOnnxMultiLang:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("tts-multi-model", "stt-cpp-model")

    def _speak(self, client, voice, text):
        return client.audio.speech.create(
            model="tts-multi-model", voice=voice, input=text, response_format="wav"
        ).content

    def test_chinese_produces_non_trivial_audio(self, client):
        audio = self._speak(client, "zf_xiaobei", "今天天气很好，我们去公园散步吧。")
        assert audio.startswith(b"RIFF")
        assert _wav_seconds(audio) > 0.6

    def test_japanese_produces_non_trivial_audio(self, client):
        audio = self._speak(client, "jf_alpha", "東京駅で友達と待ち合わせをしました。")
        assert audio.startswith(b"RIFF")
        assert _wav_seconds(audio) > 0.6

    def test_spanish_and_english_voices_differ(self, client):
        spanish = self._speak(client, "ef_dora", "Hola, ¿cómo estás? Hoy hace mucho sol.")
        english = self._speak(client, "af_heart", "Hola, ¿cómo estás? Hoy hace mucho sol.")
        assert spanish != english

    def test_long_run_on_sentence_is_intelligible_end_to_end(self, client, tmp_path):
        # >400 phoneme tokens: the frontend splits at a word boundary, so the
        # whole sentence should still transcribe, late words included.
        audio = self._speak(client, "af_heart", _RUN_ON)
        text = _transcribe(client, audio, tmp_path)
        assert "washed" in text
        assert "hand" in text

    def test_input_that_crashed_espeak_1_52_is_spoken(self, client):
        # espeak-ng/espeak-ng#2639: segfaulted espeak-ng 1.52.0 and piper-phonemize's fork.
        assert self._speak(client, "ef_dora", ":-ॠ").startswith(b"RIFF")
        assert self._speak(client, "af_heart", "Still serving.").startswith(b"RIFF")


def _silence(seconds: float, rate: int) -> bytes:
    return b"\x00\x00" * int(seconds * rate)


def _wav(frames: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buffer.getvalue()


def _speech_frames(client, text: str, voice: str = "af_bella") -> tuple[bytes, int]:
    audio = client.audio.speech.create(model="tts-model", voice=voice, input=text, response_format="wav").content
    with wave.open(io.BytesIO(audio)) as w:
        return w.readframes(w.getnframes()), w.getframerate()


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestParakeet:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("tts-model", "stt-parakeet")

    def _transcribe(self, client, audio: bytes, tmp_path, **fields):
        path = tmp_path / "speech.wav"
        path.write_bytes(audio)
        with open(path, "rb") as f:
            return client.audio.transcriptions.create(model="stt-parakeet", file=f, **fields)

    def test_speech_round_trips_through_parakeet(self, client, tmp_path):
        frames, rate = _speech_frames(client, "Please turn on the kitchen lights.")
        text = self._transcribe(client, _wav(frames, rate), tmp_path).text.lower()
        assert "kitchen" in text and "lights" in text, text

    def test_no_word_is_dropped_or_merged(self, client, tmp_path):
        # the first int8 export heard "Please that the bluke opens the garden shed." (sherpa-onnx #4509)
        said = "Please remember that the blue key opens the garden shed."
        frames, rate = _speech_frames(client, said, voice="af")
        assert self._transcribe(client, _wav(frames, rate), tmp_path).text == said

    def test_long_audio_is_cut_at_silences_and_keeps_its_timeline(self, client, tmp_path):
        frames, rate = _speech_frames(client, "Open the garage door.")
        clip = frames + _silence(2.0, rate)
        seconds = len(clip) * 12 / 2 / rate
        # past the 30 s a piece may hold
        assert seconds > 35
        result = self._transcribe(
            client,
            _wav(clip * 12, rate),
            tmp_path,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
        )
        assert result.text.lower().count("garage") == 12, result.text
        assert result.duration == pytest.approx(seconds, abs=0.05)
        assert result.segments[-1].end > 30
        assert result.words[0].start < result.words[-1].start

    def test_stream_sends_deltas_then_the_text(self, tmp_path, client):
        frames, rate = _speech_frames(client, "Close the window.")
        path = tmp_path / "speech.wav"
        path.write_bytes(_wav(frames, rate))
        with open(path, "rb") as f:
            response = httpx.post(
                f"{OPENAI_API_BASE}/audio/transcriptions",
                files={"file": ("speech.wav", f, "audio/wav")},
                data={"model": "stt-parakeet", "stream": "true"},
                timeout=120,
            )
        events = _sse_events(response.text)
        assert events[0]["type"] == "transcript.text.delta"
        assert events[-1]["type"] == "transcript.text.done"
        assert "window" in events[-1]["text"].lower()


_PUSH_TURN = """
import json, pathlib
from ray import serve
from modelship.openai.protocol import SttStreamOptions

handle = serve.get_app_handle({app!r})
pcm = pathlib.Path({pcm!r}).read_bytes()
key, options = "it-session:t1", SttStreamOptions(language="en")
step = {rate} * 2 // 10
partials = []
for at in range(0, len(pcm), step):
    pushed = handle.transcribe_push.options(session_id=key).remote(key, pcm[at : at + step], {rate}, options).result()
    partials.append(pushed.text)
done = handle.transcribe_finish.options(session_id=key).remote(key, b"", {rate}, options).result()
print(json.dumps({{"partials": partials, "text": done.text, "audio_ms": done.audio_ms}}))
"""


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestNemotron:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("tts-model", "stt-nemotron")

    def _transcribe(self, client, audio: bytes, tmp_path, **fields):
        path = tmp_path / "speech.wav"
        path.write_bytes(audio)
        with open(path, "rb") as f:
            return client.audio.transcriptions.create(model="stt-nemotron", file=f, **fields)

    def test_speech_round_trips_through_nemotron(self, client, tmp_path):
        frames, rate = _speech_frames(client, "Please turn on the kitchen lights.")
        text = self._transcribe(client, _wav(frames, rate), tmp_path, language="en").text.lower()
        assert "kitchen" in text and "lights" in text, text

    def test_a_long_file_goes_through_one_stream_and_keeps_its_timeline(self, client, tmp_path):
        frames, rate = _speech_frames(client, "Open the garage door.")
        clip = frames + _silence(2.0, rate)
        seconds = len(clip) * 12 / 2 / rate
        assert seconds > 35
        result = self._transcribe(
            client, _wav(clip * 12, rate), tmp_path, response_format="verbose_json", timestamp_granularities=["word"]
        )
        assert result.text.lower().count("garage") == 12, result.text
        assert result.duration == pytest.approx(seconds, abs=0.05)
        assert result.words[-1].start > 30

    def test_stream_sends_deltas_as_it_decodes_then_the_text(self, client, tmp_path):
        frames, rate = _speech_frames(client, "Close the window and lock the front door before you leave.")
        path = tmp_path / "speech.wav"
        path.write_bytes(_wav(frames, rate))
        with open(path, "rb") as f:
            response = httpx.post(
                f"{OPENAI_API_BASE}/audio/transcriptions",
                files={"file": ("speech.wav", f, "audio/wav")},
                data={"model": "stt-nemotron", "stream": "true"},
                timeout=120,
            )
        events = _sse_events(response.text)
        deltas = [e["delta"] for e in events if e["type"] == "transcript.text.delta"]
        assert len(deltas) > 1, events
        assert events[-1] == {"type": "transcript.text.done", "text": "".join(deltas)}
        assert "window" in events[-1]["text"].lower() and "door" in events[-1]["text"].lower()

    def test_a_turns_pushes_return_its_text_so_far_and_finish_its_last_word(self, client, tmp_path):
        frames, rate = _speech_frames(client, "What is the weather like in Paris tomorrow?")
        [app] = [name for name in serve_apps() if name.startswith("modelship.stt-nemotron-")]
        pcm = tmp_path / "turn.pcm"
        pcm.write_bytes(frames)
        code = _PUSH_TURN.format(app=app, pcm=str(pcm), rate=rate)
        turn = json.loads(run_on_cluster(code).strip().splitlines()[-1])
        partials = [p for p in turn["partials"] if p]
        assert partials, turn
        assert all(later.startswith(earlier) for earlier, later in itertools.pairwise(partials))
        assert "paris" in turn["text"].lower() and "tomorrow" in turn["text"].lower(), turn
        assert turn["audio_ms"] == pytest.approx(len(frames) / 2 / rate * 1000, abs=1)
