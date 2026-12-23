import json
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from modelship.deploy.config import validate_models
from modelship.utils.smart_turn import smart_turn_source
from modelship.utils.sources import HfSource
from modelship.utils.vad import silero_vad_source
from tests import model_downloads
from tests.download_models import pinned_sources
from tests.model_downloads import ensure_models

_CHAT = {"name": "chat", "model": "org/chat:a.gguf", "usecase": "generate", "loader": "llama_server"}
_REALTIME = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "stt", "llm": "chat"}}


@pytest.fixture
def downloads(monkeypatch):
    """What each run of the download process was asked for, and its `env`; its exit code is `returncode`."""
    monkeypatch.setattr(model_downloads, "_downloaded", set())
    process = SimpleNamespace(asked=[], env={}, returncode=0)

    def run(command, *, input, env, **_):
        process.env = env
        process.asked.append(json.loads(input))
        return subprocess.CompletedProcess(command, process.returncode, "", "RepositoryNotFoundError: org/chat")

    monkeypatch.setattr(subprocess, "run", run)
    return process


def _config(tmp_path, **document) -> str:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.dump(document))
    return str(path)


class TestEnsureModels:
    def test_reads_the_models_and_pipelines_of_a_config(self, downloads, tmp_path):
        ensure_models("start", "--config", _config(tmp_path, models=[_CHAT], pipelines=[_REALTIME]))
        assert downloads.asked == [{"models": [_CHAT], "pipelines": [_REALTIME]}]

    def test_reads_the_models_of_the_flags(self, downloads):
        ensure_models("deploy", "--model", "org/chat:a.gguf", "--model.loader", "llama_server", "--reconcile")
        ((entry,),) = [asked["models"] for asked in downloads.asked]
        assert (entry["model"], entry["loader"]) == ("org/chat:a.gguf", "llama_server")

    def test_asks_once_for_the_same_files(self, downloads, tmp_path):
        ensure_models("start", "--config", _config(tmp_path, models=[_CHAT]))
        ensure_models("start", "--config", _config(tmp_path, models=[{**_CHAT, "name": "other", "num_cpus": 2}]))
        assert len(downloads.asked) == 1

    def test_asks_again_for_another_file(self, downloads, tmp_path):
        other = {**_CHAT, "llama_server_config": {"mmproj": "org/chat:mmproj.gguf"}}
        ensure_models("start", "--config", _config(tmp_path, models=[_CHAT]))
        ensure_models("start", "--config", _config(tmp_path, models=[_CHAT, other]))
        assert downloads.asked[1] == {"models": [other], "pipelines": []}

    def test_starts_nothing_without_models(self, downloads, tmp_path):
        ensure_models("deploy", "--reconcile")
        ensure_models("deploy", "--config", _config(tmp_path, models=[]))
        assert downloads.asked == []

    def test_downloads_into_the_engines_cache(self, downloads, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HOME", "/elsewhere")
        monkeypatch.setenv("HF_HUB_CACHE", "/elsewhere/hub")
        monkeypatch.setenv("MSHIP_CACHE_DIR", "/cache")
        ensure_models("start", "--config", _config(tmp_path, models=[_CHAT]))
        assert downloads.env["HF_HOME"] == "/cache/huggingface"
        assert downloads.env["HF_HUB_CACHE"] == "/cache/huggingface/hub"

    def test_a_failed_download_fails_the_test_and_is_tried_again(self, downloads, tmp_path):
        config = _config(tmp_path, models=[_CHAT])
        downloads.returncode = 1
        with pytest.raises(pytest.fail.Exception, match=r"org/chat:a\.gguf\):\nRepositoryNotFoundError"):
            ensure_models("start", "--config", config)
        downloads.returncode = 0
        ensure_models("start", "--config", config)
        assert len(downloads.asked) == 2


def _pin(filename: str) -> HfSource:
    return HfSource("org/chat", "abc", filename, None, None, 1)


class TestPinnedSources:
    def test_a_llama_server_model_brings_its_companion_files(self):
        spec = {"type": "draft-mtp", "draft_model": "org/chat:draft.gguf"}
        server = {"mmproj": "org/chat:mmproj.gguf", "spec": spec}
        config = validate_models([{**_CHAT, "preflight": False, "llama_server_config": server}])
        (model,) = config.models
        assert model.llama_server_config is not None and model.llama_server_config.spec is not None
        model._pinned_source = _pin("a.gguf")
        model.llama_server_config._pinned_mmproj = _pin("mmproj.gguf")
        model.llama_server_config.spec._pinned_draft_model = _pin("draft.gguf")
        assert pinned_sources(config) == [_pin("a.gguf"), _pin("mmproj.gguf"), _pin("draft.gguf")]

    def test_a_realtime_pipeline_with_an_stt_brings_the_speech_models(self):
        assert pinned_sources(validate_models([], [_REALTIME])) == [silero_vad_source(), smart_turn_source()]
