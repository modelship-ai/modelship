"""A checkout's venvs: what `make sync` creates, and the test files each one runs."""

import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.environments import DIFFUSERS_TESTS, SHARED_WITH_VLLM_TESTS, VLLM_TESTS, ignored_here

_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def sync_venvs(monkeypatch, tmp_path):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / ".venv"))
    spec = importlib.util.spec_from_file_location("sync_venvs", _ROOT / "scripts" / "sync_venvs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synced(sync_venvs, *argv: str) -> dict[str, list[str]]:
    """The uv arguments *argv* syncs each venv with."""
    with patch.object(subprocess, "run") as run, patch("sys.argv", ["sync_venvs.py", *argv]):
        sync_venvs.main()
    syncs = [call for call in run.call_args_list if call.args[0][0] == "uv"]
    return {Path(call.kwargs["env"]["UV_PROJECT_ENVIRONMENT"]).name: call.args[0][2:] for call in syncs}


class TestSync:
    def test_makes_one_venv_per_environment(self, sync_venvs):
        assert _synced(sync_venvs, "cuda") == {
            ".venv": ["--extra", "dev", "--extra", "cuda"],
            ".venv-vllm": ["--extra", "dev", "--extra", "vllm"],
            ".venv-diffusers": ["--extra", "dev", "--extra", "diffusers"],
        }

    def test_one_environment_alone_with_uvs_own_flags(self, sync_venvs):
        synced = _synced(sync_venvs, "vulkan", "--only", "vllm", "--locked")
        assert synced == {".venv-vllm": ["--extra", "dev", "--extra", "vllm-cpu", "--locked"]}

    def test_removes_the_venv_of_a_loader_the_variant_lacks(self, sync_venvs, tmp_path, capsys):
        for loader in ("vllm", "diffusers"):
            venv = tmp_path / f".venv-{loader}"
            venv.mkdir()
            (venv / "pyvenv.cfg").touch()
        _synced(sync_venvs, "cpu")
        assert (tmp_path / ".venv-vllm").exists()
        assert not (tmp_path / ".venv-diffusers").exists()
        assert f"removing {tmp_path / '.venv-diffusers'}" in capsys.readouterr().out

    def test_leaves_a_folder_that_is_not_a_venv(self, sync_venvs, tmp_path):
        notes = tmp_path / ".venv-diffusers" / "notes.txt"
        notes.parent.mkdir()
        notes.touch()
        _synced(sync_venvs, "cpu")
        assert notes.exists()


class TestTestLists:
    def test_every_listed_file_exists(self):
        listed = VLLM_TESTS | DIFFUSERS_TESTS | SHARED_WITH_VLLM_TESTS
        assert {name for name in listed if not (_ROOT / "tests" / name).exists()} == set()

    def test_the_base_runs_every_file_but_the_loaders_own(self):
        files = {"test_vllm_parsing.py", "test_diffusers_image.py", "test_config.py", "test_api.py"}
        with patch("importlib.util.find_spec", return_value=None):
            assert ignored_here(files) == {"test_vllm_parsing.py", "test_diffusers_image.py"}
