"""`llama_cpp_env`: llama.cpp's binaries run without the settings llama.cpp reads from the environment."""

from __future__ import annotations

from unittest.mock import patch

from modelship.preflight.llama_cpp import _invoke
from modelship.utils.llama_env import llama_cpp_env


def test_drops_llama_cpp_settings_and_keeps_the_rest(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_TOOLS", "all")
    monkeypatch.setenv("LLAMA_ARG_HF_REPO", "org/repo")
    monkeypatch.setenv("LLAMA_API_KEY", "secret")
    monkeypatch.setenv("MTMD_BACKEND_DEVICE", "CPU")
    monkeypatch.setenv("HF_TOKEN", "hf")
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")

    env = llama_cpp_env()

    assert not {"LLAMA_ARG_TOOLS", "LLAMA_ARG_HF_REPO", "LLAMA_API_KEY", "MTMD_BACKEND_DEVICE"} & env.keys()
    assert env["HF_TOKEN"] == "hf"
    assert env["GGML_VK_VISIBLE_DEVICES"] == "1"


def test_fit_params_runs_without_them(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "8192")
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        _invoke(["llama", "fit-params"])
    assert "LLAMA_ARG_CTX_SIZE" not in run.call_args.kwargs["env"]
