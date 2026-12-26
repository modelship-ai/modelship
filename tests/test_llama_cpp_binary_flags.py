"""Downloads the pinned llama.cpp binary and checks its own --help output for every
flag the llama_server loader and its preflight depend on — an upstream rename or
removal shows up here before it breaks a real deploy. Skips (not fails) when the
release can't be reached, since this needs real network access."""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BOOTSTRAP_DIR = _REPO_ROOT / "bootstrap"
if str(_BOOTSTRAP_DIR) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_DIR))

from mship_bootstrap.fetch import FetchError, fetch_and_extract_archive  # noqa: E402
from mship_bootstrap.llama_cpp import _SERVER_BUILDS  # noqa: E402

from modelship.preflight.llama_cpp import _CAUSAL_RE, _TRAINING_CTX_RE  # noqa: E402
from modelship.utils.config_schema import LlamaKvCacheType, LlamaServerSpecConfig  # noqa: E402
from modelship.utils.llama_env import LLAMA_CPP_SETTINGS  # noqa: E402

# Every flag llama_server_infer.py's _launch and serve_args send to `llama serve`.
_SERVE_FLAGS = [
    "--host",
    "-m",
    "-c",
    "-b",
    "-ub",
    "-fa",
    "-lzm",
    "-ctk",
    "-ctv",
    "--parallel",
    "--kv-unified",
    "--no-kv-unified",
    "--jinja",
    "--reasoning-format",
    "--no-webui",
    "-ngl",
    "-ts",
    "-ot",
    "--device",
    "-fitt",
    "--threads",
    "--chat-template",
    "--chat-template-file",
    "--mmproj",
    "--spec-type",
    "-md",
    "--spec-draft-n-max",
    "--spec-draft-n-min",
    "--spec-draft-p-min",
    "-ctkd",
    "-ctvd",
    "-ngld",
    "--spec-draft-n-ubatch",
    "--embedding",
    "--cache-reuse",
    "--context-shift",
    "--cache-ram",
    "--reasoning",
    "--reasoning-budget",
    "--reasoning-budget-message",
    "--reasoning-preserve",
    "--no-reasoning-preserve",
    "--media-allow-private-urls",
]

# Every flag modelship/preflight/llama_cpp.py sends to `llama fit-params`.
_FIT_PARAMS_FLAGS = [
    "-m",
    "--parallel",
    "-b",
    "-ub",
    "-fa",
    "-ctk",
    "-ctv",
    "-fitt",
    "-fit",
    "-fitp",
    "-v",
    "--device",
    "-c",
    "-ngl",
    "-ts",
    "-ot",
]


def _flag_present(help_text: str, flag: str) -> bool:
    """Bounded match so e.g. "-c" doesn't match inside "--cache-reuse"."""
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text) is not None


@pytest.fixture(scope="module")
def llama_binary(tmp_path_factory) -> str:
    server = _SERVER_BUILDS[("Linux", "x86_64")]
    root = tmp_path_factory.mktemp("llama-cpp")
    extract_dir = root / "extracted"
    try:
        fetch_and_extract_archive(
            server.url, server.sha256, str(root / "archive.tar.gz"), str(extract_dir), flatten=True
        )
    except FetchError as e:
        pytest.skip(f"could not fetch pinned llama.cpp build: {e}")
    binary = extract_dir / "llama"
    binary.chmod(binary.stat().st_mode | 0o111)
    return str(binary)


def _help_text(binary: str, subcommand: str) -> str:
    result = subprocess.run([binary, subcommand, "--help"], capture_output=True, text=True, timeout=30, check=False)
    return result.stdout + result.stderr


def test_serve_flags_still_recognized(llama_binary):
    help_text = _help_text(llama_binary, "serve")
    missing = [f for f in _SERVE_FLAGS if not _flag_present(help_text, f)]
    assert not missing, f"llama serve no longer documents: {missing}"


def test_fit_params_flags_still_recognized(llama_binary):
    help_text = _help_text(llama_binary, "fit-params")
    missing = [f for f in _FIT_PARAMS_FLAGS if not _flag_present(help_text, f)]
    assert not missing, f"llama fit-params no longer documents: {missing}"


def _write_encoder_header(path: Path) -> None:
    """A BERT GGUF with no vocabulary and no tensors: enough for llama.cpp to describe it before it fails."""

    def string(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    metadata = {
        "general.architecture": struct.pack("<I", 8) + string("bert"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("no_vocab"),
        "bert.vocab_size": struct.pack("<II", 4, 32),
        "bert.context_length": struct.pack("<II", 4, 2048),
        "bert.embedding_length": struct.pack("<II", 4, 32),
        "bert.block_count": struct.pack("<II", 4, 1),
        "bert.feed_forward_length": struct.pack("<II", 4, 64),
        "bert.attention.head_count": struct.pack("<II", 4, 2),
        "bert.attention.layer_norm_epsilon": struct.pack("<If", 6, 1e-12),
        "bert.attention.causal": struct.pack("<I?", 7, False),
    }
    body = b"".join(string(key) + value for key, value in metadata.items())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata)) + body)


def test_fit_params_still_describes_the_model(llama_binary, tmp_path):
    """Preflight reads these two lines to size an encoder's batch."""
    model = tmp_path / "encoder.gguf"
    _write_encoder_header(model)
    args = [llama_binary, "fit-params", "-m", str(model), "--device", "none", "-fit", "off", "-fitp", "on", "-v"]
    log = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False).stderr
    causal, training = _CAUSAL_RE.search(log), _TRAINING_CTX_RE.search(log)
    assert causal is not None, log[-2000:]
    assert training is not None, log[-2000:]
    assert (causal.group(1), training.group(1)) == ("0", "2048")


# Read only by downloads, which no flag modelship passes starts.
_ENV_LEFT_IN_PLACE = {"HF_TOKEN"}


@pytest.mark.parametrize("subcommand", ["serve", "fit-params"])
def test_every_setting_read_from_the_environment_is_dropped(llama_binary, subcommand):
    names = set(re.findall(r"\(env: ([A-Z0-9_]+)\)", _help_text(llama_binary, subcommand)))
    assert names, f"llama {subcommand} --help lists no environment variables"
    kept = sorted(
        n for n in names - _ENV_LEFT_IN_PLACE if not n.startswith("LLAMA_ARG_") and n not in LLAMA_CPP_SETTINGS
    )
    assert not kept, f"llama {subcommand} reads settings llama_cpp_env() keeps: {kept}"


def test_cache_types_still_recognized(llama_binary):
    help_text = _help_text(llama_binary, "serve")
    missing = sorted(t for t in get_args(LlamaKvCacheType) if not _flag_present(help_text, t))
    assert not missing, f"llama serve no longer lists KV cache types: {missing}"


def test_spec_types_still_recognized(llama_binary):
    help_text = _help_text(llama_binary, "serve")
    missing = sorted(
        t for t in get_args(LlamaServerSpecConfig.model_fields["type"].annotation) if not _flag_present(help_text, t)
    )
    assert not missing, f"llama serve no longer lists speculative types: {missing}"
