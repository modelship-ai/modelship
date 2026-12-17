"""Tests for the llama_server loader: subprocess lifecycle (fake executable,
no real llama-server binary in CI) and HTTP request/response projection
(httpx mocked, no real socket)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
import sys
import tempfile
import textwrap
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from modelship.hardware import GPUInfo, HardwareProfile
from modelship.infer import base_infer, engine_stats
from modelship.infer.base_infer import BaseInfer
from modelship.infer.infer_config import (
    LlamaServerConfig,
    ModelLoader,
    ModelshipModelConfig,
    ModelUsecase,
    RawRequestProxy,
)
from modelship.infer.llama_server import llama_server_infer
from modelship.infer.llama_server.call_marker import find_call_marker
from modelship.infer.llama_server.llama_server_infer import LlamaServerInfer
from modelship.openai.protocol import (
    ChatCompletionRequest,
    EmbeddingRequest,
    EmbeddingResponse,
    ErrorResponse,
    ResponsesRequest,
)
from modelship.openai.utils.call_marker import CallMarker
from modelship.utils import socket_dir

# ---------------------------------------------------------------------------
# Fake llama-server executables (plain scripts; no real binary needed in CI)
# ---------------------------------------------------------------------------

_FAKE_HEALTHY_SERVER = textwrap.dedent(
    """
    import http.server
    import socketserver
    import sys

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/props":
                import json

                body = json.dumps({"total_slots": 1, "default_generation_settings": {"n_ctx": 2048}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt, *args):
            pass

    with socketserver.UnixStreamServer(sys.argv[sys.argv.index("--host") + 1], Handler) as httpd:
        httpd.serve_forever()
    """
)

_FAKE_CRASHING_SERVER = "import sys\nsys.exit(1)\n"


def _write_fake_executable(tmp_path, source: str, name: str = "fake-llama-server") -> str:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{source}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _make_config(num_gpus: float = 0, preflight: bool = True, **llama_server_kwargs) -> ModelshipModelConfig:
    cfg = ModelshipModelConfig(
        name="test-model",
        model="org/test-model",
        usecase=ModelUsecase.generate,
        loader=ModelLoader.llama_server,
        num_gpus=num_gpus,
        preflight=preflight,
        llama_server_config=LlamaServerConfig(**llama_server_kwargs),
    )
    cfg._resolved_path = "/fake/model.gguf"
    return cfg


@pytest.fixture(autouse=True)
def cpu_variant(monkeypatch):
    monkeypatch.setenv("MSHIP_VARIANT", "cpu")


@pytest.fixture(autouse=True)
def socket_root(monkeypatch):
    with tempfile.TemporaryDirectory() as temp_dir:
        root = os.path.join(temp_dir, "mship")
        context = SimpleNamespace(get_session_name=lambda: "session")
        monkeypatch.setattr(socket_dir, "socket_root", lambda: root)
        monkeypatch.setattr(socket_dir.ray, "get_runtime_context", lambda: context)
        yield root


class TestFitMargin:
    """`-fitt` comes from the replica's memory budget, with preflight on or off."""

    def test_serve_args_pass_the_margin(self):
        args = llama_server_infer.serve_args("/m.gguf", _make_config(), LlamaServerConfig(), 3000)
        assert args[args.index("-fitt") + 1] == "3000"

    def test_no_margin_passes_no_flag(self):
        assert "-fitt" not in llama_server_infer.serve_args("/m.gguf", _make_config(), LlamaServerConfig(), None)

    def test_the_replica_derives_it_from_its_share_with_preflight_off(self, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        hw = HardwareProfile(gpus=[GPUInfo(0, 16 * 1024**3, "gpu", total_bytes=16 * 1024**3)])
        with patch.object(llama_server_infer, "discover_hardware", return_value=hw):
            infer = LlamaServerInfer(_make_config(num_gpus=0.5, preflight=False))
        # 8 GiB outside the share plus the 1 GiB kept inside it.
        assert infer._fit_margin_mib == 9 * 1024

    def test_an_empty_budget_passes_none(self, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        with patch.object(llama_server_infer, "discover_hardware", return_value=HardwareProfile()):
            infer = LlamaServerInfer(_make_config(num_gpus=1, preflight=False))
        assert infer._fit_margin_mib is None


class TestSpecArgs:
    """`llama_server_config.spec` passes one speculative-decoding flag per field set."""

    _FLAGS = (
        "--spec-type",
        "-md",
        "--spec-draft-n-max",
        "--spec-draft-n-min",
        "--spec-draft-p-min",
        "-ctkd",
        "-ctvd",
        "-ngld",
        "--spec-draft-n-ubatch",
    )
    _EVERY_FIELD: ClassVar[dict] = {
        "type": "draft-mtp",
        "draft_model": "/cache/mtp.gguf",
        "draft_n_max": 2,
        "draft_n_min": 0,
        "draft_p_min": 0.0,
        "draft_cache_type_k": "q8_0",
        "draft_cache_type_v": "q4_0",
        "draft_n_gpu_layers": "all",
        "draft_n_ubatch": 128,
    }

    def _spec_flags(self, spec: dict | None, num_gpus: float = 1) -> dict[str, str]:
        config = LlamaServerConfig.model_validate({"spec": spec})
        model = _make_config(num_gpus=num_gpus, preflight=False)
        args = llama_server_infer.serve_args("/m.gguf", model, config, None)
        return {flag: args[args.index(flag) + 1] for flag in self._FLAGS if flag in args}

    def test_no_spec_passes_no_flag(self):
        assert self._spec_flags(None) == {}

    def test_only_the_type_set_passes_only_the_type(self):
        assert self._spec_flags({"type": "draft-mtp"}) == {"--spec-type": "draft-mtp"}

    def test_every_field_maps_to_its_flag(self):
        values = ("draft-mtp", "/cache/mtp.gguf", "2", "0", "0.0", "q8_0", "q4_0", "all", "128")
        assert self._spec_flags(self._EVERY_FIELD) == dict(zip(self._FLAGS, values, strict=True))

    def test_no_drafter_layers_without_a_gpu(self):
        assert "-ngld" not in self._spec_flags(self._EVERY_FIELD, num_gpus=0)

    def test_the_replica_launches_with_the_spec_block(self):
        with patch.object(llama_server_infer, "discover_hardware", return_value=HardwareProfile()):
            infer = LlamaServerInfer(_make_config(preflight=False, spec={"type": "draft-mtp", "draft_n_max": 2}))
        args = llama_server_infer.serve_args("/m.gguf", infer.model_config, infer.config, None)
        assert args[args.index("--spec-draft-n-max") + 1] == "2"


class TestLazyMode:
    @pytest.mark.parametrize("lazy_mode", ["auto", "on", "off"])
    def test_the_configured_mode_is_always_passed(self, lazy_mode):
        args = llama_server_infer.serve_args("/m.gguf", _make_config(), LlamaServerConfig(lazy_mode=lazy_mode), None)
        assert args[args.index("-lzm") + 1] == lazy_mode


class TestContext:
    """A set n_ctx launches `-c n_ctx * parallel`; unset, llama-server fits the context itself."""

    def test_unset_passes_no_context(self):
        args = llama_server_infer.serve_args("/m.gguf", _make_config(), LlamaServerConfig(), None)
        assert "-c" not in args
        assert "-fitc" not in args

    def test_set_passes_the_total_across_slots(self):
        args = llama_server_infer.serve_args("/m.gguf", _make_config(), LlamaServerConfig(n_ctx=4096, parallel=2), None)
        assert args[args.index("-c") + 1] == "8192"
        assert "-fitc" not in args

    @pytest.mark.asyncio
    async def test_the_deployed_context_is_read_from_props(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER))
        infer = LlamaServerInfer(_make_config(preflight=False))
        assert infer._slot_ctx is None
        await infer.start()
        try:
            assert infer._slot_ctx == 2048
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("slot_ctx", "n_ctx", "max_output_tokens", "budget"),
        [(8192, None, 100, 8092), (None, 4096, 100, 3996), (8192, None, None, 8191)],
    )
    async def test_truncation_budget_is_the_slots_context(
        self, monkeypatch, slot_ctx, n_ctx, max_output_tokens, budget
    ):
        kwargs = {} if n_ctx is None else {"n_ctx": n_ctx}
        infer = _infer_with_client(lambda request: httpx.Response(500), preflight=False, **kwargs)
        if slot_ctx is not None:
            infer._slot_ctx = slot_ctx
        truncate = AsyncMock(side_effect=lambda messages, budget, count: messages)
        with patch.object(base_infer, "truncate_messages_to_fit", truncate):
            await infer._prepare_responses(
                _responses_request(truncation="auto", max_output_tokens=max_output_tokens), RawRequestProxy(None, {})
            )
        assert truncate.call_args.args[1] == budget

    @pytest.mark.asyncio
    async def test_an_unknown_context_skips_truncation(self, monkeypatch):
        infer = _infer_with_client(lambda request: httpx.Response(500), preflight=False)
        truncate = AsyncMock()
        with patch.object(base_infer, "truncate_messages_to_fit", truncate):
            await infer._prepare_responses(_responses_request(truncation="auto"), RawRequestProxy(None, {}))
        truncate.assert_not_called()


class TestSubprocessLifecycle:
    @pytest.mark.asyncio
    async def test_start_waits_for_health_then_shutdown_terminates(self, tmp_path, monkeypatch, socket_root):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config())
        await infer.start()
        socket_path = infer._socket
        try:
            assert infer._server.proc is not None
            assert infer._server.proc.poll() is None
            assert infer._client is not None
            assert os.path.dirname(socket_path) == os.path.join(socket_root, "session")
            assert stat.S_IMODE(os.stat(os.path.dirname(socket_path)).st_mode) == 0o700
        finally:
            infer.shutdown()

        assert infer._server is None
        assert not os.path.exists(socket_path)

    @pytest.mark.asyncio
    async def test_missing_binary_raises(self, monkeypatch):
        monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        infer = LlamaServerInfer(_make_config())
        with pytest.raises(ValueError, match="`mship bootstrap --cuda` provisions one"):
            await infer.start()

    @pytest.mark.asyncio
    async def test_missing_resolved_path_raises(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)
        config = _make_config()
        config._resolved_path = None
        infer = LlamaServerInfer(config)
        with pytest.raises(ValueError, match="resolved model path"):
            await infer.start()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("num_gpus", "config_kwargs", "expected_ngl"),
        [
            (0, {}, "0"),  # no reserved GPU: never offload, even with a GPU build
            (0, {"n_gpu_layers": 24}, "0"),
            (1, {}, "-1"),  # llama-server auto-fit default
            (1, {"n_gpu_layers": 24}, "24"),
            # Any negative n_gpu_layers hits llama-server's own auto-fit code path
            # (`params.n_gpu_layers < 0`); this loader passes the configured int through verbatim.
            (2, {"n_gpu_layers": -2}, "-2"),
        ],
    )
    async def test_ngl_follows_num_gpus(self, tmp_path, monkeypatch, num_gpus, config_kwargs, expected_ngl):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(num_gpus=num_gpus, **config_kwargs))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert args[args.index("-ngl") + 1] == expected_ngl
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("variant", "num_gpus", "expected"),
        [
            ("cpu", 0, "none"),
            ("cuda", 0, "none"),
            ("metal", 0, "none"),
            ("vulkan", 0, "none"),
            ("vulkan", 1, "Vulkan0"),
            ("vulkan", 0.5, "Vulkan0"),
            ("vulkan", 2, "Vulkan0,Vulkan1"),
            ("cuda", 1, "CUDA0"),
            ("cuda", 0.5, "CUDA0"),
            ("cuda", 2, "CUDA0,CUDA1"),
            ("metal", 1, None),
        ],
    )
    async def test_device_follows_num_gpus(self, tmp_path, monkeypatch, variant, num_gpus, expected):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)
        monkeypatch.setenv("MSHIP_VARIANT", variant)

        with patch.object(llama_server_infer, "discover_hardware", return_value=HardwareProfile()):
            infer = LlamaServerInfer(_make_config(num_gpus=num_gpus))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            if expected is None:
                assert "--device" not in args
            else:
                assert args[args.index("--device") + 1] == expected
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("num_gpus", "expected"), [(1, "blk\\.30\\.ffn_.*_exps=CPU,blk\\.31\\.ffn_.*_exps=CPU"), (0, None)]
    )
    async def test_override_tensor_is_sent_only_with_a_gpu(self, tmp_path, monkeypatch, num_gpus, expected):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        overrides = ["blk\\.30\\.ffn_.*_exps=CPU", "blk\\.31\\.ffn_.*_exps=CPU"]
        infer = LlamaServerInfer(_make_config(num_gpus=num_gpus, override_tensor=overrides))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            if expected is None:
                assert "-ot" not in args
            else:
                assert args[args.index("-ot") + 1] == expected
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_threads_flag_only_appears_when_set(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer_unset = LlamaServerInfer(_make_config())
        await infer_unset.start()
        try:
            assert "--threads" not in list(infer_unset._server.proc.args)
        finally:
            infer_unset.shutdown()

        infer_set = LlamaServerInfer(_make_config(threads=8))
        await infer_set.start()
        try:
            args = list(infer_set._server.proc.args)
            assert args[args.index("--threads") + 1] == "8"
        finally:
            infer_set.shutdown()

    @pytest.mark.asyncio
    async def test_cache_flags_at_defaults(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config())
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert "--cache-reuse" not in args
            assert "--context-shift" not in args
            assert args[args.index("--cache-ram") + 1] == "0"
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_cache_flags_appear_when_set(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(cache_reuse=256, context_shift=True, cache_ram_mib=4096))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert args[args.index("--cache-reuse") + 1] == "256"
            assert "--context-shift" in args
            assert args[args.index("--cache-ram") + 1] == "4096"
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_cache_ram_no_limit_is_forwarded(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(cache_ram_mib=-1))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert args[args.index("--cache-ram") + 1] == "-1"
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_reasoning_budget_flags_at_defaults(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config())
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert "--reasoning-budget" not in args
            assert "--reasoning-budget-message" not in args
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_reasoning_budget_flags_appear_when_set(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(reasoning_budget=0, reasoning_budget_message="Time is up."))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert args[args.index("--reasoning-budget") + 1] == "0"
            assert args[args.index("--reasoning-budget-message") + 1] == "Time is up."
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("reasoning", "expected"), [(None, None), ("off", "off"), ("auto", "auto")])
    async def test_reasoning_flag(self, tmp_path, monkeypatch, reasoning, expected):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(reasoning=reasoning))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert (args[args.index("--reasoning") + 1] if "--reasoning" in args else None) == expected
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reasoning_preserve", "expected"),
        [(None, []), (True, ["--reasoning-preserve"]), (False, ["--no-reasoning-preserve"])],
    )
    async def test_reasoning_preserve_flag(self, tmp_path, monkeypatch, reasoning_preserve, expected):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(reasoning_preserve=reasoning_preserve))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert [a for a in args if a in ("--reasoning-preserve", "--no-reasoning-preserve")] == expected
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("allow", "expected"), [(False, []), (True, ["--media-allow-private-urls"])])
    async def test_media_allow_private_urls_flag(self, tmp_path, monkeypatch, allow, expected):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config(media_allow_private_urls=allow))
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert [a for a in args if a == "--media-allow-private-urls"] == expected
        finally:
            infer.shutdown()

    @pytest.mark.asyncio
    async def test_a_crash_during_startup_raises(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_CRASHING_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)
        infer = LlamaServerInfer(_make_config())
        with pytest.raises(RuntimeError, match=r"exited \(rc=1\) during startup"):
            await infer.start()

    @pytest.mark.asyncio
    async def test_shutdown_is_non_blocking_and_kills_on_timeout(self, tmp_path, monkeypatch):
        import subprocess
        import threading
        import time

        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        infer = LlamaServerInfer(_make_config())
        await infer.start()

        proc = infer._server.proc
        assert proc is not None

        original_kill = proc.kill

        wait_called = threading.Event()
        kill_called = threading.Event()

        def mocked_wait(timeout=None):
            wait_called.set()
            raise subprocess.TimeoutExpired(cmd=proc.args, timeout=timeout)

        def mocked_kill():
            with contextlib.suppress(Exception):
                original_kill()
            kill_called.set()

        proc.wait = mocked_wait
        proc.kill = mocked_kill

        start_time = time.monotonic()
        infer.shutdown()
        end_time = time.monotonic()

        assert end_time - start_time < 0.5
        assert infer._server is None

        assert wait_called.wait(timeout=2.0)
        assert kill_called.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# Request/response projection over a mocked httpx transport
# ---------------------------------------------------------------------------


def _infer_with_client(handler, **llama_server_kwargs) -> LlamaServerInfer:
    infer = LlamaServerInfer(_make_config(**llama_server_kwargs))
    infer._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
    return infer


def _request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="test-model", messages=[{"role": "user", "content": "hi"}], **kwargs)


class _DisconnectingRawRequest:
    """A RawRequestProxy stand-in whose is_disconnected() flips True after
    `disconnect_after` seconds; self-registers by id for a patched _poll_disconnected_ids."""

    _by_id: ClassVar[dict[str, _DisconnectingRawRequest]] = {}

    def __init__(self, disconnect_after: float):
        self._disconnect_after = disconnect_after
        self._start = asyncio.get_event_loop().time()
        self.request_id = "req-1"
        self.is_watchable = True
        self.received_at = 0.0
        _DisconnectingRawRequest._by_id[self.request_id] = self

    async def is_disconnected(self) -> bool:
        return asyncio.get_event_loop().time() - self._start >= self._disconnect_after


async def _poll_disconnected_via_fakes(request_ids: list[str]) -> list[str]:
    """Test-only BaseInfer._poll_disconnected_ids replacement: consults
    _DisconnectingRawRequest's self-registry instead of a real Ray actor."""
    return [rid for rid in request_ids if await _DisconnectingRawRequest._by_id[rid].is_disconnected()]


class TestNonStreamingProjection:
    @pytest.mark.asyncio
    async def test_strips_extension_fields_and_maps_reasoning_and_tools(self):
        raw = {
            "id": "chatcmpl-xyz",
            "object": "chat.completion",
            "created": 123,
            "model": "some-gguf",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "thinking...",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            "timings": {"predicted_ms": 42.0},  # llama.cpp extension — must not leak
        }

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"tokens": [1, 2]})
            assert request.url.path == "/v1/chat/completions"
            return httpx.Response(200, json=raw)

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert not isinstance(result, ErrorResponse)
        assert "timings" not in result.model_dump()
        choice = result.choices[0]
        assert choice.message.reasoning == "thinking..."
        assert choice.message.tool_calls[0].function.name == "get_weather"
        assert choice.finish_reason == "tool_calls"
        assert result.usage.prompt_tokens == 10
        assert result.usage.total_tokens == 14

    @pytest.mark.asyncio
    async def test_forwards_normalized_messages_and_model_name(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler)
        await infer.create_chat_completion(
            _request(tools=[{"type": "function", "function": {"name": "f"}}]), RawRequestProxy(None, {})
        )

        assert captured["payload"]["model"] == "test-model"
        assert captured["payload"]["stream"] is False
        assert captured["payload"]["tools"][0]["function"]["name"] == "f"

    @pytest.mark.asyncio
    async def test_sends_a_message_reasoning_as_reasoning_content(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler)
        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "reasoning": "greet back"},
                {"role": "user", "content": "again"},
            ],
        )
        await infer.create_chat_completion(request, RawRequestProxy(None, {}))

        assert captured["payload"]["messages"][1] == {
            "role": "assistant",
            "content": "hello",
            "reasoning_content": "greet back",
        }

    @pytest.mark.asyncio
    async def test_tool_choice_none_drops_the_tools(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler)
        await infer.create_chat_completion(
            _request(tools=[{"type": "function", "function": {"name": "f"}}], tool_choice="none"),
            RawRequestProxy(None, {}),
        )

        assert "tools" not in captured["payload"]
        assert captured["payload"]["tool_choice"] == "none"

    @pytest.mark.asyncio
    async def test_tool_choice_none_after_calls_keeps_the_tools_and_bans_the_marker(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler)
        infer.call_marker = CallMarker(248058, "<tool_call>")
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        await infer.create_chat_completion(
            ChatCompletionRequest(
                model="test-model",
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "c1", "content": "done"},
                ],
                tools=[{"type": "function", "function": {"name": "f"}}],
                tool_choice="none",
            ),
            RawRequestProxy(None, {}),
        )

        assert captured["payload"]["tools"] == [{"type": "function", "function": {"name": "f"}}]
        assert captured["payload"]["logit_bias"] == {"248058": -100.0}

    @pytest.mark.asyncio
    async def test_drops_logprobs_fields_not_yet_supported(self):
        # ChatCompletionRequest defaults top_logprobs to 0 (not None), so a naive
        # exclude_none dump forwards it; llama-server rejects that unless logprobs=true.
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler)
        await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert "logprobs" not in captured["payload"]
        assert "top_logprobs" not in captured["payload"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("budget", "requested", "expected"),
        [
            (None, {"thinking_budget_tokens": 900}, {"thinking_budget_tokens": 900}),
            (400, {}, {}),
            (400, {"thinking_budget_tokens": 100}, {"thinking_budget_tokens": 100}),
            (
                400,
                {"thinking_budget_tokens": 900, "reasoning_budget_tokens": 5000.0},
                {"thinking_budget_tokens": 400, "reasoning_budget_tokens": 400},
            ),
            (400, {"reasoning_budget_tokens": -1}, {"reasoning_budget_tokens": -1}),
        ],
    )
    async def test_the_reasoning_budget_caps_a_requests_budget(self, budget, requested, expected):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler, reasoning_budget=budget)
        await infer.create_chat_completion(_request(**requested), RawRequestProxy(None, {}))

        payload = captured["payload"]
        sent = {k: payload[k] for k in ("thinking_budget_tokens", "reasoning_budget_tokens") if k in payload}
        assert sent == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reasoning_preserve", "requested", "expected"),
        [
            (None, {}, {"preserve_reasoning": None}),
            (
                None,
                {"chat_template_kwargs": {"enable_thinking": False}},
                {"preserve_reasoning": None, "enable_thinking": False},
            ),
            (None, {"chat_template_kwargs": {"preserve_reasoning": True}}, {"preserve_reasoning": True}),
            (True, {}, None),
            (False, {"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
        ],
    )
    async def test_an_unset_reasoning_preserve_keeps_the_templates_default(
        self, reasoning_preserve, requested, expected
    ):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}},
            )

        infer = _infer_with_client(handler, reasoning_preserve=reasoning_preserve)
        await infer.create_chat_completion(_request(**requested), RawRequestProxy(None, {}))

        assert captured["payload"].get("chat_template_kwargs") == expected

    @pytest.mark.asyncio
    async def test_rejects_unsupported_image_content(self):
        infer = _infer_with_client(lambda request: httpx.Response(500))
        request = _request()
        request.messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        result = await infer.create_chat_completion(request, RawRequestProxy(None, {}))
        assert isinstance(result, ErrorResponse)

    @pytest.mark.asyncio
    async def test_http_error_becomes_error_response(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "bad request"}})

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))
        assert isinstance(result, ErrorResponse)
        assert "bad request" in result.error.message

    @pytest.mark.asyncio
    async def test_disconnect_aborts_inflight_request_without_waiting_for_response(self):
        # A client disconnect cancels the in-flight httpx call to llama-server
        # (freeing its GPU/CPU slot) rather than waiting for a response.
        handler_finished = False

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal handler_finished
            await asyncio.sleep(10)
            handler_finished = True
            return httpx.Response(200, json={"choices": [], "usage": {}})

        infer = _infer_with_client(handler)
        with patch.object(BaseInfer, "_poll_disconnected_ids", staticmethod(_poll_disconnected_via_fakes)):
            result = await infer.create_chat_completion(_request(), _DisconnectingRawRequest(disconnect_after=0.05))

        assert isinstance(result, ErrorResponse)
        assert "disconnect" in result.error.message.lower()
        assert handler_finished is False

    @pytest.mark.asyncio
    async def test_no_client_falls_back_to_not_supported(self):
        infer = _infer_with_client(lambda request: httpx.Response(200))
        infer._client = None
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))
        assert isinstance(result, ErrorResponse)


class TestStreamingProjection:
    @pytest.mark.asyncio
    async def test_streams_deltas_tool_calls_and_final_usage(self):
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",'
            '"function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))

        chunks = [chunk async for chunk in result]
        assert chunks[-1] == "data: [DONE]\n\n"

        import json

        content = ""
        tool_call_seen = False
        usage_seen = None
        for raw in chunks[:-1]:
            payload = json.loads(raw[len("data: ") :])
            for choice in payload["choices"]:
                delta = choice["delta"]
                if delta.get("content"):
                    content += delta["content"]
                if delta.get("tool_calls"):
                    tool_call_seen = True
                    assert delta["tool_calls"][0]["function"]["name"] == "get_weather"
            if payload.get("usage"):
                usage_seen = payload["usage"]

        assert content == "Hello"
        assert tool_call_seen
        assert usage_seen is not None
        assert usage_seen["prompt_tokens"] == 5
        assert usage_seen["completion_tokens"] == 2
        assert usage_seen["total_tokens"] == 7

    @pytest.mark.asyncio
    async def test_a_stream_llama_server_refuses_is_returned_as_its_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "boom"}})

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))

        assert isinstance(result, ErrorResponse)
        assert result._http_status == 400
        assert result.error.message == "boom"

    @pytest.mark.asyncio
    async def test_a_stream_llama_server_cannot_be_reached_for_is_a_502(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))

        assert isinstance(result, ErrorResponse)
        assert result._http_status == 502
        assert "connection refused" in result.error.message

    @pytest.mark.asyncio
    async def test_a_stream_that_fails_after_it_started_ends_with_an_error_chunk(self):
        class _DropsAfterOneChunk(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
                raise httpx.ReadError("connection reset")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_DropsAfterOneChunk(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))
        chunks = [chunk async for chunk in result]

        assert "Hel" in chunks[0]
        assert any("connection reset" in c for c in chunks)
        # An SSE stream always terminates with [DONE], even on an in-band error,
        # so clients waiting for it (rather than connection close) don't hang.
        assert chunks[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_stage_b4_embedding_support(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        model_config = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.embed,
            loader=ModelLoader.llama_server,
        )
        model_config._resolved_path = "/fake/model.gguf"

        infer = LlamaServerInfer(model_config)
        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert "--embedding" in args
        finally:
            infer.shutdown()

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/embeddings"
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": [0.1, 0.2, 0.3],
                        }
                    ],
                    "model": "test-model",
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 0,
                        "total_tokens": 5,
                    },
                    "timings": "secret",  # extension field to be stripped
                },
            )

        infer_client = LlamaServerInfer(model_config)
        infer_client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")

        req = EmbeddingRequest(model="test-model", input="hello")
        res = await infer_client.create_embedding(req, RawRequestProxy(None, {}))
        assert isinstance(res, EmbeddingResponse)
        assert res.data[0].embedding == [0.1, 0.2, 0.3]
        assert "timings" not in res.model_dump()

    @pytest.mark.asyncio
    async def test_stage_b4_vision_support(self, tmp_path, monkeypatch):
        binary = _write_fake_executable(tmp_path, _FAKE_HEALTHY_SERVER)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", binary)

        # mmproj is resolved once on the driver, same as the primary model path —
        # the actor receives an already-resolved path.
        model_config = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            llama_server_config=LlamaServerConfig(mmproj="/resolved/mmproj.gguf"),
        )
        model_config._resolved_path = "/fake/model.gguf"

        infer = LlamaServerInfer(model_config)

        await infer.start()
        try:
            args = list(infer._server.proc.args)
            assert "--mmproj" in args
            assert "/resolved/mmproj.gguf" in args
        finally:
            infer.shutdown()

        # Gateway rejection of image content is skipped when mmproj is configured.
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "I see an image"}}]},
            )

        infer_client = LlamaServerInfer(model_config)
        infer_client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")

        req = ChatCompletionRequest(
            model="test-model",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                }
            ],
        )
        res = await infer_client.create_chat_completion(req, RawRequestProxy(None, {}))
        assert not isinstance(res, ErrorResponse)
        assert res.choices[0].message.content == "I see an image"

    @pytest.mark.asyncio
    async def test_stage_b4_concurrency_coupling(self):
        model_config = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            llama_server_config=LlamaServerConfig(parallel=4),
        )
        from modelship.deploy.actor_options import build_deployment_options

        opts = build_deployment_options(model_config)
        assert opts["max_ongoing_requests"] == 4

        model_config.max_ongoing_requests = 10
        opts = build_deployment_options(model_config)
        assert opts["max_ongoing_requests"] == 10

    @pytest.mark.asyncio
    async def test_stage_b4_logprobs_support(self):
        def handler(request: httpx.Request) -> httpx.Response:
            import json

            payload = json.loads(request.read())
            assert payload.get("logprobs") is True
            assert payload.get("top_logprobs") == 2
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "hello"},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "hello",
                                        "logprob": -0.1,
                                        "top_logprobs": [
                                            {"token": "hello", "logprob": -0.1},
                                            {"token": "hi", "logprob": -1.5},
                                        ],
                                    }
                                ]
                            },
                        }
                    ]
                },
            )

        model_config = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
        )
        infer_client = LlamaServerInfer(model_config)
        infer_client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")

        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            logprobs=True,
            top_logprobs=2,
        )
        res = await infer_client.create_chat_completion(req, RawRequestProxy(None, {}))
        assert not isinstance(res, ErrorResponse)
        assert res.choices[0].logprobs is not None
        assert res.choices[0].logprobs.content[0].token == "hello"
        assert res.choices[0].logprobs.content[0].top_logprobs[1].token == "hi"

    @pytest.mark.asyncio
    async def test_stage_b4_inline_json_errors_handled(self):
        def chat_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": {"message": "inline chat error detail"}},
            )

        model_config = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
        )
        infer_client = LlamaServerInfer(model_config)
        infer_client._client = httpx.AsyncClient(transport=httpx.MockTransport(chat_handler), base_url="http://test")

        res = await infer_client.create_chat_completion(_request(), RawRequestProxy(None, {}))
        assert isinstance(res, ErrorResponse)
        assert res.error.message == "inline chat error detail"

        def embed_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": "inline embedding error detail"},
            )

        model_config_embed = ModelshipModelConfig(
            name="test-model",
            model="org/test-model",
            usecase=ModelUsecase.embed,
            loader=ModelLoader.llama_server,
        )
        infer_client_embed = LlamaServerInfer(model_config_embed)
        infer_client_embed._client = httpx.AsyncClient(
            transport=httpx.MockTransport(embed_handler), base_url="http://test"
        )

        req = EmbeddingRequest(model="test-model", input="hello")
        res_embed = await infer_client_embed.create_embedding(req, RawRequestProxy(None, {}))
        assert isinstance(res_embed, ErrorResponse)
        assert res_embed.error.message == "inline embedding error detail"

    @pytest.mark.asyncio
    async def test_stage_b4_mid_stream_json_errors_handled(self):
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"error": {"message": "inline mid-stream error detail"}}\n\n'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))

        chunks = [chunk async for chunk in result]
        # First 2 are normal choices, then the error chunk, then [DONE]
        assert len(chunks) == 4
        assert "inline mid-stream error detail" in chunks[2]


def _responses_request(**kwargs) -> ResponsesRequest:
    return ResponsesRequest(model="test-model", input="hi", **kwargs)


class TestResponsesProjection:
    """LlamaServerInfer.create_response shapes items directly from
    llama-server's own parsed reasoning/tool_calls, same as the chat projection tests do."""

    @pytest.mark.asyncio
    async def test_non_stream_maps_reasoning_and_tools_to_responses_items(self):
        raw = {
            "id": "chatcmpl-xyz",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "thinking...",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            "timings": {"predicted_ms": 42.0},  # llama.cpp extension — must not leak
        }

        infer = _infer_with_client(lambda request: httpx.Response(200, json=raw))
        result = await infer.create_response(_responses_request(), RawRequestProxy(None, {}))

        assert not isinstance(result, ErrorResponse)
        assert result.object == "response"
        assert [item.type for item in result.output] == ["reasoning", "function_call"]
        assert result.output[0].summary[0].text == "thinking..."
        assert result.output[1].name == "get_weather"
        assert result.usage.input_tokens == 10

    @pytest.mark.asyncio
    async def test_background_is_not_special_cased_at_the_loader(self):
        # background:true is handled at the gateway; the loader sees only an echoed flag.
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={"choices": [], "usage": {}})

        infer = _infer_with_client(handler)
        result = await infer.create_response(_responses_request(background=True), RawRequestProxy(None, {}))

        assert not isinstance(result, ErrorResponse)
        assert called is True
        assert result.background is True

    @pytest.mark.asyncio
    async def test_no_client_falls_back_to_not_supported(self):
        infer = _infer_with_client(lambda request: httpx.Response(200))
        infer._client = None
        result = await infer.create_response(_responses_request(), RawRequestProxy(None, {}))
        assert isinstance(result, ErrorResponse)

    @pytest.mark.asyncio
    async def test_stream_events_sequence_and_forces_stream_true_on_wire(self):
        captured = {}
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))
        events = [chunk async for chunk in result]
        types = [e["type"] for e in events]

        # responses_request_to_chat hardcodes stream=False; create_response flips it
        # back to True before the wire, or llama-server answers with JSON, not SSE.
        assert captured["payload"]["stream"] is True
        assert "response.created" in types
        assert "response.output_text.delta" in types
        assert types[-1] == "response.completed"

    @pytest.mark.asyncio
    async def test_stream_mid_stream_error_emits_failed_event(self):
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"error": {"code": 400, "message": "inline mid-stream error detail"}}\n\n'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))
        events = [chunk async for chunk in result]
        types = [e["type"] for e in events]

        assert types[-1] == "response.failed"
        assert events[-1]["response"]["error"] == {
            "code": "invalid_prompt",
            "message": "inline mid-stream error detail",
        }
        assert "response.completed" not in types

    @pytest.mark.asyncio
    async def test_stream_mid_stream_server_error_is_not_relayed(self):
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"error": {"code": 500, "message": "inline mid-stream error detail"}}\n\n'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse_body.encode(), headers={"content-type": "text/event-stream"})

        infer = _infer_with_client(handler)
        result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))
        events = [chunk async for chunk in result]

        assert events[-1]["response"]["error"]["code"] == "server_error"
        assert "inline mid-stream error detail" not in events[-1]["response"]["error"]["message"]

    @pytest.mark.asyncio
    async def test_a_stream_llama_server_refuses_is_returned_as_its_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"code": 400, "message": "reasoning_effort not supported"}})

        infer = _infer_with_client(handler)
        result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))

        assert isinstance(result, ErrorResponse)
        assert result._http_status == 400
        assert result.error.message == "reasoning_effort not supported"

    @pytest.mark.asyncio
    async def test_a_client_leaving_before_llama_server_answers_ends_without_hanging(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(10)
            return httpx.Response(200, content=b"data: [DONE]\n\n")  # pragma: no cover - never reached

        infer = _infer_with_client(handler)
        with patch.object(BaseInfer, "_poll_disconnected_ids", staticmethod(_poll_disconnected_via_fakes)):
            result = await asyncio.wait_for(
                infer.create_response(_responses_request(stream=True), _DisconnectingRawRequest(disconnect_after=0.05)),
                timeout=5,
            )

        assert isinstance(result, ErrorResponse)
        assert "disconnect" in result.error.message.lower()


class TestTimeToFirstToken:
    _BODY = (
        'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}\n\n'
        "data: [DONE]\n\n"
    )

    def _infer(self) -> LlamaServerInfer:
        return _infer_with_client(lambda _request: httpx.Response(200, content=self._BODY.encode()))

    @pytest.mark.asyncio
    async def test_a_chat_stream_is_observed_once(self):
        with (
            patch.object(BaseInfer, "_poll_disconnected_ids", staticmethod(_poll_disconnected_via_fakes)),
            patch.object(base_infer, "TIME_TO_FIRST_TOKEN_SECONDS") as histogram,
        ):
            result = await self._infer().create_chat_completion(
                _request(stream=True), _DisconnectingRawRequest(disconnect_after=60)
            )
            [chunk async for chunk in result]

        histogram.observe.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_response_stream_is_observed_once(self):
        with (
            patch.object(BaseInfer, "_poll_disconnected_ids", staticmethod(_poll_disconnected_via_fakes)),
            patch.object(base_infer, "TIME_TO_FIRST_TOKEN_SECONDS") as histogram,
        ):
            result = await self._infer().create_response(
                _responses_request(stream=True), _DisconnectingRawRequest(disconnect_after=60)
            )
            [event async for event in result]

        histogram.observe.assert_called_once()


class TestCachedTokens:
    """llama-server's `prompt_tokens_details.cached_tokens` reaches the client, a 0 included."""

    @staticmethod
    def _infer(body: str) -> LlamaServerInfer:
        return _infer_with_client(lambda _request: httpx.Response(200, content=body.encode()))

    @pytest.mark.parametrize("cached", [0, 24])
    @pytest.mark.asyncio
    async def test_a_response_carries_the_cached_tokens(self, cached):
        body = json.dumps(
            {
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 6,
                    "total_tokens": 38,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )

        response = await self._infer(body).create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert response.usage.prompt_tokens_details.cached_tokens == cached

    @pytest.mark.asyncio
    async def test_a_streams_usage_carries_the_cached_tokens(self):
        infer = self._infer(
            'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":6,"total_tokens":38,'
            '"prompt_tokens_details":{"cached_tokens":24}}}\n\n'
            "data: [DONE]\n\n"
        )

        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))
        chunks = [json.loads(c[len("data: ") :]) async for c in result if c.startswith("data: {")]

        assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 24}

    def test_usage_without_details_has_none(self):
        usage = llama_server_infer._project_usage({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})

        assert usage.prompt_tokens_details is None


class TestEngineTokens:
    _TIMINGS = '"timings":{"cache_n":24,"prompt_n":8,"predicted_n":6}'

    @staticmethod
    def _infer(body: str) -> LlamaServerInfer:
        return _infer_with_client(lambda _request: httpx.Response(200, content=body.encode()))

    @pytest.mark.asyncio
    async def test_a_plain_stream_counts_its_timings(self):
        infer = self._infer(
            'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'
            f'data: {{"choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}],{self._TIMINGS}}}\n\n'
            "data: [DONE]\n\n"
        )
        with patch.object(engine_stats, "record_engine_tokens") as record:
            result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))
            [chunk async for chunk in result]

        record.assert_called_once_with("test-model", "llama_server", 32, 6)

    @pytest.mark.asyncio
    async def test_a_usage_chunk_counts_its_timings_once(self):
        infer = self._infer(
            'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":6,"total_tokens":38},'
            f"{self._TIMINGS}}}\n\n"
            "data: [DONE]\n\n"
        )
        with patch.object(engine_stats, "record_engine_tokens") as record:
            result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))
            [event async for event in result]

        record.assert_called_once_with("test-model", "llama_server", 32, 6)

    @pytest.mark.asyncio
    async def test_a_cancelled_stream_counts_nothing(self):
        infer = self._infer('data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n')
        with patch.object(engine_stats, "record_engine_tokens") as record:
            result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))
            await anext(result)
            await result.aclose()

        record.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_non_streaming_response_counts_its_timings(self):
        body = json.dumps(
            {
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 6, "total_tokens": 38},
                "timings": {"cache_n": 24, "prompt_n": 8, "predicted_n": 6},
            }
        )
        with patch.object(engine_stats, "record_engine_tokens") as record:
            await self._infer(body).create_chat_completion(_request(), RawRequestProxy(None, {}))

        record.assert_called_once_with("test-model", "llama_server", 32, 6)

    @pytest.mark.asyncio
    async def test_a_request_logs_what_it_read_reused_and_generated(self, caplog):
        body = json.dumps(
            {
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
                "timings": {"cache_n": 24, "prompt_n": 8, "prompt_ms": 400.0, "predicted_n": 6, "predicted_ms": 300.0},
            }
        )
        with caplog.at_level(logging.DEBUG, logger="modelship.infer.engine_stats"):
            await self._infer(body).create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert "prompt 32 tokens (24 cached, 8 read in 0.40s), generated 6 tokens in 0.30s" in caplog.text

    def test_timings_per_token_never_reaches_llama_server(self):
        request = _request(timings_per_token=True)

        payload = llama_server_infer._build_payload(
            request, [], model_name="test-model", reasoning_budget=None, reasoning_preserve=None
        )

        assert "timings_per_token" not in payload


_REASONED = {
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "56", "reasoning_content": "7 times 8"},
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19},
}

_REASONED_STREAM = (
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":"7 times"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":" 8"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{"content":"56"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":9,"total_tokens":19}}\n\n'
    "data: [DONE]\n\n"
)


def _infer_counting(body: dict | str, tokenized: list, tokenize_status: int = 200) -> LlamaServerInfer:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            tokenized.append(json.loads(request.content)["content"])
            return httpx.Response(tokenize_status, json={"tokens": [11, 12, 13]})
        if isinstance(body, str):
            return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=body)

    return _infer_with_client(handler)


class TestReasoningTokens:
    @pytest.mark.asyncio
    async def test_chat_counts_the_reasoning_text(self):
        tokenized = []
        infer = _infer_counting(_REASONED, tokenized)
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert tokenized == [["7 times 8"]]
        assert result.usage.completion_tokens_details.reasoning_tokens == 3

    @pytest.mark.asyncio
    async def test_chat_stream_counts_the_joined_reasoning_deltas(self):
        tokenized = []
        infer = _infer_counting(_REASONED_STREAM, tokenized)
        result = await infer.create_chat_completion(_request(stream=True), RawRequestProxy(None, {}))
        chunks = [json.loads(chunk[len("data: ") :]) async for chunk in result if "[DONE]" not in chunk]

        assert tokenized == [["7 times 8"]]
        assert chunks[-1]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 3}

    @pytest.mark.asyncio
    async def test_response_counts_the_reasoning_text(self):
        infer = _infer_counting(_REASONED, [])
        result = await infer.create_response(_responses_request(), RawRequestProxy(None, {}))

        assert result.usage.output_tokens_details.reasoning_tokens == 3

    @pytest.mark.asyncio
    async def test_response_stream_counts_the_reasoning_text(self):
        infer = _infer_counting(_REASONED_STREAM, [])
        result = await infer.create_response(_responses_request(stream=True), RawRequestProxy(None, {}))
        events = [event async for event in result]

        assert events[-1]["response"]["usage"]["output_tokens_details"]["reasoning_tokens"] == 3

    @pytest.mark.asyncio
    async def test_an_answer_without_reasoning_is_not_tokenized(self):
        tokenized = []
        body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}], "usage": {}}
        infer = _infer_counting(body, tokenized)
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert tokenized == []
        assert result.usage.completion_tokens_details is None

    @pytest.mark.asyncio
    async def test_a_failed_count_leaves_the_usage_without_the_detail(self):
        infer = _infer_counting(_REASONED, [], tokenize_status=500)
        result = await infer.create_chat_completion(_request(), RawRequestProxy(None, {}))

        assert result.usage.completion_tokens == 9
        assert result.usage.completion_tokens_details is None


class TestFindCallMarker:
    """`find_call_marker` against a llama-server stand-in that answers as b12981 does for a Qwen template."""

    @staticmethod
    def _server(*, preserved: list[int], call: str = "<tool_call>\n<function=get_weather>", fail: str | None = None):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == fail:
                return httpx.Response(500, json={"error": {"message": "no"}})
            body = json.loads(request.content)
            if request.url.path == "/apply-template":
                head = "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n"
                last = body["messages"][1]
                return httpx.Response(
                    200, json={"prompt": head + (call if last.get("tool_calls") else last["content"])}
                )
            if request.url.path == "/tokenize":
                pieces = [piece for piece in ("<tool_call>", "\n", "<function=") if piece in body["content"]]
                return httpx.Response(200, json={"tokens": [{"id": i + 100, "piece": p} for i, p in enumerate(pieces)]})
            assert body["verbose"] is True
            return httpx.Response(200, json={"__verbose": {"generation_settings": {"preserved_tokens": preserved}}})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")

    @pytest.mark.asyncio
    async def test_the_preserved_token_that_opens_the_call(self):
        assert await find_call_marker(self._server(preserved=[100]), "m") == CallMarker(100, "<tool_call>")

    @pytest.mark.asyncio
    async def test_a_call_opened_by_no_preserved_token_has_none(self):
        assert await find_call_marker(self._server(preserved=[]), "m") is None

    @pytest.mark.asyncio
    async def test_a_template_that_writes_no_call_has_none(self):
        assert await find_call_marker(self._server(preserved=[100], call="PROBE"), "m") is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/apply-template", "/tokenize", "/v1/chat/completions"])
    async def test_a_server_that_cant_say_gives_none(self, path):
        assert await find_call_marker(self._server(preserved=[100], fail=path), "m") is None
