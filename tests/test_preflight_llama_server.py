"""Tests for the LlamaServerPreflight estimator, which shells out to `llama
fit-params` rather than modelling GGUF/VRAM math itself."""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from modelship.hardware import GPUInfo, HardwareProfile
from modelship.hardware.budget import memory_budget
from modelship.infer.infer_config import (
    LlamaServerConfig,
    ModelLoader,
    ModelshipModelConfig,
    ModelUsecase,
)
from modelship.preflight import ModelNotSizedError, merge_with_user_overrides, run_preflight
from modelship.preflight.llama_cpp import LlamaServerPreflight, _FitError, _invoke


def _recommend(preflight, config, hw):
    """`preflight.recommend` with the budget the loader computes."""
    return preflight.recommend(config, hw, memory_budget(config, hw))


def _run_preflight(config, hw):
    return run_preflight(config, hw, memory_budget(config, hw))


@pytest.fixture(autouse=True)
def _cuda_node(monkeypatch):
    monkeypatch.setenv("MSHIP_VARIANT", "cuda")


def _make_config(
    *,
    resolved_path: str | None = None,
    llama_server_kwargs: dict | None = None,
    num_gpus: float = 0,
    num_cpus: float = 0.1,
    usecase: ModelUsecase = ModelUsecase.generate,
) -> ModelshipModelConfig:
    cfg = ModelshipModelConfig(
        name="test-model",
        model="org/test-model",
        usecase=usecase,
        loader=ModelLoader.llama_server,
        llama_server_config=LlamaServerConfig(**(llama_server_kwargs or {})),
        num_gpus=num_gpus,
        num_cpus=num_cpus,
    )
    cfg._resolved_path = resolved_path
    return cfg


def _write_dummy_gguf(tmp_path: Path) -> Path:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"\0" * 1024)
    return path


def _write_sized_gguf(tmp_path: Path, name: str, mib: int) -> Path:
    path = tmp_path / name
    with path.open("wb") as f:
        f.truncate(mib * 1024**2)
    return path


def _write_fake_binary(tmp_path: Path) -> str:
    path = tmp_path / "llama"
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def _fit_call(run) -> list[str]:
    """The fit-params call that solves the fit; the memory-estimate calls carry `-fitp`."""
    return next(call[0][0] for call in run.call_args_list if "-fitp" not in call[0][0])


def _fit_result(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class TestLlamaServerPreflightDeclines:
    def test_no_resolved_path_skips(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=None)
        with patch("subprocess.run") as run:
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        run.assert_not_called()
        assert rec == {}

    def test_non_gguf_resolved_path_skips(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        non_gguf = tmp_path / "model.safetensors"
        non_gguf.write_bytes(b"\0" * 1024)
        cfg = _make_config(resolved_path=str(non_gguf))
        with patch("subprocess.run") as run:
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        run.assert_not_called()
        assert rec == {}

    def test_missing_binary_skips(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", str(tmp_path / "nonexistent"))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)))
        with patch("subprocess.run") as run:
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        run.assert_not_called()
        assert rec == {}

    def test_everything_pinned_runs_no_fit(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=2,
            llama_server_kwargs={"n_ctx": 4096, "n_gpu_layers": 20, "tensor_split": [1.0, 1.0]},
        )
        with patch("subprocess.run", return_value=_ESTIMATE) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        assert all("-fitp" in call[0][0] for call in run.call_args_list)
        assert rec == {}


class TestLlamaServerPreflightParsing:
    def test_full_fit_maps_ctx_and_layers(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2)
        with patch("subprocess.run", return_value=_fit_result("-c 190720 -ngl 65 -ts 31,34\n")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec["n_ctx"] == 190720
        assert rec["n_gpu_layers"] == 65
        assert rec["tensor_split"] == [31.0, 34.0]

    def test_a_moe_partial_offload_maps_its_tensor_overrides(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        # Qwen3-30B-A3B's answer from b11769 on a Radeon 8060S.
        line = (
            '-c 512 -ngl 49 -ot "blk\\.47\\.ffn_(gate|gate_up|down).*=CPU,'
            'blk\\.48\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"\n'
        )
        with patch("subprocess.run", return_value=_fit_result(line)):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {
            "n_ctx": 512,
            "n_gpu_layers": 49,
            "override_tensor": [
                "blk\\.47\\.ffn_(gate|gate_up|down).*=CPU",
                "blk\\.48\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU",
            ],
        }

    def test_flags_parse_in_any_order(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2)
        with patch("subprocess.run", return_value=_fit_result('-c 4096 -ngl 49 -ot "exps=CPU" -ts 3,1\n')):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec["tensor_split"] == [3.0, 1.0]
        assert rec["override_tensor"] == ["exps=CPU"]

    @pytest.mark.parametrize(
        "line",
        ['-c 4096 -ngl 49 -ot "exps=CPU\n', "-c 4096 -ngl 49 -sm row\n", "-c 4096 -ngl\n", "-c 4096\n"],
        ids=["unbalanced quote", "unknown flag", "missing value", "no -ngl"],
    )
    def test_a_malformed_line_is_unparseable(self, tmp_path, monkeypatch, line):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result(line)):
            assert _recommend(LlamaServerPreflight(), cfg, HardwareProfile()) == {}

    def test_a_negative_ngl_is_not_recorded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result("-c 40960 -ngl -1\n")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec["n_ctx"] == 40960
        assert "n_gpu_layers" not in rec

    def test_ctx_divided_across_parallel_slots(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"parallel": 4}
        )
        with patch("subprocess.run", return_value=_fit_result("-c 16384 -ngl 33\n")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec["n_ctx"] == 4096

    @pytest.mark.parametrize("n_ctx", [None, 16384])
    def test_a_shared_context_is_fitted_as_one_slots(self, tmp_path, monkeypatch, n_ctx):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=1,
            llama_server_kwargs={"parallel": 4, "kv_unified": True} | ({} if n_ctx is None else {"n_ctx": n_ctx}),
        )
        with patch("subprocess.run", return_value=_fit_result("-c 16384 -ngl 33\n")) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("--parallel") + 1] == "1"
        assert ("-c" in args) == (n_ctx is not None)
        assert not [arg for arg in args if "kv-unified" in arg]
        assert rec["n_ctx"] == 16384

    def test_no_context_per_slot_declines(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"parallel": 64}
        )
        with patch("subprocess.run", return_value=_fit_result("-c 32 -ngl 33\n")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {}

    def test_a_small_pinned_context_is_kept(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"n_ctx": 200}
        )
        with patch("subprocess.run", return_value=_fit_result("-c 200 -ngl 33\n")) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert _fit_call(run)[_fit_call(run).index("-c") + 1] == "200"
        assert rec["n_ctx"] == 200

    def test_the_fit_sends_no_context_floor(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 33\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert "-fitc" not in args
        assert "-c" not in args

    def test_nonzero_exit_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result(returncode=1, stderr="error: invalid argument")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {}

    def test_timeout_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["llama"], timeout=30)):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {}

    def test_unparseable_output_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result("not the expected format\n")):
            rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {}


class TestLlamaServerPreflightArgs:
    @pytest.mark.parametrize("variant", ["cuda", "cpu", "vulkan", "metal"])
    def test_cpu_only_passes_device_none(self, tmp_path, monkeypatch, variant):
        monkeypatch.setenv("MSHIP_VARIANT", variant)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0)
        with patch("subprocess.run", side_effect=[_ESTIMATE, _fit_result("-c 4096 -ngl -1\n")]) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        args = _fit_call(run)
        assert args[args.index("--device") + 1] == "none"

    def test_a_metal_gpu_deploy_omits_device_flag(self, tmp_path, monkeypatch):
        """Metal is linked into the build, so it can't fail to load."""
        monkeypatch.setenv("MSHIP_VARIANT", "metal")
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert "--device" not in run.call_args[0][0]

    @pytest.mark.parametrize(
        ("variant", "num_gpus", "devices"),
        [
            ("vulkan", 1, "Vulkan0"),
            ("vulkan", 0.5, "Vulkan0"),
            ("vulkan", 2, "Vulkan0,Vulkan1"),
            ("cuda", 1, "CUDA0"),
            ("cuda", 0.5, "CUDA0"),
            ("cuda", 2, "CUDA0,CUDA1"),
        ],
    )
    def test_a_gpu_deploy_names_its_devices(self, tmp_path, monkeypatch, variant, num_gpus, devices):
        """A dlopen'd backend that didn't load then fails the deploy instead of running on CPU."""
        monkeypatch.setenv("MSHIP_VARIANT", variant)
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=num_gpus)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("--device") + 1] == devices

    def test_pinned_n_ctx_forwarded_as_total(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=1,
            llama_server_kwargs={"n_ctx": 8192, "parallel": 2},
        )
        with patch("subprocess.run", return_value=_fit_result("-c 16384 -ngl 18 -ts 10,8\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("-c") + 1] == "16384"

    def test_pinned_n_gpu_layers_forwarded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"n_gpu_layers": 20}
        )
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 20\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("-ngl") + 1] == "20"

    def test_pinned_tensor_split_forwarded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=2,
            llama_server_kwargs={"tensor_split": [3.0, 1.0]},
        )
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 18\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("-ts") + 1] == "3.0,1.0"

    @pytest.mark.parametrize(("num_gpus", "forwarded"), [(1, True), (0, False)])
    def test_set_override_tensor_forwarded_only_with_a_gpu(self, tmp_path, monkeypatch, num_gpus, forwarded):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=num_gpus,
            llama_server_kwargs={"override_tensor": ["blk\\.0\\.ffn_.*_exps=CPU", "blk\\.1\\.ffn_.*_exps=CPU"]},
        )
        fit = _fit_result("-c 4096 -ngl 18\n")
        with patch("subprocess.run", side_effect=[fit, _ESTIMATE] if num_gpus else [_ESTIMATE, fit]) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        args = _fit_call(run)
        if forwarded:
            assert args[args.index("-ot") + 1] == "blk\\.0\\.ffn_.*_exps=CPU,blk\\.1\\.ffn_.*_exps=CPU"
        else:
            assert "-ot" not in args

    def test_engine_tunables_forwarded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=1,
            llama_server_kwargs={"ubatch_size": 2048, "flash_attn": "off", "cache_type_k": "q8_0"},
        )
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        args = _fit_call(run)
        assert args[args.index("-ub") + 1] == "2048"
        assert args[args.index("-fa") + 1] == "off"
        assert args[args.index("-ctk") + 1] == "q8_0"

    def test_fractional_num_gpus_converts_share_to_margin(self, tmp_path, monkeypatch):
        # Declared share is half of a 16 GiB GPU with 10 GiB currently free:
        # margin = free - share + 1024 MiB.
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0.5)
        hw = HardwareProfile(gpus=[GPUInfo(0, 10 * 1024**3, "test", total_bytes=16 * 1024**3)])
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, hw)
        args = _fit_call(run)
        expected = (10 * 1024) - (8 * 1024) + 1024
        assert args[args.index("-fitt") + 1] == str(expected)

    def test_whole_gpu_uses_flat_margin(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2)
        hw = HardwareProfile(gpus=[GPUInfo(0, 10 * 1024**3, "a"), GPUInfo(1, 8 * 1024**3, "b")])
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, hw)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == "1024"

    def test_a_whole_igpu_margin_absorbs_ram_held_elsewhere(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        gpu = GPUInfo(0, 35 * 1024**3, "igpu", total_bytes=56 * 1024**3, engine_free_bytes=56 * 1024**3)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile(gpus=[gpu]))
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str((56 - 35) * 1024 + 1024)

    def test_a_whole_shared_memory_gpu_keeps_the_reserve_free(self, tmp_path, monkeypatch):
        """On GB10, llama.cpp sees MemAvailable as free, so its margin is the reserve plus 1 GiB."""
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        reserve_mib = int(128 * 1024 * 0.10) + 1024
        gpu = GPUInfo(
            0,
            (100 * 1024 - reserve_mib) * 1024**2,
            "GB10",
            total_bytes=128 * 1024**3,
            engine_free_bytes=100 * 1024**3,
            shared_memory=True,
        )
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile(gpus=[gpu]))
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str(reserve_mib + 1024)

    def test_a_fractional_shared_memory_gpu_is_capped_at_its_share(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0.5)
        gpu = GPUInfo(
            0, 90 * 1024**3, "GB10", total_bytes=128 * 1024**3, engine_free_bytes=100 * 1024**3, shared_memory=True
        )
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile(gpus=[gpu]))
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str((100 - 64) * 1024 + 1024)

    def test_a_fractional_igpu_margin_is_against_llama_cpps_own_figure(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0.5)
        gpu = GPUInfo(0, 35 * 1024**3, "igpu", total_bytes=56 * 1024**3, engine_free_bytes=56 * 1024**3)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, HardwareProfile(gpus=[gpu]))
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str((56 - 28) * 1024 + 1024)

    def test_a_share_above_free_memory_is_capped_at_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0.9)
        hw = HardwareProfile(gpus=[GPUInfo(0, 4 * 1024**3, "test", total_bytes=16 * 1024**3)])
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")) as run:
            _recommend(LlamaServerPreflight(), cfg, hw)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == "1024"


_CPU_HW = HardwareProfile(ram_bytes=16 * 1024**3, available_ram_bytes=12 * 1024**3)
# 12 GiB free, less 5% of 16 GiB, the 5% OOM headroom and 1024 MiB.
_CPU_BUDGET_MIB = 9625
_PHYSICAL_MIB = 32768
_FIT_STDOUT = "-c 4096 -ngl -1\n"
_ALL_PINNED = {"n_ctx": 4096, "n_gpu_layers": 20, "tensor_split": [1.0, 1.0]}
_ESTIMATE = _fit_result("Host 0 100 10\n")
_CANNOT_FIT = _fit_result(
    returncode=1,
    stderr=(
        "0.00.792.099 W common_fit_params: failed to fit params to free device memory: abort\n"
        "0.00.792.120 E llama_fit_params: failed to fit CLI arguments to free memory, exiting...\n"
    ),
)


class TestLlamaServerPreflightCpuBudget:
    @pytest.fixture(autouse=True)
    def _fake_host(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
        monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)
        monkeypatch.setattr("modelship.preflight.llama_cpp.physical_ram_mib", lambda: _PHYSICAL_MIB)
        monkeypatch.setattr("modelship.hardware.ram.physical_ram_mib", lambda: _PHYSICAL_MIB)

    def test_margin_is_the_ram_outside_the_budget(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)))
        results = [_fit_result("Host 0 100 10\n"), _fit_result(_FIT_STDOUT)]
        with patch("subprocess.run", side_effect=results) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str(_PHYSICAL_MIB - _CPU_BUDGET_MIB)
        assert rec["n_ctx"] == 4096

    def test_weights_outside_the_estimate_widen_the_margin(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_sized_gguf(tmp_path, "model.gguf", 5)))
        results = [_fit_result("Host 2 100 10\n"), _fit_result(_FIT_STDOUT)]
        with patch("subprocess.run", side_effect=results) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str(_PHYSICAL_MIB - _CPU_BUDGET_MIB + 3)

    def test_split_gguf_parts_are_summed(self, tmp_path):
        first = _write_sized_gguf(tmp_path, "model-00001-of-00002.gguf", 3)
        _write_sized_gguf(tmp_path, "model-00002-of-00002.gguf", 4)
        cfg = _make_config(resolved_path=str(first))
        results = [_fit_result("Host 2 100 10\n"), _fit_result(_FIT_STDOUT)]
        with patch("subprocess.run", side_effect=results) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str(_PHYSICAL_MIB - _CPU_BUDGET_MIB + 5)

    def test_estimate_call_reuses_the_fit_arguments(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), llama_server_kwargs={"n_ctx": 8192})
        results = [_fit_result("Host 0 100 10\n"), _fit_result("-c 8192 -ngl -1\n")]
        with patch("subprocess.run", side_effect=results) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        estimate_args = run.call_args_list[0][0][0]
        assert estimate_args[estimate_args.index("-fitp") + 1] == "on"
        assert estimate_args[estimate_args.index("-fit") + 1] == "off"
        assert estimate_args[estimate_args.index("--device") + 1] == "none"
        assert estimate_args[estimate_args.index("-c") + 1] == "8192"
        assert "-fitt" not in estimate_args

    @pytest.mark.parametrize("estimate", [_fit_result(returncode=1), _fit_result("not a memory table\n")])
    def test_an_unreadable_estimate_fails_the_load(self, tmp_path, estimate):
        cfg = _make_config(resolved_path=str(_write_sized_gguf(tmp_path, "model.gguf", 5)))
        with patch("subprocess.run", return_value=estimate) as run, pytest.raises(ModelNotSizedError):
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        assert run.call_count == 1

    def test_free_ram_below_the_reserve_leaves_no_budget(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)))
        hw = HardwareProfile(ram_bytes=16 * 1024**3, available_ram_bytes=1024**3)
        with (
            patch("subprocess.run", side_effect=[_ESTIMATE, _CANNOT_FIT]) as run,
            pytest.raises(ModelNotSizedError, match="where 0 MiB of RAM"),
        ):
            _recommend(LlamaServerPreflight(), cfg, hw)
        args = _fit_call(run)
        assert args[args.index("-fitt") + 1] == str(_PHYSICAL_MIB)

    def test_a_gpu_deploy_fits_its_gpu_not_the_ram_budget(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        results = [_fit_result("-c 4096 -ngl 10\n"), _fit_result("CUDA0 900 100 100\nHost 100 10 10\n")]
        with patch("subprocess.run", side_effect=results) as run:
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        fit_args = run.call_args_list[0][0][0]
        assert fit_args[fit_args.index("-fitt") + 1] == "1024"

    def test_a_fit_that_exits_non_zero_fails_the_load(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)))
        with (
            patch("subprocess.run", side_effect=[_ESTIMATE, _CANNOT_FIT]),
            pytest.raises(ModelNotSizedError) as failure,
        ):
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        assert str(failure.value) == (
            f"could not be sized for this node, where {_CPU_BUDGET_MIB} MiB of RAM is available to it: "
            "fit-params exited 1: llama_fit_params: failed to fit CLI arguments to free memory, exiting. "
            "Give the node more free memory or lower n_ctx on its models, "
            "or set preflight: false on this model to load it without this check."
        )

    def test_an_argument_error_is_reported_not_the_usage_text_after_it(self):
        stderr = (
            'error while handling argument "--device": invalid device: CUDA0\n\n'
            "usage:\n-dev,  --device <dev1,dev2,..>          comma-separated list of devices\n\n\n"
            "to show complete usage, run with -h\n"
        )
        with (
            patch("subprocess.run", return_value=_fit_result(returncode=1, stderr=stderr)),
            pytest.raises(_FitError) as failure,
        ):
            _invoke(["llama", "fit-params"])
        assert (
            str(failure.value) == 'fit-params exited 1: error while handling argument "--device": invalid device: CUDA0'
        )

    @pytest.mark.parametrize(
        ("parallel", "fit"),
        [
            (1, subprocess.TimeoutExpired(cmd=["llama"], timeout=30)),
            (1, _fit_result("not the expected format\n")),
            (64, _fit_result("-c 32 -ngl -1\n")),
        ],
        ids=["timeout", "unparseable", "no context per slot"],
    )
    def test_a_fit_without_a_usable_context_fails_the_load(self, tmp_path, parallel, fit):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), llama_server_kwargs={"parallel": parallel})
        with patch("subprocess.run", side_effect=[_ESTIMATE, fit]), pytest.raises(ModelNotSizedError):
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)

    def test_a_deploy_with_all_three_fields_set_is_still_checked(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), llama_server_kwargs=_ALL_PINNED)
        with patch("subprocess.run", side_effect=[_ESTIMATE, _CANNOT_FIT]), pytest.raises(ModelNotSizedError):
            _recommend(LlamaServerPreflight(), cfg, _CPU_HW)

    def test_a_failed_fit_on_a_gpu_deploy_keeps_the_defaults(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_CANNOT_FIT) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        assert run.call_count == 1
        assert rec == {}


class TestLlamaServerPreflightThreads:
    def test_threads_recommended_even_when_fit_declines(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", str(tmp_path / "nonexistent"))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_cpus=8)
        rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert rec == {"threads": 8}

    def test_default_fractional_num_cpus_has_no_threads_recommendation(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)))  # num_cpus defaults to 0.1
        rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert "threads" not in rec

    def test_user_set_threads_wins_at_merge_level(self):
        merged = merge_with_user_overrides({"threads": 4}, {"threads": 16}, model_name="m")
        assert merged["threads"] == 16

    def test_threads_declined_when_it_would_undercut_parallel_slots(self, tmp_path, monkeypatch):
        # num_cpus=2 with parallel=4: capping to 2 threads would starve the 4 concurrent
        # slots of compute — decline and let llama-server keep all cores.
        monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_cpus=2, llama_server_kwargs={"parallel": 4}
        )
        rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
        assert "threads" not in rec

    def test_threads_recommended_when_it_covers_parallel_slots(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_cpus=4, llama_server_kwargs={"parallel": 4}
        )
        with patch("subprocess.run", side_effect=[_ESTIMATE, _fit_result("-c 4096 -ngl -1\n")]):
            rec = _recommend(LlamaServerPreflight(), cfg, _CPU_HW)
        assert rec["threads"] == 4


class TestRunPreflightDispatch:
    def test_run_preflight_dispatches_to_llama_server(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        with patch("subprocess.run", return_value=_fit_result("-c 4096 -ngl 10\n")):
            rec = _run_preflight(cfg, HardwareProfile())
        assert rec["n_ctx"] == 4096


class TestLlamaServerPreflightGpuRam:
    """fit-params fits a GPU deploy to its GPUs only; what it leaves in RAM is checked against free RAM."""

    @pytest.fixture(autouse=True)
    def _fake_host(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))
        monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
        monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)

    @staticmethod
    def _recommend(cfg, results, hw=_CPU_HW):
        with patch("subprocess.run", side_effect=results) as run:
            rec = _recommend(LlamaServerPreflight(), cfg, hw)
        return rec, run

    def test_the_estimate_is_for_the_fitted_launch(self, tmp_path):
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"parallel": 2}
        )
        fit = _fit_result('-c 16384 -ngl 49 -ot "blk\\.47\\.ffn_.*=CPU"\n')
        rec, run = self._recommend(cfg, [fit, _fit_result("CUDA0 7000 300 300\nHost 3000 400 24\n")])
        assert rec["n_ctx"] == 8192
        estimate_args = run.call_args_list[1][0][0]
        assert estimate_args[estimate_args.index("-c") + 1] == "16384"
        assert estimate_args[estimate_args.index("-ngl") + 1] == "49"
        assert estimate_args[estimate_args.index("-ot") + 1] == "blk\\.47\\.ffn_.*=CPU"
        assert estimate_args[estimate_args.index("--device") + 1] == "CUDA0"
        assert estimate_args[estimate_args.index("-fit") + 1] == "off"
        assert estimate_args[estimate_args.index("-fitp") + 1] == "on"
        assert "-fitt" not in estimate_args
        assert "-fitc" not in estimate_args

    def test_the_estimate_counts_a_shared_context_once(self, tmp_path):
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)),
            num_gpus=1,
            llama_server_kwargs={"parallel": 2, "kv_unified": True},
        )
        results = [_fit_result("-c 16384 -ngl 49\n"), _fit_result("CUDA0 7000 300 300\nHost 3000 400 24\n")]
        _, run = self._recommend(cfg, results)
        estimate_args = run.call_args_list[1][0][0]
        assert estimate_args[estimate_args.index("--parallel") + 1] == "1"
        assert estimate_args[estimate_args.index("-c") + 1] == "16384"

    def test_a_full_offload_is_estimated_as_one(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        _, run = self._recommend(
            cfg, [_fit_result("-c 4096 -ngl -1\n"), _fit_result("CUDA0 9000 300 300\nHost 166 0 24\n")]
        )
        estimate_args = run.call_args_list[1][0][0]
        assert estimate_args[estimate_args.index("-ngl") + 1] == "-1"

    def test_a_part_in_ram_that_fits_passes(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=0.5)
        hw = HardwareProfile(
            gpus=[GPUInfo(0, 16 * 1024**3, "test", total_bytes=16 * 1024**3)],
            ram_bytes=_CPU_HW.ram_bytes,
            available_ram_bytes=_CPU_HW.available_ram_bytes,
        )
        rec, _ = self._recommend(
            cfg, [_fit_result("-c 4096 -ngl 20\n"), _fit_result("CUDA0 7000 300 300\nHost 9000 400 24\n")], hw
        )
        assert rec["n_gpu_layers"] == 20

    def test_a_part_in_ram_that_doesnt_fit_fails_the_load(self, tmp_path):
        # Qwen3-30B-A3B Q4_K_M with 20 layers on a Radeon 8060S, b12465.
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        results = [_fit_result("-c 8192 -ngl 20\n"), _fit_result("Vulkan0 7186 304 312\nHost 10576 464 24\n")]
        with pytest.raises(ModelNotSizedError) as failure:
            self._recommend(cfg, results)
        assert str(failure.value) == (
            f"needs 11064 MiB of RAM for the part that doesn't fit on its GPU, and {_CPU_BUDGET_MIB} MiB is "
            "available to it. Give it more of the GPU (num_gpus), use a smaller quant or free RAM on the node, "
            "or set preflight: false on this model to load it without this check."
        )

    def test_weights_outside_the_estimate_count(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_sized_gguf(tmp_path, "model.gguf", 9000)), num_gpus=1)
        results = [_fit_result("-c 4096 -ngl 20\n"), _fit_result("CUDA0 500 300 300\nHost 500 100 24\n")]
        with pytest.raises(ModelNotSizedError, match="needs 8624 MiB of RAM"):
            self._recommend(cfg, results, HardwareProfile(ram_bytes=16 * 1024**3, available_ram_bytes=8 * 1024**3))

    def test_a_deploy_with_all_three_fields_set_is_still_checked(self, tmp_path):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2, llama_server_kwargs=_ALL_PINNED)
        with pytest.raises(ModelNotSizedError):
            self._recommend(cfg, [_fit_result("CUDA0 1 1 1\nCUDA1 1 1 1\nHost 20000 0 0\n")])
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2, llama_server_kwargs=_ALL_PINNED)
        rec, run = self._recommend(cfg, [_fit_result("CUDA0 1 1 1\nCUDA1 1 1 1\nHost 100 0 0\n")])
        assert rec == {}
        estimate_args = run.call_args[0][0]
        assert estimate_args[estimate_args.index("-ngl") + 1] == "20"
        assert estimate_args[estimate_args.index("-ts") + 1] == "1.0,1.0"

    @pytest.mark.parametrize("estimate", [_fit_result(returncode=1), _fit_result("not a memory table\n")])
    def test_an_unreadable_estimate_keeps_the_fit(self, tmp_path, estimate, caplog):
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        rec, _ = self._recommend(cfg, [_fit_result("-c 4096 -ngl 20\n"), estimate])
        assert rec == {"n_ctx": 4096, "n_gpu_layers": 20}
        assert "the part left in RAM is not checked" in caplog.text

    def _igpu(self, *, shared_memory: bool) -> HardwareProfile:
        gpu = GPUInfo(0, 30 * 1024**3, "igpu", total_bytes=56 * 1024**3, shared_memory=shared_memory)
        return HardwareProfile(gpus=[gpu], ram_bytes=_CPU_HW.ram_bytes, available_ram_bytes=_CPU_HW.available_ram_bytes)

    def test_a_gpu_that_uses_system_ram_counts_both_parts_against_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr("modelship.preflight.llama_cpp.shared_gpu_free_bytes", lambda: 20 * 1024**3)
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        results = [_fit_result("-c 4096 -ngl 30\n"), _fit_result("Vulkan0 15000 1000 500\nHost 5000 300 24\n")]
        with pytest.raises(ModelNotSizedError, match="needs 21824 MiB of system RAM, which its GPU shares, and 20480"):
            self._recommend(cfg, results, self._igpu(shared_memory=True))

    def test_a_gpu_with_its_own_memory_counts_only_the_part_in_ram(self, tmp_path, monkeypatch):
        monkeypatch.setattr("modelship.preflight.llama_cpp.shared_gpu_free_bytes", lambda: 20 * 1024**3)
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1)
        results = [_fit_result("-c 4096 -ngl 30\n"), _fit_result("Vulkan0 15000 1000 500\nHost 5000 300 24\n")]
        rec, _ = self._recommend(cfg, results, self._igpu(shared_memory=False))
        assert rec["n_gpu_layers"] == 30

    def test_only_the_gpus_that_use_system_ram_count_against_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr("modelship.preflight.llama_cpp.shared_gpu_free_bytes", lambda: 5 * 1024**3)
        cfg = _make_config(resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=2)
        gpus = [
            GPUInfo(0, 16 * 1024**3, "discrete", total_bytes=16 * 1024**3),
            GPUInfo(1, 4 * 1024**3, "igpu", total_bytes=8 * 1024**3, shared_memory=True),
        ]
        hw = HardwareProfile(gpus=gpus, ram_bytes=_CPU_HW.ram_bytes, available_ram_bytes=_CPU_HW.available_ram_bytes)
        results = [_fit_result("-c 4096 -ngl 30\n"), _fit_result("CUDA0 15000 0 0\nCUDA1 3000 0 0\nHost 1000 0 0\n")]
        rec, _ = self._recommend(cfg, results, hw)
        assert rec["n_gpu_layers"] == 30

    def test_the_projector_counts_on_a_gpu_that_uses_system_ram(self, tmp_path, monkeypatch):
        monkeypatch.setattr("modelship.preflight.llama_cpp.shared_gpu_free_bytes", lambda: 20 * 1024**3)
        mmproj = _write_sized_gguf(tmp_path, "mmproj.gguf", 3000)
        cfg = _make_config(
            resolved_path=str(_write_dummy_gguf(tmp_path)), num_gpus=1, llama_server_kwargs={"mmproj": str(mmproj)}
        )
        results = [_fit_result("-c 4096 -ngl 30\n"), _fit_result("Vulkan0 15000 0 0\nHost 3000 0 0\n")]
        with pytest.raises(ModelNotSizedError, match="needs 21000 MiB of system RAM"):
            self._recommend(cfg, results, self._igpu(shared_memory=True))


class TestEmbeddingBatch:
    """An encoder's batch has to hold its longest input: llama-server refuses an input over one batch."""

    @pytest.fixture
    def preflight(self, tmp_path, monkeypatch):
        """Runs preflight for an embedding model that fit-params logs as `causal` with a 2048-token training
        context; returns the recommendation and the fit's own call."""
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", _write_fake_binary(tmp_path))

        def run(causal: int = 0, usecase=ModelUsecase.embed, log: str | None = None, fit=None, **server_kwargs):
            if log is None:
                log = f"0.1 D print_info: n_ctx_train           = 2048\n0.1 D print_info: causal attn           = {causal}\n"
            cfg = _make_config(
                resolved_path=str(_write_dummy_gguf(tmp_path)),
                num_gpus=1,
                llama_server_kwargs=server_kwargs,
                usecase=usecase,
            )
            fit = fit or _fit_result("-c 2048 -ngl 13\n")

            def answer(args, **_):
                return _fit_result(stderr=log) if "-v" in args else fit

            with patch("subprocess.run", side_effect=answer) as calls:
                rec = _recommend(LlamaServerPreflight(), cfg, HardwareProfile())
            return rec, _fit_call(calls)

        return run

    def test_an_encoder_gets_its_whole_context(self, preflight):
        rec, fit_args = preflight()
        assert (rec["n_batch"], rec["ubatch_size"]) == (2048, 2048)
        assert fit_args[fit_args.index("-b") + 1] == "2048"
        assert fit_args[fit_args.index("-ub") + 1] == "2048"

    @pytest.mark.parametrize(("n_ctx", "batch"), [(1024, 1024), (8192, 2048)])
    def test_a_set_n_ctx_counts_up_to_the_training_context(self, preflight, n_ctx, batch):
        rec, _ = preflight(n_ctx=n_ctx)
        assert (rec["n_batch"], rec["ubatch_size"]) == (batch, batch)

    def test_the_fit_counts_the_users_batch(self, preflight):
        _, fit_args = preflight(ubatch_size=1024)
        assert fit_args[fit_args.index("-ub") + 1] == "1024"

    def test_kept_when_the_fit_fails(self, preflight):
        rec, _ = preflight(fit=_fit_result(returncode=1))
        assert rec == {"n_batch": 2048, "ubatch_size": 2048}

    @pytest.mark.parametrize("kwargs", [{"causal": 1}, {"log": "nothing about the model"}])
    def test_no_recommendation_leaves_the_batch_to_llama_cpp(self, preflight, kwargs):
        rec, fit_args = preflight(**kwargs)
        assert not {"n_batch", "ubatch_size"} & rec.keys()
        assert not {"-b", "-ub"} & set(fit_args)

    def test_another_usecase_is_not_asked_about(self, preflight):
        rec, fit_args = preflight(usecase=ModelUsecase.generate)
        assert "ubatch_size" not in rec
        assert not {"-b", "-ub"} & set(fit_args)
