import os
import sys
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from modelship import launcher
from modelship.utils.cli import parse_args
from modelship.utils.config_schema import ModelLoader


@pytest.fixture(autouse=True)
def _no_local_ray_nodes():
    """`info` lists the clusters of this machine's Ray nodes; tests see none unless they say so."""
    with patch("ray._private.services.find_gcs_addresses", return_value=frozenset()) as scan:
        yield scan


class TestGuardPythonVersion:
    def test_matching_version_passes(self):
        with patch.object(launcher.sys, "version_info", (3, 12, 15, "final", 0)):
            launcher._guard_python_version()  # no raise

    def test_mismatched_version_exits(self):
        with (
            patch.object(launcher.sys, "version_info", (3, 11, 4, "final", 0)),
            pytest.raises(SystemExit) as exc,
        ):
            launcher._guard_python_version()
        assert exc.value.code == 1


class TestCheckCapabilities:
    @pytest.mark.parametrize(
        ("loader", "num_gpus"),
        [(ModelLoader.vllm, 1), (ModelLoader.llama_server, 0), (ModelLoader.sherpa_onnx, 1)],
    )
    def test_passes_a_model_the_node_runs(self, loader, num_gpus):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda"}, clear=True),
            patch.object(launcher, "installed_loaders", return_value=("vllm",)),
        ):
            launcher._check_capabilities([SimpleNamespace(name="m", loader=loader, num_gpus=num_gpus)])

    def test_exits_naming_a_model_the_node_doesnt_run(self):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda"}, clear=True),
            pytest.raises(SystemExit, match="model 'm' uses loader: vllm with num_gpus: 0, which a cuda node"),
        ):
            launcher._check_capabilities([SimpleNamespace(name="m", loader=ModelLoader.vllm, num_gpus=0)])

    def test_exits_naming_a_loader_the_node_hasnt_installed(self):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda"}, clear=True),
            patch.object(launcher, "installed_loaders", return_value=()),
            pytest.raises(
                SystemExit,
                match="Run: mship bootstrap --cuda --extra-loaders vllm; in a container, set MSHIP_EXTRA_LOADERS=vllm ",
            ),
        ):
            launcher._check_capabilities([SimpleNamespace(name="m", loader=ModelLoader.vllm, num_gpus=1)])


class TestValidateConfig:
    def _write(self, tmp_path, body):
        path = tmp_path / "models.yaml"
        path.write_text(body)
        return str(path)

    def _args(self, *argv):
        return parse_args("deploy", list(argv))

    def test_absent_config_returns_none(self):
        assert launcher._validate_config(self._args()) is None

    def test_missing_explicit_config_exits(self, tmp_path):
        with pytest.raises(SystemExit) as exc:
            launcher._validate_config(self._args("--config", str(tmp_path / "nope.yaml")))
        assert exc.value.code == 1

    def test_unknown_loader_exits(self, tmp_path):
        config = self._write(tmp_path, "models:\n  - name: m\n    loader: nope\n    model: x\n")
        with pytest.raises(SystemExit) as exc:
            launcher._validate_config(self._args("--config", config))
        assert exc.value.code == 1

    def test_duplicate_name_exits(self, tmp_path):
        config = self._write(
            tmp_path,
            "models:\n"
            "  - name: m\n    loader: llama_server\n    model: a.gguf\n    usecase: generate\n"
            "  - name: m\n    loader: llama_server\n    model: b.gguf\n    usecase: generate\n",
        )
        with pytest.raises(SystemExit) as exc:
            launcher._validate_config(self._args("--config", config))
        assert exc.value.code == 1

    def test_valid_config_returns_parsed_models(self, tmp_path):
        config = self._write(
            tmp_path, "models:\n  - name: m\n    loader: llama_server\n    model: x.gguf\n    usecase: generate\n"
        )
        parsed = launcher._validate_config(self._args("--config", config))
        assert parsed is not None
        assert [m.loader.value for m in parsed.models] == ["llama_server"]

    def test_validation_does_not_import_ray(self, tmp_path):
        config = self._write(
            tmp_path, "models:\n  - name: m\n    loader: llama_server\n    model: x.gguf\n    usecase: generate\n"
        )
        with patch.dict(sys.modules):
            sys.modules.pop("ray", None)
            launcher._validate_config(self._args("--config", config))
            assert "ray" not in sys.modules


class TestValidateConfigFromModelFlag:
    def _args(self, *argv):
        return parse_args("deploy", list(argv))

    def test_model_flag_returns_parsed_model(self):
        parsed = launcher._validate_config(
            self._args(
                "--model", "x/y-GGUF:*Q4_K_M.gguf", "--model.loader", "llama_server", "--model.usecase", "generate"
            )
        )
        assert parsed is not None
        assert [(m.name, m.loader.value) for m in parsed.models] == [("y", "llama_server")]

    def test_model_with_config_exits_at_parse_time(self, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\n")
        with pytest.raises(SystemExit) as exc:
            self._args("--model", "x/y", "--config", str(config))
        assert exc.value.code == 2

    def test_missing_loader_exits(self):
        with pytest.raises(SystemExit) as exc:
            launcher._validate_config(self._args("--model", "x/y", "--model.usecase", "generate"))
        assert exc.value.code == 1

    def test_fractional_num_gpus_with_whole_gpu_loader_exits(self):
        with pytest.raises(SystemExit) as exc:
            launcher._validate_config(
                self._args(
                    "--model",
                    "x/y.gguf",
                    "--model.loader",
                    "llama_server",
                    "--model.usecase",
                    "generate",
                    "--model.num-gpus",
                    "1.5",
                )
            )
        assert exc.value.code == 1


class TestFlaggedErrors:
    """Pydantic reports a models.yaml path; a --model deploy has no file to point at."""

    def test_field_paths_become_flags(self, capsys):
        with pytest.raises(SystemExit):
            launcher._validate_config(parse_args("deploy", ["--model", "x/y"]))
        err = capsys.readouterr().err
        assert "--model.usecase" in err and "--model.loader" in err
        assert "models.0." not in err

    def test_config_errors_keep_pydantic_paths(self, tmp_path, capsys):
        config = tmp_path / "models.yaml"
        config.write_text("models:\n  - name: m\n    model: x\n")
        with pytest.raises(SystemExit):
            launcher._validate_config(parse_args("deploy", ["--config", str(config)]))
        assert "models.0." in capsys.readouterr().err


class TestAdvertisesNoCapacity:
    def test_zero_capacity_coordinator(self):
        """The thin head holds the config for models that only a joiner can run."""
        env = {"MSHIP_NODE_NUM_CPUS": "0", "MSHIP_NODE_NUM_GPUS": "0"}
        with patch.dict(os.environ, env, clear=True):
            assert launcher._advertises_no_capacity() is True

    @pytest.mark.parametrize(
        "env",
        [
            {},
            {"MSHIP_NODE_NUM_CPUS": "0"},
            {"MSHIP_NODE_NUM_CPUS": "0", "MSHIP_NODE_NUM_GPUS": "1"},
            {"MSHIP_NODE_NUM_CPUS": "4", "MSHIP_NODE_NUM_GPUS": "0"},
            {"MSHIP_NODE_NUM_CPUS": "", "MSHIP_NODE_NUM_GPUS": ""},
        ],
    )
    def test_any_reserved_or_detected_capacity(self, env):
        with patch.dict(os.environ, env, clear=True):
            assert launcher._advertises_no_capacity() is False


class TestCmdRun:
    def _run(self, command, argv, env=None):
        with (
            patch.dict(
                os.environ,
                {"MSHIP_HOME": "/opt/mship", **({"MSHIP_VARIANT": "cpu"} if env is None else env)},
                clear=True,
            ),
            patch.object(launcher, "_validate_config", return_value=MagicMock(models=[])) as mock_validate,
            patch.object(launcher, "_check_capabilities") as mock_gate,
            patch.object(launcher, "_guard_python_version") as mock_guard,
            patch("modelship.driver.run") as mock_run,
        ):
            launcher._cmd_run(command, argv)
        return mock_validate, mock_gate, mock_guard, mock_run

    def test_forwards_argv_to_driver_after_gates(self):
        argv = ["--config", "models.yaml"]
        _, mock_gate, mock_guard, mock_run = self._run("start", argv)
        mock_guard.assert_called_once()
        mock_gate.assert_called_once()
        mock_run.assert_called_once_with("start", argv)

    def test_gate_skipped_on_deploy(self):
        _, mock_gate, _, mock_run = self._run("deploy", ["--reconcile"])
        mock_gate.assert_not_called()
        mock_run.assert_called_once_with("deploy", ["--reconcile"])

    def test_join_validates_no_config(self):
        mock_validate, mock_gate, _, _ = self._run("join", ["--gcs-address", "10.0.0.1:6380"])
        mock_validate.assert_not_called()
        mock_gate.assert_not_called()

    def test_a_remote_deploy_validates_no_config_here(self):
        argv = ["--ray-dashboard-url", "http://head:8265", "--config", "models.yaml"]
        mock_validate, _, _, mock_run = self._run("deploy", argv)
        mock_validate.assert_not_called()
        mock_run.assert_called_once_with("deploy", argv)

    def test_cancel_validates_no_config(self):
        mock_validate, _, _, mock_run = self._run("deploy", ["--cancel", "r1"])
        mock_validate.assert_not_called()
        mock_run.assert_called_once_with("deploy", ["--cancel", "r1"])

    def test_gate_skipped_on_a_zero_capacity_start(self):
        _, mock_gate, _, _ = self._run("start", ["--node-num-cpus", "0", "--node-num-gpus", "0"])
        mock_gate.assert_not_called()

    @pytest.mark.parametrize("command", ["start", "join"])
    def test_a_node_needs_a_variant(self, command):
        with pytest.raises(SystemExit, match="MSHIP_VARIANT is not set"):
            self._run(command, ["--gcs-address", "h:1"] if command == "join" else [], env={})

    @pytest.mark.parametrize("command", ["start", "join"])
    def test_a_node_needs_mship_home(self, command):
        with pytest.raises(SystemExit, match="MSHIP_HOME is not set"):
            self._run(command, ["--gcs-address", "h:1"] if command == "join" else [], env={"MSHIP_HOME": ""})

    @pytest.mark.parametrize("command", ["start", "join"])
    def test_a_node_refuses_a_reserved_label(self, command):
        argv = ["--node-labels", "modelship/variant=cuda"] + (["--gcs-address", "h:1"] if command == "join" else [])
        with pytest.raises(SystemExit, match="reserved prefix modelship/"):
            self._run(command, argv, env={"MSHIP_VARIANT": "cuda"})

    def test_deploy_needs_no_variant(self):
        _, _, _, mock_run = self._run("deploy", [], env={})
        mock_run.assert_called_once_with("deploy", [])

    def test_driver_not_run_when_guard_exits(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(launcher, "_guard_python_version", side_effect=SystemExit(1)),
            patch("modelship.driver.run") as mock_run,
            pytest.raises(SystemExit),
        ):
            launcher._cmd_run("start", [])
        mock_run.assert_not_called()


class TestMain:
    def test_no_args_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            launcher.main([])
        assert exc.value.code == 2

    @pytest.mark.parametrize("command", ["bogus", "bootstrap"])
    def test_unknown_command_exits_2(self, command):
        with pytest.raises(SystemExit) as exc:
            launcher.main([command])
        assert exc.value.code == 2

    @pytest.mark.parametrize("command", ["start", "join", "deploy"])
    def test_verbs_dispatch_to_cmd_run(self, command):
        with patch.object(launcher, "_cmd_run") as mock_cmd:
            launcher.main([command, "--log-format", "json"])
        mock_cmd.assert_called_once_with(command, ["--log-format", "json"])

    def test_info_dispatches_to_cmd_info(self):
        with patch.object(launcher, "_cmd_info") as mock_cmd:
            launcher.main(["info"])
        mock_cmd.assert_called_once()

    @pytest.mark.parametrize(("argv", "timeout", "code"), [([], 90.0, 0), (["--timeout", "5"], 5.0, 1)])
    def test_stop_stops_the_local_nodes_and_exits_with_the_outcome(self, argv, timeout, code):
        with (
            patch("modelship.logging.configure_logging"),
            patch("modelship.deploy.local_nodes.stop_local_nodes", return_value=code) as stop,
            pytest.raises(SystemExit) as exc,
        ):
            launcher.main(["stop", *argv])
        stop.assert_called_once_with(timeout)
        assert exc.value.code == code

    def test_defaults_to_sys_argv(self):
        with (
            patch.object(sys, "argv", ["mship", "info"]),
            patch.object(launcher, "_cmd_info") as mock_cmd,
        ):
            launcher.main()
        mock_cmd.assert_called_once()


class TestCmdInfo:
    def test_prints_cpu_details(self, capsys):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cpu"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        out = capsys.readouterr().out
        assert "variant: cpu" in out
        assert "cache: /tmp/cache" in out
        assert "llama-server: unset" in out
        assert "sd-server: unset" in out
        assert "espeak-ng: unset" in out

    def test_reports_an_unset_variant(self, capsys):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        assert "variant: unset" in capsys.readouterr().out

    def test_prints_inherited_llama_server_bin(self, capsys):
        """The bootstrapper (or the image) sets this before the engine starts."""
        with (
            patch.dict(os.environ, {"MSHIP_LLAMA_SERVER_BIN": "/builds/cuda/llama-server.sh"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        assert "llama-server: /builds/cuda/llama-server.sh" in capsys.readouterr().out

    def test_prints_inherited_sd_server_bin(self, capsys):
        with (
            patch.dict(os.environ, {"MSHIP_SD_SERVER_BIN": "/builds/cuda/sd-server.sh"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        assert "sd-server: /builds/cuda/sd-server.sh" in capsys.readouterr().out

    def test_prints_inherited_espeak_ng_lib(self, capsys):
        with (
            patch.dict(os.environ, {"MSHIP_ESPEAK_NG_LIB": "/builds/cpu/libespeak-ng.so"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        assert "espeak-ng: /builds/cpu/libespeak-ng.so" in capsys.readouterr().out


class TestCmdInfoCluster:
    _HEAD: ClassVar[dict] = {
        "Alive": True,
        "NodeManagerHostname": "node-a",
        "Resources": {"CPU": 8.0, "GPU": 2.0, "node:__internal_head__": 1.0},
        "Labels": {"ray.io/node-id": "abc", "modelship/variant": "cuda", "gpu": "fast"},
    }
    _WORKER: ClassVar[dict] = {
        "Alive": True,
        "NodeManagerHostname": "node-b",
        "Resources": {"CPU": 16.0, "GPU": 1.0},
        "Labels": {"ray.io/node-id": "def", "modelship/variant": "vulkan"},
    }

    def _info(self, capsys, env, scan, nodes=(), init_error=None):
        import ray

        scan.return_value = frozenset({"10.0.0.1:6380"})
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
            patch("socket.gethostname", return_value="node-a"),
            patch.object(ray, "init", side_effect=init_error) as mock_init,
            patch.object(ray, "nodes", return_value=list(nodes)),
            patch.object(ray, "shutdown") as mock_shutdown,
        ):
            launcher._cmd_info()
        return capsys.readouterr().out, mock_init, mock_shutdown

    def test_prints_this_nodes_labels(self, capsys, _no_local_ray_nodes):
        out, _, _ = self._info(capsys, {"MSHIP_VARIANT": "cpu", "MSHIP_NODE_LABELS": "gpu=fast"}, _no_local_ray_nodes)
        assert "node labels: modelship/variant=cpu, modelship/os=linux, modelship/hostname=node-a, gpu=fast" in out

    def test_names_a_bad_node_label(self, capsys, _no_local_ray_nodes):
        out, _, _ = self._info(capsys, {"MSHIP_VARIANT": "cpu", "MSHIP_NODE_LABELS": "gpu"}, _no_local_ray_nodes)
        assert "node labels: --node-labels (MSHIP_NODE_LABELS): 'gpu' is not key=value." in out

    def test_no_labels_without_a_variant(self, capsys, _no_local_ray_nodes):
        out, _, _ = self._info(capsys, {}, _no_local_ray_nodes)
        assert "node labels" not in out

    def test_lists_live_nodes_head_first(self, capsys, _no_local_ray_nodes):
        dead = {**self._WORKER, "Alive": False, "NodeManagerHostname": "gone"}
        out, mock_init, mock_shutdown = self._info(
            capsys, {"MSHIP_VARIANT": "cpu"}, _no_local_ray_nodes, nodes=[self._WORKER, dead, self._HEAD]
        )
        assert mock_init.call_args.kwargs["address"] == "10.0.0.1:6380"
        mock_shutdown.assert_called_once()
        lines = out.splitlines()
        start = lines.index("cluster 10.0.0.1:6380: 2 node(s)")
        assert lines[start + 1 : start + 3] == [
            "  node-a (head): 8 CPU(s), 2 GPU(s)  gpu=fast, modelship/variant=cuda",
            "  node-b: 16 CPU(s), 1 GPU(s)  modelship/variant=vulkan",
        ]
        assert "gone" not in out

    def test_says_when_no_node_runs_here(self, capsys, _no_local_ray_nodes):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cpu"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
        ):
            launcher._cmd_info()
        assert "cluster: no node running on this machine" in capsys.readouterr().out

    def test_names_the_token_when_the_cluster_requires_one(self, capsys, _no_local_ray_nodes):
        try:
            raise RuntimeError("Failed to connect to GCS. ... InvalidAuthToken: Authentication token is missing")
        except RuntimeError as cause:
            error = ConnectionError("Failed to connect to Ray cluster at 10.0.0.1:6380")
            error.__cause__ = cause
        out, _, mock_shutdown = self._info(capsys, {"MSHIP_VARIANT": "cpu"}, _no_local_ray_nodes, init_error=error)
        assert "cluster 10.0.0.1:6380: can't connect: it requires its Ray auth token: set MSHIP_RAY_AUTH_TOKEN." in out
        mock_shutdown.assert_called_once()

    def test_reports_any_other_connect_error(self, capsys, _no_local_ray_nodes):
        error = ConnectionError("Failed to connect to Ray cluster at 10.0.0.1:6380\nmore")
        out, _, _ = self._info(capsys, {"MSHIP_VARIANT": "cpu"}, _no_local_ray_nodes, init_error=error)
        assert "cluster 10.0.0.1:6380: can't connect: Failed to connect to Ray cluster at 10.0.0.1:6380\n" in out

    def test_bounds_the_connect_wait_and_sets_up_auth_before_ray(self, capsys, _no_local_ray_nodes):
        seen = {}

        def init(**_):
            seen.update({k: os.environ.get(k) for k in ("RAY_gcs_server_port_wait_time_s", "RAY_AUTH_MODE")})

        self._info(capsys, {"MSHIP_VARIANT": "cpu"}, _no_local_ray_nodes, init_error=init)
        assert seen == {"RAY_gcs_server_port_wait_time_s": "5", "RAY_AUTH_MODE": "disabled"}


class TestCmdInfoVulkan:
    def _info(self, capsys, result, memory=None):
        from modelship.utils import vulkan_probe

        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "vulkan"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
            patch.object(vulkan_probe, "probe", return_value=result),
            patch.object(vulkan_probe, "device_memory", side_effect=memory),
            patch("modelship.hardware.ram.shared_gpu_free_bytes", return_value=0),
        ):
            launcher._cmd_info()
        return capsys.readouterr().out

    def test_prints_each_gpu_the_node_offers(self, capsys):
        from modelship.utils import vulkan_probe

        device = vulkan_probe.VulkanDevice(
            0, "Radeon 8060S Graphics (RADV STRIX_HALO)", "integrated", 0x1002, "u", None
        )
        result = vulkan_probe.VulkanProbe(devices=[device], all_devices=[device])
        out = self._info(capsys, result, memory=lambda *_: vulkan_probe.DeviceMemory(56 * 1024**3, 50 * 1024**3, 0))
        assert "vulkan: 1 GPU(s)\n" in out
        assert (
            "vulkan GPU 0: Radeon 8060S Graphics (RADV STRIX_HALO) (integrated, Vulkan index 0, 56.00 GiB, "
            "50.00 GiB free)" in out
        )

    def test_prints_why_there_is_none(self, capsys):
        from modelship.utils import vulkan_probe

        failed = vulkan_probe.VulkanProbe(error=vulkan_probe.ProbeError("loader", "libvulkan.so.1 did not load"))
        assert "vulkan: libvulkan.so.1 did not load" in self._info(capsys, failed)


class TestCmdInfoCuda:
    def _info(self, capsys, pynvml, env=None):
        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda", **(env or {})}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
            patch.dict(sys.modules, {"pynvml": pynvml}),
        ):
            launcher._cmd_info()
        return capsys.readouterr().out

    def _pynvml(self, count, cuda_version=13020, init_error=None):
        pynvml = MagicMock()
        pynvml.nvmlInit.side_effect = init_error
        pynvml.nvmlSystemGetCudaDriverVersion_v2.return_value = cuda_version
        pynvml.nvmlDeviceGetCount.return_value = count
        pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda i: i
        pynvml.nvmlDeviceGetName.return_value = "NVIDIA RTX 4090"
        pynvml.nvmlDeviceGetUUID.side_effect = lambda i: f"GPU-{i}"
        pynvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(total=24 * 1024**3, reserved=0, free=20 * 1024**3)
        return pynvml

    def test_prints_the_driver_the_count_and_each_gpu(self, capsys):
        out = self._info(capsys, self._pynvml(2))
        assert "cuda driver: supports CUDA 13.2\n" in out
        assert "cuda: 2 GPU(s)\n" in out
        assert "cuda GPU 0: NVIDIA RTX 4090 (24.00 GiB, 20.00 GiB free)" in out
        assert "cuda GPU 1: NVIDIA RTX 4090" in out

    def test_lists_only_the_gpus_cuda_visible_devices_leaves(self, capsys):
        out = self._info(capsys, self._pynvml(2), env={"CUDA_VISIBLE_DEVICES": "1"})
        assert "cuda: 1 GPU(s)\n" in out
        assert "cuda GPU 0:" in out
        assert "cuda GPU 1:" not in out

    def test_flags_a_driver_too_old_for_mship(self, capsys):
        assert "cuda driver: supports CUDA 12.8 (mship needs 13.0 or newer)" in self._info(
            capsys, self._pynvml(1, 12080)
        )

    @pytest.mark.parametrize(
        ("count", "init_error", "env", "reason"),
        [
            (0, RuntimeError("Driver Not Loaded"), {}, "NVML unavailable: Driver Not Loaded"),
            (0, None, {}, "NVML lists no GPU"),
            (2, None, {"CUDA_VISIBLE_DEVICES": "-1"}, "CUDA_VISIBLE_DEVICES='-1' matches none of the 2 GPU(s)"),
        ],
    )
    def test_prints_why_there_is_none(self, capsys, count, init_error, env, reason):
        assert f"cuda: {reason}" in self._info(capsys, self._pynvml(count, init_error=init_error), env=env)


class TestCmdInfoMetal:
    def _info(self, capsys, answer, gpus=()):
        from modelship.hardware import gpus as hw_gpus
        from modelship.hardware import metal as hw_metal

        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "metal"}, clear=True),
            patch.object(launcher, "resolve_cache_root", return_value="/tmp/cache"),
            patch.object(hw_metal, "_metal_ask", return_value=answer),
            patch.object(hw_gpus, "metal_gpus", return_value=list(gpus)),
        ):
            launcher._cmd_info()
        return capsys.readouterr().out

    def test_prints_the_count_and_the_gpu(self, capsys):
        from modelship.hardware import GPUInfo

        gpu = GPUInfo(index=0, available_bytes=12 * 1024**3, name="Apple M2 Pro", total_bytes=16 * 1024**3)
        out = self._info(capsys, 4294968623, [gpu])
        assert "metal: 1 GPU(s)\n" in out
        assert "metal GPU 0: Apple M2 Pro (16.00 GiB, 12.00 GiB free)" in out

    def test_prints_why_there_is_none(self, capsys):
        assert "metal: Metal lists no GPU" in self._info(capsys, None)
