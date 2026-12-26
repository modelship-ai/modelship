import os
from unittest.mock import MagicMock, patch

import pytest

from mship_bootstrap import cli, paths, variants
from mship_bootstrap.component import Component
from mship_bootstrap.errors import ProvisionError
from mship_bootstrap.variants import VARIANTS

_ENGINE_ENVS = {
    "llama.cpp": {"MSHIP_LLAMA_SERVER_BIN": "/builds/llama-server.sh"},
    "stable-diffusion.cpp": {"MSHIP_SD_SERVER_BIN": "/builds/sd-server.sh"},
    "espeak-ng": {
        "MSHIP_ESPEAK_NG_LIB": "/builds/espeak-ng/libespeak-ng.so",
        "MSHIP_ESPEAK_NG_DATA": "/builds/espeak-ng/espeak-ng-data",
    },
    "TFLite": {},
}


def _component(name: str) -> Component:
    """The stand-in the `provisioned` fixture put in place of the component called *name*."""
    return next(c for c in cli._COMPONENTS if c.name == name)


@pytest.fixture
def provisioned(tmp_path, monkeypatch):
    """Everything past the gates stubbed, so tests exercise argv and env only."""
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.delenv("MSHIP_VARIANT", raising=False)
    monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.delenv("MSHIP_SD_SERVER_BIN", raising=False)
    monkeypatch.delenv("MSHIP_EXTRA_LOADERS", raising=False)
    monkeypatch.delenv("MSHIP_EXTRA_LOADERS_DIR", raising=False)
    with (
        patch.object(cli.gates, "check_platform"),
        patch.object(cli.gates, "check_hardware"),
        patch.object(cli.gates, "check_toolchain"),
        patch.object(cli.uv_binary, "ensure_uv", return_value="/usr/bin/uv"),
        patch.object(cli.engine, "provision", return_value="/env/bin/python"),
        patch.object(cli.engine, "prune_cache"),
        patch.object(cli.engine, "is_current", return_value=True),
        patch.object(
            cli,
            "_COMPONENTS",
            tuple(
                Component(c.name, MagicMock(), MagicMock(return_value=dict(_ENGINE_ENVS[c.name])), MagicMock())
                for c in cli._COMPONENTS
            ),
        ),
        patch("os.execve") as execve,
    ):
        yield execve


class TestUsage:
    def test_no_args_exits_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main([])
        assert exc.value.code == 2

    def test_unknown_command_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve"])
        assert exc.value.code == 2


class TestVariantRequired:
    def test_deploy_without_a_variant_lists_the_options(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["deploy", "--config", "models.yaml"])
        assert "no variant selected" in str(exc.value)

    def test_two_variants_is_refused(self):
        with pytest.raises(SystemExit) as exc:
            cli.main(["deploy", "--cpu", "--cuda"])
        assert "pick one variant" in str(exc.value)


class TestExec:
    @pytest.mark.parametrize("command", ["start", "join", "deploy"])
    def test_execs_the_engine_via_module(self, provisioned, command):
        cli.main([command, "--cpu", "--log-format", "json"])
        python, args, _env = provisioned.call_args[0]
        assert python == paths.venv_python("cpu")
        assert args == [python, "-m", "modelship.launcher", command, "--log-format", "json"]

    def test_variant_flag_is_not_passed_to_the_engine(self, provisioned):
        cli.main(["deploy", "--cuda", "--reconcile"])
        assert "--cuda" not in provisioned.call_args[0][1]

    def test_env_var_variant_needs_no_flag(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cpu")
        cli.main(["deploy", "--config", "x"])
        assert provisioned.called


class TestStop:
    @pytest.fixture
    def engine_python(self, provisioned):
        python = paths.venv_python("cuda")
        os.makedirs(os.path.dirname(python))
        open(python, "w").close()
        return python

    def test_execs_the_engine(self, provisioned, engine_python):
        cli.main(["stop", "--cuda", "--timeout", "30"])
        python, args, env = provisioned.call_args[0]
        assert args == [engine_python, "-m", "modelship.launcher", "stop", "--timeout", "30"]
        assert "MSHIP_LLAMA_SERVER_BIN" not in env
        assert "MSHIP_SD_SERVER_BIN" not in env

    def test_skips_the_hardware_and_version_checks(self, provisioned, engine_python):
        cli.engine.is_current.return_value = False
        cli.main(["stop", "--cuda"])
        cli.gates.check_hardware.assert_not_called()
        assert provisioned.called

    def test_needs_a_bootstrapped_environment(self, provisioned):
        with pytest.raises(SystemExit) as exc:
            cli.main(["stop", "--cuda"])
        assert "has not been bootstrapped" in str(exc.value)
        assert not provisioned.called


class TestEngineEnvironment:
    def test_llama_server_bin_is_set_before_exec(self, provisioned):
        cli.main(["deploy", "--cpu"])
        env = provisioned.call_args[0][2]
        assert env["MSHIP_LLAMA_SERVER_BIN"] == "/builds/llama-server.sh"

    def test_the_operators_own_server_binaries_are_replaced(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", "/opt/llama")
        monkeypatch.setenv("MSHIP_SD_SERVER_BIN", "/opt/sd-server")
        cli.main(["deploy", "--cpu"])
        env = provisioned.call_args[0][2]
        assert env["MSHIP_LLAMA_SERVER_BIN"] == "/builds/llama-server.sh"
        assert env["MSHIP_SD_SERVER_BIN"] == "/builds/sd-server.sh"

    def test_sd_server_bin_is_set_before_exec(self, provisioned):
        cli.main(["deploy", "--cpu"])
        env = provisioned.call_args[0][2]
        assert env["MSHIP_SD_SERVER_BIN"] == "/builds/sd-server.sh"

    def test_espeak_ng_is_set_before_exec(self, provisioned):
        cli.main(["deploy", "--cpu"])
        env = provisioned.call_args[0][2]
        assert env["MSHIP_ESPEAK_NG_LIB"] == "/builds/espeak-ng/libespeak-ng.so"
        assert env["MSHIP_ESPEAK_NG_DATA"] == "/builds/espeak-ng/espeak-ng-data"

    def test_a_component_that_isnt_there_sets_nothing(self, provisioned):
        _component("espeak-ng").engine_env.return_value = {}
        cli.main(["deploy", "--cpu"])
        assert "MSHIP_ESPEAK_NG_LIB" not in provisioned.call_args[0][2]

    def test_the_tflite_library_is_set_before_exec_where_there_is_one(self, provisioned):
        cli.main(["deploy", "--cpu"])
        assert "MSHIP_TFLITE_C_LIB" not in provisioned.call_args[0][2]
        _component("TFLite").engine_env.return_value = {"MSHIP_TFLITE_C_LIB": "/builds/libtensorflowlite_c.dylib"}
        cli.main(["deploy", "--metal"])
        assert provisioned.call_args[0][2]["MSHIP_TFLITE_C_LIB"] == "/builds/libtensorflowlite_c.dylib"

    def test_thin_advertises_no_capacity(self, provisioned):
        cli.main(["deploy", "--thin"])
        env = provisioned.call_args[0][2]
        assert env["MSHIP_NODE_NUM_CPUS"] == "0"
        assert env["MSHIP_NODE_NUM_GPUS"] == "0"

    def test_other_variants_do_not_pin_capacity(self, provisioned):
        cli.main(["deploy", "--cpu"])
        env = provisioned.call_args[0][2]
        assert "MSHIP_NODE_NUM_CPUS" not in env

    def test_explicit_node_sizing_wins_over_thin_defaults(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_NODE_NUM_CPUS", "4")
        cli.main(["deploy", "--thin"])
        assert provisioned.call_args[0][2]["MSHIP_NODE_NUM_CPUS"] == "4"

    def test_mship_home_is_passed_resolved(self, provisioned, tmp_path):
        cli.main(["deploy", "--cpu"])
        assert provisioned.call_args[0][2]["MSHIP_HOME"] == str(tmp_path)

    def test_the_default_mship_home_is_passed_resolved(self, provisioned, monkeypatch):
        monkeypatch.delenv("MSHIP_HOME")
        monkeypatch.setenv("HOME", "/home/someone")
        cli.main(["deploy", "--cpu"])
        assert provisioned.call_args[0][2]["MSHIP_HOME"] == "/home/someone/.modelship"

    def test_explicit_cache_dir_is_preserved(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_CACHE_DIR", "/mnt/shared/models")
        cli.main(["deploy", "--cpu"])
        assert provisioned.call_args[0][2]["MSHIP_CACHE_DIR"] == "/mnt/shared/models"

    def test_explicit_node_cache_dir_is_preserved(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_NODE_CACHE_DIR", "/scratch/node-cache")
        cli.main(["deploy", "--cpu"])
        assert provisioned.call_args[0][2]["MSHIP_NODE_CACHE_DIR"] == "/scratch/node-cache"

    @pytest.mark.parametrize("variant", ["cuda", "cpu", "vulkan", "metal", "thin"])
    def test_the_engine_knows_its_variant(self, provisioned, variant):
        cli.main(["deploy", f"--{variant}"])
        assert provisioned.call_args[0][2]["MSHIP_VARIANT"] == variant

    def test_the_env_bin_dir_comes_first_on_path(self, provisioned, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", "/usr/bin")
        cli.main(["deploy", "--cuda"])
        bin_dir = os.path.dirname(cli.paths.venv_python("cuda"))
        assert provisioned.call_args[0][2]["PATH"] == os.pathsep.join([bin_dir, "/usr/bin"])

    def test_the_launcher_dirs_follow_the_env_bin_dir_on_path(self, provisioned, monkeypatch):
        monkeypatch.setenv("PATH", "/usr/bin")
        os.makedirs(paths.launcher_dir("cuda", "vllm"))
        cli.main(["deploy", "--cuda"])
        bin_dir = os.path.dirname(paths.venv_python("cuda"))
        expected = [bin_dir, paths.launcher_dir("cuda", "vllm"), "/usr/bin"]
        assert provisioned.call_args[0][2]["PATH"] == os.pathsep.join(expected)

    def test_cuda_numbers_gpus_in_pci_bus_order(self, provisioned, monkeypatch):
        monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
        cli.main(["deploy", "--cuda"])
        assert provisioned.call_args[0][2]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    def test_an_explicit_device_order_is_preserved(self, provisioned, monkeypatch):
        monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
        cli.main(["deploy", "--cuda"])
        assert provisioned.call_args[0][2]["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"

    def test_other_variants_leave_the_device_order_alone(self, provisioned, monkeypatch):
        monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
        cli.main(["deploy", "--cpu"])
        assert "CUDA_DEVICE_ORDER" not in provisioned.call_args[0][2]


class TestInfo:
    def test_info_without_a_variant_answers_locally(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        monkeypatch.delenv("MSHIP_VARIANT", raising=False)
        cli.main(["info"])
        out = capsys.readouterr().out
        assert "MSHIP_HOME" in out
        assert "none provisioned" in out

    def test_info_with_a_variant_execs_the_engine(self, provisioned):
        cli.main(["info", "--cpu"])
        assert provisioned.call_args[0][1][-1] == "info"

    def test_whitespace_only_env_var_still_answers_locally(self, tmp_path, monkeypatch, capsys):
        """Matches resolve()'s own whitespace-as-unset handling."""
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        monkeypatch.setenv("MSHIP_VARIANT", "  ")
        cli.main(["info"])
        out = capsys.readouterr().out
        assert "MSHIP_HOME" in out
        assert "none provisioned" in out


class TestPaths:
    def test_mship_home_relocates_everything(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        assert paths.env_dir("cpu").startswith(str(tmp_path))
        assert paths.builds_dir("cpu").startswith(str(tmp_path))
        assert paths.bin_dir().startswith(str(tmp_path))

    def test_builds_are_scoped_per_variant(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        assert paths.builds_dir("cpu") != paths.builds_dir("cuda")

    def test_cache_dir_is_not_the_bootstrappers_concern(self, monkeypatch, tmp_path):
        """MSHIP_CACHE_DIR may point at shared storage; MSHIP_HOME must not."""
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        monkeypatch.setenv("MSHIP_CACHE_DIR", "/mnt/shared")
        for name in VARIANTS:
            assert not paths.env_dir(name).startswith("/mnt/shared")
            assert not paths.builds_dir(name).startswith("/mnt/shared")


class TestThinSkipsTheComponents:
    def test_thin_provisions_none_of_them(self, provisioned):
        cli.main(["bootstrap", "--thin"])
        for component in cli._COMPONENTS:
            component.provision.assert_not_called()

    def test_a_serving_variant_provisions_each_in_order(self, provisioned):
        calls = []
        for component in cli._COMPONENTS:
            component.provision.side_effect = lambda _variant, name=component.name: calls.append(name)
        cli.main(["bootstrap", "--cpu"])
        assert calls == ["llama.cpp", "stable-diffusion.cpp", "espeak-ng", "TFLite"]

    def test_thin_deploys_without_looking_for_them(self, provisioned):
        cli.main(["deploy", "--thin"])
        for component in cli._COMPONENTS:
            component.engine_env.assert_not_called()
        assert "MSHIP_LLAMA_SERVER_BIN" not in provisioned.call_args[0][2]
        assert "MSHIP_SD_SERVER_BIN" not in provisioned.call_args[0][2]


class TestBootstrap:
    def test_provisions_and_does_not_exec(self, provisioned):
        cli.main(["bootstrap", "--cpu"])
        cli.engine.provision.assert_called_once()
        assert not provisioned.called

    def test_prunes_uvs_cache_with_the_uv_it_provisioned_with(self, provisioned):
        cli.main(["bootstrap", "--cpu"])
        cli.engine.prune_cache.assert_called_once_with("/usr/bin/uv")

    def test_records_the_variant(self, provisioned, tmp_path):
        cli.main(["bootstrap", "--metal"])
        assert variants.read_recorded(paths.env_file()) == "metal"

    def test_requires_a_variant(self):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bootstrap"])
        assert "no variant selected" in str(exc.value)

    def test_rejects_trailing_arguments(self, provisioned):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bootstrap", "--cpu", "--config", "models.yaml"])
        assert "got --config" in str(exc.value)
        cli.engine.provision.assert_not_called()

    def test_a_failed_bootstrap_records_nothing(self, provisioned, tmp_path):
        cli.engine.provision.side_effect = cli.engine.EngineError("error: boom")
        with pytest.raises(SystemExit):
            cli.main(["bootstrap", "--cpu"])
        assert not os.path.exists(paths.env_file())

    @pytest.mark.parametrize("name", list(_ENGINE_ENVS))
    def test_a_failed_component_fails_the_bootstrap(self, provisioned, name):
        _component(name).provision.side_effect = ProvisionError(f"error: {name} provisioning failed: 404")
        with pytest.raises(SystemExit, match=f"{name} provisioning failed: 404"):
            cli.main(["bootstrap", "--cpu"])
        assert not os.path.exists(paths.env_file())

    def test_never_checks_the_hardware(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        cli.gates.check_hardware.assert_not_called()
        cli.engine.provision.assert_called_once()

    def test_checks_the_toolchain_for_a_loader(self, provisioned):
        cli.main(["bootstrap", "--cuda", "--extra-loaders", "vllm"])
        cli.gates.check_toolchain.assert_called_once_with(VARIANTS["cuda"])

    def test_checks_the_toolchain_for_a_loader_already_installed(self, provisioned):
        os.makedirs(paths.loader_root("cuda", "diffusers"))
        cli.main(["bootstrap", "--cuda"])
        cli.gates.check_toolchain.assert_called_once_with(VARIANTS["cuda"])

    def test_the_base_env_alone_needs_no_toolchain(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        cli.gates.check_toolchain.assert_not_called()

    def test_a_missing_toolchain_provisions_nothing(self, provisioned):
        cli.gates.check_toolchain.side_effect = cli.gates.GateError("error: --cuda is missing nvcc (CUDA toolkit).")
        with pytest.raises(SystemExit) as exc:
            cli.main(["bootstrap", "--cuda", "--extra-loaders", "all"])
        assert "nvcc" in str(exc.value)
        cli.engine.provision.assert_not_called()

    def test_an_unknown_flag_is_refused(self, provisioned):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bootstrap", "--cpu", "--no-hardware-check"])
        assert "takes only the variant and --extra-loaders" in str(exc.value)


def _loaders() -> tuple[str, ...]:
    return cli.engine.provision.call_args[0][3]


class TestExtraLoaders:
    def test_none_by_default(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        assert _loaders() == ()

    @pytest.mark.parametrize(
        "argv", [["--extra-loaders", "diffusers,vllm"], ["--extra-loaders=vllm, diffusers"], ["--extra-loaders", "all"]]
    )
    def test_the_flag_names_them_in_the_variants_order(self, provisioned, argv):
        cli.main(["bootstrap", "--cuda", *argv])
        assert _loaders() == ("vllm", "diffusers")

    def test_all_names_only_what_the_variant_offers(self, provisioned):
        cli.main(["bootstrap", "--cpu", "--extra-loaders", "all"])
        assert _loaders() == ("vllm",)

    def test_all_on_a_variant_without_loaders_names_none(self, provisioned):
        cli.main(["bootstrap", "--metal", "--extra-loaders", "all"])
        assert _loaders() == ()

    def test_the_env_var_when_no_flag(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_EXTRA_LOADERS", "vllm")
        cli.main(["bootstrap", "--cuda"])
        assert _loaders() == ("vllm",)

    def test_the_flag_wins_over_the_env_var(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_EXTRA_LOADERS", "vllm")
        cli.main(["bootstrap", "--cuda", "--extra-loaders", "diffusers"])
        assert _loaders() == ("diffusers",)

    @pytest.mark.parametrize(("variant", "offered"), [("cpu", "it offers: vllm"), ("metal", "it offers: none")])
    def test_a_loader_the_variant_lacks_is_refused_naming_what_it_offers(self, provisioned, variant, offered):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bootstrap", f"--{variant}", "--extra-loaders", "diffusers"])
        assert f"--extra-loaders names diffusers, which --{variant} doesn't offer; {offered}" in str(exc.value)
        cli.engine.provision.assert_not_called()

    def test_all_does_not_hide_an_unknown_loader_beside_it(self, provisioned):
        with pytest.raises(SystemExit, match="--extra-loaders names sglang, which --cuda doesn't offer"):
            cli.main(["bootstrap", "--cuda", "--extra-loaders", "all,sglang"])
        cli.engine.provision.assert_not_called()

    def test_an_unknown_loader_in_the_env_var_names_the_var(self, provisioned, monkeypatch):
        monkeypatch.setenv("MSHIP_EXTRA_LOADERS", "sglang")
        with pytest.raises(SystemExit, match="MSHIP_EXTRA_LOADERS names sglang"):
            cli.main(["bootstrap", "--cuda"])

    def test_the_flag_needs_a_value(self, provisioned):
        with pytest.raises(SystemExit, match="--extra-loaders needs a value"):
            cli.main(["bootstrap", "--cuda", "--extra-loaders"])


class TestHardwareCheck:
    @pytest.mark.parametrize("argv", [["start"], ["join", "--gcs-address", "h:1"]])
    def test_a_node_checks_the_hardware(self, provisioned, argv):
        cli.main([argv[0], "--cuda", *argv[1:]])
        cli.gates.check_hardware.assert_called_once_with("cuda")

    @pytest.mark.parametrize("argv", [["deploy", "--config", "x"], ["info"]])
    def test_deploy_and_info_skip_it(self, provisioned, argv):
        """info reports what the node sees instead."""
        cli.main([argv[0], "--cuda", *argv[1:]])
        cli.gates.check_hardware.assert_not_called()


class TestDeployInstallsNothing:
    def test_deploy_never_provisions(self, provisioned):
        cli.main(["deploy", "--cpu", "--config", "x"])
        cli.uv_binary.ensure_uv.assert_not_called()
        cli.engine.provision.assert_not_called()

    def test_a_stale_environment_stops_the_deploy(self, provisioned):
        cli.engine.is_current.return_value = False
        with pytest.raises(SystemExit) as exc:
            cli.main(["deploy", "--cpu", "--config", "x"])
        assert "mship bootstrap --cpu" in str(exc.value)
        assert not provisioned.called

    def test_a_stale_environment_is_not_repaired(self, provisioned):
        cli.engine.is_current.return_value = False
        with pytest.raises(SystemExit):
            cli.main(["deploy", "--cpu"])
        cli.engine.provision.assert_not_called()


class TestRecordedVariant:
    def test_deploy_needs_no_flag_once_bootstrapped(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        cli.main(["deploy", "--config", "models.yaml"])
        assert provisioned.call_args[0][0] == paths.venv_python("cuda")

    def test_a_flag_overrides_the_record(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        cli.main(["deploy", "--thin"])
        assert provisioned.call_args[0][0] == paths.venv_python("thin")

    def test_bootstrapping_another_variant_moves_the_record(self, provisioned):
        cli.main(["bootstrap", "--cuda"])
        cli.main(["bootstrap", "--cpu"])
        assert variants.read_recorded(paths.env_file()) == "cpu"

    def test_an_unknown_recorded_value_is_an_error(self, provisioned, tmp_path):
        (tmp_path / "env").write_text("MSHIP_VARIANT=gpu\n")
        with pytest.raises(SystemExit) as exc:
            cli.main(["deploy", "--config", "x"])
        assert "not a variant" in str(exc.value)
