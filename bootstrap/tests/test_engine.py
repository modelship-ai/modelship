import os
import re
import shutil
from importlib import resources
from unittest.mock import patch

import pytest

from mship_bootstrap import engine, paths
from mship_bootstrap.component import Component, State, Status
from mship_bootstrap.variants import VARIANTS, Env, Variant


def _envs() -> list[tuple[Variant, Env]]:
    return [(variant, env) for _, variant in sorted(VARIANTS.items()) for env in variant.envs()]


def _pinned(variant: Variant, env: Env) -> dict[str, str]:
    """Package name to version for every pin of *env*."""
    pinned = {}
    for line in engine.read_pins(variant, env).splitlines():
        if line.startswith((" ", "#")):
            continue
        if " @ " in line:
            pkg, _, rest = line.partition(" @ ")
        elif "==" in line:
            pkg, _, rest = line.partition("==")
        else:
            continue
        pinned[pkg.strip()] = rest.split()[0].rstrip("\\").strip().split(";")[0].strip()
    return pinned


def _pins_by_package() -> dict[str, dict[str, str]]:
    pinned: dict[str, dict[str, str]] = {}
    for variant, env in _envs():
        for pkg, version in _pinned(variant, env).items():
            pinned.setdefault(pkg, {})[f"{variant.name}/{env.name}"] = version
    return pinned


def _local_version_pins(variant) -> list[str]:
    return [
        line
        for env in variant.envs()
        for line in engine.read_pins(variant, env).splitlines()
        if "==" in line and not line.startswith((" ", "#")) and "+" in line.split("==")[1]
    ]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.delenv("MSHIP_EXTRA_LOADERS_DIR", raising=False)
    return tmp_path


def _all(name: str) -> tuple[str, ...]:
    return tuple(VARIANTS[name].optional_loaders)


class TestPins:
    @pytest.mark.parametrize(("variant", "env"), _envs())
    def test_every_env_ships_pins_exported_with_its_extras(self, variant, env):
        body = engine.read_pins(variant, env)
        assert "--hash=sha256:" in body
        command = body.splitlines()[1]
        assert command.startswith("#    uv export ")
        assert re.findall(r"--extra (\S+)", command) == list(env.extras)

    def test_no_pins_file_belongs_to_no_env(self):
        shipped = {
            f"{folder.name}/{file.name.removesuffix('.txt')}"
            for folder in resources.files("mship_bootstrap.pins").iterdir()
            if folder.is_dir()
            for file in folder.iterdir()
            if file.name.endswith(".txt")
        }
        assert shipped == {f"{variant.name}/{env.name}" for variant, env in _envs()}

    def test_pins_do_not_contain_the_engine_itself(self):
        """`uv export --no-emit-project` omits it; the base environment's sync appends it."""
        assert "mship-engine==" not in engine.read_pins(VARIANTS["thin"], VARIANTS["thin"].envs()[0])

    @pytest.mark.parametrize(("variant", "env"), [(v, e) for v, e in _envs() if e.name != "base"])
    def test_a_loader_env_pins_every_base_package_at_the_base_version(self, variant, env):
        """Ray, modelship and pydantic must be the same in every env of a node, or the calls between them break."""
        base = _pinned(variant, variant.envs()[0])
        loader = _pinned(variant, env)
        assert {pkg: loader.get(pkg) for pkg in base} == base

    def test_cluster_critical_packages_match_across_variants(self):
        """Ray refuses to form a cluster across mismatched versions."""
        pinned = _pins_by_package()
        for pkg in ("ray", "pydantic", "protobuf", "numpy", "fastapi"):
            versions = pinned[pkg]
            assert len(set(versions.values())) == 1, f"{pkg} differs across variants: {versions}"

    def test_only_accelerator_packages_differ_across_variants(self):
        """uv resolves conflicting extras independently, so variants may diverge."""
        # torch/torchvision/torchaudio/torchcodec/vllm differ by local version (+cpu vs +cu132); triton is a URL pin
        # on cpu only. setuptools is build-time only.
        expected = {"torch", "torchvision", "torchaudio", "torchcodec", "triton", "vllm", "setuptools"}
        differing = {pkg for pkg, versions in _pins_by_package().items() if len(set(versions.values())) > 1}
        assert differing == expected


class TestProvision:
    def test_creates_the_venv_then_syncs(self, home):
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["thin"], "/usr/bin/uv", "0.8.0")
        venv_cmd, sync_cmd = run.call_args_list[0][0][0], run.call_args_list[1][0][0]
        assert venv_cmd[:5] == ["/usr/bin/uv", "venv", "--clear", "--python", engine.PYTHON_VERSION]
        assert sync_cmd[:3] == ["/usr/bin/uv", "pip", "sync"]

    def test_uv_runs_from_mship_home_outside_any_project(self, home, tmp_path, monkeypatch):
        """A checkout's pyproject pins `required-version`, which would refuse a newer uv run from inside it."""
        project = tmp_path / "checkout"
        project.mkdir()
        monkeypatch.chdir(project)
        with patch.object(engine.subprocess, "run") as run:
            engine._run(["/usr/bin/uv", "venv"], "create it")
        assert run.call_args.kwargs["cwd"] == paths.home()

    def test_prunes_uvs_cache(self, home):
        with patch.object(engine, "_run") as run:
            engine.prune_cache("/usr/bin/uv")
        assert run.call_args[0][0] == ["/usr/bin/uv", "cache", "prune"]

    def test_a_failed_prune_only_warns(self, home, capsys):
        with patch.object(engine, "_run", side_effect=engine.EngineError("error: failed to prune uv's cache")):
            engine.prune_cache("/usr/bin/uv")
        assert "warning: error: failed to prune uv's cache" in capsys.readouterr().err

    @pytest.mark.parametrize("name", sorted(VARIANTS))
    def test_local_version_pins_have_an_index_to_come_from(self, name, home):
        """A `+cu132`/`+cpu` pin is absent from PyPI, so its index must be passed."""
        variant = VARIANTS[name]
        tags = {line.split("+")[1].split()[0].rstrip("\\") for line in _local_version_pins(variant)}
        with patch.object(engine, "_run") as run:
            engine.provision(variant, "/usr/bin/uv", "0.8.0")
        sync_cmd = run.call_args_list[-1][0][0]
        for tag in tags:
            assert any(arg.rstrip("/").endswith(f"/{tag}") for arg in sync_cmd), f"no index serves {tag} for {name}"
        if tags:
            assert "unsafe-first-match" in sync_cmd

    def test_existing_venv_is_not_recreated(self, home):
        for env in VARIANTS["cpu"].envs():
            _make_venv("cpu", engine.PYTHON_VERSION, env.name)
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0", _all("cpu"))
        assert all(call[0][0][1] != "venv" for call in run.call_args_list)

    @pytest.mark.parametrize("recorded", ["3.12.10", None])
    def test_a_venv_on_another_python_is_recreated(self, home, recorded):
        _make_venv("cpu", recorded)
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0")
        venv_cmd = run.call_args_list[0][0][0]
        assert venv_cmd[1:5] == ["venv", "--clear", "--python", engine.PYTHON_VERSION]

    def test_a_venv_without_its_interpreter_is_recreated(self, home):
        _make_venv("cpu", engine.PYTHON_VERSION)
        os.remove(paths.venv_python("cpu"))
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0")
        assert run.call_args_list[0][0][0][1] == "venv"

    def test_missing_venv_is_recreated(self, home):
        """Self-heal: `rm -rf` on the env directory recovers on the next run."""
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0")
        assert any(call[0][0][1] == "venv" for call in run.call_args_list)

    def test_syncs_the_staged_file_then_promotes_it(self, home):
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["thin"], "/usr/bin/uv", "0.8.0")
        assert run.call_args_list[-1][0][0][-1] == paths.pins_staging("thin")
        assert open(paths.pins_copy("thin")).read().splitlines()[-1] == "mship-engine[thin]==0.8.0"
        assert not os.path.exists(paths.pins_staging("thin"))

    def test_syncs_each_env_into_its_own_venv_with_its_own_pins(self, home):
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0", _all("cuda"))
        syncs = [call[0][0] for call in run.call_args_list if call[0][0][1:3] == ["pip", "sync"]]
        assert [cmd[cmd.index("--python") + 1] for cmd in syncs] == [
            paths.venv_dir("cuda"),
            paths.venv_dir("cuda", "vllm"),
            paths.venv_dir("cuda", "diffusers"),
        ]
        assert open(paths.pins_copy("cuda", "vllm")).read().splitlines()[-1] == "mship-engine[cuda,vllm]==0.8.0"
        assert "vllm==" not in open(paths.pins_copy("cuda")).read()

    def test_a_bare_bootstrap_builds_the_base_env_only(self, home):
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0")
        syncs = [call[0][0] for call in run.call_args_list if call[0][0][1:3] == ["pip", "sync"]]
        assert [cmd[cmd.index("--python") + 1] for cmd in syncs] == [paths.venv_dir("cuda")]
        assert engine.installed_loaders(VARIANTS["cuda"]) == ()

    def test_a_loader_already_installed_is_kept_in_sync(self, home):
        os.makedirs(paths.loader_root("cuda", "diffusers"))
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0", ("vllm",))
        syncs = [call[0][0] for call in run.call_args_list if call[0][0][1:3] == ["pip", "sync"]]
        assert [cmd[cmd.index("--python") + 1] for cmd in syncs] == [
            paths.venv_dir("cuda"),
            paths.venv_dir("cuda", "vllm"),
            paths.venv_dir("cuda", "diffusers"),
        ]

    def test_a_loader_env_installs_only_what_base_lacks(self, home):
        installed = {}

        def sync(cmd, _what):
            if cmd[1:3] == ["pip", "sync"]:
                installed[cmd[cmd.index("--python") + 1]] = open(cmd[-1]).read()

        with patch.object(engine, "_run", side_effect=sync):
            engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0", ("vllm",))
        base, vllm = installed[paths.venv_dir("cuda")], installed[paths.venv_dir("cuda", "vllm")]
        assert "\nray==" in base
        assert "\nray==" not in vllm
        assert "\nvllm==" in vllm
        # The engine comes from the base environment, through the .pth.
        assert "mship-engine[" not in vllm
        assert base.splitlines()[-1] == "mship-engine[cuda]==0.8.0"

    def test_a_loader_env_reads_the_base_env_through_a_pth(self, home):
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0", ("vllm",))
        pth = os.path.join(paths.site_packages("cpu", "vllm"), "_mship_base.pth")
        assert open(pth).read() == f"import site; site.addsitedir({paths.site_packages('cpu')!r})\n"

    def test_a_loader_env_goes_under_the_extra_loaders_dir(self, home, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_EXTRA_LOADERS_DIR", str(tmp_path / "data" / "envs"))
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0", ("vllm",))
        assert paths.loader_root("cpu", "vllm") == str(tmp_path / "data" / "envs" / "cpu" / "vllm")
        assert os.path.isfile(paths.pins_copy("cpu", "vllm"))
        assert paths.launcher_dirs("cpu") == sorted(
            [paths.launcher_dir("cpu", "base"), str(tmp_path / "data" / "envs" / "cpu" / "vllm" / "bin")]
        )

    def test_a_built_variant_is_left_untouched(self, home):
        """A container may run as another user than the image's, who can't write the image's environments."""
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0", _all("cuda"))
        for env in VARIANTS["cuda"].envs():
            _make_venv("cuda", engine.PYTHON_VERSION, env.name)
        for root, dirs, files in os.walk(home):
            for name in (*dirs, *files):
                os.chmod(os.path.join(root, name), 0o555)
        os.chmod(home, 0o555)
        try:
            with patch.object(engine, "_run") as run:
                engine.provision(VARIANTS["cuda"], "/usr/bin/uv", "0.8.0", _all("cuda"))
        finally:
            os.chmod(home, 0o755)
            for root, dirs, files in os.walk(home):
                for name in (*dirs, *files):
                    os.chmod(os.path.join(root, name), 0o755)
        run.assert_not_called()

    def test_a_changed_pin_resyncs_the_env(self, home):
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0", ("vllm",))
        for env in VARIANTS["cpu"].envs():
            _make_venv("cpu", engine.PYTHON_VERSION, env.name)
        with open(paths.pins_copy("cpu", "vllm"), "a") as f:
            f.write("# edited\n")
        with patch.object(engine, "_run") as run:
            engine.provision(VARIANTS["cpu"], "/usr/bin/uv", "0.8.0", ("vllm",))
        assert [call[0][0][run.call_args_list[0][0][0].index("--python") + 1] for call in run.call_args_list] == [
            paths.venv_dir("cpu", "vllm")
        ]

    @pytest.mark.parametrize("name", sorted(VARIANTS))
    def test_each_env_launcher_starts_that_envs_python(self, home, name):
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS[name], "/usr/bin/uv", "0.8.0", _all(name))
        envs = [env.name for env in VARIANTS[name].envs()]
        assert paths.launcher_dirs(name) == sorted(paths.launcher_dir(name, env) for env in envs)
        for env in envs:
            body = open(os.path.join(paths.launcher_dir(name, env), f"mship-python-{env}")).read()
            assert f'exec {paths.venv_python(name, env)} "$@"' in body

    @pytest.mark.parametrize(
        ("name", "env", "expected"), [("cuda", "vllm", True), ("cuda", "base", False), ("cpu", "vllm", False)]
    )
    def test_only_a_cuda_loader_launcher_puts_the_base_cuda_libraries_first(self, home, name, env, expected):
        with patch.object(engine, "_run"):
            engine.provision(VARIANTS[name], "/usr/bin/uv", "0.8.0", _all(name))
        body = open(os.path.join(paths.launcher_dir(name, env), f"mship-python-{env}")).read()
        assert (f"export LD_LIBRARY_PATH={paths.cuda_libs(name)}" in body) is expected

    def test_a_failed_sync_leaves_no_success_stamp(self, home):
        with patch.object(engine, "_run", side_effect=[None, engine.EngineError("boom")]):
            with pytest.raises(engine.EngineError):
                engine.provision(VARIANTS["thin"], "/usr/bin/uv", "0.8.0")
        assert not os.path.exists(paths.pins_copy("thin"))


def _make_venv(name: str, python_version: str | None, env: str = "base") -> None:
    """A venv's interpreter, plus the pyvenv.cfg `uv venv` writes when *python_version* is set."""
    python = paths.venv_python(name, env)
    os.makedirs(os.path.dirname(python), exist_ok=True)
    open(python, "w").close()
    if python_version is not None:
        with open(os.path.join(paths.venv_dir(name, env), "pyvenv.cfg"), "w") as f:
            f.write(f"home = /opt/python/bin\nimplementation = CPython\nversion_info = {python_version}\n")


def _provision_env(name: str, version: str | None = "0.8.0") -> None:
    """Every environment of variant *name*, each stamped as built by *version* when it is set."""
    for env in VARIANTS[name].envs():
        python = paths.venv_python(name, env.name)
        os.makedirs(os.path.dirname(python), exist_ok=True)
        open(python, "w").close()
        if version is not None:
            with open(paths.pins_copy(name, env.name), "w") as f:
                f.write(f"idna==3.10\n{engine.engine_requirement(env, version)}\n")


class TestIsCurrent:
    def test_matching_version(self, home):
        _provision_env("cpu")
        assert engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_version_skew(self, home):
        _provision_env("cpu", "0.7.12")
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_missing_pins(self, home):
        _provision_env("cpu", version=None)
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_empty_pins(self, home):
        _provision_env("cpu", version=None)
        open(paths.pins_copy("cpu"), "w").close()
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_missing_venv(self, home):
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_a_missing_loader_env(self, home):
        _provision_env("cpu")
        shutil.rmtree(paths.venv_dir("cpu", "vllm"))
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_a_loader_never_installed_is_not_needed(self, home):
        _provision_env("cpu")
        shutil.rmtree(paths.loader_root("cpu", "vllm"))
        assert engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_a_loader_env_built_by_another_version(self, home):
        _provision_env("cpu")
        with open(paths.pins_copy("cpu", "vllm"), "w") as f:
            f.write("mship-engine[cpu,vllm-cpu]==0.7.12\n")
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")

    def test_a_base_env_from_before_the_split(self, home):
        """The cpu base env used to carry vllm-cpu: its stamp names both extras, so the next bootstrap re-syncs it."""
        _provision_env("cpu")
        with open(paths.pins_copy("cpu"), "w") as f:
            f.write("mship-engine[cpu,vllm-cpu]==0.8.0\n")
        assert not engine.is_current(VARIANTS["cpu"], "0.8.0")


class TestDescribeStaleness:
    def test_not_bootstrapped_names_the_command(self, home):
        message = engine.describe_staleness(VARIANTS["cuda"], "0.8.0")
        assert "has not been bootstrapped" in message
        assert "mship bootstrap --cuda" in message

    def test_not_bootstrapped_points_at_what_is(self, home):
        _provision_env("cpu")
        assert "Provisioned: cpu" in engine.describe_staleness(VARIANTS["cuda"], "0.8.0")

    def test_a_missing_loader_env_is_named(self, home):
        _provision_env("cuda")
        shutil.rmtree(paths.venv_dir("cuda", "diffusers"))
        assert "the cuda diffusers environment is missing" in engine.describe_staleness(VARIANTS["cuda"], "0.8.0")

    def test_skew_names_both_versions(self, home):
        _provision_env("cpu", "0.7.12")
        message = engine.describe_staleness(VARIANTS["cpu"], "0.8.0")
        assert "built for mship 0.7.12" in message
        assert "but this is 0.8.0" in message


class TestProvisionedVariants:
    def test_empty_when_nothing_provisioned(self, home):
        assert engine.provisioned_variants() == []

    def test_lists_only_complete_envs(self, home):
        os.makedirs(paths.env_dir("cuda"), exist_ok=True)
        _provision_env("cpu")
        assert engine.provisioned_variants() == ["cpu"]

    def test_ignores_directories_that_are_not_variants(self, home):
        _provision_env("cpu")
        stray = paths.venv_python("scratch")
        os.makedirs(os.path.dirname(stray), exist_ok=True)
        open(stray, "w").close()
        assert engine.provisioned_variants() == ["cpu"]


class TestDescribeEnvs:
    def test_empty_when_nothing_provisioned(self, home):
        assert engine.describe_envs() == []

    def test_a_file_hardlinked_into_two_envs_counts_once(self, home):
        _provision_env("cpu")
        shared = os.path.join(paths.venv_dir("cpu"), "big.so")
        with open(shared, "wb") as f:
            f.write(b"x" * 10_000)
        os.link(shared, os.path.join(paths.venv_dir("cpu", "vllm"), "big.so"))
        assert 10_000 <= engine._tree_size(paths.env_dir("cpu")) < 20_000

    def test_lists_only_complete_envs(self, home):
        os.makedirs(paths.env_dir("cuda"), exist_ok=True)
        _provision_env("cpu")
        assert [name for name, _ in engine.describe_envs()] == ["cpu"]

    def test_counts_loader_envs_outside_the_variant_folder(self, home, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_EXTRA_LOADERS_DIR", str(tmp_path / "data" / "envs"))
        _provision_env("cpu")
        with open(os.path.join(paths.venv_dir("cpu", "vllm"), "big.so"), "wb") as f:
            f.write(b"x" * 10_000)
        assert engine._tree_size(*engine._env_trees(VARIANTS["cpu"])) >= 10_000


class TestStaleProblem:
    def test_none_when_every_env_is_current(self, home):
        _provision_env("cpu")
        assert engine.stale_problem(VARIANTS["cpu"], "0.8.0") is None

    def test_names_the_loader_env_that_is_missing(self, home):
        _provision_env("cuda")
        shutil.rmtree(paths.venv_dir("cuda", "diffusers"))
        assert engine.stale_problem(VARIANTS["cuda"], "0.8.0") == "the cuda diffusers environment is missing"

    def test_names_the_env_and_both_versions(self, home):
        _provision_env("cpu")
        with open(paths.pins_copy("cpu", "vllm"), "w") as f:
            f.write("mship-engine[cpu,vllm-cpu]==0.7.12\n")
        assert engine.stale_problem(VARIANTS["cpu"], "0.8.0") == (
            "the cpu vllm environment was built for mship 0.7.12, but this is 0.8.0"
        )


def _component(state: State, **fields: str) -> Component:
    return Component("llama.cpp", lambda v: None, lambda v: {}, lambda v: Status(state, **fields))


class TestDescribeComponent:
    def test_a_present_component_gives_its_release_and_path(self):
        line = engine.describe_component(_component(State.PRESENT, release="b1", path="/x/llama"), VARIANTS["cpu"])
        assert line.split() == ["llama.cpp", "present", "b1", "/x/llama"]

    def test_a_missing_one_gives_the_command_that_installs_it(self):
        line = engine.describe_component(_component(State.MISSING), VARIANTS["cuda"])
        assert line.split(maxsplit=2) == ["llama.cpp", "missing", "— run: mship bootstrap --cuda"]

    def test_an_unusable_one_gives_why(self):
        line = engine.describe_component(_component(State.UNUSABLE, warning="/x is not executable"), VARIANTS["cpu"])
        assert line.endswith("unusable  — /x is not executable")

    @pytest.mark.parametrize("state", [State.NOT_NEEDED, State.UNAVAILABLE])
    def test_one_that_does_not_apply_says_so(self, state):
        assert engine.describe_component(_component(state), VARIANTS["cpu"]).endswith(state.value)


class TestPrintInfo:
    def test_lists_each_components_under_a_provisioned_variant(self, home, capsys):
        _provision_env("cpu")
        engine.print_info("0.8.0", [_component(State.MISSING)])
        out = capsys.readouterr().out
        assert "    llama.cpp" in out
        assert "missing" in out

    def test_a_stale_env_is_named_with_the_fix(self, home, capsys):
        _provision_env("cpu", "0.7.12")
        engine.print_info("0.8.0")
        assert (
            "stale: the cpu environment was built for mship 0.7.12, but this is 0.8.0; run: mship bootstrap --cpu"
            in capsys.readouterr().out
        )

    def test_a_variant_that_serves_no_models_lists_no_components(self, home, capsys):
        _provision_env("thin")
        engine.print_info("0.8.0", [_component(State.MISSING)])
        assert "llama.cpp" not in capsys.readouterr().out
