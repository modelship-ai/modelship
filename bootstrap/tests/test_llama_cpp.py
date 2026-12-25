import dataclasses
import os
import stat
import subprocess

import pytest

from mship_bootstrap import llama_cpp, paths, server_build
from mship_bootstrap.component import State
from mship_bootstrap.errors import ProvisionError
from mship_bootstrap.variants import VARIANTS

_CPU = VARIANTS["cpu"]


@pytest.fixture
def release_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "x86_64")
    return os.path.join(paths.builds_dir("cpu"), "llama.cpp", llama_cpp._LLAMA_CPP_RELEASE)


def _install_build(release_dir: str, mode: int = 0o755) -> str:
    extract_dir = os.path.join(release_dir, "extracted")
    os.makedirs(extract_dir)
    for program in llama_cpp.SERVER.programs:
        binary = os.path.join(extract_dir, program)
        open(binary, "w").close()
        os.chmod(binary, mode)
    return os.path.join(extract_dir, llama_cpp.SERVER.programs[0])


def test_provision_writes_a_wrapper_any_uid_can_run(release_dir):
    _install_build(release_dir)
    wrapper = llama_cpp.SERVER.provision(_CPU)
    assert wrapper == os.path.join(release_dir, "llama-server.sh")
    assert stat.S_IMODE(os.stat(wrapper).st_mode) == 0o755


def test_the_wrapper_runs_the_program_its_first_argument_names(release_dir):
    _install_build(release_dir)
    for program in llama_cpp.SERVER.programs:
        with open(os.path.join(release_dir, "extracted", program), "w") as f:
            f.write('#!/bin/sh\necho "$(basename "$0") $*"\n')
    wrapper = llama_cpp.SERVER.provision(_CPU)
    for argument, program in (("server", "llama-server"), ("fit-params", "llama-fit-params")):
        output = subprocess.run(
            [wrapper, argument, "-m", "a b.gguf"], capture_output=True, text=True, check=True
        ).stdout
        assert output == f"{program} -m a b.gguf\n"


def test_a_build_missing_a_program_is_not_usable(release_dir):
    _install_build(release_dir)
    llama_cpp.SERVER.provision(_CPU)
    os.remove(os.path.join(release_dir, "extracted", "llama-fit-params"))
    assert llama_cpp.SERVER.status(_CPU).state is State.MISSING


def test_provision_fetches_a_rebuild_of_an_installed_tag(release_dir, monkeypatch):
    _install_build(release_dir)
    rebuild_dir = f"{release_dir}-r2"
    fetched = []

    def fetch(url, sha256, archive_path, extract_dir, **kwargs):
        fetched.append(extract_dir)
        _install_build(rebuild_dir)

    monkeypatch.setattr(
        llama_cpp, "SERVER", dataclasses.replace(llama_cpp.SERVER, release=f"{llama_cpp._LLAMA_CPP_RELEASE}-r2")
    )
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", fetch)
    assert llama_cpp.SERVER.provision(_CPU) == os.path.join(rebuild_dir, "llama-server.sh")
    assert fetched == [os.path.join(rebuild_dir, "extracted")]
    assert os.listdir(os.path.dirname(release_dir)) == [os.path.basename(rebuild_dir)]


def test_provision_leaves_a_built_tree_untouched(release_dir, monkeypatch):
    """A container may run as another user than the image's, who can't chmod or write the image's builds."""
    _install_build(release_dir)
    llama_cpp.SERVER.provision(_CPU)

    def refuse(*_args, **_kwargs):
        raise PermissionError("not the owner")

    monkeypatch.setattr(os, "chmod", refuse)
    monkeypatch.setattr(os, "replace", refuse)
    assert llama_cpp.SERVER.provision(_CPU) == os.path.join(release_dir, "llama-server.sh")


def test_provision_makes_an_existing_binary_executable(release_dir):
    binary = _install_build(release_dir, mode=0o644)
    assert llama_cpp.SERVER.provision(_CPU) is not None
    assert stat.S_IMODE(os.stat(binary).st_mode) == 0o755


def test_engine_env_names_the_wrapper(release_dir, capsys):
    assert llama_cpp.SERVER.engine_env(_CPU) == {}
    assert "the llama_server loader will not work" in capsys.readouterr().err
    _install_build(release_dir)
    wrapper = llama_cpp.SERVER.provision(_CPU)
    assert llama_cpp.SERVER.engine_env(_CPU) == {"MSHIP_LLAMA_SERVER_BIN": wrapper}


def test_an_explicit_binary_is_passed_through(release_dir, monkeypatch):
    monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", "/opt/llama")
    assert llama_cpp.SERVER.engine_env(_CPU) == {"MSHIP_LLAMA_SERVER_BIN": "/opt/llama"}


def test_locate_leaves_the_wrapper_untouched(release_dir):
    _install_build(release_dir)
    wrapper = os.path.join(release_dir, "llama-server.sh")
    with open(wrapper, "w") as f:
        f.write("bootstrap-written\n")
    os.chmod(wrapper, 0o755)
    assert llama_cpp.SERVER.locate(_CPU) == wrapper
    with open(wrapper) as f:
        assert f.read() == "bootstrap-written\n"


def test_locate_rejects_a_wrapper_this_user_cannot_execute(release_dir, capsys):
    _install_build(release_dir)
    wrapper = os.path.join(release_dir, "llama-server.sh")
    open(wrapper, "w").close()
    os.chmod(wrapper, 0o644)
    assert llama_cpp.SERVER.locate(_CPU) is None
    assert "not executable" in capsys.readouterr().err


def test_locate_rejects_a_binary_this_user_cannot_execute(release_dir, capsys):
    binary = _install_build(release_dir, mode=0o644)
    wrapper = os.path.join(release_dir, "llama-server.sh")
    open(wrapper, "w").close()
    os.chmod(wrapper, 0o755)
    assert llama_cpp.SERVER.locate(_CPU) is None
    assert f"{binary} is not executable" in capsys.readouterr().err


def test_locate_without_wrapper_returns_none(release_dir, capsys):
    _install_build(release_dir)
    assert llama_cpp.SERVER.locate(_CPU) is None
    assert "mship bootstrap --cpu" in capsys.readouterr().err


def test_locate_never_fetches(release_dir, monkeypatch):
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    assert llama_cpp.SERVER.locate(_CPU) is None


def test_provision_fails_when_the_download_fails(release_dir, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("HTTP 404")

    monkeypatch.setattr(server_build, "fetch_and_extract_archive", fail)
    with pytest.raises(ProvisionError, match="HTTP 404"):
        llama_cpp.SERVER.provision(_CPU)


def _fake_fetch(fetched: list[str]):
    """Each archive extracts to the files its consumer looks for."""

    def fetch(url, sha256, archive_path, extract_dir, **kwargs):
        name = url.rsplit("/", 1)[1]
        fetched.append(name)
        os.makedirs(extract_dir)
        backend = name.split(f"-{llama_cpp._LLAMA_CPP_TAG}-")[0] + ".so"
        for target in (backend,) if name.startswith("libggml-") else llama_cpp.SERVER.programs:
            open(os.path.join(extract_dir, target), "w").close()

    return fetch


@pytest.mark.parametrize(("machine", "platform_name"), [("x86_64", "linux-x64"), ("aarch64", "linux-arm64")])
def test_vulkan_layers_its_backend_over_the_server_build(release_dir, monkeypatch, machine, platform_name):
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: machine)
    fetched: list[str] = []
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", _fake_fetch(fetched))

    wrapper = llama_cpp.SERVER.provision(VARIANTS["vulkan"])

    tag = llama_cpp._LLAMA_CPP_TAG
    assert fetched == [f"llama-server-{tag}-{platform_name}.tar.gz", f"libggml-vulkan-{tag}-{platform_name}.tar.gz"]
    assert os.path.isfile(os.path.join(os.path.dirname(wrapper), "extracted", "libggml-vulkan.so"))


def test_vulkan_build_without_its_backend_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.delenv("MSHIP_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "x86_64")
    _install_build(os.path.join(paths.builds_dir("vulkan"), "llama.cpp", llama_cpp._LLAMA_CPP_RELEASE))
    assert llama_cpp.SERVER.locate(VARIANTS["vulkan"]) is None

    fetched: list[str] = []
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", _fake_fetch(fetched))
    llama_cpp.SERVER.provision(VARIANTS["vulkan"])
    assert len(fetched) == 2


def test_cpu_fetches_no_backend(release_dir, monkeypatch):
    fetched: list[str] = []
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", _fake_fetch(fetched))
    llama_cpp.SERVER.provision(_CPU)
    assert fetched == [f"llama-server-{llama_cpp._LLAMA_CPP_TAG}-linux-x64.tar.gz"]


@pytest.mark.parametrize(("machine", "platform_name"), [("x86_64", "linux-x64"), ("aarch64", "linux-arm64")])
def test_cuda_puts_torchs_cuda_libraries_on_the_loader_path(release_dir, monkeypatch, machine, platform_name):
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: machine)
    cuda_libs = paths.cuda_libs("cuda")
    os.makedirs(cuda_libs)
    fetched: list[str] = []
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", _fake_fetch(fetched))

    wrapper = llama_cpp.SERVER.provision(VARIANTS["cuda"])

    tag = llama_cpp._LLAMA_CPP_TAG
    assert fetched == [
        f"llama-server-{tag}-{platform_name}.tar.gz",
        f"libggml-cuda-{tag}-{platform_name}-cuda13.tar.gz",
    ]
    with open(wrapper) as f:
        assert f":{cuda_libs}${{LD_LIBRARY_PATH" in f.read()


def test_cuda_without_torchs_cuda_libraries_fails_before_fetching(release_dir, monkeypatch):
    monkeypatch.setattr(server_build, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    with pytest.raises(ProvisionError, match=r"nvidia/cu13/lib is missing; the llama.cpp b\d+ CUDA build"):
        llama_cpp.SERVER.provision(VARIANTS["cuda"])


def test_provision_fails_without_a_build_for_the_platform(release_dir, monkeypatch):
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "riscv64")
    with pytest.raises(ProvisionError, match="no llama.cpp b\\d+ build for --cpu on Linux/riscv64"):
        llama_cpp.SERVER.provision(_CPU)


def test_status_of_a_build_that_isnt_there(release_dir, capsys):
    status = llama_cpp.SERVER.status(_CPU)
    assert status.state is State.MISSING
    assert status.release == llama_cpp._LLAMA_CPP_RELEASE
    assert "mship bootstrap --cpu" in status.warning
    assert capsys.readouterr().err == ""


def test_status_of_a_usable_build_names_the_wrapper(release_dir):
    _install_build(release_dir)
    wrapper = os.path.join(release_dir, "llama-server.sh")
    open(wrapper, "w").close()
    os.chmod(wrapper, 0o755)
    status = llama_cpp.SERVER.status(_CPU)
    assert (status.state, status.path, status.warning) == (State.PRESENT, wrapper, "")


def test_status_of_a_build_this_user_cannot_execute(release_dir):
    binary = _install_build(release_dir, mode=0o644)
    wrapper = os.path.join(release_dir, "llama-server.sh")
    open(wrapper, "w").close()
    os.chmod(wrapper, 0o755)
    status = llama_cpp.SERVER.status(_CPU)
    assert status.state is State.UNUSABLE
    assert f"{binary} is not executable" in status.warning


def test_status_of_a_binary_the_operator_names(release_dir, monkeypatch):
    monkeypatch.setenv("MSHIP_LLAMA_SERVER_BIN", "/opt/llama")
    status = llama_cpp.SERVER.status(_CPU)
    assert (status.state, status.path) == (State.PRESENT, "/opt/llama")
    assert "MSHIP_LLAMA_SERVER_BIN" in status.release


def test_status_without_a_build_for_the_platform(release_dir, monkeypatch):
    monkeypatch.setattr(llama_cpp.platform, "machine", lambda: "riscv64")
    assert llama_cpp.SERVER.status(_CPU).state is State.UNAVAILABLE
