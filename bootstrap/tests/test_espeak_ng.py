import os

import pytest

from mship_bootstrap import espeak_ng, paths
from mship_bootstrap.component import State
from mship_bootstrap.errors import ProvisionError
from mship_bootstrap.variants import VARIANTS

_CPU = VARIANTS["cpu"]


@pytest.fixture
def release_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.setattr(espeak_ng.platform, "system", lambda: "Linux")
    monkeypatch.setattr(espeak_ng.platform, "machine", lambda: "x86_64")
    return os.path.join(paths.builds_dir("cpu"), "espeak-ng", espeak_ng._ESPEAK_NG_RELEASE)


def _unpack(extract_dir: str, library: str = "libespeak-ng.so") -> None:
    os.makedirs(os.path.join(extract_dir, "espeak-ng-data"))
    open(os.path.join(extract_dir, library), "w").close()
    open(os.path.join(extract_dir, "espeak-ng-data", "phondata"), "w").close()


def _fake_fetch(fetched: list[str], library: str = "libespeak-ng.so"):
    def fetch(url, sha256, archive_path, extract_dir, **kwargs):
        fetched.append(url.rsplit("/", 1)[1])
        _unpack(extract_dir, library)

    return fetch


@pytest.mark.parametrize(
    ("system", "machine", "build", "library"),
    [
        ("Linux", "x86_64", "linux-x64", "libespeak-ng.so"),
        ("Linux", "aarch64", "linux-arm64", "libespeak-ng.so"),
        ("Darwin", "arm64", "macos-arm64", "libespeak-ng.dylib"),
    ],
)
def test_provision_fetches_the_platforms_build(release_dir, monkeypatch, system, machine, build, library):
    monkeypatch.setattr(espeak_ng.platform, "system", lambda: system)
    monkeypatch.setattr(espeak_ng.platform, "machine", lambda: machine)
    fetched: list[str] = []
    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", _fake_fetch(fetched, library))
    found = espeak_ng.provision(_CPU)
    assert fetched == [f"espeak-ng-{espeak_ng._ESPEAK_NG_COMMIT[:10]}-{build}.tar.gz"]
    extract_dir = os.path.join(release_dir, "extracted")
    assert found == espeak_ng.EspeakNg(os.path.join(extract_dir, library), os.path.join(extract_dir, "espeak-ng-data"))


def test_provision_keeps_a_complete_build(release_dir, monkeypatch):
    _unpack(os.path.join(release_dir, "extracted"))
    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    assert espeak_ng.provision(_CPU) is not None


def test_provision_removes_an_earlier_release(release_dir, monkeypatch):
    _unpack(os.path.join(f"{release_dir}-old", "extracted"))
    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", _fake_fetch([]))
    espeak_ng.provision(_CPU)
    assert os.listdir(os.path.dirname(release_dir)) == [os.path.basename(release_dir)]


def test_provision_refuses_an_archive_without_data(release_dir, monkeypatch):
    def fetch(url, sha256, archive_path, extract_dir, **kwargs):
        os.makedirs(extract_dir)
        open(os.path.join(extract_dir, "libespeak-ng.so"), "w").close()

    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", fetch)
    with pytest.raises(ProvisionError, match="espeak-ng-data"):
        espeak_ng.provision(_CPU)


def test_a_failed_download_is_an_espeak_ng_error(release_dir, monkeypatch):
    def fetch(*args, **kwargs):
        raise OSError("404")

    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", fetch)
    with pytest.raises(ProvisionError, match="404"):
        espeak_ng.provision(_CPU)


def test_an_unknown_platform_is_refused(release_dir, monkeypatch):
    monkeypatch.setattr(espeak_ng.platform, "machine", lambda: "riscv64")
    with pytest.raises(ProvisionError, match="no espeak-ng build for Linux/riscv64"):
        espeak_ng.provision(_CPU)


def test_engine_env_points_at_the_library_and_its_data(release_dir):
    assert espeak_ng.engine_env(_CPU) == {}
    _unpack(os.path.join(release_dir, "extracted"))
    extract_dir = os.path.join(release_dir, "extracted")
    assert espeak_ng.engine_env(_CPU) == {
        "MSHIP_ESPEAK_NG_LIB": os.path.join(extract_dir, "libespeak-ng.so"),
        "MSHIP_ESPEAK_NG_DATA": os.path.join(extract_dir, "espeak-ng-data"),
    }


def test_locate_never_downloads(release_dir, monkeypatch, capsys):
    monkeypatch.setattr(espeak_ng, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    assert espeak_ng.locate(_CPU) is None
    assert "mship bootstrap --cpu" in capsys.readouterr().err
    _unpack(os.path.join(release_dir, "extracted"))
    assert espeak_ng.locate(_CPU) is not None


def test_status_says_what_locate_would_warn_about_without_printing_it(release_dir, capsys):
    status = espeak_ng.status(_CPU)
    assert status.state is State.MISSING
    assert status.release == espeak_ng._ESPEAK_NG_COMMIT[:10]
    assert "mship bootstrap --cpu" in status.warning
    assert capsys.readouterr().err == ""


def test_status_of_a_complete_build_names_the_library(release_dir):
    extract_dir = os.path.join(release_dir, "extracted")
    _unpack(extract_dir)
    status = espeak_ng.status(_CPU)
    assert (status.state, status.path) == (State.PRESENT, os.path.join(extract_dir, "libespeak-ng.so"))


def test_status_of_a_build_without_its_data_is_missing(release_dir):
    extract_dir = os.path.join(release_dir, "extracted")
    _unpack(extract_dir)
    os.remove(os.path.join(extract_dir, "espeak-ng-data", "phondata"))
    assert espeak_ng.status(_CPU).state is State.MISSING


def test_status_without_a_build_for_the_platform(release_dir, monkeypatch):
    monkeypatch.setattr(espeak_ng.platform, "machine", lambda: "riscv64")
    assert espeak_ng.status(_CPU).state is State.UNAVAILABLE
