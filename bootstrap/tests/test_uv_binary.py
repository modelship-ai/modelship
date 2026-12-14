import os
import subprocess

import pytest

from mship_bootstrap import paths, uv_binary

_PINNED = uv_binary._parse_version(uv_binary._UV_VERSION)
_OLDER = (*_PINNED[:-1], _PINNED[-1] - 1)
_NEWER = (*_PINNED[:-1], _PINNED[-1] + 1)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
    monkeypatch.setattr(uv_binary.platform, "system", lambda: "Linux")
    monkeypatch.setattr(uv_binary.platform, "machine", lambda: "x86_64")
    return tmp_path


def _versions(monkeypatch, versions: dict[str, tuple[int, ...] | None]) -> None:
    monkeypatch.setattr(uv_binary, "_uv_version", lambda uv: versions.get(uv))


def _fake_fetch(fetched: list[str], archives: list[str] | None = None):
    def fetch(url, sha256, archive_path, extract_dir, **kwargs):
        fetched.append(url)
        if archives is not None:
            archives.append(os.path.basename(archive_path))
        os.makedirs(extract_dir)
        open(os.path.join(extract_dir, "uv"), "w").close()

    return fetch


def _managed() -> str:
    return os.path.join(paths.bin_dir(), "uv")


@pytest.mark.parametrize("version", [_PINNED, _NEWER])
def test_the_hosts_uv_at_least_the_pinned_version_is_used(home, monkeypatch, version):
    monkeypatch.setattr(uv_binary.shutil, "which", lambda _name: "/usr/bin/uv")
    _versions(monkeypatch, {"/usr/bin/uv": version})
    monkeypatch.setattr(uv_binary, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    assert uv_binary.ensure_uv() == "/usr/bin/uv"


@pytest.mark.parametrize(
    ("version", "why"),
    [(_OLDER, f"is {'.'.join(map(str, _OLDER))}, older than {uv_binary._UV_VERSION}"), (None, "reports no version")],
)
def test_an_older_host_uv_is_passed_over_for_the_pinned_one(home, monkeypatch, capsys, version, why):
    monkeypatch.setattr(uv_binary.shutil, "which", lambda _name: "/usr/bin/uv")
    _versions(monkeypatch, {"/usr/bin/uv": version})
    fetched: list[str] = []
    archives: list[str] = []
    monkeypatch.setattr(uv_binary, "fetch_and_extract_archive", _fake_fetch(fetched, archives))
    assert uv_binary.ensure_uv() == _managed()
    assert fetched == [f"{uv_binary._UV_RELEASE_URL}/uv-x86_64-unknown-linux-gnu.tar.gz"]
    # A leftover archive of another version must not be taken for this one.
    assert archives == [f"uv-{uv_binary._UV_VERSION}-x86_64-unknown-linux-gnu.tar.gz"]
    assert f"the uv on PATH (/usr/bin/uv) {why}; using its own" in capsys.readouterr().out


def test_a_managed_uv_at_the_pinned_version_is_reused(home, monkeypatch):
    monkeypatch.setattr(uv_binary.shutil, "which", lambda _name: None)
    os.makedirs(paths.bin_dir())
    open(_managed(), "w").close()
    _versions(monkeypatch, {_managed(): _PINNED})
    monkeypatch.setattr(uv_binary, "fetch_and_extract_archive", lambda *a, **k: pytest.fail("fetched"))
    assert uv_binary.ensure_uv() == _managed()


def test_a_managed_uv_of_another_version_is_replaced(home, monkeypatch):
    monkeypatch.setattr(uv_binary.shutil, "which", lambda _name: None)
    os.makedirs(paths.bin_dir())
    open(_managed(), "w").close()
    _versions(monkeypatch, {_managed(): _OLDER})
    fetched: list[str] = []
    monkeypatch.setattr(uv_binary, "fetch_and_extract_archive", _fake_fetch(fetched))
    assert uv_binary.ensure_uv() == _managed()
    assert len(fetched) == 1


@pytest.mark.parametrize(
    ("stdout", "version"),
    [("uv 0.12.23 (abc1234 2026-12-01)\n", (0, 12, 23)), ("uv 0.13.0\n", (0, 13, 0)), ("something else\n", None)],
)
def test_the_version_is_read_from_uv(monkeypatch, stdout, version):
    monkeypatch.setattr(
        uv_binary.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=stdout)
    )
    assert uv_binary._uv_version("/usr/bin/uv") == version


def test_output_that_isnt_text_has_no_version(tmp_path):
    uv = tmp_path / "uv"
    uv.write_bytes(b"#!/bin/sh\nprintf 'uv \\377\\n'\n")
    uv.chmod(0o755)
    assert uv_binary._uv_version(str(uv)) is None


def test_a_uv_that_doesnt_run_has_no_version(monkeypatch):
    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, "uv")

    monkeypatch.setattr(uv_binary.subprocess, "run", fail)
    assert uv_binary._uv_version("/usr/bin/uv") is None
