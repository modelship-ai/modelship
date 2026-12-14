"""Locating uv, and fetching the pinned one when the host has none at least as new."""

from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import subprocess
import sys

from . import paths
from .errors import BootstrapError
from .fetch import FetchError, fetch_and_extract_archive

# The repo's `required-version`; tests/test_uv_pin.py checks they match.
_UV_VERSION = "0.12.23"
_UV_RELEASE_URL = f"https://github.com/astral-sh/uv/releases/download/{_UV_VERSION}"

# Update all four together with _UV_VERSION.
_SHA256_UV_LINUX_X64 = "9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6"
_SHA256_UV_LINUX_ARM64 = "6524bd338177ed50d035d39354e12545e993bbeba2ecbddf0480c5b3a81d313f"
_SHA256_UV_MACOS_ARM64 = "50487ae565ccd96e499056b4674d438f4c53170202617b4c759defe0c6a1b544"
_SHA256_UV_MACOS_X64 = "960da44cb4b73685206ddd250b19e0a117fa41095710c1038f081f5cb613efb4"

_UV_TARGETS: dict[tuple[str, str], tuple[str, str]] = {
    ("Linux", "x86_64"): ("x86_64-unknown-linux-gnu", _SHA256_UV_LINUX_X64),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", _SHA256_UV_LINUX_ARM64),
    ("Darwin", "arm64"): ("aarch64-apple-darwin", _SHA256_UV_MACOS_ARM64),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", _SHA256_UV_MACOS_X64),
}


class UvError(BootstrapError):
    pass


def ensure_uv() -> str:
    """The host's uv when it is at least the pinned version, else the pinned build in MSHIP_HOME, downloaded when
    it isn't there at that version. An older uv may resolve and sync differently from the one CI runs."""
    pinned = _parse_version(_UV_VERSION)
    if found := shutil.which("uv"):
        version = _uv_version(found)
        if version is not None and version >= pinned:
            return found
        why = "reports no version" if version is None else f"is {_describe(version)}, older than {_UV_VERSION}"
        print(f"mship: the uv on PATH ({found}) {why}; using its own", flush=True)

    managed = os.path.join(paths.bin_dir(), "uv")
    if os.path.isfile(managed) and _uv_version(managed) == pinned:
        return managed

    key = (platform.system(), platform.machine())
    target = _UV_TARGETS.get(key)
    if target is None:
        raise UvError(
            f"error: no pinned uv build for {key[0]}/{key[1]}.\n"
            "Install uv yourself (https://docs.astral.sh/uv/getting-started/installation/) and re-run."
        )
    slug, sha256 = target

    extract_dir = os.path.join(paths.bin_dir(), f"uv-{_UV_VERSION}")
    print(f"mship: fetching uv {_UV_VERSION}", flush=True)
    try:
        fetch_and_extract_archive(
            f"{_UV_RELEASE_URL}/uv-{slug}.tar.gz",
            sha256,
            os.path.join(paths.bin_dir(), f"uv-{_UV_VERSION}-{slug}.tar.gz"),
            extract_dir,
            flatten=True,
        )
    except FetchError as e:
        raise UvError(f"error: could not fetch uv: {e}") from e

    extracted = os.path.join(extract_dir, "uv")
    if not os.path.isfile(extracted):
        raise UvError(f"error: uv archive did not contain a uv binary at {extracted}")
    os.chmod(extracted, os.stat(extracted).st_mode | stat.S_IEXEC)
    os.replace(extracted, managed)
    shutil.rmtree(extract_dir, ignore_errors=True)
    return managed


def _uv_version(uv: str) -> tuple[int, ...] | None:
    """The version `uv --version` reports, e.g. (0, 12, 23); None when it doesn't run or says something else."""
    try:
        out = subprocess.run(
            [uv, "--version"], capture_output=True, text=True, errors="replace", timeout=30, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        print(f"warning: {uv} --version failed: {e}", file=sys.stderr)
        return None
    match = re.match(r"uv (\d+(?:\.\d+)*)", out.strip())
    return _parse_version(match.group(1)) if match else None


def _parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _describe(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))
