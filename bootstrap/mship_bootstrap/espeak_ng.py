"""espeak-ng provisioning: the library and data the Kokoro frontend phonemizes with.

An unmodified espeak-ng commit built by modelship's own CI, one archive per platform: espeak-ng runs on the CPU only,
so every variant that serves models on a platform shares it. The engine gets the library's path in
MSHIP_ESPEAK_NG_LIB and its data's in MSHIP_ESPEAK_NG_DATA.
"""

from __future__ import annotations

import os
import platform
import sys
from typing import NamedTuple

from . import paths
from .builds import remove_other_releases
from .component import Component, State, Status
from .errors import ProvisionError
from .fetch import fetch_and_extract_archive
from .variants import Variant

# Own-CI builds of one upstream commit; see .github/workflows/espeak-ng-build.yml.
_ESPEAK_NG_COMMIT = "8b05a27f0a6e6e76f2cdc652553da493add34113"
_ESPEAK_NG_RELEASE = "espeakng-8b05a27f0a"
_ENGINE_BUILDS_REPO = "modelship-ai/engine-builds"

# Line-anchored: espeak-ng-build.yml's pin job rewrites these by sed.
_SHA256_LINUX_X64 = "535ed5d64e4f7811d7a6b50f28af9b1720008e3af8fabf9b7812508d83eca308"
_SHA256_LINUX_ARM64 = "fa9b158e8ce0e21e3180e16494b3dc3e927fdbada03fb71184ad11d56700caf4"
_SHA256_MACOS_ARM64 = "79f18c317df9535f6d4fc7beeb2a6f65177b93b6da7ab30991fad09614ada4e3"


class _Build(NamedTuple):
    name: str
    sha256: str
    library: str


_BUILDS: dict[tuple[str, str], _Build] = {
    ("Linux", "x86_64"): _Build("linux-x64", _SHA256_LINUX_X64, "libespeak-ng.so"),
    ("Linux", "aarch64"): _Build("linux-arm64", _SHA256_LINUX_ARM64, "libespeak-ng.so"),
    ("Darwin", "arm64"): _Build("macos-arm64", _SHA256_MACOS_ARM64, "libespeak-ng.dylib"),
}


class EspeakNg(NamedTuple):
    """The paths the engine gets: the library and the espeak-ng-data directory it reads."""

    library: str
    data: str


def _url(build: _Build) -> str:
    build_id = _ESPEAK_NG_COMMIT[:10]
    return (
        f"https://github.com/{_ENGINE_BUILDS_REPO}/releases/download/{_ESPEAK_NG_RELEASE}/"
        f"espeak-ng-{build_id}-{build.name}.tar.gz"
    )


def _build() -> _Build | None:
    return _BUILDS.get((platform.system(), platform.machine()))


def _release_dir(variant: Variant) -> str:
    return os.path.join(paths.builds_dir(variant.name), "espeak-ng", _ESPEAK_NG_RELEASE)


def _installed(variant: Variant, build: _Build) -> EspeakNg:
    extract_dir = os.path.join(_release_dir(variant), "extracted")
    return EspeakNg(os.path.join(extract_dir, build.library), os.path.join(extract_dir, "espeak-ng-data"))


def _complete(found: EspeakNg) -> bool:
    return os.path.isfile(found.library) and os.path.isfile(os.path.join(found.data, "phondata"))


def provision(variant: Variant) -> EspeakNg:
    """Downloads the build if it isn't there yet. Returns its paths."""
    build = _build()
    if build is None:
        raise ProvisionError(
            f"error: there is no espeak-ng build for {platform.system()}/{platform.machine()}; "
            f"--{variant.name} needs one for text-to-speech."
        )
    found = _installed(variant, build)
    release_dir = _release_dir(variant)
    if _complete(found):
        remove_other_releases(release_dir)
        return found
    print(f"mship: fetching espeak-ng {_ESPEAK_NG_COMMIT[:10]}", flush=True)
    try:
        fetch_and_extract_archive(
            _url(build),
            build.sha256,
            os.path.join(release_dir, "archive.tar.gz"),
            os.path.join(release_dir, "extracted"),
        )
    except Exception as e:
        raise ProvisionError(f"error: espeak-ng {_ESPEAK_NG_COMMIT[:10]} provisioning failed: {e}") from e
    if not _complete(found):
        raise ProvisionError(f"error: the espeak-ng archive for {build.name} has no {build.library} and espeak-ng-data")
    remove_other_releases(release_dir)
    return found


def status(variant: Variant) -> Status:
    """Whether the build is there, without downloading or printing."""
    return _look(variant)[0]


def locate(variant: Variant) -> EspeakNg | None:
    """Same, but never downloads: for the commands that install nothing."""
    current, found = _look(variant)
    if current.warning:
        print(f"warning: {current.warning}", file=sys.stderr)
    return found


def _look(variant: Variant) -> tuple[Status, EspeakNg | None]:
    build = _build()
    if build is None:
        return Status(State.UNAVAILABLE), None
    release = _ESPEAK_NG_COMMIT[:10]
    found = _installed(variant, build)
    if _complete(found):
        return Status(State.PRESENT, release, found.library), found
    warning = (
        f"no espeak-ng {release} build under {_release_dir(variant)}; "
        f"Kokoro text-to-speech will not work. Run: mship bootstrap --{variant.name}"
    )
    return Status(State.MISSING, release, warning=warning), None


def engine_env(variant: Variant) -> dict[str, str]:
    found = locate(variant)
    return {"MSHIP_ESPEAK_NG_LIB": found.library, "MSHIP_ESPEAK_NG_DATA": found.data} if found else {}


COMPONENT = Component("espeak-ng", provision, engine_env, status)
