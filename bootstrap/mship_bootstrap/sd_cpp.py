"""stable-diffusion.cpp's pinned build: the `sd-server` the stable_diffusion_cpp loader runs, one full build per
platform and backend. `server_build` provisions it."""

from __future__ import annotations

import platform
from typing import NamedTuple

from .server_build import Archive, ArchiveServer, Build
from .variants import Variant

# Own-CI builds, one per platform and backend; see .github/workflows/sd-cpp-build.yml.
_SD_CPP_TAG = "master-1106-532d2c1"
_SD_CPP_RELEASE = "sdcpp-master-1106-532d2c1"
_ENGINE_BUILDS_REPO = "modelship-ai/engine-builds"

# Line-anchored: sd-cpp-build.yml's pin job rewrites these by sed.
_SHA256_LINUX_X64_CPU = "a6519372a2e372867f417e8f201b6190e9a391f372e230d2753031d63146ccea"
_SHA256_LINUX_ARM64_CPU = "b99c8b54d9f9d743671a6764ef4c8b1db1d1abbd52adf125259e4841fec0dee6"
_SHA256_LINUX_X64_VULKAN = "206122c08663c17b58c35901045dfaef6db6075207bd30f9b97e00f443028bd2"
_SHA256_LINUX_ARM64_VULKAN = "88bf8386a029252a316bb43f8113d9e93491384f4e46d95afbabda804f7f4939"
_SHA256_LINUX_X64_CUDA13 = "1729a023a6a10677ce41885e7b7d09786f4cac988a55d15bd1ab2922529496d5"
_SHA256_LINUX_ARM64_CUDA13 = "dcdef794faa70594751a913c012894bb4205bdb2da1c0f0407f203c371ce1bd7"
_SHA256_MACOS_ARM64_METAL = "8b81606c839c5dc25de2fd500ed62a42195144586092bc3c94f54e6825c7066c"


class _Build(NamedTuple):
    """`lib_env` is the loader-path env var the wrapper script exports."""

    name: str
    sha256: str
    lib_env: str


_BUILDS: dict[tuple[str, str, str], _Build] = {
    ("cpu", "Linux", "x86_64"): _Build("linux-x64-cpu", _SHA256_LINUX_X64_CPU, "LD_LIBRARY_PATH"),
    ("cpu", "Linux", "aarch64"): _Build("linux-arm64-cpu", _SHA256_LINUX_ARM64_CPU, "LD_LIBRARY_PATH"),
    ("vulkan", "Linux", "x86_64"): _Build("linux-x64-vulkan", _SHA256_LINUX_X64_VULKAN, "LD_LIBRARY_PATH"),
    ("vulkan", "Linux", "aarch64"): _Build("linux-arm64-vulkan", _SHA256_LINUX_ARM64_VULKAN, "LD_LIBRARY_PATH"),
    ("cuda", "Linux", "x86_64"): _Build("linux-x64-cuda13", _SHA256_LINUX_X64_CUDA13, "LD_LIBRARY_PATH"),
    ("cuda", "Linux", "aarch64"): _Build("linux-arm64-cuda13", _SHA256_LINUX_ARM64_CUDA13, "LD_LIBRARY_PATH"),
    ("metal", "Darwin", "arm64"): _Build("macos-arm64-metal", _SHA256_MACOS_ARM64_METAL, "DYLD_LIBRARY_PATH"),
    # The Metal build runs `--backend cpu` without touching the GPU.
    ("cpu", "Darwin", "arm64"): _Build("macos-arm64-metal", _SHA256_MACOS_ARM64_METAL, "DYLD_LIBRARY_PATH"),
}


def _url(build: _Build) -> str:
    return (
        f"https://github.com/{_ENGINE_BUILDS_REPO}/releases/download/{_SD_CPP_RELEASE}/"
        f"sd-server-{_SD_CPP_TAG}-{build.name}.tar.gz"
    )


def _build(variant: Variant) -> Build | None:
    build = _BUILDS.get((variant.name, platform.system(), platform.machine()))
    return None if build is None else Build(Archive(_url(build), build.sha256), build.lib_env)


SERVER = ArchiveServer(
    title=f"stable-diffusion.cpp {_SD_CPP_TAG}",
    loader="stable_diffusion_cpp",
    folder="stable-diffusion.cpp",
    release=_SD_CPP_RELEASE,
    programs=("sd-server",),
    wrapper="sd-server.sh",
    env_var="MSHIP_SD_SERVER_BIN",
    build=_build,
)
COMPONENT = SERVER.component("stable-diffusion.cpp")
