"""llama.cpp's pinned build: the `llama-server` the llama_server loader runs and the `llama-fit-params` its preflight
runs, plus the ggml backend a GPU variant adds beside them. `server_build` provisions it.

The wrapper runs them as `llama-server.sh server …` and `llama-server.sh fit-params …`, never through the unified
`llama` binary, whose `serve` hands the model to a background service shared by the whole machine."""

from __future__ import annotations

import platform
from typing import NamedTuple

from .server_build import Archive, ArchiveServer, Backend, Build
from .variants import Variant

# Own-CI builds for every platform; see .github/workflows/llama-cpp-build.yml.
_LLAMA_CPP_TAG = "b12981"
_LLAMA_CPP_RELEASE = "llamacpp-b12981"
_ENGINE_BUILDS_REPO = "modelship-ai/engine-builds"
_LLAMA_CPP_RELEASE_URL = f"https://github.com/{_ENGINE_BUILDS_REPO}/releases/download/{_LLAMA_CPP_RELEASE}"

# Line-anchored: llama-cpp-build.yml's pin job rewrites these by sed.
_SHA256_LINUX_X64 = "03b19b6774686641e1e688cf2c02009a93945562daab5e0c1581efe65a41d9e0"
_SHA256_LINUX_ARM64 = "5bb7eec440927e5d630a9bbfff869c4da149844fbc6b7ae8e84ff096d8ac4b47"
_SHA256_MACOS_ARM64_METAL = "fc92f6dcb20c7a6589ee598bea21178dff798e8ee1b05e5d8866224ca50d2b7a"
_SHA256_CUDA_X64 = "cec786ba473d59a3905cc501cdebd1d44a0b8c8c5fa57c8d7287aa51441a574c"
_SHA256_CUDA_ARM64 = "d744d0f2566417eefb0888b71de6f69441115f3446ef835faa9a277aafd7b2a8"
_SHA256_VULKAN_X64 = "14ad6b6c70c1814264a860ff4dcd402c19061600b759e14dbef80644747c6122"
_SHA256_VULKAN_ARM64 = "3d58b2cd8274750a89e0aed0caf7c79502e85319e2fdf3b16ef5600bbd46e350"


class _ServerBuild(NamedTuple):
    """`lib_env` is the loader-path env var the wrapper script exports."""

    url: str
    sha256: str
    lib_env: str


_SERVER_BUILDS: dict[tuple[str, str], _ServerBuild] = {
    ("Darwin", "arm64"): _ServerBuild(
        url=f"{_LLAMA_CPP_RELEASE_URL}/llama-server-{_LLAMA_CPP_TAG}-macos-arm64-metal.tar.gz",
        sha256=_SHA256_MACOS_ARM64_METAL,
        lib_env="DYLD_LIBRARY_PATH",
    ),
    ("Linux", "x86_64"): _ServerBuild(
        url=f"{_LLAMA_CPP_RELEASE_URL}/llama-server-{_LLAMA_CPP_TAG}-linux-x64.tar.gz",
        sha256=_SHA256_LINUX_X64,
        lib_env="LD_LIBRARY_PATH",
    ),
    ("Linux", "aarch64"): _ServerBuild(
        url=f"{_LLAMA_CPP_RELEASE_URL}/llama-server-{_LLAMA_CPP_TAG}-linux-arm64.tar.gz",
        sha256=_SHA256_LINUX_ARM64,
        lib_env="LD_LIBRARY_PATH",
    ),
}


class _GgmlBackend(NamedTuple):
    """Dlopen'd by llama.cpp; layered over its platform's server build."""

    url: str
    sha256: str
    so_name: str


_GGML_BACKENDS: dict[tuple[str, str, str], _GgmlBackend] = {
    ("cuda", "Linux", "x86_64"): _GgmlBackend(
        url=f"{_LLAMA_CPP_RELEASE_URL}/libggml-cuda-{_LLAMA_CPP_TAG}-linux-x64-cuda13.tar.gz",
        sha256=_SHA256_CUDA_X64,
        so_name="libggml-cuda.so",
    ),
    ("cuda", "Linux", "aarch64"): _GgmlBackend(
        url=f"{_LLAMA_CPP_RELEASE_URL}/libggml-cuda-{_LLAMA_CPP_TAG}-linux-arm64-cuda13.tar.gz",
        sha256=_SHA256_CUDA_ARM64,
        so_name="libggml-cuda.so",
    ),
    ("vulkan", "Linux", "x86_64"): _GgmlBackend(
        url=f"{_LLAMA_CPP_RELEASE_URL}/libggml-vulkan-{_LLAMA_CPP_TAG}-linux-x64.tar.gz",
        sha256=_SHA256_VULKAN_X64,
        so_name="libggml-vulkan.so",
    ),
    ("vulkan", "Linux", "aarch64"): _GgmlBackend(
        url=f"{_LLAMA_CPP_RELEASE_URL}/libggml-vulkan-{_LLAMA_CPP_TAG}-linux-arm64.tar.gz",
        sha256=_SHA256_VULKAN_ARM64,
        so_name="libggml-vulkan.so",
    ),
}


def _build(variant: Variant) -> Build | None:
    key = (platform.system(), platform.machine())
    if (server := _SERVER_BUILDS.get(key)) is None:
        return None
    backend = _GGML_BACKENDS.get((variant.name, *key))
    return Build(
        Archive(server.url, server.sha256),
        server.lib_env,
        None if backend is None else Backend(Archive(backend.url, backend.sha256), backend.so_name),
    )


SERVER = ArchiveServer(
    title=f"llama.cpp {_LLAMA_CPP_TAG}",
    loader="llama_server",
    folder="llama.cpp",
    release=_LLAMA_CPP_RELEASE,
    programs=("llama-server", "llama-fit-params"),
    program_prefix="llama-",
    wrapper="llama-server.sh",
    env_var="MSHIP_LLAMA_SERVER_BIN",
    build=_build,
)
COMPONENT = SERVER.component("llama.cpp")
