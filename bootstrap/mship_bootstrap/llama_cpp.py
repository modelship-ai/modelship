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
_LLAMA_CPP_TAG = "b13710"
_LLAMA_CPP_RELEASE = "llamacpp-b13710"
_ENGINE_BUILDS_REPO = "modelship-ai/engine-builds"
_LLAMA_CPP_RELEASE_URL = f"https://github.com/{_ENGINE_BUILDS_REPO}/releases/download/{_LLAMA_CPP_RELEASE}"

# Line-anchored: llama-cpp-build.yml's pin job rewrites these by sed.
_SHA256_LINUX_X64 = "bad8efbed727bd44e13b6f2cd3a50dd388c306f7c6f35f7cf67bf38bb9a30a74"
_SHA256_LINUX_ARM64 = "4c20504d828568927ced619d1652c169a625d5b711356d7956eaeab5e4104c9d"
_SHA256_MACOS_ARM64_METAL = "ff83c9b64811ebe1fe99ab0c319ff90e6072a8466ccf05dd873b6f2bf4b00596"
_SHA256_CUDA_X64 = "fb53c50edd5b56a479f6050ddad6ec2f07d5a50f383cbc838e1a62abebc1b0d8"
_SHA256_CUDA_ARM64 = "692b54498ab33e0a1e6fea9f3857b9e7e0b63945f2f1a5ec72744f92ad49ca59"
_SHA256_VULKAN_X64 = "5f2f1b0437b1f51123e90d68096a5bb24ea9c2f6b90d7cb1c6f2533bd28c7b35"
_SHA256_VULKAN_ARM64 = "a329ec12423938d08d806639b406e7e8132e6c0d636918e2593b9d263ac41a0f"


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
