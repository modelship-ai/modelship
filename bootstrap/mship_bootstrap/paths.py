"""Filesystem layout owned by the bootstrapper, rooted at MSHIP_HOME.

MSHIP_HOME must stay node-local, and the engine gets it resolved; MSHIP_CACHE_DIR is engine-owned, may point at
shared storage, and is not read here.
"""

from __future__ import annotations

import glob
import os

from .launchers import BASE_ENV

_DEFAULT_HOME = "~/.modelship"


def home() -> str:
    return os.path.abspath(os.path.expanduser(os.environ.get("MSHIP_HOME") or _DEFAULT_HOME))


def bin_dir() -> str:
    return os.path.join(home(), "bin")


def env_dir(variant: str) -> str:
    return os.path.join(home(), "envs", variant)


def _env_root(variant: str, env: str) -> str:
    """The base environment's files sit in the variant's folder, each loader's in a folder of its own inside it."""
    return env_dir(variant) if env == BASE_ENV else os.path.join(env_dir(variant), env)


def venv_dir(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(_env_root(variant, env), ".venv")


def venv_python(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(venv_dir(variant, env), "bin", "python")


def launcher_dir(variant: str, env: str) -> str:
    return os.path.join(env_dir(variant), env, "bin")


def launcher_dirs(variant: str) -> list[str]:
    """Every environment's launcher directory on disk, for the engine's PATH."""
    return sorted(glob.glob(os.path.join(glob.escape(env_dir(variant)), "*", "bin")))


def env_file() -> str:
    """Where `mship bootstrap` records the variant it built."""
    return os.path.join(home(), "env")


def pins_copy(variant: str, env: str = BASE_ENV) -> str:
    """Copy of the pins that built this environment; written only after a
    successful sync."""
    return os.path.join(_env_root(variant, env), "pins.txt")


def pins_staging(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(_env_root(variant, env), "pins.txt.partial")


def cuda_libs(variant: str) -> str:
    """libcudart and libcublas from the base environment's nvidia-cuda-runtime and nvidia-cublas wheels, which the
    llama.cpp and stable-diffusion.cpp CUDA builds load. Static: the engine environment is pinned to one CPython minor."""
    return os.path.join(venv_dir(variant), "lib", "python3.12", "site-packages", "nvidia", "cu13", "lib")


def builds_dir(variant: str) -> str:
    """Per-variant: a ggml backend mutates the extracted tree and the wrapper bakes
    in a venv-specific library path."""
    return os.path.join(home(), "builds", variant)
