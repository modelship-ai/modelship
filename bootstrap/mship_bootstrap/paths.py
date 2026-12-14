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


def extra_loaders_dir() -> str:
    """Where the optional loaders' environments go: MSHIP_EXTRA_LOADERS_DIR, else beside the base environments. The
    images point it at their node-cache volume, so a recreated container keeps the loaders it installed."""
    configured = os.environ.get("MSHIP_EXTRA_LOADERS_DIR")
    return os.path.abspath(os.path.expanduser(configured)) if configured else os.path.join(home(), "envs")


def loader_root(variant: str, loader: str) -> str:
    """A loader environment's folder: its .venv, its launcher's bin/ and its pins."""
    return os.path.join(extra_loaders_dir(), variant, loader)


def _env_root(variant: str, env: str) -> str:
    return env_dir(variant) if env == BASE_ENV else loader_root(variant, env)


def venv_dir(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(_env_root(variant, env), ".venv")


def venv_python(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(venv_dir(variant, env), "bin", "python")


def launcher_dir(variant: str, env: str) -> str:
    """The base launcher sits in the variant's folder, under base/, and a loader's in the loader's folder."""
    root = os.path.join(env_dir(variant), BASE_ENV) if env == BASE_ENV else loader_root(variant, env)
    return os.path.join(root, "bin")


def launcher_dirs(variant: str) -> list[str]:
    """Every environment's launcher directory on disk, for the engine's PATH."""
    loaders = glob.glob(os.path.join(glob.escape(os.path.join(extra_loaders_dir(), variant)), "*", "bin"))
    return sorted({d for d in (launcher_dir(variant, BASE_ENV), *loaders) if os.path.isdir(d)})


def env_file() -> str:
    """Where `mship bootstrap` records the variant it built."""
    return os.path.join(home(), "env")


def pins_copy(variant: str, env: str = BASE_ENV) -> str:
    """Copy of the pins that built this environment; written only after a
    successful sync."""
    return os.path.join(_env_root(variant, env), "pins.txt")


def pins_staging(variant: str, env: str = BASE_ENV) -> str:
    return os.path.join(_env_root(variant, env), "pins.txt.partial")


def site_packages(variant: str, env: str = BASE_ENV) -> str:
    """Static: the engine environments are pinned to one CPython minor."""
    return os.path.join(venv_dir(variant, env), "lib", "python3.12", "site-packages")


def cuda_libs(variant: str) -> str:
    """libcudart, libcublas and libnvrtc from the base environment's nvidia wheels, which the llama.cpp and
    stable-diffusion.cpp CUDA builds load, and torch in a loader environment, whose RPATH looks for them in its own."""
    return os.path.join(site_packages(variant), "nvidia", "cu13", "lib")


def builds_dir(variant: str) -> str:
    """Per-variant: a ggml backend mutates the extracted tree and the wrapper bakes
    in a venv-specific library path."""
    return os.path.join(home(), "builds", variant)
