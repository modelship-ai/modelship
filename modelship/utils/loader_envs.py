"""The loaders that run in their own Python environment, named after them, and the `mship-python-<env>` launchers
that start a process in one. The bootstrapper writes the launchers (`make launchers` from source); a node serves a
loader when its launcher is on PATH.

Must stay ray-free at import time: modelship/launcher.py imports it before resolve_ray_auth_env runs.
"""

from __future__ import annotations

import os
import shutil

OPTIONAL_LOADERS = frozenset({"vllm", "diffusers"})
# The env every node has: the engine and the other loaders.
BASE_ENV = "base"
# Each launcher sets it to its env's name.
ENV_VAR = "MSHIP_ENV"


def launcher_name(env: str) -> str:
    return f"mship-python-{env}"


def installed_loaders() -> tuple[str, ...]:
    """The optional loaders whose launcher is on PATH."""
    return tuple(loader for loader in sorted(OPTIONAL_LOADERS) if shutil.which(launcher_name(loader)))


def current_env() -> str:
    """The env this process runs in."""
    return os.environ.get(ENV_VAR) or BASE_ENV
