"""The `mship-python-<env>` launchers: each starts a process in one environment, and the engine finds them on PATH.

Standard library only: `make launchers` and the dev image run this file as a script, to write the launchers of the
environment the running interpreter belongs to.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import sys

BASE_ENV = "base"
# The loaders with an environment of their own, each named after its package.
OPTIONAL_LOADERS = ("vllm", "diffusers")


def launcher_name(env: str) -> str:
    return f"mship-python-{env}"


def write(bin_dir: str, env: str, python: str) -> str:
    """Writes *env*'s launcher into *bin_dir*, starting *python* with its own directory first on PATH."""
    os.makedirs(bin_dir, exist_ok=True)
    path = os.path.join(bin_dir, launcher_name(env))
    staged = f"{path}.partial"
    with open(staged, "w") as f:
        f.write(
            "#!/bin/sh\n"
            f"export MSHIP_ENV={shlex.quote(env)}\n"
            f'export PATH={shlex.quote(os.path.dirname(python))}:"$PATH"\n'
            f'exec {shlex.quote(python)} "$@"\n'
        )
    os.chmod(staged, 0o755)
    os.replace(staged, path)
    return path


def main() -> None:
    bin_dir = os.path.dirname(sys.executable)
    installed = [loader for loader in OPTIONAL_LOADERS if importlib.util.find_spec(loader)]
    for env in (BASE_ENV, *installed):
        print(write(bin_dir, env, sys.executable))


if __name__ == "__main__":
    main()
