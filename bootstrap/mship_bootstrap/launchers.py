"""The `mship-python-<env>` launchers: each starts a process in one environment, and the engine finds them on PATH.

Standard library only: `make launchers` runs this file as a script, to write a source checkout's launchers.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import sys

BASE_ENV = "base"
# The loaders with an environment of their own, each named after its package.
OPTIONAL_LOADERS = ("vllm", "diffusers")


def launcher_name(env: str) -> str:
    return f"mship-python-{env}"


def write(bin_dir: str, env: str, python: str) -> str:
    """Writes *env*'s launcher into *bin_dir*, starting *python* with its own directory first on PATH. Leaves an
    identical launcher alone, so a run that changes nothing writes nothing."""
    path = os.path.join(bin_dir, launcher_name(env))
    content = (
        f'#!/bin/sh\nexport MSHIP_ENV={shlex.quote(env)}\nexport PATH={shlex.quote(os.path.dirname(python))}:"$PATH"\n'
        f'exec {shlex.quote(python)} "$@"\n'
    )
    return write_script(path, content)


def ensure_executable(path: str) -> None:
    """Sets *path* to 0755 unless it already is: a user other than the owner can't chmod it even to its own mode."""
    if os.stat(path).st_mode & 0o7777 != 0o755:
        os.chmod(path, 0o755)


def write_script(path: str, content: str) -> str:
    """Writes an executable script atomically, leaving an identical one alone: a bootstrap that finds everything
    built writes nothing, so a container running as another user than the image's can run it."""
    with contextlib.suppress(OSError), open(path) as f:
        if f.read() == content and os.access(path, os.X_OK):
            return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    staged = f"{path}.partial"
    with open(staged, "w") as f:
        f.write(content)
    os.chmod(staged, 0o755)
    os.replace(staged, path)
    return path


def remove(bin_dir: str, env: str) -> None:
    """Deletes *env*'s launcher from *bin_dir*, when there is one."""
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(bin_dir, launcher_name(env)))


def loader_venv(base_venv: str, loader: str) -> str:
    """A source checkout's venv for *loader*, beside its base venv: `.venv-vllm` for `.venv`."""
    return f"{base_venv}-{loader}"


def main() -> None:
    """Writes the launchers of the venv running this, and of the loader venvs beside it, into its bin/."""
    bin_dir = os.path.dirname(sys.executable)
    print(write(bin_dir, BASE_ENV, sys.executable))
    for loader in OPTIONAL_LOADERS:
        python = os.path.join(loader_venv(os.path.dirname(bin_dir), loader), "bin", "python")
        if os.path.isfile(python):
            print(write(bin_dir, loader, python))
        else:
            # The launcher of a venv that is gone would still label the node with the loader.
            remove(bin_dir, loader)


if __name__ == "__main__":
    main()
