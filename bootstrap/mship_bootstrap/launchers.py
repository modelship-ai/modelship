"""The `mship-python-<env>` launchers: each starts a process in one environment, and the engine finds them on PATH.

Standard library only: `make launchers` and the dev image run this file as a script, to write the launchers of the
environment the running interpreter belongs to.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shlex
import sys

BASE_ENV = "base"
# The loaders with an environment of their own, each named after its package.
OPTIONAL_LOADERS = ("vllm", "diffusers")


def launcher_name(env: str) -> str:
    return f"mship-python-{env}"


def write(bin_dir: str, env: str, python: str, library_dirs: tuple[str, ...] = ()) -> str:
    """Writes *env*'s launcher into *bin_dir*, starting *python* with its own directory first on PATH and
    *library_dirs* first on LD_LIBRARY_PATH, ahead of the caller's. Leaves an identical launcher alone, so a run that
    changes nothing writes nothing."""
    path = os.path.join(bin_dir, launcher_name(env))
    content = (
        f'#!/bin/sh\nexport MSHIP_ENV={shlex.quote(env)}\nexport PATH={shlex.quote(os.path.dirname(python))}:"$PATH"\n'
    )
    if library_dirs:
        dirs = shlex.quote(":".join(library_dirs))
        content += f'export LD_LIBRARY_PATH={dirs}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"\n'
    content += f'exec {shlex.quote(python)} "$@"\n'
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


def main() -> None:
    bin_dir = os.path.dirname(sys.executable)
    print(write(bin_dir, BASE_ENV, sys.executable))
    for loader in OPTIONAL_LOADERS:
        if importlib.util.find_spec(loader):
            print(write(bin_dir, loader, sys.executable))
        else:
            # A resync without the loader leaves its launcher behind, and the node would still be labelled with it.
            remove(bin_dir, loader)


if __name__ == "__main__":
    main()
