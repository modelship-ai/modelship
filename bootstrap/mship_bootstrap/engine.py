"""Provisioning the engine environments: a variant's base environment and one per optional loader, no version in
the path. uv hardlinks a package shared by two of them from its cache, when the cache is on the same filesystem.

`uv pip sync` is declarative, so upgrades converge in place and a partial
environment repairs itself. An environment on another Python is recreated first.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib import resources

from . import gates, launchers, paths
from .variants import VARIANTS, Env, Variant, engine_requirement, read_recorded

PYTHON_VERSION = "3.12.15"


class EngineError(RuntimeError):
    pass


def read_pins(variant: Variant, env: Env) -> str:
    try:
        return resources.files(f"{__package__}.pins").joinpath(variant.name).joinpath(f"{env.name}.txt").read_text()
    except (FileNotFoundError, ModuleNotFoundError) as e:
        raise EngineError(f"error: no pins file shipped for the {variant.name} {env.name} environment") from e


def provision(variant: Variant, uv: str, version: str) -> str:
    """Returns the base interpreter to exec. Safe to call on every invocation."""
    os.makedirs(paths.env_dir(variant.name), exist_ok=True)
    for env in variant.envs():
        _provision_env(variant, env, uv, version)
    return paths.venv_python(variant.name)


def _provision_env(variant: Variant, env: Env, uv: str, version: str) -> None:
    venv = paths.venv_dir(variant.name, env.name)
    python = paths.venv_python(variant.name, env.name)
    os.makedirs(os.path.dirname(venv), exist_ok=True)

    requirements = _write_requirements(variant, env, version)

    if not os.path.isfile(python) or _venv_python_version(venv) != PYTHON_VERSION:
        # --clear: an environment on another Python can't take the engine, whose wheel requires this one.
        _run(
            [uv, "venv", "--clear", "--python", PYTHON_VERSION, venv], f"create the {_label(variant, env)} environment"
        )

    _run(
        [uv, "pip", "sync", "--python", venv, *variant.index_args, requirements],
        f"install the {_label(variant, env)} environment",
    )
    launchers.write(paths.launcher_dir(variant.name, env.name), env.name, python)
    # Only now — a failed sync must not leave the stamp is_current reads.
    os.replace(requirements, paths.pins_copy(variant.name, env.name))


def _label(variant: Variant, env: Env) -> str:
    """How messages name *env*: `cuda` for the base environment, `cuda vllm` for a loader's."""
    return variant.name if env.name == launchers.BASE_ENV else f"{variant.name} {env.name}"


def _venv_python_version(venv: str) -> str | None:
    """The Python version `uv venv` recorded in *venv*'s pyvenv.cfg; None when it has none."""
    try:
        with open(os.path.join(venv, "pyvenv.cfg")) as f:
            for line in f:
                key, _, value = line.partition("=")
                if key.strip() == "version_info":
                    return value.strip()
    except OSError:
        pass
    return None


def is_current(variant: Variant, version: str) -> bool:
    """Whether every environment of *variant* was built by this mship. A pins.txt's last line is the engine
    requirement, carrying both the extras and the version."""
    return _stale_env(variant, version) is None


def _stale_env(variant: Variant, version: str) -> Env | None:
    for env in variant.envs():
        if not os.path.isfile(paths.venv_python(variant.name, env.name)):
            return env
        if _recorded_engine_requirement(variant, env) != engine_requirement(env, version):
            return env
    return None


def _recorded_engine_requirement(variant: Variant, env: Env) -> str | None:
    try:
        with open(paths.pins_copy(variant.name, env.name)) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    return lines[-1].strip() if lines else None


def describe_staleness(variant: Variant, version: str) -> str:
    """Why `is_current` said no, and how to fix it."""
    fix = f"\n\nRun: mship bootstrap --{variant.name}"
    if not os.path.isfile(paths.venv_python(variant.name)):
        others = [n for n in provisioned_variants() if n != variant.name]
        also = f"\nProvisioned: {', '.join(others)}" if others else ""
        return f"error: the {variant.name} environment has not been bootstrapped.{also}{fix}"
    env = _stale_env(variant, version) or variant.envs()[0]
    if not os.path.isfile(paths.venv_python(variant.name, env.name)):
        return f"error: the {_label(variant, env)} environment is missing.{fix}"
    recorded = _recorded_engine_requirement(variant, env) or ""
    built_for = recorded.partition("==")[2] or "an unknown version"
    return f"error: the {_label(variant, env)} environment was built for mship {built_for}, but this is {version}.{fix}"


def _write_requirements(variant: Variant, env: Env, version: str) -> str:
    """The shipped pins plus the engine line, which `uv export --no-emit-project`
    omits. Staged: promoted to pins.txt once the sync succeeds."""
    body = read_pins(variant, env)
    target = paths.pins_staging(variant.name, env.name)
    with open(target, "w") as f:
        f.write(body)
        if not body.endswith("\n"):
            f.write("\n")
        f.write(f"{engine_requirement(env, version)}\n")
    return target


def _run(cmd: list[str], what: str) -> None:
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as e:
        raise EngineError(f"error: {cmd[0]} not found") from e
    except subprocess.CalledProcessError as e:
        raise EngineError(f"error: failed to {what} (uv exited {e.returncode})") from e


def provisioned_variants() -> list[str]:
    """Variants with a usable interpreter on disk. Cheap — no tree walk."""
    root = os.path.join(paths.home(), "envs")
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(n for n in names if n in VARIANTS and os.path.isfile(paths.venv_python(n)))


def describe_envs() -> list[tuple[str, str]]:
    """(variant, human-readable size) for every provisioned variant, all its environments together. Sizing
    walks the whole tree, so this stays confined to `mship info`."""
    return [(name, _human_size(_tree_size(paths.env_dir(name)))) for name in provisioned_variants()]


def _tree_size(path: str) -> int:
    """Bytes on disk under *path*; a file hardlinked into several environments counts once."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return total


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


def print_info(version: str) -> None:
    print(f"mship (bootstrapper): {version}")
    print(f"python:               {sys.version.split()[0]} ({sys.executable})")
    print(f"MSHIP_HOME:           {paths.home()}")
    print(f"uv:                   {shutil.which('uv') or os.path.join(paths.bin_dir(), 'uv')}")
    print(f"variant:              {read_recorded(paths.env_file()) or 'none recorded'}")
    envs = describe_envs()
    if not envs:
        print("environments:         none provisioned")
        return
    print("environments:")
    for name, size in envs:
        variant = VARIANTS[name]
        stale = "" if is_current(variant, version) else "  (stale — re-run bootstrap)"
        names = ", ".join(env.name for env in variant.envs())
        print(f"  {name:<6} {size:>8}  {paths.env_dir(name)} ({names}){stale}")
    if any(name == "cuda" for name, _ in envs):
        print(f"cuda toolkit:         {'ok' if gates.find_nvcc() else 'missing nvcc'}")
