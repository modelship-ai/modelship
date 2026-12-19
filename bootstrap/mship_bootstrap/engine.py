"""Provisioning the engine environments: a variant's base environment and one per optional loader, no version in
the path. uv hardlinks a package shared by two of them from its cache, when the cache is on the same filesystem.

`uv pip sync` is declarative, so upgrades converge in place and a partial
environment repairs itself. An environment on another Python is recreated first.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from importlib import resources

from . import gates, launchers, paths
from .component import Component, State
from .errors import BootstrapError
from .requirements import BASE_PTH, base_pth, loader_requirements
from .variants import VARIANTS, Env, Variant, engine_requirement, read_recorded

PYTHON_VERSION = "3.12.15"


class EngineError(BootstrapError):
    pass


def read_pins(variant: Variant, env: Env) -> str:
    try:
        return resources.files(f"{__package__}.pins").joinpath(variant.name).joinpath(f"{env.name}.txt").read_text()
    except (FileNotFoundError, ModuleNotFoundError) as e:
        raise EngineError(f"error: no pins file shipped for the {variant.name} {env.name} environment") from e


def provision(variant: Variant, uv: str, version: str, loaders: Iterable[str] = ()) -> str:
    """Builds the base environment and the environment of each of *loaders* and of every loader already installed;
    never removes one. Returns the base interpreter. An environment already built from the same pins is left
    untouched, so a run that changes nothing writes nothing."""
    for env in variant.envs({*loaders, *installed_loaders(variant)}):
        _provision_env(variant, env, uv, version)
    return paths.venv_python(variant.name)


def installed_loaders(variant: Variant) -> tuple[str, ...]:
    """The variant's optional loaders whose environment folder exists, built or left half-built by a failed run."""
    return tuple(
        loader for loader in variant.optional_loaders if os.path.isdir(paths.loader_root(variant.name, loader))
    )


def _provision_env(variant: Variant, env: Env, uv: str, version: str) -> None:
    venv = paths.venv_dir(variant.name, env.name)
    python = paths.venv_python(variant.name, env.name)
    pins = _requirements(variant, env)
    # The stamp is_current reads: the pins plus the engine requirement, carrying the extras and the version.
    stamp = f"{pins}{engine_requirement(env, version)}\n"
    pth = None if env.name == launchers.BASE_ENV else base_pth(paths.site_packages(variant.name))

    if not _built(variant, env, stamp, pth):
        os.makedirs(os.path.dirname(venv), exist_ok=True)
        if not os.path.isfile(python) or _venv_python_version(venv) != PYTHON_VERSION:
            # --clear: an environment on another Python can't take the engine, whose wheel requires this one.
            _run(
                [uv, "venv", "--clear", "--python", PYTHON_VERSION, venv],
                f"create the {_label(variant, env)} environment",
            )
        # The engine lives in the base environment only; a loader environment imports it from there.
        requirements = _stage(paths.pins_staging(variant.name, env.name), stamp if pth is None else pins)
        _run(
            [uv, "pip", "sync", "--python", venv, *variant.index_args, requirements],
            f"install the {_label(variant, env)} environment",
        )
        if pth is not None:
            target = _pth_path(variant, env)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(_stage(f"{target}.partial", pth), target)
        # Only now — a failed sync must not leave the stamp is_current reads.
        os.replace(
            _stage(f"{paths.pins_copy(variant.name, env.name)}.new", stamp), paths.pins_copy(variant.name, env.name)
        )
        with contextlib.suppress(FileNotFoundError):
            os.remove(requirements)

    launchers.write(paths.launcher_dir(variant.name, env.name), env.name, python, _library_dirs(variant, env))


def _requirements(variant: Variant, env: Env) -> str:
    """What *env* installs besides the engine: the shipped pins, less the base environment's for a loader's."""
    pins = read_pins(variant, env)
    if env.name != launchers.BASE_ENV:
        pins = loader_requirements(read_pins(variant, variant.base_env()), pins)
    return pins if pins.endswith("\n") or not pins else f"{pins}\n"


def _built(variant: Variant, env: Env, stamp: str, pth: str | None) -> bool:
    """Whether *env* was built from exactly *stamp*, on this Python, and reads the base environment through *pth*."""
    venv = paths.venv_dir(variant.name, env.name)
    if not os.path.isfile(paths.venv_python(variant.name, env.name)) or _venv_python_version(venv) != PYTHON_VERSION:
        return False
    return _read(paths.pins_copy(variant.name, env.name)) == stamp and (
        pth is None or _read(_pth_path(variant, env)) == pth
    )


def _pth_path(variant: Variant, env: Env) -> str:
    return os.path.join(paths.site_packages(variant.name, env.name), BASE_PTH)


def _library_dirs(variant: Variant, env: Env) -> tuple[str, ...]:
    """On cuda, torch in a loader environment finds libcudart, libcublas and libnvrtc by an RPATH into its own
    site-packages, but they sit in the base environment's; without this it would load whatever CUDA the host has."""
    return (paths.cuda_libs(variant.name),) if variant.cuda_runtime and env.name != launchers.BASE_ENV else ()


def _stage(path: str, content: str) -> str:
    with open(path, "w") as f:
        f.write(content)
    return path


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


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
    """Whether the base environment and every installed loader's were built by this mship. A pins.txt's last line
    is the engine requirement, carrying both the extras and the version."""
    return _stale_env(variant, version) is None


def _stale_env(variant: Variant, version: str) -> Env | None:
    for env in variant.envs(installed_loaders(variant)):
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


def stale_problem(variant: Variant, version: str) -> str | None:
    """What keeps the base environment or an installed loader's from being current, e.g. `the cuda vllm environment
    was built for mship 0.13.0, but this is 0.14.0`; None when they all are."""
    env = _stale_env(variant, version)
    if env is None:
        return None
    if not os.path.isfile(paths.venv_python(variant.name, env.name)):
        return f"the {_label(variant, env)} environment is missing"
    recorded = _recorded_engine_requirement(variant, env) or ""
    built_for = recorded.partition("==")[2] or "an unknown version"
    return f"the {_label(variant, env)} environment was built for mship {built_for}, but this is {version}"


def describe_staleness(variant: Variant, version: str) -> str:
    """Why `is_current` said no, and how to fix it."""
    fix = f"\n\nRun: mship bootstrap --{variant.name}"
    if not os.path.isfile(paths.venv_python(variant.name)):
        others = [n for n in provisioned_variants() if n != variant.name]
        also = f"\nProvisioned: {', '.join(others)}" if others else ""
        return f"error: the {variant.name} environment has not been bootstrapped.{also}{fix}"
    return f"error: {stale_problem(variant, version)}.{fix}"


def prune_cache(uv: str) -> None:
    """Runs `uv cache prune`, which frees the wheels uv 0.12 cached: uv 0.14's cache can't reuse them.
    Only the release that moved to uv 0.14 calls it; remove it in the next. A failure only warns."""
    try:
        _run([uv, "cache", "prune"], "prune uv's cache")
    except EngineError as e:
        print(f"warning: {e}", file=sys.stderr)


def _run(cmd: list[str], what: str) -> None:
    """Runs uv from MSHIP_HOME: from inside a project, uv would read its settings, a `required-version` among them,
    which refuses any other uv."""
    os.makedirs(paths.home(), exist_ok=True)
    try:
        subprocess.run(cmd, check=True, cwd=paths.home())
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
    return [(name, _human_size(_tree_size(*_env_trees(VARIANTS[name])))) for name in provisioned_variants()]


def _env_trees(variant: Variant) -> list[str]:
    """The folders holding *variant*'s environments: its own, and each installed loader's outside it."""
    own = paths.env_dir(variant.name)
    loaders = (paths.loader_root(variant.name, loader) for loader in installed_loaders(variant))
    return [own, *(root for root in loaders if os.path.commonpath([own, root]) != own)]


def _tree_size(*trees: str) -> int:
    """Bytes on disk under *trees*; a file hardlinked into several environments counts once."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for tree in trees:
        for root, _dirs, files in os.walk(tree):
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


def describe_component(component: Component, variant: Variant) -> str:
    """One line of `mship info`: the component's name, then its state and what goes with it."""
    status = component.status(variant)
    match status.state:
        case State.PRESENT:
            detail = f"{status.release}  {status.path}"
        case State.MISSING:
            detail = f"— run: mship bootstrap --{variant.name}"
        case State.UNUSABLE:
            detail = f"— {status.warning}"
        case _:
            detail = ""
    return f"{component.name:<20} {status.state.value}  {detail}".rstrip()


def print_info(version: str, components: Iterable[Component] = ()) -> None:
    """The bootstrapper's report. *components* are what each provisioned variant that serves models is checked for."""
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
        loaders = installed_loaders(variant)
        extra = f"; extra loaders: {', '.join(loaders)} in {paths.extra_loaders_dir()}" if loaders else ""
        print(f"  {name:<6} {size:>8}  {paths.env_dir(name)}{extra}")
        if problem := stale_problem(variant, version):
            print(f"    stale: {problem}; run: mship bootstrap --{name}")
        if variant.serves_models:
            for component in components:
                print(f"    {describe_component(component, variant)}")
    if any(VARIANTS[name].requires_accelerator == "cuda" for name, _ in envs):
        print(f"cuda toolkit:         {'ok' if gates.find_nvcc() else 'missing nvcc'}")
