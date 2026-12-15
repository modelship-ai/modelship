"""Variant definitions and resolution. Chosen at runtime, not at install time;
no default and no auto-detection."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import NamedTuple

from . import paths
from .errors import BootstrapError
from .launchers import BASE_ENV

_PYPI_INDEX = "https://pypi.org/simple"
_PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
_PYTORCH_CU132_INDEX = "https://download.pytorch.org/whl/cu132"
# Embeds the vLLM version; bump alongside the `vllm` pin in the engine's pyproject.
_VLLM_CPU_INDEX = "https://wheels.vllm.ai/0.35.0/cpu"


def _index_args(*accelerator_indexes: str) -> tuple[str, ...]:
    """PyPI outranks the accelerator indexes, which also serve triton and torchcodec
    at the locked versions but as different artifacts — the lock's hashes are PyPI's,
    so a wrong-index pick fails `uv pip sync` outright. `unsafe-first-match`
    (not `first-index`) so a package PyPI carries at another version still falls
    through; the pinned hashes are what make it safe."""
    indexes = (_PYPI_INDEX, *accelerator_indexes)
    return (*(arg for index in indexes for arg in ("--index", index)), "--index-strategy", "unsafe-first-match")


class Env(NamedTuple):
    """One environment of a variant: `base`, or a loader's, named after it."""

    name: str
    extras: tuple[str, ...]


class Variant(NamedTuple):
    name: str
    # The base environment's extras.
    extras: tuple[str, ...]
    index_args: tuple[str, ...]
    # None means runs anywhere.
    requires_accelerator: str | None
    serves_models: bool
    summary: str
    # Loaders that run in an environment of their own, each reached through a launcher, mapped to the extra that
    # environment adds to the base extras.
    optional_loaders: Mapping[str, str] = MappingProxyType({})
    # The base environment carries CUDA's runtime libraries (paths.cuda_libs): the native builds and the loader
    # environments load them from there, never from the host's CUDA.
    cuda_runtime: bool = False

    def envs(self, loaders: Iterable[str] | None = None) -> tuple[Env, ...]:
        """The base environment, then the environment of each of *loaders* (every optional loader when None), in
        the variant's order."""
        wanted = self.optional_loaders if loaders is None else set(loaders)
        return (self.base_env(), *(self.loader_env(name) for name in self.optional_loaders if name in wanted))

    def base_env(self) -> Env:
        return Env(BASE_ENV, self.extras)

    def loader_env(self, loader: str) -> Env:
        return Env(loader, (*self.extras, self.optional_loaders[loader]))

    def parse_extra_loaders(self, value: str, source: str) -> tuple[str, ...]:
        """The loaders a comma-separated *value* names, `all` naming every one this variant offers. *source* is how
        an error names where *value* came from."""
        names = [name.strip() for name in value.split(",") if name.strip()]
        if unknown := [name for name in names if name != "all" and name not in self.optional_loaders]:
            offered = ", ".join(self.optional_loaders) or "none"
            raise VariantError(
                f"error: {source} names {', '.join(unknown)}, which --{self.name} doesn't offer; it offers: {offered}"
            )
        if "all" in names:
            return tuple(self.optional_loaders)
        return tuple(name for name in self.optional_loaders if name in names)


VARIANTS: dict[str, Variant] = {
    "cuda": Variant(
        name="cuda",
        extras=("cuda",),
        index_args=_index_args(_PYTORCH_CU132_INDEX),
        requires_accelerator="cuda",
        serves_models=True,
        summary="NVIDIA GPU node (vLLM, Diffusers, llama.cpp GPU offload)",
        optional_loaders=MappingProxyType({"vllm": "vllm", "diffusers": "diffusers"}),
        cuda_runtime=True,
    ),
    "cpu": Variant(
        name="cpu",
        extras=("cpu",),
        index_args=_index_args(_PYTORCH_CPU_INDEX, _VLLM_CPU_INDEX),
        requires_accelerator=None,
        serves_models=True,
        summary="CPU node (vLLM CPU, llama.cpp, whisper.cpp, sherpa-onnx, SD)",
        optional_loaders=MappingProxyType({"vllm": "vllm-cpu"}),
    ),
    # cpu's engine environment; only the llama.cpp build differs.
    "vulkan": Variant(
        name="vulkan",
        extras=("cpu",),
        index_args=_index_args(_PYTORCH_CPU_INDEX, _VLLM_CPU_INDEX),
        requires_accelerator="vulkan",
        serves_models=True,
        summary="Vulkan GPU node (everything --cpu runs, plus llama.cpp GPU offload)",
        optional_loaders=MappingProxyType({"vllm": "vllm-cpu"}),
    ),
    "metal": Variant(
        name="metal",
        extras=("metal",),
        index_args=(),
        requires_accelerator="metal",
        serves_models=True,
        summary="Apple Silicon (Metal offload)",
    ),
    "thin": Variant(
        name="thin",
        extras=("thin",),
        index_args=(),
        serves_models=False,
        requires_accelerator=None,
        summary="coordinator/head only — joins capacity from other nodes",
    ),
}

VARIANT_ORDER = ("cuda", "cpu", "vulkan", "metal", "thin")

NO_VARIANT_ERROR = (
    "error: no variant selected\n\n"
    + "".join(f"  mship bootstrap --{n:<8} {VARIANTS[n].summary}\n" for n in VARIANT_ORDER)
    + (
        "\nBootstrapping provisions a pinned Python 3.12.15 environment for the variant\n"
        "(several GB for --cuda). `mship deploy` then needs no variant flag.\n"
    )
)

_RECORDED_HEADER = "# Written by mship bootstrap — do not edit; run 'mship bootstrap --<variant>' instead.\n"


class VariantError(BootstrapError):
    pass


def split_variant_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    """Pull the variant flag out of argv, leaving everything else for the engine."""
    found: list[str] = []
    rest: list[str] = []
    for arg in argv:
        name = arg[2:] if arg.startswith("--") else None
        if name in VARIANTS:
            found.append(name)
        else:
            rest.append(arg)
    if len(found) > 1:
        raise VariantError(f"error: pick one variant, got {', '.join('--' + f for f in sorted(set(found)))}")
    return (found[0] if found else None), rest


def read_recorded(path: str) -> str | None:
    """MSHIP_VARIANT out of an env file, or None if there is none to read. No other
    key is consumed and the file never reaches os.environ."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == "MSHIP_VARIANT":
            return value.strip().strip("'\"").strip() or None
    return None


def write_recorded(path: str, name: str) -> None:
    """Last bootstrap wins. Read-only so an editor warns first. Left alone when it already names *name*."""
    if read_recorded(path) == name:
        return
    tmp = f"{path}.partial"
    with open(tmp, "w") as f:
        f.write(f"{_RECORDED_HEADER}MSHIP_VARIANT={name}\n")
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)


def resolve(flag: str | None, env: dict[str, str] | None = None, recorded: str | None = None) -> Variant:
    """Flag wins over MSHIP_VARIANT; disagreement between those two is an error.
    `recorded` is only a default, so either overrides it silently."""
    env = os.environ if env is None else env
    from_env = (env.get("MSHIP_VARIANT") or "").strip() or None
    recorded = (recorded or "").strip() or None

    if from_env is not None and from_env not in VARIANTS:
        raise VariantError(
            f"error: MSHIP_VARIANT={from_env!r} is not a variant; expected one of {', '.join(VARIANT_ORDER)}"
        )
    if flag is not None and from_env is not None and flag != from_env:
        raise VariantError(f"error: --{flag} conflicts with MSHIP_VARIANT={from_env}")

    chosen = flag or from_env
    if chosen is None and recorded is not None:
        if recorded not in VARIANTS:
            raise VariantError(
                f"error: MSHIP_VARIANT={recorded!r} in {paths.env_file()} is not a variant; "
                f"expected one of {', '.join(VARIANT_ORDER)}"
            )
        chosen = recorded
    if chosen is None:
        raise VariantError(NO_VARIANT_ERROR)
    return VARIANTS[chosen]


def engine_requirement(env: Env, version: str) -> str:
    return f"mship-engine[{','.join(env.extras)}]=={version}"
