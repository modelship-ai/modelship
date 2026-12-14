"""Entry point. `bootstrap` provisions a variant's environment; everything else
resolves one and execs the engine inside it."""

from __future__ import annotations

import os
import sys

from . import __version__, engine, espeak_ng, gates, llama_cpp, paths, sd_cpp, tflite, uv_binary, variants
from .variants import VariantError, split_variant_flag
from .variants import resolve as resolve_variant

_COMMANDS = ("bootstrap", "start", "join", "deploy", "stop", "info")

_USAGE = """usage: mship {bootstrap,start,join,deploy,stop,info} [--cuda|--cpu|--vulkan|--metal|--thin] [args]

  bootstrap   install the engine environment for a variant (run once);
              --extra-loaders vllm,diffusers (or all) adds those loaders' environments
  start       start a cluster on this machine and serve models; stays running
  join        add this machine to a running cluster as a worker; stays running
  deploy      change the models of the cluster running on this machine, or cancel a deploy (--cancel ID)
  stop        stop every node running on this machine
  info        report bootstrapper state, or the engine's own report with a variant
"""


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in _COMMANDS:
        sys.stderr.write(_USAGE)
        sys.exit(2)

    command, rest = argv[0], argv[1:]
    try:
        flag, rest = split_variant_flag(rest)
    except VariantError as e:
        sys.exit(str(e))

    # Answerable before any variant exists.
    if command == "info" and flag is None and not (os.environ.get("MSHIP_VARIANT") or "").strip():
        engine.print_info(__version__)
        return

    try:
        variant = resolve_variant(flag, recorded=variants.read_recorded(paths.env_file()))
        gates.check_platform(variant)
        if command == "bootstrap":
            _bootstrap(variant, rest)
            return
        if command == "stop":
            if not os.path.isfile(paths.venv_python(variant.name)):
                sys.exit(engine.describe_staleness(variant, __version__))
        else:
            if command in ("start", "join"):
                gates.check_hardware(variant.requires_accelerator)
            if not engine.is_current(variant, __version__):
                sys.exit(engine.describe_staleness(variant, __version__))
    except (
        VariantError,
        gates.GateError,
        uv_binary.UvError,
        engine.EngineError,
        llama_cpp.LlamaCppError,
        sd_cpp.SdCppError,
        espeak_ng.EspeakNgError,
        tflite.TfliteError,
    ) as e:
        sys.exit(str(e))

    python = paths.venv_python(variant.name)
    env = dict(os.environ) if command == "stop" else _engine_env(variant)
    os.execve(python, [python, "-m", "modelship.launcher", command, *rest], env)


def _bootstrap(variant, rest: list[str]) -> None:
    # Nothing here is forwarded to the engine.
    loaders = _extra_loaders(variant, rest)

    # vLLM and Diffusers compile kernels at load; the base environment's loaders need no toolchain.
    if loaders or engine.installed_loaders(variant):
        gates.check_toolchain(variant)

    uv = uv_binary.ensure_uv()
    engine.provision(variant, uv, __version__, loaders)
    if variant.serves_models:
        llama_cpp.provision(variant)
        sd_cpp.provision(variant)
        espeak_ng.provision(variant)
        tflite.provision(variant)
    variants.write_recorded(paths.env_file(), variant.name)

    print(f"\nmship {__version__} bootstrapped for --{variant.name} in {paths.env_dir(variant.name)}")
    print(f"Recorded in {paths.env_file()}; `mship start` now needs no variant flag.")


def _extra_loaders(variant, rest: list[str]) -> tuple[str, ...]:
    """The loaders `--extra-loaders` names, else MSHIP_EXTRA_LOADERS: comma-separated, or `all`."""
    value, source = os.environ.get("MSHIP_EXTRA_LOADERS", ""), "MSHIP_EXTRA_LOADERS"
    args = iter(rest)
    for arg in args:
        if arg == "--extra-loaders":
            value = next(args, None)
            if value is None:
                sys.exit("error: --extra-loaders needs a value: a comma-separated list of loaders, or all")
        elif arg.startswith("--extra-loaders="):
            value = arg.partition("=")[2]
        else:
            sys.exit(f"error: mship bootstrap takes only the variant and --extra-loaders, got {arg}")
        source = "--extra-loaders"
    return variant.parse_extra_loaders(value, source)


def _engine_env(variant) -> dict[str, str]:
    env = dict(os.environ)
    env["MSHIP_VARIANT"] = variant.name
    # The env's own tools (ninja, which flashinfer's JIT runs) come before the system's; then the launchers.
    path = (os.path.dirname(paths.venv_python(variant.name)), *paths.launcher_dirs(variant.name), env.get("PATH"))
    env["PATH"] = os.pathsep.join(p for p in path if p)
    # The engine has no default of its own: its cache dirs and secrets file default under it.
    env["MSHIP_HOME"] = paths.home()
    if variant.requires_accelerator == "cuda":
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    if variant.serves_models and (wrapper := llama_cpp.locate(variant)):
        env["MSHIP_LLAMA_SERVER_BIN"] = wrapper
    if variant.serves_models and (wrapper := sd_cpp.locate(variant)):
        env["MSHIP_SD_SERVER_BIN"] = wrapper
    if espeak := espeak_ng.locate(variant):
        env["MSHIP_ESPEAK_NG_LIB"] = espeak.library
        env["MSHIP_ESPEAK_NG_DATA"] = espeak.data
    if library := tflite.locate(variant):
        env["MSHIP_TFLITE_C_LIB"] = library

    if variant.name == "thin":
        # Same contract as the thin image.
        env.setdefault("MSHIP_NODE_NUM_CPUS", "0")
        env.setdefault("MSHIP_NODE_NUM_GPUS", "0")

    return env
