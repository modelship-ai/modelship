"""An engine server provisioned from pinned archives of modelship's own engine-builds release and run through a wrapper
script that puts its libraries on the loader path: llama.cpp's `llama-server` and `llama-fit-params`, and
stable-diffusion.cpp's `sd-server`.

Must run *after* the engine environment exists: on a variant with `cuda_runtime`, the wrapper also puts the base
environment's `nvidia/cu13/lib` on the loader path, where the CUDA build finds libcudart and libcublas; without it
ggml skips the backend without a word.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

from . import paths
from .builds import remove_other_releases
from .component import Component, State, Status
from .errors import ProvisionError
from .fetch import fetch_and_extract_archive
from .launchers import ensure_executable, write_script
from .variants import Variant


class Archive(NamedTuple):
    url: str
    sha256: str


class Backend(NamedTuple):
    """A library another archive adds beside the server's files: the ggml backend llama.cpp dlopens."""

    archive: Archive
    name: str


class Build(NamedTuple):
    """What a variant runs on this platform. `lib_env` is the loader-path variable the wrapper exports."""

    archive: Archive
    lib_env: str
    backend: Backend | None = None


@dataclass(frozen=True)
class ArchiveServer:
    # How messages name the pinned build, e.g. `llama.cpp b12981`.
    title: str
    # The loader that runs the server, which a warning names.
    loader: str
    # The build lives in builds/<variant>/<folder>/<release>.
    folder: str
    release: str
    # The executables of the build the wrapper runs.
    programs: tuple[str, ...]
    wrapper: str
    # The variable the engine finds the wrapper by; set by the operator, it replaces the build.
    env_var: str
    build: Callable[[Variant], Build | None]
    # Set when the build has several programs: the wrapper's first argument, after this prefix, names the one to run.
    program_prefix: str = ""

    def component(self, name: str) -> Component:
        return Component(name, self.provision, self.engine_env, self.status)

    def provision(self, variant: Variant) -> str:
        """Downloads the build when it isn't there yet and writes its wrapper. Returns the wrapper's path."""
        if explicit := os.environ.get(self.env_var):
            return explicit
        build = self.build(variant)
        if build is None:
            raise ProvisionError(
                f"error: there is no {self.title} build for --{variant.name} on "
                f"{platform.system()}/{platform.machine()}."
            )
        try:
            return self._install(variant, build)
        except Exception as e:
            raise ProvisionError(f"error: {self.title} provisioning failed: {e}") from e

    def engine_env(self, variant: Variant) -> dict[str, str]:
        wrapper = self.locate(variant)
        return {self.env_var: wrapper} if wrapper else {}

    def locate(self, variant: Variant) -> str | None:
        """The wrapper, never downloading or writing: a command other than `bootstrap` may run as a user that doesn't
        own the build. None, with a warning, when it can't be run."""
        status = self.status(variant)
        if status.warning:
            print(f"warning: {status.warning}", file=sys.stderr)
        return status.path if status.state is State.PRESENT else None

    def status(self, variant: Variant) -> Status:
        """Whether the wrapper can be run by this user, without downloading, writing or printing."""
        if explicit := os.environ.get(self.env_var):
            return Status(State.PRESENT, f"set by {self.env_var}", explicit)
        build = self.build(variant)
        if build is None:
            return Status(State.UNAVAILABLE)
        release_dir = self._release_dir(variant)
        wrapper = os.path.join(release_dir, self.wrapper)
        if not (self._built(release_dir, build) and os.path.isfile(wrapper)):
            warning = (
                f"no {self.title} build under {release_dir}; the {self.loader} loader will not work. "
                f"Run: mship bootstrap --{variant.name}"
            )
            return Status(State.MISSING, self.release, warning=warning)
        for path in (wrapper, *self._program_paths(release_dir)):
            if not os.access(path, os.X_OK):
                warning = f"{path} is not executable by this user; the {self.loader} loader will not work."
                return Status(State.UNUSABLE, self.release, path, warning)
        return Status(State.PRESENT, self.release, wrapper)

    def _install(self, variant: Variant, build: Build) -> str:
        release_dir = self._release_dir(variant)
        extract_dir = os.path.join(release_dir, "extracted")
        if variant.cuda_runtime and not os.path.isdir(cuda_libs := paths.cuda_libs(variant.name)):
            raise ProvisionError(
                f"{cuda_libs} is missing; the {self.title} CUDA build loads libcudart and libcublas from there"
            )
        if not self._built(release_dir, build):
            if os.path.isdir(extract_dir):
                shutil.rmtree(extract_dir, ignore_errors=True)
            print(f"mship: fetching {self.title}", flush=True)
            archive = build.archive
            fetch_and_extract_archive(
                archive.url, archive.sha256, os.path.join(release_dir, "archive.tar.gz"), extract_dir, flatten=True
            )
            if build.backend is not None:
                _add_backend(build.backend, variant, release_dir, extract_dir)

        # Also repairs an existing build.
        for path in self._program_paths(release_dir):
            ensure_executable(path)
        wrapper = os.path.join(release_dir, self.wrapper)
        write_script(wrapper, self._wrapper_script(variant, build, extract_dir))
        remove_other_releases(release_dir)
        return wrapper

    def _release_dir(self, variant: Variant) -> str:
        return os.path.join(paths.builds_dir(variant.name), self.folder, self.release)

    def _program_paths(self, release_dir: str) -> list[str]:
        return [os.path.join(release_dir, "extracted", program) for program in self.programs]

    def _built(self, release_dir: str, build: Build) -> bool:
        extract_dir = os.path.join(release_dir, "extracted")
        return all(os.path.isfile(path) for path in self._program_paths(release_dir)) and (
            build.backend is None or os.path.isfile(os.path.join(extract_dir, build.backend.name))
        )

    def _wrapper_script(self, variant: Variant, build: Build, extract_dir: str) -> str:
        """Bakes in the environment's library path."""
        lib_dirs = [extract_dir, paths.cuda_libs(variant.name)] if variant.cuda_runtime else [extract_dir]
        lib_env = build.lib_env
        export = f'#!/bin/sh\nexport {lib_env}="{":".join(lib_dirs)}${{{lib_env}:+:${lib_env}}}"\n'
        if self.program_prefix:
            return f'{export}program="$1"\nshift\nexec "{extract_dir}/{self.program_prefix}$program" "$@"\n'
        return f'{export}exec "{extract_dir}/{self.programs[0]}" "$@"\n'


def _add_backend(backend: Backend, variant: Variant, release_dir: str, extract_dir: str) -> None:
    """fetch_and_extract_archive swaps whole directories, so the backend is extracted beside the server's files and
    moved in."""
    backend_dir = os.path.join(release_dir, variant.name)
    shutil.rmtree(backend_dir, ignore_errors=True)
    fetch_and_extract_archive(
        backend.archive.url,
        backend.archive.sha256,
        os.path.join(release_dir, f"{variant.name}.tar.gz"),
        backend_dir,
        flatten=True,
    )
    os.replace(os.path.join(backend_dir, backend.name), os.path.join(extract_dir, backend.name))
    shutil.rmtree(backend_dir, ignore_errors=True)
