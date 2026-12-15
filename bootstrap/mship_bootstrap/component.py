"""What `mship bootstrap` installs beside the environments for a variant that serves models: llama.cpp,
stable-diffusion.cpp, espeak-ng and the TFLite library. `cli` provisions each one and gives the engine the
variables that point at it; `engine.print_info` reports each one's `Status`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from .variants import Variant


class State(Enum):
    PRESENT = "present"
    # Not under builds/ yet: `mship bootstrap` provisions it.
    MISSING = "missing"
    # There, but this user can't run it.
    UNUSABLE = "unusable"
    # The platform runs without it: TFLite off macOS, where the package's own library loads.
    NOT_NEEDED = "not needed"
    # Nothing is published for this platform.
    UNAVAILABLE = "no build for this platform"


@dataclass(frozen=True)
class Status:
    """Whether a component can be used by this user. `release` names the pinned build (or what set it), `path` is
    what the engine is pointed at, and `warning` is the sentence a command that needs the component prints when it
    can't be used."""

    state: State
    release: str = ""
    path: str = ""
    warning: str = ""


class Component(NamedTuple):
    name: str
    # Downloads the component when it isn't there yet; raises ProvisionError. What it returns is for its tests.
    provision: Callable[[Variant], object]
    # The variables the engine finds the component by, read without writing: a command other than `bootstrap` may
    # run as a user that can't write the builds. Empty, with a warning, when it isn't there.
    engine_env: Callable[[Variant], dict[str, str]]
    # What `engine_env` is built on, without the warning and without writing: `mship info` reports it.
    status: Callable[[Variant], Status]
