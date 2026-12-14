"""What `mship bootstrap` installs beside the environments for a variant that serves models: llama.cpp,
stable-diffusion.cpp, espeak-ng and the TFLite library. `cli` provisions each one and gives the engine the
variables that point at it."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from .variants import Variant


class Component(NamedTuple):
    name: str
    # Downloads the component when it isn't there yet; raises ProvisionError. What it returns is for its tests.
    provision: Callable[[Variant], object]
    # The variables the engine finds the component by, read without writing: a command other than `bootstrap` may
    # run as a user that can't write the builds. Empty, with a warning, when it isn't there.
    engine_env: Callable[[Variant], dict[str, str]]
