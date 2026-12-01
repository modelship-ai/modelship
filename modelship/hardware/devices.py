"""llama.cpp's `--device` flags for a deploy's GPU reservation."""

from __future__ import annotations

import math

from modelship.utils.variant import current_variant

# The dlopen'd backends: naming one fails the launch when it didn't load. Metal is linked in.
_DEVICE_PREFIXES = {"cuda": "CUDA", "vulkan": "Vulkan"}


def device_args(num_gpus: float) -> list[str]:
    if num_gpus <= 0:
        return ["--device", "none"]
    if prefix := _DEVICE_PREFIXES.get(current_variant()):
        return ["--device", ",".join(f"{prefix}{i}" for i in range(math.ceil(num_gpus)))]
    return []
