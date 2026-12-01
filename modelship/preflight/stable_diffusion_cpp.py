from __future__ import annotations

import os
from typing import Any

from modelship.hardware import HardwareProfile
from modelship.hardware.budget import MemoryBudget
from modelship.hardware.limits import sd_max_vram_gib
from modelship.infer.infer_config import ModelshipModelConfig, StableDiffusionCppConfig
from modelship.logging import get_logger

logger = get_logger("preflight.stable_diffusion_cpp")

_GIB = 1024**3

# Below this much *free* system RAM, default to tiled VAE decode. The VAE decode is
# the memory high-water mark for SD/SDXL generation, so tiling it trades a little
# speed for a markedly lower peak — the right default on small NAS-class hosts.
# Measured against free (not total) RAM because the image model deploys after the
# generate model + satellites, so what's left is what matters.
_VAE_TILING_RAM_THRESHOLD_BYTES = 8 * _GIB

# Compute buffers on top of the weights at full speed; below it sd.cpp cuts graphs or tiles the VAE.
_COMPUTE_HEADROOM_GIB = 0.5


class StableDiffusionCppPreflight:
    """CPU: VAE tiling on low-RAM hosts. Fractional `num_gpus`: `--auto-fit off` (weights stay on the GPU) when
    they fit the `--max-vram` the loader derives from the budget. A whole GPU keeps sd.cpp's own fitting."""

    def recommend(self, config: ModelshipModelConfig, hw: HardwareProfile, budget: MemoryBudget) -> dict[str, Any]:
        if config.num_gpus <= 0:
            return self._recommend_cpu(config, hw)
        if config.num_gpus < 1:
            return self._recommend_share(config, budget)
        return {}

    def _recommend_cpu(self, config: ModelshipModelConfig, hw: HardwareProfile) -> dict[str, Any]:
        if hw.ram_bytes <= 0:
            logger.info("preflight '%s': skipping — system RAM not discoverable", config.name)
            return {}

        ram_basis = hw.sizing_ram_bytes
        fallback = " [total fallback]" if not hw.available_ram_bytes else ""
        rec: dict[str, Any] = {}
        if ram_basis < _VAE_TILING_RAM_THRESHOLD_BYTES:
            rec["vae_tiling"] = True
            logger.info(
                "preflight stable_diffusion_cpp '%s': ram_avail=%.2f GiB%s < %.0f GiB → recommend vae_tiling=True",
                config.name,
                ram_basis / _GIB,
                fallback,
                _VAE_TILING_RAM_THRESHOLD_BYTES / _GIB,
            )
        return rec

    def _recommend_share(self, config: ModelshipModelConfig, budget: MemoryBudget) -> dict[str, Any]:
        max_vram = sd_max_vram_gib(config, budget)
        if max_vram is None:
            logger.warning(
                "preflight stable_diffusion_cpp '%s': no GPU visible; leaving sd.cpp's defaults", config.name
            )
            return {}

        weights = _weights_bytes(config) / _GIB
        fits = weights > 0 and weights + _COMPUTE_HEADROOM_GIB <= max_vram
        if weights == 0:
            logger.warning(
                "preflight stable_diffusion_cpp '%s': model size unreadable; sd.cpp's auto-fit places the weights "
                "within a %.2f GiB budget",
                config.name,
                max_vram,
            )
        elif fits:
            logger.info(
                "preflight stable_diffusion_cpp '%s': %.2f GiB of weights fit a %.2f GiB budget → auto_fit off",
                config.name,
                weights,
                max_vram,
            )
        else:
            logger.warning(
                "preflight stable_diffusion_cpp '%s': %.2f GiB of weights + %.2f GiB of compute don't fit a "
                "%.2f GiB budget; sd.cpp's auto-fit places what doesn't fit in RAM",
                config.name,
                weights,
                _COMPUTE_HEADROOM_GIB,
                max_vram,
            )
        return {"auto_fit": not fits}


def _weights_bytes(config: ModelshipModelConfig) -> int:
    """The model files' size; 0 when none can be read."""
    sd = config.stable_diffusion_cpp_config or StableDiffusionCppConfig()
    paths = [
        config._resolved_path,
        sd.diffusion_model_path,
        sd.clip_l_path,
        sd.clip_g_path,
        sd.t5xxl_path,
        sd.vae_path,
    ]
    total = 0
    for path in paths:
        if path and os.path.isfile(path):
            total += os.path.getsize(path)
    return total
