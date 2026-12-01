"""The memory a deploy may use: its share of a GPU, the free memory it finds, the RAM reserve."""

from __future__ import annotations

from modelship.hardware.profile import GPUInfo
from modelship.infer.infer_config import ModelshipModelConfig


def gpu_share_fraction(config: ModelshipModelConfig) -> float:
    """Declared fraction of one GPU for a fractional num_gpus, else 1.0."""
    ng = config.num_gpus
    return ng if 0 < ng < 1 else 1.0


def gpu_share_bytes(config: ModelshipModelConfig, gpu: GPUInfo) -> float:
    """This deploy's declared share of `gpu`'s total capacity, in bytes."""
    return gpu_share_fraction(config) * gpu.sizing_total_bytes
