"""Hardware probes: the GPUs and RAM a replica sees, and the memory budget a deploy gets from them.

Used by preflight, the loaders, `mship info` and the node commands' GPU count."""

from modelship.hardware.budget import gpu_share_bytes, gpu_share_fraction
from modelship.hardware.gpus import count_gpus, detect_gpus, discover_hardware
from modelship.hardware.profile import GpuCount, GPUInfo, HardwareProfile
from modelship.hardware.ram import (
    detect_available_ram_bytes,
    detect_ram_bytes,
    ram_reserve_bytes,
    ray_kill_headroom,
    shared_gpu_free_bytes,
)

__all__ = [
    "GPUInfo",
    "GpuCount",
    "HardwareProfile",
    "count_gpus",
    "detect_available_ram_bytes",
    "detect_gpus",
    "detect_ram_bytes",
    "discover_hardware",
    "gpu_share_bytes",
    "gpu_share_fraction",
    "ram_reserve_bytes",
    "ray_kill_headroom",
    "shared_gpu_free_bytes",
]
