"""The variant's GPU probe: how many GPUs this process sees, and their memory."""

from __future__ import annotations

import os

from modelship.hardware.metal import metal_count, metal_gpus
from modelship.hardware.nvml import nvml_gpus, nvml_probe
from modelship.hardware.profile import GpuCount, GPUInfo, HardwareProfile
from modelship.hardware.ram import detect_available_ram_bytes, detect_ram_bytes
from modelship.hardware.vulkan import vulkan_gpus
from modelship.utils.variant import current_variant


def discover_hardware() -> HardwareProfile:
    """Snapshot the hardware available to this deployment."""
    return HardwareProfile(
        gpus=detect_gpus(),
        ram_bytes=detect_ram_bytes(),
        available_ram_bytes=detect_available_ram_bytes(),
    )


def count_gpus() -> GpuCount:
    """The GPUs this process sees, by the variant's probe, without reading their memory."""
    variant = current_variant()
    if variant == "cuda":
        result = nvml_probe()
        # Empty hides every GPU from CUDA and Ray; only preflight's visible() reads it as the whole node.
        visible = [] if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else result.visible()
        return GpuCount(len(visible), "" if visible else result.why_none_visible())
    if variant == "vulkan":
        from modelship.utils import vulkan_probe

        found = vulkan_probe.probe()
        if found.devices:
            return GpuCount(len(found.devices))
        return GpuCount(0, found.error.message if found.error else "the Vulkan probe found no GPU")
    if variant == "metal":
        return metal_count()
    return GpuCount(0, f"a {variant} node uses no GPU")


def detect_gpus() -> list[GPUInfo]:
    """count_gpus()'s GPUs with their memory."""
    variant = current_variant()
    if variant == "cuda":
        return nvml_gpus()
    if variant == "vulkan":
        return vulkan_gpus(os.environ.get("GGML_VK_VISIBLE_DEVICES"))
    if variant == "metal":
        return metal_gpus()
    return []
