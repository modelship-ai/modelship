"""Vulkan GPUs through the Vulkan probe (`modelship/utils/vulkan_probe.py`), with their memory."""

from __future__ import annotations

from modelship.hardware.profile import GPUInfo
from modelship.hardware.ram import shared_gpu_free_bytes
from modelship.logging import get_logger

logger = get_logger("hardware")


def vulkan_gpus(mask: str | None) -> list[GPUInfo]:
    from modelship.utils import vulkan_probe

    result = vulkan_probe.probe(fresh=True)
    if result.error is not None:
        logger.warning("preflight: %s; sizing without GPU figures", result.error.message)
        return []
    available_ram = shared_gpu_free_bytes()
    gpus: list[GPUInfo] = []
    for position, device in enumerate(vulkan_probe.visible(result, mask)):
        try:
            memory = vulkan_probe.device_memory(device, available_ram)
        except vulkan_probe.MemoryUnreadableError as e:
            logger.warning("preflight: %s; sizing Vulkan%d without GPU figures", e, position)
            continue
        if device.type == "integrated":
            logger.info(
                "preflight: %s uses system RAM; %.1f of %.1f GiB usable after the reserve",
                device.name,
                memory.free_bytes / 1024**3,
                memory.total_bytes / 1024**3,
            )
        gpus.append(
            GPUInfo(
                index=position,
                available_bytes=memory.free_bytes,
                name=device.name,
                uuid=device.uuid,
                total_bytes=memory.total_bytes,
                engine_free_bytes=memory.engine_free_bytes,
                shared_memory=device.type == "integrated",
            )
        )
    return gpus
