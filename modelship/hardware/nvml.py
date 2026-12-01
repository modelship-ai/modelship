"""NVIDIA GPUs through NVML, and CUDA's integrated flag for a GPU that uses system RAM."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from dataclasses import dataclass, field

from modelship.hardware.profile import GPUInfo
from modelship.hardware.ram import ram_reserve_bytes
from modelship.logging import get_logger

logger = get_logger("hardware")


@dataclass(frozen=True)
class NvmlGpu:
    index: int  # NVML's
    name: str
    uuid: str


@dataclass(frozen=True)
class NvmlProbe:
    gpus: list[NvmlGpu] = field(default_factory=list)  # every GPU on the node
    cuda_version: int | None = None  # the driver's, 13020 for 13.2
    error: str | None = None

    def visible(self) -> list[NvmlGpu]:
        return _visible_gpus(self.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))

    def why_none_visible(self) -> str:
        if self.error is not None:
            return self.error
        if self.gpus:
            mask = os.environ.get("CUDA_VISIBLE_DEVICES")
            return f"CUDA_VISIBLE_DEVICES={mask!r} matches none of the {len(self.gpus)} GPU(s) NVML lists"
        return "NVML lists no GPU"


def nvml_probe() -> NvmlProbe:
    """Every GPU NVML lists and the driver's CUDA version; no memory figures."""
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception as e:
        return NvmlProbe(error=f"NVML unavailable: {e}")
    try:
        gpus: list[NvmlGpu] = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            gpus.append(NvmlGpu(index=i, name=pynvml.nvmlDeviceGetName(handle), uuid=pynvml.nvmlDeviceGetUUID(handle)))
    except Exception as e:
        return NvmlProbe(error=f"NVML read failed: {e}")
    else:
        cuda_version = None
        with contextlib.suppress(Exception):
            cuda_version = int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
        return NvmlProbe(gpus=gpus, cuda_version=cuda_version)
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def nvml_gpus() -> list[GPUInfo]:
    """The visible GPUs with their memory, numbered as CUDA numbers them."""
    result = nvml_probe()
    if result.error is not None:
        logger.warning("preflight: %s; sizing without GPU figures", result.error)
        return []
    try:
        return _nvml_memory(result.visible())
    except Exception as e:
        logger.warning("preflight: NVML memory read failed: %s; sizing without GPU figures", e)
        return []


def _nvml_memory(gpus: list[NvmlGpu]) -> list[GPUInfo]:
    import pynvml

    integrated = _cuda_integrated_ordinals(len(gpus)) if gpus else set()
    pynvml.nvmlInit()
    try:
        infos: list[GPUInfo] = []
        for slot, gpu in enumerate(gpus):
            if slot in integrated:
                infos.append(_shared_memory_gpu(slot, gpu))
                continue
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu.index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
            infos.append(
                GPUInfo(
                    index=slot,
                    available_bytes=int(mem.free),
                    name=gpu.name,
                    uuid=gpu.uuid,
                    total_bytes=int(mem.total) - int(mem.reserved),
                )
            )
        return infos
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


# Prints the index of each GPU that CUDA reports as integrated (using system RAM), the same check
# llama.cpp and vLLM make. Runs in a child process: initializing CUDA here breaks vLLM's later fork.
_CUDA_INTEGRATED_SCRIPT = """
import ctypes, sys
cuda = ctypes.CDLL("libcuda.so.1")
dev, value = ctypes.c_int(), ctypes.c_int()
if cuda.cuInit(0) == 0:
    for ordinal in range(int(sys.argv[1])):
        if (
            cuda.cuDeviceGet(ctypes.byref(dev), ordinal) == 0
            and cuda.cuDeviceGetAttribute(ctypes.byref(value), 18, dev) == 0
            and value.value
        ):
            print(ordinal)
"""


def _cuda_integrated_ordinals(count: int) -> set[int]:
    """Indexes of the first `count` GPUs that CUDA reports as integrated; empty if CUDA can't be queried."""
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _CUDA_INTEGRATED_SCRIPT, str(count)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            logger.debug("preflight: CUDA integrated probe exited %d: %s", result.returncode, result.stderr.strip())
            return set()
        return {int(line) for line in result.stdout.split()}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        logger.debug("preflight: CUDA integrated probe failed", exc_info=True)
        return set()


def _shared_memory_gpu(slot: int, gpu: NvmlGpu) -> GPUInfo:
    import psutil

    mem = psutil.virtual_memory()
    total, engine_free = int(mem.total), int(mem.available)
    available = max(0, engine_free - ram_reserve_bytes(total))
    logger.info(
        "preflight: %s uses system RAM; %.1f of %.1f GiB usable after the reserve",
        gpu.name,
        available / 1024**3,
        total / 1024**3,
    )
    return GPUInfo(
        index=slot,
        available_bytes=available,
        name=gpu.name,
        uuid=gpu.uuid,
        total_bytes=total,
        engine_free_bytes=engine_free,
        shared_memory=True,
    )


def _visible_gpus(node: list[NvmlGpu], devices: str | None) -> list[NvmlGpu]:
    """The GPUs `devices` names, in its order, by index or uuid prefix, up to the first it doesn't match."""
    if not devices:
        return list(node)
    visible: list[NvmlGpu] = []
    for entry in filter(None, (d.strip() for d in devices.split(","))):
        if entry.isdigit():
            gpu = node[int(entry)] if int(entry) < len(node) else None
        else:
            gpu = next((g for g in node if g.uuid.startswith(entry)), None)
        if gpu is None:
            break
        visible.append(gpu)
    return visible
