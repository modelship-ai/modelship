"""Apple GPUs through Metal: the default device's working-set limit and the memory in use."""

from __future__ import annotations

import re
import subprocess

from modelship.hardware.profile import GpuCount, GPUInfo
from modelship.hardware.ram import detect_available_ram_bytes
from modelship.logging import get_logger

logger = get_logger("hardware")


def metal_gpus() -> list[GPUInfo]:
    try:
        limit = _metal_working_set_limit()
    except Exception:
        logger.warning("preflight: Metal probe failed; sizing without GPU figures", exc_info=True)
        return []
    available = max(0, min(limit - _metal_bytes_in_use(), detect_available_ram_bytes()))
    name = _sysctl_str("machdep.cpu.brand_string") or "Apple GPU"
    return [GPUInfo(index=0, available_bytes=available, name=name, uuid=None, total_bytes=limit)]


def metal_count() -> GpuCount:
    try:
        found = _metal_ask(b"registryID") is not None
    except Exception as e:
        return GpuCount(0, f"Metal unavailable: {e}")
    return GpuCount(1) if found else GpuCount(0, "Metal lists no GPU")


def _metal_working_set_limit() -> int:
    limit = _metal_ask(b"recommendedMaxWorkingSetSize")
    if limit is None:
        raise RuntimeError("Metal lists no GPU")
    return limit


def _metal_ask(selector: bytes) -> int | None:
    """`selector`'s answer from the system default MTLDevice; None when Metal has none."""
    import ctypes

    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        return None
    send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    release = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    try:
        return int(send(device, objc.sel_registerName(selector)))
    finally:
        release(device, objc.sel_registerName(b"release"))


def _metal_bytes_in_use() -> int:
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except Exception:
        logger.debug("preflight: ioreg failed; counting no Metal memory in use", exc_info=True)
        return 0
    match = re.search(r'"In use system memory"=(\d+)', out)
    return int(match.group(1)) if match else 0


def _sysctl_str(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip() or None
    except Exception:
        return None
