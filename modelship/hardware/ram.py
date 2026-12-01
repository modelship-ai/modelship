"""RAM probes: total and free RAM under a container's memory cap, and the reserve every memory budget keeps."""

from __future__ import annotations

import contextlib
import os

from modelship.logging import get_logger

logger = get_logger("hardware")

# A memory budget leaves 5% of RAM plus 1 GiB unused, and also the RAM Ray's OOM killer keeps free.
RAM_RESERVE_FRACTION = 0.05
RAM_RESERVE_FIXED_BYTES = 1024**3
# Ray reads each setting from an env var named RAY_<setting>.
_RAY_THRESHOLD_ENV = "RAY_memory_usage_threshold"
_RAY_MONITOR_REFRESH_ENV = "RAY_memory_monitor_refresh_ms"
_RAY_MEMORY_USAGE_THRESHOLD = 0.95  # Ray's default


def ram_reserve_bytes(total_bytes: int) -> int:
    return int(total_bytes * (RAM_RESERVE_FRACTION + ray_kill_headroom())) + RAM_RESERVE_FIXED_BYTES


def ray_kill_headroom() -> float:
    """Fraction of RAM that Ray kills workers to keep free, or 0 if its memory monitor is off."""
    if os.environ.get(_RAY_MONITOR_REFRESH_ENV, "").strip() == "0":
        return 0.0
    try:
        threshold = float(os.environ.get(_RAY_THRESHOLD_ENV, _RAY_MEMORY_USAGE_THRESHOLD))
    except ValueError:
        threshold = _RAY_MEMORY_USAGE_THRESHOLD
    if not 0.0 < threshold <= 1.0:
        threshold = _RAY_MEMORY_USAGE_THRESHOLD
    return 1.0 - threshold


def detect_ram_bytes() -> int:
    """Total RAM available to *this* process, honoring a container memory cap.

    psutil reads /proc/meminfo, which the kernel does not namespace per container,
    so under a cap it reports the host's RAM. The real ceiling is in the cgroup
    pseudo-files; take the tighter of the two. 0 when neither is readable."""
    host_total = 0
    try:
        import psutil

        host_total = int(psutil.virtual_memory().total)
    except Exception:
        logger.debug("preflight: psutil total-RAM probe failed", exc_info=True)
    return _tighter_ram(host_total, _cgroup_memory_limit_bytes(), what="memory limit")


def detect_available_ram_bytes() -> int:
    """RAM currently *free* for new allocations, honoring a container memory cap.

    Same host-vs-cgroup reconciliation as `detect_ram_bytes`, on headroom rather
    than the ceiling. `psutil.virtual_memory().available` counts reclaimable page
    cache as free but is not cgroup-namespaced, so under a cap it overestimates."""
    host_available = 0
    try:
        import psutil

        host_available = int(psutil.virtual_memory().available)
    except Exception:
        logger.debug("preflight: psutil available-RAM probe failed", exc_info=True)
    return _tighter_ram(host_available, _cgroup_memory_available_bytes(), what="memory headroom")


def _tighter_ram(host_bytes: int, cgroup_bytes: int | None, *, what: str) -> int:
    """Take the tighter of a host psutil reading and the cgroup's, falling back to
    whichever is readable, 0 if neither is."""
    if cgroup_bytes is None:  # uncapped or unreadable cgroup
        return host_bytes
    if host_bytes <= 0:
        logger.debug("preflight: psutil unavailable; using cgroup %s %.2f GiB", what, cgroup_bytes / 1024**3)
        return cgroup_bytes
    if cgroup_bytes < host_bytes:
        logger.debug(
            "preflight: cgroup %s %.2f GiB binds (host reports %.2f GiB)",
            what,
            cgroup_bytes / 1024**3,
            host_bytes / 1024**3,
        )
    return min(host_bytes, cgroup_bytes)


# cgroup v1's "unlimited" sentinel: PAGE_COUNTER_MAX (LONG_MAX rounded down to the
# page size); some kernels report LONG_MAX instead. Both are >= this value.
_CGROUP_V1_UNLIMITED = 0x7FFFFFFFFFFFF000


def _cgroup_memory_limit_bytes(
    paths: tuple[str, ...] = (
        "/sys/fs/cgroup/memory.max",  # cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # cgroup v1
    ),
) -> int | None:
    """The container's memory ceiling from cgroup, or None if unlimited, not
    containerized, or unreadable. The v1 sentinel is resolved here rather than by
    the caller's `min()`, so the value stays safe when psutil is unavailable.
    `paths` is a parameter only so tests can point it at temp files."""
    for path in paths:
        try:
            with open(path) as f:
                raw = f.read().strip()
        except OSError:
            continue
        if raw == "max":  # cgroup v2 "unlimited"
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        if value <= 0 or value >= _CGROUP_V1_UNLIMITED:  # cgroup v1 "unlimited" / nonsensical
            return None
        return value
    return None


def _cgroup_memory_available_bytes(
    usage_paths: tuple[str, ...] = (
        "/sys/fs/cgroup/memory.current",  # cgroup v2
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",  # cgroup v1
    ),
    stat_paths: tuple[str, ...] = (
        "/sys/fs/cgroup/memory.stat",  # cgroup v2
        "/sys/fs/cgroup/memory/memory.stat",  # cgroup v1
    ),
) -> int | None:
    """Free RAM inside the container's memory cgroup, or None when uncapped or
    unreadable.

    `limit - current + reclaimable`: current usage counts page cache, which the
    kernel evicts under pressure, so the evictable part is added back. Unreadable
    memory.stat means reclaimable 0, i.e. smaller headroom. `*_paths` are
    parameters only so tests can use temp files."""
    limit = _cgroup_memory_limit_bytes()
    if limit is None:  # uncapped — defer to the host (psutil) reading
        return None
    current = _read_first_int(usage_paths)
    if current is None:
        return None
    reclaimable = _cgroup_reclaimable_cache_bytes(stat_paths) or 0
    return max(0, limit - current + reclaimable)


def _read_first_int(paths: tuple[str, ...]) -> int | None:
    """Read the first readable path as a single integer, else None."""
    for path in paths:
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            continue
    return None


def _cgroup_reclaimable_cache_bytes(stat_paths: tuple[str, ...]) -> int | None:
    """Sum the evictable file-cache from memory.stat. None when no memory.stat is
    readable, 0 when it lists no cache keys.

    cgroup v1 lists both the hierarchical `total_*_file` and per-cgroup `*_file`
    lines, so summing every key double-counts; prefer the `total_*` pair and fall
    back to `inactive_file`/`active_file`, which is all v2 has."""
    for path in stat_paths:
        try:
            with open(path) as f:
                raw = f.read()
        except OSError:
            continue
        values: dict[str, int] = {}
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) == 2:
                with contextlib.suppress(ValueError):
                    values[parts[0]] = int(parts[1])
        if "total_inactive_file" in values:  # cgroup v1 — use the hierarchical pair only
            return values.get("total_inactive_file", 0) + values.get("total_active_file", 0)
        return values.get("inactive_file", 0) + values.get("active_file", 0)
    return None


def shared_gpu_free_bytes() -> int | None:
    """Reads /proc/meminfo, not the cgroup, because GPU allocations don't count against a container's memory limit."""
    try:
        import psutil

        mem = psutil.virtual_memory()
    except Exception:
        logger.debug("preflight: psutil available-RAM probe failed", exc_info=True)
        return None
    return max(0, int(mem.available) - ram_reserve_bytes(int(mem.total)))


def physical_ram_mib() -> int:
    """All physical RAM in MiB, the figure llama.cpp's CPU device reports as free; 0 when unreadable."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024**2
    except (ValueError, OSError):
        return 0
