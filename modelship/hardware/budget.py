"""The memory a deploy may use: its share of a GPU, the free memory it finds, the RAM reserve.

Every loader with a memory setting computes one `MemoryBudget` per replica (`memory_budget`), turns it into its
engine's setting (`modelship/hardware/limits.py`) and hands it to preflight."""

from __future__ import annotations

from dataclasses import dataclass

from modelship.hardware.profile import GPUInfo, HardwareProfile
from modelship.hardware.ram import ram_reserve_bytes
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.logging import get_logger

logger = get_logger("hardware.budget")

_GIB = 1024**3

# Free memory a whole-GPU deploy leaves unused on each of its GPUs.
GPU_MARGIN_BYTES = _GIB


@dataclass(frozen=True)
class GpuBudget:
    """The bytes a deploy may use on one GPU."""

    gpu: GPUInfo
    bytes: int


@dataclass(frozen=True)
class MemoryBudget:
    """What one replica may use: per GPU on a GPU deploy, RAM on a CPU deploy. Empty when the probe read nothing."""

    gpus: tuple[GpuBudget, ...] = ()
    ram_bytes: int | None = None  # CPU deploy only
    ram_total_bytes: int = 0
    fractional: bool = False
    basis: str = ""  # the figures it came from, for the log line

    @property
    def tightest(self) -> GpuBudget | None:
        """The GPU with the least budget; a multi-GPU setting that takes one value is sized from it."""
        return min(self.gpus, key=lambda b: b.bytes) if self.gpus else None


def gpu_share_fraction(config: ModelshipModelConfig) -> float:
    """Declared fraction of one GPU for a fractional num_gpus, else 1.0."""
    ng = config.num_gpus
    return ng if 0 < ng < 1 else 1.0


def gpu_share_bytes(config: ModelshipModelConfig, gpu: GPUInfo) -> float:
    """This deploy's declared share of `gpu`'s total capacity, in bytes."""
    return gpu_share_fraction(config) * gpu.sizing_total_bytes


def memory_budget(config: ModelshipModelConfig, hw: HardwareProfile) -> MemoryBudget:
    """A fractional share: min(share, free), since Ray promised the rest of the GPU to later deploys and loads
    on a node run one at a time. A whole GPU: free less `GPU_MARGIN_BYTES`. A CPU deploy: free RAM less
    `ram_reserve_bytes`."""
    if config.num_gpus <= 0:
        return _ram_budget(config, hw)
    if not hw.gpus:
        logger.warning("memory budget '%s': no GPU figures; the engine keeps its own defaults", config.name)
        return MemoryBudget(basis="no GPU figures")
    if config.num_gpus < 1:
        gpu = hw.gpus[0]
        share = int(gpu_share_bytes(config, gpu))
        if gpu.available_bytes < share:
            logger.warning(
                "memory budget '%s': %.2f GiB free on GPU %d, less than its %.2f GiB share",
                config.name,
                gpu.available_bytes / _GIB,
                gpu.index,
                share / _GIB,
            )
        basis = f"GPU {gpu.index}: min({share / _GIB:.2f} GiB share, {gpu.available_bytes / _GIB:.2f} GiB free)"
        return MemoryBudget(
            gpus=(GpuBudget(gpu, min(share, gpu.available_bytes)),),
            fractional=True,
            basis=basis,
        )
    budgets = tuple(GpuBudget(gpu, max(0, gpu.available_bytes - GPU_MARGIN_BYTES)) for gpu in hw.gpus)
    basis = ", ".join(
        f"GPU {b.gpu.index}: {b.gpu.available_bytes / _GIB:.2f} GiB free - {GPU_MARGIN_BYTES / _GIB:.0f} GiB"
        for b in budgets
    )
    return MemoryBudget(gpus=budgets, basis=basis)


def ram_budget_bytes(hw: HardwareProfile) -> int | None:
    """Free RAM less `ram_reserve_bytes`; None when the RAM probe read nothing. A GPU deploy's preflight checks
    the part it leaves in RAM against it."""
    if not hw.sizing_ram_bytes:
        return None
    return max(0, hw.sizing_ram_bytes - ram_reserve_bytes(hw.ram_bytes))


def _ram_budget(config: ModelshipModelConfig, hw: HardwareProfile) -> MemoryBudget:
    budget = ram_budget_bytes(hw)
    if budget is None:
        logger.warning("memory budget '%s': free RAM unreadable; the engine keeps its own defaults", config.name)
        return MemoryBudget(basis="no RAM figures")
    reserve = ram_reserve_bytes(hw.ram_bytes)
    basis = f"RAM: {hw.sizing_ram_bytes / _GIB:.2f} GiB free - {reserve / _GIB:.2f} GiB reserve"
    return MemoryBudget(ram_bytes=budget, ram_total_bytes=hw.ram_bytes, basis=basis)


def log_budget(config: ModelshipModelConfig, budget: MemoryBudget, setting: str) -> None:
    """The replica's one info line: the budget, its figures and the engine setting it became."""
    sized = [f"{b.bytes / _GIB:.2f} GiB on GPU {b.gpu.index}" for b in budget.gpus]
    if budget.ram_bytes is not None:
        sized.append(f"{budget.ram_bytes / _GIB:.2f} GiB of RAM")
    logger.info("memory budget '%s': %s (%s) → %s", config.name, ", ".join(sized) or "none", budget.basis, setting)
