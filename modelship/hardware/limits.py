"""Each engine's memory setting, derived from a deploy's `MemoryBudget`.

The loaders pass these to their engines with preflight on or off; preflight starts from the same values."""

from __future__ import annotations

import math

from modelship.hardware import ram
from modelship.hardware.budget import MemoryBudget, gpu_share_fraction
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.logging import get_logger
from modelship.utils.variant import current_variant

logger = get_logger("hardware.limits")

_MIB = 1024**2
_GIB = 1024**3

# llama.cpp's own `-fitt` default, and the least margin passed.
LLAMA_FIT_MARGIN_MIB = 1024

# vLLM's own default.
_VLLM_GPU_DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
# vLLM's CPU backend reads gpu_memory_utilization as a fraction of host RAM.
_VLLM_CPU_DEFAULT_GPU_MEMORY_UTILIZATION = 0.4

# GPU memory sd.cpp's `--max-vram` budget doesn't count: the CUDA context and ggml-cuda's pool, the Vulkan and
# Metal drivers' own allocations.
SD_UNCOUNTED_GIB = {"cuda": 1.0, "vulkan": 0.25, "metal": 0.25}
# Least budget passed: `--max-vram 0` means no budget.
SD_MIN_BUDGET_GIB = 0.25


def llama_fit_margin_mib(budget: MemoryBudget) -> int | None:
    """`-fitt`, the MiB llama.cpp leaves free on each device, at least `LLAMA_FIT_MARGIN_MIB`. On a GPU it is
    measured against llama.cpp's own free figure (`GPUInfo.engine_free`) of the GPU with the least budget; a
    share keeps the 1 GiB inside it that a whole GPU's budget leaves outside. On a CPU deploy it is the
    physical RAM outside the budget. None when the budget is empty."""
    if budget.ram_bytes is not None:
        return max(LLAMA_FIT_MARGIN_MIB, ram.physical_ram_mib() - budget.ram_bytes // _MIB)
    tightest = budget.tightest
    if tightest is None:
        return None
    inside_mib = LLAMA_FIT_MARGIN_MIB if budget.fractional else 0
    return max(LLAMA_FIT_MARGIN_MIB, int((tightest.gpu.engine_free - tightest.bytes) / _MIB) + inside_mib)


def default_gpu_memory_utilization(config: ModelshipModelConfig) -> float:
    """vLLM's gpu_memory_utilization without a budget: 0.9 on GPU, 0.4 on a CPU deploy."""
    if config.num_gpus == 0:
        return _VLLM_CPU_DEFAULT_GPU_MEMORY_UTILIZATION
    return _VLLM_GPU_DEFAULT_GPU_MEMORY_UTILIZATION


def vllm_gpu_memory_utilization(config: ModelshipModelConfig, budget: MemoryBudget) -> float:
    """The fraction of each GPU's total (host RAM on a CPU deploy) vLLM may claim: the budget over the total,
    at most the share on a fractional deploy and 0.9 on a whole GPU. The defaults when the budget is empty."""
    engine = config.vllm_engine_kwargs
    if config.num_gpus > 0 and engine.tensor_parallel_size * engine.pipeline_parallel_size > 1:
        # The outer actor of a multi-slot deploy sees no GPU, which the probe reads as every GPU on the node.
        # Sizing it from its placement group's GPUs is later work.
        return default_gpu_memory_utilization(config)
    if budget.ram_bytes is not None and budget.ram_total_bytes:
        return _floor_fraction(budget.ram_bytes / budget.ram_total_bytes)
    gpus = [b for b in budget.gpus if b.gpu.sizing_total_bytes]
    if not gpus:
        return config.num_gpus if 0 < config.num_gpus < 1 else default_gpu_memory_utilization(config)
    cap = gpu_share_fraction(config) if budget.fractional else _VLLM_GPU_DEFAULT_GPU_MEMORY_UTILIZATION
    return _floor_fraction(min(cap, *(b.bytes / b.gpu.sizing_total_bytes for b in gpus)))


def resolve_gpu_memory_utilization(
    config: ModelshipModelConfig, budget: MemoryBudget, recommended: float | None = None
) -> float:
    """Preflight's value, which starts from the budget's, else the budget's."""
    return recommended if recommended is not None else vllm_gpu_memory_utilization(config, budget)


def sd_max_vram_gib(config: ModelshipModelConfig, budget: MemoryBudget) -> float | None:
    """`--max-vram` for a fractional share: the budget less what sd.cpp doesn't count, at least
    `SD_MIN_BUDGET_GIB`. None for a whole GPU and a CPU deploy, where sd.cpp fits against free memory itself,
    and when the budget is empty."""
    if not budget.fractional or not budget.gpus:
        return None
    budget_gib = budget.gpus[0].bytes / _GIB
    uncounted = SD_UNCOUNTED_GIB.get(current_variant(), 1.0)
    max_vram = math.floor((budget_gib - uncounted) * 100) / 100
    if max_vram < SD_MIN_BUDGET_GIB:
        logger.warning(
            "sd.cpp '%s': a %.2f GiB budget leaves %.2f GiB after %.2f GiB sd.cpp doesn't count; budgeting %.2f GiB",
            config.name,
            budget_gib,
            max_vram,
            uncounted,
            SD_MIN_BUDGET_GIB,
        )
        return SD_MIN_BUDGET_GIB
    return max_vram


def torch_memory_fraction(config: ModelshipModelConfig, budget: MemoryBudget) -> float | None:
    """`torch.cuda.set_per_process_memory_fraction` for a fractional share: the budget over the GPU's total,
    at most the share; the share itself when the budget is empty. None for a whole GPU and a CPU deploy."""
    if not 0 < config.num_gpus < 1:
        return None
    gpu = budget.gpus[0] if budget.gpus else None
    if gpu is None or not gpu.gpu.sizing_total_bytes:
        return config.num_gpus
    return min(config.num_gpus, gpu.bytes / gpu.gpu.sizing_total_bytes)


def _floor_fraction(value: float) -> float:
    """Rounded down to 0.01, at least 0.01."""
    return max(math.floor(value * 100 + 1e-9) / 100, 0.01)
