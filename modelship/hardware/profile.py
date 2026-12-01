"""What a replica's hardware probe found: its GPUs and the node's RAM."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GPUInfo:
    index: int
    available_bytes: int
    name: str
    uuid: str | None = None  # "GPU-<uuid>"; None when the probe can't read it
    total_bytes: int = 0  # device capacity; 0 when the probe couldn't read it
    engine_free_bytes: int | None = None
    shared_memory: bool = False  # the GPU uses system RAM, e.g. GB10 or an AMD iGPU

    @property
    def sizing_total_bytes(self) -> int:
        """Total capacity when known, else free."""
        return self.total_bytes or self.available_bytes

    @property
    def engine_free(self) -> int:
        return self.available_bytes if self.engine_free_bytes is None else self.engine_free_bytes


@dataclass(frozen=True)
class HardwareProfile:
    """Per-actor view of the hardware Ray assigned."""

    gpus: list[GPUInfo] = field(default_factory=list)
    ram_bytes: int = 0
    available_ram_bytes: int = 0

    @property
    def sizing_ram_bytes(self) -> int:
        """Free RAM when the probe read it, else total."""
        return self.available_ram_bytes or self.ram_bytes


@dataclass(frozen=True)
class GpuCount:
    count: int
    why_none: str = ""  # what the probe found, when count is 0
