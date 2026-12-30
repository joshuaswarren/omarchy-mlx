"""Live byte budgets for streamed experts on the Linux MLX backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


def memory_cgroups(root: Path = Path("/sys/fs/cgroup")) -> list[Path]:
    """The process and its ancestors can each impose a cgroup v2 RAM limit."""
    groups = []
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            path = root / line[3:].lstrip("/")
            if ".." not in path.parts:
                while path != root:
                    if (path / "memory.max").is_file():
                        groups.append(path)
                    path = path.parent
            break
    if (root / "memory.max").is_file():
        groups.append(root)
    return groups


def ram_available(groups: list[Path], meminfo: Path = Path("/proc/meminfo")) -> int:
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise RuntimeError("expert eviction requires MemAvailable in /proc/meminfo")
    for group in groups:
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            current = int((group / "memory.current").read_text())
            # Streaming shards can fill a cgroup with reclaimable file cache.
            stat = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
            available = min(available, int(limit) - current + int(stat.get("inactive_file", 0)))
    return max(0, available)


@dataclass(frozen=True)
class Headroom:
    gpu: int
    ram: int
    cached: int = 0


@dataclass(frozen=True)
class ExpertPressure:
    """Reserves are soft watermarks, not permission to exceed either cache cap."""

    probe: Callable[[], Headroom]
    gpu_reserve: int = 1 << 30
    ram_reserve: int = 2 << 30
    hysteresis: int = 256 << 20
    unified_memory: bool = False
    clear_cache: Callable[[], None] | None = None

    def __post_init__(self):
        if min(self.gpu_reserve, self.ram_reserve, self.hysteresis) < 0:
            raise ValueError("expert memory reserves and hysteresis must be non-negative")

    @classmethod
    def from_mlx(cls, mx, **kwargs) -> ExpertPressure:
        info = mx.device_info()
        unified = bool(info["unified_memory"])
        # On discrete devices total_memory includes non-VRAM heaps. Active
        # includes resident weights, the KV cache and other live MLX arrays.
        heap = int(info["total_memory" if unified else "device_local_memory"])
        if heap <= 0:
            raise ValueError("expert eviction requires a positive device heap size")
        groups = memory_cgroups()

        def probe():
            limit = min(heap, mx.get_memory_limit() or heap)
            cached = mx.get_cache_memory()
            return Headroom(limit - mx.get_active_memory() - cached, ram_available(groups), cached)

        return cls(probe, unified_memory=unified, clear_cache=mx.clear_cache, **kwargs)

    def targets(self, gpu: int, host: int) -> tuple[int, int]:
        """Additional free bytes required before a fetch, including its stack."""
        gpu_target = self.gpu_reserve + gpu
        ram_target = self.ram_reserve + host + (gpu if self.unified_memory else 0)
        free = self.probe()
        if self.clear_cache and free.cached and (free.gpu < gpu_target or free.ram < ram_target):
            self.clear_cache()
            free = self.probe()
        return (
            gpu_target - free.gpu + self.hysteresis if free.gpu < gpu_target else 0,
            ram_target - free.ram + self.hysteresis if free.ram < ram_target else 0,
        )
