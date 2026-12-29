# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Apple Silicon memory measurements for the sparse SwitchGLU fixture.

Metal and CPU share physical pages. The resident tier describes the MLX
buffer, not a separate bank of GPU RAM. Only the kernel's page disposition
can move a slice into the paged-out tier; global swap activity cannot.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from typing import Any


class MeasurementError(RuntimeError):
    """A native probe couldn't support a residency or pressure claim."""


# Darwin <sys/mman.h>. MINCORE_PAGED_OUT includes the compressor pager.
_INCORE = 0x01
_PAGED_OUT = 0x20
_DEVICES = {8: "metal", 1: "cpu"}  # DLPack kDLMetal, kDLCPU
RESIDENCY_SOURCE = ("post-decode: mincore on SwitchGLU weights; VRAM = resident "
                    "Metal shared buffer, RAM = resident CPU buffer, swap = any "
                    "paged-out bytes (includes compression, not necessarily disk)")


def _mincore(address: int, length: int, page_size: int) -> bytes:
    """Query a page-aligned range without touching the contents."""
    query = ctypes.CDLL(None, use_errno=True).mincore
    query.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    query.restype = ctypes.c_int
    flags = (ctypes.c_ubyte * ((length + page_size - 1) // page_size))()
    if query(address, length, flags) != 0:
        raise MeasurementError(f"mincore failed (errno {ctypes.get_errno()})")
    return bytes(flags)


def _paged_bytes(flags: bytes, start: int, size: int, page_size: int) -> int:
    """Intersect page dispositions with one expert, excluding neighbours/padding."""
    end = start + size
    total = 0
    for page in range(start // page_size, (end - 1) // page_size + 1):
        disposition = flags[page] & (_INCORE | _PAGED_OUT)
        if disposition == _PAGED_OUT:
            total += min(end, (page + 1) * page_size) - max(start, page * page_size)
        elif disposition != _INCORE:
            raise MeasurementError("mincore returned an indeterminate expert page")
    return total


def _tier(device: str, paged: int) -> str:
    if paged:
        return "swap"
    return "VRAM" if device == "metal" else "RAM"


def expert_residency(model: Any, cfg: Any) -> list[dict[str, Any]]:
    """Snapshot each layer's actual three projection banks, never router hits."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    rows = []
    for layer_id, layer in enumerate(model.layers):
        mlp = layer.block_sparse_moe.switch_mlp
        weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
        devices = {_DEVICES.get(w.__dlpack_device__()[0]) for w in weights}
        if len(devices) != 1 or None in devices:
            raise MeasurementError("unsupported or mixed SwitchGLU storage devices")
        device = devices.pop()
        paged = [0] * cfg.experts
        weight_bytes = 0
        for weight in weights:
            # MLX exports the already-evaluated shared buffer directly. Keep
            # its view alive for mincore; do not slice/copy/fault in the data.
            with memoryview(weight) as view:
                if (view.readonly or not view.c_contiguous or view.ndim != 3
                        or view.itemsize != 4 or view.format not in ("f", "<f", "=f")
                        or view.shape[0] != cfg.experts
                        or view.shape[1] * view.shape[2] != cfg.dim * cfg.ffn):
                    raise MeasurementError("unexpected SwitchGLU weight layout")
                address = ctypes.addressof(ctypes.c_char.from_buffer(view))
                offset = address % page_size
                flags = _mincore(address - offset, offset + view.nbytes, page_size)
                stride = view.nbytes // cfg.experts
                weight_bytes += stride
                for i in range(cfg.experts):
                    paged[i] += _paged_bytes(flags, offset + i * stride, stride, page_size)
        for i, nbytes in enumerate(paged):
            rows.append({"layer": layer_id, "expert": i, "tier": _tier(device, nbytes),
                         "device": device, "weight_bytes": weight_bytes,
                         "resident_bytes": weight_bytes - nbytes, "paged_out_bytes": nbytes})
    return rows


_VM_FIELDS = ("Pages active", "Pages wired down", "Pages occupied by compressor")
_LEVELS = {1: "normal", 2: "warning", 4: "critical"}
_PRESSURE_KEY = "kern.memorystatus_vm_pressure_level"
_INTERVAL_S = 0.05


def _read(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True,
                              timeout=2).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise MeasurementError(f"cannot sample {cmd[0]}") from exc


def _vm_stat(text: str, page_size: int) -> dict[str, int]:
    """Keep only the counters that contribute physical pages, not logical pages."""
    header = re.search(r"page size of (\d+) bytes", text)
    if not header or int(header[1]) != page_size:
        raise MeasurementError("vm_stat page size missing or inconsistent with sysconf")
    counters = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key in _VM_FIELDS:
            match = re.fullmatch(r"\s*(\d+)\.?\s*", value)
            if not match or key in counters:
                raise MeasurementError(f"invalid vm_stat counter: {key}")
            counters[key] = int(match[1])
    if len(counters) != len(_VM_FIELDS):
        raise MeasurementError("vm_stat missing pressure counters")
    return counters


@contextmanager
def sample_pressure():
    """Sample across both legs. Never spawn a probe on the token timing path."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    capacity = _read("sysctl", "-n", "hw.memsize").strip()
    if not capacity.isdecimal() or int(capacity) <= 0:
        raise MeasurementError("invalid hw.memsize")
    physical = int(capacity)
    peak = {"physical_bytes": physical, "page_size_bytes": page_size, "samples": 0,
            "source": "vm_stat", "level_source": _PRESSURE_KEY,
            "sample_interval_ms": int(_INTERVAL_S * 1000)}
    worst = 0
    stop = Event()

    def sample():
        nonlocal worst
        counters = _vm_stat(_read("vm_stat"), page_size)
        level = _read("sysctl", "-n", _PRESSURE_KEY).strip()
        if not level.isdecimal() or int(level) not in _LEVELS:
            raise MeasurementError("invalid macOS memory pressure level")
        worst = max(worst, int(level))
        peak["peak_level"] = _LEVELS[worst]
        peak["samples"] += 1
        used = sum(counters.values()) * page_size
        if used > peak.get("peak_bytes", -1):
            peak.update(peak_bytes=used, peak_percent=round(100 * used / physical, 4),
                        peak_vm_stat=counters)

    def monitor():
        while not stop.wait(_INTERVAL_S):
            sample()

    # Include both boundaries even when the fixture finishes in < one interval.
    sample()
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(monitor)
        try:
            yield peak
        finally:
            stop.set()
        task.result()  # Refuse a receipt if any background probe failed.
    sample()


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _valid_pressure(peak: Any) -> bool:
    if not isinstance(peak, dict):
        return False
    stats = peak.get("peak_vm_stat")
    page_size, physical = peak.get("page_size_bytes"), peak.get("physical_bytes")
    if not (isinstance(stats, dict) and set(stats) == set(_VM_FIELDS)
            and all(type(v) is int and v >= 0 for v in stats.values())
            and _positive(page_size) and page_size in (4096, 16384)
            and _positive(physical) and physical % page_size == 0
            and _positive(peak.get("samples")) and peak["samples"] >= 2
            and _positive(peak.get("sample_interval_ms"))
            and peak.get("source") == "vm_stat" and peak.get("level_source") == _PRESSURE_KEY
            and peak.get("peak_level") in _LEVELS.values()):
        return False
    used = sum(stats.values()) * page_size
    return (0 < used <= physical and _positive(peak.get("peak_bytes"))
            and peak["peak_bytes"] == used
            and type(peak.get("peak_percent")) in (int, float)
            and peak["peak_percent"] == round(100 * used / physical, 4))


def validate_memory(memory: Any, fixture: Any) -> list[str]:
    """Recompute the sampled maximum and require every layer/expert exactly once."""
    if not isinstance(memory, dict):
        return ["missing Apple Silicon memory block"]
    errors = []
    if not _valid_pressure(memory.get("peak_unified_memory_pressure")):
        errors.append("missing or inconsistent peak_unified_memory_pressure (vm_stat)")
    rows = memory.get("expert_residency")
    if not (isinstance(fixture, dict) and all(_positive(fixture.get(k))
            for k in ("layers", "experts", "dim", "ffn")) and isinstance(rows, list)
            and len(rows) == fixture["layers"] * fixture["experts"]
            and memory.get("residency_source") == RESIDENCY_SOURCE):
        return errors + ["expert_residency must cover every layer and expert"]
    # The fixture has three bias-free, float32 projections per expert.
    size = 3 * fixture["dim"] * fixture["ffn"] * 4
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return errors + [f"invalid expert_residency row {i}"]
        device, paged = row.get("device"), row.get("paged_out_bytes")
        if not (all(type(row.get(k)) is int for k in
                    ("layer", "expert", "weight_bytes", "resident_bytes", "paged_out_bytes"))
                and (row["layer"], row["expert"]) == divmod(i, fixture["experts"])
                and row["weight_bytes"] == size and 0 <= paged <= size
                and row["resident_bytes"] == size - paged
                and device in _DEVICES.values() and row.get("tier") == _tier(device, paged)):
            return errors + [f"inconsistent expert_residency row {i}"]
    return errors
