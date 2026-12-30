# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Narrow-vs-wide Apple GPU core-count crossover dispatch policy.

Encodes the 4-regime Apple Silicon GPU register-pressure and occupancy
taxonomy (WB #356, audit of Anemll/anemll-forge v0.2.5 / v0.2.6-int live
Metal 4 code) so a per-kernel dispatch hint measured on one GPU never
extrapolates to a different regime:

1. ``REGIME_STATIC_CLIFF`` — Apple7/Apple8 (G13/G14, M1/M2): static
   register + threadgroup partitioning hits hard occupancy step-cliffs.
   Hints must keep per-thread register use below the next cliff step.
2. ``REGIME_DYNAMIC_CACHING`` — Apple9/Apple10 (G15/G16, M3/M4):
   Dynamic Caching smooths occupancy, but bloated registers steal
   directly from L1 cache and threadgroup SRAM, which hurts quantized
   MoE gather and KV workloads.
3. ``REGIME_NAX_NARROW`` — NAX parts (H17/H18, M5/M6) with few cores
   (measured on 10c/12c): memory-bandwidth-bound per core; tight
   registers and higher per-core occupancy win. Measured sign-flip
   beneficiary: ``mhc1_mask=6`` gave +2% on an M6 12-core.
4. ``REGIME_NAX_WIDE`` — NAX parts with many cores (measured on M5 Max
   40c and M5 Ultra 80c, 48+ MiB SLC): barrier/dispatch-bound; the same
   ``mhc1_mask=6`` hint flips sign to -2.8% on the M5 Max 40-core, so it
   must not be selected. Reducing kernel barriers (GPU-chained spec
   verification, fused GDN chains) is the effective lever here.

Family vocabulary matches ``_omarchy_tile_block_policy``: ``arch`` is
Apple7..Apple10 for M1..M4, and the NAX generations (M5/M6, H17/H18)
report ``arch=10`` with ``nax=True`` — ``arch=10`` without ``nax`` is an
M4. NAX is never derived from ``arch`` alone; it is an explicit input.

The wide/narrow crossover is core-count based: NAX parts below
``WIDE_CORE_THRESHOLD`` cores are narrow, parts at or above it are
wide. Only the 12-core (narrow) and 40-core (wide) points are
measured; the threshold sits between them and is extrapolated, and
core counts between the measurements inherit that uncertainty.

The persistent wired-residency gate encodes the measured M4 24 GB
cliff (13.3 GiB wired-resident KV/prefetch dropped decode from ~95 to
~20 tok/s). It keys on installed unified-memory capacity, not the
current wired footprint, so a 36 GB machine that wires 30 GiB still
passes the gate; callers owning a wired budget must enforce it
themselves.

This module is not wired into any dispatch path yet (no in-repo
consumer imports it); it exists so the flags and their evidence live
in one reviewed place before call sites adopt them.

Everything is computed from explicit (arch, nax, cores, memory) inputs
so the classification and hint selection are fully testable offline.
``detect`` reads its inputs from environment variables or, when every
variable is unset, from a best-effort runtime device query; it never
fabricates hardware, and a partial variable set is an error.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

__all__ = [
    "REGIME_STATIC_CLIFF",
    "REGIME_DYNAMIC_CACHING",
    "REGIME_NAX_NARROW",
    "REGIME_NAX_WIDE",
    "WIDE_CORE_THRESHOLD",
    "WIRED_RESIDENCY_MIN_GB",
    "DYNAMIC_CACHING_MIN_ARCH",
    "MIN_ARCH",
    "MEASURED_HINT_ARCH",
    "MEASURED_HINT_CORES",
    "GpuSpec",
    "GpuPolicy",
    "UnknownHardwareError",
    "classify_gpu",
    "select_dispatch_hint",
    "allow_persistent_wired_residency",
    "detect",
]

REGIME_STATIC_CLIFF = "static-cliff"
REGIME_DYNAMIC_CACHING = "dynamic-caching"
REGIME_NAX_NARROW = "nax-narrow"
REGIME_NAX_WIDE = "nax-wide"

# Narrow (M5 10c/12c) vs wide (M5 Max 40c, M5 Ultra 80c) crossover.
# Extrapolated: the measured points are 12 (narrow) and 40 (wide).
WIDE_CORE_THRESHOLD = 24

# M4 24 GB measured wired-residency cliff: only gate in at >= 36 GB.
WIRED_RESIDENCY_MIN_GB = 36

# Dynamic Caching arrived with Apple9 (G15, M3).
DYNAMIC_CACHING_MIN_ARCH = 9

# This repository's family vocabulary starts at Apple7 (M1).
MIN_ARCH = 7

# The only core count where the mhc1_mask hint was measured (+2%).
MEASURED_HINT_ARCH = 10
MEASURED_HINT_CORES = 12


@dataclass(frozen=True)
class GpuSpec:
    """Hardware inputs for policy classification.

    ``arch`` follows ``_omarchy_tile_block_policy``'s family vocabulary:
    Apple7..Apple10 for M1..M4 (G13-G16). The NAX generations (M5/M6,
    H17/H18) report ``arch=10`` with ``nax=True``; ``arch=10`` without
    ``nax`` is an M4. Successor NAX parts (arch >= 11) must set
    ``nax=True`` too — NAX is never inferred from the number alone.
    ``cores`` is the GPU core count; ``memory_gb`` is unified-memory
    capacity in GB.
    """

    arch: int
    cores: int
    memory_gb: float
    nax: bool = False


@dataclass(frozen=True)
class GpuPolicy:
    """Resolved dispatch-policy flags for one GPU."""

    regime: str
    arch: int
    cores: int
    is_wide_gpu: bool
    has_dynamic_caching: bool
    has_nax: bool
    # Tight per-thread register budget requested for kernels in this
    # regime (static-cliff steps and narrow-NAX occupancy both want it;
    # dynamic-caching wants it to protect L1/TG SRAM).
    tight_register_budget: bool
    # Persistent wired residency of KV/prefetch buffers is gated.
    wired_residency_allowed: bool


def _require_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def classify_gpu(spec: GpuSpec) -> GpuPolicy:
    """Classify one GPU into the 4-regime dispatch policy."""
    arch = _require_int(spec.arch, "arch", MIN_ARCH)
    cores = _require_int(spec.cores, "cores", 1)
    memory_gb = spec.memory_gb
    if isinstance(memory_gb, bool) or not isinstance(memory_gb, (int, float)):
        raise ValueError(f"memory_gb must be a number, got {memory_gb!r}")
    if memory_gb < 0:
        raise ValueError(f"memory_gb must be >= 0, got {memory_gb!r}")
    if not isinstance(spec.nax, bool):
        raise ValueError(f"nax must be a bool, got {spec.nax!r}")
    if spec.nax and arch < 10:
        raise ValueError(
            f"NAX parts are Apple10+; arch {arch} with nax=True is not a "
            "valid part")
    if arch >= 11 and not spec.nax:
        raise ValueError(
            f"arch {arch} is beyond the Apple7..Apple10 family vocabulary; "
            "successor parts must set nax=True")

    has_dynamic_caching = arch >= DYNAMIC_CACHING_MIN_ARCH
    is_wide_gpu = spec.nax and cores >= WIDE_CORE_THRESHOLD

    if not spec.nax:
        regime = (REGIME_DYNAMIC_CACHING if has_dynamic_caching
                  else REGIME_STATIC_CLIFF)
    elif is_wide_gpu:
        regime = REGIME_NAX_WIDE
    else:
        regime = REGIME_NAX_NARROW

    # Wide NAX parts are barrier/dispatch-bound, not register-bound;
    # tightening registers there buys nothing and risks spilling.
    tight_register_budget = regime != REGIME_NAX_WIDE

    return GpuPolicy(
        regime=regime,
        arch=arch,
        cores=cores,
        is_wide_gpu=is_wide_gpu,
        has_dynamic_caching=has_dynamic_caching,
        has_nax=spec.nax,
        tight_register_budget=tight_register_budget,
        wired_residency_allowed=allow_persistent_wired_residency(memory_gb),
    )


def allow_persistent_wired_residency(memory_gb: float) -> bool:
    """Gate persistent wired residency on the >= 36 GB unified-memory tier.

    The gate keys on installed capacity, not the caller's wired
    footprint. Below the tier (e.g. the M4 24 GB cliff where 13.3 GiB
    of wired-resident KV dropped decode from ~95 to ~20 tok/s) callers
    must fall back to demand-paged buffers.
    """
    return memory_gb >= WIRED_RESIDENCY_MIN_GB


def select_dispatch_hint(policy: GpuPolicy, hint: str = "mhc1_mask",
                         value: int = 6) -> int | None:
    """Resolve one dispatch hint under the narrow-vs-wide sign-flip rule.

    ``mhc1_mask``-style occupancy masks were measured at exactly two
    points: +2% on one M6 12-core (``arch=10, nax, cores=12``) and
    -2.8% on one M5 Max 40-core. The mask is returned only at the
    measured narrow point; every other part — including other core
    counts in the narrow regime and successor NAX generations — is
    unmeasured and gets ``None`` so callers keep their default dispatch
    rather than extrapolate a sign that flipped once already.
    """
    if hint != "mhc1_mask":
        return None
    measured = (policy.has_nax and policy.arch == MEASURED_HINT_ARCH
                and policy.cores == MEASURED_HINT_CORES
                and policy.regime == REGIME_NAX_NARROW)
    return value if measured else None


class UnknownHardwareError(RuntimeError):
    """``detect`` could not establish real hardware and will not guess."""


_ENV_ARCH = "MLX_OMARCHY_GPU_ARCH"
_ENV_NAX = "MLX_OMARCHY_GPU_NAX"
_ENV_CORES = "MLX_OMARCHY_GPU_CORES"
_ENV_MEMORY = "MLX_OMARCHY_GPU_MEMORY_GB"
_ENV_VARS = (_ENV_ARCH, _ENV_NAX, _ENV_CORES, _ENV_MEMORY)

# g-generation token -> (family arch, nax). G13/G14 are M1/M2,
# G15/G16 are M3/M4, G17/G18 are the NAX M5/M6, which share the
# Apple10 family slot with the M4 per _omarchy_tile_block_policy.
_GENERATION_MAP = {
    13: (7, False),
    14: (8, False),
    15: (9, False),
    16: (10, False),
    17: (10, True),
    18: (10, True),
}


def _query_device() -> GpuSpec | None:
    """Best-effort runtime device query; ``None`` when it cannot be done.

    Reads ``mlx.core.metal.device_info()`` when the running backend
    exposes it, maps the g-generation token onto this repository's
    family vocabulary, and reads the core count plus installed memory.
    Any missing piece yields ``None`` — ``detect`` refuses to guess.
    """
    try:
        import mlx.core as mx
    except ImportError:
        return None
    getter = getattr(getattr(mx, "metal", None), "device_info", None)
    if not callable(getter):
        return None
    try:
        info = getter()
    except Exception:
        return None
    token = str(info.get("architecture") or info.get("arch") or "")
    match = re.search(r"g(\d+)", token.lower())
    if match is None:
        return None
    family = _GENERATION_MAP.get(int(match.group(1)))
    if family is None:
        return None
    cores = info.get("gpu_core_count")
    if not isinstance(cores, int) or isinstance(cores, bool) or cores < 1:
        return None
    working_set = info.get("max_recommended_working_set_size")
    if not isinstance(working_set, (int, float)) or working_set <= 0:
        return None
    return GpuSpec(
        arch=family[0],
        nax=family[1],
        cores=cores,
        memory_gb=working_set / (1024 ** 3),
    )


def _parse_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes"):
        return True
    if lowered in ("0", "false", "no"):
        return False
    raise ValueError(
        f"{_ENV_NAX} must be 1/true/yes or 0/false/no, got {raw!r}")


def detect() -> GpuPolicy:
    """Resolve the policy for the running host — or refuse.

    Inputs come from the four ``MLX_OMARCHY_GPU_*`` environment
    variables. Setting some but not all raises
    ``UnknownHardwareError``: a misconfigured run must not silently
    fall back to another chip's policy. With all variables unset,
    ``detect`` queries the runtime device and raises when that fails.
    It never returns a policy for fabricated hardware.
    """
    given = {name for name in _ENV_VARS if os.environ.get(name) is not None}
    if given and len(given) != len(_ENV_VARS):
        missing = [name for name in _ENV_VARS if name not in given]
        raise UnknownHardwareError(
            f"partial {_ENV_VARS[0].rsplit('_', 2)[0]} override: set all of "
            f"{', '.join(_ENV_VARS)}; missing {', '.join(missing)}")
    if given:
        try:
            arch = int(os.environ[_ENV_ARCH])
        except ValueError as error:
            raise ValueError(
                f"{_ENV_ARCH} must be an integer, "
                f"got {os.environ[_ENV_ARCH]!r}") from error
        nax = _parse_bool(os.environ[_ENV_NAX])
        try:
            cores = int(os.environ[_ENV_CORES])
        except ValueError as error:
            raise ValueError(
                f"{_ENV_CORES} must be an integer, "
                f"got {os.environ[_ENV_CORES]!r}") from error
        match = re.fullmatch(
            r"\s*([0-9]*\.?[0-9]+)\s*[gG]?[bB]?\s*", os.environ[_ENV_MEMORY])
        if match is None:
            raise ValueError(
                f"{_ENV_MEMORY} must be a number with an optional GB "
                f"suffix, got {os.environ[_ENV_MEMORY]!r}")
        try:
            memory_gb = float(match.group(1))
        except ValueError as error:
            raise ValueError(
                f"{_ENV_MEMORY} must be a number, "
                f"got {os.environ[_ENV_MEMORY]!r}") from error
        return classify_gpu(
            GpuSpec(arch=arch, nax=nax, cores=cores, memory_gb=memory_gb))
    spec = _query_device()
    if spec is None:
        raise UnknownHardwareError(
            "runtime device is not queryable; set "
            f"{', '.join(_ENV_VARS)} explicitly to resolve the policy")
    return classify_gpu(spec)
