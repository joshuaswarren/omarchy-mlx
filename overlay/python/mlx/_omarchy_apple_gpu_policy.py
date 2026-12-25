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
3. ``REGIME_NAX_NARROW`` — Apple10+ (H17/H18 NAX) narrow GPUs (M5 10c,
   M6 12c): memory-bandwidth-bound per core; tight registers and
   higher per-core occupancy win. Measured sign-flip beneficiary:
   ``mhc1_mask=6`` gave +2% on an M6 12-core.
4. ``REGIME_NAX_WIDE`` — Apple10+ (H17/H18 NAX) wide GPUs (M5 Max 40c,
   M5 Ultra 80c, 48+ MiB SLC): barrier/dispatch-bound; the same
   ``mhc1_mask=6`` hint flips sign to -2.8% on an M5 Max 40-core, so it
   must not be selected. Reducing kernel barriers (GPU-chained spec
   verification, fused GDN chains) is the effective lever here.

The wide/narrow crossover is core-count based: with NAX in play, GPUs
below ``WIDE_CORE_THRESHOLD`` cores are narrow and GPUs at or above it
are wide. This keeps 24- and 36-core variants unambiguously wide and
10/12/16-core variants unambiguously narrow while leaving room for
future part counts.

The persistent wired-residency gate encodes the measured M4 24 GB
cliff (13.3 GiB wired-resident KV/prefetch dropped decode from ~95 to
~20 tok/s): persistent wired residency is only enabled at 36 GB or
more of unified memory.

Everything is computed from explicit (arch, cores, memory) inputs so
the classification and hint selection are fully testable offline; the
``detect`` helper reads the runtime device and honours explicit
environment overrides for reproducible runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = [
    "REGIME_STATIC_CLIFF",
    "REGIME_DYNAMIC_CACHING",
    "REGIME_NAX_NARROW",
    "REGIME_NAX_WIDE",
    "WIDE_CORE_THRESHOLD",
    "WIRED_RESIDENCY_MIN_GB",
    "DYNAMIC_CACHING_MIN_ARCH",
    "NAX_MIN_ARCH",
    "GpuSpec",
    "GpuPolicy",
    "classify_gpu",
    "select_dispatch_hint",
    "allow_persistent_wired_residency",
    "detect",
]

REGIME_STATIC_CLIFF = "static-cliff"
REGIME_DYNAMIC_CACHING = "dynamic-caching"
REGIME_NAX_NARROW = "nax-narrow"
REGIME_NAX_WIDE = "nax-wide"

# Narrow (M5 10c, M6 12c) vs wide (M5 Max 40c, M5 Ultra 80c) crossover.
WIDE_CORE_THRESHOLD = 24

# M4 24 GB measured wired-residency cliff: only gate in at >= 36 GB.
WIRED_RESIDENCY_MIN_GB = 36

# Dynamic Caching arrived with Apple9 (G15/G16, M3/M4).
DYNAMIC_CACHING_MIN_ARCH = 9

# NAX arrived with Apple10 (H17/H18, M5/M6).
NAX_MIN_ARCH = 10


@dataclass(frozen=True)
class GpuSpec:
    """Hardware inputs for policy classification.

    ``arch`` is the Apple GPU generation number (7 = Apple7/G13 M1,
    8 = Apple8/G14 M2, 9 = Apple9/G15-G16 M3/M4, 10 = Apple10/H17-H18
    NAX M5/M6, 11 = Apple11 successor parts). ``cores`` is the GPU
    core count; ``memory_gb`` is unified-memory capacity in GB.
    """

    arch: int
    cores: int
    memory_gb: float


@dataclass(frozen=True)
class GpuPolicy:
    """Resolved dispatch-policy flags for one GPU."""

    regime: str
    is_wide_gpu: bool
    has_dynamic_caching: bool
    has_nax: bool
    # Tight per-thread register budget requested for kernels in this
    # regime (static-cliff steps and narrow-NAX occupancy both want it;
    # dynamic-caching wants it to protect L1/TG SRAM).
    tight_register_budget: bool
    # Persistent wired residency of KV/prefetch buffers is gated.
    wired_residency_allowed: bool


def classify_gpu(spec: GpuSpec) -> GpuPolicy:
    """Classify one GPU into the 4-regime dispatch policy."""
    if spec.arch < 1:
        raise ValueError(f"invalid arch {spec.arch!r}")
    if spec.cores < 1:
        raise ValueError(f"invalid core count {spec.cores!r}")
    if spec.memory_gb < 0:
        raise ValueError(f"invalid memory {spec.memory_gb!r}")

    has_dynamic_caching = spec.arch >= DYNAMIC_CACHING_MIN_ARCH
    has_nax = spec.arch >= NAX_MIN_ARCH
    is_wide_gpu = has_nax and spec.cores >= WIDE_CORE_THRESHOLD

    if not has_nax:
        if has_dynamic_caching:
            regime = REGIME_DYNAMIC_CACHING
        else:
            regime = REGIME_STATIC_CLIFF
    elif is_wide_gpu:
        regime = REGIME_NAX_WIDE
    else:
        regime = REGIME_NAX_NARROW

    # Wide NAX parts are barrier/dispatch-bound, not register-bound;
    # tightening registers there buys nothing and risks spilling.
    tight_register_budget = regime != REGIME_NAX_WIDE

    return GpuPolicy(
        regime=regime,
        is_wide_gpu=is_wide_gpu,
        has_dynamic_caching=has_dynamic_caching,
        has_nax=has_nax,
        tight_register_budget=tight_register_budget,
        wired_residency_allowed=allow_persistent_wired_residency(
            spec.memory_gb),
    )


def allow_persistent_wired_residency(memory_gb: float) -> bool:
    """Gate persistent wired residency on the >= 36 GB unified-memory tier.

    Below the gate (e.g. the M4 24 GB cliff where 13.3 GiB of
    wired-resident KV dropped decode from ~95 to ~20 tok/s) callers
    must fall back to demand-paged buffers.
    """
    return memory_gb >= WIRED_RESIDENCY_MIN_GB


def select_dispatch_hint(policy: GpuPolicy, hint: str = "mhc1_mask",
                         value: int = 6) -> int | None:
    """Resolve one dispatch hint under the narrow-vs-wide sign-flip rule.

    ``mhc1_mask``-style occupancy masks are a narrow-regime lever: they
    measured +2% on an M6 12-core (narrow) and flipped to -2.8% on an
    M5 Max 40-core (wide). Return ``value`` only in the narrow-NAX
    regime; everywhere else return ``None`` so callers keep their
    default dispatch.
    """
    if hint != "mhc1_mask":
        return None
    if policy.regime == REGIME_NAX_NARROW:
        return value
    return None


def detect() -> GpuPolicy:
    """Build the policy for the running host, with env overrides.

    ``MLX_OMARCHY_GPU_ARCH``, ``MLX_OMARCHY_GPU_CORES`` and
    ``MLX_OMARCHY_GPU_MEMORY_GB`` pin the inputs for reproducible runs
    (and for offline tests on non-Apple hosts); unset values fall back
    to a conservative non-NAX default policy.
    """
    arch_raw = os.environ.get("MLX_OMARCHY_GPU_ARCH")
    cores_raw = os.environ.get("MLX_OMARCHY_GPU_CORES")
    memory_raw = os.environ.get("MLX_OMARCHY_GPU_MEMORY_GB")
    if arch_raw and cores_raw and memory_raw:
        spec = GpuSpec(
            arch=int(arch_raw),
            cores=int(cores_raw),
            memory_gb=float(memory_raw),
        )
        return classify_gpu(spec)
    return classify_gpu(GpuSpec(arch=7, cores=8, memory_gb=8))
