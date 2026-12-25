# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Zero-spill 8x8 fallback block policy for M1-M4 Apple GPUs.

Ports the *policy* of Quench's direct-block fallback (`matrix_blocks.h`
/ `attention_blocks.h`, DeeStiz/quench HEAD ``99447b5`` / v0.3.5,
audited in Cross-Pollination Workbook #359) as a dispatch decision
module.

The measured cliff (Quench receipts, M1 Max 32-core via WB #359 — NOT
reproduced on Omarchy hardware):

- Emulating the wide 16x32 per-vendor tile through shuffle-based
  blocks blew up one dense-attention kernel to 217,636 B of code,
  128 registers, and 2,928 B/thread of spill.
- The direct 8x8 block kernels replace it at 6,638 B, 100 registers,
  and 0 B/thread spill on every generation Quench verified (M1-M5),
  with 128/128 exact-match qualification cases passing, taking a
  32-core M1 Max Qwen4 35B prefill from 10.04 s to 0.98 s (512
  tokens) and 23.72 s to 3.03 s (2,048 tokens).

Policy (this module, decoupled from
``_omarchy_tile_qualification`` by accepting verdict strings):

- The 8x8 direct-block fallback exists only for the M1-M4 family
  (Apple7-Apple10 in this repository's family vocabulary). M5/M6
  parts are native-first: their wide per-vendor tier qualified live
  in Quench, so the fallback is a qualification outcome there, not a
  static policy (and M2/M3/M4 remain unverified on live hardware —
  the policy selects for them, but nothing here claims it ran).
- A group falls back to 8x8 blocks only when the qualification
  contract (``_omarchy_tile_qualification``) did NOT select the
  native tier for that group. A policy override may force the
  fallback for measurement builds, and the kill switch disables the
  fallback entirely.
- The fallback must keep the zero-spill envelope: a candidate block
  variant that spills, or exceeds the register/code-size envelope,
  is rejected and the group stays on the portable tier. Shipping a
  "faster" tier that spills is exactly the failure mode this policy
  exists to prevent.

Kill switch: ``MLX_OMARCHY_NO_BLOCK_8X8=1`` never selects the 8x8
fallback; ``MLX_OMARCHY_FORCE_BLOCK_8X8=1`` selects it wherever the
chip policy allows (measurement builds only; it cannot override a
failing qualification verdict or a non-M1-M4 chip).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = [
    "BLOCK_ROWS",
    "BLOCK_COLS",
    "EMULATED_16X32_CODE_BYTES",
    "EMULATED_16X32_REGS",
    "EMULATED_16X32_SPILL_BYTES",
    "BLOCK_8X8_CODE_BYTES",
    "BLOCK_8X8_REGS",
    "BLOCK_8X8_SPILL_BYTES",
    "FALLBACK_ARCH_MIN",
    "FALLBACK_ARCH_MAX",
    "TIER_NATIVE",
    "TIER_BLOCK_8X8",
    "TIER_PORTABLE",
    "ChipSpec",
    "BlockDispatch",
    "block_8x8_kill_switch",
    "block_8x8_force_flag",
    "is_fallback_family",
    "select_block_dispatch",
]

# Direct 8x8 block geometry.
BLOCK_ROWS = 8
BLOCK_COLS = 8

# The measured emulated-16x32 cliff these numbers exist to avoid.
EMULATED_16X32_CODE_BYTES = 217_636
EMULATED_16X32_REGS = 128
EMULATED_16X32_SPILL_BYTES = 2_928

# The direct 8x8 envelope (WB #359 receipts; verified M1-M5 in
# Quench's metal-xray numbers).
BLOCK_8X8_CODE_BYTES = 6_638
BLOCK_8X8_REGS = 100
BLOCK_8X8_SPILL_BYTES = 0

# M1-M4 = Apple7..Apple10 in this repo's family vocabulary (matching
# `_omarchy_apple_gpu_policy`'s non-NAX families). M5/M6 (NAX parts)
# stay native-first.
FALLBACK_ARCH_MIN = 7
FALLBACK_ARCH_MAX = 10

TIER_NATIVE = "native"
TIER_BLOCK_8X8 = "block-8x8"
TIER_PORTABLE = "portable"


@dataclass(frozen=True)
class ChipSpec:
    """Minimal chip inputs; everything else is policy.

    ``nax`` marks the Apple10+ NAX parts (M5/M6 in this repo's
    family vocabulary, matching ``_omarchy_apple_gpu_policy``:
    arch 10 with NAX is M5/M6, without NAX it is M4). NAX parts are
    native-first regardless of core count.
    """

    arch: int          # Apple7..Apple10 for M1..M4
    cores: int
    memory_gb: int
    nax: bool = False  # True for M5/M6 (H17/H18 NAX) parts
    name: str = ""     # informational only; never used for decisions


@dataclass(frozen=True)
class BlockDispatch:
    """One dispatch decision with its audit trail."""

    selected_tier: str
    block_rows: int | None
    block_cols: int | None
    zero_spill: bool
    reason: str


def block_8x8_kill_switch(environ: dict[str, str] | None = None) -> bool:
    """True when the 8x8 fallback must never be selected."""
    env = os.environ if environ is None else environ
    return env.get("MLX_OMARCHY_NO_BLOCK_8X8", "") == "1"


def block_8x8_force_flag(environ: dict[str, str] | None = None) -> bool:
    """True when a measurement build forces the fallback where legal."""
    env = os.environ if environ is None else environ
    return env.get("MLX_OMARCHY_FORCE_BLOCK_8X8", "") == "1"


def is_fallback_family(chip: ChipSpec) -> bool:
    """M1-M4 only: the generations the fallback policy targets.

    M5/M6 (NAX parts) are excluded even at arch 10 — their wide
    per-vendor tier qualified live in Quench, so there the 8x8 tier
    is a qualification outcome, never a static policy.
    """
    return (FALLBACK_ARCH_MIN <= chip.arch <= FALLBACK_ARCH_MAX
            and not chip.nax)


def select_block_dispatch(chip: ChipSpec,
                          qualification_tier: str,
                          spill_bytes_per_thread: int = (
                              EMULATED_16X32_SPILL_BYTES),
                          code_bytes: int = EMULATED_16X32_CODE_BYTES,
                          regs: int = EMULATED_16X32_REGS,
                          candidate_spill_bytes: int = BLOCK_8X8_SPILL_BYTES,
                          candidate_code_bytes: int = BLOCK_8X8_CODE_BYTES,
                          candidate_regs: int = BLOCK_8X8_REGS,
                          environ: dict[str, str] | None = None,
                          ) -> BlockDispatch:
    """Resolve one group's fallback decision with a full audit trail.

    ``qualification_tier`` is the tier the startup qualification
    contract selected for this group (``native``, ``block-8x8``,
    ``portable``, or ``unqualified``). The fallback triggers only
    when the active path leaves the zero-spill envelope; the
    candidate 8x8 variant must itself stay inside the envelope.
    """
    env = os.environ if environ is None else environ

    if block_8x8_kill_switch(env):
        return BlockDispatch(
            qualification_tier if qualification_tier else TIER_PORTABLE,
            None, None, False,
            "kill switch MLX_OMARCHY_NO_BLOCK_8X8 disables the fallback")

    forced = block_8x8_force_flag(env)
    active_spills = spill_bytes_per_thread > BLOCK_8X8_SPILL_BYTES
    active_breaches = (active_spills
                       or code_bytes > BLOCK_8X8_CODE_BYTES
                       or regs > BLOCK_8X8_REGS)

    if not is_fallback_family(chip):
        return BlockDispatch(
            qualification_tier, None, None, False,
            f"arch {chip.arch} is outside the M1-M4 fallback family; "
            "wide per-vendor tier stays primary (native-first)")

    if qualification_tier == TIER_NATIVE:
        if not forced:
            return BlockDispatch(
                TIER_NATIVE, None, None, not active_breaches,
                "native tier passed qualification; keeping priority")
        return BlockDispatch(
            TIER_NATIVE, None, None, not active_breaches,
            "forced flag cannot override a passing native tier")

    needs_fallback = active_breaches or forced

    if not needs_fallback:
        return BlockDispatch(
            qualification_tier, None, None, False,
            "no zero-spill envelope breach and forced fallback flag "
            "not set; keeping "
            f"{qualification_tier or 'portable'}")

    if (candidate_spill_bytes > BLOCK_8X8_SPILL_BYTES
            or candidate_code_bytes > BLOCK_8X8_CODE_BYTES
            or candidate_regs > BLOCK_8X8_REGS):
        return BlockDispatch(
            TIER_PORTABLE, None, None, False,
            "candidate block variant leaves the zero-spill envelope "
            f"(spill={candidate_spill_bytes} B, code="
            f"{candidate_code_bytes} B, regs={candidate_regs}); "
            "staying portable")

    reason = ("8x8 direct blocks: active path spills "
              f"{spill_bytes_per_thread} B/thread at {code_bytes} B "
              f"code / {regs} regs; 8x8 candidate is 0-spill at "
              f"{candidate_code_bytes} B / {candidate_regs} regs")
    return BlockDispatch(
        TIER_BLOCK_8X8, BLOCK_ROWS, BLOCK_COLS,
        candidate_spill_bytes == 0, reason)
