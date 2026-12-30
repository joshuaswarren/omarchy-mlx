# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fused pool-normalize with banked block storage (offline reference).

Ports the *shape* of Quench's fused ``pool_normalize_bank`` win
(DeeStiz/quench HEAD ``99447b5`` / v0.3.5, WB #359 receipts on an
M5 Max 48 GiB — NOT reproduced on Omarchy hardware): a 32-lane
``simd_shuffle_xor(v, 8)`` block-pooling step fused with block
normalization, writing straight into one banked buffer instead of
materializing per-dispatch pooled copies.

Quench's measured receipts for that fusion (external, WB #359):

- ``0 / 131,072`` BF16 bit diffs against the unfused path on the M5
  Max GPU kernel — external evidence this module's list-level parity
  does not reproduce or replace;
- KV + indexer memory at 131K context cut by 81.25 MiB (89.375 MiB,
  reported as 89.38, with MTP resident);
- block-pooling dispatches halved, 20 -> 10.

This module provides the offline reference: both data layouts over a
deterministic integer-domain BF16 arithmetic kernel, the parity
checker, the dispatch accounting, and the memory accounting. Read its
parity result honestly: both layouts here call the SAME three Python
functions, so the 0-diff parity proves only that the two storage
layouts share one arithmetic and one reduction order — it is NOT
evidence about any future GPU kernel. Quench's GPU-level 0-bit receipt
stays external (WB #359); a later kernel port must produce its own
bit-exact receipt, using this module only as the arithmetic and
layout reference. Nothing here has run on a GPU.

The memory-savings path: ``savings_bytes`` is a line through the
origin whose slopes are pinned one-per-receipt — 650 B/token plain,
plus 65 B/token with the MTP bank resident, one receipt point each.
It reproduces both receipt numbers exactly at 131,072 tokens by
construction and is an extrapolation aid for sizing, not an
independent measurement or a two-point fit; the helper's own buffer
accounting (``intermediate_bytes_saved``) covers only the per-row
intermediate copies this layout removes, which is the part a kernel
port can claim directly.
"""

from __future__ import annotations

import struct

__all__ = [
    "LANES",
    "POOL_XOR_MASK",
    "DISPATCHES_UNFUSED",
    "DISPATCHES_FUSED",
    "RECEIPT_CONTEXT_TOKENS",
    "RECEIPT_SAVINGS_BYTES",
    "RECEIPT_SAVINGS_MTP_BYTES",
    "BF16_ONE",
    "bf16_add",
    "bf16_div",
    "pool_row_unfused",
    "normalize_block_unfused",
    "unfused_pool_normalize",
    "fused_pool_normalize_bank",
    "parity_diffs",
    "intermediate_bytes_saved",
    "savings_bytes",
]

LANES = 32
POOL_XOR_MASK = 8

# Dispatch accounting from the WB #359 receipt.
DISPATCHES_UNFUSED = 20
DISPATCHES_FUSED = 10

RECEIPT_CONTEXT_TOKENS = 131_072
RECEIPT_SAVINGS_BYTES = 85_196_800        # exactly 81.25 MiB
RECEIPT_SAVINGS_MTP_BYTES = 93_716_480    # exactly 89.375 MiB (89.38)

BF16_ONE = 0x3F80


def _f32(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def _bf16_bits(value: float) -> int:
    word = struct.unpack(">I", struct.pack(">f", value))[0]
    hi = word >> 16
    low = word & 0xFFFF
    if low > 0x8000 or (low == 0x8000 and (hi & 1) == 1):
        hi += 1
    return hi & 0xFFFF


def bf16_add(a: int, b: int) -> int:
    """Deterministic BF16 add: exact f32 widening, one BF16 rounding."""
    return _bf16_bits(_f32(a) + _f32(b))


def bf16_div(a: int, b: int) -> int:
    """Deterministic BF16 divide: exact f32 widening, one rounding."""
    if _f32(b) == 0.0:
        raise ZeroDivisionError("bf16_div by zero")
    return _bf16_bits(_f32(a) / _f32(b))


def pool_row_unfused(row: list[int]) -> list[int]:
    """One xor-8 pooling pass over a whole number of 16-lane pairs.

    Lane ``i`` combines with lane ``i ^ POOL_XOR_MASK`` (the
    ``simd_shuffle_xor(v, 8)`` shape); a row shorter than 16 lanes
    would pair a lane with a nonexistent one 8 lanes away, so lane
    counts must be non-zero multiples of ``2 * POOL_XOR_MASK``
    (production rows are ``LANES`` = 32). The pass runs once per lane
    in the reference so the unfused path materializes a full pooled
    copy — exactly the intermediate buffer the fused path removes.
    """
    if not len(row) or len(row) % (2 * POOL_XOR_MASK):
        raise ValueError(
            "pool rows need a non-zero multiple of "
            f"{2 * POOL_XOR_MASK} lanes, got {len(row)}")
    return [bf16_add(row[i], row[i ^ POOL_XOR_MASK]) for i in
            range(len(row))]


def _block_norm(pooled: list[int]) -> int:
    """Pooled-block norm: exact sum in lane order, one BF16 step each.

    Both layouts call this same reduction over the same pooled bits,
    so the divisors are bit-identical by construction; the layouts
    differ only in where the pooled bits live.
    """
    acc = 0  # BF16 bit pattern of +0.0
    for v in pooled:
        acc = bf16_add(acc, v)
    if _f32(acc) == 0.0:
        raise ZeroDivisionError("pooled block normalizes to zero")
    return acc


def normalize_block_unfused(pooled: list[int]) -> list[int]:
    """Divide one pooled block by its pooled sum, per lane."""
    acc = _block_norm(pooled)
    return [bf16_div(v, acc) for v in pooled]


def unfused_pool_normalize(rows: list[list[int]]) -> list[list[int]]:
    """Two-dispatch shape: pooled copies materialized, then normalized.

    Every row gets its own pooled intermediate buffer (stage 1) and a
    separate normalized output block (stage 2). Dispatch count grows
    with per-row buffers; this is the layout whose intermediates the
    fused path removes.
    """
    out: list[list[int]] = []
    for row in rows:
        pooled = pool_row_unfused(row)
        out.append(normalize_block_unfused(pooled))
    return out


def fused_pool_normalize_bank(rows: list[list[int]],
                              ) -> tuple[list[int], dict[int, int]]:
    """Fused shape: pooled bits written once into ONE shared bank.

    Stage 1 pools every row straight into its banked window (no
    per-row pooled copy exists at any point). Stage 2 normalizes each
    window IN PLACE with the same reduction and division the unfused
    path uses, so the bank's final bits must equal the unfused
    outputs bit for bit while the buffer count drops from two per row
    to one shared bank. Returns the flat bank and the row->offset map.
    """
    bank: list[int] = []
    index: dict[int, int] = {}
    for row_id, row in enumerate(rows):
        index[row_id] = len(bank)
        bank.extend(pool_row_unfused(row))
    for row_id, offset in index.items():
        window = bank[offset:offset + len(rows[row_id])]
        acc = _block_norm(window)
        bank[offset:offset + len(window)] = [
            bf16_div(v, acc) for v in window]
    return bank, index


def parity_diffs(fused: list[int] | list[list[int]],
                 unfused: list[int] | list[list[int]]) -> int:
    """Count bit-level differences between the two layouts.

    The contract is ZERO diffs: the fusion changes storage, never
    arithmetic (WB #359 receipt: 0 / 131,072 BF16 bit diffs).
    """
    flat_fused = (fused if fused and isinstance(fused[0], int)
                  else [v for block in fused for v in block])  # type: ignore
    flat_unfused = (unfused if unfused and isinstance(unfused[0], int)
                    else [v for block in unfused for v in block])
    if len(flat_fused) != len(flat_unfused):
        raise ValueError("layout shapes disagree")
    return sum(1 for a, b in zip(flat_fused, flat_unfused) if a != b)


def intermediate_bytes_saved(rows: int, lanes: int = LANES,
                             dtype_bytes: int = 2) -> int:
    """Intermediates the banked layout removes, in bytes.

    The unfused shape materializes one full pooled copy per row
    (stage 1) before the normalized write (stage 2); the fused shape
    normalizes in flight into the bank and never builds it. This is
    the accounting a kernel port can claim directly — it is a subset
    of Quench's full -81.25 MiB receipt, which also folds in KV and
    indexer pool slack outside this helper's scope.
    """
    if rows < 0 or lanes <= 0 or dtype_bytes <= 0:
        raise ValueError("rows, lanes and dtype_bytes must be positive")
    return rows * lanes * dtype_bytes


def savings_bytes(context_tokens: int, mtp: bool = False) -> int:
    """Linear per-token savings model fitted to the WB #359 receipts.

    650 B/token plain, plus 65 B/token while the MTP bank stays
    resident. Reproduces the two reported M5 Max receipt points
    exactly at 131,072 tokens (81.25 MiB plain, 89.375 MiB with MTP)
    and extrapolates linearly for sizing other context lengths.
    Explicitly a model, not a measurement: it has not been validated
    on any Omarchy GPU.
    """
    if context_tokens < 0:
        raise ValueError("context_tokens must be non-negative")
    per_token = 650 + (65 if mtp else 0)
    return context_tokens * per_token
