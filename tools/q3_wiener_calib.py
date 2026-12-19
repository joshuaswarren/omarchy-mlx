#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Wiener + row variance-preserving (VP) scale calibration for 3-bit MLX
affine quantization, ported from llama.cpp PR #35058 (nthuat): replace the
static 3-bit block-scale fudge factors (1.0125 / 1.033) with a closed-form,
imatrix-weighted per-block Wiener gain and a row-level VP correction.

Reference semantics (ggml/src/ggml-quants.c, iq3_apply_wiener_vp_row):
  per block b, with importance weights w (the imatrix), original row x and
  3-bit dequantization xhat:
    S_xx = sum w*x*x,  S_hh = sum w*h*h,  S_xh = sum w*x*h
    skip nearly orthogonal blocks: (S_xh/S_xx)*(S_xh/S_hh) <= 0.01
    alpha_b = S_xh / S_hh                       (Wiener gain, > 0)
  row VP correction over the kept blocks:
    c_vp = clamp(sqrt(sum S_xx / sum alpha_b*S_xh), 1, 2)
      (cap at the MSE break-even c^2 - 2c = 0; typical 3-bit lands ~1.01-1.10)
  block scale *= alpha_b * c_vp (fp16 clamped to +-65504 in ggml).

Port notes (MLX affine mapping):
  * the MLX "block" is one quantization group (gs 32/64/128 at 3 bits), so
    alpha is per group where ggml had one per QK_K=256 block; the row-level
    c_vp is unchanged.
  * the calibration is STRICTLY an imatrix-path transform: every entry point
    takes the importance weights and does nothing without them. The 2-bit and
    no-imatrix paths never call it, matching the reference's gating (the
    static fudge factor is only skipped when quant_weights is present).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ORTHO_GATE = 0.01  # skip blocks with cos^2 <= 0.01 (nearly orthogonal)
VP_CAP_LOW = 1.0
VP_CAP_HIGH = 2.0  # MSE break-even: c^2 - 2c = 0 at c = 2


@dataclass
class WienerVPResult:
    """Per-group gains and the row VP correction."""

    alphas: list[float]  # one per group; 0.0 leaves that group's scale untouched
    c_vp: float          # row variance-preserving correction, in [1, 2]
    kept_groups: int     # groups that passed the orthogonality gate


def wiener_vp_row(
    x: list[float],
    xhat: list[float],
    weights: list[float],
    n_groups: int,
    group_size: int,
) -> WienerVPResult:
    """Per-group Wiener alphas + row VP correction for one quantized row.

    x: the original row, xhat: its 3-bit dequantization, weights: the
    importance weights (imatrix). Lengths must all be n_groups * group_size.
    Groups with non-positive weights are skipped (alpha 0 = scale untouched).
    """
    total = n_groups * group_size
    if not (len(x) == len(xhat) == len(weights) == total):
        raise ValueError(
            f"row length mismatch: x={len(x)} xhat={len(xhat)} "
            f"weights={len(weights)} expected={total}"
        )
    alphas = [0.0] * n_groups
    tot_sx2 = 0.0
    tot_sh2 = 0.0
    kept = 0
    for g in range(n_groups):
        base = g * group_size
        sx2 = sh2 = sxh = 0.0
        ok = True
        for j in range(base, base + group_size):
            xj = x[j]
            hj = xhat[j]
            wj = weights[j]
            if not (
                math.isfinite(xj)
                and math.isfinite(hj)
                and math.isfinite(wj)
            ):
                ok = False
                break
            w = wj if (math.isfinite(wj) and wj > 0.0) else 0.0
            sx2 += w * xj * xj
            sh2 += w * hj * hj
            sxh += w * xj * hj
        if not (ok and sx2 > 0.0 and sh2 > 0.0 and sxh > 0.0):
            continue
        # skip nearly orthogonal blocks (cos^2 <= ORTHO_GATE)
        if (sxh / sx2) * (sxh / sh2) <= ORTHO_GATE:
            continue
        alpha = sxh / sh2
        if not (math.isfinite(alpha) and alpha > 0.0):
            continue
        alphas[g] = alpha
        tot_sx2 += sx2
        tot_sh2 += alpha * sxh
        kept += 1
    c_vp = 1.0
    if tot_sx2 > 0.0 and tot_sh2 > 0.0:
        c = math.sqrt(tot_sx2 / tot_sh2)
        if math.isfinite(c) and c > 0.0:
            c_vp = min(VP_CAP_HIGH, max(VP_CAP_LOW, c))
    return WienerVPResult(alphas=alphas, c_vp=c_vp, kept_groups=kept)


def group_gains(
    x_rows: list[list[float]],
    xhat_rows: list[list[float]],
    weights: list[list[float]] | None,
    n_groups: int,
    group_size: int,
) -> list[list[float]]:
    """Per-row, per-group total gains (alpha_g * c_vp) for the Wiener + VP
    calibration. The caller multiplies BOTH the group's scale and its bias by
    the gain: MLX affine dequantizes as scale * code + bias, so scaling the
    dequantized group by g means (g*scale) * code + (g*bias) — the ggml
    reference scales the block scale d alone because the IQ3 grid has no
    additive bias.

    Rows without importance weights (weights is None or all zeros) get gain
    1.0 everywhere — the no-imatrix path is structurally unaffected, like the
    reference keeping its fudge factor when quant_weights is absent.
    """
    out: list[list[float]] = []
    for r, (x, xhat) in enumerate(zip(x_rows, xhat_rows)):
        row_w = weights[r] if weights is not None else None
        if row_w is None or all((not math.isfinite(w)) or w <= 0.0 for w in row_w):
            out.append([1.0] * n_groups)
            continue
        res = wiener_vp_row(x, xhat, row_w, n_groups, group_size)
        out.append([a * res.c_vp if a > 0.0 else 1.0 for a in res.alphas])
    return out


def quantize_row_3bit_reference(
    x: list[float], group_size: int
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """MLX-style 3-bit affine quantization of one row, in plain floats.

    Returns (codes, scales, biases) with dequant = scale * code + bias
    (MLX affine convention). The grid mirrors mx.quantize(bits=3): per group,
    scale = (max - min) / (2^3 - 1) around the group minimum.
    """
    codes: list[list[float]] = []
    scales: list[list[float]] = []
    biases: list[list[float]] = []
    n_groups = len(x) // group_size
    for g in range(n_groups):
        block = x[g * group_size : (g + 1) * group_size]
        low = min(block)
        high = max(block)
        scale = (high - low) / 7.0 if high > low else abs(high) / 7.0 or 1.0
        bias = low
        q = [max(0.0, min(7.0, float(int(round((v - low) / scale))))) for v in block]
        codes.append(q)
        scales.append([scale])
        biases.append([bias])
    return codes, scales, biases


def dequantize_row_3bit_reference(
    codes: list[list[float]],
    scales: list[list[float]],
    biases: list[list[float]],
    group_size: int,
) -> list[float]:
    out: list[float] = []
    for g, q in enumerate(codes):
        s = scales[g][0]
        b = biases[g][0]
        out.extend(s * v + b for v in q)
    return out
