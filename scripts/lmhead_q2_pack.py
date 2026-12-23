#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Repack a quantized LM head into the lmhead_q2_screen 2-bit layout.

Layout (matches shaders/lmhead_q2_screen.comp and the plasm
k_head_screen_2bit scheme): [V, K/16] uint32 codes, 16 codes per word,
low pair first; [V, K/128] float32 scales; dequant =
(c - 1.5) * scale, c in {0..3} - a per-group Lloyd-Max-style codebook.

Input: a .npz with 'weight' (packed affine u32 [V, K/8]), 'scales'
[V, G], 'biases' [V, G] (MLX affine q4 lm_head), or 'W' (float [V, K]).
Output: lmhead_q2.npz with 'codes' uint32 [V, K/16] and 'scales' f32
[V, K/128].

    python3 scripts/lmhead_q2_pack.py head.npz lmhead_q2.npz
    python3 scripts/lmhead_q2_pack.py --self-test
"""

import sys

import numpy as np


def dequant_affine(weight, scales, biases, group=64, bits=4):
    """MLX affine layout -> f32 [V, K]. Packs 32 // bits codes/word, LSB first."""
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported affine bitwidth: {bits} (expected 2, 4, or 8)")
    if group <= 0:
        raise ValueError(f"group size must be positive, got {group}")
    weight = np.asarray(weight, np.uint32)
    scales = np.asarray(scales, np.float32)
    biases = np.asarray(biases, np.float32)
    if weight.ndim != 2 or scales.ndim != 2 or biases.ndim != 2:
        raise ValueError("weight, scales, and biases must be 2D arrays")
    V, words = weight.shape
    per_word = 32 // bits
    mask = (1 << bits) - 1
    K = words * per_word
    if K == 0 or K % group != 0:
        raise ValueError(f"K={K} must be a positive multiple of group={group}")
    expected_groups = (V, K // group)
    if scales.shape != expected_groups or biases.shape != expected_groups:
        raise ValueError(
            f"scales {scales.shape} and biases {biases.shape} must match {expected_groups}")
    W = np.empty((V, K), np.float32)
    for k in range(K):
        c = (weight[:, k // per_word] >> ((k % per_word) * bits)) & mask
        W[:, k] = c.astype(np.float32) * scales[:, k // group] + biases[:, k // group]
    return W


def pack2(W):
    """Lloyd-Max-style nearest-level 2-bit pack, 128-code groups.

    Scale = max|w| / 1.5 so every element lands inside the codebook
    [-1.5s, 1.5s]; levels are the Lloyd-Max Gaussian points. All-zero
    blocks (or blocks whose scale underflows to f32 0) keep scale = 0.0
    so (c - 1.5) * 0.0 dequantizes to exact 0.0.
    """
    W = np.asarray(W, np.float64)
    if W.ndim != 2:
        raise ValueError(f"W must be 2D, got shape {W.shape}")
    V, K = W.shape
    if K == 0 or K % 128 != 0:
        raise ValueError(f"K={K} must be a positive multiple of 128")
    if not np.all(np.isfinite(W)):
        raise ValueError("W must contain only finite values")
    G = K // 128
    codes = np.zeros((V, K // 16), np.uint32)
    scales = np.zeros((V, G), np.float32)
    for v in range(V):
        for g in range(G):
            blk = W[v, g * 128 : (g + 1) * 128]
            s32 = np.float32(np.abs(blk).max() / 1.5)
            if s32 == 0.0:
                continue
            scales[v, g] = s32
            s = float(s32)
            c = np.clip(np.rint(blk / s + 1.5), 0, 3).astype(np.uint32)
            for k in range(128):
                codes[v, (g * 128 + k) // 16] |= c[k] << ((k % 16) * 2)
    return codes, scales


def dequant2(codes, scales):
    """Reference unpack - the exact math the shader computes (f64)."""
    codes = np.asarray(codes, np.uint32)
    scales = np.asarray(scales, np.float64)
    if codes.ndim != 2 or scales.ndim != 2:
        raise ValueError("codes and scales must be 2D arrays")
    if codes.shape[0] != scales.shape[0] or codes.shape[1] != scales.shape[1] * 8:
        raise ValueError(
            f"incompatible codes {codes.shape} and scales {scales.shape}")
    V = codes.shape[0]
    K = scales.shape[1] * 128
    W = np.empty((V, K), np.float64)
    for k in range(K):
        c = (codes[:, k // 16] >> ((k % 16) * 2)) & 3
        W[:, k] = (c.astype(np.float64) - 1.5) * scales[:, k // 128]
    return W


def self_test():
    rng = np.random.default_rng(12902)
    for V, K in ((64, 2304), (513, 1024), (16, 256)):
        W = rng.standard_normal((V, K)).astype(np.float32)
        codes, scales = pack2(W)
        assert codes.shape == (V, K // 16)
        assert scales.shape == (V, K // 128)
        W2 = dequant2(codes, scales)
        assert W2.shape == W.shape
        # Deterministic bound: nearest-level pack keeps |W2 - W| <= 0.5*s
        # per element (levels are 1.0 apart, max|w| == 1.5s by construction).
        err = np.abs(W2 - W)
        for g in range(K // 128):
            assert err[:, g * 128:(g + 1) * 128].max() <= 0.5 * scales[:, g].max() + 1e-6
        # Screening sanity: score error stays well under the weight spread.
        x = rng.standard_normal(K)
        s_true, s_scr = W @ x, W2 @ x
        assert np.abs(s_scr - s_true).max() < np.abs(s_true).max()
    print("self-test OK: pack/dequant shapes + deterministic error bound")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[0])
        print("usage: lmhead_q2_pack.py <in.npz> <out.npz> | --self-test")
        sys.exit(2)
    with np.load(sys.argv[1]) as src:
        if "W" in src:
            W = src["W"].astype(np.float32)
        else:
            W = dequant_affine(
                src["weight"], src["scales"], src["biases"],
                group=int(src["group_size"]) if "group_size" in src else 64,
                bits=int(src["bits"]) if "bits" in src else 4)
    codes, scales = pack2(W)
    np.savez(sys.argv[2], codes=codes, scales=scales)
    print(f"packed {W.shape} -> codes {codes.shape} scales {scales.shape} "
          f"({codes.nbytes + scales.nbytes} bytes)")


if __name__ == "__main__":
    main()
