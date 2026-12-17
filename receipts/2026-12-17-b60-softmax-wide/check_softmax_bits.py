#!/usr/bin/env python3
"""Bit check of the wide-row bf16 softmax kernel against the scalar kernel.

Runs mx.softmax over the last axis on random bf16 inputs (widths 513 to 4096 including non-multiples of 32,
row counts 512 and 2048, unit-scale, wide-range and tiny inputs, rows with a masked (-inf) tail and rows that are
entirely -inf except one element) and prints a SHA-256 of the raw output bits per case. Run once per arm, diff:

  python3 check_softmax_bits.py > wide.txt                       # default: wide kernel on Intel parts
  MLX_OMARCHY_SOFTMAX_SG_WIDE=0 python3 check_softmax_bits.py > scalar.txt
  diff wide.txt scalar.txt && echo identical
"""
import hashlib

import mlx.core as mx
import numpy as np

WIDTHS = [513, 600, 1000, 1008, 1024, 2032, 2048, 3000, 4000, 4096]
ROWS = [512, 2048]
rng = np.random.default_rng(777)


def bits(arr):
    return hashlib.sha256(np.array(arr.view(mx.uint16)).tobytes()).hexdigest()[:16]


for rows in ROWS:
    for width in WIDTHS:
        for name, scale in (("unit", 1.0), ("wide", 30.0), ("tiny", 1e-3)):
            x = rng.standard_normal((rows, width)).astype(np.float32) * scale
            xb = mx.array(x).astype(mx.bfloat16)
            y = mx.softmax(xb, axis=-1)
            mx.eval(y)
            print(f"rows={rows} width={width} {name} y={bits(y)}")
        # causal-style masked tails
        x = rng.standard_normal((rows, width)).astype(np.float32)
        cut = rng.integers(1, width, size=(rows, 1))
        x = np.where(np.arange(width)[None, :] < cut, x, -np.inf)
        y = mx.softmax(mx.array(x).astype(mx.bfloat16), axis=-1)
        mx.eval(y)
        print(f"rows={rows} width={width} masked y={bits(y)}")
        x = np.full((rows, width), -np.inf, dtype=np.float32)
        x[np.arange(rows), rng.integers(0, width, size=rows)] = 2.5
        y = mx.softmax(mx.array(x).astype(mx.bfloat16), axis=-1)
        mx.eval(y)
        print(f"rows={rows} width={width} single y={bits(y)}")
