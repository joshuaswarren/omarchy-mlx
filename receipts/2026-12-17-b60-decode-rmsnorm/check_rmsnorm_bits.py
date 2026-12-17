#!/usr/bin/env python3
"""Bit check of the decode-sized bf16 RMSNorm kernel against the scalar kernel.

Runs mx.fast.rms_norm on random bf16 inputs (several widths, row counts 1 to 8, unit-scale, wide-range and tiny
inputs, vector weights, a row with large and tiny elements mixed) and prints a SHA-256 of the raw output bits per
case. Run it once per arm and diff:

  python3 check_rmsnorm_bits.py > dec.txt                       # default: decode kernel on Intel parts
  MLX_OMARCHY_NORM_BF16_DEC=0 python3 check_rmsnorm_bits.py > scalar.txt
  diff dec.txt scalar.txt && echo identical
"""
import hashlib

import mlx.core as mx
import numpy as np

CASES = [(1, 4096), (1, 2560), (1, 1024), (1, 8192), (1, 5120), (1, 4100), (2, 4096), (8, 4096), (3, 1000), (1, 256),
         (1, 512), (1, 300)]
rng = np.random.default_rng(4321)


def bits(arr):
    return hashlib.sha256(np.array(arr.view(mx.uint16)).tobytes()).hexdigest()[:16]


for rows, width in CASES:
    for name, scale in (("unit", 1.0), ("wide", 60.0), ("tiny", 1e-3)):
        x = mx.array(rng.standard_normal((rows, width)).astype(np.float32) * scale).astype(mx.bfloat16)
        w = mx.array(rng.standard_normal((width,)).astype(np.float32)).astype(mx.bfloat16)
        y = mx.fast.rms_norm(x, w, 1e-6)
        mx.eval(y)
        print(f"rows={rows} width={width} {name} y={bits(y)}")
mixed = np.zeros((1, 4096), dtype=np.float32)
mixed[0, ::7] = 3000.0
mixed[0, 1::5] = 1e-4
x = mx.array(mixed).astype(mx.bfloat16)
w = mx.array(rng.standard_normal((4096,)).astype(np.float32)).astype(mx.bfloat16)
y = mx.fast.rms_norm(x, w, 1e-6)
mx.eval(y)
print(f"mixed y={bits(y)}")
