# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The greedy head composes when its logits GEMV would pass the X grid limit.

The word route of mx.fast.greedy_quantized_argmax runs the head GEMV that the
composed QuantizedMatmul picks. With the 2x4 geometry and the R2S32 and R2S16
picks off that is an 8-column GEMV, so N = 600000 rows would need 75000
workgroups along X, past the 65535 a Vulkan device must accept. The op must
compose instead (stats[2] == 0) and return the planted row 599000.
"""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("mlx.core")

CHILD = r"""
import json
import mlx.core as mx
import numpy as np

try:
    mx.eval(mx.zeros(1, stream=mx.gpu))
except Exception as error:
    print("JSON:" + json.dumps({"skip": f"no GPU: {error}"}))
    raise SystemExit(0)
N, K = 600000, 64
rng = np.random.default_rng(2083)
codes = rng.integers(0, 16, size=(N, K)).astype(np.uint32)
scales = rng.uniform(0.01, 0.05, size=(N, 1)).astype(np.float32)
biases = rng.uniform(-0.15, 0.15, size=(N, 1)).astype(np.float32)
codes[599000] = 15
scales[599000] = 1.0
biases[599000] = 0.0
packed = codes.reshape(N, K // 8, 8)
words = np.zeros((N, K // 8), dtype=np.uint32)
for nib in range(8):
    words |= packed[:, :, nib] << np.uint32(4 * nib)
# The word route and the composed head do not read high_bits.
plane = np.zeros((N, K * 3 // 32), dtype=np.uint32)
token, stats = mx.fast.greedy_quantized_argmax(
    mx.ones((K,), dtype=mx.bfloat16), mx.array(words), mx.array(scales).astype(mx.bfloat16),
    mx.array(biases).astype(mx.bfloat16), mx.array(plane), group_size=64, bits=4)
mx.eval(token, stats)
print("JSON:" + json.dumps({"token": int(token.item()), "stats": stats.tolist()}))
"""


def test_logits_grid_past_x_limit_composes():
    env = dict(os.environ, MLX_OMARCHY_QMM_GEOM="2x4", MLX_OMARCHY_LM_R2S32="0",
               MLX_OMARCHY_LM_R2S16="0")
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    assert out["token"] == 599000, out
    assert out["stats"][2] == 0, f"the head ran a GEMV past the X grid limit: {out}"


if __name__ == "__main__":
    test_logits_grid_past_x_limit_composes()
    print("PASS test_logits_grid_past_x_limit_composes")
