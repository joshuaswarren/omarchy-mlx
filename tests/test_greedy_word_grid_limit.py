# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""A 4-bit head wider than the X grid limit keeps all of its rows.

With the 2x4 geometry and the R2S32 and R2S16 picks off, the one-row head GEMV
is an 8-column build, so N = 600000 rows would need 75000 workgroups along X,
past the 65535 a Vulkan device must accept. QuantizedMatmul must take the
64-column R2S32W2 build instead, and a two-row head must leave the 8-column rows
route for the tile path, so the rows past 524280 hold their values. The greedy
head (mx.fast.greedy_quantized_argmax) must compose into the one-row head
(stats[2] == 0) and return the planted row 599000.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

CHILD = r"""
import json
import mlx.core as mx
import numpy as np
from mlx_provenance import installed_provenance, provenance_line

print(provenance_line(installed_provenance()), flush=True)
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
x = mx.ones((K,), dtype=mx.bfloat16)
w = mx.array(words)
sc = mx.array(scales).astype(mx.bfloat16)
bi = mx.array(biases).astype(mx.bfloat16)
logits = mx.quantized_matmul(x[None], w, sc, bi, transpose=True, group_size=64, bits=4)
mx.eval(logits)
got = np.array(logits.astype(mx.float32))[0]
# x is all ones, so each row's logit is scale * sum(codes) + bias * K.
ref = (np.array(sc.astype(mx.float32))[:, 0] * codes.sum(axis=1)
       + np.array(bi.astype(mx.float32))[:, 0] * K)
tail = slice(65535 * 8, N)
tail_err = float(np.max(np.abs(got[tail] - ref[tail]) / (np.abs(ref[tail]) + 1.0)))
# Two rows: the M 2..4 rows route serves heads that fit the grid; this one must take the tile path.
rows = mx.quantized_matmul(mx.ones((2, K), dtype=mx.bfloat16), w, sc, bi, transpose=True, group_size=64, bits=4)
got2 = np.array(rows.astype(mx.float32))
rows_tail_err = float(np.max(np.abs(got2[:, tail] - ref[tail]) / (np.abs(ref[tail]) + 1.0)))
# The word route and the composed head do not read high_bits.
plane = np.zeros((N, K * 3 // 32), dtype=np.uint32)
token, stats = mx.fast.greedy_quantized_argmax(x, w, sc, bi, mx.array(plane), group_size=64, bits=4)
mx.eval(token, stats)
print("JSON:" + json.dumps({"token": int(token.item()), "stats": stats.tolist(),
                            "qmm_argmax": int(np.argmax(got)), "tail_err": tail_err,
                            "rows_tail_err": rows_tail_err}))
"""


def test_head_past_x_grid_limit_keeps_every_row():
    env = dict(os.environ, MLX_OMARCHY_QMM_GEOM="2x4", MLX_OMARCHY_LM_R2S32="0",
               MLX_OMARCHY_LM_R2S16="0",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    print(next(line for line in r.stdout.splitlines() if line.startswith("provenance:")), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    assert out["tail_err"] < 0.02, f"QuantizedMatmul dropped or changed rows past 524280: {out}"
    assert out["rows_tail_err"] < 0.02, f"the two-row head dropped or changed rows past 524280: {out}"
    assert out["qmm_argmax"] == 599000, out
    assert out["token"] == 599000, out
    assert out["stats"][2] == 0, f"the greedy head ran a GEMV past the X grid limit: {out}"


if __name__ == "__main__":
    test_head_past_x_grid_limit_keeps_every_row()
    print("PASS test_head_past_x_grid_limit_keeps_every_row")
