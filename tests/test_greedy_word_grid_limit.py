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
# x is all ones, so each row's logit is scale * sum(codes) + bias * K.
ref = (np.array(sc.astype(mx.float32))[:, 0] * codes.sum(axis=1)
       + np.array(bi.astype(mx.float32))[:, 0] * K)
tail = slice(65535 * 8, N)


def tail_err(got):
    return float(np.max(np.abs(got[..., tail] - ref[tail]) / (np.abs(ref[tail]) + 1.0)))


def attempt(fn):
    try:
        return fn(), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def head(rows):
    out = mx.quantized_matmul(mx.ones((rows, K), dtype=mx.bfloat16), w, sc, bi, transpose=True,
                              group_size=64, bits=4)
    return np.array(out.astype(mx.float32))


# Two rows: the M 2..4 rows route serves heads that fit the grid; this one must take the tile path.
rows, rows_error = attempt(lambda: head(2))
one, one_error = attempt(lambda: head(1)[0])


def greedy():
    # The word route and the composed head do not read high_bits.
    plane = np.zeros((N, K * 3 // 32), dtype=np.uint32)
    token, stats = mx.fast.greedy_quantized_argmax(x, w, sc, bi, mx.array(plane), group_size=64, bits=4)
    mx.eval(token, stats)
    return int(token.item()), stats.tolist()


greedy_out, greedy_error = attempt(greedy)
print("JSON:" + json.dumps({
    "rows_tail_err": None if rows is None else tail_err(rows), "rows_error": rows_error,
    "tail_err": None if one is None else tail_err(one), "qmm_argmax": None if one is None else int(np.argmax(one)),
    "one_error": one_error, "token": None if greedy_out is None else greedy_out[0],
    "stats": None if greedy_out is None else greedy_out[1], "greedy_error": greedy_error}))
"""


def run_child(**extra):
    env = dict(os.environ, MLX_OMARCHY_QMM_GEOM="2x4", MLX_OMARCHY_LM_R2S32="0",
               MLX_OMARCHY_LM_R2S16="0",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])),
               **extra)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    print(next(line for line in r.stdout.splitlines() if line.startswith("provenance:")), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    return out


def test_head_past_x_grid_limit_keeps_every_row():
    out = run_child()
    assert out["rows_error"] is None and out["one_error"] is None and out["greedy_error"] is None, out
    assert out["tail_err"] < 0.02, f"QuantizedMatmul dropped or changed rows past 524280: {out}"
    assert out["rows_tail_err"] < 0.02, f"the two-row head dropped or changed rows past 524280: {out}"
    assert out["qmm_argmax"] == 599000, out
    assert out["token"] == 599000, out
    assert out["stats"][2] == 0, f"the greedy head ran a GEMV past the X grid limit: {out}"


def test_head_past_x_grid_limit_without_a_wide_build_is_refused():
    # 256-lane workgroups admit neither R2S16 (512) nor R2S32W2 (1024): the one-row
    # head and the greedy head that composes into it must refuse, not truncate;
    # the two-row head still takes the tile path.
    out = run_child(MLX_OMARCHY_CAPS_SIM="workgroup-256")
    refusal = "one-row matvec past 65535 workgroups"
    assert out["one_error"] is not None and refusal in out["one_error"], out
    assert out["greedy_error"] is not None and refusal in out["greedy_error"], out
    assert out["rows_error"] is None and out["rows_tail_err"] < 0.02, out


if __name__ == "__main__":
    test_head_past_x_grid_limit_keeps_every_row()
    print("PASS test_head_past_x_grid_limit_keeps_every_row")
    test_head_past_x_grid_limit_without_a_wide_build_is_refused()
    print("PASS test_head_past_x_grid_limit_without_a_wide_build_is_refused")
