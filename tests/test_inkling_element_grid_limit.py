# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Inkling element kernels past 65535 workgroups compute every element.

InklingSwigluInterleaved, InklingGatedMul, InklingMoeCombine, InklingRelMask and
InklingRelLogitsMask map one invocation of a 256-lane workgroup to one output
element. A 2048-token prefill gives the MoE SwiGLU 73728 workgroups, past the
65535 a Vulkan device must accept along X, and the encoder refuses such a grid
for a kernel that never reads gl_NumWorkGroups. Each kernel must cover any
element count: here each op runs once past the limit and once per chunk below
it, and the two must agree bit for bit.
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
if not hasattr(mx.fast, "inkling_swiglu_interleaved"):
    print("JSON:" + json.dumps({"skip": "this build has no Inkling fast ops"}))
    raise SystemExit(0)
rng = np.random.default_rng(2096)


def bf16(shape):
    return mx.array(rng.standard_normal(shape).astype(np.float32) * 3.0).astype(mx.bfloat16)


def bits(a):
    return np.array(a.view(mx.uint16))


def check(full, chunks, axis):
    try:
        out = full()
        mx.eval(out)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}
    ref = mx.concatenate([chunk() for chunk in chunks], axis=axis)
    mx.eval(ref)
    return {"error": None, "workgroups": -(-out.size // 256), "equal": bool(np.array_equal(bits(out), bits(ref)))}


ops = {}
gu = bf16((2048, 8, 2 * 1152))
swiglu = lambda a: mx.fast.inkling_swiglu_interleaved(a, 4.0, 25.0)
ops["swiglu"] = check(lambda: swiglu(gu), [lambda: swiglu(gu[:1024]), lambda: swiglu(gu[1024:])], 0)
x, g = bf16((1, 6144, 3072)), bf16((1, 6144, 3072))
ops["gated_mul"] = check(lambda: mx.fast.inkling_gated_mul(x, g),
                         [lambda: mx.fast.inkling_gated_mul(x[:, :3072], g[:, :3072]),
                          lambda: mx.fast.inkling_gated_mul(x[:, 3072:], g[:, 3072:])], 1)
e = bf16((8192, 2, 2304))
w = mx.array(rng.random((8192, 2)).astype(np.float32))
ops["moe_combine"] = check(lambda: mx.fast.inkling_moe_combine(e, w),
                           [lambda: mx.fast.inkling_moe_combine(e[:4096], w[:4096]),
                            lambda: mx.fast.inkling_moe_combine(e[4096:], w[4096:])], 0)
S = 50000
pb = bf16((16, 24, 64))
rel_mask = lambda b: mx.fast.inkling_rel_mask(b, S - 16, S, 0, S, 0, False)
ops["rel_mask"] = check(lambda: rel_mask(pb), [lambda: rel_mask(pb[:, :12]), lambda: rel_mask(pb[:, 12:])], 1)
# Dr = 6 keeps the 1D kernel: the 2D route needs Dr % 4 == 0.
rs, proj = bf16((16, 24, 6)), bf16((6, 64))
rel_logits = lambda r: mx.fast.inkling_rel_logits_mask(r, proj, S - 16, S, 0, S, 0, False)
ops["rel_logits_mask"] = check(lambda: rel_logits(rs), [lambda: rel_logits(rs[:, :12]), lambda: rel_logits(rs[:, 12:])],
                               1)
print("JSON:" + json.dumps(ops))
"""


def test_inkling_element_kernels_past_x_grid_limit_cover_every_element():
    env = dict(os.environ,
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    print(next(line for line in r.stdout.splitlines() if line.startswith("provenance:")), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    for name, op in out.items():
        assert op["error"] is None, f"{name}: {op}"
        assert op["workgroups"] > 65535, f"{name} stayed under the grid limit: {op}"
        assert op["equal"], f"{name} past the grid limit differs from its chunks: {op}"


if __name__ == "__main__":
    test_inkling_element_kernels_past_x_grid_limit_cover_every_element()
    print("PASS test_inkling_element_kernels_past_x_grid_limit_cover_every_element")
