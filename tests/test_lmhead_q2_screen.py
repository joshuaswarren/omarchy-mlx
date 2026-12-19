# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""lmhead_q2_screen produces the packed-2-bit reference scores on both paths.

The 2-bit Lloyd-Max LM-head screen (ported concept: ROCm/plasm
k_head_screen_2bit) computes scores[b, v] = x[b, :] . dequant2(w[v, :])
with (c - 1.5) * scale levels per 128-code group. It is a screening op by
contract: approximate scores feed a top-K candidate set + exact rescore.
This test pins the score semantics themselves: the GPU kernel
(LmHeadQ2ScreenF32, one lane per vocab row, no subgroup/shmem/extensions)
and the composed CPU fallback must both equal the numpy dequant+dot
reference, on multi-token inputs, a padded vocab, and validation refusals.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
CMAKE = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"
PREPARE = ROOT / "scripts" / "prepare-mlx.sh"
SHADER = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders" / "lmhead_q2_screen.comp"
PATCH = ROOT / "patches" / "mlx-fast-lmhead-q2-screen.patch"

_KERNEL_ENUM = re.compile(
    r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", re.DOTALL)
_KERNEL_NAMES = re.compile(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", re.MULTILINE)


def _compute_kernel_enum_body(text: str) -> str:
    m = _KERNEL_ENUM.search(text)
    assert m is not None, "ComputeKernel enum block missing"
    return m.group(1)


def test_kernel_is_registered_end_to_end():
    body = _compute_kernel_enum_body(COMPUTE_H.read_text())
    names = _KERNEL_NAMES.findall(body)
    assert "LmHeadQ2ScreenF32" in names
    assert "omarchy_shader(lmhead_q2_screen" in CMAKE.read_text()
    prepare = PREPARE.read_text()
    assert "mlx-fast-lmhead-q2-screen.patch" in prepare
    # Must apply after greedy-high-bits: the hunks anchor on its additions.
    assert prepare.index("mlx-fast-greedy-high-bits.patch") < prepare.index(
        "mlx-fast-lmhead-q2-screen.patch")
    assert PATCH.exists()
    assert "#extension GL_EXT_shader_16bit_storage" not in SHADER.read_text()


def kernel_id(name):
    names = _KERNEL_NAMES.findall(_compute_kernel_enum_body(COMPUTE_H.read_text()))
    return names.index(name)


CHILD = r"""
import json
import mlx.core as mx
import numpy as np
from mlx_provenance import installed_provenance, provenance_line

print(provenance_line(installed_provenance()), flush=True)
if not hasattr(mx.fast, "lmhead_q2_screen"):
    print("JSON:" + json.dumps({"skip": "this build has no lmhead_q2_screen"}))
    raise SystemExit(0)
try:
    mx.eval(mx.zeros(1, stream=mx.gpu))
    have_gpu = True
except Exception:
    have_gpu = False

rng = np.random.default_rng(12037)


def pack2(W):
    # Nearest-level 2-bit pack, (c - 1.5) * scale, 128-code groups.
    V, K = W.shape
    G = K // 128
    codes = np.zeros((V, K // 16), np.uint32)
    scales = np.zeros((V, G), np.float32)
    for v in range(V):
        for g in range(G):
            blk = W[v, g * 128:(g + 1) * 128]
            s = float(np.abs(blk).max() / 1.5) or 1.0
            scales[v, g] = s
            c = np.clip(np.round(blk / s + 1.5), 0, 3).astype(np.uint32)
            for k in range(128):
                codes[v, (g * 128 + k) // 16] |= c[k] << ((k % 16) * 2)
    return codes, scales


def ref_scores(x, codes, scales):
    # dequant to f64 then x @ dq.T - the exact reference both paths must hit.
    V = codes.shape[0]
    K = scales.shape[1] * 128
    dq = np.zeros((V, K), np.float64)
    for k in range(K):
        c = (codes[:, k // 16] >> ((k % 16) * 2)) & 3
        dq[:, k] = (c.astype(np.float64) - 1.5) * scales[:, k // 128]
    return np.asarray(x, np.float64) @ dq.T


def run_case(B, V, K):
    W = rng.standard_normal((V, K)).astype(np.float32)
    codes, scales = pack2(W)
    x = rng.standard_normal((B, K)).astype(np.float32)
    want = ref_scores(x, codes, scales)
    outs = {}
    for name, stream in (("gpu", mx.gpu), ("cpu", mx.cpu)):
        if name == "gpu" and not have_gpu:
            continue
        got = mx.fast.lmhead_q2_screen(
            mx.array(x), mx.array(codes), mx.array(scales), stream=stream)
        mx.eval(got)
        outs[name] = np.asarray(got, np.float64)
    res = {"B": B, "V": V, "K": K}
    for name, got in outs.items():
        err = float(np.abs(got - want).max())
        res[name + "_maxerr"] = err
        res[name + "_close"] = bool(err < 5e-3)
    return res


cases = [
    run_case(1, 300, 2304),     # decode row, Inkling-ish K
    run_case(4, 513, 1024),     # multi-token + padded vocab
    run_case(2, 128, 256),      # minimum two-group case
]

# Offset views must match a dense copy (GPU path uses vec4 loads).
W0 = rng.standard_normal((64, 256)).astype(np.float32)
c0, s0 = pack2(W0)
base_x = rng.standard_normal((1, 272)).astype(np.float32)
x_off = base_x[:, 5:5 + 256]
x_dense = np.asarray(base_x[:, 5:5 + 256], np.float32).copy()
want_off = ref_scores(x_dense, c0, s0)
off_path = "gpu" if have_gpu else "cpu"
got_off = mx.fast.lmhead_q2_screen(
    mx.array(x_off), mx.array(c0), mx.array(s0),
    stream=mx.gpu if have_gpu else mx.cpu)
mx.eval(got_off)
off_err = float(np.abs(np.asarray(got_off, np.float64) - want_off).max())
cases.append({"B": 1, "V": 64, "K": 256, "offset_view": True,
              off_path + "_maxerr": off_err,
              off_path + "_close": bool(off_err < 5e-3)})

# Validation refusals.
def expect_fail(fn, frag):
    try:
        fn()
    except Exception as e:
        return frag in str(e)
    return False

x = mx.array(rng.standard_normal((1, 256)).astype(np.float32))
w = mx.array(np.zeros((16, 16), np.uint32))
sc = mx.array(np.zeros((16, 2), np.float32))
bad = [
    expect_fail(lambda: mx.fast.lmhead_q2_screen(
        x.astype(mx.float16), w, sc), "float32"),
    expect_fail(lambda: mx.fast.lmhead_q2_screen(
        x, mx.array(np.zeros((16, 15), np.uint32)), sc), "K / 16"),
    expect_fail(lambda: mx.fast.lmhead_q2_screen(
        x, w, mx.array(np.zeros((15, 2), np.float32))), "w2_scales"),
    expect_fail(lambda: mx.fast.lmhead_q2_screen(
        mx.array(rng.standard_normal((1, 129)).astype(np.float32)), w, sc),
        "K % 128"),
    expect_fail(lambda: mx.fast.lmhead_q2_screen(
        mx.array(rng.standard_normal(256).astype(np.float32)).reshape(2, 8, 16),
        w, sc), "float32"),
]
print("JSON:" + json.dumps({"cases": cases, "bad": bad}))
"""


def test_lmhead_q2_screen_matches_the_packed_reference():
    pytest.importorskip("mlx.core")
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    print(next((line for line in r.stdout.splitlines() if line.startswith("provenance:")), "no-provenance"), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    if any("gpu_close" in c for c in out["cases"]):
        kid = kernel_id("LmHeadQ2ScreenF32")
        ran = len(re.findall(rf"DISPATCH kernel={kid} ", r.stderr))
        gpu_cases = sum(1 for c in out["cases"] if "gpu_close" in c)
        assert ran == gpu_cases, (
            f"LmHeadQ2ScreenF32 ran {ran} times for {gpu_cases} GPU cases")
    for case in out["cases"]:
        for name in ("gpu", "cpu"):
            if name + "_close" in case:
                assert case[name + "_close"], (
                    f"lmhead_q2_screen {name} path differs from reference: {case}")
    assert all(out["bad"]), f"validation did not refuse bad inputs: {out['bad']}"


if __name__ == "__main__":
    test_kernel_is_registered_end_to_end()
    test_lmhead_q2_screen_matches_the_packed_reference()
    print("PASS test_lmhead_q2_screen")
