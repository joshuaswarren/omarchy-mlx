# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""inkling_conv_sdpa_decode equals the unfused decode step it replaces, bit for bit.

A sliding-attention decode token used to run inkling_qkvr_conv_norm, the rel-logits
mask, decode SDPA and InklingGatedMul one after another. inkling_conv_sdpa_decode
computes the head norm, the K/V conv and the mask of that token inside the SDPA
dispatch (SdpaDecodeSingleMsSelfNormBF16Hd128) and reads only the cache rows before
it. Its output must equal that chain, and its K and V cache rows and new conv states
must equal the head norm's, for every cache length the kernel serves, with the cache
rows as views of a larger cache, sliding windows that hide keys, rel distances past
the projection, clipped and unclipped heads, the rel row whose (r * s) * factor sits
on a bf16 rounding boundary, and the q row whose q * factor sits on a bf16 rounding
tie, which only the head norm's order of the sum of squares rounds the same way.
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


def test_conv_sdpa_model_patch_is_the_same_in_both_series():
    one = (ROOT / "patches" / "mlx-lm-inkling2-conv-sdpa.patch").read_text(encoding="utf-8")
    two = (ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-conv-sdpa.patch").read_text(encoding="utf-8")
    assert one == two


def kernel_id(name):
    body = re.search(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", COMPUTE_H.read_text(), re.S).group(1)
    names = re.findall(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", body, re.M)
    return names.index(name)


CHILD = r"""
import json
import math
import mlx.core as mx
import numpy as np
from mlx_provenance import installed_provenance, provenance_line

print(provenance_line(installed_provenance()), flush=True)
try:
    mx.eval(mx.zeros(1, stream=mx.gpu))
except Exception as error:
    print("JSON:" + json.dumps({"skip": f"no GPU: {error}"}))
    raise SystemExit(0)
if not hasattr(mx.fast, "inkling_conv_sdpa_decode"):
    print("JSON:" + json.dumps({"skip": "this build has no inkling_conv_sdpa_decode"}))
    raise SystemExit(0)
rng = np.random.default_rng(2112)
Hq, Hkv, D, Dr, CAP = 24, 8, 128, 16, 256
QK_T, REL_T, CONV, EPS, SCALE = 22.627416997969522, 8.0, 1.0 / math.sqrt(5.0), 1e-6, D ** -0.5
W = Hq * D + Hq * Dr + Hq * D + Hq + Hkv * D + Hkv * D + 8  # q, r, gate, sinks, k, v, pad


def bf16(shape, scale=1.0):
    return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)


def bits(a):
    return np.array(a.view(mx.uint16))


q_scale = mx.array(rng.uniform(0.5, 1.5, (Hq, D)).astype(np.float32)).astype(mx.bfloat16)
r_scale = mx.array(rng.uniform(0.5, 1.5, (Hq, Dr)).astype(np.float32)).astype(mx.bfloat16)
k_weight, v_weight = bf16((Hkv * D, 4, 1), 0.5), bf16((Hkv * D, 4, 1), 0.5)


def projection_row(boundary, q_tie=False):
    # One fused projection row, sliced as the model slices it: every third q and
    # rel head past its clip threshold, rel head 5 zero.
    row = rng.standard_normal(W).astype(np.float32)
    q = row[: Hq * D].reshape(Hq, D)
    q *= np.where(np.arange(Hq) % 3 == 0, 4.0, 0.05)[:, None]
    rel = row[Hq * D : Hq * D + Hq * Dr].reshape(Hq, Dr)
    rel *= np.where(np.arange(Hq) % 3 == 0, 12.0, 1.0)[:, None]
    rel[5] = 0.0
    out = bits(mx.array(row).astype(mx.bfloat16))
    if boundary:
        # Inkling-2-Mini decode step 18, head 6: (r * s) * factor of element 11
        # sits on a bf16 rounding boundary.
        out[Hq * D + 6 * Dr : Hq * D + 7 * Dr] = [
            0xBEED, 0xBFF7, 0xC00C, 0x3FA0, 0xBF87, 0x3F72, 0xBE45, 0x3F27,
            0x3F24, 0x4000, 0x3FD4, 0xC01D, 0xBF08, 0x3E8D, 0x3EB2, 0x4044]
    if q_tie:
        out[16 * D : 17 * D] = Q_TIE_ROW
    full = mx.array(out).view(mx.bfloat16)[None, None]
    o = 0
    views = {}
    for name, n in (("q", Hq * D), ("r", Hq * Dr), ("gate", Hq * D), ("sinks", Hq),
                    ("k", Hkv * D), ("v", Hkv * D)):
        views[name] = full[..., o : o + n]
        o += n
    return views


boundary_scale = bits(r_scale)
boundary_scale[6] = [0x3F29, 0x3FC9, 0x3F34, 0x4083, 0x3EE8, 0x3EE0, 0x3F8C, 0x3FA4,
                     0x3EE4, 0x3F42, 0x3EF2, 0x400B, 0x3FA6, 0x3EC4, 0xC001, 0x406A]
boundary_scale = mx.array(boundary_scale).view(mx.bfloat16)


def hex_row(text):
    return np.frombuffer(bytes.fromhex(text), dtype=">u2").astype(np.uint16)


# Inkling-2-Mini chat decode after a split prefill, cache offset 32, head 16:
# q * factor of element 1 sits on a bf16 rounding tie, so it rounds as the
# head norm rounds it only when the sum of squares adds in the head norm's order.
Q_TIE_ROW = hex_row(
    "bd81bf993fcfbfc6bfadc0213f99bf0a3fbb40434008bef53ee5c00fbfb8404bbfadbe8c3f28be1b40103f68bf3a3fa8"
    "bfebbeecbf83bfa33e91bf683fe7bf8fbd983f0fbe9c3fdc3f9d3f9c3f0d3e7c40783f6cc0023f5bbfd5bfb3bf1e3ebf"
    "bf5c40363e3ebf14bf9fbee9bedfbeb44018bed7c05dbff23e873fa7be8a3f3bbf6abed5bf40bff8bf483ff2beb23f8f"
    "c029bebdc00c3f393e1ebe4ec01c3c333dfcbf113fce3e15bec43fc23f94bec2bfd13e4fbc663ff23ebb3f78bff0bfa6"
    "3f693fa1be1fbe673eb4c0013f4a40194064bddebf003f6a3e673ba03f163f91beecbf8b3f1abe3c3f21bf1f4023becd"
    "bfc0bee94024bf3f3ff1bfb93ff9bf31")
q_tie_scale = bits(q_scale)
q_tie_scale[16] = hex_row(
    "3fa53ecb40943ecb3fba3f1b3ef33f9d3ea23fc13fe33f8d3fbc3f173ef73fe73f783f5d3f333fb03fd73e543fba3fee"
    "3fb93fe13fc53fb43fbc3fe13ff33e803f8f3fea3f563f033fb540003fee3f2b408c3fca3faa3fd73fa53f883fb73fb9"
    "3fcd40013fa93f933ee43fc53fa53fae3fc03fc6405b3fd53f7a3ea93fc63fec3f4e3ea73fb63fdd3fe93fbd3fab3fc8"
    "3f203fce3f3c3fa63fbf3fba3fcb3fa73fd03fb73fb43fef3fb53fb43fbc3fba3ee73faf400440063f1a3fda3f463fcd"
    "3f443eb93fbb3ee63f093fd33fb33fc53e9f40253fdb3fca3fbd3f9a3fed3fd13fcc3fd73edc3f083fd13f753fc83fb9"
    "3ff93fbb3fb83fd33fcc3fee3ff83f8d")
q_tie_scale = mx.array(q_tie_scale).view(mx.bfloat16)


def compare(S, window, R, boundary=False, q_tie=False):
    p = projection_row(boundary, q_tie)
    rs = boundary_scale if boundary else r_scale
    qs = q_tie_scale if q_tie else q_scale
    q4 = p["q"].reshape(1, 1, Hq, D)
    k4 = p["k"].reshape(1, 1, Hkv, D)
    v4 = p["v"].reshape(1, 1, Hkv, D)
    r4 = p["r"].reshape(1, 1, Hq, Dr)
    gate = p["gate"]
    sinks = p["sinks"].reshape(-1)
    k_state, v_state = bf16((1, 3, Hkv * D)), bf16((1, 3, Hkv * D))
    keys_cap, values_cap = bf16((1, Hkv, CAP, D), 0.1), bf16((1, Hkv, CAP, D))
    past_k = keys_cap[..., : S - 1, :]
    past_v = values_cap[..., : S - 1, :]
    if boundary:
        proj = np.zeros((Dr, R), np.float32)
        proj[11] = 1.0
        proj = mx.array(proj).astype(mx.bfloat16)
    else:
        proj = bf16((Dr, R), 0.2)
    got, got_k, got_v, got_ks, got_vs = mx.fast.inkling_conv_sdpa_decode(
        q4, qs, k4, v4, r4, rs, k_state, k_weight, v_state, v_weight, past_k, past_v,
        proj, sinks, gate, QK_T, REL_T, CONV, EPS, SCALE, window)
    qn, kn, vn, rn, kns, vns = mx.fast.inkling_qkvr_conv_norm(
        q4, qs, k4, v4, r4, rs, k_state, k_weight, v_state, v_weight, QK_T, REL_T, CONV, 1.0, EPS)
    keys = mx.concatenate([past_k, kn.transpose(0, 2, 1, 3)], axis=2)
    values = mx.concatenate([past_v, vn.transpose(0, 2, 1, 3)], axis=2)
    mask = mx.fast.inkling_rel_logits_mask(rn.squeeze(0), proj, S - 1, S, S, S, window, True)
    o = mx.fast.scaled_dot_product_attention(
        qn.transpose(0, 2, 1, 3), keys, values, scale=SCALE, mask=mask, sinks=sinks)
    o = o.transpose(0, 2, 1, 3)
    ref = mx.fast.inkling_gated_mul(o, gate.reshape(o.shape)).reshape(1, 1, -1)
    mx.eval(got, got_k, got_v, got_ks, got_vs, ref, kn, vn, kns, vns)
    g, f = bits(got), bits(ref)
    rows = [name for name, a, b in (("k", got_k, kn), ("v", got_v, vn), ("k_state", got_ks, kns),
                                     ("v_state", got_vs, vns)) if not np.array_equal(bits(a), bits(b))]
    return {"S": S, "window": window, "R": R, "boundary": boundary, "q_tie": q_tie,
            "equal": bool(np.array_equal(g, f)), "differ": int((g != f).sum()), "rows_differ": rows,
            "finite": int(np.isfinite(np.array(got.astype(mx.float32))).sum()),
            "qn_16_1": int(bits(qn).reshape(Hq, D)[16, 1])}


cases = []
for S in (2, 3, 31, 32, 33, 64, 127, 128, 129, 200, 255, 256):
    cases.append(compare(S, 1024, 1024))
cases.append(compare(200, 64, 1024))
cases.append(compare(200, 1024, 100))
cases.append(compare(48, 1024, 1024, boundary=True))
cases.append(compare(33, 1024, 1024, q_tie=True))
print("JSON:" + json.dumps({"cases": cases}))
"""


def test_conv_sdpa_decode_matches_the_unfused_step_bit_for_bit():
    pytest.importorskip("mlx.core")
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=900, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    print(next(line for line in r.stdout.splitlines() if line.startswith("provenance:")), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    fused = kernel_id("SdpaDecodeSingleMsSelfNormBF16Hd128")
    ran = len(re.findall(rf"DISPATCH kernel={fused} ", r.stderr))
    assert ran == len(out["cases"]), f"SdpaDecodeSingleMsSelfNormBF16Hd128 ran {ran} times for {len(out['cases'])} cases"
    for case in out["cases"]:
        if case["q_tie"]:
            assert case["qn_16_1"] == 0xBEB6, f"the head norm no longer rounds the q tie row to 0xbeb6: {case}"
        assert case["equal"], f"inkling_conv_sdpa_decode differs from the unfused step: {case}"
        assert not case["rows_differ"], f"the cache rows or conv states differ from the head norm's: {case}"
        assert case["finite"] == 24 * 128, f"non-finite output: {case}"


if __name__ == "__main__":
    test_conv_sdpa_model_patch_is_the_same_in_both_series()
    test_conv_sdpa_decode_matches_the_unfused_step_bit_for_bit()
    print("PASS test_inkling_conv_sdpa_decode")
