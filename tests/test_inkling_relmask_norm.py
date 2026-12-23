# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""inkling_rel_logits_mask_norm equals the norm -> mask pair it replaces, bit for bit.

The decode rel-logits mask used to read r after inkling_qkvr_conv_norm normalized it,
so the mask waited a wave for the norm. inkling_rel_logits_mask_norm reads the raw r
and applies the same rel-head ScaledL2Clip itself (InklingRelLogitsMask2DNormBF16). Its
output must equal inkling_rel_logits_mask on the normed r for every decode and MTP
verify shape the model sends: strided r rows, sliding and full windows, rotating
caches, clipped, unclipped and zero rows, a tau other than 1, and a rel row whose
(r * s) * factor sits on a bf16 rounding boundary.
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


def test_relmask_norm_model_patches_are_the_same_in_both_series():
    for name in ("mlx-lm-inkling2-relmask-norm.patch", "mlx-lm-inkling2-global-relmask-norm.patch"):
        one = (ROOT / "patches" / name).read_text(encoding="utf-8")
        two = (ROOT / "patches" / "mlx-lm-0.32" / name).read_text(encoding="utf-8")
        assert one == two, name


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
if not hasattr(mx.fast, "inkling_rel_logits_mask_norm"):
    print("JSON:" + json.dumps({"skip": "this build has no inkling_rel_logits_mask_norm"}))
    raise SystemExit(0)
rng = np.random.default_rng(2105)
Hq, Hkv, D, Dr, R = 24, 8, 128, 16, 1024


def bf16(shape, scale=1.0):
    return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)


def bits(a):
    return np.array(a.view(mx.uint16))


q_scale = mx.array(rng.uniform(0.5, 1.5, (Hq, D)).astype(np.float32)).astype(mx.bfloat16)
r_scale = mx.array(rng.uniform(0.5, 1.5, (Hq, Dr)).astype(np.float32)).astype(mx.bfloat16)
k_state, v_state = bf16((1, 3, Hkv * D)), bf16((1, 3, Hkv * D))
k_weight, v_weight = bf16((Hkv * D, 4, 1), 0.5), bf16((Hkv * D, 4, 1), 0.5)
proj = bf16((Dr, R))


def rel_rows(L, strided):
    # Every third head is scaled past the clip threshold and head 5 is zero. The
    # strided rows are sliced out of one wide projection row, as the model does.
    r = rng.standard_normal((1, L, Hq, Dr)).astype(np.float32) * 2.0
    r *= np.where(np.arange(Hq) % 3 == 0, 6.0, 1.0)[None, None, :, None]
    r[:, :, 5] = 0.0
    if not strided:
        return mx.array(r).astype(mx.bfloat16)
    row = rng.standard_normal((1, L, Hq * D + Hq * Dr + 64)).astype(np.float32)
    row[..., Hq * D : Hq * D + Hq * Dr] = r.reshape(1, L, Hq * Dr)
    return mx.array(row).astype(mx.bfloat16)[..., Hq * D : Hq * D + Hq * Dr].reshape(1, L, Hq, Dr)


def boundary_row():
    # Head 6 of Inkling-2-Mini's decode step 18 (greedy, chat prompt): element 11 of
    # (r * s) * factor sits on a bf16 rounding boundary, so a kernel that computes
    # (factor * r) * s rounds it one ulp up. A one-hot proj row 11 exposes that element.
    raw = [0xBEED, 0xBFF7, 0xC00C, 0x3FA0, 0xBF87, 0x3F72, 0xBE45, 0x3F27,
           0x3F24, 0x4000, 0x3FD4, 0xC01D, 0xBF08, 0x3E8D, 0x3EB2, 0x4044]
    scale = [0x3F29, 0x3FC9, 0x3F34, 0x4083, 0x3EE8, 0x3EE0, 0x3F8C, 0x3FA4,
             0x3EE4, 0x3F42, 0x3EF2, 0x400B, 0x3FA6, 0x3EC4, 0xC001, 0x406A]
    r = bits(rel_rows(1, False))
    r[0, 0, 6] = raw
    s = bits(r_scale)
    s[6] = scale
    one_hot = np.zeros((Dr, R), np.float32)
    one_hot[11] = 1.0
    return mx.array(r).view(mx.bfloat16), mx.array(s).view(mx.bfloat16), mx.array(one_hot).astype(mx.bfloat16)


def compare(L, S, window, rot_idx, strided, tau, r=None, scale=r_scale, p=proj):
    r = rel_rows(L, strided) if r is None else r
    q = bf16((1, L, Hq, D))
    k, v = bf16((1, L, Hkv, D)), bf16((1, L, Hkv, D))
    if tau == 1.0:
        normed = mx.fast.inkling_qkvr_conv_norm(
            q, q_scale, k, v, r, scale, k_state, k_weight, v_state, v_weight,
            22.627416997969522, 8.0, 1.0 / math.sqrt(5.0), 1.0, 1e-6, L > 1)[3]
    else:
        normed = mx.fast.inkling_qkvr_norm(q, q_scale, k, v, r, scale, 22.627416997969522, 8.0, tau, 1e-6)[3]
    rot = rot_idx is not None
    args = (S - L, S, rot_idx if rot else 0, S, window, rot)
    ref = mx.fast.inkling_rel_logits_mask(normed.squeeze(0), p, *args)
    got = mx.fast.inkling_rel_logits_mask_norm(r.squeeze(0), scale, p, 8.0, tau, *args)
    mx.eval(ref, got)
    return {"L": L, "S": S, "window": window, "rot_idx": rot_idx, "strided": strided, "tau": tau,
            "equal": bool(np.array_equal(bits(ref), bits(got))),
            "finite": int(np.isfinite(np.array(got.astype(mx.float32))).sum())}


cases = []
for S in (1, 31, 32, 33, 200, 1024, 1500):
    for window in (0, 1024):
        cases.append(compare(1, S, window, None, True, 1.0))
for rot_idx in (0, 5, 1023):
    cases.append(compare(1, 1024, 1024, rot_idx, True, 1.0))
for L in (2, 7, 16):
    for S in (16, 100, 1024):
        cases.append(compare(L, S, 1024, None, True, 1.0))
cases.append(compare(1, 300, 1024, None, False, 1.0))
cases.append(compare(1, 300, 0, None, False, 1.25))
cases.append(compare(4, 300, 1024, None, False, 1.25))
cases.append(compare(1, 48, 1024, None, False, 1.0, *boundary_row()))
print("JSON:" + json.dumps({"cases": cases}))
"""


def test_relmask_norm_matches_the_norm_then_mask_pair_bit_for_bit():
    pytest.importorskip("mlx.core")
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    print(next(line for line in r.stdout.splitlines() if line.startswith("provenance:")), flush=True)
    out = json.loads(next(line[5:] for line in r.stdout.splitlines() if line.startswith("JSON:")))
    if "skip" in out:
        pytest.skip(out["skip"])
    norm_kernel = kernel_id("InklingRelLogitsMask2DNormBF16")
    ran = len(re.findall(rf"DISPATCH kernel={norm_kernel} ", r.stderr))
    assert ran == len(out["cases"]), f"InklingRelLogitsMask2DNormBF16 ran {ran} times for {len(out['cases'])} cases"
    for case in out["cases"]:
        assert case["equal"], f"inkling_rel_logits_mask_norm differs from norm -> mask: {case}"
        assert case["finite"] > 0, f"no visible key: {case}"


if __name__ == "__main__":
    test_relmask_norm_model_patches_are_the_same_in_both_series()
    test_relmask_norm_matches_the_norm_then_mask_pair_bit_for_bit()
    print("PASS test_inkling_relmask_norm")
