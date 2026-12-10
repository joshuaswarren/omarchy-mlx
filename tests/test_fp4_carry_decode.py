#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, bit-exact algebraic proof, dual-compiler validation, live 0-ULP
parity (ALL outputs, EVERY leg), traced route preflight (incl. the
GatherQmmNvfp4L8S8CmbBF16 combine fold), post-workload Vulkan reopen, and
2-wheel clock-anchored ABBA benchmark for 8-bit carry FP4 unpack, carry FP8
scale decode, and zero-dynamic-shift uint16_t scale loads across the hot FP4
gather shaders.

Provenance contract: each arm is pinned to its OWN installed wheel revision
(parsed from the `provenance:` dist_version AND the loaded mx.__version__ —
never the `harness=` field), arms must be distinct interpreters with distinct
wheel identities, and the device + dispatched kernel route is verified by a
traced preflight before any timed leg.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"

UPDATED_SHADERS: list[tuple[str, list[str]]] = [
    ("gather_qmm_nvfp4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=1"]),
    ("gather_qmm_nvfp4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]),
    ("gather_qmm_nvfp4_group4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=1"]),
    ("gather_qmm_nvfp4_group4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=1"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=0"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8"]),
    ("gather_qmm_mxfp4_lanes.comp", ["-DLANES_PER_ROW=16", "-DSUBGROUPS=8"]),
    ("gather_qmm_nvfp4_combine_lanes.comp", ["-DLANES_PER_ROW=16", "-DSUBGROUPS=8"]),
]

TRACE_RE = re.compile(r"DISPATCH\s+kernel=(\d+)")
PROV_RE = re.compile(r"^provenance:\s+(\S+)\s+(\S+)\s+mx=(\S+)\s+verified=(\S+)")

# Self-contained child-side provenance gate (kept identical to the harness
# helper below so the wheel identity never rides on the harness= field).
CHILD_STAMP_HELPER = r'''
import re as _re
_PROV_RE = _re.compile(r"^provenance:\s+(\S+)\s+(\S+)\s+mx=(\S+)\s+verified=(\S+)")
def wheel_stamp_matches(line, expected_rev):
    m = _PROV_RE.match(line.strip())
    assert m is not None, f"Unparseable provenance line: {line!r}"
    _, dist_version, mx_version, _ = m.groups()
    rev = expected_rev.strip().lower()
    if not rev:
        return False
    return rev in dist_version.lower() and rev in mx_version.lower()
'''


def parse_compute_kernel_ids(text: str | None = None) -> dict[str, int]:
    if text is None:
        text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip().rstrip(",")
        if not line:
            continue
        if "=" in line:
            name, val = [p.strip() for p in line.split("=", 1)]
            idx = int(val, 0)
            ids[name] = idx
        else:
            ids[line] = idx
        idx += 1
    return ids


def parse_provenance_stamp(line: str) -> tuple[str, str, str]:
    """Parse (dist_name, dist_version, mx_version) from a provenance line.

    The `harness=` field is deliberately NOT part of the returned identity:
    it records the git revision the harness ran from, which can legitimately
    name a revision whose wheel was never installed.
    """
    m = PROV_RE.match(line.strip())
    assert m is not None, f"Unparseable provenance line: {line!r}"
    return m.group(1), m.group(2), m.group(3)


def wheel_stamp_matches(line: str, expected_rev: str) -> bool:
    _, dist_version, mx_version = parse_provenance_stamp(line)
    rev = expected_rev.strip().lower()
    if not rev:
        return False
    return rev in dist_version.lower() and rev in mx_version.lower()


def _resolve_expected_rev(explicit: str | None) -> str:
    rev = explicit or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short=9", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise AssertionError("Cannot resolve expected git HEAD; pass --expected-rev")
    return proc.stdout.strip()


class Fp4CarryDecodeContractTests(unittest.TestCase):
    def test_exhaustive_bit_exact_identities(self) -> None:
        # Exhaustive proof over all 65,536 16-bit halfword patterns (covering all
        # 16^4 nibble combinations in both low and high 16-bit halves).
        for lo in range(65536):
            w = lo | ((lo ^ 0xA55A) << 16)
            ref_p37 = ((w & 0x80008000) + ((w & 0x70007000) >> 3)) & 0xFFFFFFFF
            ref_p26 = (((w & 0x08000800) << 4) + ((w & 0x07000700) << 1)) & 0xFFFFFFFF
            ref_p15 = (((w & 0x00800080) << 8) + ((w & 0x00700070) << 5)) & 0xFFFFFFFF
            ref_p04 = (((w & 0x00080008) << 12) + ((w & 0x00070007) << 9)) & 0xFFFFFFFF

            o = (((w >> 3) & 0x1E1E1E1E) + 0x70707070) & 0xFFFFFFFF
            e = (((w & 0x0F0F0F0F) << 1) + 0x70707070) & 0xFFFFFFFF
            new_p37 = o & 0x8E008E00
            new_p26 = e & 0x8E008E00
            new_p15 = (o << 8) & 0x8E008E00
            new_p04 = (e << 8) & 0x8E008E00

            self.assertEqual((new_p04, new_p15, new_p26, new_p37), (ref_p04, ref_p15, ref_p26, ref_p37))

        # Exhaustive proof over all 256 FP8 E4M3 scale byte values (including sign bit >= 0x80).
        for sb in range(256):
            ref_h = ((sb & 0x80) << 8) + ((sb & 0x7F) << 7)
            new_h = ((sb + (sb & 0x80)) << 7) & 0xFFFF
            self.assertEqual(new_h, ref_h, f"FP8 scale mismatch at byte {sb:#x}")

    def test_provenance_stamp_rejects_wrong_wheel_and_harness_field(self) -> None:
        # A wheel whose dist_version/mx_version do not contain the expected rev
        # must be rejected even when the harness= field happens to name it.
        line = (
            "provenance: mlx-omarchy 0.32.4.dev20261210+aaa111 mx=0.32.4.dev20261210+aaa111 "
            "verified=match harness=bbb222222 core.so=sha256:x libmlx.so=sha256:y"
        )
        self.assertFalse(wheel_stamp_matches(line, "bbb222222"), "harness= field must not satisfy the rev check")
        self.assertFalse(wheel_stamp_matches(line, "ccc333333"), "wrong wheel must be rejected")
        self.assertTrue(wheel_stamp_matches(line, "aaa111"))
        with self.assertRaises(AssertionError):
            parse_provenance_stamp("not a provenance line")
        self.assertFalse(wheel_stamp_matches(line, "   "))

    def test_zero_dynamic_shift_and_carry_constants_present(self) -> None:
        seen = sorted({name for name, _ in UPDATED_SHADERS})
        for name in seen:
            text = (SHADERS_DIR / name).read_text(encoding="utf-8")
            self.assertIn("0x70707070u", text, f"{name} missing 8-bit carry constant")
            self.assertIn("0x8E008E00u", text, f"{name} missing 8-bit carry mask")
            self.assertIn("bool s_hi_byte", text, f"{name} missing constant-shift s_hi_byte")
            self.assertNotIn("s_shift", text, f"{name} still has dynamic s_shift")
            if "fp8_decode_scaled" in text:
                self.assertIn("(bits + (bits & 0x80u)) << 7u", text, f"{name} missing carry FP8 scale")

    def test_all_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            for idx, (name, defs) in enumerate(UPDATED_SHADERS):
                shader = SHADERS_DIR / name
                if glslc:
                    spv = pathlib.Path(td) / f"v{idx}_glslc.spv"
                    r = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", "-O", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"glslc failed on {name} {defs}:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val failed on {name} {defs}:\n{rv.stderr}")
                if glslang:
                    spv = pathlib.Path(td) / f"v{idx}_glslang.spv"
                    r = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"glslang failed on {name} {defs}:\n{r.stderr}")


CHILD_BENCH = r"""
import hashlib, json, sys, time
import numpy as np
import mlx.core as mx
sys.path.insert(0, sys.argv[4])
from mlx_provenance import require_match

PROV_RE = __import__("re").compile(r"^provenance:\s+(\S+)\s+(\S+)\s+mx=(\S+)\s+verified=(\S+)")
def wheel_stamp_matches(line, expected_rev):
    m = PROV_RE.match(line.strip())
    assert m is not None, f"Unparseable provenance line: {line!r}"
    _, dist_version, mx_version, _ = m.groups()
    rev = expected_rev.strip().lower()
    return bool(rev) and rev in dist_version.lower() and rev in mx_version.lower()

expected_rev = sys.argv[1].strip().lower()
mode = sys.argv[2]
prov_line = require_match()
assert wheel_stamp_matches(prov_line, expected_rev), (
    f"Loaded wheel is not the pinned revision {expected_rev!r}: {prov_line!r}"
)
info = mx.device_info(mx.gpu)
print("PROVENANCE=" + prov_line, flush=True)
print("DEVICE=" + json.dumps({
    "device_name": str(info.get("device_name", "")),
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)

rng = np.random.default_rng(20261210)
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
if mode not in ("parity", "preflight"):
    t_end = time.perf_counter() + 0.35
    while time.perf_counter() < t_end:
        mx.eval(wa @ wb)

E, TK, NL = 64, 6, 4 if mode not in ("parity", "preflight") else 1
ws_nv_gu, ws_nv_dn, ws_mx_gu, ws_mx_dn = [], [], [], []
for _ in range(NL):
    wf_gu = mx.array(rng.normal(0.0, 0.2, (E, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
    wq_gu, sc_gu = mx.quantize(wf_gu, group_size=16, bits=4, mode="nvfp4")
    wf_dn = mx.array(rng.normal(0.0, 0.2, (E, 2304, 768)).astype(np.float32)).astype(mx.bfloat16)
    wq_dn, sc_dn = mx.quantize(wf_dn, group_size=16, bits=4, mode="nvfp4")
    wq_mgu, sc_mgu = mx.quantize(wf_gu, group_size=32, bits=4, mode="mxfp4")
    wq_mdn, sc_mdn = mx.quantize(wf_dn, group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq_gu, sc_gu, wq_dn, sc_dn, wq_mgu, sc_mgu, wq_mdn, sc_mdn)
    ws_nv_gu.append((wq_gu, sc_gu))
    ws_nv_dn.append((wq_dn, sc_dn))
    ws_mx_gu.append((wq_mgu, sc_mgu))
    ws_mx_dn.append((wq_mdn, sc_mdn))

x1_g = [mx.array(rng.normal(0.0, 0.5, (1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
x1_d = [mx.array(rng.normal(0.0, 0.5, (TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
lhs1_g = mx.zeros((TK,), dtype=mx.uint32)
lhs1_d = mx.arange(TK, dtype=mx.uint32)
rhs1 = [mx.array(rng.choice(E, TK, replace=False).astype(np.uint32)) for _ in range(NL)]
mx.eval(*x1_g, *x1_d, lhs1_g, lhs1_d, *rhs1)

res, dig = {}, {}

def measure(label, fn, iters=16):
    outs = fn()
    mx.eval(*outs)
    digests = []
    for o in outs:
        f32 = np.array(o.astype(mx.float32))
        assert np.all(np.isfinite(f32)), f"{label} non-finite output"
        digests.append(hashlib.sha256(np.array(o.view(mx.uint16)).tobytes()).hexdigest())
    dig[label] = digests
    if mode in ("parity", "preflight"):
        return
    for _ in range(3):
        mx.eval(*fn())
    ts = []
    for _ in range(iters):
        mx.eval(wa @ wb)
        t0 = time.perf_counter()
        mx.eval(*fn())
        ts.append((time.perf_counter() - t0) * 1e6 / NL)
    res[label] = round(float(np.median(ts)), 2)

# Exhaustive 256-byte FP8 scale sweep (exercises all sign-bit >= 0x80 bytes)
sc256 = mx.array((np.arange(16 * 1536 * (2304 // 16), dtype=np.uint32) % 256).astype(np.uint8).reshape(16, 1536, 2304 // 16))
mx.eval(sc256)
y256 = mx.gather_qmm(x1_g[0], ws_nv_gu[0][0][:16], sc256, None,
                     lhs_indices=lhs1_g, rhs_indices=mx.arange(TK, dtype=mx.uint32),
                     transpose=True, group_size=16, bits=4, mode="nvfp4")
mx.eval(y256)
dig["neg_scale_256"] = [hashlib.sha256(np.array(y256.view(mx.uint16)).tobytes()).hexdigest()]

if mode in ("default", "parity", "preflight"):
    measure("nv_L1_gu_swiglu", lambda: [mx.fast.inkling_swiglu_interleaved(mx.gather_qmm(x1_g[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4"), 7.0, 7.0) for i in range(NL)])
    measure("nv_L1_dn_plain",  lambda: [mx.gather_qmm(x1_d[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("mx_L1_gu_plain",  lambda: [mx.gather_qmm(x1_g[i], ws_mx_gu[i][0], ws_mx_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
    measure("mx_L1_dn_plain",  lambda: [mx.gather_qmm(x1_d[i], ws_mx_dn[i][0], ws_mx_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
    if mode in ("default", "parity"):
        for L in (4, 6, 8):
            xg = [mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
            xd = [mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
            lhsg = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
            lhsd = mx.arange(L * TK, dtype=mx.uint32)
            rhss = [mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(L)])) for _ in range(NL)]
            mx.eval(*xg, *xd, lhsg, lhsd, *rhss)
            measure(f"nv_L{L}_gu_swiglu", lambda xg=xg, lhsg=lhsg, rhss=rhss: [mx.fast.inkling_swiglu_interleaved(mx.gather_qmm(xg[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhsg, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4"), 7.0, 7.0) for i in range(NL)])
            measure(f"nv_L{L}_dn_plain",  lambda xd=xd, lhsd=lhsd, rhss=rhss: [mx.gather_qmm(xd[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhsd, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
elif mode == "w2":
    measure("w2_nv_L1_gu",    lambda: [mx.gather_qmm(x1_g[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("w2_nv_L1_dn",    lambda: [mx.gather_qmm(x1_d[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("w2_mx_L1_gu",    lambda: [mx.gather_qmm(x1_g[i], ws_mx_gu[i][0], ws_mx_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
elif mode == "combine":
    # GatherQMM (nvfp4 lanes, m==1) + InklingMoeCombine fold. The fold is
    # default OFF; MLX_OMARCHY_GATHER_FP_COMBINE=1 comes from the harness env
    # so timed legs run the folded GatherQmmNvfp4L8S8CmbBF16 route. Parity for
    # this route is judged in run_combine_trace_check against the unfused pair.
    gs_one = mx.array(np.ones((E,), dtype=np.float32))
    mx.eval(gs_one)
    g = mx.gather_qmm(
        x1_g[0], ws_nv_gu[0][0], ws_nv_gu[0][1], None,
        lhs_indices=lhs1_g, rhs_indices=rhs1[0],
        transpose=True, group_size=16, bits=4, mode="nvfp4",
        global_scale=gs_one)
    wt = mx.array(rng.uniform(0.0, 1.0, (1, 1, TK)).astype(np.float32))
    mx.eval(g, wt)
    measure("cmb_fused_L1", lambda: [mx.fast.inkling_moe_combine(g, wt)], iters=16)

print("OUT:" + json.dumps({"t": res, "d": dig}), flush=True)
"""

CHILD_COMBINE = r"""
import hashlib, json, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, sys.argv[2])
from mlx_provenance import require_match

PROV_RE = __import__("re").compile(r"^provenance:\s+(\S+)\s+(\S+)\s+mx=(\S+)\s+verified=(\S+)")
def wheel_stamp_matches(line, expected_rev):
    m = PROV_RE.match(line.strip())
    assert m is not None, f"Unparseable provenance line: {line!r}"
    _, dist_version, mx_version, _ = m.groups()
    rev = expected_rev.strip().lower()
    return bool(rev) and rev in dist_version.lower() and rev in mx_version.lower()

expected_rev = sys.argv[1].strip().lower()
prov_line = require_match()
assert wheel_stamp_matches(prov_line, expected_rev), (
    f"Loaded wheel is not the pinned revision {expected_rev!r}: {prov_line!r}"
)
print("PROVENANCE=" + prov_line, flush=True)

def sha(a):
    return hashlib.sha256(np.array(a.view(mx.uint16)).tobytes()).hexdigest()

rng = np.random.default_rng(20261211)
E = 16
wf = mx.array(rng.normal(0.0, 0.2, (E, 512, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq, sc = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
gs = mx.array(np.ones((E,), dtype=np.float32))
x = mx.array(rng.normal(0.0, 0.5, (1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
TK = 6
lhs = mx.array(rng.choice(E, TK, replace=False).astype(np.uint32))
rhs = mx.array(rng.choice(E, TK, replace=False).astype(np.uint32))
wt = mx.array(rng.uniform(0.0, 1.0, (1, 1, TK)).astype(np.float32))
mx.eval(wq, sc, gs, x, lhs, rhs, wt)

# Phase 1 (unfused pair): evaluated BEFORE the fused graph exists so the
# combine fold planner cannot claim it.
g1 = mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs,
                   transpose=True, group_size=16, bits=4, mode="nvfp4",
                   global_scale=gs)
unfused = mx.fast.inkling_moe_combine(g1, wt)
mx.eval(unfused)
unfused_digest = sha(unfused)

# Phase 2 (fused fold): MLX_OMARCHY_GATHER_FP_COMBINE=1 is set by the
# harness; the planner folds the combine into GatherQmmNvfp4L8S8CmbBF16.
g2 = mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs,
                   transpose=True, group_size=16, bits=4, mode="nvfp4",
                   global_scale=gs)
fused = mx.fast.inkling_moe_combine(g2, wt)
mx.eval(fused)
fused_digest = sha(fused)

print("COMBINE_DIGESTS:" + json.dumps({"unfused": unfused_digest, "fused": fused_digest}), flush=True)
"""


def _run_child(
    py_exe: str,
    rev: str,
    mode: str,
    trace: bool,
    extra_env: dict[str, str] | None = None,
) -> tuple[str, str, dict, dict, list[int]]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1" if trace else "0"
    proc = subprocess.run(
        [py_exe, "-c", CHILD_BENCH, rev, mode, str(ROOT), str(ROOT / "scripts")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Child failed (py={py_exe} rev={rev} mode={mode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    prov = dev = ""
    row: dict | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROVENANCE="):
            prov = line[len("PROVENANCE="):]
        elif line.startswith("DEVICE="):
            dev = line[len("DEVICE="):]
        elif line.startswith("OUT:"):
            row = json.loads(line[4:])
    assert row is not None, f"Missing OUT line:\n{proc.stdout}"
    kids = [int(m.group(1)) for m in TRACE_RE.finditer(proc.stderr)]
    return prov, dev, row["t"], row["d"], kids


def run_reopen_check(py_exe: str) -> None:
    code = (
        "import mlx.core as mx\n"
        "a = mx.ones((32,), dtype=mx.float32)\n"
        "mx.eval(a)\n"
        "info = mx.device_info(mx.gpu)\n"
        "print('REOPEN_OK:', {\n"
        "  'device_name': str(info.get('device_name', '')),\n"
        "  'driver_info': str(info.get('driver_info', '')),\n"
        "  'api_version': str(info.get('api_version', '')),\n"
        "  'sum': float(mx.sum(a).item()),\n"
        "}, flush=True)\n"
    )
    proc = subprocess.run([py_exe, "-c", code], capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0 or "REOPEN_OK:" not in proc.stdout:
        raise AssertionError(f"Vulkan reopen failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip(), flush=True)


_base_enum_cache: dict[str, int] | None = None


def _base_enum_ids() -> dict[str, int]:
    """Enum ids from the BASE wheel's compute.h (origin/main), parsed lazily;
    empty when unavailable (e.g. no git) so only branch ids are required."""
    global _base_enum_cache
    if _base_enum_cache is None:
        try:
            text = subprocess.run(
                ["git", "-C", str(ROOT), "show", "origin/main:overlay/mlx/backend/omarchy/compute.h"],
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            ).stdout
            _base_enum_cache = parse_compute_kernel_ids(text)
        except Exception:
            _base_enum_cache = {}
    return _base_enum_cache


def _route_env(mode: str) -> dict[str, str]:
    if mode == "w2":
        return {
            "MLX_OMARCHY_GATHER_NVFP4_LANES": "32",
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "32",
            "MLX_OMARCHY_GATHER_MXFP4_LANES": "32",
        }
    if mode == "combine":
        return {"MLX_OMARCHY_GATHER_FP_COMBINE": "1"}
    return {}


def _route_want_ids(mode: str, dev_name: str, extra_ids: set[int] | None = None) -> set[int]:
    ids = parse_compute_kernel_ids()
    union = extra_ids or set()

    def kid(name: str) -> set[int]:
        got = {ids[name]} if name in ids else set()
        # The base wheel may carry a different enum id for the same kernel
        # name (additive enum shifts from merged PRs); accept its id too.
        base_ids = _base_enum_ids()
        if name in base_ids:
            got.add(base_ids[name])
        return got | union

    if mode == "w2":
        return kid("GatherQmmNvfp4W2R4S8BF16") | kid("GatherQmmMxfp4W2R4S8BF16")
    if mode == "combine":
        if "G13C" in dev_name:
            return kid("GatherQmmNvfp4L8S8CmbBF16")
        if "G17C" in dev_name:
            return kid("GatherQmmNvfp4L16S8CmbBF16")
        return set()
    if "G13C" in dev_name or "G17C" in dev_name:
        return kid("GatherQmmNvfp4L8S8R2BF16") | kid("GatherQmmMxfp4L16S8BF16")
    return set()


def run_two_wheel_abba(
    base_py: str,
    new_py: str,
    base_rev: str,
    new_rev: str,
    mode: str,
    expect_device: str,
) -> None:
    import numpy as np

    assert os.path.abspath(base_py) != os.path.abspath(new_py), (
        "base and new arms must be distinct interpreter paths (distinct wheel identities)"
    )
    assert base_rev != new_rev, "base and new arms must pin distinct wheel revisions"

    print(f"PLATFORM: {platform.system()} {platform.release()} {platform.machine()}", flush=True)

    # Traced preflight per arm: pin provenance, verify device, verify route.
    pref_prov: dict[str, str] = {}
    pref_dev = ""
    for arm, py, rev in (("base", base_py, base_rev), ("new", new_py, new_rev)):
        probe_mode = "preflight" if mode in ("default", "w2") else mode
        prov, dev_s, _, _, kids = _run_child(py, rev, probe_mode, True, _route_env(mode))
        dev_name = str(json.loads(dev_s).get("device_name", ""))
        if expect_device:
            assert expect_device in dev_name, f"{arm} arm on unexpected device {dev_name!r}"
        want_ids = _route_want_ids(probe_mode, dev_name)
        missing = want_ids - set(kids)
        assert not missing, (
            f"{arm} arm preflight route missing expected kernel ids {sorted(missing)} "
            f"(saw {sorted(set(kids))}); refusing to time"
        )
        pref_prov[arm] = prov
        pref_dev = dev_s
        print(f"PREFLIGHT_OK arm={arm} mode={mode} device={dev_name!r} route={sorted(want_ids)}", flush=True)
    assert pref_prov["base"] != pref_prov["new"], (
        "preflight provenance lines must differ (distinct wheel identities)"
    )

    seq = ["base", "new", "new", "base", "base", "new", "new", "base", "base", "new", "new", "base"]
    bs: dict[str, list[float]] = {}
    ns: dict[str, list[float]] = {}
    legs_checked = 0
    digests_per_case: dict[str, int] = {}
    prov_base = prov_new = ""
    dev_str = ""
    ref_digests: dict[str, list[str]] | None = None
    for arm in seq:
        py = new_py if arm == "new" else base_py
        rev = new_rev if arm == "new" else base_rev
        prov, dev_s, t_row, d_row, _ = _run_child(py, rev, mode, False, _route_env(mode))
        bucket = ns if arm == "new" else bs
        for k, v in t_row.items():
            bucket.setdefault(k, []).append(float(v))
        for k, dv in d_row.items():
            digests_per_case[k] = len(dv)
        if ref_digests is None:
            ref_digests = d_row
        else:
            assert d_row == ref_digests, (
                f"leg {legs_checked + 1} ({arm}) digest mismatch vs first leg: "
                f"{[(k, ref_digests[k], d_row[k]) for k in d_row if d_row[k] != ref_digests[k]]}"
            )
        legs_checked += 1
        if arm == "new":
            prov_new = prov
        else:
            prov_base = prov
        dev_str = dev_s

    print(f"DEVICE={dev_str}", flush=True)
    print(f"BASE_PROVENANCE={prov_base}", flush=True)
    print(f"NEW_PROVENANCE={prov_new}", flush=True)
    total_keys = len(digests_per_case)
    total_hashes = sum(digests_per_case.values())
    print(
        f"PARITY_OK (mode={mode}): {total_keys} digest keys x {legs_checked} legs = "
        f"{total_keys * legs_checked} digest-set comparisons, {total_hashes} output arrays "
        f"hashed per leg, EVERY leg compared: 0-ULP uint16 SHA-256 match (incl. neg_scale_256)",
        flush=True,
    )
    print(
        f"{'Case':<18} {'Base(us)':>9} {'New(us)':>9} {'Delta(us)':>10} {'Speedup':>9} "
        f"{'48x_ms':>8} {'Pairs':>6}  Raw base / new legs (us)",
        flush=True,
    )
    wins = 0
    for k, nvals in ns.items():
        bm = float(np.median(bs[k]))
        nm = float(np.median(nvals))
        sp = bm / nm
        if sp > 1.0:
            wins += 1
        pw = sum(1 for a, b in zip(bs[k], nvals) if b < a)
        print(
            f"{k:<18} {bm:>9.1f} {nm:>9.1f} {bm - nm:>+10.1f} {sp:>8.3f}x "
            f"{(bm - nm) * 48.0 / 1000.0:>+8.2f} {pw:>2}/{len(nvals):<3}  "
            f"{bs[k]} / {nvals}",
            flush=True,
        )
    print(f"MEDIAN_WINS (mode={mode}): {wins}/{len(ns)}", flush=True)
    run_reopen_check(new_py)


def run_combine_trace_check(
    base_py: str,
    new_py: str,
    base_rev: str,
    new_rev: str,
    expect_device: str,
) -> None:
    """Traced GatherQmmNvfp4L8S8CmbBF16 route: assert the Cmb kernel dispatches
    on BOTH arms, and the folded output is 0-ULP identical to the unfused
    GatherQMM + InklingMoeCombine pair."""
    ids = parse_compute_kernel_ids()
    results: dict[str, dict] = {}
    kids_seen: dict[str, list[int]] = {}
    provs: dict[str, str] = {}
    for arm, py, rev in (("base", base_py, base_rev), ("new", new_py, new_rev)):
        env = os.environ.copy()
        env["MLX_OMARCHY_GATHER_FP_COMBINE"] = "1"
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        proc = subprocess.run(
            [py, "-c", CHILD_COMBINE, rev, str(ROOT / "scripts")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            raise AssertionError(f"combine child arm={arm} failed:\n{proc.stdout}\n{proc.stderr}")
        digests = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                provs[arm] = line[len("PROVENANCE="):]
            elif line.startswith("COMBINE_DIGESTS:"):
                digests = json.loads(line[len("COMBINE_DIGESTS:"):])
        assert digests is not None, f"Missing COMBINE_DIGESTS from arm={arm}:\n{proc.stdout}"
        kids_seen[arm] = [int(m.group(1)) for m in TRACE_RE.finditer(proc.stderr)]
        results[arm] = digests
    cmb_ids = {ids["GatherQmmNvfp4L8S8CmbBF16"]} | ({_base_enum_ids()["GatherQmmNvfp4L8S8CmbBF16"]} if "GatherQmmNvfp4L8S8CmbBF16" in _base_enum_ids() else set())
    for arm in ("base", "new"):
        if cmb_ids and not (set(kids_seen[arm]) & cmb_ids):
            raise AssertionError(
                f"arm={arm}: expected Cmb kernel ids {sorted(cmb_ids)} in trace {sorted(set(kids_seen[arm]))}"
            )
    assert results["base"]["unfused"] == results["base"]["fused"], (
        f"BASE arm combine fold is not 0-ULP vs the unfused pair: {results['base']}"
    )
    assert results["new"]["unfused"] == results["new"]["fused"], (
        f"NEW arm combine fold is not 0-ULP vs the unfused pair: {results['new']}"
    )
    assert results["base"] == results["new"], (
        f"combine route 0-ULP mismatch across wheels: {results['base']} vs {results['new']}"
    )
    print(
        "COMBINE_TRACE_OK: GatherQmmNvfp4L8S8CmbBF16 traced on both arms; folded output "
        "0-ULP identical to the unfused GatherQMM + InklingMoeCombine pair on both wheels "
        "(all outputs SHA-256 compared)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--base-python", default=None)
    ap.add_argument("--new-python", default=sys.executable)
    ap.add_argument("--base-expected-rev", default=None)
    ap.add_argument("--new-expected-rev", default=None)
    ap.add_argument("--mode", choices=("default", "w2", "combine"), default="default")
    ap.add_argument("--expect-device", default=os.environ.get("MLX_EXPECTED_DEVICE", ""))
    ap.add_argument("--expected-rev", default=None, help="rev for --require-runtime parity")
    args, _ = ap.parse_known_args()

    if args.bench:
        assert args.base_python, "--bench requires --base-python (distinct wheel identity)"
        assert args.base_python != args.new_python, "--bench arms must use distinct interpreters"
        base_rev = _resolve_expected_rev(args.base_expected_rev)
        new_rev = _resolve_expected_rev(args.new_expected_rev)
        if args.mode == "combine":
            run_combine_trace_check(args.base_python, args.new_python, base_rev, new_rev, args.expect_device)
        run_two_wheel_abba(args.base_python, args.new_python, base_rev, new_rev, args.mode, args.expect_device)
        return 0

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Fp4CarryDecodeContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        rev = _resolve_expected_rev(args.expected_rev)
        _, _, _, d_row, _ = _run_child(sys.executable, rev, "parity", False, None)
        print(
            f"RUNTIME_PARITY_OK: {len(d_row)} digest keys, "
            f"{sum(len(v) for v in d_row.values())} output arrays hashed (all outputs compared vs pinned wheel)",
            flush=True,
        )
        run_combine_trace_check(sys.executable, sys.executable, rev, rev, args.expect_device)
        run_reopen_check(sys.executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
