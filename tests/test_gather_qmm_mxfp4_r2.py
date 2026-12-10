#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, runtime parity (0-ULP vs L8 R1 + stock route vs shipped W2Group4),
post-workload Vulkan reopen, and clock-anchored repeated-routing ABBA benchmark
for GatherQmmMxfp4Group4L8S8R2BF16 (2-rows/lane prefetched MXFP4 Group4 lanes-8).

Offline checks (default):
  1. Dual-compiler (glslc -O + glslangValidator + spirv-val) compile of
     gather_qmm_mxfp4_group4_lanes.comp with -DLANES_PER_ROW=8 -DSUBGROUPS=8
     -DROWS_PER_LANE=2 (skips cleanly if neither compiler is on PATH).
  2. Enum / CMake / compute.cpp / primitives.cpp wiring, strict G13C default
     scope (stock route + R2 helper + kill-switch revert to W2Group4), and
     exact kernel ID parser verification.

Live hardware checks (--require-runtime / --bench):
  - Verifies loaded mlx-omarchy wheel provenance against --expected-rev
    (fail-closed).
  - Verifies true stock default (both MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES and
    MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2 unset) dispatches
    GatherQmmMxfp4Group4L8S8R2BF16 on Apple G13C, kill switch R2=0 reverts
    cleanly to shipped GatherQmmMxfp4W2Group4BF16 (matching within bf16
    rounding tolerance), and LANES=8 R2=0 dispatches GatherQmmMxfp4Group4L8S8BF16
    with 0-ULP bit-exact SHA-256 parity across plain GatherQMM, fused
    GatherFpSwiglu, cnt=1..4 duplicate routing, cnt>4 chunking, and odd-N tails.
  - --bench runs clock-anchored repeated-routing ABBA (default --mode stock:
    stock default R2 vs kill-switch shipped W2Group4 across 21 cases; or
    --mode r1: lanes-8 R2 vs lanes-8 R1 across 15 verify cases), plus a fresh
    subsequent-process post-workload Vulkan device reopen check.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"
COMPUTE_H = OMARCHY_DIR / "compute.h"
COMPUTE_CPP = OMARCHY_DIR / "compute.cpp"
CMAKELISTS = OMARCHY_DIR / "CMakeLists.txt"
PRIMITIVES_CPP = OMARCHY_DIR / "primitives.cpp"
G4_SHADER = SHADERS_DIR / "gather_qmm_mxfp4_group4_lanes.comp"

TRACE_RE = re.compile(r"DISPATCH\s+kernel=(\d+)")


def parse_compute_kernel_ids() -> dict[str, int]:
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


def parse_trace_kernels(stderr: str) -> list[int]:
    return [int(m.group(1)) for m in TRACE_RE.finditer(stderr)]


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


class GatherQmmMxfp4Group4R2ContractTests(unittest.TestCase):
    def test_r2_shader_compiles_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        defs = ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]
        with tempfile.TemporaryDirectory() as td:
            if glslc:
                spv = pathlib.Path(td) / "g4_r2_glslc.spv"
                r = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", "-O", *defs, str(G4_SHADER), "-o", str(spv)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                self.assertEqual(r.returncode, 0, f"glslc failed:\n{r.stderr}")
                if spirv_val:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val(glslc) failed:\n{rv.stderr}")
            if glslang:
                spv = pathlib.Path(td) / "g4_r2_glslang.spv"
                r = subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(G4_SHADER), "-o", str(spv)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                self.assertEqual(r.returncode, 0, f"glslang failed:\n{r.stderr}")
                if spirv_val:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val(glslang) failed:\n{rv.stderr}")

    def test_wiring_and_strict_g13c_default_scope(self) -> None:
        cmake = CMAKELISTS.read_text(encoding="utf-8")
        compute_h = COMPUTE_H.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP.read_text(encoding="utf-8")
        prim = PRIMITIVES_CPP.read_text(encoding="utf-8")

        self.assertIn(
            "omarchy_shader(gather_qmm_mxfp4_group4_l8s8_r2_bf16 "
            "shaders/gather_qmm_mxfp4_group4_lanes.comp "
            "-DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2)",
            cmake,
        )
        self.assertIn("GatherQmmMxfp4Group4L8S8R2BF16,", compute_h)
        self.assertIn('#include "gather_qmm_mxfp4_group4_l8s8_r2_bf16.h"', compute_cpp)
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::GatherQmmMxfp4Group4L8S8R2BF16:"), 2
        )

        # Verify strict G13C default scope for both R2 enable and stock lanes default.
        m_r2 = re.search(
            r"bool\s+mxfp4_group4_r2_enabled\([^)]*\)\s*\{(.*?)\n\}",
            prim,
            re.S,
        )
        self.assertIsNotNone(m_r2, "mxfp4_group4_r2_enabled helper missing")
        body_r2 = m_r2.group(1)
        self.assertIn("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2", body_r2)
        self.assertIn('device_name.find("G13C")', body_r2)
        for other in ("G13D", "G13G", "G14C", "G17C"):
            self.assertNotIn(other, body_r2)

        m_lanes = re.search(
            r"int\s+mxfp4_group4_lanes_default\([^)]*\)\s*\{(.*?)\n\}",
            prim,
            re.S,
        )
        self.assertIsNotNone(m_lanes, "mxfp4_group4_lanes_default helper missing")
        body_lanes = m_lanes.group(1)
        self.assertIn('device_name.find("G13G")', body_lanes)
        self.assertIn('device_name.find("G13C")', body_lanes)
        self.assertIn("mxfp4_group4_r2_enabled(device_name)", body_lanes)
        for other in ("G13D", "G14C", "G17C"):
            self.assertNotIn(other, body_lanes)

        # Both plain GatherQMM and fused GatherFpSwiglu must call both helpers.
        self.assertGreaterEqual(prim.count("mxfp4_group4_lanes_default("), 3)
        self.assertGreaterEqual(prim.count("mxfp4_group4_lanes8_kernel("), 3)

    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = parse_compute_kernel_ids()
        for name in (
            "GatherQmmExpertGroup4",
            "GatherQmmMxfp4W2Group4BF16",
            "GatherQmmMxfp4Group4L8S8BF16",
            "GatherQmmMxfp4Group4L8S8R2BF16",
        ):
            self.assertIn(name, ids)
        self.assertLess(ids["GatherQmmMxfp4Group4L8S8R2BF16"], ids["Count"])
        sample = (
            f"omarchy: DISPATCH kernel={ids['GatherQmmExpertGroup4']} wg=1\n"
            f"omarchy: DISPATCH kernel={ids['GatherQmmMxfp4Group4L8S8R2BF16']} wg=24\n"
        )
        self.assertEqual(
            parse_trace_kernels(sample),
            [ids["GatherQmmExpertGroup4"], ids["GatherQmmMxfp4Group4L8S8R2BF16"]],
        )


def _clean_mxfp4_env(
    lanes_val: str | None,
    r2_val: str | None,
    trace: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    env["MLX_OMARCHY_GATHER_QMM_FP4_GROUP4"] = "1"
    env.pop("MLX_OMARCHY_GATHER_QMM_FP4_LUT", None)
    env.pop("MLX_OMARCHY_GATHER_QMM_SUB", None)
    env.pop("MLX_OMARCHY_GATHER_QMM_DIRECT", None)
    env.pop("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2", None)
    env.pop("MLX_OMARCHY_GATHER_MXFP4_LANES", None)
    if lanes_val is None:
        env.pop("MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES", None)
    else:
        env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES"] = lanes_val
    if r2_val is None:
        env.pop("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2", None)
    else:
        env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2"] = r2_val
    if trace:
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    else:
        env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    return env


RUNTIME_CHILD = r"""
import hashlib, json, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, sys.argv[2])
from mlx_provenance import require_match

expected_rev = sys.argv[1].strip().lower()
prov_line = require_match()
mx_ver = str(getattr(mx, "__version__", "")).lower()
assert expected_rev and (expected_rev in mx_ver or expected_rev in prov_line.lower()), (
    f"Loaded wheel stamp mismatch: expected={expected_rev!r} mx={mx_ver!r} line={prov_line!r}"
)
info = mx.device_info(mx.gpu)
print("PROVENANCE=" + prov_line, flush=True)
print("DEVICE=" + json.dumps({
    "device_name": str(info.get("device_name", "")),
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)

rng = np.random.default_rng(20261210)
E = 16
wf_gu = mx.array(rng.normal(0.0, 0.25, (E, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq_gu, sc_gu = mx.quantize(wf_gu, group_size=32, bits=4, mode="mxfp4")
wf_dn = mx.array(rng.normal(0.0, 0.25, (E, 2304, 768)).astype(np.float32)).astype(mx.bfloat16)
wq_dn, sc_dn = mx.quantize(wf_dn, group_size=32, bits=4, mode="mxfp4")
wf_odd = mx.array(rng.normal(0.0, 0.25, (E, 131, 512)).astype(np.float32)).astype(mx.bfloat16)
wq_odd, sc_odd = mx.quantize(wf_odd, group_size=32, bits=4, mode="mxfp4")
mx.eval(wq_gu, sc_gu, wq_dn, sc_dn, wq_odd, sc_odd)

digests = {}
samples = {}

def run_one(name, x, wq, sc, lhs, rhs, swiglu):
    mx.eval(x, lhs, rhs)
    print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
    y = mx.gather_qmm(
        x, wq, sc, None,
        lhs_indices=lhs, rhs_indices=rhs,
        transpose=True, group_size=32, bits=4, mode="mxfp4",
    )
    if swiglu:
        y = mx.fast.inkling_swiglu_interleaved(y, 7.0, 7.0)
    mx.eval(y)
    print(f"CASE_END:{name}", file=sys.stderr, flush=True)
    f32 = np.array(y.astype(mx.float32))
    assert np.all(np.isfinite(f32)), f"{name} produced non-finite values"
    raw = np.array(y.view(mx.uint16)).tobytes()
    digests[name] = hashlib.sha256(raw).hexdigest()
    samples[name] = {
        "head": f32.ravel()[:256].tolist(),
        "scale": float(max(1e-6, np.max(np.abs(f32)))),
    }

# Duplicate expert counts 1, 2, 3, 4, and 5 (splits into 4+1).
rhs_arr = np.array(
    [0] * 5 + [1] * 4 + [2] * 3 + [3] * 2 + [4] * 1 + [5] * 4 +
    [6] * 3 + [7] * 2 + [8] * 1 + [9] * 4 + [10] * 3 + [11] * 4,
    dtype=np.uint32,
)
L, TK = 6, 6
x_g4_gu = mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
x_g4_dn = mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16)
x_g4_odd = mx.array(rng.normal(0.0, 0.5, (L, 1, 512)).astype(np.float32)).astype(mx.bfloat16)
lhs_g4_gu = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
lhs_g4_dn = mx.arange(L * TK, dtype=mx.uint32)
rhs_g4 = mx.array(rhs_arr)
run_one("g4_gu_plain", x_g4_gu, wq_gu, sc_gu, lhs_g4_gu, rhs_g4, False)
run_one("g4_gu_swiglu", x_g4_gu, wq_gu, sc_gu, lhs_g4_gu, rhs_g4, True)
run_one("g4_dn_plain", x_g4_dn, wq_dn, sc_dn, lhs_g4_dn, rhs_g4, False)
run_one("g4_oddN", x_g4_odd, wq_odd, sc_odd, lhs_g4_gu, rhs_g4, False)

# L=8 (48 indices) with heavy cnt=4 duplication.
rhs8 = mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(8)]))
x8 = mx.array(rng.normal(0.0, 0.5, (8, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
lhs8 = mx.array(np.repeat(np.arange(8, dtype=np.uint32), TK))
run_one("g4_L8_swiglu", x8, wq_gu, sc_gu, lhs8, rhs8, True)

print("DIGESTS:" + json.dumps(digests), flush=True)
print("SAMPLES:" + json.dumps(samples), flush=True)
"""


def _parse_case_traces(stderr: str) -> dict[str, list[int]]:
    traces: dict[str, list[int]] = {}
    cur: str | None = None
    for line in stderr.splitlines():
        if line.startswith("CASE_BEGIN:"):
            cur = line.split(":", 1)[1].strip()
            traces[cur] = []
        elif line.startswith("CASE_END:"):
            cur = None
        elif cur is not None:
            m = TRACE_RE.search(line)
            if m:
                traces[cur].append(int(m.group(1)))
    return traces


def _run_parity_arm(
    expected_rev: str,
    lanes_val: str | None,
    r2_val: str | None,
) -> tuple[str, dict, dict[str, str], dict[str, dict], dict[str, list[int]]]:
    env = _clean_mxfp4_env(lanes_val=lanes_val, r2_val=r2_val, trace=True)
    proc = subprocess.run(
        [sys.executable, "-c", RUNTIME_CHILD, expected_rev, str(ROOT / "scripts")],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Runtime parity child failed (lanes={lanes_val} r2={r2_val}, rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    prov_line = ""
    dev_info: dict = {}
    digests: dict[str, str] = {}
    samples: dict[str, dict] = {}
    for line in proc.stdout.splitlines():
        if line.startswith("PROVENANCE="):
            prov_line = line[len("PROVENANCE="):]
        elif line.startswith("DEVICE="):
            dev_info = json.loads(line[len("DEVICE="):])
        elif line.startswith("DIGESTS:"):
            digests = json.loads(line[len("DIGESTS:"):])
        elif line.startswith("SAMPLES:"):
            samples = json.loads(line[len("SAMPLES:"):])
    assert prov_line and digests and samples, f"Incomplete child output:\n{proc.stdout}"
    return prov_line, dev_info, digests, samples, _parse_case_traces(proc.stderr)


def run_reopen_check() -> None:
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
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or "REOPEN_OK:" not in proc.stdout:
        raise AssertionError(
            f"Post-workload Vulkan reopen failed rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print(proc.stdout.strip(), flush=True)


def run_runtime_checks(expected_rev: str) -> None:
    import numpy as np

    ids = parse_compute_kernel_ids()
    g4_p1 = ids["GatherQmmExpertGroup4"]
    g4_w2 = ids["GatherQmmMxfp4W2Group4BF16"]
    g4_r1 = ids["GatherQmmMxfp4Group4L8S8BF16"]
    g4_r2 = ids["GatherQmmMxfp4Group4L8S8R2BF16"]

    # 1. Explicit lanes=8 R1 vs R2 (0-ULP bit-exact contract on any lanes-8 GPU)
    prov_r1, dev_info, dig_r1, _, tr_r1 = _run_parity_arm(expected_rev, "8", "0")
    prov_r2, _, dig_r2, _, tr_r2 = _run_parity_arm(expected_rev, "8", "1")
    # 2. Stock unset env (both LANES and R2 unset) vs kill-switch (LANES unset, R2=0)
    _, _, dig_stock, samp_stock, tr_stock = _run_parity_arm(expected_rev, None, None)
    _, _, dig_kill, samp_kill, tr_kill = _run_parity_arm(expected_rev, None, "0")

    print(f"PROVENANCE={prov_r1}", flush=True)
    print(f"DEVICE={json.dumps(dev_info)}", flush=True)

    dev_name = str(dev_info.get("device_name", ""))
    is_g13c = "G13C" in dev_name
    is_g13g = "G13G" in dev_name

    for name in ("g4_gu_plain", "g4_gu_swiglu", "g4_dn_plain", "g4_oddN", "g4_L8_swiglu"):
        assert dig_r1[name] == dig_r2[name], f"{name}: 0-ULP mismatch R1 vs R2"
        assert tr_r1[name] == [g4_p1, g4_r1], f"{name}: R1 expected {[g4_p1, g4_r1]}, got {tr_r1[name]}"
        assert tr_r2[name] == [g4_p1, g4_r2], f"{name}: R2 expected {[g4_p1, g4_r2]}, got {tr_r2[name]}"

        if is_g13c:
            # Stock unset on G13C must dispatch GatherQmmMxfp4Group4L8S8R2BF16
            # and match R1 0-ULP bit-exact.
            assert tr_stock[name] == [g4_p1, g4_r2], (
                f"{name}: G13C stock default expected {[g4_p1, g4_r2]}, got {tr_stock[name]}"
            )
            assert dig_stock[name] == dig_r1[name], f"{name}: G13C stock default 0-ULP mismatch vs R1"
            # Kill switch R2=0 (with LANES unset) must revert cleanly to shipped W2Group4.
            assert tr_kill[name] == [g4_p1, g4_w2], (
                f"{name}: G13C R2=0 kill switch expected {[g4_p1, g4_w2]}, got {tr_kill[name]}"
            )
            diff = float(np.max(np.abs(
                np.array(samp_stock[name]["head"]) - np.array(samp_kill[name]["head"])
            )))
            tol = 8e-3 * max(samp_stock[name]["scale"], samp_kill[name]["scale"])
            assert diff <= tol, f"{name}: stock R2 vs shipped W2 max_abs={diff} > tol={tol}"
        elif is_g13g:
            assert tr_stock[name] == [g4_p1, g4_r1], (
                f"{name}: G13G stock default expected {[g4_p1, g4_r1]}, got {tr_stock[name]}"
            )
            assert tr_kill[name] == [g4_p1, g4_r1], (
                f"{name}: G13G R2=0 expected {[g4_p1, g4_r1]}, got {tr_kill[name]}"
            )
        else:
            assert tr_stock[name] == [g4_p1, g4_w2], (
                f"{name}: non-G13C/G13G stock default expected {[g4_p1, g4_w2]}, got {tr_stock[name]}"
            )

    print(
        f"RUNTIME_PARITY_PASS: 5/5 cases 0-ULP R1==R2 + stock-route verified "
        f"(P1={g4_p1} W2={g4_w2} R1={g4_r1} R2={g4_r2}, g13c={is_g13c})",
        flush=True,
    )
    run_reopen_check()


BENCH_CHILD = r"""
import json, sys, time
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
rng = np.random.default_rng(20261210)
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
t_end = time.perf_counter() + 0.35
while time.perf_counter() < t_end:
    mx.eval(wa @ wb)

res = {}

if mode != "marginal":
    E, TK, NL = 64, 6, 4
    ws_gu, ws_dn = [], []
    for _ in range(NL):
        wf_gu = mx.array(rng.normal(0.0, 0.2, (E, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
        wq_gu, sc_gu = mx.quantize(wf_gu, group_size=32, bits=4, mode="mxfp4")
        wf_dn = mx.array(rng.normal(0.0, 0.2, (E, 2304, 768)).astype(np.float32)).astype(mx.bfloat16)
        wq_dn, sc_dn = mx.quantize(wf_dn, group_size=32, bits=4, mode="mxfp4")
        mx.eval(wq_gu, sc_gu, wq_dn, sc_dn)
        ws_gu.append((wq_gu, sc_gu))
        ws_dn.append((wq_dn, sc_dn))

    def measure_multi(label, fn, iters=14):
        for _ in range(3):
            mx.eval(*fn())
        ts = []
        for _ in range(iters):
            mx.eval(wa @ wb)
            t0 = time.perf_counter()
            mx.eval(*fn())
            ts.append((time.perf_counter() - t0) * 1e6 / NL)
        res[label] = round(float(np.median(ts)), 2)

    for L in (3, 4, 5, 6, 8):
        xg = [mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        xd = [mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        lhsg = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
        lhsd = mx.arange(L * TK, dtype=mx.uint32)
        rhss = [mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(L)])) for _ in range(NL)]
        mx.eval(*xg, *xd, lhsg, lhsd, *rhss)

        measure_multi(
            f"g4_L{L}_gu_swiglu",
            lambda xg=xg, lhsg=lhsg, rhss=rhss: [
                mx.fast.inkling_swiglu_interleaved(
                    mx.gather_qmm(xg[i], ws_gu[i][0], ws_gu[i][1], None,
                                  lhs_indices=lhsg, rhs_indices=rhss[i],
                                  transpose=True, group_size=32, bits=4, mode="mxfp4"),
                    7.0, 7.0,
                )
                for i in range(NL)
            ],
        )
        measure_multi(
            f"g4_L{L}_gu_plain",
            lambda xg=xg, lhsg=lhsg, rhss=rhss: [
                mx.gather_qmm(xg[i], ws_gu[i][0], ws_gu[i][1], None,
                              lhs_indices=lhsg, rhs_indices=rhss[i],
                              transpose=True, group_size=32, bits=4, mode="mxfp4")
                for i in range(NL)
            ],
        )
        measure_multi(
            f"g4_L{L}_dn_plain",
            lambda xd=xd, lhsd=lhsd, rhss=rhss: [
                mx.gather_qmm(xd[i], ws_dn[i][0], ws_dn[i][1], None,
                              lhs_indices=lhsd, rhs_indices=rhss[i],
                              transpose=True, group_size=32, bits=4, mode="mxfp4")
                for i in range(NL)
            ],
        )

if mode in ("stock", "marginal"):
    rng2 = np.random.default_rng(99)
    iters_g = 24 if mode == "marginal" else 16
    for (tag, EG, N, K, I) in [
        ("I18_K2304_N1536", 64, 1536, 2304, 18),
        ("I32_K2048_N768",  64, 768,  2048, 32),
        ("I64_K2048_N768",  64, 768,  2048, 64),
        ("I128_K2048_N768", 64, 768,  2048, 128),
        ("I16_K768_N2304",  64, 2304, 768,  16),
        ("I128_K2304_N1536", 64, 1536, 2304, 128),
    ]:
        wf = mx.array(rng2.normal(0.0, 0.2, (EG, N, K)).astype(np.float32)).astype(mx.bfloat16)
        wq, sc = mx.quantize(wf, group_size=32, bits=4, mode="mxfp4")
        x = mx.array(rng2.normal(0.0, 0.5, (I, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        lhs = mx.arange(I, dtype=mx.uint32)
        rhs = mx.array(rng2.integers(0, 16, size=I, dtype=np.uint32))
        mx.eval(wq, sc, x, lhs, rhs)
        def run_one(x=x, wq=wq, sc=sc, lhs=lhs, rhs=rhs):
            return mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs,
                                 transpose=True, group_size=32, bits=4, mode="mxfp4")
        for _ in range(3):
            mx.eval(run_one())
        ts = []
        for _ in range(iters_g):
            mx.eval(wa @ wb)
            t0 = time.perf_counter()
            mx.eval(run_one())
            ts.append((time.perf_counter() - t0) * 1e6)
        res[tag] = round(float(np.median(ts)), 2)
print("BENCH:" + json.dumps(res), flush=True)
"""


PREFLIGHT_CHILD = r"""
import sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, sys.argv[2])
from mlx_provenance import require_match

expected_rev = sys.argv[1].strip().lower()
prov_line = require_match()
mx_ver = str(getattr(mx, "__version__", "")).lower()
assert expected_rev and (expected_rev in mx_ver or expected_rev in prov_line.lower()), (
    f"Loaded wheel stamp mismatch: expected={expected_rev!r} mx={mx_ver!r} line={prov_line!r}"
)
print("PROVENANCE=" + prov_line, flush=True)
rng = np.random.default_rng(7)
wf = mx.array(rng.normal(0.0, 0.2, (16, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq, sc = mx.quantize(wf, group_size=32, bits=4, mode="mxfp4")
x = mx.array(rng.normal(0.0, 0.5, (6, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
lhs = mx.array(np.repeat(np.arange(6, dtype=np.uint32), 6))
rhs = mx.array(np.tile(np.arange(6, dtype=np.uint32), 6))
mx.eval(wq, sc, x, lhs, rhs)
print("PRE_BEGIN", file=sys.stderr, flush=True)
y = mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs,
                  transpose=True, group_size=32, bits=4, mode="mxfp4")
mx.eval(y)
print("PRE_END", file=sys.stderr, flush=True)
"""


def _preflight_arm(
    expected_rev: str,
    lanes_val: str | None,
    r2_val: str | None,
) -> tuple[str, list[int]]:
    env = _clean_mxfp4_env(lanes_val=lanes_val, r2_val=r2_val, trace=True)
    proc = subprocess.run(
        [sys.executable, "-c", PREFLIGHT_CHILD, expected_rev, str(ROOT / "scripts")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Preflight failed (lanes={lanes_val} r2={r2_val}, rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    prov = ""
    for line in proc.stdout.splitlines():
        if line.startswith("PROVENANCE="):
            prov = line[len("PROVENANCE="):]
    inside = False
    kids: list[int] = []
    for line in proc.stderr.splitlines():
        if line.strip() == "PRE_BEGIN":
            inside = True
        elif line.strip() == "PRE_END":
            inside = False
        elif inside:
            m = TRACE_RE.search(line)
            if m:
                kids.append(int(m.group(1)))
    assert prov and kids, f"Missing preflight provenance/trace:\n{proc.stdout}\n{proc.stderr}"
    return prov, kids


def run_benchmark(expected_rev: str, mode: str) -> None:
    import numpy as np
    import platform

    ids = parse_compute_kernel_ids()
    g4_p1 = ids["GatherQmmExpertGroup4"]
    g4_w2 = ids["GatherQmmMxfp4W2Group4BF16"]
    g4_r1 = ids["GatherQmmMxfp4Group4L8S8BF16"]
    g4_r2 = ids["GatherQmmMxfp4Group4L8S8R2BF16"]

    print(f"PLATFORM: {platform.system()} {platform.release()} {platform.machine()}", flush=True)
    if shutil.which("vulkaninfo"):
        vi = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        summary = [
            l.strip() for l in vi.stdout.splitlines()
            if any(k in l for k in ("deviceName", "driverName", "driverInfo", "apiVersion"))
        ]
        if summary:
            print("VULKAN: " + " | ".join(summary[:4]), flush=True)

    if mode in ("stock", "marginal"):
        # Stock route comparison on G13C: kill-switch (LANES unset, R2=0 -> W2Group4)
        # vs stock default (LANES unset, R2 unset -> L8S8R2).
        off_lanes, off_r2, off_exp = None, "0", [g4_p1, g4_w2]
        on_lanes, on_r2, on_exp = None, None, [g4_p1, g4_r2]
        off_hdr, on_hdr = "W2_G4(us)", "StockR2(us)"
    else:
        # Lanes-8 apples-to-apples R1 vs R2 (0-ULP bit-exact).
        off_lanes, off_r2, off_exp = "8", "0", [g4_p1, g4_r1]
        on_lanes, on_r2, on_exp = "8", "1", [g4_p1, g4_r2]
        off_hdr, on_hdr = "L8_R1(us)", "L8_R2(us)"

    prov_off, tr_off = _preflight_arm(expected_rev, off_lanes, off_r2)
    prov_on, tr_on = _preflight_arm(expected_rev, on_lanes, on_r2)
    assert prov_off == prov_on, f"Provenance mismatch: {prov_off} vs {prov_on}"
    assert tr_off == off_exp, f"Preflight off trace expected {off_exp}, got {tr_off}"
    assert tr_on == on_exp, f"Preflight on trace expected {on_exp}, got {tr_on}"
    print(f"PROVENANCE={prov_on}", flush=True)
    print(f"PREFLIGHT_OK (mode={mode}): off={tr_off} on={tr_on}", flush=True)

    seq = (
        ["off", "on", "on", "off", "off", "on", "on", "off", "off", "on", "on", "off"]
        if mode == "marginal"
        else ["off", "on", "on", "off", "off", "on", "on", "off"]
    )
    off_samples: dict[str, list[float]] = {}
    on_samples: dict[str, list[float]] = {}
    for arm in seq:
        if arm == "on":
            env = _clean_mxfp4_env(lanes_val=on_lanes, r2_val=on_r2, trace=False)
        else:
            env = _clean_mxfp4_env(lanes_val=off_lanes, r2_val=off_r2, trace=False)
        proc = subprocess.run(
            [sys.executable, "-c", BENCH_CHILD, mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Bench child arm={arm} failed:\n{proc.stderr}")
        row: dict[str, float] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH:"):
                row = json.loads(line[len("BENCH:"):])
        assert row is not None, f"Missing BENCH line:\n{proc.stdout}"
        bucket = on_samples if arm == "on" else off_samples
        for k, v in row.items():
            bucket.setdefault(k, []).append(float(v))

    print(
        f"{'Case':<18} {off_hdr:>10} {on_hdr:>11} {'Delta(us)':>10} {'Speedup':>9} "
        f"{'48x_ms':>8} {'Pairs':>6}  Raw off / on legs (us)",
        flush=True,
    )
    wins = 0
    for k in on_samples:
        om = float(np.median(off_samples[k]))
        nm = float(np.median(on_samples[k]))
        sp = om / nm
        if sp > 1.0:
            wins += 1
        pw = sum(1 for a, b in zip(off_samples[k], on_samples[k]) if b < a)
        npairs = len(on_samples[k])
        print(
            f"{k:<18} {om:>10.1f} {nm:>11.1f} {om - nm:>+10.1f} {sp:>8.3f}x "
            f"{(om - nm) * 48.0 / 1000.0:>+8.2f} {pw:>2}/{npairs:<3}  "
            f"{off_samples[k]} / {on_samples[k]}",
            flush=True,
        )
    print(f"MEDIAN_WINS: {wins}/{len(on_samples)}", flush=True)
    run_reopen_check()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--mode", choices=("stock", "r1", "marginal"), default="stock")
    ap.add_argument("--expected-rev", default=None)
    args, rest = ap.parse_known_args()

    if args.bench:
        run_benchmark(_resolve_expected_rev(args.expected_rev), args.mode)
        return 0

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        GatherQmmMxfp4Group4R2ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(_resolve_expected_rev(args.expected_rev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
