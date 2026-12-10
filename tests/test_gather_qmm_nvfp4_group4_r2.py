#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and live GPU parity tests for
GatherQmmNvfp4Group4L8S8R2BF16 (2 rows/lane + next-weight/scale prefetching
for multi-token NVFP4 MoE MTP verify, 0-ULP bit-exact to
GatherQmmNvfp4Group4L8S8BF16 and GatherQmmNvfp4L8S8R2BF16, covering both plain
GatherQMM and fused GatherQMM + InklingSwigluInterleaved)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = (
    ROOT
    / "overlay"
    / "mlx"
    / "backend"
    / "omarchy"
    / "shaders"
    / "gather_qmm_nvfp4_group4_lanes.comp"
)
CMAKE = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
COMPUTE_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"
TEST_MATMUL_CPP = ROOT / "overlay" / "tests" / "omarchy" / "test_matmul_family.cpp"


def _parse_kernel_enum_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:[^{]*\{(.*?)\};", text, re.DOTALL)
    if not m:
        raise RuntimeError("ComputeKernel enum not found in compute.h")
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, val = [p.strip() for p in tok.split("=", 1)]
                idx = int(val, 0)
                ids[name] = idx
                idx += 1
            else:
                ids[tok] = idx
                idx += 1
    return ids


def _parse_case_kernels(stderr: str) -> dict[str, list[int]]:
    cases: dict[str, list[int]] = {}
    cur: str | None = None
    for line in stderr.splitlines():
        if line.startswith("CASE_BEGIN:"):
            cur = line.split(":", 1)[1].strip()
            cases[cur] = []
        elif line.startswith("CASE_END:"):
            cur = None
        elif cur is not None:
            m = re.search(r"DISPATCH\s+kernel=(\d+)", line)
            if m:
                cases[cur].append(int(m.group(1)))
    return cases


def _resolve_expected_rev(explicit: str = "", require: bool = False) -> str:
    rev = explicit.strip() or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev.lower()[:7]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            return out.lower()[:7]
    except Exception:
        pass
    if require:
        raise RuntimeError(
            "Could not resolve expected git revision; pass --expected-rev or MLX_EXPECTED_REV"
        )
    return ""


class GatherQmmNvfp4Group4R2ContractTests(unittest.TestCase):
    def test_shader_cmake_compute_and_dispatch_wiring(self) -> None:
        shader = SHADER.read_text(encoding="utf-8")
        self.assertIn("#ifndef ROWS_PER_LANE", shader)
        self.assertIn("#if ROWS_PER_LANE > 1", shader)
        self.assertIn("RUN_GROUPED_LOOP_R2", shader)
        self.assertIn("ww_n", shader)
        self.assertIn("sw_n", shader)

        cmake = CMAKE.read_text(encoding="utf-8")
        self.assertIn("gather_qmm_nvfp4_group4_l8s8_r2_bf16", cmake)
        self.assertIn("-DROWS_PER_LANE=2", cmake)

        compute_h = COMPUTE_H.read_text(encoding="utf-8")
        self.assertIn("GatherQmmNvfp4Group4L8S8R2BF16", compute_h)

        compute_cpp = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn("gather_qmm_nvfp4_group4_l8s8_r2_bf16.h", compute_cpp)
        self.assertIn("GatherQmmNvfp4Group4L8S8R2BF16", compute_cpp)
        prim = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("nvfp4_group4_lanes8_kernel", prim)
        self.assertIn("MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2", prim)
        self.assertIn("GatherQmmNvfp4Group4L8S8R2BF16", prim)
        helper_slice = prim[prim.index("nvfp4_group4_lanes8_kernel") : prim.index("nvfp4_group4_lanes8_kernel") + 700]
        self.assertIn('"G13C"', helper_slice)

        tm = TEST_MATMUL_CPP.read_text(encoding="utf-8")
        self.assertIn("GatherQmmNvfp4Group4L8S8R2BF16", tm)

    def test_all_group4_lanes_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8"],
            ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"],
            ["-DLANES_PER_ROW=16", "-DSUBGROUPS=8"],
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, defines in enumerate(variants):
                if glslc:
                    spv = os.path.join(td, f"glslc_{idx}.spv")
                    cmd = [
                        glslc,
                        "--target-env=vulkan1.3",
                        "-O",
                        *defines,
                        str(SHADER),
                        "-o",
                        spv,
                    ]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, f"glslc failed ({defines}): {r.stderr}")
                    if spirv_val and "-DROWS_PER_LANE=2" in defines:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")
                if glslang:
                    spv = os.path.join(td, f"glslang_{idx}.spv")
                    cmd = [
                        glslang,
                        "-V",
                        "--target-env",
                        "vulkan1.3",
                        "-S",
                        "comp",
                        *defines,
                        str(SHADER),
                        "-o",
                        spv,
                    ]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(
                        r.returncode, 0, f"glslangValidator failed ({defines}): {r.stdout}\n{r.stderr}"
                    )
                    if spirv_val and "-DROWS_PER_LANE=2" in defines:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")
    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = _parse_kernel_enum_ids()
        for k in (
            "GatherQmmExpertGroup4",
            "GatherQmmNvfp4Group4L8S8BF16",
            "GatherQmmNvfp4Group4L8S8R2BF16",
            "GatherQmmNvfp4L8S8R2BF16",
        ):
            self.assertIn(k, ids)
        sample = (
            "CASE_BEGIN:gu_L5\n"
            f"[rtmod] DISPATCH kernel={ids['GatherQmmExpertGroup4']} count=1\n"
            f"[rtmod] DISPATCH kernel={ids['GatherQmmNvfp4Group4L8S8R2BF16']} count=1\n"
            "CASE_END:gu_L5\n"
        )
        self.assertEqual(
            _parse_case_kernels(sample),
            {"gu_L5": [ids["GatherQmmExpertGroup4"], ids["GatherQmmNvfp4Group4L8S8R2BF16"]]},
        )


_RUNTIME_CHILD = r"""
import hashlib, json, os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()[:7]
scripts_dir = os.environ.get("MLX_SCRIPTS_DIR", "")
if scripts_dir:
    sys.path.insert(0, scripts_dir)
    import mlx_provenance as mp
    prov = mp.installed_provenance()
    print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
    if prov.get("verified") != "match":
        raise RuntimeError(f"provenance mismatch: {prov}")
    if expected_rev:
        dist_ver = str(prov.get("dist_version") or "")
        m = re.search(r"\+(?:diag\.)?([0-9a-fA-F]{7,})", dist_ver)
        got = m.group(1).lower()[:7] if m else "<missing>"
        if got != expected_rev:
            raise RuntimeError(
                f"wheel source stamp mismatch: installed={dist_ver!r} (got={got}) != expected={expected_rev}"
            )

rng = np.random.default_rng(20261210)
out = {}

# Test exact Inkling-2-Mini shapes, odd/non-64-aligned N tails, cnt in {1, 2, 3, 4}
# (including >4 duplicate experts splitting across groups), both plain GatherQMM
# and fused GatherQMM + InklingSwigluInterleaved!
cases = [
    ("gu_L5_plain",   16, 1536, 2304, 5, 6, False),
    ("gu_L5_swiglu",  16, 1536, 2304, 5, 6, True),
    ("gu_L8_plain",   24, 1536, 2304, 8, 6, False),
    ("gu_L8_swiglu",  24, 1536, 2304, 8, 6, True),
    ("dn_L5_plain",   16, 2304,  768, 5, 6, False),
    ("dn_L8_plain",   24, 2304,  768, 8, 6, False),
    ("tail_N66_K384", 12,   66,  384, 4, 5, True),
    ("odd_N65_K256",  12,   65,  256, 3, 6, False),
]

for name, E, N, K, L, TK, with_swiglu in cases:
    B = L * TK
    wf = mx.array(rng.normal(0.0, 0.25, (E, N, K)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
    x = mx.array(rng.normal(0.0, 0.5, (L, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    lhs = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
    # Deliberately exercise cnt=1, 2, 3, 4, and >4 (5+) in the same rhs_indices!
    rhs_list = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
    while len(rhs_list) < B:
        rhs_list.append(int(rng.integers(0, E)))
    rhs = mx.array(np.array(rhs_list[:B], dtype=np.uint32))
    mx.eval(wq, sc, x, lhs, rhs)

    def _build():
        y = mx.gather_qmm(
            x, wq, sc, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=16, bits=4, mode="nvfp4",
        )
        if with_swiglu:
            return mx.fast.inkling_swiglu_interleaved(y, 7.0, 7.0)
        return y

    print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
    y = _build()
    mx.eval(y)
    print(f"CASE_END:{name}", file=sys.stderr, flush=True)
    arr = np.asarray(y.astype(mx.float32))
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite output for {name}")
    out[name] = hashlib.sha256(arr.tobytes()).hexdigest()

print("JSON:" + json.dumps(out), flush=True)
"""


def run_runtime_checks(require_runtime: bool = False, expected_rev: str = "") -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    ids = _parse_kernel_enum_ids()
    p1_id = ids["GatherQmmExpertGroup4"]
    r1_id = ids["GatherQmmNvfp4Group4L8S8BF16"]
    r2_id = ids["GatherQmmNvfp4Group4L8S8R2BF16"]
    ungrouped_id = ids["GatherQmmNvfp4L8S8R2BF16"]
    exp_rev = _resolve_expected_rev(expected_rev, require=require_runtime)

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env["MLX_SCRIPTS_DIR"] = str(ROOT / "scripts")
        if exp_rev:
            env["MLX_EXPECTED_REV"] = exp_rev
        env.update(extra)
        proc = subprocess.run(
            [sys.executable, "-c", _RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"GPU child failed rc={proc.returncode} env={extra}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(line, flush=True)
            elif line.startswith("JSON:"):
                payload = json.loads(line[5:])
        if payload is None:
            raise AssertionError(f"Missing JSON:\n{proc.stdout}\n{proc.stderr}")
        return payload, _parse_case_kernels(proc.stderr), proc.stderr

    r2_hashes, r2_k, r2_err = _run(
        {
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "8",
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2": "1",
            "MLX_OMARCHY_TRACE_DISPATCH": "1",
        }
    )
    r1_hashes, r1_k, _ = _run(
        {
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "8",
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2": "0",
            "MLX_OMARCHY_TRACE_DISPATCH": "1",
        }
    )
    ug_hashes, ug_k, _ = _run(
        {
            "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0",
            "MLX_OMARCHY_GATHER_NVFP4_LANES": "8",
            "MLX_OMARCHY_TRACE_DISPATCH": "1",
        }
    )

    for name in r2_hashes:
        assert r2_hashes[name] == r1_hashes[name], (
            f"0-ULP mismatch vs Group4L8S8 for {name}: r2={r2_hashes[name]} r1={r1_hashes[name]}"
        )
        assert r2_hashes[name] == ug_hashes[name], (
            f"0-ULP mismatch vs ungrouped L8S8R2 for {name}: r2={r2_hashes[name]} ug={ug_hashes[name]}"
        )
        assert r2_k.get(name) == [p1_id, r2_id], (
            f"{name}: expected [{p1_id}, {r2_id}], got {r2_k.get(name)}\n{r2_err}"
        )
        assert r1_k.get(name) == [p1_id, r1_id], (
            f"{name}: expected [{p1_id}, {r1_id}], got {r1_k.get(name)}"
        )
        assert ungrouped_id in ug_k.get(name, []), (
            f"{name}: expected ungrouped {ungrouped_id}, got {ug_k.get(name)}"
        )

    print(
        f"RUNTIME_PASS: {len(r2_hashes)}/8 cases 0-ULP bit-identical vs BOTH Group4L8S8 ({r1_id}) "
        f"and ungrouped L8S8R2 ({ungrouped_id}) — exact dispatch [{p1_id}, {r2_id}]"
    )


_BENCH_PREFLIGHT = r"""
import os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()[:7]
scripts_dir = os.environ.get("MLX_SCRIPTS_DIR", "")
if scripts_dir:
    sys.path.insert(0, scripts_dir)
    import mlx_provenance as mp
    prov = mp.installed_provenance()
    print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
    if prov.get("verified") != "match":
        raise RuntimeError(f"provenance mismatch: {prov}")
    if expected_rev:
        dist_ver = str(prov.get("dist_version") or "")
        m = re.search(r"\+(?:diag\.)?([0-9a-fA-F]{7,})", dist_ver)
        got = m.group(1).lower()[:7] if m else "<missing>"
        if got != expected_rev:
            raise RuntimeError(
                f"wheel source stamp mismatch: installed={dist_ver!r} (got={got}) != expected={expected_rev}"
            )

rng = np.random.default_rng(20261210)
wf = mx.array(rng.normal(0.0, 0.2, (16, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq, sc = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
x = mx.array(rng.normal(0.0, 0.5, (5, 1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
lhs = mx.array(np.repeat(np.arange(5, dtype=np.uint32), 6))
rhs = mx.array((np.arange(30, dtype=np.uint32) % 16))
mx.eval(wq, sc, x, lhs, rhs)
print("CASE_BEGIN:preflight", file=sys.stderr, flush=True)
y = mx.fast.inkling_swiglu_interleaved(
    mx.gather_qmm(x, wq, sc, lhs_indices=lhs, rhs_indices=rhs, transpose=True, group_size=16, bits=4, mode="nvfp4"),
    7.0, 7.0,
)
mx.eval(y)
print("CASE_END:preflight", file=sys.stderr, flush=True)
"""


_BENCH_CHILD = r"""
import json, os, re, sys, time
import numpy as np
import mlx.core as mx

expected_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()[:7]
scripts_dir = os.environ.get("MLX_SCRIPTS_DIR", "")
if scripts_dir:
    sys.path.insert(0, scripts_dir)
    import mlx_provenance as mp
    prov = mp.installed_provenance()
    if prov.get("verified") != "match":
        raise RuntimeError(f"provenance mismatch: {prov}")
    if expected_rev:
        dist_ver = str(prov.get("dist_version") or "")
        m = re.search(r"\+(?:diag\.)?([0-9a-fA-F]{7,})", dist_ver)
        got = m.group(1).lower()[:7] if m else "<missing>"
        if got != expected_rev:
            raise RuntimeError(
                f"wheel source stamp mismatch: installed={dist_ver!r} (got={got}) != expected={expected_rev}"
            )

E, TK, D, FFN = 64, 6, 2304, 768
NL = 4
rng = np.random.default_rng(20261210)

def make_nvfp4(E, N, K):
    wf = mx.array(rng.normal(0.0, 0.2, (E, N, K)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
    mx.eval(wq, sc)
    return wq, sc

gu_w = [make_nvfp4(E, 2 * FFN, D) for _ in range(NL)]
dn_w = [make_nvfp4(E, D, FFN) for _ in range(NL)]

wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
t_end = time.perf_counter() + 0.3
while time.perf_counter() < t_end:
    mx.eval(wa @ wb)

res = {}
for proj, layers, K, N, swiglu in [
    ("gu_swiglu", gu_w, D, 2 * FFN, True),
    ("gu_plain",  gu_w, D, 2 * FFN, False),
    ("dn_plain",  dn_w, FFN, D,     False),
]:
    for L in (3, 4, 5, 6, 8):
        xs = [mx.array(rng.normal(0.0, 0.5, (L, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        lhs = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
        hot = np.arange(12, dtype=np.uint32)
        rhss = []
        for _ in range(NL):
            rhs_np = [
                np.concatenate([rng.choice(hot, 4, replace=False), rng.choice(np.arange(12, E, dtype=np.uint32), 2, replace=False)])
                for _ in range(L)
            ]
            rhss.append(mx.array(np.concatenate(rhs_np)))
        mx.eval(*xs, lhs, *rhss)
        def run_all():
            outs = []
            for i in range(NL):
                y = mx.gather_qmm(xs[i], layers[i][0], layers[i][1], lhs_indices=lhs, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4")
                if swiglu:
                    y = mx.fast.inkling_swiglu_interleaved(y, 7.0, 7.0)
                outs.append(y)
            mx.eval(*outs)
        for _ in range(3):
            run_all()
        ts = []
        for _ in range(14):
            mx.eval(wa @ wb)
            t0 = time.perf_counter()
            run_all()
            ts.append((time.perf_counter() - t0) * 1e6 / NL)
        res[f"{proj}_L{L}"] = round(float(np.median(ts)), 2)
print("BENCH:" + json.dumps(res), flush=True)
"""


def _bench_env(arm: str, exp_rev: str, trace: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["MLX_SCRIPTS_DIR"] = str(ROOT / "scripts")
    if exp_rev:
        env["MLX_EXPECTED_REV"] = exp_rev
    # Pin all Group4 routing flags so inherited env vars cannot divert arms.
    env["MLX_OMARCHY_FUSED_CHAIN"] = "1"
    env["MLX_OMARCHY_GATHER_QMM_DIRECT"] = "1"
    env["MLX_OMARCHY_GATHER_QMM_FP4_LUT"] = "1"
    env["MLX_OMARCHY_GATHER_QMM_FP4_GROUP4"] = "1"
    env["MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES"] = "8"
    env["MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2"] = arm
    if trace:
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    else:
        env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    return env


def run_bench(expected_rev: str = "") -> None:
    import numpy as np

    ids = _parse_kernel_enum_ids()
    p1_id = ids["GatherQmmExpertGroup4"]
    r1_id = ids["GatherQmmNvfp4Group4L8S8BF16"]
    r2_id = ids["GatherQmmNvfp4Group4L8S8R2BF16"]
    exp_rev = _resolve_expected_rev(expected_rev, require=True)

    # Preflight outside timed windows: verify wheel provenance + exact R1/R2 dispatch.
    for arm, want_id in (("0", r1_id), ("1", r2_id)):
        pf = subprocess.run(
            [sys.executable, "-c", _BENCH_PREFLIGHT],
            env=_bench_env(arm, exp_rev, trace=True),
            capture_output=True, text=True, timeout=120, check=False,
        )
        if pf.returncode != 0:
            raise AssertionError(
                f"bench preflight failed arm={arm} rc={pf.returncode}\nSTDOUT:\n{pf.stdout}\nSTDERR:\n{pf.stderr}"
            )
        for line in pf.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(f"PREFLIGHT_ARM{arm}_{line}", flush=True)
        got = _parse_case_kernels(pf.stderr).get("preflight", [])
        assert got == [p1_id, want_id], (
            f"bench preflight arm={arm}: expected [{p1_id}, {want_id}], got {got}\n{pf.stderr}"
        )
    print(f"PREFLIGHT_OK: arm0=[{p1_id}, {r1_id}] arm1=[{p1_id}, {r2_id}]", flush=True)

    seq = ["0", "1", "1", "0", "0", "1", "1", "0"]
    on_s: dict[str, list[float]] = {}
    off_s: dict[str, list[float]] = {}
    for arm in seq:
        proc = subprocess.run(
            [sys.executable, "-c", _BENCH_CHILD],
            env=_bench_env(arm, exp_rev, trace=False),
            capture_output=True, text=True, check=True, timeout=240,
        )
        row = None
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH:"):
                row = json.loads(line[6:])
        if row is None:
            raise RuntimeError(proc.stdout + proc.stderr)
        bucket = on_s if arm == "1" else off_s
        for k, v in row.items():
            bucket.setdefault(k, []).append(v)
    print(f"{'Case':<16} {'R1(us)':>9} {'R2(us)':>9} {'Speedup':>9} {'48x_extrap_ms':>14}  raw_R1 / raw_R2")
    for k in on_s:
        om = float(np.median(off_s[k]))
        nm = float(np.median(on_s[k]))
        print(f"{k:<16} {om:>9.1f} {nm:>9.1f} {om/nm:>8.3f}x {(om-nm)*48/1000:>+13.2f}  {off_s[k]} / {on_s[k]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    parser.add_argument("--bench", action="store_true")
    args, _ = parser.parse_known_args()
    if args.bench:
        run_bench(expected_rev=args.expected_rev)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        GatherQmmNvfp4Group4R2ContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
