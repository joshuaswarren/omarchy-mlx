#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, runtime 0-ULP parity, post-workload Vulkan reopen, and
clock-anchored repeated-routing ABBA benchmark for
GatherQmmMxfp4Group4L8S8R2BF16 (2-rows/lane prefetched MXFP4 Group4 lanes-8)."""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
G4_SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_mxfp4_group4_lanes.comp"
CMAKELISTS = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

G4_P1 = "GatherQmmExpertGroup4"
G4_R1 = "GatherQmmMxfp4Group4L8S8BF16"
G4_R2 = "GatherQmmMxfp4Group4L8S8R2BF16"


def _parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(
        r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    assert m is not None, "ComputeKernel enum not found in compute.h"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        if line.endswith(","):
            line = line[:-1].strip()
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


def _parse_traced_kernels(stderr: str) -> dict[str, list[int]]:
    cases: dict[str, list[int]] = {}
    cur: str | None = None
    for line in stderr.splitlines():
        m_case = re.match(r"CASE:(\S+)", line.strip())
        if m_case:
            cur_name = m_case.group(1)
            if cur_name == "DONE":
                cur = None
            else:
                cur = cur_name
                cases[cur_name] = []
            continue
        m_disp = re.search(r"DISPATCH kernel=(\d+)", line)
        if m_disp and cur is not None:
            cases[cur].append(int(m_disp.group(1)))
    return cases


class GatherQmmMxfp4Group4R2ContractTests(unittest.TestCase):
    def test_r2_shader_compiles_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        variants = [
            ("g4_r1", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8"]),
            ("g4_r2", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tag, defs in variants:
                if glslc:
                    spv = Path(td) / f"{tag}_glslc.spv"
                    r = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", "-O", *defs, str(G4_SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"{tag} glslc: {r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(rv.returncode, 0, f"{tag} spirv-val: {rv.stderr}")
                if glslang:
                    spv = Path(td) / f"{tag}_glslang.spv"
                    r = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", "-S", "comp", *defs, str(G4_SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"{tag} glslang: {r.stdout}{r.stderr}")
                    if spirv_val and tag == "g4_r2":
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(rv.returncode, 0, f"{tag} spirv-val: {rv.stderr}")

    def test_wiring_and_strict_g13c_default_scope(self) -> None:
        cmake = CMAKELISTS.read_text()
        self.assertIn(
            "omarchy_shader(gather_qmm_mxfp4_group4_l8s8_r2_bf16 "
            "shaders/gather_qmm_mxfp4_group4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2)",
            cmake,
        )

        cc = COMPUTE_CPP.read_text()
        self.assertIn('#include "gather_qmm_mxfp4_group4_l8s8_r2_bf16.h"', cc)
        self.assertIn("gather_qmm_mxfp4_group4_l8s8_r2_bf16_size", cc)
        self.assertGreaterEqual(cc.count(f"ComputeKernel::{G4_R2}"), 2)

        prim = PRIMITIVES_CPP.read_text()
        m = re.search(
            r"std::pair<omarchy::ComputeKernel, uint32_t> mxfp4_group4_lanes8_kernel\(.*?\n\}",
            prim,
            re.DOTALL,
        )
        assert m is not None, "mxfp4_group4_lanes8_kernel helper not found"
        body = m.group(0)
        self.assertIn("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2", body)
        self.assertIn('device_name.find("G13C") != std::string::npos', body)
        self.assertNotIn("G13D", body)
        self.assertNotIn("G13G", body)
        self.assertGreaterEqual(prim.count("mxfp4_group4_lanes8_kernel("), 3)

    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = _parse_compute_kernel_ids()
        for kname in (G4_P1, G4_R1, G4_R2):
            self.assertIn(kname, ids)
            self.assertLess(ids[kname], ids["Count"])
        parsed = _parse_traced_kernels(
            f"CASE:b\n[rtmod] DISPATCH kernel={ids[G4_P1]} count=1 gx=1 gy=1 gz=1\n"
            f"[rtmod] DISPATCH kernel={ids[G4_R2]} count=8 gx=1 gy=1 gz=1\nCASE:DONE\n"
        )
        self.assertEqual(parsed, {"b": [ids[G4_P1], ids[G4_R2]]})


def _resolve_expected_rev(explicit: str | None) -> str:
    if explicit:
        return explicit.strip().lower()
    env_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()
    if env_rev:
        return env_rev
    r = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("Unable to resolve expected git rev; pass --expected-rev")
    return r.stdout.strip().lower()


def _base_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["MLX_OMARCHY_GATHER_QMM_FP4_GROUP4"] = "1"
    env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES"] = "8"
    env["MLX_OMARCHY_GATHER_FP_SWIGLU"] = "1"
    env.pop("MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2", None)
    env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    return env


def _run_reopen_check() -> str:
    code = (
        "import mlx.core as mx; "
        "info = mx.device_info(); "
        "x = mx.ones((4, 4), dtype=mx.bfloat16) + 1.0; "
        "mx.eval(x); "
        "print('REOPEN_OK:', {"
        "'device_name': info.get('device_name'), "
        "'driver_info': info.get('driver_info'), "
        "'api_version': info.get('api_version'), "
        "'sum': float(mx.sum(x))})"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=_base_clean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if r.returncode != 0 or "REOPEN_OK:" not in r.stdout:
        raise RuntimeError(f"post-workload reopen failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    line = next(l for l in r.stdout.splitlines() if l.startswith("REOPEN_OK:"))
    print(line, flush=True)
    return line


RUNTIME_CHILD = r"""
import hashlib, json, os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ["MLX_EXPECTED_REV"].strip().lower()
scripts_dir = os.environ["MLX_SCRIPTS_DIR"]
sys.path.insert(0, scripts_dir)
import mlx_provenance as mp
prov = mp.installed_provenance()
print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
if prov.get("verified") != "match":
    raise RuntimeError(f"provenance mismatch: {prov}")
dist_ver = str(prov.get("dist_version", ""))
m_rev = re.search(r"\+(?:dirty\.)?([0-9a-fA-F]{7,})", dist_ver)
got_rev = m_rev.group(1).lower() if m_rev else ""
if not got_rev.startswith(expected_rev):
    raise RuntimeError(f"wheel source stamp mismatch: dist={dist_ver} got={got_rev} expected={expected_rev}")

rng = np.random.default_rng(20261210)
E = 16
wf_gu = mx.array(rng.normal(0.0, 0.2, (E, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq_gu, sc_gu = mx.quantize(wf_gu, group_size=32, bits=4, mode="mxfp4")
wf_dn = mx.array(rng.normal(0.0, 0.2, (E, 2304, 768)).astype(np.float32)).astype(mx.bfloat16)
wq_dn, sc_dn = mx.quantize(wf_dn, group_size=32, bits=4, mode="mxfp4")
wf_odd = mx.array(rng.normal(0.0, 0.2, (E, 131, 512)).astype(np.float32)).astype(mx.bfloat16)
wq_odd, sc_odd = mx.quantize(wf_odd, group_size=32, bits=4, mode="mxfp4")
mx.eval(wq_gu, sc_gu, wq_dn, sc_dn, wq_odd, sc_odd)

digests = {}

def run_one(name, x, wq, sc, lhs, rhs, swiglu):
    mx.eval(x, lhs, rhs)
    print(f"CASE:{name}", file=sys.stderr, flush=True)
    y = mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs, transpose=True, group_size=32, bits=4, mode="mxfp4")
    if swiglu:
        y = mx.fast.inkling_swiglu_interleaved(y, 7.0, 7.0)
    mx.eval(y)
    print("CASE:DONE", file=sys.stderr, flush=True)
    u16 = np.array(y.view(mx.uint16))
    if not np.all(np.isfinite(np.array(y.astype(mx.float32)))):
        raise RuntimeError(f"{name}: non-finite output")
    digests[name] = hashlib.sha256(u16.tobytes()).hexdigest()

# Explicit routing exercising cnt=1, 2, 3, 4 and >4 chunking (cnt=5 -> 4+1).
rhs_arr = np.array(
    [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 6, 7,
     8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3],
    dtype=np.uint32,
)
L, TK = 6, 6
x_g4_gu = mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
x_g4_dn = mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16)
x_g4_odd = mx.array(rng.normal(0.0, 0.5, (L, 1, 512)).astype(np.float32)).astype(mx.bfloat16)
lhs_g4_gu = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
lhs_g4_dn = mx.arange(L * TK, dtype=mx.uint32)
rhs_g4 = mx.array(rhs_arr)
run_one("g4_gu_plain",  x_g4_gu,  wq_gu,  sc_gu,  lhs_g4_gu, rhs_g4, False)
run_one("g4_gu_swiglu", x_g4_gu,  wq_gu,  sc_gu,  lhs_g4_gu, rhs_g4, True)
run_one("g4_dn_plain",  x_g4_dn,  wq_dn,  sc_dn,  lhs_g4_dn, rhs_g4, False)
run_one("g4_oddN",      x_g4_odd, wq_odd, sc_odd, lhs_g4_gu, rhs_g4, False)

# L=8 (48 indices) with heavy cnt=4 duplication.
rhs8 = mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(8)]))
x8 = mx.array(rng.normal(0.0, 0.5, (8, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
lhs8 = mx.array(np.repeat(np.arange(8, dtype=np.uint32), TK))
run_one("g4_L8_swiglu", x8, wq_gu, sc_gu, lhs8, rhs8, True)

print("DIGESTS:" + json.dumps(digests), flush=True)
"""


def run_runtime_checks(expected_rev: str) -> None:
    ids = _parse_compute_kernel_ids()

    def run_child(r2_val: str | None) -> tuple[dict[str, str], dict[str, list[int]]]:
        env = _base_clean_env()
        env["MLX_EXPECTED_REV"] = expected_rev
        env["MLX_SCRIPTS_DIR"] = str(SCRIPTS_DIR)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        if r2_val is not None:
            env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2"] = r2_val
        r = subprocess.run(
            [sys.executable, "-c", RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if r.returncode != 0:
            raise RuntimeError(f"child failed (r2={r2_val}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        digests = None
        for line in r.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(line, flush=True)
            elif line.startswith("DIGESTS:"):
                digests = json.loads(line[8:])
        assert digests is not None, r.stdout
        return digests, _parse_traced_kernels(r.stderr)

    on_dig, on_k = run_child("1")
    off_dig, off_k = run_child("0")
    def_dig, def_k = run_child(None)
    assert on_dig == off_dig == def_dig, f"digest mismatch: on={on_dig} off={off_dig} def={def_dig}"

    g4_names = ("g4_gu_plain", "g4_gu_swiglu", "g4_dn_plain", "g4_oddN", "g4_L8_swiglu")
    for name in g4_names:
        assert on_k.get(name) == [ids[G4_P1], ids[G4_R2]], (
            f"{name} on: want {[ids[G4_P1], ids[G4_R2]]}, got {on_k.get(name)}"
        )
        assert off_k.get(name) == [ids[G4_P1], ids[G4_R1]], (
            f"{name} off: want {[ids[G4_P1], ids[G4_R1]]}, got {off_k.get(name)}"
        )

    import mlx.core as mx
    dev_name = str(mx.device_info().get("device_name", ""))
    if "G13C" in dev_name:
        for name in g4_names:
            assert def_k.get(name) == [ids[G4_P1], ids[G4_R2]], f"{name} default G13C: got {def_k.get(name)}"

    print(
        f"RUNTIME_PARITY_PASS: 5/5 cases 0-ULP bit-exact "
        f"(G4 P1={ids[G4_P1]} R1={ids[G4_R1]} R2={ids[G4_R2]})",
        flush=True,
    )
    _run_reopen_check()


BENCH_PREFLIGHT = r"""
import os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ["MLX_EXPECTED_REV"].strip().lower()
scripts_dir = os.environ["MLX_SCRIPTS_DIR"]
sys.path.insert(0, scripts_dir)
import mlx_provenance as mp
prov = mp.installed_provenance()
print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
if prov.get("verified") != "match":
    raise RuntimeError(f"provenance mismatch: {prov}")
dist_ver = str(prov.get("dist_version", ""))
m_rev = re.search(r"\+(?:dirty\.)?([0-9a-fA-F]{7,})", dist_ver)
got_rev = m_rev.group(1).lower() if m_rev else ""
if not got_rev.startswith(expected_rev):
    raise RuntimeError(f"wheel source stamp mismatch: dist={dist_ver} got={got_rev} expected={expected_rev}")

rng = np.random.default_rng(1)
wf = mx.array(rng.normal(0.0, 0.2, (16, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq, sc = mx.quantize(wf, group_size=32, bits=4, mode="mxfp4")
x6 = mx.array(rng.normal(0.0, 0.5, (6, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
lhs6 = mx.array(np.repeat(np.arange(6, dtype=np.uint32), 6))
rhs6 = mx.array(np.tile(np.arange(6, dtype=np.uint32), 6))
mx.eval(wq, sc, x6, lhs6, rhs6)

print("CASE:g4_swiglu", file=sys.stderr, flush=True)
mx.eval(mx.fast.inkling_swiglu_interleaved(
    mx.gather_qmm(x6, wq, sc, None, lhs_indices=lhs6, rhs_indices=rhs6, transpose=True, group_size=32, bits=4, mode="mxfp4"),
    7.0, 7.0))
print("CASE:DONE", file=sys.stderr, flush=True)

print("CASE:g4_plain", file=sys.stderr, flush=True)
mx.eval(mx.gather_qmm(x6, wq, sc, None, lhs_indices=lhs6, rhs_indices=rhs6, transpose=True, group_size=32, bits=4, mode="mxfp4"))
print("CASE:DONE", file=sys.stderr, flush=True)
"""

BENCH_CHILD = r"""
import json, time
import numpy as np
import mlx.core as mx

rng = np.random.default_rng(20261210)
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
t_end = time.perf_counter() + 0.3
while time.perf_counter() < t_end:
    mx.eval(wa @ wb)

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

res = {}

def measure(label, fn):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(14):
        mx.eval(wa @ wb)
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6 / NL)
    res[label] = round(float(np.median(ts)), 2)

for L in (3, 4, 5, 6, 8):
    xg = [mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
    xd = [mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
    lhsg = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
    lhsd = mx.arange(L * TK, dtype=mx.uint32)
    rhss = [mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(L)])) for _ in range(NL)]
    mx.eval(*xg, *xd, lhsg, lhsd, *rhss)
    measure(f"g4_L{L}_gu_swiglu", lambda xg=xg, lhsg=lhsg, rhss=rhss: mx.eval(*[
        mx.fast.inkling_swiglu_interleaved(
            mx.gather_qmm(xg[i], ws_gu[i][0], ws_gu[i][1], None, lhs_indices=lhsg, rhs_indices=rhss[i], transpose=True, group_size=32, bits=4, mode="mxfp4"),
            7.0, 7.0) for i in range(NL)]))
    measure(f"g4_L{L}_gu_plain", lambda xg=xg, lhsg=lhsg, rhss=rhss: mx.eval(*[
        mx.gather_qmm(xg[i], ws_gu[i][0], ws_gu[i][1], None, lhs_indices=lhsg, rhs_indices=rhss[i], transpose=True, group_size=32, bits=4, mode="mxfp4")
        for i in range(NL)]))
    measure(f"g4_L{L}_dn_plain", lambda xd=xd, lhsd=lhsd, rhss=rhss: mx.eval(*[
        mx.gather_qmm(xd[i], ws_dn[i][0], ws_dn[i][1], None, lhs_indices=lhsd, rhs_indices=rhss[i], transpose=True, group_size=32, bits=4, mode="mxfp4")
        for i in range(NL)]))

print("BENCH:" + json.dumps(res), flush=True)
"""


def run_bench(expected_rev: str) -> None:
    import numpy as np

    ids = _parse_compute_kernel_ids()
    vk_info = ""
    if shutil.which("vulkaninfo"):
        rv = subprocess.run(
            ["vulkaninfo", "--summary"], capture_output=True, text=True, check=False, timeout=30
        )
        lines = [
            l.strip()
            for l in rv.stdout.splitlines()
            if any(k in l for k in ("deviceName", "driverName", "driverInfo", "apiVersion"))
        ]
        vk_info = " | ".join(lines[:4])
    print(f"PLATFORM: {platform.system()} {platform.release()} {platform.machine()}", flush=True)
    if vk_info:
        print(f"VULKAN: {vk_info}", flush=True)

    for val, want in (("0", [ids[G4_P1], ids[G4_R1]]), ("1", [ids[G4_P1], ids[G4_R2]])):
        env = _base_clean_env()
        env["MLX_EXPECTED_REV"] = expected_rev
        env["MLX_SCRIPTS_DIR"] = str(SCRIPTS_DIR)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2"] = val
        r = subprocess.run(
            [sys.executable, "-c", BENCH_PREFLIGHT],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if r.returncode != 0:
            raise RuntimeError(f"preflight failed (val={val}):\n{r.stdout}\n{r.stderr}")
        if val == "0":
            for l in r.stdout.splitlines():
                if l.startswith("PROVENANCE="):
                    print(l, flush=True)
        traced = _parse_traced_kernels(r.stderr)
        assert traced == {"g4_swiglu": want, "g4_plain": want}, (
            f"preflight dispatch mismatch for val={val}: got {traced}"
        )
    print(
        f"PREFLIGHT_OK: off={[ids[G4_P1], ids[G4_R1]]} on={[ids[G4_P1], ids[G4_R2]]}",
        flush=True,
    )

    seq = ["0", "1", "1", "0", "0", "1", "1", "0"]
    on_s: dict[str, list[float]] = {}
    off_s: dict[str, list[float]] = {}
    for arm in seq:
        env = _base_clean_env()
        env["MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2"] = arm
        p = subprocess.run(
            [sys.executable, "-c", BENCH_CHILD],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=240,
        )
        row = None
        for line in p.stdout.splitlines():
            if line.startswith("BENCH:"):
                row = json.loads(line[6:])
        if row is None:
            raise RuntimeError(p.stdout + p.stderr)
        bucket = on_s if arm == "1" else off_s
        for k, v in row.items():
            bucket.setdefault(k, []).append(v)

    print(
        f"{'Case':<20} {'R1(us)':>9} {'R2(us)':>9} {'Delta(us)':>10} "
        f"{'Speedup':>9} {'48x_extrap_ms':>14}  raw R1 / raw R2"
    )
    wins = 0
    for k, on_vals in on_s.items():
        om = float(np.median(off_s[k]))
        nm = float(np.median(on_vals))
        sp = om / nm
        if sp > 1.0:
            wins += 1
        print(
            f"{k:<20} {om:>9.1f} {nm:>9.1f} {om - nm:>+10.1f} "
            f"{sp:>8.3f}x {(om - nm) * 48 / 1000:>+13.2f}  {off_s[k]} / {on_vals}"
        )
    print(f"\nWINS: {wins}/{len(on_s)}")
    _run_reopen_check()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--expected-rev", default=None)
    args, _ = parser.parse_known_args()
    if args.bench:
        run_bench(_resolve_expected_rev(args.expected_rev))
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GatherQmmMxfp4Group4R2ContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(_resolve_expected_rev(args.expected_rev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
