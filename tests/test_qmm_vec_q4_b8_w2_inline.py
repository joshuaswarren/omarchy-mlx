#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, runtime 0-ULP parity, and clock-anchored ABBA benchmark for
QmmVecQ4Batch8W2InlineS8BF16 (low-register inline-decode Q4 group-64 batch-8)."""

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
SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q4_batch_w2.comp"
CMAKELISTS = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

NEW_KERNEL = "QmmVecQ4Batch8W2InlineS8BF16"
OLD_KERNEL = "QmmVecQ4WordSubgroupBatch8R2S8BF16"
M4_KERNEL = "QmmVecQ4Batch4W2InlineS8BF16"


def _parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(
        r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\};",
        text,
        re.DOTALL,
    )
    assert m, "ComputeKernel enum not found in compute.h"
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


class QmmVecQ4B8W2InlineContractTests(unittest.TestCase):
    def test_shader_compiles_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        defines = ["-DBATCH_ROWS=8", "-DSLOTS_PER_GROUP=8u", "-DINLINE_B4=1"]
        with tempfile.TemporaryDirectory() as td:
            if glslc:
                spv = Path(td) / "b8_glslc.spv"
                cmd = [
                    glslc,
                    "--target-env=vulkan1.3",
                    *defines,
                    str(SHADER),
                    "-o",
                    str(spv),
                ]
                r = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                if spirv_val:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(rv.returncode, 0, rv.stderr)
            if glslang:
                spv = Path(td) / "b8_glslang.spv"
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
                    str(spv),
                ]
                r = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                if spirv_val:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(rv.returncode, 0, rv.stderr)

    def test_wiring_and_g13c_capability_gating(self) -> None:
        shader = SHADER.read_text()
        self.assertIn("#if BATCH_ROWS >= 8", shader)
        self.assertIn("Q4_BATCH_W2_ROW(7u, a7_0, a7_1)", shader)
        self.assertIn("Q4_BATCH_W2_STORE(7u, a7_0, a7_1)", shader)

        cmake = CMAKELISTS.read_text()
        self.assertIn(
            "omarchy_shader(qmm_vec_q4_batch8_w2_inline_s8_bf16 "
            "shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=8 "
            "-DSLOTS_PER_GROUP=8u -DINLINE_B4=1)",
            cmake,
        )

        cc = COMPUTE_CPP.read_text()
        self.assertIn('#include "qmm_vec_q4_batch8_w2_inline_s8_bf16.h"', cc)
        self.assertIn(f"case ComputeKernel::{NEW_KERNEL}:", cc)
        self.assertIn("qmm_vec_q4_batch8_w2_inline_s8_bf16_size", cc)

        prim = PRIMITIVES_CPP.read_text()
        m = re.search(
            r"static bool qmv_q4_b8_w2_inline_ok\(.*?\n\}",
            prim,
            re.DOTALL,
        )
        assert m is not None, "qmv_q4_b8_w2_inline_ok helper not found"
        helper = m.group(0)
        self.assertIn("MLX_OMARCHY_QMV_Q4_B8_W2", helper)
        self.assertIn('caps.device_name.find("G13C") != std::string::npos', helper)
        self.assertNotIn("G13D", helper)
        self.assertNotIn("G13G", helper)
        self.assertIn("caps.storage_buffer_16bit_access", helper)
        self.assertIn("caps.shader_int16", helper)
        self.assertIn("VK_SUBGROUP_FEATURE_ARITHMETIC_BIT", helper)
        self.assertIn("omarchy::capsim::require_backed(", helper)
        self.assertIn("hw.shader_int16", helper)
        self.assertIn("hw.storage_buffer_16bit_access", helper)

    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = _parse_compute_kernel_ids()
        self.assertIn(NEW_KERNEL, ids)
        self.assertIn(OLD_KERNEL, ids)
        self.assertIn(M4_KERNEL, ids)
        self.assertLess(ids[NEW_KERNEL], ids["Count"])
        parsed = _parse_traced_kernels(
            f"CASE:a\n[rtmod] DISPATCH kernel={ids[NEW_KERNEL]} count=8 gx=1 gy=1 gz=1\n"
            f"CASE:b\n[rtmod] DISPATCH kernel={ids[OLD_KERNEL]} count=8 gx=1 gy=1 gz=1\n"
        )
        self.assertEqual(parsed, {"a": [ids[NEW_KERNEL]], "b": [ids[OLD_KERNEL]]})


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
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("Unable to resolve expected git rev; pass --expected-rev")
    return r.stdout.strip().lower()


def _base_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    # Pin outer routing knobs so inherited shell env cannot alter dispatch.
    env["MLX_OMARCHY_QMV_BATCH8"] = "1"
    env["MLX_OMARCHY_QMV_BATCH8_WIDE"] = "1"
    env["MLX_OMARCHY_QMV_B8_F16XS"] = "0"
    env["MLX_OMARCHY_QMV_B8_XSTAGE"] = "0"
    env.pop("MLX_OMARCHY_QMV_Q4_B8_W2", None)
    env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    return env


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
CASES = [
    ("qkv_M8",     8, 7424, 2304, "dense"),
    ("o_proj_M8",  8, 2304, 3072, "dense"),
    ("tailN_M8",   8,  136,  512, "dense"),
    ("strided_M8", 8,  384, 2304, "strided"),
    ("offset_M8",  8,  384, 2304, "offset"),
    ("b_dec_M8",   8,  384, 2304, "b_dec"),
]

digests = {}
for name, M, N, K, mode in CASES:
    wf = mx.array(rng.normal(0.0, 0.2, (N, K)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
    if mode == "strided":
        x_full = mx.array(rng.normal(0.0, 0.5, (1, M, K + 64)).astype(np.float32)).astype(mx.bfloat16)
        x = x_full[:, :, :K]
        mx.eval(wq, sc, bi, x_full)
    elif mode == "offset":
        x_full = mx.array(rng.normal(0.0, 0.5, (1, M + 4, K)).astype(np.float32)).astype(mx.bfloat16)
        x = x_full[:, 4 : 4 + M, :]
        mx.eval(wq, sc, bi, x_full)
    elif mode == "b_dec":
        x = mx.array(rng.normal(0.0, 0.5, (M, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(wq, sc, bi, x)
    else:
        x = mx.array(rng.normal(0.0, 0.5, (1, M, K)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(wq, sc, bi, x)

    print(f"CASE:{name}", file=sys.stderr, flush=True)
    y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
    mx.eval(y)
    print("CASE:DONE", file=sys.stderr, flush=True)
    y_u16 = np.array(y.view(mx.uint16))
    if not np.all(np.isfinite(np.array(y.astype(mx.float32)))):
        raise RuntimeError(f"{name}: non-finite output")
    digests[name] = hashlib.sha256(y_u16.tobytes()).hexdigest()

    if os.environ.get("CHECK_M1_REF") == "1":
        rows = []
        for t in range(M):
            xt = x[t:t+1, :, :] if mode == "b_dec" else x[:, t:t+1, :]
            yt = mx.quantized_matmul(xt, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
            rows.append(yt)
        mx.eval(*rows)
        y_ref = mx.concatenate(rows, axis=0 if mode == "b_dec" else 1)
        mx.eval(y_ref)
        ref_u16 = np.array(y_ref.view(mx.uint16))
        if not np.array_equal(y_u16, ref_u16):
            diff = int(np.count_nonzero(y_u16 != ref_u16))
            raise RuntimeError(f"{name}: M=1 parity mismatch ({diff} bf16 elems differ)")

print("DIGESTS:" + json.dumps(digests), flush=True)
"""


def run_runtime_checks(expected_rev: str) -> None:
    ids = _parse_compute_kernel_ids()
    want_new = ids[NEW_KERNEL]
    want_old = ids[OLD_KERNEL]

    def run_child(b8_env: str | None, check_m1: bool) -> tuple[dict[str, str], dict[str, list[int]]]:
        env = _base_clean_env()
        env["MLX_EXPECTED_REV"] = expected_rev
        env["MLX_SCRIPTS_DIR"] = str(SCRIPTS_DIR)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env["CHECK_M1_REF"] = "1" if check_m1 else "0"
        if b8_env is not None:
            env["MLX_OMARCHY_QMV_Q4_B8_W2"] = b8_env
        r = subprocess.run(
            [sys.executable, "-c", RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode != 0:
            raise RuntimeError(f"child failed (b8={b8_env}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        digests = None
        for line in r.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(line, flush=True)
            elif line.startswith("DIGESTS:"):
                digests = json.loads(line[8:])
        assert digests is not None, r.stdout
        return digests, _parse_traced_kernels(r.stderr)

    on_dig, on_k = run_child("1", check_m1=True)
    off_dig, off_k = run_child("0", check_m1=False)
    def_dig, def_k = run_child(None, check_m1=False)

    assert on_dig == off_dig == def_dig, (
        f"digest mismatch: on={on_dig} off={off_dig} def={def_dig}"
    )

    all_names = ("qkv_M8", "o_proj_M8", "tailN_M8", "strided_M8", "offset_M8", "b_dec_M8")
    for name in all_names:
        assert on_k.get(name) == [want_new], f"{name} on: want [{want_new}], got {on_k.get(name)}"
        assert off_k.get(name) == [want_old], f"{name} off: want [{want_old}], got {off_k.get(name)}"

    # On Apple G13C default (unset) must dispatch the new kernel too.
    import mlx.core as mx
    dev_name = str(mx.metal.device_info().get("device_name", "")) if hasattr(mx, "metal") else ""
    if "G13C" in dev_name:
        for name in all_names:
            assert def_k.get(name) == [want_new], (
                f"{name} default on G13C: want [{want_new}], got {def_k.get(name)}"
            )
    print(
        f"RUNTIME_PARITY_PASS: 6/6 cases 0-ULP bit-exact vs M=1 and R2S8 "
        f"(new={want_new}, old={want_old}, default_qkv={def_k.get('qkv_M8')})",
        flush=True,
    )


BENCH_PREFLIGHT = r"""
import json, os, re, sys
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
wf = mx.array(rng.normal(0.0, 0.2, (2304, 2304)).astype(np.float32)).astype(mx.bfloat16)
wq, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
x_m8 = mx.array(rng.normal(0.0, 0.5, (1, 8, 2304)).astype(np.float32)).astype(mx.bfloat16)
x_b8 = mx.array(rng.normal(0.0, 0.5, (8, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
mx.eval(wq, sc, bi, x_m8, x_b8)
print("CASE:m8", file=sys.stderr, flush=True)
mx.eval(mx.quantized_matmul(x_m8, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine"))
print("CASE:b8", file=sys.stderr, flush=True)
mx.eval(mx.quantized_matmul(x_b8, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine"))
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

SHAPES = [
    ("qkv_2304_7424_M8",    2304,  7424, False),
    ("o_3072_2304_M8",      3072,  2304, False),
    ("d_2304_4608_M8",      2304,  4608, False),
    ("qwen_4096_12288_M8",  4096, 12288, False),
    ("llama_4096_14336_M8", 4096, 14336, False),
    ("b8_2304_7424_B8",     2304,  7424, True),
]
NL = 4
res = {}
for sname, K, N, b_dec in SHAPES:
    ws = []
    for _ in range(NL):
        wf = mx.array(rng.normal(0.0, 0.2, (N, K)).astype(np.float32)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
        mx.eval(wq, sc, bi)
        ws.append((wq, sc, bi))
    xshape = (8, 1, K) if b_dec else (1, 8, K)
    xs = [mx.array(rng.normal(0.0, 0.5, xshape).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
    mx.eval(*xs)

    def run():
        mx.eval(*[
            mx.quantized_matmul(
                xs[i], ws[i][0], ws[i][1], ws[i][2],
                transpose=True, group_size=64, bits=4, mode="affine",
            )
            for i in range(NL)
        ])

    for _ in range(3):
        run()
    ts = []
    for _ in range(14):
        mx.eval(wa @ wb)
        t0 = time.perf_counter()
        run()
        ts.append((time.perf_counter() - t0) * 1e6 / NL)
    res[sname] = round(float(np.median(ts)), 2)

print("BENCH:" + json.dumps(res), flush=True)
"""


def run_bench(expected_rev: str) -> None:
    import numpy as np

    ids = _parse_compute_kernel_ids()
    want_new = ids[NEW_KERNEL]
    want_old = ids[OLD_KERNEL]

    # Print OS/kernel/driver metadata.
    vk_info = ""
    if shutil.which("vulkaninfo"):
        rv = subprocess.run(
            ["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=30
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

    # Preflight provenance + exact dispatch IDs outside timed windows.
    for val, want in (("0", want_old), ("1", want_new)):
        env = _base_clean_env()
        env["MLX_EXPECTED_REV"] = expected_rev
        env["MLX_SCRIPTS_DIR"] = str(SCRIPTS_DIR)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env["MLX_OMARCHY_QMV_Q4_B8_W2"] = val
        r = subprocess.run(
            [sys.executable, "-c", BENCH_PREFLIGHT],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode != 0:
            raise RuntimeError(f"preflight failed (val={val}):\n{r.stdout}\n{r.stderr}")
        if val == "0":
            for l in r.stdout.splitlines():
                if l.startswith("PROVENANCE="):
                    print(l, flush=True)
        traced = _parse_traced_kernels(r.stderr)
        assert traced == {"m8": [want], "b8": [want]}, (
            f"preflight dispatch mismatch for val={val}: want {[want]}, got {traced}"
        )
    print(f"PREFLIGHT_OK: off=[{want_old}] on=[{want_new}]", flush=True)

    seq = ["0", "1", "1", "0", "0", "1", "1", "0"]
    on_s: dict[str, list[float]] = {}
    off_s: dict[str, list[float]] = {}
    for arm in seq:
        env = _base_clean_env()
        env["MLX_OMARCHY_QMV_Q4_B8_W2"] = arm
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
        f"{'Case':<22} {'R2S8(us)':>9} {'W2Inl(us)':>10} {'Delta(us)':>10} "
        f"{'Speedup':>9} {'48x_extrap_ms':>14}  raw R2S8 / raw W2Inl"
    )
    wins = 0
    for k, on_vals in on_s.items():
        om = float(np.median(off_s[k]))
        nm = float(np.median(on_vals))
        sp = om / nm
        if sp > 1.0:
            wins += 1
        print(
            f"{k:<22} {om:>9.1f} {nm:>10.1f} {om - nm:>+10.1f} "
            f"{sp:>8.3f}x {(om - nm) * 48 / 1000:>+13.2f}  {off_s[k]} / {on_vals}"
        )
    print(f"\nWINS: {wins}/{len(on_s)}")
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--expected-rev", default=None)
    args, _rest = parser.parse_known_args()
    if args.bench:
        run_bench(_resolve_expected_rev(args.expected_rev))
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QmmVecQ4B8W2InlineContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(_resolve_expected_rev(args.expected_rev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
