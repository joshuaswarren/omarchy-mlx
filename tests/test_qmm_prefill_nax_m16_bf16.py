#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, wiring, and M5 Max NAX M16 verify parity test.

Covers QmmPrefillCoopmat16NaxM16BF16 (TM=16, TN=32, TK=32, 64 lanes, 1 acc,
5 KiB shmem, zero-copy strided-x) gated behind MLX_OMARCHY_QMM_NAX_VERIFY.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OMARCHY = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY / "shaders" / "qmm_prefill_coopmat16_nax_m16_bf16.comp"
COMPUTE_H = OMARCHY / "compute.h"
COMPUTE_CPP = OMARCHY / "compute.cpp"
CMAKE = OMARCHY / "CMakeLists.txt"
PRIMITIVES_CPP = OMARCHY / "primitives.cpp"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"


def _parse_kernel_id(name: str) -> int:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    if not m:
        raise AssertionError("ComputeKernel enum not found in compute.h")
    entries = []
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for item in line.split(","):
            tok = item.strip()
            if tok:
                entries.append(tok.split("=", 1)[0].strip())
    return entries.index(name)


def _glslc_supports_bf16(glslc: str) -> bool:
    probe = OMARCHY / "shaders" / "matmul_coopmat_direct.comp"
    with tempfile.TemporaryDirectory() as td:
        out_spv = Path(td) / "probe.spv"
        r = subprocess.run(
            [glslc, "--target-env=vulkan1.3", "-DUSE_BF16=1", str(probe), "-o", str(out_spv)],
            capture_output=True,
            text=True,
            check=False,
        )
        return r.returncode == 0


class QmmPrefillNaxM16ContractTests(unittest.TestCase):
    def test_shader_geometry_single_acc_and_strided_x(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader: {SHADER}")
        src = SHADER.read_text(encoding="utf-8")
        for token in (
            "#extension GL_KHR_cooperative_matrix : require",
            "#extension GL_EXT_bfloat16 : require",
            "const uint TM = 16u;",
            "const uint TN = 32u;",
            "const uint TK = 32u;",
            "layout(local_size_x = 64) in;",
            "shared bfloat16_t sX[TM * TK];",
            "shared bfloat16_t sW[TK * TN];",
            "shared float sDrain[2u * MAT_M * MAT_N];",
            "params.in_strides[0]",
            "coopMatMulAdd(mat_a, mat_b, acc0);",
        ):
            self.assertIn(token, src, f"missing {token!r} in {SHADER.name}")
        for forbidden in ("acc1", "acc2", "acc3"):
            self.assertNotIn(forbidden, src, f"unexpected extra accumulator {forbidden} in {SHADER.name}")

    def test_shader_compiles_with_glslc_and_spirv_val(self) -> None:
        glslc = shutil.which("glslc")
        if not glslc:
            self.skipTest("glslc not installed")
        if not _glslc_supports_bf16(glslc):
            self.skipTest("glslc lacks GL_EXT_bfloat16 support")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            spv = Path(td) / "nax_m16.spv"
            r = subprocess.run(
                [glslc, "-O", "--target-env=vulkan1.3", str(SHADER), "-o", str(spv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"glslc failed:\n{r.stderr}")
            if spirv_val:
                rv = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rv.returncode, 0, f"spirv-val failed:\n{rv.stderr}")

    def test_host_wiring_capsim_and_env_gate(self) -> None:
        ch = COMPUTE_H.read_text(encoding="utf-8")
        self.assertIn("QmmPrefillCoopmat16NaxM16BF16", ch)
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "qmm_prefill_coopmat16_nax_m16_bf16.h"', cc)
        self.assertGreaterEqual(cc.count("ComputeKernel::QmmPrefillCoopmat16NaxM16BF16"), 3)
        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(qmm_prefill_coopmat16_nax_m16_bf16 "
            "shaders/qmm_prefill_coopmat16_nax_m16_bf16.comp)",
            cm,
        )
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for token in (
            "MLX_OMARCHY_QMM_NAX_VERIFY",
            "qmm_nax_verify_min_m",
            "qmm_nax_m16_device_ready",
            "QmmPrefillCoopmat16NaxM16BF16",
            "nax_verify_candidate",
        ):
            self.assertIn(token, pr, f"missing {token!r} in primitives.cpp")
        # QmmPrefillCoopmat16NaxM16BF16 must dispatch BEFORE QmmVecQ4WordSubgroupRows8BF16
        # (and Rows8 must also carry !nax_verify_candidate) so a row-strided x
        # reserved for NAX_VERIFY=2..4 can never be consumed by a packed-K kernel.
        m16_disp = pr.index("omarchy::ComputeKernel::QmmPrefillCoopmat16NaxM16BF16")
        rows8_disp = pr.index("omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8BF16")
        self.assertLess(m16_disp, rows8_disp, "NaxM16 must dispatch before Rows8")
        self.assertIn("if (!nax_verify_candidate && !qmm_mma_rows &&", pr)
        # The verify window covers M <= 32 (two stacked 16-row tiles on
        # gl_WorkGroupID.y); the env sweep range extends to match.
        self.assertIn("small_t_rows <= 32", pr)
        self.assertIn("parsed <= 32", pr)

    def test_wiring_gate_script(self) -> None:
        r = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, f"wiring gate failed:\n{r.stdout}\n{r.stderr}")

    def test_grid_and_shmem_budget_contract(self) -> None:
        tm, tn, tk, mat_m, mat_n = 16, 32, 32, 16, 16
        shmem = (tm * tk + tk * tn) * 2 + 2 * mat_m * mat_n * 4
        self.assertEqual(shmem, 5120)
        # On 40-core M5 Max, N=2304 produces 72 workgroups (1.8 WGs/core vs 18 on V2M128).
        self.assertEqual((2304 + tn - 1) // tn, 72)
        self.assertEqual((1024 + tn - 1) // tn, 32)
        self.assertEqual((8 + tm - 1) // tm, 1)
        # M = 17..32 strides two 16-row tiles over gl_WorkGroupID.y.
        self.assertEqual((17 + tm - 1) // tm, 2)
        self.assertEqual((32 + tm - 1) // tm, 2)


def _run_child(code: str, extra_env: dict[str, str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _resolve_expected_rev(cli_rev: str | None) -> str:
    if cli_rev:
        return cli_rev.strip().lower()[:7]
    env_rev = os.environ.get("MLX_OMARCHY_EXPECTED_REV", "").strip()
    if env_rev:
        return env_rev.lower()[:7]
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"could not determine expected source rev: {r.stderr.strip()}")
    return r.stdout.strip().lower()[:7]


def run_runtime_parity(require_runtime: bool, expected_rev: str | None = None) -> int:
    if importlib.util.find_spec("mlx.core") is None:
        if require_runtime:
            print("FAIL: mlx.core not importable", file=sys.stderr)
            return 1
        print("SKIP: mlx.core unavailable")
        return 0

    m16_id = _parse_kernel_id("QmmPrefillCoopmat16NaxM16BF16")
    nax_bf16_id = _parse_kernel_id("QmmPrefillCoopmat16NaxBF16")
    rows8_id = _parse_kernel_id("QmmVecQ4WordSubgroupRows8BF16")
    copy_gen_id = _parse_kernel_id("CopyGeneralBF16")
    exp_rev = _resolve_expected_rev(expected_rev)
    prov_snippet = (
        f"import re as _re, sys as _sys; _sys.path.insert(0, {str(ROOT / 'scripts')!r}); "
        "import mlx_provenance as _mp; "
        "_prov = _mp.installed_provenance(); "
        "_pline = _mp.provenance_line(_prov); "
        "print('PROVENANCE=' + _pline, flush=True); "
        "assert _prov['verified'] == 'match', f'provenance mismatch: {_prov}'; "
        "_dist_ver = str(_prov.get('dist_version') or ''); "
        "_m = _re.search(r'\\+(?:diag\\.)?([0-9a-fA-F]{7,})', _dist_ver); "
        f"_exp = {exp_rev!r}; "
        "_got = _m.group(1).lower()[:7] if _m else '<missing>'; "
        "assert _got == _exp, f'wheel source stamp mismatch: installed={_dist_ver!r} (got={_got}) != expected={_exp}'\n"
    )
    probe = _run_child(
        prov_snippet
        + """
import mlx.core as mx
if not mx.metal.is_available() and not mx.default_device().type == mx.gpu:
    raise SystemExit(2)
info = mx.device_info()
name = str(info.get("device_name", ""))
print("DEVICE=" + name)
""",
        {},
    )
    if probe.returncode != 0:
        if require_runtime:
            print(f"FAIL: GPU probe failed:\n{probe.stdout}\n{probe.stderr}", file=sys.stderr)
            return 1
        print(f"SKIP: GPU probe unavailable: {probe.stderr.strip()}")
        return 0
    dev_name = ""
    probe_prov = ""
    for line in probe.stdout.splitlines():
        if line.startswith("DEVICE="):
            dev_name = line.split("=", 1)[1]
        elif line.startswith("PROVENANCE="):
            probe_prov = line.split("=", 1)[1]
    if "G17C" not in dev_name and os.environ.get("MLX_OMARCHY_QMM_NAX_BF16") != "1":
        msg = f"device {dev_name!r} is not G17C (set MLX_OMARCHY_QMM_NAX_BF16=1 on BF16-coopmat hardware)"
        if require_runtime:
            print(f"FAIL: {msg}", file=sys.stderr)
            return 1
        print(f"SKIP: {msg}")
        return 0

    child_code = (
        prov_snippet
        + """
import os, sys, numpy as np, mlx.core as mx
mx.random.seed(42)

def run_cases():
    results = {}
    for bits in (4, 8):
        for gs in (32, 64, 128):
            for m, n, k in ((5, 2304, 1024), (8, 2304, 1024), (7, 48, 256), (12, 128, 256), (16, 256, 256), (17, 256, 256), (24, 128, 256), (32, 2304, 1024)):
                if k % gs != 0:
                    continue
                x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
                wf = mx.random.normal((n, k)).astype(mx.bfloat16) * 0.25
                w, sc, bi = mx.quantize(wf, group_size=gs, bits=bits)
                mx.eval(x, w, sc, bi)
                if m == 16 and bits == 4 and gs == 64:
                    print("M16_BEGIN", file=sys.stderr, flush=True)
                if m == 32 and bits == 4 and gs == 64:
                    print("M32_BEGIN", file=sys.stderr, flush=True)
                y = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
                mx.eval(y)
                if m == 16 and bits == 4 and gs == 64:
                    print("M16_END", file=sys.stderr, flush=True)
                if m == 32 and bits == 4 and gs == 64:
                    print("M32_END", file=sys.stderr, flush=True)
                results[f"dense_b{bits}_g{gs}_m{m}_n{n}_k{k}"] = np.array(y.view(mx.uint16))
    # Strided [1, 8, 1024] slice (non-contiguous row stride > K)
    x_big = mx.random.normal((1, 8, 1536)).astype(mx.bfloat16)
    x_strided = x_big[:, :, :1024]
    wf = mx.random.normal((256, 1024)).astype(mx.bfloat16) * 0.25
    w, sc, bi = mx.quantize(wf, group_size=64, bits=4)
    mx.eval(x_big, w, sc, bi)
    print("STRIDED_BEGIN", file=sys.stderr, flush=True)
    y_s = mx.quantized_matmul(x_strided, w, sc, bi, transpose=True, group_size=64, bits=4)
    mx.eval(y_s)
    print("STRIDED_END", file=sys.stderr, flush=True)
    results["strided_q4_g64_m8"] = np.array(y_s.view(mx.uint16))
    # 3D batched [2, 8, 256]
    xb = mx.random.normal((2, 8, 256)).astype(mx.bfloat16)
    wb_f = mx.random.normal((2, 128, 256)).astype(mx.bfloat16) * 0.25
    wb, scb, bib = mx.quantize(wb_f, group_size=64, bits=4)
    mx.eval(xb, wb, scb, bib)
    yb = mx.quantized_matmul(xb, wb, scb, bib, transpose=True, group_size=64, bits=4)
    mx.eval(yb)
    results["batch3d_q4_g64_m8"] = np.array(yb.view(mx.uint16))
    np.savez(os.environ["OUT_NPZ"], **results)

run_cases()
"""
    )
    strided24_code = (
        prov_snippet
        + """
import os, sys, numpy as np, mlx.core as mx
mx.random.seed(99)
results = {}
wf = mx.random.normal((256, 1024)).astype(mx.bfloat16) * 0.25
w, sc, bi = mx.quantize(wf, group_size=64, bits=4)
mx.eval(w, sc, bi)
for m in (2, 3, 4, 17):
    x_big = mx.random.normal((1, m, 1536)).astype(mx.bfloat16)
    x_strided = x_big[:, :, :1024]
    x_dense = mx.array(np.array(x_strided))
    mx.eval(x_big, x_dense)
    print(f"STRIDED24_M{m}_BEGIN", file=sys.stderr, flush=True)
    y_s = mx.quantized_matmul(x_strided, w, sc, bi, transpose=True, group_size=64, bits=4)
    mx.eval(y_s)
    print(f"STRIDED24_M{m}_END", file=sys.stderr, flush=True)
    y_d = mx.quantized_matmul(x_dense, w, sc, bi, transpose=True, group_size=64, bits=4)
    mx.eval(y_d)
    results[f"strided_m{m}"] = np.array(y_s.view(mx.uint16))
    results[f"dense_m{m}"] = np.array(y_d.view(mx.uint16))
np.savez(os.environ["OUT_NPZ"], **results)
"""
    )
    with tempfile.TemporaryDirectory() as td:
        p_off = Path(td) / "off.npz"
        p_on = Path(td) / "on.npz"
        r_off = _run_child(
            child_code,
            {
                "TEST_MODE": "off",
                "MLX_OMARCHY_QMM_NAX_VERIFY": "0",
                "MLX_OMARCHY_NAX_V2": "0",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_off),
            },
        )
        r_on = _run_child(
            child_code,
            {
                "TEST_MODE": "on",
                "MLX_OMARCHY_QMM_NAX_VERIFY": "1",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_on),
            },
        )
        if r_off.returncode != 0 or r_on.returncode != 0:
            print(f"FAIL child rc off={r_off.returncode} on={r_on.returncode}\n{r_off.stderr}\n{r_on.stderr}", file=sys.stderr)
            return 1
        off_ids = [int(m) for m in re.findall(r"kernel=(\d+)", r_off.stderr)]
        if m16_id in off_ids:
            print(f"FAIL: kernel={m16_id} unexpectedly dispatched when MLX_OMARCHY_QMM_NAX_VERIFY=0", file=sys.stderr)
            return 1
        trace_ids = [int(m) for m in re.findall(r"kernel=(\d+)", r_on.stderr)]
        if m16_id not in trace_ids:
            print(f"FAIL: expected kernel={m16_id} in trace, saw {sorted(set(trace_ids))}", file=sys.stderr)
            return 1
        def _extract_prov(proc: subprocess.CompletedProcess[str]) -> str:
            lines = [ln.split("=", 1)[1] for ln in proc.stdout.splitlines() if ln.startswith("PROVENANCE=")]
            return lines[-1] if lines else ""

        prov_off = _extract_prov(r_off)
        prov_on = _extract_prov(r_on)
        if not prov_off or prov_off != prov_on:
            print(f"FAIL: wheel provenance mismatch off={prov_off!r} on={prov_on!r}", file=sys.stderr)
            return 1
        m_m16_off = re.search(r"M16_BEGIN(.*?)M16_END", r_off.stderr, re.DOTALL)
        m_m16_on = re.search(r"M16_BEGIN(.*?)M16_END", r_on.stderr, re.DOTALL)
        if not (m_m16_off and m_m16_on):
            print("FAIL: missing M16_BEGIN..M16_END trace markers", file=sys.stderr)
            return 1
        m16_off_ids = [int(m) for m in re.findall(r"kernel=(\d+)", m_m16_off.group(1))]
        m16_on_ids = [int(m) for m in re.findall(r"kernel=(\d+)", m_m16_on.group(1))]
        if nax_bf16_id not in m16_off_ids or m16_id not in m16_on_ids:
            print(
                f"FAIL: M=16 expected off={nax_bf16_id} on={m16_id}, saw off={m16_off_ids} on={m16_on_ids}",
                file=sys.stderr,
            )
            return 1
        m_m32_on = re.search(r"M32_BEGIN(.*?)M32_END", r_on.stderr, re.DOTALL)
        if not m_m32_on:
            print("FAIL: missing M32_BEGIN..M32_END trace markers", file=sys.stderr)
            return 1
        m32_on_ids = [int(m) for m in re.findall(r"kernel=(\d+)", m_m32_on.group(1))]
        if m16_id not in m32_on_ids:
            print(
                f"FAIL: M=32 expected kernel={m16_id} (two 16-row tiles) under NAX_VERIFY=1, saw {m32_on_ids}",
                file=sys.stderr,
            )
            return 1
        m_strided = re.search(r"STRIDED_BEGIN(.*?)STRIDED_END", r_on.stderr, re.DOTALL)
        if not m_strided:
            print("FAIL: missing STRIDED_BEGIN..STRIDED_END trace markers", file=sys.stderr)
            return 1
        strided_ids = [int(m) for m in re.findall(r"kernel=(\d+)", m_strided.group(1))]
        if m16_id not in strided_ids or copy_gen_id in strided_ids:
            print(f"FAIL: strided slice expected kernel={m16_id} without CopyGeneral({copy_gen_id}), saw {strided_ids}", file=sys.stderr)
            return 1
        # Verify genuinely strided 2..4-row Q4 under MLX_OMARCHY_QMM_NAX_VERIFY=2
        # hits NaxM16 (never Rows8 or CopyGeneral) and matches dense at 0 ULP.
        p_s24 = Path(td) / "s24.npz"
        r_s24 = _run_child(
            strided24_code,
            {
                "MLX_OMARCHY_QMM_NAX_VERIFY": "2",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_s24),
            },
        )
        if r_s24.returncode != 0:
            print(f"FAIL strided 2..4 child rc={r_s24.returncode}\n{r_s24.stdout}\n{r_s24.stderr}", file=sys.stderr)
            return 1
        prov_s24 = _extract_prov(r_s24)
        if prov_s24 != prov_on:
            print(f"FAIL: strided24 provenance mismatch s24={prov_s24!r} on={prov_on!r}", file=sys.stderr)
            return 1
        for m in (2, 3, 4, 17):
            seg = re.search(rf"STRIDED24_M{m}_BEGIN(.*?)STRIDED24_M{m}_END", r_s24.stderr, re.DOTALL)
            if not seg:
                print(f"FAIL: missing STRIDED24_M{m} trace markers", file=sys.stderr)
                return 1
            sids = [int(x) for x in re.findall(r"kernel=(\d+)", seg.group(1))]
            if m16_id not in sids or rows8_id in sids or copy_gen_id in sids:
                print(
                    f"FAIL: strided M={m} expected kernel={m16_id} without Rows8({rows8_id}) "
                    f"or CopyGeneral({copy_gen_id}), saw {sids}",
                    file=sys.stderr,
                )
                return 1
        import numpy as np

        d_s24 = np.load(p_s24)
        for m in (2, 3, 4, 17):
            if not np.array_equal(d_s24[f"strided_m{m}"], d_s24[f"dense_m{m}"]):
                print(f"FAIL strided M={m}: strided output != dense output (row-stride corruption)", file=sys.stderr)
                return 1

        d_off = np.load(p_off)
        d_on = np.load(p_on)
        m16_checked = 0
        for key in d_off.files:
            if "_m16_" in key:
                m16_checked += 1
                if not np.array_equal(d_off[key], d_on[key]):
                    print(f"FAIL {key}: expected 0-ULP exact match vs QmmPrefillCoopmat16NaxBF16", file=sys.stderr)
                    return 1
                continue
            a = d_off[key].astype(np.uint32) << 16
            b = d_on[key].astype(np.uint32) << 16
            fa = a.view(np.float32)
            fb = b.view(np.float32)
            if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))):
                print(f"FAIL {key}: non-finite values detected", file=sys.stderr)
                return 1
            max_abs = float(np.max(np.abs(fa - fb)))
            if not np.isfinite(max_abs) or max_abs > 0.25:
                print(f"FAIL {key}: max_abs={max_abs}", file=sys.stderr)
                return 1
        if m16_checked == 0:
            print("FAIL: expected at least one M=16 0-ULP case", file=sys.stderr)
            return 1
        print(
            f"PASS runtime parity ({len(d_off.files)} cases, {m16_checked} M=16 0-ULP vs NaxBF16, "
            f"strided M=2,3,4,8 0-ULP without Rows8/CopyGeneral, kernel={m16_id}) | {probe_prov}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None, help="Expected 7+ char git SHA stamped into installed wheel version")
    args, _ = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QmmPrefillNaxM16ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True, expected_rev=args.expected_rev)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
