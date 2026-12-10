#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, wiring, and 0-ULP parity test for
InklingMessageGatePostNormR64Vec2Sg32BF16 / Batch4R64Vec2Sg32BF16.

Verifies the 288-WG coalesced R64 vec2 MessageGatePost + coherent last-WG
RmsNormCastVec4 tail that eliminates 96 InklingRmsNormCastVec4Sg32BF16
dispatches and 96 global pipeline barriers per Inkling-2-Mini decode (N=1)
and MTP verify (N=2..8) step at 0 ULP.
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
SHADER = OMARCHY / "shaders" / "inkling_message_gate_post_norm_r64_vec2_sg32.comp"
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


class InklingMgPostNormR64Vec2ContractTests(unittest.TestCase):
    def test_shader_structure_barrier_safety_and_last_wg_tail(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader: {SHADER}")
        src = SHADER.read_text(encoding="utf-8")
        for token in (
            "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;",
            "coherent buffer YScratchBuf",
            "coherent buffer TicketBuf",
            "memoryBarrierBuffer();",
            "atomicAdd(ticket.values[",
            "inversesqrt(total_sq / float(D) + params.alpha)",
            "pack_bf16_vec4",
        ):
            self.assertIn(token, src, f"missing {token!r} in {SHADER.name}")
        # Never return early on d >= D before barrier() in a last-WG kernel.
        self.assertNotIn("if (d >= D) {\n    return;", src, "early return on d >= D deadlocks barrier()")
        self.assertNotIn("if (d >= D) return;", src, "early return on d >= D deadlocks barrier()")

    def test_both_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            for batch_mode in (0, 1):
                macro = f"-DBATCH_MODE={batch_mode}"
                if glslc:
                    spv = Path(td) / f"glslc_b{batch_mode}.spv"
                    r = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", macro, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(r.returncode, 0, f"glslc {macro} failed:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val (glslc {macro}) failed:\n{rv.stderr}")
                if glslang:
                    spv = Path(td) / f"glslang_b{batch_mode}.spv"
                    r = subprocess.run(
                        [glslang, "-V", "-Os", "--target-env", "vulkan1.3", macro, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(r.returncode, 0, f"glslangValidator {macro} failed:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val (glslang {macro}) failed:\n{rv.stderr}")

    def test_host_wiring_capsim_and_prefill_guard(self) -> None:
        ch = COMPUTE_H.read_text(encoding="utf-8")
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        cm = CMAKE.read_text(encoding="utf-8")
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for kname in (
            "InklingMessageGatePostNormR64Vec2Sg32BF16",
            "InklingMessageGatePostNormBatch4R64Vec2Sg32BF16",
        ):
            self.assertIn(kname, ch)
            self.assertGreaterEqual(cc.count(f"ComputeKernel::{kname}"), 2)
            self.assertIn(kname, pr)
        self.assertIn("inkling_message_gate_post_norm_r64_vec2_sg32_bf16", cm)
        self.assertIn("inkling_message_gate_post_norm_batch4_r64_vec2_sg32_bf16", cm)
        # Ensure InklingMessageGatePostNorm::eval_gpu guards R64Vec2 with capsim + split_ticket_binding
        start = pr.index("void InklingMessageGatePostNorm::eval_gpu(")
        end = pr.index("bool InklingQkvrNorm::use_fallback(", start)
        body = pr[start:end]
        for token in (
            "encoder.split_ticket_binding()",
            "capsim::require_backed",
            "MLX_OMARCHY_INKLING_MG_POST_VEC2",
            "InklingMessageGatePostTileF32",
        ):
            self.assertIn(token, body, f"missing {token!r} in InklingMessageGatePostNorm::eval_gpu")

    def test_wiring_gate_script(self) -> None:
        r = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(r.returncode, 0, f"wiring gate failed:\n{r.stdout}\n{r.stderr}")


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


def _run_child(code: str, extra_env: dict[str, str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("MLX_OMARCHY_CAPS_SIM", None)
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_runtime_parity(require_runtime: bool, expected_rev: str | None = None) -> int:
    if importlib.util.find_spec("mlx.core") is None:
        if require_runtime:
            print("FAIL: mlx.core not importable", file=sys.stderr)
            return 1
        print("SKIP: mlx.core unavailable")
        return 0

    exp_rev = _resolve_expected_rev(expected_rev)
    k_n1 = _parse_kernel_id("InklingMessageGatePostNormR64Vec2Sg32BF16")
    k_b4 = _parse_kernel_id("InklingMessageGatePostNormBatch4R64Vec2Sg32BF16")
    k_norm = _parse_kernel_id("InklingRmsNormCastVec4Sg32BF16")
    k_tile = _parse_kernel_id("InklingMessageGatePostTileF32")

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
    child_code = (
        prov_snippet
        + """
import os, sys, numpy as np, mlx.core as mx
mx.random.seed(77)
out = {}
# Cover decode (N=1), MTP verify (N=2..8), ragged D (20, 28, not multiple of 8),
# full Inkling-2-Mini D=2304, strided h/msg views, and prefill N=64.
cases = [
    ("n1_d2304", 1, 2304, False),
    ("n2_d2304", 2, 2304, False),
    ("n4_d2304", 4, 2304, False),
    ("n5_d2304", 5, 2304, False),
    ("n7_d2304", 7, 2304, False),
    ("n8_d2304", 8, 2304, False),
    ("n1_d20_ragged", 1, 20, False),
    ("n6_d28_ragged", 6, 28, False),
    ("n8_d2304_strided", 8, 2304, True),
    ("n64_d2304_prefill", 64, 2304, False),
]
for label, n, d, strided in cases:
    st = (mx.random.normal((1, n, 64)) * 0.5).astype(mx.bfloat16)
    wf = (mx.random.normal((d, 64)) * 0.2).astype(mx.float32)
    wm = (mx.random.normal((d, 64)) * 0.2).astype(mx.float32)
    lnw = (mx.random.uniform(0.5, 1.5, shape=(d,))).astype(mx.bfloat16)
    if strided:
        h_big = mx.random.normal((1, n, d + 64)).astype(mx.float32)
        m_big = mx.random.normal((1, n, d + 64)).astype(mx.float32)
        h = h_big[:, :, :d]
        m = m_big[:, :, :d]
        mx.eval(st, wf, wm, lnw, h_big, m_big)
    else:
        h = mx.random.normal((1, n, d)).astype(mx.float32)
        m = mx.random.normal((1, n, d)).astype(mx.float32)
        mx.eval(st, wf, wm, lnw, h, m)
    print(f"CASE_{label}_BEGIN", file=sys.stderr, flush=True)
    y = mx.fast.inkling_message_gate_post_norm(st, wf, wm, h, m, lnw, 1e-6)
    mx.eval(y)
    print(f"CASE_{label}_END", file=sys.stderr, flush=True)
    out[label] = np.array(y.view(mx.uint16))
np.savez(os.environ["OUT_NPZ"], **out)
"""
    )

    with tempfile.TemporaryDirectory() as td:
        p_off = Path(td) / "off.npz"
        p_on = Path(td) / "on.npz"
        r_off = _run_child(
            child_code,
            {
                "MLX_OMARCHY_INKLING_FUSE_MGNORM": "0",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_off),
            },
        )
        r_on = _run_child(
            child_code,
            {
                "MLX_OMARCHY_INKLING_FUSE_MGNORM": "1",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_on),
            },
        )
        if r_off.returncode != 0 or r_on.returncode != 0:
            print(
                f"FAIL child rc off={r_off.returncode} on={r_on.returncode}\n"
                f"{r_off.stdout}\n{r_off.stderr}\n{r_on.stdout}\n{r_on.stderr}",
                file=sys.stderr,
            )
            return 1

        def _extract_prov(proc: subprocess.CompletedProcess[str]) -> str:
            lines = [ln.split("=", 1)[1] for ln in proc.stdout.splitlines() if ln.startswith("PROVENANCE=")]
            return lines[-1] if lines else ""

        prov_off = _extract_prov(r_off)
        prov_on = _extract_prov(r_on)
        if not prov_off or prov_off != prov_on:
            print(f"FAIL: wheel provenance mismatch off={prov_off!r} on={prov_on!r}", file=sys.stderr)
            return 1

        import numpy as np

        d_off = np.load(p_off)
        d_on = np.load(p_on)
        for key in d_off.files:
            if not np.array_equal(d_off[key], d_on[key]):
                a = (d_off[key].astype(np.uint32) << 16).view(np.float32)
                b = (d_on[key].astype(np.uint32) << 16).view(np.float32)
                max_abs = float(np.max(np.abs(a - b)))
                print(f"FAIL {key}: expected 0-ULP bit-exact match, max_abs={max_abs}", file=sys.stderr)
                return 1
            seg = re.search(rf"CASE_{key}_BEGIN(.*?)CASE_{key}_END", r_on.stderr, re.DOTALL)
            if not seg:
                print(f"FAIL: missing trace markers for {key}", file=sys.stderr)
                return 1
            kids = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", seg.group(1)) if int(x) != 0]
            if key.startswith("n64_"):
                if k_tile not in kids:
                    print(f"FAIL {key}: expected prefill tile kernel={k_tile}, saw {kids}", file=sys.stderr)
                    return 1
            elif key.startswith("n1_"):
                if kids != [k_n1] or k_norm in kids:
                    print(f"FAIL {key}: expected single fused kernel=[{k_n1}] (no RmsNormCast {k_norm}), saw {kids}", file=sys.stderr)
                    return 1
            else:
                if kids != [k_b4] or k_norm in kids:
                    print(f"FAIL {key}: expected single fused batch4 kernel=[{k_b4}] (no RmsNormCast {k_norm}), saw {kids}", file=sys.stderr)
                    return 1
        print(
            f"PASS 0-ULP runtime parity ({len(d_off.files)} cases, N=1 kernel={k_n1}, "
            f"N=2..8 kernel={k_b4}, zero RmsNormCast {k_norm}, prefill tile {k_tile}) | {prov_on}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None, help="Expected 7+ char git SHA stamped into installed wheel version")
    args, _ = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InklingMgPostNormR64Vec2ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
