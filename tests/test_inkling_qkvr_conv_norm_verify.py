#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, patch-hygiene, and 0-ULP runtime parity test
for multi-token (1 <= L <= 16) InklingQkvrConvNorm (MTP verify fusion).

Eliminates all 80 InklingShortConvBF16 dispatches, 80 global pipeline barriers,
and Q/K/V transpose copies per Inkling-2-Mini MTP verify step (L=2..8) at 0 ULP.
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
SHADER = OMARCHY / "shaders" / "inkling_qkvr_norm_sg32.comp"
COMPUTE_H = OMARCHY / "compute.h"
PRIMITIVES_CPP = OMARCHY / "primitives.cpp"
FAST_PATCH = ROOT / "patches" / "mlx-fast-inkling-kv-conv-norm.patch"
LM_PATCH_1 = ROOT / "patches" / "mlx-lm-inkling2-kv-conv-norm.patch"
LM_PATCH_2 = ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-kv-conv-norm.patch"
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


class InklingQkvrConvNormVerifyContractTests(unittest.TestCase):
    def test_shader_supports_multitoken_kv_conv_and_last_token_state_write(self) -> None:
        src = SHADER.read_text(encoding="utf-8")
        for token in (
            "read_kv_tap(",
            "t + 1u == params.count",
            "params.flags & 8u",
            "params.k_rowstride >> 2u",
            "params.v_rowstride >> 2u",
        ):
            self.assertIn(token, src, f"missing {token!r} in {SHADER.name}")

    def test_both_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            for tag, defs in (("base", []), ("kvconv", ["-DQKVR_KV_CONV=1"])):
                if glslc:
                    spv = Path(td) / f"glslc_{tag}.spv"
                    r = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(r.returncode, 0, f"glslc {tag} failed:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val (glslc {tag}) failed:\n{rv.stderr}")
                if glslang:
                    spv = Path(td) / f"glslang_{tag}.spv"
                    r = subprocess.run(
                        [glslang, "-V", "-Os", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(r.returncode, 0, f"glslangValidator {tag} failed:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val (glslang {tag}) failed:\n{rv.stderr}")

    def test_host_dispatch_and_patches_admit_l_1_to_16_and_transpose_qkv(self) -> None:
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        start = pr.index("if (conv != nullptr) {")
        end = pr.index("void InklingQkvrConvNorm::eval_gpu(", start) + 1200
        block = pr[start:end]
        self.assertIn("N == 0u || N > 16u", block)
        self.assertNotIn("N != 1u || transpose_qkv", block)
        self.assertIn("transpose_qkv_, &conv", block)

        fp = FAST_PATCH.read_text(encoding="utf-8")
        self.assertIn("q.shape(0) * q.shape(1) <= 16", fp)
        self.assertIn("row_batch", fp)
        self.assertIn("bool transpose_qkv = false", fp)
        self.assertIn("transpose_qkv_", fp)

        lp1 = LM_PATCH_1.read_text(encoding="utf-8")
        lp2 = LM_PATCH_2.read_text(encoding="utf-8")
        self.assertEqual(lp1, lp2, "patches/mlx-lm-inkling2-kv-conv-norm.patch and mlx-lm-0.32 twin diverged")
        self.assertIn("1 <= hidden_states.shape[1] <= 16", lp1)
        self.assertIn("qkv_transposed: bool = False", lp1)

    def test_sliding_window_and_new_state_index_equivalence(self) -> None:
        # Pure mathematical check: for L in 1..16 with 4-tap conv (state length 3),
        # read_kv_tap(pos) for pos = t + 0..3 and writing (r1, r2, r3) at t == L - 1
        # matches concatenated [state, x] sliding windows and trailing 3 rows.
        for L in (1, 2, 3, 4, 5, 8, 16):
            state = [-3, -2, -1]
            x = list(range(L))
            full = state + x

            def tap(pos: int, st: list[int] = state, xs: list[int] = x) -> int:
                return st[pos] if pos < 3 else xs[pos - 3]

            new_state = None
            for t in range(L):
                win = [tap(t + 0), tap(t + 1), tap(t + 2), x[t]]
                self.assertEqual(win, full[t : t + 4])
                if t + 1 == L:
                    new_state = [win[1], win[2], win[3]]
            self.assertEqual(new_state, full[-3:])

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
    k_kvconv = _parse_kernel_id("InklingQkvrNormSg32KvConvBF16")
    k_sconv = _parse_kernel_id("InklingShortConvBF16")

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
import math, os, sys, numpy as np, mlx.core as mx
mx.random.seed(123)
out = {}
Hq, Hkv, Dq, Dr = 24, 8, 128, 16
C = Hkv * Dq
alpha = 1.0 / math.sqrt(5.0)
cases = [
    ("l1_nt", 1, False, False),
    ("l2_t", 2, True, False),
    ("l3_t", 3, True, False),
    ("l5_t", 5, True, False),
    ("l8_t", 8, True, False),
    ("l8_nt", 8, False, False),
    ("l8_t_strided", 8, True, True),
    ("l16_t", 16, True, False),
]
for label, L, tqkv, strided in cases:
    q = (mx.random.normal((1, L, Hq, Dq)) * 0.5).astype(mx.bfloat16)
    qs = (mx.random.uniform(0.5, 1.5, shape=(Hq, Dq))).astype(mx.bfloat16)
    r = (mx.random.normal((1, L, Hq, Dr)) * 0.5).astype(mx.bfloat16)
    rs = (mx.random.uniform(0.5, 1.5, shape=(Hq, Dr))).astype(mx.bfloat16)
    ks = (mx.random.normal((1, 3, C)) * 0.5).astype(mx.bfloat16)
    vs = (mx.random.normal((1, 3, C)) * 0.5).astype(mx.bfloat16)
    kw = (mx.random.normal((C, 4, 1)) * 0.25).astype(mx.bfloat16)
    vw = (mx.random.normal((C, 4, 1)) * 0.25).astype(mx.bfloat16)
    if strided:
        # Simulate fused QKVRGS slice: non-contiguous k_raw/v_raw with 4-aligned row stride
        fused = (mx.random.normal((1, L, C * 3)) * 0.5).astype(mx.bfloat16)
        k_raw = fused[:, :, 0:C].reshape(1, L, Hkv, Dq)
        v_raw = fused[:, :, C:2*C].reshape(1, L, Hkv, Dq)
        mx.eval(q, qs, r, rs, ks, vs, kw, vw, fused)
    else:
        k_raw = (mx.random.normal((1, L, Hkv, Dq)) * 0.5).astype(mx.bfloat16)
        v_raw = (mx.random.normal((1, L, Hkv, Dq)) * 0.5).astype(mx.bfloat16)
        mx.eval(q, qs, r, rs, ks, vs, kw, vw, k_raw, v_raw)

    # Unfused reference
    kc, kn_ref = mx.fast.inkling_short_conv(ks, k_raw.reshape(1, L, C), kw, alpha)
    vc, vn_ref = mx.fast.inkling_short_conv(vs, v_raw.reshape(1, L, C), vw, alpha)
    qr, kr, vr, rr = mx.fast.inkling_qkvr_norm(
        q, qs, kc.reshape(1, L, Hkv, Dq), vc.reshape(1, L, Hkv, Dq), r, rs,
        10.0, 10.0, 1.0, 1e-6, tqkv,
    )
    mx.eval(qr, kr, vr, rr, kn_ref, vn_ref)

    print(f"CASE_{label}_BEGIN", file=sys.stderr, flush=True)
    qf, kf, vf, rf, kn_f, vn_f = mx.fast.inkling_qkvr_conv_norm(
        q, qs, k_raw, v_raw, r, rs, ks, kw, vs, vw,
        10.0, 10.0, alpha, 1.0, 1e-6, tqkv,
    )
    mx.eval(qf, kf, vf, rf, kn_f, vn_f)
    print(f"CASE_{label}_END", file=sys.stderr, flush=True)

    for tag_i, (a, b) in enumerate(((qr, qf), (kr, kf), (vr, vf), (rr, rf), (kn_ref, kn_f), (vn_ref, vn_f))):
        if not np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16))):
            raise AssertionError(f"0-ULP mismatch on {label} output {tag_i}")
print("ALL_PARITY_OK", flush=True)
"""
    )

    r = _run_child(child_code, {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
    if r.returncode != 0 or "ALL_PARITY_OK" not in r.stdout:
        print(f"FAIL runtime rc={r.returncode}\n{r.stdout}\n{r.stderr}", file=sys.stderr)
        return 1
    prov_lines = [ln.split("=", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("PROVENANCE=")]
    prov = prov_lines[-1] if prov_lines else ""
    for label in ("l1_nt", "l2_t", "l3_t", "l5_t", "l8_t", "l8_nt", "l8_t_strided", "l16_t"):
        seg = re.search(rf"CASE_{label}_BEGIN(.*?)CASE_{label}_END", r.stderr, re.DOTALL)
        if not seg:
            print(f"FAIL: missing trace markers for {label}", file=sys.stderr)
            return 1
        kids = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", seg.group(1)) if int(x) != 0]
        if kids != [k_kvconv] or k_sconv in kids:
            print(f"FAIL {label}: expected single kernel=[{k_kvconv}] (no ShortConv {k_sconv}), saw {kids}", file=sys.stderr)
            return 1
    print(f"PASS 0-ULP runtime parity (8 cases L=1..16 + strided + transpose_qkv, kernel={k_kvconv}) | {prov}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None, help="Expected 7+ char git SHA stamped into installed wheel version")
    args, _ = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InklingQkvrConvNormVerifyContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
