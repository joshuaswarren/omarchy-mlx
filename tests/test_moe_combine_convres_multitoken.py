#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and live GPU parity tests for extending
InklingMoeCombine + InklingPostMlpConvResSplit(Apply)CombineSg32BF16 from
L == 1 decode to multi-token L = 1..8 MTP verify (0-ULP bit-exact, -48
InklingMoeCombine dispatches/barriers/DRAM buffers per verify step)."""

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
    / "inkling_post_mlp_conv_res.comp"
)
FUSED_CHAIN_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "fused_chain.cpp"
PRIMITIVES_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
TEST_FUSED_CHAIN_CPP = ROOT / "overlay" / "tests" / "omarchy" / "test_fused_chain.cpp"


def _parse_kernel_enum_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:[^{]*\{(.*?)\};", text, re.S)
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


class MoeCombineConvResMultiTokenContractTests(unittest.TestCase):
    def test_shader_and_host_support_multitoken_combine_fold(self) -> None:
        shader = SHADER.read_text(encoding="utf-8")
        self.assertIn("uint16_t combine_x(", shader)
        # Multi-token read_win must distinguish pos - Km1 == l (reuse g_x) from
        # earlier window tokens t = pos - Km1 < l (compute combine_x(b * L + t)).
        self.assertRegex(shader, r"pos\s*-\s*Km1")
        self.assertIn("combine_x(b * L + t", shader)
        self.assertIn("combine_x(bl, C, c)", shader)

        fc = FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        # Planner admits L in 1..8 (not hard-coded x.shape(1) != 1).
        self.assertRegex(
            fc,
            r"x\.ndim\(\)\s*!=\s*3\s*\|\|\s*x\.shape\(1\)\s*<\s*1\s*\|\|\s*x\.shape\(1\)\s*>\s*8",
        )

        prim = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertRegex(
            prim,
            r"L\s*==\s*0u?\s*\|\|\s*L\s*>\s*8u?",
        )
        self.assertIn("B * L * tk * C", prim)
        self.assertIn("B * L * tk", prim)

        cpp_test = TEST_FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        self.assertIn("multi-token", cpp_test.lower())

    def test_all_post_mlp_conv_res_shader_variants_compile(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            [],
            ["-DUSE_SG32=1"],
            ["-DUSE_SG32=1", "-DUSE_SPLIT=1"],
            ["-DUSE_SG32=1", "-DUSE_SPLIT=1", "-DUSE_LASTWG_APPLY=1"],
            ["-DUSE_SG32=1", "-DUSE_SPLIT=1", "-DUSE_COMBINE=1"],
            ["-DUSE_SG32=1", "-DUSE_SPLIT=1", "-DUSE_LASTWG_APPLY=1", "-DUSE_COMBINE=1"],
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
                    if spirv_val:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True,
                            text=True,
                            timeout=60,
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
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                    self.assertEqual(
                        r.returncode, 0, f"glslangValidator failed ({defines}): {r.stdout}\n{r.stderr}"
                    )
                    if spirv_val:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")

    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = _parse_kernel_enum_ids()
        for k in (
            "InklingMoeCombineBF16",
            "InklingPostMlpConvResSplitSg32BF16",
            "InklingPostMlpConvResSplitApplySg32BF16",
            "InklingPostMlpConvResSplitCombineSg32BF16",
            "InklingPostMlpConvResSplitApplyCombineSg32BF16",
        ):
            self.assertIn(k, ids)
        sample = (
            "CASE_BEGIN:l5\n"
            f"[rtmod] DISPATCH kernel={ids['InklingPostMlpConvResSplitApplyCombineSg32BF16']} count=1\n"
            "CASE_END:l5\n"
        )
        self.assertEqual(
            _parse_case_kernels(sample),
            {"l5": [ids["InklingPostMlpConvResSplitApplyCombineSg32BF16"]]},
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
# Cover Inkling-2-Mini decode (L=1), MTP verify (L=2,3,4,5,6,8), non-256-aligned C=600,
# B=2 multi-batch L=3, and K=4 conv window across both SplitCombine and SplitApplyCombine.
cases = [
    ("L1_C2304_TK6", 1, 1, 6, 2304),
    ("L2_C2304_TK6", 1, 2, 6, 2304),
    ("L3_C2304_TK6", 1, 3, 6, 2304),
    ("L4_C2304_TK6", 1, 4, 6, 2304),
    ("L5_C2304_TK6", 1, 5, 6, 2304),
    ("L8_C2304_TK6", 1, 8, 6, 2304),
    ("L5_C600_TK8",  1, 5, 8,  600),
    ("B2_L3_C512",   2, 3, 6,  512),
]

def _hash_outs(outs):
    h = hashlib.sha256()
    for a in outs:
        arr = np.asarray(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite output shape={a.shape} dtype={a.dtype}")
        h.update(arr.tobytes())
    return h.hexdigest()

for name, B, L, TK, C in cases:
    K = 4
    experts = mx.array(rng.normal(0.0, 0.5, (B, L, TK, C)).astype(np.float32)).astype(mx.bfloat16)
    route = mx.array(rng.uniform(0.0, 1.0, (B, L, TK)).astype(np.float32))
    st = mx.array(rng.normal(0.0, 0.5, (B, K - 1, C)).astype(np.float32)).astype(mx.bfloat16)
    cw = mx.array(rng.normal(0.0, 0.25, (C, K, 1)).astype(np.float32)).astype(mx.bfloat16)
    res = mx.array(rng.normal(0.0, 0.5, (B, L, C)).astype(np.float32))
    mx.eval(experts, route, st, cw, res)

    def _build(keep_x=False):
        x = mx.fast.inkling_moe_combine(experts, route)
        nh, nst, nn = mx.fast.inkling_post_mlp_conv_res(st, x, cw, res, 0.4472136, 1e-6)
        return ([nh, nst, nn, x] if keep_x else [nh, nst, nn])

    print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
    ys = _build(keep_x=False)
    mx.eval(*ys)
    print(f"CASE_END:{name}", file=sys.stderr, flush=True)
    out[name] = _hash_outs(ys)

    if name == "L5_C2304_TK6":
        print("CASE_BEGIN:L5_replay", file=sys.stderr, flush=True)
        ys_rep = _build(keep_x=False)
        mx.eval(*ys_rep)
        print("CASE_END:L5_replay", file=sys.stderr, flush=True)
        out["L5_replay"] = _hash_outs(ys_rep)

        print("CASE_BEGIN:L5_held_x_safety", file=sys.stderr, flush=True)
        ys_held = _build(keep_x=True)
        mx.eval(*ys_held[:3])
        mx.eval(ys_held[3])
        print("CASE_END:L5_held_x_safety", file=sys.stderr, flush=True)
        out["L5_held_x_safety"] = _hash_outs(ys_held)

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
    comb_id = ids["InklingMoeCombineBF16"]
    split_comb_id = ids["InklingPostMlpConvResSplitCombineSg32BF16"]
    split_apply_comb_id = ids["InklingPostMlpConvResSplitApplyCombineSg32BF16"]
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

    for apply_flag, expected_comb_kernel in (("0", split_comb_id), ("1", split_apply_comb_id)):
        fused, fused_k, fused_err = _run(
            {
                "MLX_OMARCHY_FUSED_CHAIN": "1",
                "MLX_OMARCHY_INKLING_CONVRES_FUSED": apply_flag,
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
            }
        )
        unfused, unfused_k, _ = _run(
            {
                "MLX_OMARCHY_FUSED_CHAIN": "0",
                "MLX_OMARCHY_INKLING_CONVRES_FUSED": apply_flag,
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
            }
        )
        fold_cases = [
            "L1_C2304_TK6",
            "L2_C2304_TK6",
            "L3_C2304_TK6",
            "L4_C2304_TK6",
            "L5_C2304_TK6",
            "L5_replay",
            "L8_C2304_TK6",
            "L5_C600_TK8",
            "B2_L3_C512",
        ]
        for name in fold_cases:
            assert fused[name] == unfused[name], (
                f"0-ULP mismatch ({name}, apply={apply_flag}): fused={fused[name]} unfused={unfused[name]}"
            )
            fk = fused_k.get(name, [])
            uk = unfused_k.get(name, [])
            assert expected_comb_kernel in fk, (
                f"{name} (apply={apply_flag}): expected {expected_comb_kernel} in {fk}\n{fused_err}"
            )
            assert comb_id not in fk, f"{name}: InklingMoeCombineBF16 ({comb_id}) should be skipped in {fk}"
            assert comb_id in uk, f"{name}: baseline must dispatch InklingMoeCombineBF16 ({comb_id}), got {uk}"
            assert len(fk) + 1 == len(uk), f"{name}: expected 1 fewer dispatch ({fk} vs {uk})"
        # Negative safety check: keeping x alive prevents skipping InklingMoeCombine.
        assert fused["L5_held_x_safety"] == unfused["L5_held_x_safety"]
        hk = fused_k.get("L5_held_x_safety", [])
        assert comb_id in hk, f"L5_held_x_safety: expected InklingMoeCombineBF16 ({comb_id}) to run, got {hk}"
        assert expected_comb_kernel not in hk, (
            f"L5_held_x_safety: must not run fused combine kernel {expected_comb_kernel}, got {hk}"
        )
        print(
            f"RUNTIME_PASS (apply={apply_flag}): 9/9 cases + L5_held_x_safety 0-ULP bit-identical "
            f"(fused={expected_comb_kernel}, skipped InklingMoeCombineBF16={comb_id})"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, remaining = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        MoeCombineConvResMultiTokenContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
