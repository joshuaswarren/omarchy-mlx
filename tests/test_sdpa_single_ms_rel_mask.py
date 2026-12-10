#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and live GPU parity tests for folding
InklingRelLogitsMask into SdpaDecodeSingleMs(Outgate)BF16Hd128 ->
SdpaDecodeSingleMsRelMask(Outgate)BF16Hd128.

Eliminates 40-48 InklingRelLogitsMask2DBF16 dispatches, global barriers, and
(1, Hq, L, S) BF16 mask DRAM allocations/writes/reads per Inkling-2-Mini decode
token (and short-context / L=2 verify steps) at 0 ULP, composing seamlessly
with the SDPA + InklingGatedMul outgate fold into a single dispatch.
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
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY_DIR / "shaders" / "sdpa_decode_single_ms_bf16_hd128.comp"
CMAKELISTS = OMARCHY_DIR / "CMakeLists.txt"
COMPUTE_H = OMARCHY_DIR / "compute.h"
COMPUTE_CPP = OMARCHY_DIR / "compute.cpp"
FUSED_CHAIN_H = OMARCHY_DIR / "fused_chain.h"
FUSED_CHAIN_CPP = OMARCHY_DIR / "fused_chain.cpp"
PRIMITIVES_CPP = OMARCHY_DIR / "primitives.cpp"
FUSED_PARITY = ROOT / "overlay" / "tests" / "omarchy" / "fused_parity.json"
TEST_SDPA_SPLIT = ROOT / "overlay" / "tests" / "omarchy" / "test_sdpa_split.cpp"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"
PARITY_GATE = ROOT / "scripts" / "ci" / "fused_parity_gate.py"


def _rel_mask_dist_vis(
    key: int,
    q_row: int,
    q_len: int,
    k_len: int,
    q_start: int,
    key_end: int,
    rot_idx: int,
    window: int,
    is_rotating: bool,
) -> tuple[bool, int]:
    """Exact mirror of inkling_rel_logits_mask_2d.comp visibility & distance."""
    k_idx = key
    if is_rotating and q_len == 1:
        k_idx = (k_idx - rot_idx) % k_len
    kpos = k_idx + (key_end - k_len)
    dist = (q_start + q_row) - kpos
    vis = (dist >= 0) and (kpos >= 0) and (window == 0 or dist < window)
    return vis, dist


class SdpaSingleMsRelMaskContractTests(unittest.TestCase):
    def test_all_four_shader_variants_compile_with_glslc_and_glslang(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("single_ms", []),
            ("single_ms_outgate", ["-DSDPA_OUTGATE=1"]),
            ("single_ms_rel_mask", ["-DSDPA_REL_MASK=1"]),
            ("single_ms_rel_mask_outgate", ["-DSDPA_OUTGATE=1", "-DSDPA_REL_MASK=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, defs in variants:
                if glslc:
                    spv = pathlib.Path(td) / f"{name}_glslc.spv"
                    res = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"glslc failed for {name}:\n{res.stderr}")
                    if spirv_val:
                        val = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(val.returncode, 0, f"spirv-val failed for {name}:\n{val.stderr}")
                if glslang:
                    spv = pathlib.Path(td) / f"{name}_glslang.spv"
                    res = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode, 0, f"glslangValidator failed for {name}:\n{res.stderr}\n{res.stdout}"
                    )

    def test_shader_cmake_compute_planner_dispatch_and_parity_wiring(self):
        src = SHADER.read_text(encoding="utf-8")
        self.assertIn("#ifdef SDPA_REL_MASK", src)
        self.assertIn("shared float s_rel[32];", src)

        cmake = CMAKELISTS.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(sdpa_decode_single_ms_rel_mask_bf16_hd128 "
            "shaders/sdpa_decode_single_ms_bf16_hd128.comp -DSDPA_REL_MASK=1)",
            cmake,
        )
        self.assertIn(
            "omarchy_shader(sdpa_decode_single_ms_rel_mask_outgate_bf16_hd128 "
            "shaders/sdpa_decode_single_ms_bf16_hd128.comp -DSDPA_OUTGATE=1 -DSDPA_REL_MASK=1)",
            cmake,
        )

        compute_h = COMPUTE_H.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP.read_text(encoding="utf-8")
        for sym in (
            "SdpaDecodeSingleMsRelMaskBF16Hd128",
            "SdpaDecodeSingleMsRelMaskOutgateBF16Hd128",
        ):
            self.assertIn(f"{sym},", compute_h)
            self.assertEqual(
                compute_cpp.count(f"case ComputeKernel::{sym}:"),
                2,
                f"{sym} must appear in both kernel_subgroup32_workgroup and shader_bytes",
            )

        fch = FUSED_CHAIN_H.read_text(encoding="utf-8")
        self.assertIn("struct SdpaRelMaskPlan", fch)
        self.assertIn("find_sdpa_rel_mask", fch)
        self.assertIn("abort_sdpa_rel_mask", fch)

        fcc = FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        self.assertIn("sdpa_rel_mask_folds", fcc)
        self.assertIn("MLX_OMARCHY_SDPA_REL_MASK", fcc)

        prims = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("SdpaDecodeSingleMsRelMaskOutgateBF16Hd128", prims)
        self.assertIn("SdpaDecodeSingleMsRelMaskBF16Hd128", prims)
        self.assertIn("omarchy::abort_sdpa_rel_mask(out, s)", prims)

        parity = FUSED_PARITY.read_text(encoding="utf-8")
        self.assertIn("SdpaDecodeSingleMsRelMaskBF16Hd128", parity)
        self.assertIn("SdpaDecodeSingleMsRelMaskOutgateBF16Hd128", parity)

        tsdpa = TEST_SDPA_SPLIT.read_text(encoding="utf-8")
        self.assertIn("sdpa single_ms rel_logits_mask fold matches unfused bitwise", tsdpa)

    def test_rotating_and_causal_window_distance_rules(self):
        # Rotating 256-slot sliding window at rot_idx=73, key_end=500, q_start=499 (L=1)
        vis_count = 0
        seen_dists = set()
        for key in range(256):
            vis, dist = _rel_mask_dist_vis(key, 0, 1, 256, 499, 500, 73, 256, True)
            self.assertTrue(vis)
            seen_dists.add(dist)
            vis_count += 1
        self.assertEqual(vis_count, 256)
        self.assertEqual(seen_dists, set(range(256)))
        # Multi-token causal L=5 at k_len=64, q_start=59, key_end=64 (non-rotating)
        for q_row in range(5):
            for key in range(64):
                vis, dist = _rel_mask_dist_vis(key, q_row, 5, 64, 59, 64, 0, 0, False)
                self.assertEqual(vis, key <= 59 + q_row)
                if vis:
                    self.assertEqual(dist, (59 + q_row) - key)

    def test_wiring_parity_gate_and_trace_parser(self):
        for cmd in (
            [sys.executable, str(WIRING_SCRIPT)],
            [sys.executable, str(PARITY_GATE), "check"],
        ):
            res = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{cmd[1]} failed:\n{res.stdout}\n{res.stderr}")

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import mlx_provenance as mp
        finally:
            sys.path.pop(0)
        self.assertTrue(callable(getattr(mp, "installed_provenance", None)))
        self.assertTrue(callable(getattr(mp, "provenance_line", None)))

        ids = _parse_kernel_enum_ids()
        rm = ids["SdpaDecodeSingleMsRelMaskBF16Hd128"]
        rm_og = ids["SdpaDecodeSingleMsRelMaskOutgateBF16Hd128"]
        sample = (
            f"CASE_BEGIN:plain_L1\n"
            f"[rtmod] DISPATCH kernel={rm} gx=24 gy=1 gz=1\n"
            f"CASE_END:plain_L1\n"
            f"CASE_BEGIN:og_L1\n"
            f"[rtmod] DISPATCH kernel={rm_og} gx=24 gy=1 gz=1\n"
            f"CASE_END:og_L1\n"
        )
        parsed = _parse_case_kernels(sample)
        self.assertEqual(parsed["plain_L1"], [rm])
        self.assertEqual(parsed["og_L1"], [rm_og])
        with (
            mock.patch.dict(os.environ, {"MLX_EXPECTED_REV": ""}, clear=False),
            self.assertRaises(RuntimeError),
        ):
            _resolve_expected_rev("", require=True, repo_root=pathlib.Path("/nonexistent"))


def _parse_kernel_enum_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    start = text.index("enum class ComputeKernel")
    body = text[text.index("{", start) + 1 : text.index("};", start)]
    ids: dict[str, int] = {}
    val = 0
    for raw in body.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, rhs = [p.strip() for p in tok.split("=", 1)]
                val = int(rhs, 0)
            else:
                name = tok
            ids[name] = val
            val += 1
    return ids


def _parse_case_kernels(stderr_text: str) -> dict[str, list[int]]:
    per_case: dict[str, list[int]] = {}
    current: str | None = None
    for line in stderr_text.splitlines():
        if line.startswith("CASE_BEGIN:"):
            current = line.split(":", 1)[1].strip()
            per_case[current] = []
        elif line.startswith("CASE_END:"):
            current = None
        elif current is not None and "[rtmod] DISPATCH" in line:
            m = re.search(r"\bkernel=(\d+)\b", line)
            if m:
                per_case[current].append(int(m.group(1)))
    return per_case


def _resolve_expected_rev(
    explicit: str,
    *,
    require: bool = False,
    repo_root: pathlib.Path = ROOT,
) -> str:
    rev = explicit.strip() or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev.lower()[:7]
    resolved = ""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            resolved = res.stdout.strip().lower()[:7]
    except (OSError, subprocess.SubprocessError):
        resolved = ""
    if require and not resolved:
        raise RuntimeError(
            "Could not resolve expected git revision; pass --expected-rev or MLX_EXPECTED_REV"
        )
    return resolved


_RUNTIME_CHILD = r"""
import hashlib, json, math, os, re, sys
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
# Cover L=1 rotating 256-key sliding window (exact Inkling-2-Mini decode),
# L=1 non-rotating 128-key global, L=2 256-key, L=5 96-key, both with and
# without InklingGatedMul outgate fold, plus Dr=8 non-16 path.
cases = [
    ("rot256_og_L1",    24, 8, 1, 256, 16, 256, 499, 500, 73, 256, True,  True),
    ("rot256_plain_L1", 24, 8, 1, 256, 16, 256, 499, 500, 73, 256, True,  False),
    ("glob128_og_L1",   24, 8, 1, 128, 16, 256, 127, 128,  0,   0, False, True),
    ("win256_og_L2",    24, 8, 2, 256, 16, 256, 254, 256,  0, 256, False, True),
    ("short96_og_L5",   24, 8, 5,  96, 16, 256,  91,  96,  0,   0, False, True),
    ("dr8_og_L1",       24, 8, 1,  96,  8, 128,  95,  96,  0,  64, False, True),
]
for name, h, kvh, seq_len, k_len, dr, r_ext, q_start, key_end, rot_idx, win, is_rot, with_og in cases:
    d = 128
    scale = 1.0 / math.sqrt(d)
    q = mx.array(rng.normal(0.0, 0.5, (1, h, seq_len, d)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.normal(0.0, 0.5, (1, kvh, k_len, d)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.normal(0.0, 0.5, (1, kvh, k_len, d)).astype(np.float32)).astype(mx.bfloat16)
    rel = mx.array(rng.normal(0.0, 0.4, (seq_len, h, dr)).astype(np.float32)).astype(mx.bfloat16)
    proj = mx.array(rng.normal(0.0, 0.25, (dr, r_ext)).astype(np.float32)).astype(mx.bfloat16)
    sinks = mx.array(rng.normal(0.0, 0.3, (h,) if seq_len == 1 else (seq_len, h)).astype(np.float32)).astype(mx.bfloat16)
    packed = mx.array(rng.normal(0.0, 0.6, (1, seq_len, h * d + 512)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(q, k, v, rel, proj, sinks, packed)

    def _build_step(hold_mask=False):
        mask = mx.fast.inkling_rel_logits_mask(
            rel, proj, q_start, key_end, rot_idx, k_len, win, is_rot
        )
        att = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, mask=mask, sinks=sinks
        )
        if with_og:
            g = packed[:, :, 256 : 256 + h * d].reshape(1, seq_len, h, d)
            y_local = mx.fast.inkling_gated_mul(att.transpose(0, 2, 1, 3), g)
        else:
            y_local = att
        return (y_local, mask) if hold_mask else (y_local, None)

    print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
    y, _ = _build_step(hold_mask=False)
    mx.eval(y)
    print(f"CASE_END:{name}", file=sys.stderr, flush=True)
    arr = np.asarray(y.astype(mx.float32))
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite output for {name}")
    out[name] = hashlib.sha256(arr.tobytes()).hexdigest()

    if name == "rot256_og_L1":
        # Second private invocation exercises FoldPlanCache replay on the exact
        # same graph topology and must still fire single-dispatch RelMaskOutgate.
        print("CASE_BEGIN:rot256_og_L1_replay", file=sys.stderr, flush=True)
        y_rep, _ = _build_step(hold_mask=False)
        mx.eval(y_rep)
        print("CASE_END:rot256_og_L1_replay", file=sys.stderr, flush=True)
        out["rot256_og_L1_replay"] = hashlib.sha256(
            np.asarray(y_rep.astype(mx.float32)).tobytes()
        ).hexdigest()

        # Safety contract: when caller retains a live reference to mask across
        # mx.eval(y) even on FoldPlanCache replay, the planner must NOT skip
        # InklingRelLogitsMask so later mx.eval(mask) stays valid & bit-identical.
        print("CASE_BEGIN:held_mask_safety_L1", file=sys.stderr, flush=True)
        y_held, mask_held = _build_step(hold_mask=True)
        mx.eval(y_held)
        mx.eval(mask_held)
        print("CASE_END:held_mask_safety_L1", file=sys.stderr, flush=True)
        m_arr = np.asarray(mask_held.astype(mx.float32))
        y_arr = np.asarray(y_held.astype(mx.float32))
        out["held_mask_safety_L1"] = (
            hashlib.sha256(y_arr.tobytes()).hexdigest()
            + ":"
            + hashlib.sha256(m_arr.tobytes()).hexdigest()
        )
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
    rm_id = ids["SdpaDecodeSingleMsRelMaskBF16Hd128"]
    rm_og_id = ids["SdpaDecodeSingleMsRelMaskOutgateBF16Hd128"]
    rel2d_id = ids["InklingRelLogitsMask2DBF16"]
    gmul_id = ids["InklingGatedMulBF16"]
    copy_gen_id = ids["CopyGeneralBF16"]
    exp_rev = _resolve_expected_rev(expected_rev, require=require_runtime)

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env.update(extra)
        if exp_rev:
            env["MLX_EXPECTED_REV"] = exp_rev
        env["MLX_SCRIPTS_DIR"] = str(ROOT / "scripts")
        proc = subprocess.run(
            [sys.executable, "-c", _RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"GPU child failed rc={proc.returncode} env={extra}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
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

    fused, fused_k, fused_err = _run(
        {"MLX_OMARCHY_SDPA_REL_MASK": "1", "MLX_OMARCHY_SDPA_OUTGATE": "1", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    unfused, unfused_k, unfused_err = _run(
        {"MLX_OMARCHY_SDPA_REL_MASK": "0", "MLX_OMARCHY_SDPA_OUTGATE": "1", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    case_expectations = [
        ("rot256_og_L1", True),
        ("rot256_og_L1_replay", True),
        ("rot256_plain_L1", False),
        ("glob128_og_L1", True),
        ("win256_og_L2", True),
        ("short96_og_L5", True),
        ("dr8_og_L1", True),
    ]
    for name, with_og in case_expectations:
        assert name in fused and name in unfused, f"missing hash for {name}"
        assert fused[name] == unfused[name], (
            f"0-ULP mismatch for {name}: fused={fused[name]} unfused={unfused[name]}"
        )
        exp_id = rm_og_id if with_og else rm_id
        fk = fused_k.get(name, [])
        uk = unfused_k.get(name, [])
        assert fk == [exp_id], f"{name}: expected single fused dispatch [{exp_id}], got {fk}\n{fused_err}"
        assert rel2d_id not in fk, f"{name}: InklingRelLogitsMask2D should be skipped in {fk}"
        assert gmul_id not in fk, f"{name}: InklingGatedMul should be skipped in {fk}"
        assert copy_gen_id not in fk, f"{name}: CopyGeneralBF16 should be skipped in {fk}"
        assert rel2d_id in uk, f"{name}: unfused baseline must run InklingRelLogitsMask2D, got {uk}"
        assert rm_id not in uk and rm_og_id not in uk, f"{name}: unfused arm must not run RelMask kernel: {uk}"
    # Negative safety check: live caller reference to mask must keep InklingRelLogitsMask2D
    # materialized and bit-identical.
    assert fused["held_mask_safety_L1"] == unfused["held_mask_safety_L1"]
    hk = fused_k.get("held_mask_safety_L1", [])
    assert rel2d_id in hk, f"held_mask_safety_L1: expected InklingRelLogitsMask2D ({rel2d_id}) to run, got {hk}"
    assert rm_id not in hk and rm_og_id not in hk, (
        f"held_mask_safety_L1: must not skip held mask, got {hk}"
    )
    print(
        f"RUNTIME_PASS: {len(case_expectations)}/7 cases + held_mask_safety_L1 0-ULP bit-identical "
        f"(RelMask={rm_id}, RelMaskOutgate={rm_og_id}, baseline RelLogitsMask2D={rel2d_id})"
    )

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        SdpaSingleMsRelMaskContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
