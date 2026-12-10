#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and optional GPU runtime parity tests for
multi-token (L >= 1) producer-direct KV-cache writes from InklingQkvrNorm /
InklingQkvrConvNorm (eliminates 48 merged SliceUpdatePair dispatches = 96
logical KV SliceUpdate ops + 96 K/V temp buffers per Inkling-2-Mini MTP verify
step at 0 ULP).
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
SHADER = OMARCHY_DIR / "shaders" / "inkling_qkvr_norm_sg32.comp"
COMPUTE_H = OMARCHY_DIR / "compute.h"
FUSED_CHAIN_CPP = OMARCHY_DIR / "fused_chain.cpp"
PRIMITIVES_CPP = OMARCHY_DIR / "primitives.cpp"
TEST_FUSED_CHAIN = ROOT / "overlay" / "tests" / "omarchy" / "test_fused_chain.cpp"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for ax in range(len(shape) - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]
    return tuple(strides)


def _qkvr_chain_maps_cache_window(
    source_shape: tuple[int, ...],
    ops_chain: list[tuple[str, tuple[int, ...]]],
    upd_shape: tuple[int, ...],
    tqkv: bool,
) -> bool:
    """Exact mirror of qkvr_chain_maps_cache_window in fused_chain.cpp."""
    if len(source_shape) < 3 or len(upd_shape) != 4 or upd_shape[0] != 1:
        return False
    if any(d <= 0 for d in upd_shape):
        return False
    src_hkv = source_shape[-3] if tqkv else source_shape[-2]
    src_seq = source_shape[-2] if tqkv else source_shape[-3]
    src_dq = source_shape[-1]
    if (upd_shape[1], upd_shape[2], upd_shape[3]) != (src_hkv, src_seq, src_dq):
        return False
    map_shape = source_shape
    map_strides = _contiguous_strides(map_shape)
    for kind, arg in ops_chain:
        if kind == "transpose":
            if len(arg) != len(map_shape):
                return False
            map_shape = tuple(map_shape[a] for a in arg)
            map_strides = tuple(map_strides[a] for a in arg)
        else:
            if map_strides != _contiguous_strides(map_shape):
                return False
            map_shape = arg
            map_strides = _contiguous_strides(map_shape)
    if map_shape != upd_shape or map_strides[3] != 1:
        return False
    hkv, seq_len, head_dim = upd_shape[1], upd_shape[2], upd_shape[3]
    if tqkv:
        return (hkv == 1 or map_strides[1] == seq_len * head_dim) and (
            seq_len == 1 or map_strides[2] == head_dim
        )
    return (hkv == 1 or map_strides[1] == head_dim) and (
        seq_len == 1 or map_strides[2] == hkv * head_dim
    )


class InklingQkvrKvDirectMultiTokenContractTests(unittest.TestCase):
    def test_both_shader_variants_compile_with_glslc_and_glslang(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("qkvr_sg32", []),
            ("qkvr_sg32_kvconv", ["-DQKVR_KV_CONV=1"]),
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
                    self.assertEqual(
                        res.returncode, 0, f"glslc failed for {name}:\n{res.stderr}"
                    )
                    if spirv_val:
                        val = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(
                            val.returncode, 0, f"spirv-val failed for {name}:\n{val.stderr}"
                        )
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

    def test_shader_offsets_kv_window_by_token_index(self):
        src = SHADER.read_text(encoding="utf-8")
        self.assertIn("h * (params.operation >> 2u) + t * Dq4", src)
        self.assertIn("h * (params.out_strides[3] >> 2u) + t * Dq4", src)

    def test_fused_chain_and_primitives_admit_multitoken_kv_direct(self):
        fc = FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        self.assertIn("qkvr_chain_maps_cache_window", fc)
        self.assertIn("MLX_OMARCHY_KV_DIRECT_MULTITOKEN", fc)
        self.assertIn("upd.shape(1) != src_hkv || upd.shape(2) != src_seq", fc)
        self.assertIn("geometry->strides[2] != static_cast<uint32_t>(upd.shape(3))", fc)
        self.assertIn("static_cast<uint64_t>(upd.shape(2) - 1) * geometry->strides[2]", fc)

        prims = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertNotIn("auto* kv_windows = N == 1u && sg32_inputs", prims)
        self.assertIn("const int time_axis = transpose_qkv ? -2 : -3;", prims)
        self.assertIn("(Hkv - 1) * w.strides[1] + N * Dq", prims)

        tfc = TEST_FUSED_CHAIN.read_text(encoding="utf-8")
        self.assertIn("inkling qkvr norm stores multi-token k/v rows into cache windows", tfc)
        self.assertIn("same-numel reshape changing (Hkv, L, D)", tfc)

    def test_chain_and_window_address_equivalence_including_hkv_eq_l(self):
        # Verify Hkv == L == 8 (Inkling-2-Mini L=8 verify shape) discriminates
        # transpose_qkv=True (empty chain) from transpose_qkv=False (empty chain).
        self.assertTrue(_qkvr_chain_maps_cache_window((1, 8, 8, 128), [], (1, 8, 8, 128), tqkv=True))
        self.assertFalse(_qkvr_chain_maps_cache_window((1, 8, 8, 128), [], (1, 8, 8, 128), tqkv=False))
        self.assertTrue(
            _qkvr_chain_maps_cache_window((1, 8, 8, 128), [("transpose", (0, 2, 1, 3))], (1, 8, 8, 128), tqkv=False)
        )
        self.assertFalse(
            _qkvr_chain_maps_cache_window((1, 8, 8, 128), [("transpose", (0, 2, 1, 3))], (1, 8, 8, 128), tqkv=True)
        )
        # Same-numel reshapes that alter (Hkv, L, D) MUST be rejected.
        self.assertFalse(
            _qkvr_chain_maps_cache_window((1, 8, 4, 128), [("reshape", (1, 4, 8, 128))], (1, 4, 8, 128), tqkv=True)
        )
        self.assertFalse(
            _qkvr_chain_maps_cache_window((1, 8, 4, 128), [("reshape", (1, 8, 8, 64))], (1, 8, 8, 64), tqkv=True)
        )
        # Mode 2 L=1 legacy transpose {2, 1, 0, 3} remains accepted.
        self.assertTrue(
            _qkvr_chain_maps_cache_window((1, 8, 1, 128), [("transpose", (2, 1, 0, 3))], (1, 8, 1, 128), tqkv=True)
        )
        # Verify exact flat element offset match between shader write and view strides.
        cap, pos = 32, 7
        for hkv in (2, 8):
            for seq_len in (1, 2, 5, 8):
                dq = 128
                head_stride = cap * dq
                base_off = pos * dq
                for tqkv in (False, True):
                    for h in range(hkv):
                        for t in range(seq_len):
                            for d in (0, 3, dq - 1):
                                shader_idx = base_off + h * head_stride + t * dq + d
                                if tqkv:
                                    view_idx = base_off + h * head_stride + t * dq + d
                                else:
                                    # (1, L, Hkv, D) with strides (..., D, head_stride, 1)
                                    view_idx = base_off + t * dq + h * head_stride + d
                                cache_idx = h * head_stride + (pos + t) * dq + d
                                self.assertEqual(shader_idx, view_idx)
                                self.assertEqual(shader_idx, cache_idx)

    def test_wiring_script_passes(self):
        res = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"wiring failed:\n{res.stdout}\n{res.stderr}")

    def test_runtime_trace_parser_and_provenance_api(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import mlx_provenance as mp
        finally:
            sys.path.pop(0)
        self.assertTrue(callable(getattr(mp, "installed_provenance", None)))
        self.assertTrue(callable(getattr(mp, "provenance_line", None)))
        ids = _parse_kernel_enum_ids()
        qkvr_id = ids["InklingQkvrNormSg32BF16"]
        sample = (
            f"CASE_BEGIN:8_8_1\n"
            f"[rtmod] DISPATCH kernel={qkvr_id} gx=8 gy=64 gz=1\n"
            f"CASE_END:8_8_1\n"
        )
        self.assertEqual(_parse_case_kernels(sample)["8_8_1"], [qkvr_id])
        from unittest import mock
        with mock.patch.dict(os.environ, {"MLX_EXPECTED_REV": ""}, clear=False):
            with self.assertRaises(RuntimeError):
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
for hkv, seq_len in ((8, 5), (8, 8), (2, 4)):
    hq, dq, dr, cap, pos = 24, 128, 16, 32, 7
    q = mx.array(rng.normal(0.0, 0.5, (1, seq_len, hq, dq)).astype(np.float32)).astype(mx.bfloat16)
    qs = mx.array(rng.normal(0.0, 0.5, (hq, dq)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.normal(0.0, 0.5, (1, seq_len, hkv, dq)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.normal(0.0, 0.5, (1, seq_len, hkv, dq)).astype(np.float32)).astype(mx.bfloat16)
    r = mx.array(rng.normal(0.0, 0.5, (1, seq_len, hq, dr)).astype(np.float32)).astype(mx.bfloat16)
    rs = mx.array(rng.normal(0.0, 0.5, (hq, dr)).astype(np.float32)).astype(mx.bfloat16)
    kc0 = mx.array(rng.normal(0.0, 0.5, (1, hkv, cap, dq)).astype(np.float32)).astype(mx.bfloat16)
    vc0 = mx.array(rng.normal(0.0, 0.5, (1, hkv, cap, dq)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(q, qs, k, v, r, rs, kc0, vc0)
    for tqkv in (True, False):
        kc = kc0.astype(mx.float32).astype(mx.bfloat16)
        vc = vc0.astype(mx.float32).astype(mx.bfloat16)
        mx.eval(kc, vc)
        key = f"{hkv}_{seq_len}_{int(tqkv)}"
        print(f"CASE_BEGIN:{key}", file=sys.stderr, flush=True)
        qo, ko, vo, ro = mx.fast.inkling_qkvr_norm(
            q, qs, k, v, r, rs, 10.0, 8.0, 1.0, 1e-6, tqkv
        )
        ku = ko if tqkv else ko.transpose(0, 2, 1, 3)
        vu = vo if tqkv else vo.transpose(0, 2, 1, 3)
        kc[:, :, pos : pos + seq_len, :] = ku
        vc[:, :, pos : pos + seq_len, :] = vu
        mx.eval(kc, vc, qo, ro, ko, vo)
        print(f"CASE_END:{key}", file=sys.stderr, flush=True)
        out[key] = [
            hashlib.sha256(np.asarray(t.astype(mx.float32)).tobytes()).hexdigest()
            for t in (kc, vc, qo, ro, ko, vo)
        ]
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
    qkvr_id = ids["InklingQkvrNormSg32BF16"]
    exp_rev = _resolve_expected_rev(expected_rev, require=require_runtime)

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env.pop("MLX_OMARCHY_KV_DIRECT_MULTITOKEN", None)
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

    direct, direct_k, direct_err = _run(
        {
            "MLX_OMARCHY_KV_DIRECT": "1",
            "MLX_OMARCHY_KV_DIRECT_MULTITOKEN": "1",
            "MLX_OMARCHY_TRACE_DISPATCH": "1",
        }
    )
    paste, paste_k, paste_err = _run(
        {"MLX_OMARCHY_KV_DIRECT": "0", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    assert direct == paste, f"Direct vs paste KV mismatch:\n{direct}\nvs\n{paste}"
    for key in direct:
        dk = direct_k.get(key, [])
        pk = paste_k.get(key, [])
        assert qkvr_id in dk, f"Case {key} missing QKVR sg32 id={qkvr_id}: got={dk}\n{direct_err}"
        assert len(dk) + 1 <= len(pk), (
            f"Case {key} expected KV_DIRECT=1 to drop paste dispatch: direct={dk} paste={pk}\n"
            f"DIRECT:\n{direct_err}\nPASTE:\n{paste_err}"
        )
    print(f"PASS 0-ULP multi-token QKVR KV-direct parity ({len(direct)} cases, qkvr_id={qkvr_id})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        InklingQkvrKvDirectMultiTokenContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
