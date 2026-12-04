# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, exhaustive 0-ULP math, and GPU runtime tests for Wave 7C:
- GatherQmmMxfp8W4R4S8BF16 (shaders/gather_qmm_mxfp8_w4.comp)
- GatherQmmNvfp4W2R4S8BF16 folded fp8_decode_scaled + Apple G13G default enable.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import struct
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MXFP8_SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_mxfp8_w4.comp"
FP4_W2_SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_fp4_w2.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class GatherQmmMxfp8W4ContractTests(unittest.TestCase):
    def test_shader_and_wiring_contracts(self):
        self.assertTrue(MXFP8_SHADER.is_file())
        sh = MXFP8_SHADER.read_text(encoding="utf-8")
        code = "\n".join(
            l for l in sh.splitlines() if not l.lstrip().startswith("//")
        )
        self.assertNotIn("shared ", code)
        self.assertNotIn("barrier(", code)
        self.assertIn("uvec4 values[]", code)
        self.assertIn("subgroupAdd(", code)

        fp4_sh = FP4_W2_SHADER.read_text(encoding="utf-8")
        self.assertIn("fp8_decode_scaled", fp4_sh)
        self.assertIn("4194304.0", fp4_sh)

        cmake = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "gather_qmm_mxfp8_w4_r4s8_bf16 shaders/gather_qmm_mxfp8_w4.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u",
            cmake,
        )

        ch = COMPUTE_H.read_text(encoding="utf-8")
        m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", ch, re.S)
        self.assertIsNotNone(m)
        entries = [
            line.split(",")[0].strip()
            for line in m.group(1).splitlines()
            if line.strip() and not line.strip().startswith("//")
        ]
        self.assertEqual(entries[-1], "Count")
        self.assertLess(entries.index("GatherQmmMxfp8W4R4S8BF16"), entries.index("Count"))

        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertGreaterEqual(cc.count("ComputeKernel::GatherQmmMxfp8W4R4S8BF16"), 2)

        dh = DEVICE_H.read_text(encoding="utf-8")
        m_w2 = re.search(
            r"gather_qmm_fp4_w2_default_part\([^)]*\)\s*\{(.*?)\n\}", dh, re.S
        )
        self.assertIsNotNone(m_w2)
        self.assertIn('"G17C"', m_w2.group(1))
        self.assertIn('"G13G"', m_w2.group(1))

        pp = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn('"GatherQmmMxfp8W4R4S8BF16"', pp)
        self.assertIn("MLX_OMARCHY_GATHER_QMM_MXFP8_W4", pp)
        self.assertIn("GatherQmmMxfp8W4R4S8BF16", pp)

    def test_fp8_pair_scaled_add_equals_or_all_65536_pairs(self):
        for w16 in range(65536):
            h_or = (
                ((w16 & 0x80) << 8)
                | ((w16 & 0x7F) << 7)
                | ((w16 & 0x8000) << 16)
                | ((w16 & 0x7F00) << 15)
            )
            h_add = (
                ((w16 & 0x80) << 8)
                + ((w16 & 0x7F) << 7)
                + ((w16 & 0x8000) << 16)
                + ((w16 & 0x7F00) << 15)
            )
            self.assertEqual(h_add, h_or, f"w16={w16:#06x}")

    def test_fp8_decode_scaled_bit_exact_all_256_bytes(self):
        for b in range(256):
            h = (((b & 0x80) << 8) + ((b & 0x7F) << 7)) & 0xFFFF
            ref = (_f16_bits_to_f32(h) * 256.0) * 16384.0
            got = _f16_bits_to_f32(h) * 4194304.0
            self.assertEqual(_f32_bits(got), _f32_bits(ref), f"byte {b:#04x}")

    def test_mxfp8_scale_word_addressing_exact(self):
        for k in (128, 1152, 2304, 4096):
            half_groups = k >> 4
            s_words_per_row = k >> 7
            for row_id in (0, 1, 17):
                for lane in range(32):
                    g0 = lane >> 1
                    sw = row_id * s_words_per_row + (g0 >> 2)
                    s_shift = (g0 & 3) << 3
                    h = lane
                    while h < half_groups:
                        expected_byte = row_id * (k // 32) + (h >> 1)
                        actual_byte = sw * 4 + (s_shift >> 3)
                        self.assertEqual(actual_byte, expected_byte)
                        sw += 4
                        h += 32


def run_runtime_checks(require_runtime: bool = False) -> None:
    try:
        import mlx.core as mx
        import numpy as np
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx/numpy unavailable")
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_runtime:
        assert prov["verified"] == "match", prov
        assert mx.default_device() == mx.gpu, f"expected GPU, got {mx.default_device()}"
    elif mx.default_device() != mx.gpu:
        print(f"SKIP runtime checks: default device is {mx.default_device()}")
        return

    # 1. Verify 0-ULP bit-exact parity of MXFP8 W4 vs general FpWordBF16 and
    #    NVFP4 W2 (folded scale) vs general FpWordBF16 via isolated subprocesses.
    child = r"""
import sys, numpy as np, mlx.core as mx
mode, out_path = sys.argv[1], sys.argv[2]
gs = 32 if mode == "mxfp8" else 16
bits = 8 if mode == "mxfp8" else 4
mx.random.seed(11)
arrs = []
for N, K, L in [(129, 1152, 1), (255, 2304, 1), (256, 2304, 4), (128, 128, 2)]:
    E = 4
    w = mx.random.normal((E, N, K), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
    x = mx.random.normal((1, L, 1, 1, K), dtype=mx.bfloat16)
    rhs = mx.array([[(t * 2 + i) % E for i in range(4)] for t in range(L)], dtype=mx.uint32)[None]
    gsc = mx.linspace(0.5, 1.5, E).astype(mx.float32) if mode == "nvfp4" else None
    y1 = mx.gather_qmm(x, wq, sc, rhs_indices=rhs, transpose=True, group_size=gs, bits=bits, mode=mode, global_scale=gsc, sorted_indices=False)
    y2 = mx.gather_qmm(x, wq, sc, rhs_indices=rhs, transpose=True, group_size=gs, bits=bits, mode=mode, global_scale=gsc, sorted_indices=False)
    mx.eval(y1, y2)
    assert mx.array_equal(y1.view(mx.uint16), y2.view(mx.uint16)).item(), "non-deterministic"
    arrs.append(np.array(y1.view(mx.uint16)))
np.savez(out_path, *arrs)
"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        for mode, env_ref, env_new in (
            ("mxfp8", {"MLX_OMARCHY_GATHER_QMM_MXFP8_W4": "0"}, {"MLX_OMARCHY_GATHER_QMM_MXFP8_W4": "1"}),
            ("nvfp4", {"MLX_OMARCHY_GATHER_QMM_FP4_LUT": "0"}, {"MLX_OMARCHY_GATHER_QMM_FP4_W2": "1"}),
        ):
            p_ref = os.path.join(td, f"{mode}_ref.npz")
            p_new = os.path.join(td, f"{mode}_new.npz")
            e1 = dict(os.environ); e1.update(env_ref)
            e2 = dict(os.environ); e2.update(env_new)
            subprocess.run([sys.executable, "-c", child, mode, p_ref], env=e1, check=True)
            subprocess.run([sys.executable, "-c", child, mode, p_new], env=e2, check=True)
            d_ref = np.load(p_ref)
            d_new = np.load(p_new)
            ulps = [
                int(np.max(np.abs(d_ref[k].astype(np.int32) - d_new[k].astype(np.int32))))
                for k in d_ref.files
            ]
            assert ulps == [0, 0, 0, 0], f"{mode} parity mismatch: {ulps}"
            print(f"PASS {mode} 0-ULP bit-exact parity vs FpWordBF16: {ulps}", flush=True)

    # 2. Extreme +-2^127 cancellation on MXFP8 (alternating +1.0=0x38 and -1.0=0xB8).
    w_raw = mx.full((2, 33, 128 // 4), 0xB838B838, dtype=mx.uint32)
    sc_raw = mx.full((2, 33, 128 // 32), 0x7F, dtype=mx.uint8)
    x_ext = mx.full((1, 1, 1, 1, 128), 2.0 ** 127, dtype=mx.bfloat16)
    rhs = mx.array([[[0, 1]]], dtype=mx.uint32)
    y_ext = mx.gather_qmm(
        x_ext, w_raw, sc_raw, rhs_indices=rhs, transpose=True,
        group_size=32, bits=8, mode="mxfp8", sorted_indices=False,
    )
    mx.eval(y_ext)
    arr = np.array(y_ext.astype(mx.float32))
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) == 0.0, arr
    print("PASS mxfp8 extreme +-2^127 cancellation: finite=True max_abs=0.0", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, _ = ap.parse_known_args()
    if args.require_runtime:
        run_runtime_checks(require_runtime=True)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GatherQmmMxfp8W4ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
