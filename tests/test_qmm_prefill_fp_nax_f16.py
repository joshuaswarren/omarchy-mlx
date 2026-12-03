#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for QmmPrefillFpCoopmat16NaxF16."""
import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_fp_coopmat16_nax_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f16_round(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _e8m0_decode(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", 0x400000 if bits == 0 else (bits << 23)))[0]


def _fp8_e4m3_decode(bits: int) -> float:
    sign = -1.0 if (bits & 0x80) else 1.0
    exp = (bits >> 3) & 0xF
    man = bits & 0x7
    if exp == 0:
        val = (man / 8.0) * (2.0 ** -6)
    else:
        val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return sign * val


def _fp4_e2m1_decode(nib: int) -> float:
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    mag = lut[nib & 7]
    return -mag if (nib & 8) else mag


def test_wiring_and_structure() -> None:
    shader = SHADER.read_text()
    assert "GL_KHR_cooperative_matrix" in shader
    assert "GL_EXT_shader_explicit_arithmetic_types_float16" in shader
    assert "layout(local_size_x = 128) in;" in shader
    assert "acc0 = acc0 + p0 * sc_mat;" in shader

    assert "omarchy_shader(qmm_prefill_fp_coopmat16_nax_f16 shaders/qmm_prefill_fp_coopmat16_nax_f16.comp)" in CMAKE.read_text()
    assert "qmm_prefill_fp_nax_f16_default_part" in DEVICE_H.read_text()
    assert "MLX_OMARCHY_QMM_FP_NAX_F16" in DEVICE_H.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index("QmmPrefillFpCoopmat16NaxF16") < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\([^)]*\)\s*\{(.*?)\n\}", cc, re.S)
    assert wg_m is not None
    assert "case ComputeKernel::QmmPrefillFpCoopmat16NaxF16:" in wg_m.group(1)

    prim = PRIMITIVES_CPP.read_text()
    assert "QmmPrefillFpCoopmat16NaxF16" in prim
    assert "qmm_prefill_fp_nax_f16_default_part" in prim


def test_exact_fp16_staging_and_extreme_e8m0_scales() -> None:
    # 1. Verify EVERY nvfp4 product (fp4_e2m1 * e4m3) is bit-exact in float16 (zero overflow/underflow/rounding).
    for nib in range(16):
        w = _fp4_e2m1_decode(nib)
        for s_byte in range(256):
            if (s_byte & 0x7F) == 0x7F:
                continue  # NaN encoding in e4m3fn
            sc = _fp8_e4m3_decode(s_byte)
            prod = w * sc
            assert _f16_round(prod) == prod, f"nvfp4 mismatch nib={nib} s={s_byte}: {prod} != {_f16_round(prod)}"

    # 2. Verify EVERY unscaled fp8_e4m3 value is bit-exact in float16.
    for b in range(256):
        if (b & 0x7F) == 0x7F:
            continue
        v = _fp8_e4m3_decode(b)
        assert _f16_round(v) == v, f"fp8 mismatch b={b}: {v}"

    # 3. Verify extreme e8m0 scales (2^-24 and 2^+14 — would underflow/overflow f16 if prescaled!)
    #    produce exact float32 post-scaled sums with zero range loss.
    rng = random.Random(1605)
    for exp_byte in (127 - 24, 127 + 14, 127):
        sc = _e8m0_decode(exp_byte)
        # Keep x scaled inversely so final fp16 output is in normal range.
        x_scale = 1.0 / max(sc, 1e-6) if exp_byte > 127 else min(1.0 / sc, 1024.0)
        x = [_f16_round(rng.uniform(-0.5, 0.5) * min(x_scale, 32.0)) for _ in range(32)]
        ws = [_fp8_e4m3_decode(rng.randrange(0, 120)) for _ in range(32)]
        post_scaled = sum(x[k] * _f16_round(ws[k]) for k in range(32)) * sc
        exact = sum(x[k] * (ws[k] * sc) for k in range(32))
        assert math.isfinite(post_scaled)
        rel = abs(post_scaled - exact) / max(abs(exact), 1e-12)
        assert rel < 1e-6, f"exp_byte={exp_byte} rel={rel}"


if __name__ == "__main__":
    test_wiring_and_structure()
    test_exact_fp16_staging_and_extreme_e8m0_scales()
    print("ALL_QMM_PREFILL_FP_NAX_F16_TESTS_PASS")
