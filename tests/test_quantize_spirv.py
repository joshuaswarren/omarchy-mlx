"""Compile, SPIR-V validate, and verify exact bit-level contracts for quantize.comp."""

from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER_SRC = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders" / "quantize.comp"

VARIANTS = [
    ("quantize_f32", []),
    ("quantize_f16", ["-DUSE_FP16=1"]),
    ("quantize_bf16", ["-DUSE_BF16=1"]),
    ("quantize_fp_f32", ["-DFP_MODE=1"]),
    ("quantize_fp_f16", ["-DFP_MODE=1", "-DUSE_FP16=1"]),
    ("quantize_fp_bf16", ["-DFP_MODE=1", "-DUSE_BF16=1"]),
]


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _e8m0_encode_ref(x: float) -> int:
    """Original log2 + round-up E8M0 encoder from quantize.comp."""
    if math.isnan(x) or math.isinf(x):
        return 0xFF
    if x <= 0.0:
        return 0x00
    n = max(-127, min(127, round(math.log2(x))))
    bits = n + 127
    decoded = _u32_to_f32(0x00400000 if bits == 0 else (bits << 23))
    if bits < 0xFE and decoded < x:
        bits += 1
    return bits


def _e8m0_encode_int(x: float) -> int:
    """Pure IEEE-754 integer exponent E8M0 encoder from quantize.comp."""
    xb = _f32_to_u32(x)
    if (xb & 0x7FFFFFFF) >= 0x7F800000:
        return 0xFF
    if (xb & 0x80000000) != 0 or xb == 0:
        return 0x00
    if xb <= 0x00400000:
        return 0x00
    e = xb >> 23
    if e == 0:
        return 0x01
    m = xb & 0x7FFFFF
    return (e + 1) if (m != 0 and e < 0xFE) else e


def _e8m0_decode(bits: int) -> float:
    return _u32_to_f32(0x00400000 if bits == 0 else (bits << 23))


def _e8m0_inv_int(bits: int) -> float:
    if bits == 0xFF:
        return 0.0
    if bits == 0xFE:
        return _u32_to_f32(0x00400000)
    return _u32_to_f32((254 - bits) << 23)


def _pack_ref_stream(codes: list[int], bits: int) -> list[int]:
    """Reference little-endian bitstream packing into uint32 words."""
    total_bits = len(codes) * bits
    assert total_bits % 32 == 0
    buf = bytearray(total_bits // 8)
    bit_pos = 0
    for q in codes:
        for b in range(bits):
            if (q >> b) & 1:
                buf[bit_pos // 8] |= 1 << (bit_pos % 8)
            bit_pos += 1
    return list(struct.unpack(f"<{len(buf) // 4}I", buf))


def _pack_coop_lane8(codes: list[int], bits: int) -> list[int]:
    """Emulate the 8-element-per-lane cooperative word packing from quantize.comp."""
    group_size = len(codes)
    lanes = group_size // 8
    words_per_group = (group_size * bits) // 32
    out = [0] * words_per_group
    lane_q = [codes[l * 8 : (l + 1) * 8] for l in range(lanes)]

    if bits == 4:
        for l, q in enumerate(lane_q):
            out[l] = sum(q[i] << (4 * i) for i in range(8))
    elif bits == 8:
        for l, q in enumerate(lane_q):
            out[l * 2 + 0] = sum(q[i] << (8 * i) for i in range(4))
            out[l * 2 + 1] = sum(q[4 + i] << (8 * i) for i in range(4))
    elif bits == 2:
        hw = [sum(q[i] << (2 * i) for i in range(8)) for q in lane_q]
        for l in range(0, lanes, 2):
            out[l >> 1] = hw[l] | ((hw[l + 1] << 16) & 0xFFFFFFFF)
    elif bits == 6:
        lo32 = []
        hi16 = []
        for q in lane_q:
            p0 = q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18)
            p1 = q[4] | (q[5] << 6) | (q[6] << 12) | (q[7] << 18)
            lo32.append((p0 | (p1 << 24)) & 0xFFFFFFFF)
            hi16.append(p1 >> 8)
        for l in range(lanes):
            base_w = (l >> 1) * 3
            if (l & 1) == 0:
                out[base_w + 0] = lo32[l]
                out[base_w + 1] = (hi16[l] | (lo32[l + 1] << 16)) & 0xFFFFFFFF
            else:
                out[base_w + 2] = ((lo32[l] >> 16) | (hi16[l] << 16)) & 0xFFFFFFFF
    elif bits == 3:
        p = [sum(q[i] << (3 * i) for i in range(8)) for q in lane_q]
        for l in range(lanes):
            k = l & 3
            if k < 3:
                p_next = p[(l & ~3) + ((k + 1) & 3)]
                if k == 0:
                    w = (p[l] | (p_next << 24)) & 0xFFFFFFFF
                elif k == 1:
                    w = ((p[l] >> 8) | (p_next << 16)) & 0xFFFFFFFF
                else:
                    w = ((p[l] >> 16) | (p_next << 8)) & 0xFFFFFFFF
                out[(l >> 2) * 3 + k] = w
    elif bits == 5:
        lo32 = []
        hi8 = []
        for q in lane_q:
            lo = (
                q[0]
                | (q[1] << 5)
                | (q[2] << 10)
                | (q[3] << 15)
                | (q[4] << 20)
                | (q[5] << 25)
                | ((q[6] << 30) & 0xFFFFFFFF)
            )
            hi = (q[6] >> 2) | (q[7] << 3)
            lo32.append(lo)
            hi8.append(hi)
        for l in range(lanes):
            k = l & 3
            lo_next = lo32[(l & ~3) + ((k + 1) & 3)]
            base_w = (l >> 2) * 5
            if k == 0:
                out[base_w + 0] = lo32[l]
                out[base_w + 1] = (hi8[l] | (lo_next << 8)) & 0xFFFFFFFF
            elif k == 1:
                out[base_w + 2] = ((lo32[l] >> 24) | (hi8[l] << 8) | (lo_next << 16)) & 0xFFFFFFFF
            elif k == 2:
                out[base_w + 3] = ((lo32[l] >> 16) | (hi8[l] << 16) | (lo_next << 24)) & 0xFFFFFFFF
            else:
                out[base_w + 4] = ((lo32[l] >> 8) | (hi8[l] << 24)) & 0xFFFFFFFF
    else:
        raise ValueError(f"unexpected bits={bits}")
    return out


class QuantizeSpirvTests(unittest.TestCase):
    def test_all_six_variants_compile_and_validate(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("no glslc or glslangValidator on PATH")

        self.assertTrue(SHADER_SRC.is_file(), f"missing shader {SHADER_SRC}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for name, defs in VARIANTS:
                if glslc:
                    spv = tmp_path / f"{name}_glslc.spv"
                    subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER_SRC), "-o", str(spv)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                if glslang:
                    spv = tmp_path / f"{name}_glslang.spv"
                    subprocess.run(
                        [glslang, "-V", "-Os", "--target-env", "vulkan1.3", *defs, str(SHADER_SRC), "-o", str(spv)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            check=True,
                            capture_output=True,
                            text=True,
                        )

    def test_shader_preserves_g18g_stage_and_dekker_refinement(self) -> None:
        src = SHADER_SRC.read_text(encoding="utf-8")
        self.assertIn("shared uint global_scale_word;", src)
        self.assertIn("float precise_div(float a, float b)", src)
        self.assertIn("8193.0", src)

    def test_e8m0_integer_encoder_and_reciprocal_bit_exact(self) -> None:
        specials = [
            0.0,
            -0.0,
            -1.0,
            -1e-38,
            math.inf,
            -math.inf,
            math.nan,
            _u32_to_f32(0x00000001),  # min subnormal
            _u32_to_f32(0x003FFFFF),  # just below 2^-127
            _u32_to_f32(0x00400000),  # exact 2^-127
            _u32_to_f32(0x00400001),  # just above 2^-127
            _u32_to_f32(0x007FFFFF),  # max subnormal
            _u32_to_f32(0x00800000),  # min normal 2^-126
            _u32_to_f32(0x7F7FFFFF),  # FLT_MAX
        ]
        for e in range(1, 255):
            for mant in (0, 1, 0x3FFFFF, 0x400000, 0x7FFFFF):
                specials.append(_u32_to_f32((e << 23) | mant))
        for val in specials:
            self.assertEqual(
                _e8m0_encode_int(val),
                _e8m0_encode_ref(val),
                f"mismatch on x={val!r} (0x{_f32_to_u32(val):08x})",
            )
        for code in range(256):
            dec = _e8m0_decode(code)
            ref_inv = 0.0 if (dec == 0.0 or math.isinf(dec)) else (1.0 / dec)
            got_inv = _e8m0_inv_int(code)
            self.assertEqual(
                _f32_to_u32(got_inv),
                _f32_to_u32(ref_inv),
                f"inv mismatch on e8m0 code={code}",
            )

    def test_cooperative_bit_packing_matches_reference_stream(self) -> None:
        rng = random.Random(20261226)
        for bits in (2, 3, 4, 5, 6, 8):
            mask = (1 << bits) - 1
            for group_size in (32, 64, 128):
                for _ in range(8):
                    codes = [rng.randint(0, mask) for _ in range(group_size)]
                    self.assertEqual(
                        _pack_coop_lane8(codes, bits),
                        _pack_ref_stream(codes, bits),
                        f"pack mismatch for bits={bits} G={group_size}",
                    )


if __name__ == "__main__":
    unittest.main()
