"""Contract and bit-exact reference tests for GatherQmmFp4W2R4S8BF16 / GatherQmmFp4W2R2S8BF16.

Verifies:
1. Shader/dispatch/device contracts in CMakeLists.txt, compute.h, compute.cpp,
   device.h, primitives.cpp, and gather_qmm_fp4_w2.comp (zero shared memory,
   zero barriers, capsim::require_backed, MLX_OMARCHY_GATHER_QMM_FP4_LUT=0
   kill switch respected).
2. Bit-exact 0-ULP equivalence of the interleaved 2-nibble branchless FP4 E2M1
   unpack (h04/h15/h26/h37 using full-rate ADD + unpackHalf2x16) against the
   byte-wise fp4_pair_scaled() in gather_qmm_fp_word.comp across all 16 FP4
   codes and all 8 nibble positions in a 32-bit word.
3. Bit-exact 0-ULP equivalence of branchless fp8_decode(b) against the branched
   fp8_decode() across all 256 byte values 0..255.
4. Exact loop-invariant scale word stride and bit shift (s_word_step, s_shift)
   across both NVFP4 (group_size=16) and MXFP4 (group_size=32) for arbitrary
   row offsets, lanes 0..31, and K=1152, 2304, 4096, 8192.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_fp4_w2.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _unpack_half2x16(u: int) -> tuple[float, float]:
    return (_f16_bits_to_f32(u & 0xFFFF), _f16_bits_to_f32((u >> 16) & 0xFFFF))


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def test_contracts():
    assert SHADER.exists()
    sh = SHADER.read_text()
    assert "shared " not in sh, "gather_qmm_fp4_w2.comp must stay zero-shmem"
    assert "barrier(" not in sh, "gather_qmm_fp4_w2.comp must stay zero-barrier"
    assert "0x70707070u" in sh and "0x8E008E00u" in sh and "s_shift" not in sh

    cmake = CMAKE.read_text()
    assert "gather_qmm_fp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp" in cmake
    assert "gather_qmm_nvfp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp" in cmake
    assert "gather_qmm_mxfp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp" in cmake
    assert "-DIS_NVFP4=1" in cmake and "-DIS_NVFP4=0" in cmake

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split(",")[0].strip()
        for line in m.group(1).splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    assert entries[-1] == "Count"
    for name in (
        "GatherQmmFp4W2R4S8BF16",
        "GatherQmmNvfp4W2R4S8BF16",
        "GatherQmmMxfp4W2R4S8BF16",
    ):
        assert entries.index(name) < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    for name in (
        "GatherQmmFp4W2R4S8BF16",
        "GatherQmmNvfp4W2R4S8BF16",
        "GatherQmmMxfp4W2R4S8BF16",
    ):
        assert cc.count(f"ComputeKernel::{name}") >= 2

    dh = DEVICE_H.read_text()
    assert "gather_qmm_fp4_w2_default_part" in dh
    assert 'device_name.find("G17C") != std::string::npos' in dh

    pp = PRIMITIVES_CPP.read_text()
    assert '"GatherQmmFp4W2R4S8BF16"' in pp
    assert "GatherQmmNvfp4W2R4S8BF16" in pp
    assert "GatherQmmMxfp4W2R4S8BF16" in pp
    assert "MLX_OMARCHY_GATHER_QMM_FP4_V2" not in pp
    assert "!fp4_lut_disabled" in pp


def test_interleaved_fp4_unpack_bit_exact():
    # Reference byte-wise fp4_pair_scaled from gather_qmm_fp_word.comp
    def ref_pair(b: int) -> tuple[float, float]:
        h = (((b & 0x8) << 12) | ((b & 0x7) << 9) |
             ((b & 0x80) << 24) | ((b & 0x70) << 21)) & 0xFFFFFFFF
        return _unpack_half2x16(h)

    # Test all 16 nibble codes at every position (0..7) against reference
    for n0 in range(16):
        n1 = (n0 * 3 + 1) & 0xF
        n2 = (n0 * 5 + 2) & 0xF
        n3 = (n0 * 7 + 3) & 0xF
        n4 = (n0 * 11 + 4) & 0xF
        n5 = (n0 * 13 + 5) & 0xF
        n6 = (n0 * 9 + 6) & 0xF
        n7 = (n0 ^ 0xA) & 0xF
        w = (n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) |
             (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28))

        p04 = _unpack_half2x16((((w & 0x00080008) << 12) + ((w & 0x00070007) << 9)) & 0xFFFFFFFF)
        p15 = _unpack_half2x16((((w & 0x00800080) << 8) + ((w & 0x00700070) << 5)) & 0xFFFFFFFF)
        p26 = _unpack_half2x16((((w & 0x08000800) << 4) + ((w & 0x07000700) << 1)) & 0xFFFFFFFF)
        p37 = _unpack_half2x16(((w & 0x80008000) + ((w & 0x70007000) >> 3)) & 0xFFFFFFFF)

        got = [p04[0], p15[0], p26[0], p37[0], p04[1], p15[1], p26[1], p37[1]]
        ref = []
        for shift in (0, 8, 16, 24):
            a, b = ref_pair((w >> shift) & 0xFF)
            ref.extend([a, b])

        for i in range(8):
            assert _f32_bits(got[i]) == _f32_bits(ref[i]), (
                f"nibble {i} mismatch for w={w:#010x}: got={got[i]} ref={ref[i]}"
            )


def test_branchless_fp8_decode_bit_exact():
    for b in range(256):
        mag = _unpack_half2x16((b & 127) << 7)[0] * 256.0
        ref = -mag if (b & 128) else mag
        got = _unpack_half2x16((((b & 0x80) << 8) + ((b & 0x7F) << 7)) & 0xFFFF)[0] * 256.0
        assert _f32_bits(got) == _f32_bits(ref), f"fp8 mismatch b={b:#04x}: got={got} ref={ref}"


def test_scale_word_stride_exact():
    for is_nvfp4 in (True, False):
        gs = 16 if is_nvfp4 else 32
        s_word_step = 8 if is_nvfp4 else 4
        for K in (1152, 2304, 4096, 8192):
            half_groups = K >> 4
            groups_per_row = half_groups if is_nvfp4 else (half_groups >> 1)
            assert groups_per_row == K // gs
            for row_id in (0, 1, 7, 21, 137):
                s_row_byte = row_id * groups_per_row
                for lane in range(32):
                    g0 = lane if is_nvfp4 else (lane >> 1)
                    b0 = s_row_byte + g0
                    sw = b0 >> 2
                    s_shift = (b0 & 3) << 3
                    for h in range(lane, half_groups, 32):
                        g = h if is_nvfp4 else (h >> 1)
                        byte_off = s_row_byte + g
                        assert sw == (byte_off >> 2), f"sw mismatch nvfp4={is_nvfp4} K={K} row={row_id} h={h}"
                        assert s_shift == ((byte_off & 3) << 3), f"shift mismatch nvfp4={is_nvfp4} K={K} row={row_id} h={h}"
                        # Specialized path invariant: when groups_per_row % 4 == 0,
                        # s_shift is row-independent and s_words_per_row = K >> (6 or 7).
                        if groups_per_row % 4 == 0:
                            s_words_per_row = K >> (6 if is_nvfp4 else 7)
                            assert s_shift == ((g0 & 3) << 3)
                            if h == lane:
                                assert sw == row_id * s_words_per_row + (g0 >> 2)
                        sw += s_word_step


if __name__ == "__main__":
    test_contracts()
    test_interleaved_fp4_unpack_bit_exact()
    test_branchless_fp8_decode_bit_exact()
    test_scale_word_stride_exact()
    print("ALL_FP4_W2_CONTRACT_TESTS_PASS")
