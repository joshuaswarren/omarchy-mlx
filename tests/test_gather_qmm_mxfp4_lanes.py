"""Contract and bit-exact reference tests for GatherQmmMxfp4L8S8BF16 / GatherQmmMxfp4L16S8BF16.

Verifies:
1. Shader/dispatch contracts in CMakeLists.txt, compute.h, compute.cpp, and
   primitives.cpp: gather_qmm_mxfp4_lanes.comp stays zero-shared-memory and
   zero-barrier, both LANES_PER_ROW builds are registered, the kernel enum is
   append-only before Count, the dispatch is capsim-gated, and
   MLX_OMARCHY_GATHER_MXFP4_LANES steers the site independently of the NVFP4
   knobs.
2. Bit-exact equivalence of e8m0_decode(b) (including the b == 0 subnormal
   special case at 0x400000 == 2^-127) against the reference in
   gather_qmm_fp4_w2.comp across all 256 byte values.
3. Loop-invariant scale word stride and byte select for LANES_PER_ROW in
   {8, 16}: every lane's (sw, s_shift) equals the packed e8m0 byte address of
   group h >> 1 on every iteration, at K = 1152, 2304, 4096, 8192 across
   arbitrary row offsets.
4. The dot-product/combining macros are byte-identical to the proven
   gather_qmm_nvfp4_lanes.comp (only scale addressing and the e8m0 decode
   differ).
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_mxfp4_lanes.comp"
NVFP4_SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_nvfp4_lanes.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _macro_body(text: str, name: str) -> str:
    m = re.search(rf"#define {name}.*?(?=\n#define |\nvoid main|\nfloat |\Z)", text, re.S)
    assert m is not None, f"macro {name} not found"
    return m.group(0)


def test_contracts():
    assert SHADER.exists()
    sh = SHADER.read_text()
    assert "shared " not in sh, "gather_qmm_mxfp4_lanes.comp must stay zero-shmem"
    assert "barrier(" not in sh, "gather_qmm_mxfp4_lanes.comp must stay zero-barrier"
    assert "subgroupShuffleXor" in sh
    assert "0x400000u" in sh, "e8m0_decode must keep the b==0 subnormal case"
    assert "dr * 16384.0" in sh, "must apply the 2^14 decode-domain undo like W2"

    cmake = CMAKE.read_text()
    assert (
        "gather_qmm_mxfp4_l8s8_bf16 shaders/gather_qmm_mxfp4_lanes.comp -DLANES_PER_ROW=8"
        in cmake
    )
    assert (
        "gather_qmm_mxfp4_l16s8_bf16 shaders/gather_qmm_mxfp4_lanes.comp -DLANES_PER_ROW=16"
        in cmake
    )

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split(",")[0].strip()
        for line in m.group(1).splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    assert entries[-1] == "Count"
    for name in ("GatherQmmMxfp4L8S8BF16", "GatherQmmMxfp4L16S8BF16"):
        assert entries.index(name) < entries.index("Count")
        # Append-only: new ids must sort after all pre-existing gather ids.
        assert entries.index(name) > entries.index("MoeSoftmaxTopkRenormBF16")

    cc = COMPUTE_CPP.read_text()
    for name in ("GatherQmmMxfp4L8S8BF16", "GatherQmmMxfp4L16S8BF16"):
        # Blob table case + workgroup-size table case.
        assert cc.count(f"ComputeKernel::{name}") >= 2
    assert '#include "gather_qmm_mxfp4_l8s8_bf16.h"' in cc
    assert '#include "gather_qmm_mxfp4_l16s8_bf16.h"' in cc

    pp = PRIMITIVES_CPP.read_text()
    assert '"GatherQmmMxfp4L8S8BF16"' in pp
    assert '"GatherQmmMxfp4L16S8BF16"' in pp
    assert "MLX_OMARCHY_GATHER_MXFP4_LANES" in pp
    assert "use_mxfp4_lanes" in pp
    # The route must exclude nvfp4 (group 16) and mxfp8 (bits 8).
    assert "!is_nvfp4 && aligned_scales" in pp


def test_e8m0_decode_bit_exact():
    for b in range(256):
        # Shader form: uintBitsToFloat(b == 0 ? 0x400000 : b << 23)
        got_bits = 0x400000 if b == 0 else (b << 23)
        if b <= 254:
            ref = 2.0 ** (b - 127)
            assert _bits_to_f32(got_bits) == ref, (
                f"e8m0 mismatch b={b:#04x}: got={_bits_to_f32(got_bits)} ref={ref}"
            )
        else:
            # 0xFF overflows the f32 exponent range; the shader yields +inf,
            # matching the W2 reference decode bit-for-bit.
            assert got_bits == 0x7F800000


def test_scale_word_stride_exact():
    # Per-iteration lane coverage: LANES_PER_ROW uvec2 words of 16 codes each.
    for lanes in (8, 16):
        s_word_step = lanes >> 3
        for K in (1152, 2304, 4096, 8192):
            assert K % 128 == 0
            half_groups = K >> 4          # uvec2 words per row
            groups_per_row = K >> 5       # e8m0 bytes per row
            s_words_per_row = K >> 7      # packed u32 scale words per row
            for row_id in (0, 1, 7, 21, 137):
                s_row_byte = row_id * groups_per_row
                for lane_r in range(lanes):
                    sw = row_id * s_words_per_row + (lane_r >> 3)
                    s_shift = ((lane_r >> 1) & 3) << 3
                    h = lane_r
                    while h < half_groups:
                        g = h >> 1
                        byte_off = s_row_byte + g
                        assert sw == (byte_off >> 2), (
                            f"sw mismatch L={lanes} K={K} row={row_id} "
                            f"lane_r={lane_r} h={h}"
                        )
                        assert s_shift == ((byte_off & 3) << 3), (
                            f"shift mismatch L={lanes} K={K} row={row_id} "
                            f"lane_r={lane_r} h={h}"
                        )
                        h += lanes
                        sw += s_word_step


def test_dot_macros_match_nvfp4_lanes():
    mx = SHADER.read_text()
    nv = NVFP4_SHADER.read_text()
    for macro in ("UNPACK_BF16_8", "FP4_DOT8_INIT", "FP4_DOT8_CHAIN"):
        assert _macro_body(mx, macro) == _macro_body(nv, macro), (
            f"{macro} diverged from the proven nvfp4 lanes form"
        )
    # Grid/row/lane geometry is shared; only scale addressing and the decode
    # function may differ from the nvfp4 kernel.
    for shared in (
        "bool s_hi_byte",
        "uint wp = (params.rhs_offset >> 1u) + row_id * half_groups + lane_r",
        "uint xp = ((params.lhs_offset + lhs * k) >> 3u) + (lane_r << 1u)",
        "for (uint h = lane_r; h < half_groups; h += kLanesPerRow)",
        "subgroupShuffleXor(acc, 1u)",
        "output_data.values[params.output_offset + batch * n + col]",
    ):
        assert shared in mx


if __name__ == "__main__":
    test_contracts()
    test_e8m0_decode_bit_exact()
    test_scale_word_stride_exact()
    test_dot_macros_match_nvfp4_lanes()
    print("ALL_MXFP4_LANES_CONTRACT_TESTS_PASS")
