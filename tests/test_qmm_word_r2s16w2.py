"""QmmVecQ4WordSubgroupBF16R2S16W2 pins (B60 decode word W2 twin).

The -DQMM_W2=1 variant of the 512-lane R2S16 word tile keeps the same
32 cols/WG geometry and per-lane FMA chain (uvec2 weight loads), so it is
0-ULP vs QmmVecQ4WordSubgroupBF16R2S16. These pins are source-grep
contracts: the shader line must exist in CMake, the enum must be appended
before Count (stable kernel ids), and the dispatch pick must live behind
the MLX_OMARCHY_WORD_R2S16W2 env opt-in with an even-offset guard (the
jw16 B60 matched ABBA measured wall parity, so the twin stays opt-in).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "overlay" / "mlx" / "backend" / "omarchy"


def test_cmake_builds_r2s16w2_twin():
    text = (BACKEND / "CMakeLists.txt").read_text()
    assert re.search(
        r"omarchy_shader\(qmm_vec_q4_word_subgroup_bf16_r2s16w2\s+"
        r"shaders/qmm_vec\.comp.*-DROWS_PER_SLOT=2.*-DSLOTS_PER_GROUP=16.*-DQMM_W2=1",
        text,
    ), "r2s16w2 variant missing from CMakeLists"


def test_enum_appended_before_count():
    text = (BACKEND / "compute.h").read_text()
    tail = text[text.index("QmmVecQ4WordSubgroupBF16R2S16W2"):]
    assert tail.index("QmmVecQ4WordSubgroupBF16R2S16W2") < tail.index("Count")


def test_shader_bytes_and_workgroup_table():
    text = (BACKEND / "compute.cpp").read_text()
    assert "qmm_vec_q4_word_subgroup_bf16_r2s16w2," in text
    assert '#include "qmm_vec_q4_word_subgroup_bf16_r2s16w2.h"' in text


def test_dispatch_pick_gated_by_predicate_and_even_guard():
    text = (BACKEND / "primitives.cpp").read_text()
    pick = text.index("QmmVecQ4WordSubgroupBF16R2S16W2;")
    window = text[max(0, pick - 800):pick]
    assert 'omarchy::env_str("MLX_OMARCHY_WORD_R2S16W2")' in window
    assert "params.rhs_offset & 1u" in window
    assert "params.shape[1] & 1u" in window
