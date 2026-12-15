"""The BMG (Arc Pro B60) Intel prefill QMM m-tile pick.

QmmPrefillIntelBF16's 16-row m-tile makes the grid stream the whole
weight tensor once per 16 activation rows; it sits at ~71% of prefill
GPU time on BMG (receipts/2026-12-15-b60-qmm-geom-2x16w2 census note).
The -DTILE_M=32 twin gives each subgroup two 8-row blocks, halving the
m-tile count - and so the weight-stream passes - for calls whose
matrix_m is a multiple of 32, with bit-identical output (same operands,
same K-order accumulation).

These pins are source-grep contracts: the dispatch must pick the M32
kernel only when the chunk's matrix_m is a multiple of 32, the pick
must stay opt-out-able via MLX_OMARCHY_QMM_INTEL_M32, and the shader
must derive blocks-per-subgroup from TILE_M so both builds share one
source.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIM = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_intel_bf16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"


def test_m32_pick_gated_on_matrix_m_16_aligned_ge_32():
    text = PRIM.read_text()
    i = text.find("QmmPrefillIntelBF16M32")
    assert i > 0, "M32 kernel never dispatched"
    window = text[max(0, i - 2000) : i]
    assert "cp.matrix_m % 16u" in window, (
        "M32 pick lost its matrix_m % 16 alignment gate"
    )
    assert "cp.matrix_m >= 32u" in window, (
        "M32 pick lost its matrix_m >= 32 floor"
    )
    assert "MLX_OMARCHY_QMM_INTEL_M32" in window, (
        "M32 pick lost its env opt-out"
    )


def test_a_load_clamp_keeps_whole_tile_in_bounds():
    text = SHADER.read_text()
    assert "params.matrix_m - MAT_M" in text, (
        "A-load clamp must bound the whole 8-row tile, not just the start"
    )


def test_shader_blocks_per_subgroup_derives_from_tile_m():
    text = SHADER.read_text()
    assert "const uint BPS = TILE_M / (2u * 8u);" in text
    assert "acc[BPS][NB]" in text
    # Per-subgroup block indexing must fan out over BPS, not hardcode 1.
    assert "g_sub_rb * BPS + blk" in text
    assert "acc[rb % BPS][cb]" in text


def test_cmake_builds_m32_twin():
    text = CMAKE.read_text()
    assert (
        "qmm_intel_bf16_m32 shaders/qmm_intel_bf16.comp -DTILE_M=32"
        in text
    )
