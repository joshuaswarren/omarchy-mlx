"""The M5 Max (G17C) decode QMM geometry default.

The 2026-12-11 same-wheel A/B on Inkling-2-Mini-4bit decode measured the
pure 2x4 bundle over the 2x8w2 default — 87.60 vs 86.43 tok/s mean on
the diag wheel (ids bit-exact), and on the branch-vs-main wheel A/B the
pure bundle won again (86.43 vs 85.23 mean) while a hybrid keeping the
2x8w2 fused aux kernels plus the R2S16 per-N carve-out lost (85.07): the
carve-out's picks were tuned against 2x8w2 and regress under the 2x4
base. G17C therefore defaults to the exact pure 2x4 bundle — the same
QmmGeometry MLX_OMARCHY_QMM_GEOM=2x4 selects — with no part-special
surgery inside qmm_geometry() and no carve-out under the new default.

These pins are source-grep contracts: the Apple 2x8w2 list must not name
G17C, the default selector must return "2x4" for G17C before the 2x8w2
branch, the default branch of qmm_geometry() must carry no G17C
special-case (G17C takes the shared plain 2x4 return), and the R2S16
word carve-out must not cover the plain 2x4 word kernel.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DLA = ROOT / "overlay/mlx/backend/omarchy/device_local_activations.h"
PRIMITIVES = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def test_g17c_not_in_apple_2x8w2_list():
    text = DLA.read_text()
    m = re.search(
        r"inline bool select_qmm_apple_2x8w2.*?return(.*?);", text, re.DOTALL
    )
    assert m, "select_qmm_apple_2x8w2 not found"
    assert '"G17C"' not in m.group(1), m.group(1)


def test_g17c_defaults_to_2x4():
    text = DLA.read_text()
    m = re.search(
        r"inline const char\* select_default_qmm_geometry_name.*?{(.*)",
        text,
        re.DOTALL,
    )
    assert m, "select_default_qmm_geometry_name not found"
    body = m.group(1)
    g17 = body.find('"G17C"')
    ret24 = body.find('return "2x4";')
    sel28 = body.find("select_qmm_2x8w2(")
    assert 0 < g17 < ret24 < sel28, body[:800]


def test_no_g17c_special_geometry_in_default_branch():
    text = PRIMITIVES.read_text()
    start = text.find('const std::string_view chosen')
    end = text.find('if (v == "2x8w2")')
    assert 0 < start < end, "default-name resolution block not found"
    block = text[start:end]
    assert '"G17C"' not in block, block


def test_r2s16_carveout_excludes_plain_word_kernel():
    text = PRIMITIVES.read_text()
    m = re.search(
        r"qmm_geom_env_unset &&(.*?)qmm_g17c_wide_word_n", text, re.DOTALL
    )
    assert m, "R2S16 carve-out condition not found"
    block = m.group(1)
    assert "QmmVecQ4WordSubgroupBF16R2S8W2" in block, block
    assert "QmmVecQ4WordSubgroupBF16)" not in block, block
