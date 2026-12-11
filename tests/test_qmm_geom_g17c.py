"""The M5 Max (G17C) decode QMM geometry default.

The 2026-12-11 A/Bs on the bench host settled the geometry in both
directions. On Inkling-2-Mini-4bit decode the pure 2x4 bundle beat the
2x8w2 default (87.60 vs 86.43 tok/s mean on the diag wheel, ids
bit-exact; branch-vs-main wheel A/B 86.43 vs 85.23). A same-wheel dense
Qwen3-4B-Instruct-2507-4bit A/B then measured pure 2x4 losing 154.7 vs
159.2 tok/s to the 2x8w2 bundle: dense models route through the R2S8W2
fused SwiGLU/ResNorm/OutgateResNorm aux kernels that the pure bundle
drops. G17C therefore defaults to "2x4a" — plain 2x4 word/multi plus the
2x8w2 aux kernels — with no R2S16 carve-out: its picks were tuned
against 2x8w2 and regressed under the 2x4 base (hybrid+carve-out 85.07
< pure 86.43 on Inkling), so the helper was deleted.

These pins are source-grep contracts: the Apple 2x8w2 list must not name
G17C, the default selector must return "2x4a" for G17C before the 2x8w2
branch, the "2x4a" construction must keep plain 2x4 word/multi kernels
while retaining the R2S8W2 SwiGLU/ResNorm/OutgateResNorm aux kernels,
and the deleted carve-out helper must stay deleted.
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


def test_g17c_defaults_to_2x4a():
    text = DLA.read_text()
    m = re.search(
        r"inline const char\* select_default_qmm_geometry_name.*?{(.*)",
        text,
        re.DOTALL,
    )
    assert m, "select_default_qmm_geometry_name not found"
    body = m.group(1)
    g17 = body.find('"G17C"')
    ret = body.find('return "2x4a";')
    sel28 = body.find("select_qmm_2x8w2(")
    assert 0 < g17 < ret < sel28, body[:800]


def test_2x4a_bundle_keeps_2x4_word_multi_and_8w2_aux():
    text = PRIMITIVES.read_text()
    m = re.search(
        r'chosen == "2x4a"\) \{(.*?)\n      \}', text, re.DOTALL
    )
    assert m, "default-branch 2x4a construction not found"
    block = m.group(1)
    # Built from the 2x8w2 bundle so the fused aux kernels are retained.
    assert "make_2x8w2()" in block, block
    # Word and multi are the plain 2x4 kernels; word_w2 must be cleared
    # (the plain word kernel does not need even-offset N).
    assert "g.word = K::QmmVecQ4WordSubgroupBF16;" in block, block
    assert "g.multi = K::QmmVecQ4MultiSubgroupBF16;" in block, block
    assert "g.word_w2 = false;" in block, block
    assert 'g.name = "2x4a";' in block, block


def test_r2s16_carveout_deleted():
    text = PRIMITIVES.read_text() + DLA.read_text()
    assert "qmm_g17c_wide_word_n" not in text
    assert "qmm_geom_env_unset" not in text
