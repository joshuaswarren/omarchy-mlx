"""The M5 Max (G17C) decode QMM geometry default.

The 2026-12-11 A/Bs on the bench host settled the geometry in both
directions. The shipped "2x4am" default beats the 2x8w2 default in
shipped-default same-wheel legs (+0.5% on Inkling-2-Mini-4bit at 85.96
vs 85.53 tok/s, dense parity on Qwen3-4B at 160.0 vs 160.2, ids
bit-exact). A same-wheel dense
Qwen3-4B-Instruct-2507-4bit A/B then measured pure 2x4 losing 154.7 vs
159.2 tok/s to the 2x8w2 bundle: dense models route through the R2S8W2
fused SwiGLU/ResNorm/OutgateResNorm aux kernels that the pure bundle
drops. An env-probe decomposition then split the win per kernel: Inkling
takes the plain 2x4 WORD kernel (2x4aw with the R2S8W2 word loses ~1.4
tok/s) while dense takes the R2S8W2 MULTI kernel (2x4am matches 2x8w2
at ~160.8 tok/s; 2x4a/2x4aw sit at ~157). G17C therefore defaults to
"2x4am" — plain 2x4 word + R2S8W2 multi + the retained 2x8w2 aux
kernels — with no R2S16 carve-out: its picks were tuned against 2x8w2
and regressed under the 2x4 base, so the helper was deleted.

These pins are source-grep contracts: the Apple 2x8w2 list must not name
G17C, the default selector must return "2x4am" for G17C before the 2x8w2
branch, the "2x4am" construction must keep the plain 2x4 word kernel
and the R2S8W2 multi kernel while retaining the R2S8W2
SwiGLU/ResNorm/OutgateResNorm aux kernels,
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


def test_g17c_defaults_to_2x4am():
    text = DLA.read_text()
    m = re.search(
        r"inline const char\* select_default_qmm_geometry_name.*?{(.*)",
        text,
        re.DOTALL,
    )
    assert m, "select_default_qmm_geometry_name not found"
    body = m.group(1)
    g17 = body.find('"G17C"')
    ret = body.find('return "2x4am";')
    sel28 = body.find("select_qmm_2x8w2(")
    assert 0 < g17 < ret < sel28, body[:800]


def test_2x4am_bundle_keeps_2x4_word_8w2_multi_and_aux():
    text = PRIMITIVES.read_text()
    m = re.search(
        r'chosen == "2x4am"\) \{(.*?)\n      \}', text, re.DOTALL
    )
    assert m, "default-branch 2x4am construction not found"
    block = m.group(1)
    # Built from the 2x8w2 bundle so the R2S8W2 multi pick and the fused
    # aux kernels are retained.
    assert "make_2x8w2()" in block, block
    # Word is the plain 2x4 kernel and word_w2 must be cleared (the
    # plain word kernel does not need even-offset N); multi is NOT
    # reassigned — it keeps the 2x8w2 pick from the base bundle, and
    # multi_columns must be 16 so the R2S8W2 multi kernel gets its
    # 16-column workgroup grid rather than inheriting the word path's 8.
    assert "g.word = K::QmmVecQ4WordSubgroupBF16;" in block, block
    assert "g.multi =" not in block, block
    assert "g.multi_columns = 16u;" in block, block
    assert "g.word_w2 = false;" in block, block
    assert 'g.name = "2x4am";' in block, block


def test_r2s16_carveout_deleted():
    text = PRIMITIVES.read_text() + DLA.read_text()
    assert "qmm_g17c_wide_word_n" not in text
    assert "qmm_geom_env_unset" not in text
