"""The M5 Max (G17C) decode QMM geometry default.

The 2026-12-11 same-wheel A/B on Inkling-2-Mini-4bit decode (one kernel
sweep plus two AB-ordered pairs, ids bit-exact) measured the plain 2x4
geometry over the 2x8w2 default at medians 87.62 vs 86.45 tok/s (+1.4%
on medians, +1.4% on means; every 2x4 leg ahead of every 2x8w2 leg;
1x8w2 86.39, 2x16 85.55). That falsified the SUP-lever3 hypothesis that
moved G17C onto the 2x8w2 Apple list unmeasured. G17C therefore defaults
to the 2x4 word/multi kernels in select_default_qmm_geometry_name while
qmm_geometry() keeps the 2x8w2 fused SwiGLU/ResNorm/OutgateResNorm aux
kernels (unmeasured sites stay on proven builds), and the per-N R2S16
word carve-out (N=1024/6552) still fires under the default selection.

These pins are source-grep contracts: the Apple 2x8w2 list must not name
G17C, the default selector must return "2x4" for G17C before the 2x8w2
branch, the G17C geometry must be built from make_2x8w2() so the aux
kernels survive, and the R2S16 carve-out must cover the plain word
kernel.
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


def test_g17c_2x4_keeps_2x8w2_aux_kernels():
    text = PRIMITIVES.read_text()
    m = re.search(
        r'if \(caps\.device_name\.find\("G17C"\).*?return g;\s*}', text, re.DOTALL
    )
    assert m, "G17C 2x4 geometry branch not found"
    block = m.group(0)
    assert "make_2x8w2()" in block, block
    assert 'g.word = K::QmmVecQ4WordSubgroupBF16;' in block, block
    assert 'g.multi = K::QmmVecQ4MultiSubgroupBF16;' in block, block


def test_r2s16_carveout_covers_plain_word_kernel():
    text = PRIMITIVES.read_text()
    m = re.search(
        r"qmm_geom_env_unset &&(.*?)qmm_g17c_wide_word_n", text, re.DOTALL
    )
    assert m, "R2S16 carve-out condition not found"
    block = m.group(1)
    assert "QmmVecQ4WordSubgroupBF16R2S8W2" in block, block
    assert "QmmVecQ4WordSubgroupBF16)" in block, block
