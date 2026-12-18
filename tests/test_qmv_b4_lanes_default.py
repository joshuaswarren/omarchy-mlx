"""The 2..4-row Q4 vector matmul takes the existing kernels by default.

The LowReg lane kernels (QmmVecQ4Batch{2,3,4}LowRegL8S8BF16 and the L16
twins) are not row-count bit-exact: a row of a 2..4-row call does not carry
the bits of the 1-row QmmVecQ4WordSubgroupBF16 call. On the M5 Max (G17C)
that drift compounds across MTP verify rounds and breaks greedy-exactness
on Inkling-2-Mini (a fixed draft length of 1 to 3 diverges at decode index
48 on the chat prompt). So the three selection sites (the lowreg-resolves probe, the batch
kernel pick and the small_t block loop) default the lanes off for every
part.

This pins that: the default is 0, no site names G17C, and the
MLX_OMARCHY_QMV_B4_LANES override stays for forcing a variant.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _decls():
    text = PRIMITIVES_CPP.read_text()
    return text, list(re.finditer(r"int (?:b4|small_t)_lanes\s*=([^;]*);", text))


def test_b4_lanes_default_is_zero_at_every_site():
    _, decls = _decls()
    assert len(decls) == 3, [m.group(0) for m in decls]
    for m in decls:
        assert m.group(1).strip() == "0", m.group(0)


def test_b4_lanes_override_survives_at_every_site():
    text, _ = _decls()
    assert text.count('"MLX_OMARCHY_QMV_B4_LANES"') == 3
    assert 'std::strcmp(lanes_str, "8")' in text
    assert 'std::strcmp(b4_lanes_str, "8")' in text
    assert 'std::strcmp(small_t_lanes_str, "8")' in text
