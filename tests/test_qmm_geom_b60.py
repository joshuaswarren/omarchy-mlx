"""The BMG (Arc Pro B60) decode QMM geometry default.

The 2026-12-15 re-measurement on current main flipped the 2026-12-07
ordering: matched ABBA decode legs show 2x16w2 ahead of the 2x8w2
default on both Qwen3-4B-4bit (+1.85%) and Qwen3.8-9B-mlx-4Bit (+0.73%),
token streams bit-identical (receipts/2026-12-15-b60-qmm-geom-2x16w2).

These pins are source-grep contracts: the default selector must return
"2x16w2" for a BMG device name before the select_qmm_2x8w2 branch, and
the BMG preference must stay gated on the same select_qmm_wide_2x16
probe the fallback used.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DLA = ROOT / "overlay/mlx/backend/omarchy/device_local_activations.h"


def test_bmg_defaults_to_2x16w2_before_2x8w2():
    text = DLA.read_text()
    m = re.search(
        r"inline const char\* select_default_qmm_geometry_name.*?{(.*)",
        text,
        re.DOTALL,
    )
    assert m, "select_default_qmm_geometry_name not found"
    body = m.group(1)
    bmg = body.find('"BMG"')
    ret16 = body.find('return "2x16w2";')
    sel28 = body.find("select_qmm_2x8w2(")
    assert 0 < bmg < ret16 < sel28, body[:1200]


def test_bmg_2x16w2_gated_on_wide_probe():
    text = DLA.read_text()
    m = re.search(
        r'"BMG"\) != std::string_view::npos &&\s*'
        r"select_qmm_wide_2x16\(",
        text,
    )
    assert m, "BMG 2x16w2 default lost its select_qmm_wide_2x16 gate"
