"""The NVFP4 gather's lanes default per part.

The M5 Max (G17C) takes the W2 gather path by default: the 2026-12-08 M5 Max
lanes A/B (Inkling-2-Mini-4bit, six rounds of three prompts, arms rotated in
one process) measured the W2 path 1.5-1.8% faster than the lanes-8 default and
lanes-16 1.4-1.6% slower, so a wider fetch is not the limiter there and the
M1 Max number does not carry over. The M1 Max (G13C) and G13D keep lanes-8.

This pins that at every NVFP4 dispatch site: the lanes-8 default must not
mention the G17C, must keep the G13C, and must still be overridable by the
environment on any part.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _sites():
    text = PRIMITIVES_CPP.read_text()
    matches = list(re.finditer(r"int fp4_lanes_mode =(.*?);", text, re.DOTALL))
    assert len(matches) == 3, [m.group(0) for m in matches]
    return text, matches


def test_nvfp4_lanes_default_sites():
    _, matches = _sites()
    for match in matches:
        block = match.group(1)
        assert '"G17C"' not in block, block
        assert '"G13C"' in block, block


def test_nvfp4_lanes_env_override_at_every_site():
    text, matches = _sites()
    for match in matches:
        around = text[max(0, match.start() - 500) : match.end() + 500]
        assert "MLX_OMARCHY_GATHER_NVFP4_LANES" in around, around
