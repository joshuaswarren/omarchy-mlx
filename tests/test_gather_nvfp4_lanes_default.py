"""The NVFP4 gather's lanes default per part.

The M5 Max (G17C) takes lanes-16 at the direct gather-QMM site: the
2026-12-11 G17C same-wheel ABBA (Inkling-2-Mini-4bit decode, index_count=8
gather-QMMs, ids bit-exact) measured lanes-16 over W2R4S8 at medians
86.66 vs 84.45 tok/s (+2.6% on medians, +2.5% on means; one kernel sweep
plus two AB-ordered pairs; lanes-8 flat, W2R2 flat-to-negative). That supersedes the 2026-12-08 sweep, which
predated the moe_decode_budget=60000 calibration and used different
shapes. The M1 Max (G13C) and G13D keep lanes-8. The G17C Group4 site
(index_count>=16 gather shapes: prefill and MTP draft-verify batches)
defaults to lanes-16 too: the 2026-12-11 same-wheel MTP decode A/B
(8 interleaved legs) measured Group4L16 at 71.58 vs W2Group4's 70.97
tok/s mean (+0.9%, within run spread), MTP ids bit-exact. The fused-SwiGLU and combine gather sites keep G17C on the
W2 path: those sites were not re-measured on the part.

This pins that at every NVFP4 dispatch site: the direct site must name
G17C for lanes-16, the other sites must not name G17C, every site must
keep G13C, and the environment must still override on any part. The
direct site's decision lives in nvfp4_direct_lanes_mode, which the
expert output GEMM conv-res fold shares.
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


def _direct_decision(text):
    m = re.search(
        r"int nvfp4_direct_lanes_mode\([^)]*\) \{(.*?)\n\}", text, re.DOTALL
    )
    assert m, "nvfp4_direct_lanes_mode not found"
    return m.group(1)


def test_nvfp4_lanes_default_sites():
    text, matches = _sites()
    direct, swiglu, combine = (m.group(1) for m in matches)
    assert "nvfp4_direct_lanes_mode(" in direct, direct
    direct = _direct_decision(text)
    assert '"G17C"' in direct, direct
    assert '"G13C"' in direct, direct
    assert "MLX_OMARCHY_GATHER_NVFP4_LANES" in direct, direct
    for block in (swiglu, combine):
        assert '"G17C"' not in block, block
        assert '"G13C"' in block, block


def test_nvfp4_lanes_env_override_at_every_site():
    text, matches = _sites()
    for match in matches:
        around = text[max(0, match.start() - 500) : match.end() + 500]
        assert "MLX_OMARCHY_GATHER_NVFP4_LANES" in around, around


def test_g17c_group4_pin_yields_to_env():
    text = PRIMITIVES_CPP.read_text()
    m = re.search(r"int fp4_g4_lanes_mode =(.*?);", text, re.DOTALL)
    assert m, "fp4_g4_lanes_mode site not found"
    block = m.group(1)
    assert '"G17C"' in block, block
    # The G17C pin resolves to lanes-16 when the env is unset.
    assert re.search(r'"G17C".*?\?\s*16\s*:', block, re.DOTALL), block
    # The G17C Group4 pin applies only when
    # MLX_OMARCHY_GATHER_NVFP4_LANES is unset: the block must test
    # fp4_lanes_str so an env-forced lanes mode still reaches the
    # index_count>=16 site for A/B runs.
    assert "fp4_lanes_str" in block, block
