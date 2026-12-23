"""The NVFP4 gather's lanes default per part.

The M5 Max (G17C) takes the row-exact lanes-8 family on the direct and
Group4 sites. The older lanes kernels were not row-count bit-exact:
gather_qmm_nvfp4_group4_lanes emitted two bit families per launch
(grouped cells vs singleton cells), so a row's result depended on expert
sharing and broke MTP greedy-exactness on nvfp4 (oQ4e diverged at index
41), which is why G17C used the W2 family from 2026-12-15. The L8R2 +
Group4L8S8R2 pair matches the R2 reduction across M=1 and M=2..8 and
measured 0 uint16 bit diffs on both Inkling-2-Mini-4bit and
Inkling-2-Mini-oQ4e-mtp (receipts/2026-12-19-g17c-inkling-m5-130tps.md).
The M1 Max (G13C) and G13D keep lanes-8. The G17C Group4 site
(index_count>=16 gather shapes: prefill and MTP draft-verify batches)
follows the direct-site mode; G13G keeps its Group4 lanes-8 exception.
The fused-SwiGLU and combine gather sites keep G17C on the W2 path:
those sites were not re-measured on the part.

This pins that at every NVFP4 dispatch site: only the direct decision
names G17C (with G13C/G13D, on lanes-8), the SwiGLU and combine sites
stay off it, every site keeps the env
override, and the Group4 site can still be steered independently. The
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
    # G17C takes lanes-8 with the R2 Group4 kernel: row-exact across
    # M=1..8 (see the module docstring).
    assert '"G17C"' in direct, direct
    assert '"G13C"' in direct, direct
    assert '"G13D"' in direct, direct
    assert re.search(r"\?\s*8\s*:\s*32", direct), direct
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
    # No G17C pin here: the Group4 site follows the direct-site mode.
    # G13G keeps lanes-8.
    assert '"G17C"' not in block, block
    assert re.search(
        r'"G13G".*?\?\s*8\s*:\s*fp4_lanes_mode', block, re.DOTALL
    ), block
    # MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES still steers the
    # index_count>=16 site independently for A/B runs.
    after = text[m.end() : m.end() + 600]
    assert "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES" in after, after
