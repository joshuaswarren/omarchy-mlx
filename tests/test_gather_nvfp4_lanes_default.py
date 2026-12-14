"""The NVFP4 gather's lanes default per part.

The M5 Max (G17C) takes the W2 family: the lanes gather kernels are not
row-count bit-exact - gather_qmm_nvfp4_group4_lanes emits two bit
families per launch (grouped cells vs singleton cells), so a row's
result depends on expert sharing, which compounds in conv state across
verify rounds and breaks MTP greedy-exactness on nvfp4 (oQ4e diverged
at index 41). W2 also measured faster on the 2026-12-15 oQ4e decode A/B
(69.56 vs 68.51 tok/s), superseding the 2026-12-11 lanes-16 pin taken on
the 4bit quant. The M1 Max (G13C) and G13D keep lanes-8. The G17C Group4
site (index_count>=16 gather shapes: prefill and MTP draft-verify
batches) follows the direct-site mode for the same reason; G13G keeps
its Group4 lanes-8 exception. The fused-SwiGLU and combine gather sites
keep G17C on the W2 path: those sites were not re-measured on the part.

This pins that at every NVFP4 dispatch site: no site names G17C, the
direct decision keeps G13C/G13D on lanes-8, every site keeps the env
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
    # No G17C pin: the part resolves to the W2 (32) default because the
    # lanes kernels are not row-count bit-exact (oQ4e MTP verify).
    assert '"G17C"' not in direct, direct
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
    # No G17C pin: the Group4 site follows the direct-site mode (W2
    # default) because the lanes Group4 kernel is not row-count
    # bit-exact with the direct lanes kernels. G13G keeps lanes-8.
    assert '"G17C"' not in block, block
    assert re.search(
        r'"G13G".*?\?\s*8\s*:\s*fp4_lanes_mode', block, re.DOTALL
    ), block
    # MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES still steers the
    # index_count>=16 site independently for A/B runs.
    after = text[m.end() : m.end() + 600]
    assert "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES" in after, after
