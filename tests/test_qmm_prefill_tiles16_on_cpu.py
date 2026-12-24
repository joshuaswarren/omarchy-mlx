"""The bf16 builds of the 16x16x16 prefill tiles (M5, RDNA4), run on the CPU against exact sums.

They need the bf16 16x16x16 matrix shape, which no CI device has. The gate and the kernel pick are cut out of
primitives.cpp and run as they are, and the shader of the kernel they pick runs on the CPU (shader_on_cpu/).
Every output must have the bits of a scalar product: weights rounded to bf16, products added in ascending K,
one rounding at the store.

How a driver rounds a weight to bf16 is its choice. The runner rounds to nearest even for the M5. For RADV it cuts
the low half off, which is what the RDNA4 shader writes out by hand, so both of its 4-bit builds must agree.

A wrong bit, an access outside an array or outside shared memory, and an output written twice or never are
failures. Needs Python and a C++ compiler on Linux. No MLX build, no GPU. Not covered: the f16 builds, and the
16-row tile for draft checks (QmmPrefillCoopmat16NaxM16BF16), which has its own route.
"""

import re

import pytest

from tests.shader_on_cpu.build import (
    OMARCHY,
    Driver,
    kernel_code,
    needs_cpu_runner,
    shader,
    with_fault,
)
from tests.test_prefill_decode_kernel_contracts import PRIMITIVES, between, block

pytestmark = needs_cpu_runner

M5, RDNA4 = "Apple M5 Max (G17C)", "AMD Radeon RX 9070 (RADV GFX1201)"
FALLBACK = "QmmPrefillCoopmat16NaxBF16"


def pieces():
    """The host code that the driver is built from."""
    device = (OMARCHY / "device.h").read_text(encoding="utf-8")
    policy = (OMARCHY / "gather_tile_policy.h").read_text(encoding="utf-8")
    return {
        "nax_gate": between(PRIMITIVES, "  bool use_qmm_nax_bf16 = false;", "#endif\n"),
        "nax_route": block(PRIMITIVES, "    if (use_qmm_nax_bf16) {"),
        "device_rules": "\n".join([
            block(device, "inline bool qmm_prefill_nax_bf16_default_part("),
            block(device, "inline int qmm_prefill_nax_min_m_part("),
            block(device, "inline int qmm_prefill_nax_min_m_requested("),
            between(policy, "inline constexpr size_t kQmmPrefillM64MaxRows", ";"),
            block(policy, "inline bool qmm_prefill_q4_tile_m64_part("),
            block(policy, "inline bool qmm_prefill_q4_nax_v2_radv_default_part("),
        ]),
        "pack_batch_rows": block(PRIMITIVES, "inline omarchy::ComputeParams qmm_pack_batch_rows("),
        "compute_params": block((OMARCHY / "compute.h").read_text(encoding="utf-8"), "struct ComputeParams {") + ";",
        "bf16_store": block(shader("cast.comp"), "uint16_t bf16_store(float value) {"),
    }


KERNELS = sorted(set(re.findall(r"ComputeKernel::\s*(\w+)", pieces()["nax_route"])))


def build(directory, parts, only=None, edit=None):
    """edit: (shader file, old, new) breaks one shader."""
    sources, code = kernel_code(KERNELS, only or KERNELS)
    if edit:
        sources = with_fault(sources, *edit)
    flags = ["-fsanitize=bounds", "-fno-sanitize-recover=bounds"]  # an index outside shared memory ends the run
    return Driver(directory, "prefill_tiles16", sources, {**parts, **code}, flags)


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return build(tmp_path_factory.mktemp("shipped"), pieces())


def case(device, shape, weights=(4, 64), starts=(0, 0, 0, 0, 0), switches="", shared=65536, lanes=0, int16=1, groups=65535):
    """shape: rows, columns, K, batch, 1 if the batch shares its weights. starts: first elements of x, w, scales,
    biases and output. lanes: 0, or the largest workgroup that runs with 32 lanes. groups: most workgroups per axis."""
    names = [f"MLX_OMARCHY_{switch}" for switch in switches.split()]
    return " ".join(map(str, (f'"{device}"', shared, lanes, int16, groups, *shape, *weights, *starts, *names)))


def problems(driver, cases):
    """(cases with a wrong output, a bad write or a fault, kernel or "other route" for each case)"""
    wrong, ran = [], []
    for text, line in zip(cases, driver(cases), strict=True):
        kernel, _, *bad = line.split()
        ran.append("other route" if line == "other route" else kernel)
        if line != "other route" and bad != ["0", "0"]:
            wrong.append(f"{text}: {line}")
    return wrong, ran


BITS = (2, 3, 4, 6, 8)
GROUPS = (32, 64, 128)
STARTS = (4, 4, 1, 3, 5)
TILE_M, K64, PIPE, V1 = "QMM_PREFILL_TILE_M=64", "QMM_NAX_V2_K64=1", "QMM_NAX_V2_PIPE=1", "NAX_V2=0"


def shape_cases():
    cases = []
    for device in (M5, RDNA4):
        for bits in BITS:
            for group in GROUPS:
                # One short tile, then one row and two columns past a tile, with K of one and of three groups.
                cases += [case(device, (17, 33, group, 1, 1), (bits, group), STARTS),
                          case(device, (129, 130, 3 * group, 1, 1), (bits, group), STARTS)]
            # Whole tiles; a batch with its own weights; a batch that is packed into one tall matrix.
            cases += [case(device, (rows, 128, 64, batch, same), (bits, 64), STARTS)
                      for rows, batch, same in ((128, 1, 1), (70, 3, 0), (70, 3, 1))]
            # Fewer workgroups than tiles: each runs several.
            cases += [case(device, (300, 270, 64, 2, 0), (bits, 64), STARTS, groups=cap) for cap in (1, 2)]
    cases += [case(RDNA4, shape, STARTS[:0] or (4, 64), STARTS, int16=0) for shape in ((129, 130, 192, 1, 1), (256, 128, 64, 1, 1))]
    for switch in (TILE_M, K64, PIPE, V1):
        for shape in ((17, 33, 64, 1, 1), (129, 130, 192, 1, 1), (70, 128, 128, 3, 0), (256, 128, 96, 1, 1)):
            group = 32 if shape[2] == 96 else 64
            cases += [case(M5, shape, (4, group), STARTS, switch)]
        cases += [case(M5, (300, 270, 64, 2, 0), (4, 64), STARTS, switch, groups=1)]
    return cases + [case(M5, (129, 130, 96, 2, 0), (8, 32), STARTS, V1)]


def test_every_build_gives_the_bits_of_a_scalar_product(shipped):
    wrong, ran = problems(shipped, shape_cases())
    assert wrong == []
    assert sorted(set(ran)) == KERNELS


def offset_cases():
    """Every way that x and w can start inside a 16-byte unit, for each weight format and each switch."""
    formats = [(bits, "") for bits in BITS] + [(4, switch) for switch in (TILE_M, K64, PIPE)]
    return [case(device, (130, 40, 64, 1, 1), (bits, 64), (x, w, 1, 2, 3), switch)
            for device in (M5, RDNA4) for bits, switch in formats for x in range(4) for w in range(4)]


def test_every_start_of_x_and_w_gives_exact_outputs(shipped):
    cases = offset_cases()
    wrong, ran = problems(shipped, cases)
    assert wrong == []
    # The fast tiles read x four at a time and must still get every start that they can take.
    fast = {case for case, kernel in zip(cases, ran, strict=True) if kernel not in (FALLBACK, "other route")}
    assert {c for c in cases if c.split()[-5:-3] == ["0", "0"] or " 0 0 1 2 3" in c} <= fast


def limit_cases():
    """Shared memory at the size of each build and one byte below it, and workgroups of 128 or 256 lanes."""
    sizes = [size - less for size in (12288, 16384, 20480, 24576, 26624, 28672, 40960) for less in (0, 1)]
    return [case(device, (130, 40, 64, 1, 1), (bits, 64), STARTS, switch, shared=size, lanes=lanes)
            for device in (M5, RDNA4) for bits in BITS for switch in (("", TILE_M, K64, PIPE) if bits == 4 else ("",))
            for size in sizes for lanes in (0, 64, 128, 256)]


def test_a_device_never_gets_a_build_past_its_limits(shipped):
    cases = limit_cases()
    wrong, ran = problems(shipped, cases)
    assert wrong == []
    # The fallback build decodes 4 and 8 bits only.
    low = [f"{c}: {kernel}" for c, kernel in zip(cases, ran, strict=True) if kernel == FALLBACK and " 1 1 4 64 " not in c and " 1 1 8 64 " not in c]
    assert low == []
    assert {FALLBACK, "other route"} < set(ran)
