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
    # RADV without 16-bit integers takes the M5's 4-bit build. Both must give the same bits.
    cases += [case(RDNA4, shape, (4, 64), STARTS, int16=0) for shape in ((129, 130, 192, 1, 1), (256, 128, 64, 1, 1))]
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


def test_every_start_of_x_and_w_gives_exact_outputs(shipped):
    """x and w start at every place inside a 16-byte unit, for each weight format and each switch."""
    formats = [(bits, "") for bits in BITS] + [(4, switch) for switch in (TILE_M, K64, PIPE)]
    keys = [(device, bits, switch, x, w) for device in (M5, RDNA4) for bits, switch in formats
            for x in range(4) for w in range(4)]
    wrong, ran = problems(shipped, [
        case(device, (130, 40, 64, 1, 1), (bits, 64), (x, w, 1, 2, 3), switch) for device, bits, switch, x, w in keys])
    assert wrong == []
    for (_, bits, switch, x, w), kernel in zip(keys, ran, strict=True):
        # The fast tiles read x four at a time, and w one, two or four words at a time.
        if x == 0 and w % {4: 2, 8: 4}.get(bits, 1) == 0:
            assert "NaxV2" in kernel
            assert ("K64" in kernel) == (switch == K64 and w == 0)
        else:
            assert kernel == (FALLBACK if bits in (4, 8) else "other route")


def test_a_device_never_gets_a_build_past_its_limits(shipped):
    """Shared memory at the size of each build and one byte below it, and workgroups of up to 128 or 256 lanes."""
    sizes = [size - less for size in (12288, 16384, 20480, 24576, 26624, 28672, 40960) for less in (0, 1)]
    formats = [(bits, "") for bits in BITS] + [(4, switch) for switch in (TILE_M, K64, PIPE)]
    keys = [(device, bits, switch, size, lanes) for device in (M5, RDNA4) for bits, switch in formats
            for size in sizes for lanes in (0, 64, 128, 256)]
    wrong, ran = problems(shipped, [
        case(device, (130, 40, 64, 1, 1), (bits, 64), STARTS, switch, shared=size, lanes=lanes)
        for device, bits, switch, size, lanes in keys])
    assert wrong == []
    assert {FALLBACK, "other route"} < set(ran)
    # The fallback decodes 4 and 8 bits only.
    assert {bits for (_, bits, *_), kernel in zip(keys, ran, strict=True) if kernel == FALLBACK} == {4, 8}


V2, RADV, PIPED, OLD = (f"qmm_prefill_coopmat16_nax_{name}" for name in ("v2_bf16", "v2_radv", "v2_pipe_bf16", "bf16"))
Q4, Q3 = "QmmPrefillQ4Coopmat16NaxV2M128K32BF16", "QmmPrefillQ3Coopmat16NaxV2M128K32BF16"
RADV_Q4, PIPE_Q4 = "QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16", "QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16"
K64_Q4 = "QmmPrefillQ4Coopmat16NaxV2M128K64BF16"
RAGGED, WHOLE, OWN = (129, 130, 192, 1, 1), (256, 128, 128, 1, 1), (140, 128, 64, 2, 0)
FAULTS = {
    # name: (host code or shader, old, new, kernels to build, a case that must fail)
    "k64_weight_start": ("nax_route", "(k % 64 == 0) && (params.rhs_offset & 3u) == 0u &&", "(k % 64 == 0) &&",
                         [K64_Q4], case(M5, RAGGED, starts=(0, 2, 0, 0, 0), switches=K64)),
    "x_start": ("nax_route", "const bool v2_align_ok = (params.lhs_offset & 3u) == 0u &&", "const bool v2_align_ok =",
                [Q4, FALLBACK], case(M5, RAGGED, starts=(2, 0, 0, 0, 0))),
    "low_bits_in_the_fallback": ("nax_gate", "((bits_ == 2 || bits_ == 3 || bits_ == 6) && nax_v2_pre_ok)",
                                 "(bits_ == 2 || bits_ == 3 || bits_ == 6)", [Q3, FALLBACK],
                                 case(M5, RAGGED, (3, 64), switches=V1)),
    "shared_memory_bound": ("nax_route", "kQmmV2SharedBytes = 26624u", "kQmmV2SharedBytes = 20480u", [Q4, FALLBACK],
                            case(M5, RAGGED, shared=20480)),
    "grid_rounds_down": ("nax_route", "(cp.matrix_n + qmm_tile_n - 1u) / qmm_tile_n", "cp.matrix_n / qmm_tile_n",
                         [Q4], case(M5, (129, 100, 64, 1, 1))),
    "column_tail": (V2, "if (r < tile_rows && (out_col_base + c) < N) {", "if (r < tile_rows) {", [Q4], case(M5, RAGGED)),
    "rows_of_batch_0": (V2, "(params.lhs_offset + bz * M * K) >> 2u", "params.lhs_offset >> 2u", [Q4], case(M5, OWN)),
    "every_group_runs_every_batch": (V2, "bz += gl_NumWorkGroups.z", "bz += 1u", [Q4], case(M5, OWN)),
    "3_bit_words": (V2, "uint wb3 = w_row_base + (k0 >> 5u) * 3u;", "uint wb3 = w_row_base + (k0 >> 5u) * 2u;", [Q3],
                    case(M5, RAGGED, (3, 64))),
    "no_barrier_after_staging": (V2, "          barrier();\n\n          if (sg_row_base < tile_rows) {",
                                 "          if (sg_row_base < tile_rows) {", [Q4], case(M5, RAGGED)),
    "radv_second_step": (RADV, "input_w.values[w_idx0 + 2u]", "input_w.values[w_idx0 + 1u]", [RADV_Q4], case(RDNA4, WHOLE)),
    "radv_packs_one_value_twice": (RADV, "unpackUint2x16(floatBitsToUint(b)).y", "unpackUint2x16(floatBitsToUint(a)).y",
                                   [RADV_Q4], case(RDNA4, RAGGED)),
    "pipe_reads_the_buffer_it_fills": (PIPED, "uint cur = s & 1u;", "uint cur = 0u;", [PIPE_Q4],
                                       case(M5, RAGGED, switches=PIPE)),
    "old_tile_columns": (OLD, "uint n_tiles = (N + TN - 1u) / TN;", "uint n_tiles = N / TN;", [FALLBACK],
                         case(M5, RAGGED, switches=V1)),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_is_seen(tmp_path, shipped, fault):
    where, old, new, kernels, text = FAULTS[fault]
    good, _ = problems(shipped, [text])
    assert good == []
    parts = pieces()
    if where in parts:
        driver = build(tmp_path, with_fault(parts, where, old, new), kernels)
    else:
        driver = build(tmp_path, parts, kernels, (where, old, new))
    [line] = driver([text])
    assert "no CPU build" not in line
    wrong, _ = problems(driver, [text])
    assert wrong
