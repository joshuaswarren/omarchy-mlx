"""The QmmPrefillCoopmat tiles, run on the CPU against exact sums.

qmm_coopmat.comp (4 and 8 bits) and qmm_coopmat_q236.comp (2, 3 and 6 bits) are two shaders with many builds.
They promise the same bits: every output is one chain of fused multiply-adds over ascending k. The tile a Mac
gets depends on its chip, the shape and the type of the activations, bf16 or f16. Here the real routes
(primitives.cpp) and tile picker (qmm_prefill_select.h) choose the build and the grid for a named chip, and
the shipped shader runs on the CPU (shader_on_cpu/). Cases can set the route's switches as well.

Parts that list only the f16 16x16x16 matrix shape (NVIDIA, AMD) run the CMAT16 builds of qmm_coopmat.comp. They
round x and the dequantized weights to f16 once, so their bits differ from the other tiles by design.

A wrong bit, an access outside the bound array, a read of an unwritten value, and an output written twice or
never are failures. Needs Python and a C++ compiler on Linux. No MLX build, no GPU. Not covered: fused
SwiGLU, and the split of outputs over the binding limit, which has its own test.
"""

import re

import pytest

from tests.shader_on_cpu.build import (
    OMARCHY,
    Driver,
    expanded,
    kernel_code,
    needs_cpu_runner,
    shader,
    with_fault,
)
from tests.test_prefill_decode_kernel_contracts import (
    CMAKE,
    CPP,
    PRIMITIVES,
    between,
    block,
    build_flags,
    wiring,
)

pytestmark = needs_cpu_runner

SELECT = (OMARCHY / "qmm_prefill_select.h").read_text(encoding="utf-8")
ROUTE = "if (rb_enabled && out.dtype() == bfloat16 && coopmat_reachable) {"
ROUTE_F16 = "if (rb_enabled && out.dtype() == float16 &&\n        (q4_g64_transpose || coopmat_reachable)) {"
ROUTE_16 = """if (rb_enabled && out.dtype() == bfloat16 &&
        !coopmat_disabled && q4_g64_transpose &&
        x.ndim() >= 2 && x.shape(-2) > 1 &&
        omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr) {"""
SHADERS = {"tile": "qmm_coopmat", "q236": "qmm_coopmat_q236", "v4": "cast_vec"}


def pieces():
    last = block(SELECT, "inline omarchy::ComputeKernel qmm_cmat16_kernel(")
    return {
        "coopmat_gate": between(PRIMITIVES, "bool coopmat_format = q4_g64_transpose ||", ";\n")
        + between(PRIMITIVES, "constexpr uint32_t kQmmCoopmatSharedBytes =", ";\n")
        + between(PRIMITIVES, "bool coopmat_reachable =", ";\n"),
        "prefill_route": block(PRIMITIVES, ROUTE),
        "prefill_route_f16": block(PRIMITIVES, ROUTE_F16),
        "prefill_route_16x16": block(PRIMITIVES, ROUTE_16),
        "prefill_select": between(SELECT, "inline uint32_t apple_gpu_cores(", last),
        "format_kernel": between(PRIMITIVES, "enum class QmmCoopmatRoute {", "};\n")
        + block(PRIMITIVES, "omarchy::ComputeKernel qmm_coopmat_format_kernel("),
        "pack_batch_rows": block(PRIMITIVES, "inline omarchy::ComputeParams qmm_pack_batch_rows("),
        "decode_path_override": block(PRIMITIVES, "static int decode_path_override("),
        "compute_params": block((OMARCHY / "compute.h").read_text(encoding="utf-8"), "struct ComputeParams {") + ";",
        "bf16_store": block(shader("cast.comp"), "uint16_t bf16_store(float value) {"),
    }


def kernels(parts):
    """Every kernel that the routes or the picker name, and those that this file covers."""
    text = "".join(text for piece, text in parts.items() if piece.startswith("prefill_") or piece == "format_kernel")
    names = sorted(set(re.findall(r"\b(?:K|ComputeKernel)::\s*(\w+)", text)))
    targets, _ = wiring.parse_switch(CPP)
    flags = build_flags(expanded(CMAKE))
    ours = {f"shaders/{name}.comp" for name in SHADERS.values()}
    return names, [name for name in names if name in targets and flags[targets[name]][0] in ours]


def build(directory, parts, only=None):
    """parts: see pieces(), and the text of a shader of SHADERS to run in place of the shipped one."""
    names, covered = kernels(parts)
    sources, code = kernel_code(names, [name for name in covered if only is None or name in only])
    sources |= {name: parts[piece] for piece, name in SHADERS.items() if piece in parts and name in sources}
    return Driver(directory, "prefill_tiles", sources, {**{k: v for k, v in parts.items() if k not in SHADERS}, **code})


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return build(tmp_path_factory.mktemp("shipped"), pieces())


def case(chip, shape, weights=(4, 64), starts=(0, 0, 0, 0, 0), switches="", kind="bf16"):
    """shape: rows, columns, K, batch, 1 if the batch shares its weights. weights: bits, group size. starts: first
    elements of x, w, scales, biases and output. kind: the type of all but the weights."""
    names = [f"MLX_OMARCHY_QMM_{switch}" for switch in switches.split()]
    return " ".join(map(str, (chip, *shape, *weights, kind, *starts, *names)))


CHIPS = ["G13G", "G13C", "G14C", "G16S", "G17S", "other"]
STARTS = (2, 3, 1, 5, 4)


def chip_cases():
    # Rows: below a tile, one past it, a short last tile, whole tiles. Columns: whole and partial tiles.
    shapes = [(2, 32, 64, 1, 1), (17, 33, 128, 1, 1), (33, 65, 64, 2, 0), (129, 256, 64, 1, 1), (255, 512, 64, 1, 1),
              (256, 512, 64, 1, 1)]
    cases = [case(chip, shape, starts=STARTS) for chip in CHIPS for shape in shapes]
    # A batch: with shared weights it is packed into one tall matrix, with its own weights it is not.
    cases += [case("G13G", (rows, 256, 64, 3, shared), starts=STARTS) for rows in (131, 33, 9) for shared in (0, 1)]
    cases += [case(chip, (1025, 512, 64, 1, 1)) for chip in ("G13C", "G14C")]
    # K past one group and past the N1 threshold.
    cases += [case("G13G", (130, 512, 320, 1, 1)), case("G13G", (2, 32, 8192, 1, 1))]
    formats = [(4, 32), (4, 128), (8, 32), (8, 64), (8, 128)]
    return cases + [case("G13G", (*shape, 128, 1, 1), weights, STARTS) for weights in formats
                    for shape in ((9, 33), (9, 64), (40, 32), (70, 65))]


def switch_cases():
    small = ["XBF16=0", "XBF16=0 M16_LDSPAD=1", "XBF16=0 M16_CHUNK=1", "XBF16=0 M16_CHUNK=1 M16_LDSPAD=1", "NO_FULLN=1"]
    middle = ["", "CHEAP_DEQ=1", "LDSPAD=0", "CHUNK=1", "CHUNK=1 LDSPAD=0", "RASTER=2", "RASTER=4", "RASTER=8",
              "RASTER=swap", "TWON=1", "NO_RASTER=1", "COOPMAT_STEPK=32", "COOPMAT_STEPK=32 CHEAP_DEQ=1",
              "NO_RASTER=1 PERSIST=1"]
    wide = [f"COOPMAT_ROWS={rows} COOPMAT_STEPK={step}{more}" for rows in ("64", "64sg4") for step in (16, 32)
            for more in ("", " CHEAP_DEQ=1", " XBF16=1")]
    wide += [f"COOPMAT_ROWS=64sg4 COOPMAT_STEPK=64{more}" for more in ("", " SHIFT_FM=0", " XBF16=1")]
    cases = [case("G13G", (5, 64, 64, 1, 1), starts=STARTS, switches=s) for s in small]
    cases += [case("G13G", (70, 64, 64, 1, 1), starts=STARTS, switches=f"XBF16=0 {s}") for s in middle]
    cases += [case("G13G", (141, 256, 64, 1, 1), starts=STARTS, switches=s) for s in wide]
    cases += [case("G13G", (128, 256, 64, 1, 1), switches="COOPMAT_ROWS=64sg4 COOPMAT_STEPK=64")]
    cases += [case("G13G", (141, 512, 64, 1, 1), starts=STARTS, switches=s) for s in ("SHIFT_FM=0", "XBF16=1", "N1=1")]
    return cases + [case("G13G", (256, 512, 64, 1, 1), switches="N1=1")]


GROUPS = (32, 64, 128)
LOW_BITS = [(bits, group) for bits in (2, 3, 6) for group in GROUPS]


def edge_cases(formats, kind, chip="G13G"):
    # Rows and columns one short of a 32-row tile, whole, and one past it. K of one, two, three and five steps of 64.
    shapes = [(2, 1, 64, 1, 1), (31, 33, 192, 1, 1), (32, 32, 64, 1, 1), (33, 31, 128, 1, 1), (65, 64, 320, 1, 1)]
    # A batch with its own weights, one that shares them, and no input at all.
    shapes += [(33, 33, 128, 3, 0), (9, 64, 128, 3, 1), (33, 32, 0, 1, 1)]
    return [case(chip, shape, weights, STARTS, kind=kind) for weights in formats for shape in shapes
            if shape[2] % weights[1] == 0]


# What the f16 16x16x16 route picks: 128 rows with K steps of 16, 32 and 64, the 64-column tile, and the 32-row
# tile where the workgroup limit is small.
PICKS_16 = {
    "CMAT16_STEPK=16": "M128",
    "CMAT16_STEPK=32 CMAT16_TILEN=32": "M128K32",
    "CMAT16_STEPK=32 CMAT16_TILEN=64": "M128K32N64",
    "CMAT16_STEPK=64": "M128K64",
}
# Its activations must start at a multiple of 8.
STARTS_16 = (8, 3, 1, 5, 4)


def cases_16(switch, rows=128, chip="GFX1201"):
    # Rows and columns below, at and past a tile. K of no step, one step of 64, two and three.
    shapes = [(2, 1, 64, 1, 1), (rows - 1, 33, 128, 1, 1), (rows, 64, 64, 1, 1), (rows + 1, 65, 192, 1, 1)]
    shapes += [(33, 31, 128, 3, 0), (rows // 3 + 1, 32, 64, 3, 1), (33, 32, 0, 1, 1)]
    return [case(chip, shape, starts=STARTS_16, switches=f"CMAT16_MIN_M=2 {switch}") for shape in shapes]


def problems(driver, cases):
    """(cases with a wrong output, a bad write or a fault, the kernels that ran)"""
    wrong, ran = [], set()
    for text, line in zip(cases, driver(cases), strict=True):
        kernel, _, *bad = line.split()
        ran.add(kernel)
        if bad != ["0", "0"]:
            wrong.append(f"{text}: {line}")
    return wrong, ran


def traits(ran):
    """The build flags of the kernels that ran, with the shader's defaults filled in."""
    targets, _ = wiring.parse_switch(CPP)
    flags = build_flags(expanded(CMAKE))
    out = set()
    for kernel in ran:
        defines = {"TILE_ROWS": "32", "STEP_K_VAL": "16", "QBITS": "4", "QGROUP": "64", **flags[targets[kernel]][1]}
        out |= {f"{name}={value}" for name, value in defines.items()}
    return out


def test_cast_vec4_matches_the_scalar_cast_on_cpu(shipped):
    """cast_vec.comp runs on the CPU against the scalar cast: the widen is a pure bit shift, so every
    element geometry and bit pattern must give 0-ULP identical words and clean write tracking. Covers
    aligned and ragged heads (offsets of 0, 1, 4, 5 and crossed pairs), counts below 4, a ragged tail,
    a range past one workgroup, NaN, the infinities, a denormal, both zeros and the largest magnitude.
    """
    cases = [
        f"cast {lhs} {out} {n} {kind}"
        for lhs, out in ((0, 0), (4, 4), (0, 4), (4, 0), (1, 0), (0, 1), (5, 3), (1, 1))
        for n in (0, 1, 2, 3, 4, 5, 7, 8, 255, 259, 1031)
        for kind in ("rand", "specials")
    ]
    wrong, _ = problems(shipped, cases)
    assert wrong == []


def test_prefill_widen_runs_the_vec4_cast_under_its_env(shipped):
    """Under MLX_OMARCHY_CAST_V4=1 the route's bf16->f32 widen dispatches CastBF16F32V4; a ragged x
    offset and an aligned one both keep every output bit exact."""
    cases = [
        case("G14C", shape, starts=(x_start, 3, 1, 5, 4)) + " MLX_OMARCHY_CAST_V4=1"
        for x_start in (2, 4)
        for shape in ((17, 33, 128, 1, 1), (33, 65, 64, 2, 0), (129, 256, 64, 1, 1))
    ]
    wrong, _ = problems(shipped, cases)
    assert wrong == []


def test_each_chip_gets_exact_outputs_from_its_default_tiles(shipped):
    wrong, ran = problems(shipped, chip_cases())
    assert wrong == []
    # The cases still reach every tile height, both ways to end the rows, and every weight format.
    assert traits(ran) >= {
        "TILE_ROWS=16", "TILE_ROWS=32", "TILE_ROWS=64", "TILE_ROWS=128", "FULL_M=1", "SHIFT_M=1", "X_BF16=1",
        "X_F32=1", "QBITS=8", "QGROUP=32", "QGROUP=128",
    }


def test_every_switch_of_the_route_gives_the_same_exact_outputs(shipped):
    wrong, ran = problems(shipped, switch_cases())
    assert wrong == []
    assert traits(ran) >= {"RASTER_GM=2", "RASTER_GM=8", "RASTER_SWAP=1", "TWO_N=1", "CHUNK_DEQ=1", "CHEAP_DEQ=1"}


@pytest.mark.parametrize("kind", ["bf16", "f16"])
def test_2_3_and_6_bit_weights_give_exact_outputs(shipped, kind):
    wrong, ran = problems(shipped, edge_cases(LOW_BITS, kind))
    assert wrong == []
    assert ran == {f"QmmPrefillCoopmat{'F16' if kind == 'f16' else 'BF16X32'}Q{bits}" for bits in (2, 3, 6)}


def test_f16_activations_give_exact_outputs(shipped):
    formats = [(bits, group) for bits in (4, 8) for group in GROUPS]
    # The M1 takes 16-row tiles for grids this small. A chip the picker does not know takes 32 rows.
    wrong, ran = problems(shipped, edge_cases(formats, "f16") + edge_cases(formats, "f16", "other"))
    assert wrong == []
    suffixes = {"", "Q4G32", "Q4G128", "Q8G64", "Q8G32", "Q8G128"}
    assert ran == {f"QmmPrefillCoopmat{rows}F16{suffix}" for rows in ("", "M16") for suffix in suffixes}


def test_the_switches_do_not_change_the_weight_format(shipped):
    # The kernels behind these switches are 4-bit group-64 builds. Any other format must not reach one.
    switches = ["RASTER=2", "RASTER=swap", "TWON=1", "CHUNK=1", "LDSPAD=0", "NO_FULLN=1", "NO_RASTER=1", "PERSIST=1",
                "COOPMAT_ROWS=64sg4 COOPMAT_STEPK=64 XBF16=1"]
    formats = [(4, 32), (4, 128), (8, 32), (8, 64), (8, 128), (2, 64), (3, 64), (6, 64)]
    cases = [case("G13G", (70, 64, 128, 1, 1), weights, STARTS, f"XBF16=0 {switch}") for weights in formats
             for switch in switches]
    assert problems(shipped, cases)[0] == []


@pytest.mark.parametrize("switch", PICKS_16)
def test_f16_16x16_tiles_give_exact_outputs(shipped, switch):
    wrong, ran = problems(shipped, cases_16(switch))
    assert wrong == []
    assert ran == {f"QmmPrefillCoopmat16BF16{PICKS_16[switch]}"}


def test_f16_16x16_route_defaults_and_refusals(shipped):
    # By default an RDNA4 part takes the 64-column tile from 64 rows, other parts the 32-column one from 1024.
    wrong, ran = problems(shipped, [case("GFX1201", (64, 33, 64, 1, 1)), case("GFX1102", (1024, 32, 64, 1, 1))])
    assert wrong == [] and ran == {"QmmPrefillCoopmat16BF16M128K32N64", "QmmPrefillCoopmat16BF16M128K32"}
    # A device that allows no 256-lane workgroup takes the 32-row tile.
    wrong, ran = problems(shipped, cases_16("", rows=32, chip="small-GFX1201"))
    assert wrong == [] and ran == {"QmmPrefillCoopmat16BF16"}
    refused = [case("GFX1201", (63, 32, 64, 1, 1)), case("GFX1102", (1023, 32, 64, 1, 1))]
    # The shader reads x as pairs in 32-bit words. The other formats have no 16x16 build of it.
    refused += [case("GFX1201", (64, 32, 64, 1, 1), starts=(first, 0, 0, 0, 0)) for first in (1, 2, 4, 7)]
    refused += [case("GFX1201", (64, 32, 128, 1, 1), weights) for weights in [(4, 32), (4, 128), (8, 64), (3, 64)]]
    refused += [case("GFX1201", (64, 32, 64, 1, 1), kind="f16")]
    assert set(shipped(refused)) <= {"refused: no coopmat tile", "refused: the scalar tile"}


@pytest.mark.parametrize("rows", [64, 32])
def test_f16_16x16_builds_that_the_route_never_picks(tmp_path, rows):
    # The route always asks for 128 rows. These builds ship too, so they run with that one number changed.
    default = "inline constexpr uint32_t qmm_cmat16_rows_default() {\n  return %du;"
    parts = with_fault(pieces(), "prefill_select", default % 128, default % rows)
    height = {64: "M64", 32: ""}[rows]
    names = {f"QmmPrefillCoopmat16BF16{height}{step}" for step in ("", "K32", "K64")}
    driver = build(tmp_path, parts, only=names)
    wrong, ran = problems(driver, [text for step in (16, 32, 64) for text in cases_16(f"CMAT16_STEPK={step}", rows)])
    assert wrong == [] and ran == names


def test_only_whole_steps_of_64_reach_a_tile(shipped):
    # qmm_coopmat.comp runs K / 64 steps and would leave the rest out of the sum. Groups of 64 and 128 imply it.
    formats = [(bits, 32) for bits in (2, 3, 4, 6, 8)]
    cases = [case("G13G", (33, 32, k, 1, 1), weights, kind=kind) for weights in formats for k in (32, 96, 160)
             for kind in ("bf16", "f16")]
    # One row is a decode step, which has its own kernels.
    cases += [case("G13G", (1, 32, 64, 1, 1), (bits, 64)) for bits in (2, 3, 4, 6, 8)]
    assert set(shipped(cases)) == {"refused: no coopmat tile"}


BATCHES = case("G13G", (131, 256, 64, 3, 0), starts=STARTS)
FAULTS = {
    # name: (piece, old, new, a case that must fail)
    "odd_batches": (
        "tile", "uint x_slice = params.lhs_offset / 2u + b * x_batch_rows;\n#else\n  // x elements are f16 here",
        "uint x_slice = (params.lhs_offset + b * x_batch_rows) / 2u;\n#else\n  // x elements are f16 here", BATCHES),
    "shifted_tile_writes_twice": (
        "tile", "        if (row >= min_row) {\n#else\n        if (row < params.matrix_m) {\n#endif\n          output_data",
        "        if (true) {\n#else\n        if (row < params.matrix_m) {\n#endif\n          output_data",
        case("G13G", (141, 512, 64, 1, 1))),
    "row_tail_reads_past_x": (
        "tile", "a_s[idx] = grow < params.matrix_m", "a_s[idx] = true", case("G16S", (141, 256, 64, 1, 1))),
    "staged_row_tail_reads_past_x": (
        "tile", "x_words[j] = row < params.matrix_m", "x_words[j] = true", case("G13G", (33, 64, 64, 1, 1))),
    "straddling_block_reads_past_x": (
        "tile", "a_tail[idx] = grow < params.matrix_m", "a_tail[idx] = true",
        case("G13G", (141, 512, 64, 1, 1), switches="SHIFT_FM=0")),
    "column_tail": (
        "tile", "bool column_ok = column < params.matrix_n;", "bool column_ok = true;",
        case("G13G", (17, 33, 64, 1, 1))),
    "group_of_128": (
        "tile", "scale = SCALE_LOAD(scales.values[scale_row + chunk / 2u]);",
        "scale = SCALE_LOAD(scales.values[scale_row + chunk]);", case("G13G", (40, 32, 256, 1, 1), (4, 128))),
    "missing_drain_barrier": (
        "tile", "      subgroupMemoryBarrierShared();\n      subgroupBarrier();\n      uint r_base", "      uint r_base", BATCHES),
    "widened_x_keeps_its_offset": (
        "prefill_route", "        params.lhs_offset = 0;\n", "", case("G13G", (129, 256, 64, 1, 1), starts=STARTS)),
    "raster_grid_rounds_down": (
        "prefill_route", "              grid_x = n_groups * gm * ((m_groups + gm - 1u) / gm);\n              grid_y = 1u;\n              env_routed = true;\n            }\n          }",
        "              grid_x = n_groups * gm * (m_groups / gm);\n              grid_y = 1u;\n              env_routed = true;\n            }\n          }",
        case("G13G", (129, 256, 64, 1, 1))),
    "16x16_lanes_share_a_weight_word": (
        "tile", "(STEP_K * TILE_N / 256u) * (g_wpart % lanes_per_word);", "0u;", cases_16("CMAT16_STEPK=16")[2]),
    "16x16_wide_tile_leaves_rows": (
        "tile", "pass < MAT * TILE_N / WG_LANES;", "pass < 2u;", cases_16("CMAT16_STEPK=32 CMAT16_TILEN=64")[2]),
    "16x16_batch_offset": (
        "tile", "uint x_slice = (params.lhs_offset + b * x_batch_rows) / 2u;",
        "uint x_slice = params.lhs_offset / 2u + b * x_batch_rows;", cases_16("CMAT16_STEPK=64")[4]),
    "16x16_grid_rounds_down": (
        "prefill_route_16x16", "(cp.matrix_m + c16_rows - 1u) / c16_rows", "cp.matrix_m / c16_rows",
        cases_16("CMAT16_STEPK=64")[1]),
    "16x16_weights_cut_to_bf16_first": (
        "tile", "#define W_STORE(v) float16_t(v)",
        "#define W_STORE(v) float16_t(uintBitsToFloat(floatBitsToUint(v) & 0xffff0000u))",
        cases_16("CMAT16_STEPK=64")[2]),
    "f16_offset_in_words": (
        "tile", "uint x_slice = params.lhs_offset + b * x_batch_rows;",
        "uint x_slice = params.lhs_offset / 2u + b * x_batch_rows;",
        case("G13G", (33, 32, 64, 1, 1), starts=STARTS, kind="f16")),
    "2_bit_upper_half": (
        "q236", "(wpart == 0u) ? packed : (packed >> 16u)", "packed", case("G13G", (33, 32, 64, 1, 1), (2, 64))),
    "3_bit_value_across_two_words": (
        "q236", "b_off >= 2u", "b_off >= 3u", case("G13G", (33, 32, 64, 1, 1), (3, 64))),
    "6_bit_value_across_two_words": (
        "q236", "((w1 & 0xFFu) << 16u)", "((w1 & 0x7Fu) << 16u)", case("G13G", (33, 32, 64, 1, 1), (6, 64))),
    "6_bit_reads_past_w": (
        "q236", "uint w1 = column_ok ? input_w.values[wi + 1u] : 0u;",
        "uint w1 = column_ok ? input_w.values[wi + 1u] | (input_w.values[wi + 2u] & 0u) : 0u;",
        case("G13G", (33, 32, 64, 1, 1), (6, 64))),
    "low_bit_row_tail_reads_past_x": (
        "q236", "a_tail[idx] = (gr < M) ?", "a_tail[idx] = true ?", case("G13G", (33, 32, 64, 1, 1), (3, 64))),
    "low_bit_column_tail": (
        "q236", "const bool column_ok = col < N;", "const bool column_ok = true;",
        case("G13G", (32, 33, 64, 1, 1), (3, 64))),
    "low_bit_group_size": (
        "q236", "uint g_idx = k_base >> g_shift;", "uint g_idx = k_base >> 6u;",
        case("G13G", (33, 32, 128, 1, 1), (3, 32))),
    "low_bit_batch_stride": (
        "q236", "const uint s_slice = params.aux_offset + b * params.shape[2];",
        "const uint s_slice = params.aux_offset + b * params.shape[1];",
        case("G13G", (33, 32, 64, 3, 0), (3, 64))),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_is_seen(tmp_path, shipped, fault):
    piece, old, new, text = FAULTS[fault]
    good, ran = problems(shipped, [text])
    assert good == []
    shaders = {piece: shader(f"{name}.comp") for piece, name in SHADERS.items()}
    parts = with_fault({**pieces(), **shaders}, piece, old, new)
    wrong, _ = problems(build(tmp_path, parts, only=ran), [text])
    assert wrong


def test_a_tile_drops_the_rest_of_k_when_the_gate_lets_it_through(tmp_path, shipped):
    def shape(k):
        return case("G13G", (33, 32, k, 1, 1), (4, 32))

    _, ran = problems(shipped, [shape(64)])
    loose = with_fault(pieces(), "coopmat_gate", "x.shape(-1) % 64 == 0", "x.shape(-1) % 32 == 0")
    wrong, reached = problems(build(tmp_path, loose, only=ran), [shape(96)])
    assert reached == ran and wrong
