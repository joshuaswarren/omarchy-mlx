"""The bf16 QmmPrefillCoopmat tiles, run on the CPU against exact sums.

qmm_coopmat.comp is one shader with many builds. They promise the same bits: every output is one chain of
fused multiply-adds over ascending k. The tile a Mac gets depends on its chip and on the shape. Here the
real route (primitives.cpp) and tile picker (qmm_prefill_select.h) choose the build and the grid for a named
chip, and the shipped shader runs on the CPU (shader_on_cpu/). Cases can set the route's switches as well.

A wrong bit, an access outside the bound array, a read of an unwritten value, and an output written twice or
never are failures. Needs Python and a C++ compiler on Linux. No MLX build, no GPU. Not covered: fused
SwiGLU, f16 activations, 2/3/6-bit weights, and the split of outputs over the binding limit, which has its
own test.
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
# For f16 activations, or another shader.
NOT_COVERED = re.compile(r"^(M16)?F16|Q[236]$|CastBF16")


def pieces():
    allow = block(SELECT, "inline bool qmm_prefill_allow_rows64(")
    return {
        "prefill_route": block(PRIMITIVES, ROUTE),
        "prefill_select": between(SELECT, "inline uint32_t apple_gpu_cores(", allow),
        "format_kernel": between(PRIMITIVES, "enum class QmmCoopmatRoute {", "};\n")
        + block(PRIMITIVES, "omarchy::ComputeKernel qmm_coopmat_format_kernel("),
        "pack_batch_rows": block(PRIMITIVES, "inline omarchy::ComputeParams qmm_pack_batch_rows("),
        "decode_path_override": block(PRIMITIVES, "static int decode_path_override("),
        "compute_params": block((OMARCHY / "compute.h").read_text(encoding="utf-8"), "struct ComputeParams {") + ";",
        "bf16_store": block(shader("cast.comp"), "uint16_t bf16_store(float value) {"),
    }


def kernels(parts):
    """Every kernel that the route or the picker names, and those that this file covers."""
    text = parts["prefill_route"] + parts["prefill_select"] + parts["format_kernel"]
    names = sorted(set(re.findall(r"\b(?:K|ComputeKernel)::\s*(\w+)", text)))
    return names, [name for name in names if not NOT_COVERED.search(name.removeprefix("QmmPrefillCoopmat"))]


def build(directory, parts, tile=None, only=None):
    names, covered = kernels(parts)
    sources, code = kernel_code(names, [name for name in covered if only is None or name in only])
    if tile:
        sources["qmm_coopmat"] = tile
    return Driver(directory, "prefill_tiles", sources, {**parts, **code})


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return build(tmp_path_factory.mktemp("shipped"), pieces())


def case(chip, shape, weights=(4, 64), starts=(0, 0, 0, 0, 0), switches=""):
    """shape: rows, columns, K, batch, 1 if the batch shares its weights. starts: first elements of x, w, scales,
    biases and output."""
    names = [f"MLX_OMARCHY_QMM_{switch}" for switch in switches.split()]
    return " ".join(map(str, (chip, *shape, *weights, *starts, *names)))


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
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_is_seen(tmp_path, shipped, fault):
    piece, old, new, text = FAULTS[fault]
    good, ran = problems(shipped, [text])
    assert good == []
    parts = with_fault({**pieces(), "tile": shader("qmm_coopmat.comp")}, piece, old, new)
    wrong, _ = problems(build(tmp_path, parts, tile=parts.pop("tile"), only=ran), [text])
    assert wrong
