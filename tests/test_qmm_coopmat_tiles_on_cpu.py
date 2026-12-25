"""The bf16 cooperative-matrix prefill matmul, from the host's kernel choice to the output bits, on the CPU.

CI has no 32-lane device with the fp32 8x8x8 matrix shape, so it cannot run these kernels. Here the route
code cut out of primitives.cpp picks the kernel, the push constant and the grid, and the build of
qmm_coopmat.comp behind that kernel runs on the CPU (shader_on_cpu/), over:

- row counts on both sides of every tile edge, and columns that end inside a tile;
- outputs split by rows, with short and ragged last pieces;
- batches that share their weights and batches that do not;
- arrays that start at any element, with other numbers on both sides;
- a grid cut off at the workgroup count limit, which the shader's own loops have to finish.

Every output is compared bit for bit with a scalar matmul. An access outside a bound array or outside
workgroup memory, and an output written twice or never, are failures too.

Not covered: the checks that lead into the route, the copy that widens bf16 activations to f32, the 2, 3
and 6-bit formats (another shader), the 16x16 matrix builds (another route), and the fused SwiGLU builds.
Needs Python and a C++ compiler on Linux. No MLX build, no GPU.
"""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import pytest

from tests.shader_on_cpu.build import CPU, OMARCHY, ROOT, as_cxx, needs_cpu_runner
from tests.test_prefill_decode_kernel_contracts import (
    CMAKE,
    CPP,
    PRIMITIVES,
    between,
    block,
    build_flags,
    edit,
    wiring,
)

pytestmark = needs_cpu_runner

COMPUTE_H = (OMARCHY / "compute.h").read_text(encoding="utf-8")
SELECT_H = (OMARCHY / "qmm_prefill_select.h").read_text(encoding="utf-8")
SHADER = (OMARCHY / "shaders/qmm_coopmat.comp").read_text(encoding="utf-8")
KERNEL_TARGETS = wiring.parse_switch(CPP)[0]
# Several builds share their flags through set(_QDQ_BASE ...) and set(_QDQ_N1 ...).
SHARED_FLAGS = dict(re.findall(r"^set\((_QDQ_\w+) ([^)]*)\)", CMAKE, re.MULTILINE))
FLAGS = build_flags(re.sub(r"\$\{(_QDQ_\w+)\}", lambda name: SHARED_FLAGS[name[1]], CMAKE))

M1, M1_MAX, M2_MAX = "Apple M1 (G13G B1)", "Apple M1 Max (G13C C0)", "Apple M2 Max (G14C B1)"
M4_PRO, M5_PRO = "Apple M4 Pro (G16S B1)", "Apple M5 Pro (G17S)"
# The occupancy floor asks for thousands of columns before it gives up small tiles. Without a core count
# the row count alone picks the tile, so small shapes reach every build.
ANY_WIDTH = "MLX_OMARCHY_GPU_CORES=0"


class Case(NamedTuple):
    device: str
    m: int
    n: int = 32
    k: int = 64
    bits: int = 4
    group: int = 64
    batch: int = 1
    own: int = 0  # 1: each matrix of the batch has its own weights
    fit: int = 0  # output rows that fit one binding, 0 for all
    limit: int = 65535  # workgroups along one axis
    starts: tuple = (0, 0, 0, 0, 0)  # first element of x, w, scales, biases, output
    env: str = ANY_WIDTH


EDGES = (2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256, 257, 383, 384)
VIEWS = (6, 5, 3, 7, 24)  # the output starts on a 16-byte boundary, or it could not be split
CASES = [
    *(Case(device, m) for device in (M1, M1_MAX, M4_PRO, M5_PRO) for m in EDGES),
    *(Case(device, m) for device in (M1_MAX, M2_MAX) for m in (1024, 1025)),  # their first 128-row tiles
    # The M2 Max read-ahead tiles: 64 and 128 rows, whole and shifted back, over one to three 64-wide steps.
    # They start at 128 rows, so three packed matrices of 70 rows take one and a single matrix does not.
    *(Case(M2_MAX, m, k=k, starts=VIEWS) for m in (127, 128, 129, 191) for k in (64, 128, 192)),
    *(Case(M2_MAX, m, 64, 128, starts=VIEWS) for m in (1024, 1151)),
    *(Case(M2_MAX, m, k=128, batch=3, own=own, starts=VIEWS) for m in (70, 130) for own in (0, 1)),
    # Split outputs, ragged pieces among them. The last piece of 300 rows after 260 is shorter than the
    # tile that was picked for the whole call.
    *(Case(device, m, fit=fit, starts=VIEWS)
      for device in (M1, M1_MAX, M2_MAX, M4_PRO, M5_PRO) for m, fit in ((300, 100), (390, 128), (420, 200), (300, 260))),
    # Batches: packed into one matrix, packed and then split, and with their own weights.
    *(Case(device, m, batch=3, own=own, fit=fit, starts=VIEWS)
      for device in (M1_MAX, M4_PRO, M5_PRO) for m in (20, 70, 130) for own, fit in ((0, 0), (0, 150), (1, 0))),
    # More than one column tile and one 64-wide chunk, columns that end inside a tile, and few workgroups.
    *(Case(device, m, n, 128, limit=limit, starts=VIEWS)
      for device in (M1, M1_MAX, M5_PRO) for m in (40, 300) for n in (64, 72) for limit in (65535, 3)),
    # The builds without the row raster. M1 and M1 Max take them from K = 8192 on their own.
    *(Case(M1, m, n, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_N1=1") for m in (256, 257, 300) for n in (32, 64)),
    # The read-ahead twins are the default on G13C (every tile) and G13G (all but the 64-row tile). With the
    # twins off, the plain whole and shifted tiles stay covered: SG8 on G13G, SG4 on G13C, and the N1 pair.
    *(Case(M1, m, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_LOAD_AHEAD=0") for m in (129, 256, 257)),
    *(Case(M1_MAX, m, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_LOAD_AHEAD=0") for m in (128, 191, 256, 257)),
    *(Case(M1, m, n, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_N1=1,MLX_OMARCHY_QMM_LOAD_AHEAD=0")
      for m in (256, 257) for n in (32, 64)),
    # The shift-back tile off: a ragged last tile goes through the staged copy instead.
    *(Case(M1_MAX, m, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_SHIFT_FM=0") for m in (129, 191, 257, 261)),
    # A whole number of tiles, split into pieces that are not; and short calls that end inside a column tile.
    *(Case(device, 384, fit=fit, starts=VIEWS) for device in (M1, M1_MAX) for fit in (64, 100, 128)),
    *(Case(device, m, n) for device in (M1, M5_PRO) for m in (9, 16, 33) for n in (8, 40)),
    # The other formats, wide enough for whole column tiles and not.
    *(Case(M1_MAX, m, n, 128, bits, group, starts=VIEWS, fit=fit)
      for bits, group in ((4, 32), (4, 128), (8, 32), (8, 64), (8, 128))
      for m, fit in ((9, 0), (33, 0), (100, 41)) for n in (32, 40)),
]


def sources(primitives=PRIMITIVES, select=SELECT_H):
    """What coopmat_route.cpp is built from."""
    kernels = block(COMPUTE_H, "enum class ComputeKernel : uint16_t {") + ";"
    route = block(primitives, "    if (rb_enabled && out.dtype() == bfloat16 && coopmat_reachable) {")
    # The widened copy of x starts at element 0. The copy itself is not part of this test.
    cast = block(route, "      if (!xbf16_staged) {\n        // Direct-global-load A:")
    assert "params.lhs_offset = 0;" in cast
    return {
        "compute_kernel": kernels,
        "kernel_names": "\n".join(
            f'case ComputeKernel::{k}: return "{k}";' for k in re.findall(r"^\s+(QmmPrefill\w+),", kernels, re.MULTILINE)
        ),
        "compute_params": block(COMPUTE_H, "struct ComputeParams {") + ";",
        "tile_select": edit(select, '#include "mlx/backend/omarchy/device.h"\n', ""),
        "split": between(primitives, "inline omarchy::ComputeParams qmm_pack_batch_rows(", "template <typename Fire>")
        + block(primitives, "\nvoid dispatch_qmm_out_rows("),
        "format_kernels": "\n".join(
            (
                block(primitives, "static int decode_path_override(const char* name) {"),
                block(primitives, "enum class QmmCoopmatRoute {") + ";",
                block(primitives, "omarchy::ComputeKernel qmm_coopmat_format_kernel("),
            )
        ),
        "route": route.replace(cast, "      if (!xbf16_staged) {\n        params.lhs_offset = 0;\n      }"),
    }


def compile_cxx(directory, source, includes, *flags):
    directory.mkdir(parents=True)
    for name, text in includes.items():
        (directory / f"{name}.inc").write_text(text, encoding="utf-8")
    built = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-ffp-contract=off", "-fsanitize=bounds", "-fno-sanitize-recover=bounds", *flags,
         "-I", directory, "-I", CPU, "-I", ROOT / "overlay", CPU / source, "-o", directory / "program"],
        capture_output=True, text=True, check=False,
    )
    assert built.returncode == 0, built.stderr[:4000]
    return directory / "program"


def run(program, lines):
    return subprocess.run(
        [program], input="\n".join(lines) + "\n", capture_output=True, text=True, check=False, timeout=900
    )


def shader_cxx(text, defines):
    """One build of the shader as C++: its own preprocessor first, then the shared translation."""
    text = re.sub(r"^#(version|extension)[^\n]*$", "", text, flags=re.MULTILINE)
    plain = subprocess.run(
        ["c++", "-E", "-P", "-undef", "-x", "c++", *defines, "-"], input=text, capture_output=True, text=True, check=True
    ).stdout
    lanes = re.search(r"layout\(local_size_x = (\d+)\) in;", plain)[1]
    code = as_cxx(plain)
    return code, lanes


class Dispatch(NamedTuple):
    kernel: str
    x: str
    offset: int
    bytes: int
    grid: tuple
    push: list


class Route:
    """The dispatches the host makes for each case."""

    def __init__(self, directory, **pieces):
        self.program = compile_cxx(directory, "coopmat_route.cpp", sources(**pieces))

    def __call__(self, cases):
        ran = run(self.program, [
            f"{c.bits} {c.group} {c.batch} {c.own} {c.m} {c.n} {c.k} {c.fit} {c.limit} "
            f"{' '.join(map(str, c.starts))} {c.env or '-'} {c.device}"
            for c in cases
        ])
        lines = ran.stdout.splitlines()
        assert ran.returncode == 0 and len(lines) == len(cases), ran.stderr
        return [
            [
                Dispatch(kernel, x, int(offset), int(size), tuple(map(int, grid)), push)
                for kernel, x, offset, size, *grid, push in (d.split(" ", 6) for d in line.split(";") if d)
            ]
            for line in lines
        ]


class Tiles:
    """The builds of the shader, each compiled when a kernel first needs it."""

    def __init__(self, directory, shader=SHADER):
        self.directory, self.shader, self.programs = directory, shader, {}

    def build(self, kernel):
        target = KERNEL_TARGETS[kernel]
        source, defines = FLAGS[target]
        assert source == "shaders/qmm_coopmat.comp", f"{kernel} runs {source}"
        defines = [f"-D{name}={value}" for name, value in defines.items()]
        code, lanes = shader_cxx(self.shader, defines)
        return compile_cxx(self.directory / target, "coopmat_tile.cpp", {"shader": code}, *defines, f"-DCPU_LANES={lanes}")

    def __call__(self, work):
        """work: kernel -> lines for coopmat_tile.cpp. Returns kernel -> one result for each line."""

        def one(item):
            kernel, lines = item
            if kernel not in self.programs:
                self.programs[kernel] = self.build(kernel)
            ran = run(self.programs[kernel], lines)
            results = ran.stdout.splitlines()
            if ran.returncode != 0:  # the sanitizer stops at the first access outside workgroup memory
                results += [ran.stderr.split("runtime error: ")[-1].splitlines()[0]] + ["not run"] * len(lines)
            return kernel, results[: len(lines)]

        with ThreadPoolExecutor() as pool:
            return dict(pool.map(one, work.items()))


def problems(route, tiles, cases):
    """What goes wrong, as (case, kernel, message), and the kernels that ran."""
    found, work, owners = [], {}, {}
    for case, dispatches in zip(cases, route(cases), strict=True):
        note = partial(lambda case, kernel, what: found.append((case, kernel, what)), case)
        rows, row_bytes, start = case.batch * case.m, case.n * 2, case.starts[4] * 2
        next_row = 0
        for d in dispatches:
            words = list(map(int, d.push.split()))
            m, output_offset = words[11], words[8]
            row, rest = divmod(d.offset + output_offset * 2 - start, row_bytes)
            pieces_rows = m * words[18]
            if (row, rest) != (next_row, 0):
                note(d.kernel, f"the piece starts at row {row} + {rest} bytes, not at row {next_row}")
            next_row = row + pieces_rows
            if d.bytes < output_offset * 2 + pieces_rows * row_bytes:
                note(d.kernel, "the binding is shorter than the piece")
            if len(dispatches) > 1 and d.bytes > case.fit * row_bytes:
                note(d.kernel, "the binding is over the limit")
            if d.x != ("x_f32" if "X_F32" in FLAGS[KERNEL_TARGETS[d.kernel]][1] else "x_bf16"):
                note(d.kernel, f"{d.x} is bound")
            x_start = 0 if d.x == "x_f32" else case.starts[0]
            line = (case.bits, case.group, case.batch, case.own, case.m, case.n, case.k, x_start, *case.starts[1:4], row,
                    *d.grid, d.push)
            work.setdefault(d.kernel, []).append(" ".join(map(str, line)))
            owners.setdefault(d.kernel, []).append(case)
        if next_row != rows:
            note("route", f"{next_row} of {rows} rows dispatched")
    for kernel, results in tiles(work).items():
        found += [(c, kernel, r) for c, r in zip(owners[kernel], results, strict=True) if r != "ok"]
    return found, set(work)


@pytest.fixture(scope="module")
def route(tmp_path_factory):
    return Route(tmp_path_factory.mktemp("route") / "shipped")


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    return Tiles(tmp_path_factory.mktemp("tiles"))


# The kernels the cases reach, without the QmmPrefillCoopmat prefix. If the host stops picking one, the
# cases no longer test it: change the cases, or drop the kernel here.
REACHED = {
    # 64 and 128 rows, 4-bit group 64: staged last tile, whole tiles only, last tile shifted back
    "M64BF16X32FullNLdsPadK32", "SG4BF16X32FullNLdsPadK32",
    *(f"SG4BF16X32FullNLdsPadK64{tail}" for tail in ("", "FullM", "ShiftM")),
    *(f"SG8BF16X32FullNLdsPadK64{tail}" for tail in ("", "FullM", "ShiftM")),
    # the same whole and shifted tiles, reading the activation one block ahead: the default on G13C (every
    # tile) and G13G (all but the 64-row tile, receipts/2026-12-23-g14c-qmm-load-ahead,
    # 2026-12-24-g13-qmm-load-ahead). The plain tiles above stay reachable with MLX_OMARCHY_QMM_LOAD_AHEAD=0.
    *(f"SG{size}BF16X32FullNLdsPadK64{tail}Ahead" for size in (4, 8) for tail in ("FullM", "ShiftM")),
    # the N1 raster-off pair: read ahead on G13G by default, plain with the twins off
    *(f"SG8BF16X32FullNLdsPadK64{tail}" for tail in ("FullMN1", "ShiftMN1")),
    *(f"SG8BF16X32FullNLdsPadK64{tail}Ahead" for tail in ("FullMN1", "ShiftMN1")),
    # 16 and 32 rows, bf16 activations read in place
    *(f"{rows}BF16Xbf16FullN{fmt}" for rows in ("", "M16") for fmt in ("", "Q4G32", "Q8G32", "Q8G64", "Q8G128")),
    *(f"{rows}BF16Xbf16{fmt}" for rows in ("", "M16") for fmt in ("Q8G32", "Q8G64", "Q8G128")),
    # 16 and 32 rows, activations widened first
    *(f"{rows}BF16X32{fmt}" for rows in ("", "M16") for fmt in ("", "Q4G32", "Q4G128")),
    "BF16X32FullNLdsPadQ4G128", "M16BF16X32FullNQ4G128",
}


def test_every_output_has_the_bits_of_a_scalar_matmul(route, tiles):
    found, kernels = problems(route, tiles, CASES)
    assert found == []
    assert {k.removeprefix("QmmPrefillCoopmat") for k in kernels} == REACHED


OUTSIDE_X, WRONG, TWICE = "input_x.values read outside its array", "outputs wrong", "outputs not written once"
# What to break (a piece of the host code or the shader), how, on which case, and what must be reported.
FAULTS = {
    "split_piece_offset_in_elements": (
        "primitives", "cp.lhs_offset *= 2u;", "", Case(M1_MAX, 300, fit=100), WRONG),
    "whole_tiles_decided_for_the_whole_call": (
        "primitives", "(cp.matrix_m % coopmat_rows) == 0u", "(params.matrix_m % coopmat_rows) == 0u",
        Case(M1, 384, fit=100), OUTSIDE_X),
    "first_piece_bound_past_the_limit": (
        "primitives", "        c.binding_range,\n", "        c.binding_range + (r0 == 0u ? 4u : 0u),\n",
        Case(M1, 300, fit=100), "the binding is over the limit"),
    "short_piece_shifted_back": (
        "select", "matrix_m >= rows && (matrix_m % rows)", "(matrix_m % rows)",
        Case(M1_MAX, 300, fit=260), "output_data.values write outside its array"),
    "formats_swapped": (
        "primitives", "(group_size == 128 ? q4g128 : q4g32)", "(group_size == 128 ? q4g32 : q4g128)",
        Case(M1_MAX, 33, 40, 128, group=128), WRONG),
    "ragged_tile_taken_for_whole": (
        "shader", "row_base + TILE_M > params.matrix_m;", "row_base + TILE_M > params.matrix_m + MAT;",
        Case(M1_MAX, 122, k=128, group=128), OUTSIDE_X),
    "staged_tail_past_the_last_row": (
        "shader", "a_tail[idx] = grow < params.matrix_m", "a_tail[idx] = true",
        Case(M1_MAX, 261, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_SHIFT_FM=0"), OUTSIDE_X),
    "staged_x_past_the_last_row": (
        "shader", "x_words[j] = row < params.matrix_m", "x_words[j] = true", Case(M5_PRO, 33), OUTSIDE_X),
    "shifted_tile_writes_all_its_rows": (
        "shader", "if (row >= min_row) {", "if (row >= row_base) {", Case(M1_MAX, 300), TWICE),
    "partial_columns_taken_for_whole": (
        "shader", "bool column_ok = column < params.matrix_n;", "bool column_ok = true;",
        Case(M1_MAX, 33, 40), "output_data.values write outside its array"),
    "batch_stride_halved": (
        "shader", "params.lhs_offset / 2u + b * x_batch_rows;", "(params.lhs_offset + b * x_batch_rows) / 2u;",
        Case(M1_MAX, 130, batch=3, own=1), WRONG),
    "grid_limit_forgotten": (
        "shader", "g += gl_NumWorkGroups.x * gl_NumWorkGroups.y", "g = total",
        Case(M1_MAX, 300, 64, limit=3), TWICE),
    "drain_without_a_barrier": (
        "shader", "      subgroupMemoryBarrierShared();\n      subgroupBarrier();\n      uint r_base", "      uint r_base",
        Case(M1_MAX, 256), WRONG),
    "same_k_block_every_step": (
        # the plain build: G13C reads ahead by default, and the ahead read has its own fault below
        "shader", "x_row_ptr[rb] + k_base + ks * MAT", "x_row_ptr[rb] + k_base",
        Case(M1_MAX, 256, env=f"{ANY_WIDTH},MLX_OMARCHY_QMM_LOAD_AHEAD=0"), WRONG),
    "read_ahead_repeats_a_row_block": (
        "shader", "A_PAIR(a_ptr + (rb + 1u) * a_block", "A_PAIR(a_ptr + rb * a_block", Case(M2_MAX, 128), WRONG),
    "read_ahead_repeats_a_k_block": (
        "shader", "A_PAIR(a_ptr + k_base + (ks + 1u) * MAT)", "A_PAIR(a_ptr + k_base + ks * MAT)",
        Case(M2_MAX, 128), WRONG),
    "read_ahead_forgets_the_lane_column": (
        "shader", "(cell / MAT) * params.matrix_k + cell % MAT;", "(cell / MAT) * params.matrix_k;",
        Case(M2_MAX, 191), WRONG),
    "read_ahead_layout_check_fails": (  # a failed check has to spoil the output, not pass unseen
        "shader", "a_pairs = cells.length() == 2 &&", "a_pairs = cells.length() == 1 &&", Case(M2_MAX, 1025), WRONG),
    "weight_tile_without_its_padding": (
        "shader", "shared W_T w_s[QMM_W_ROWS * QMM_W_STRIDE];", "shared W_T w_s[QMM_W_ROWS * TILE_N];",
        Case(M1_MAX, 256), "out of bounds for type"),
}


@pytest.fixture(scope="module")
def reports(tmp_path_factory, route):
    """What each planted fault makes the test report. Built side by side, a compile each."""
    root = tmp_path_factory.mktemp("faults")

    def one(item):
        name, (where, old, new, case, _) = item
        texts = {"primitives": PRIMITIVES, "select": SELECT_H, "shader": SHADER}
        broken = edit(texts[where], old, new)
        if where == "shader":
            return name, problems(route, Tiles(root / name, broken), [case])[0]
        return name, problems(Route(root / name / "route", **{where: broken}), Tiles(root / name), [case])[0]

    with ThreadPoolExecutor() as pool:
        return dict(pool.map(one, FAULTS.items()))


@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_is_reported(reports, name):
    assert any(FAULTS[name][-1] in what for _, _, what in reports[name]), reports[name]


def test_the_planted_faults_are_the_only_problem(route, tiles):
    assert problems(route, tiles, [case for _, _, _, case, _ in FAULTS.values()])[0] == []
