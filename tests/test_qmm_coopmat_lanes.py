"""The 4-bit prefill tiles return the right bits, stay in bounds and have no shared-memory race.

Runs the real shaders on the CPU (qmm_coopmat_lanes.cpp), with the flags in CMakeLists.txt. No GPU, no MLX.
M1 and M2: the load-ahead tiles of qmm_coopmat.comp, against the shipped tiles. M5 and RDNA4: the f16 builds of
their 16x16x16 shaders. Each output is also checked against the dot product itself.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OMARCHY = ROOT / "overlay/mlx/backend/omarchy"
CMAKE = (OMARCHY / "CMakeLists.txt").read_text(encoding="utf-8")
HARNESS = Path(__file__).with_name("qmm_coopmat_lanes.cpp")
OUT_OF_RANGE, RACE, OUTPUT_ONCE, WRONG_VALUE = 3, 5, 7, 8

# Tile: its shapes (M, N, K, batch). A ragged M shifts the last tile back over the one before it; one row over and
# one row short of whole tiles are its two ends. K = 64 is a single chunk; K = 0 has no input and a zero output.
# The host never sends the fused SwiGLU tiles K = 0 or a batch (sg8_swiglu_enabled, dispatch_sg8_swiglu).
TILES = {
    "sg8_x32_fn_g4_pad_k64_fm": [(128, 64, 256, 1), (256, 32, 64, 2), (128, 32, 0, 1)],
    "sg8_x32_fn_g4_pad_k64_fms": [(129, 64, 256, 1), (300, 32, 128, 2), (255, 32, 64, 1), (129, 32, 0, 1)],
    "sg4_x32_fn_g4_pad_k64_fm": [(64, 64, 256, 1), (128, 32, 64, 2), (64, 32, 0, 1)],
    "sg4_x32_fn_g4_pad_k64_fms": [(65, 64, 256, 1), (150, 32, 128, 2), (127, 32, 64, 1), (65, 32, 0, 1)],
    "sg8_x32_fn_g4_pad_k64_fm_n1": [(128, 64, 256, 1), (256, 32, 64, 2), (128, 32, 0, 1)],
    "sg8_x32_fn_g4_pad_k64_fms_n1": [(129, 64, 256, 1), (300, 32, 128, 2), (255, 32, 64, 1), (129, 32, 0, 1)],
    "sg8_x32_fn_g4_pad_k64_swiglu": [(128, 64, 256, 1), (256, 32, 64, 1)],
    "sg8_x32_fn_g4_pad_k64_swiglu_fms": [(129, 64, 256, 1), (300, 32, 128, 1), (255, 32, 64, 1)],
}
EARLY = ("sg8_x32_fn_g4_pad_k64_fm", "sg8_x32_fn_g4_pad_k64_fms")
LOAD_AHEAD = [tile + "_ahead" for tile in TILES] + [tile + "_early" for tile in EARLY]
# The f16 builds of the M5 shader (Q2, Q3, Q4, Q6, Q8) and of the RDNA4 one (Q4, _radv). The bf16 builds of each
# address memory with the same lines, but how a value becomes bf16 is the driver's choice.
NAX_V2 = re.findall(r"omarchy_shader\((qmm_prefill_q\d_coopmat16_nax_v2_\w+_f16) ", CMAKE)
M5, RDNA4 = "qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16", "qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16"
# (M, N, K, batch, group size): whole tiles; ragged M and N with K % 64 = 32; one over a whole tile; wide groups.
NAX_V2_SHAPES = [(128, 128, 128, 1, 64), (37, 40, 96, 2, 32), (129, 129, 64, 1, 64), (128, 128, 128, 1, 128)]

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("g++") is None, reason="needs Linux (ucontext fibers) and g++")


def flags(name):
    """The shader file and the build flags of one kernel."""
    if name in NAX_V2:
        words = re.search(rf"omarchy_shader\({name} ([^)]*)\)", CMAKE)[1]
    else:
        base, own = re.search(rf"omarchy_shader\(qmm_coopmat_{name} \$\{{(\w+)\}}([^)]*)\)", CMAKE).groups()
        words = re.search(rf"set\({base} ([^)]*)\)", CMAKE)[1] + " " + own
    shader, *defines = words.split()
    return shader, defines


def as_cpp(text):
    def buffer(m):
        kind = {"readonly": "Buffer", "writeonly": "Output"}[m[1]]
        return f"static {kind}<{m[2]}> {m[3]};" + "\n" * m[0].count("\n")

    text = re.sub(r"^#(version|extension).*$", "", text, flags=re.M)
    text = re.sub(r"^layout\(local_size_x = \d+\) in;$", "", text, flags=re.M)
    text = re.sub(r"layout\(set[^)]*\) (\w+) buffer \w+ \{\s*(\w+) values\[\];\s*\} (\w+);", buffer, text)
    text = re.sub(r"^shared (\w+) (\w+)\[(.*)\];$", r'static Shared<\1, \3> \2{"\2"};', text, flags=re.M)
    text = re.sub(r"layout\(push_constant\) uniform Params", "static struct Params", text)
    # GLSL globals are per lane.
    names = re.findall(r"^uint (g_\w+);$", text, flags=re.M)
    assert len(names) in (0, 7)
    text = re.sub(r"^uint g_\w+;$", "", text, flags=re.M)
    # Barriers and compiler errors are reported by their line in the shader.
    return "".join(f"#define {n} (lanes[current].{n})\n" for n in names) + "#line 1\n" + text


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    built = {}

    def build(name, old="", new=""):
        """Compile one kernel, with one edit to its shader if given."""
        if (name, old, new) not in built:
            shader, defines = flags(name)
            text = (OMARCHY / shader).read_text(encoding="utf-8")
            assert not old or text.count(old) == 1
            out = tmp_path_factory.mktemp(name)
            (out / "tile.inc").write_text(as_cpp(text.replace(old, new) if old else text), encoding="utf-8")
            subprocess.run(
                ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-w", *defines, f"-I{out}", str(HARNESS),
                 "-o", str(out / "lanes")], check=True)
            built[name, old, new] = out / "lanes"
        return built[name, old, new]

    return build


def run(binary, m, n, k, batch, group_size=64, max_groups=65535, skipped_line=0, column_pairs=0):
    args = (m, n, k, batch, group_size, max_groups, skipped_line, column_pairs)
    return subprocess.run([str(binary), *map(str, args)], capture_output=True, check=False)


def test_every_load_ahead_build_is_covered():
    built = re.findall(r"omarchy_shader\(qmm_coopmat_(\w+_(?:ahead|early)) ", CMAKE)
    assert sorted(built) == sorted(LOAD_AHEAD)


@pytest.mark.parametrize("arm", LOAD_AHEAD)
def test_load_ahead_tiles_match_the_shipped_tile(build, arm):
    tile = arm.rsplit("_", 1)[0]
    for shape in TILES[tile]:
        want, got = run(build(tile), *shape), run(build(arm), *shape)
        assert want.returncode == 0, want.stdout[:200]
        assert any(want.stdout) == (shape[2] > 0)
        assert got.returncode == 0, got.stdout[:200]
        assert got.stdout == want.stdout
        # Past 65535 workgroups the host caps the dispatch, and each one runs several tiles. Here one runs them all.
        capped = run(build(arm), *shape, max_groups=1)
        assert capped.returncode == 0, capped.stdout[:200]
        assert capped.stdout == want.stdout


@pytest.mark.parametrize("arm", NAX_V2)
def test_m5_and_rdna4_tiles_return_the_dot_product(build, arm):
    for shape in NAX_V2_SHAPES:
        for max_groups in (65535, 1):
            got = run(build(arm), *shape, max_groups=max_groups)
            assert got.returncode == 0, got.stdout[:200]
            assert any(got.stdout)


@pytest.mark.parametrize("arm", LOAD_AHEAD)
def test_every_barrier_is_needed(build, arm):
    shape = (TILES[arm.rsplit("_", 1)[0]][0][0], 64, 128, 1)  # two tiles, run by one workgroup
    lines = [int(site.split(b":")[0]) for site in run(build(arm), *shape, max_groups=1).stderr.split()]
    # Layout check: 2. Each chunk: 2. Drain: 2 in the subgroup and 1 at the end, between the two tiles.
    assert len(lines) == 7
    codes = [run(build(arm), *shape, max_groups=1, skipped_line=line).returncode for line in lines]
    assert codes == [RACE] * 7


@pytest.mark.parametrize("arm", LOAD_AHEAD)
def test_another_lane_layout_gives_nan(build, arm):
    tile = arm.rsplit("_", 1)[0]
    shape = TILES[tile][0]
    assert run(build(tile), *shape, column_pairs=1).stdout == run(build(tile), *shape).stdout
    got = run(build(arm), *shape, column_pairs=1)
    assert got.returncode == 0, got.stdout[:200]
    words = memoryview(got.stdout).cast("H")
    assert all(word & 0x7FFF > 0x7F80 for word in words)


@pytest.mark.parametrize(
    "arm,old,new,code",
    [
        ("sg8_x32_fn_g4_pad_k64_fm_early", "min(chunk + 1u, g_k_chunks - 1u)", "chunk + 1u", OUT_OF_RANGE),
        ("sg8_x32_fn_g4_pad_k64_fm_early", "min(chunk + 1u, g_k_chunks - 1u)", "chunk", WRONG_VALUE),
        ("sg8_x32_fn_g4_pad_k64_fm_early", "vec2 a_next = A_PAIR(a_ptr + chunk * CHUNK_K);",
         "vec2 a_next = A_PAIR(a_ptr);", WRONG_VALUE),
        ("sg4_x32_fn_g4_pad_k64_fms_ahead", "  uint row_base = min(tile_row * TILE_M, params.matrix_m - TILE_M);",
         "  uint row_base = tile_row * TILE_M;", OUT_OF_RANGE),
        ("sg4_x32_fn_g4_pad_k64_fms_ahead", "if (row >= min_row) {", "if (true) {", OUTPUT_ONCE),
        ("sg8_x32_fn_g4_pad_k64_fms_early", "  uint row_base = min(tile_row * TILE_M, params.matrix_m - TILE_M);",
         "  uint row_base = tile_row * TILE_M;", OUT_OF_RANGE),
        ("sg8_x32_fn_g4_pad_k64_fms_early", "if (row >= min_row) {", "if (true) {", OUTPUT_ONCE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead",
         "  const uint row_base = min(tile_row * TILE_M, params.matrix_m - TILE_M);",
         "  const uint row_base = tile_row * TILE_M;", OUT_OF_RANGE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead", "if (row < min_row) {", "if (false) {", OUTPUT_ONCE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead", "A_PAIR(a_base + rb * a_block + ks * MAT)",
         "A_PAIR(a_base + rb * a_block)", WRONG_VALUE),
        # Lines that the shipped and the load-ahead tiles share: comparing the two does not show these.
        ("sg8_x32_fn_g4_pad_k64_fm_ahead",
         "identical batch rows).\n  uint x_slice = params.lhs_offset / 2u + b * x_batch_rows;",
         "identical batch rows).\n  uint x_slice = (params.lhs_offset + b * x_batch_rows) / 2u;", WRONG_VALUE),
        ("sg8_x32_fn_g4_pad_k64_fm_ahead", "#endif\n  uint w_slice = params.rhs_offset + b * params.shape[1];",
         "#endif\n  uint w_slice = params.rhs_offset;", WRONG_VALUE),
        ("sg8_x32_fn_g4_pad_k64_fm_n1_ahead", "g += gl_NumWorkGroups.x * gl_NumWorkGroups.y", "g += total",
         OUTPUT_ONCE),
        (RDNA4, "input_w.values[w_idx0 + 2u]", "input_w.values[w_idx0 + 1u]", WRONG_VALUE),
        (RDNA4, "(params.rhs_offset + bz * w_batch_stride_words) >> 1u", "(bz * w_batch_stride_words) >> 1u",
         WRONG_VALUE),
        (RDNA4, "if (r < tile_rows && (out_col_base + c) < N) {", "if (r < tile_rows) {", OUTPUT_ONCE),
        (M5, "(params.lhs_offset + bz * M * K) >> 2u", "(bz * M * K) >> 2u", WRONG_VALUE),
        (M5, "bz * sb_batch_stride;\n    uint b_batch_base", "0u;\n    uint b_batch_base", WRONG_VALUE),
    ],
    ids=["unclamped", "stale-weights", "stale-activation", "unshifted", "rows-twice",
         "fms-early-unshifted", "fms-early-rows-twice", "swiglu-unshifted",
         "swiglu-rows-twice", "swiglu-stale-activation", "batch-halved", "weights-of-batch-0", "capped-dispatch",
         "rdna4-stale-weights", "rdna4-weight-offset", "rdna4-past-n", "m5-x-offset", "m5-scales-of-batch-0"],
)
def test_the_harness_catches_a_wrong_edit(build, arm, old, new, code):
    broken = build(arm, old, new)
    shapes = NAX_V2_SHAPES if arm in NAX_V2 else TILES[arm.rsplit("_", 1)[0]]
    assert code in [run(broken, *shape, max_groups=groups).returncode for shape in shapes for groups in (65535, 1)]
