"""The load-ahead prefill tiles return the shipped tile's bits, stay in bounds and have no shared-memory race.

Runs the real qmm_coopmat.comp on the CPU (qmm_coopmat_lanes.cpp), with the flags in CMakeLists.txt. No GPU, no MLX.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OMARCHY = ROOT / "overlay/mlx/backend/omarchy"
SHADER = (OMARCHY / "shaders/qmm_coopmat.comp").read_text(encoding="utf-8")
CMAKE = (OMARCHY / "CMakeLists.txt").read_text(encoding="utf-8")
HARNESS = Path(__file__).with_name("qmm_coopmat_lanes.cpp")
OUT_OF_RANGE, RACE, OUTPUT_ONCE = 3, 5, 7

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

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("g++") is None, reason="needs Linux (ucontext fibers) and g++")


def flags(name):
    base, own = re.search(rf"omarchy_shader\(qmm_coopmat_{name} \$\{{(\w+)\}}([^)]*)\)", CMAKE).groups()
    return (re.search(rf"set\({base} shaders/qmm_coopmat\.comp ([^)]*)\)", CMAKE)[1] + " " + own).split()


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
    assert len(names) == 7
    text = re.sub(r"^uint g_\w+;$", "", text, flags=re.M)
    # Barriers and compiler errors are reported by their line in the shader.
    return "".join(f"#define {n} (lanes[current].{n})\n" for n in names) + "#line 1\n" + text


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    built = {}

    def build(name, text=SHADER):
        if (name, text) not in built:
            out = tmp_path_factory.mktemp(name)
            (out / "tile.inc").write_text(as_cpp(text), encoding="utf-8")
            subprocess.run(
                ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-w", *flags(name), f"-I{out}", str(HARNESS),
                 "-o", str(out / "lanes")], check=True)
            built[name, text] = out / "lanes"
        return built[name, text]

    return build


def run(binary, *args):
    return subprocess.run([str(binary), *map(str, args)], capture_output=True, check=False)


def edit(old, new):
    assert SHADER.count(old) == 1
    return SHADER.replace(old, new)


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


@pytest.mark.parametrize("arm", LOAD_AHEAD)
def test_every_barrier_is_needed(build, arm):
    swiglu = "swiglu" in arm
    shape = (TILES[arm.rsplit("_", 1)[0]][0][0], 32, 128, 1 if swiglu else 2)
    lines = [int(site.split(b":")[0]) for site in run(build(arm), *shape).stderr.split()]
    # Layout check: 2. Each chunk: 2. Drain: 2 in the subgroup and 1 at the end.
    assert len(lines) == 7
    codes = [run(build(arm), *shape, line).returncode for line in lines]
    # The one at the end separates two tiles of one workgroup (here two batches). SwiGLU has one tile.
    assert codes == [RACE] * 6 + [0 if swiglu else RACE]


@pytest.mark.parametrize("arm", LOAD_AHEAD)
def test_another_lane_layout_gives_nan(build, arm):
    tile = arm.rsplit("_", 1)[0]
    shape = TILES[tile][0]
    assert run(build(tile), *shape, 0, 1).stdout == run(build(tile), *shape).stdout
    got = run(build(arm), *shape, 0, 1)
    assert got.returncode == 0, got.stdout[:200]
    words = memoryview(got.stdout).cast("H")
    assert all(word & 0x7FFF > 0x7F80 for word in words)


@pytest.mark.parametrize(
    "arm,old,new,code",
    [
        ("sg8_x32_fn_g4_pad_k64_fm_early", "min(chunk + 1u, g_k_chunks - 1u)", "chunk + 1u", OUT_OF_RANGE),
        ("sg8_x32_fn_g4_pad_k64_fm_early", "min(chunk + 1u, g_k_chunks - 1u)", "chunk", 0),
        ("sg8_x32_fn_g4_pad_k64_fm_early", "vec2 a_next = A_PAIR(a_ptr + chunk * CHUNK_K);",
         "vec2 a_next = A_PAIR(a_ptr);", 0),
        ("sg4_x32_fn_g4_pad_k64_fms_ahead", "  uint row_base = min(tile_row * TILE_M, params.matrix_m - TILE_M);",
         "  uint row_base = tile_row * TILE_M;", OUT_OF_RANGE),
        ("sg4_x32_fn_g4_pad_k64_fms_ahead", "if (row >= min_row) {", "if (true) {", OUTPUT_ONCE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead",
         "  const uint row_base = min(tile_row * TILE_M, params.matrix_m - TILE_M);",
         "  const uint row_base = tile_row * TILE_M;", OUT_OF_RANGE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead", "if (row < min_row) {", "if (false) {", OUTPUT_ONCE),
        ("sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead", "A_PAIR(a_base + rb * a_block + ks * MAT)",
         "A_PAIR(a_base + rb * a_block)", 0),
    ],
    ids=["unclamped", "stale-weights", "stale-activation", "unshifted", "rows-twice", "swiglu-unshifted",
         "swiglu-rows-twice", "swiglu-stale-activation"],
)
def test_the_harness_catches_a_wrong_edit(build, arm, old, new, code):
    tile = arm.rsplit("_", 1)[0]
    shape = TILES[tile][0]
    got = run(build(arm, edit(old, new)), *shape)
    assert got.returncode == code, got.stdout[:200]
    assert got.stdout != run(build(tile), *shape).stdout
