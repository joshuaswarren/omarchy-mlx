"""The 128-row load-ahead prefill tiles return the shipped tile's bits and read nothing out of range.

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
TILE = "qmm_coopmat_sg8_x32_fn_g4_pad_k64_"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("g++") is None, reason="needs Linux (ucontext fibers) and g++")


def flags(name):
    base = re.search(r"set\(_QDQ_BASE shaders/qmm_coopmat\.comp ([^)]*)\)", CMAKE)[1]
    return (base + " " + re.search(rf"omarchy_shader\({name} \$\{{_QDQ_BASE\}}([^)]*)\)", CMAKE)[1]).split()


def as_cpp(text):
    text = re.sub(r"^#(version|extension).*$", "", text, flags=re.M)
    text = re.sub(r"^layout\(local_size_x = \d+\) in;$", "", text, flags=re.M)
    text = re.sub(
        r"layout\(set[^)]*\) \w+ buffer \w+ \{\s*(\w+) values\[\];\s*\} (\w+);", r"static Buffer<\1> \2;", text)
    text = re.sub(r"layout\(push_constant\) uniform Params", "static struct Params", text)
    # GLSL globals are per lane.
    names = re.findall(r"^uint (g_\w+);$", text, flags=re.M)
    assert len(names) == 7
    text = re.sub(r"^uint g_\w+;$", "", text, flags=re.M)
    return "".join(f"#define {n} (lanes[current].{n})\n" for n in names) + text


def build(tmp_path, name, text=SHADER):
    out = tmp_path / name
    out.mkdir()
    (out / "tile.inc").write_text(as_cpp(text), encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-w", *flags(TILE + name), f"-I{out}", str(HARNESS),
         "-o", str(out / "lanes")], check=True)
    return out / "lanes"


def run(binary, *shape):
    return subprocess.run([str(binary), *map(str, shape)], capture_output=True, check=False)


def edit(old, new):
    assert SHADER.count(old) == 1
    return SHADER.replace(old, new)


# Whole tiles, and a last tile shifted back over the one before it. K = 64 is a single chunk; K = 0 has no
# input at all and a zero output.
@pytest.mark.parametrize(
    "tile,shapes",
    [
        ("fm", [(128, 64, 256, 1), (256, 32, 64, 2), (128, 32, 0, 1)]),
        ("fms", [(129, 64, 256, 1), (300, 32, 128, 2), (129, 32, 0, 1)]),
    ],
)
def test_load_ahead_tiles_match_the_shipped_tile(tmp_path, tile, shapes):
    shipped, ahead, early = (build(tmp_path, tile + suffix) for suffix in ("", "_ahead", "_early"))
    for shape in shapes:
        want = run(shipped, *shape)
        assert want.returncode == 0 and any(want.stdout) == (shape[2] > 0)
        for arm in (ahead, early):
            got = run(arm, *shape)
            assert got.returncode == 0, got.stdout[:200]
            assert got.stdout == want.stdout


@pytest.mark.parametrize(
    "old,new,code",
    [
        ("min(chunk + 1u, g_k_chunks - 1u)", "chunk + 1u", 3),
        ("min(chunk + 1u, g_k_chunks - 1u)", "chunk", 0),
        ("vec2 a_next = A_PAIR(a_ptr + chunk * CHUNK_K);", "vec2 a_next = A_PAIR(a_ptr);", 0),
    ],
    ids=["unclamped", "stale-weights", "stale-activation"],
)
def test_the_harness_catches_a_wrong_request(tmp_path, old, new, code):
    good, bad = build(tmp_path, "fm"), build(tmp_path, "fm_early", edit(old, new))
    got = run(bad, 128, 64, 256, 1)
    assert got.returncode == code, got.stdout[:200]
    assert got.stdout != run(good, 128, 64, 256, 1).stdout
