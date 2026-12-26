"""Contract and simulation tests for the workgroup-per-row suffix scan."""

from __future__ import annotations

import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY / "shaders" / "scan_suffix_rows.comp"
PRIMITIVES = OMARCHY / "primitives.cpp"
COMPUTE_H = OMARCHY / "compute.h"
COMPUTE_CPP = OMARCHY / "compute.cpp"
CMAKELISTS = OMARCHY / "CMakeLists.txt"

WG = 256


def _sim_rows_scan(
        row: np.ndarray, inclusive: bool, reverse: bool = False
) -> np.ndarray:
    """Mirror scan_suffix_rows.comp: tile-serial sums, shared prefix, rewalk."""
    n = row.shape[0]
    tile = n // WG + (1 if n % WG else 0)
    tile_sums = np.zeros(WG, dtype=np.float32)
    for lane in range(WG):
        t0 = lane * tile
        t1 = n if t0 >= n or n - t0 <= tile else t0 + tile
        acc = np.float32(0)
        for i in range(t0, t1):
            acc = np.float32(acc + row[i])
        tile_sums[lane] = acc
    out = np.empty(n, dtype=np.float32)
    for lane in range(WG):
        t0 = lane * tile
        t1 = n if t0 >= n or n - t0 <= tile else t0 + tile
        # Reverse arms the suffix pass: each tile's carry is the sum of the
        # tiles that follow it, and the lane walks its tile high to low.
        prefix = np.float32(np.sum(
            tile_sums[lane + 1:] if reverse else tile_sums[:lane],
            dtype=np.float32))
        acc = np.float32(0)
        idx = range(t1 - 1, t0 - 1, -1) if reverse else range(t0, t1)
        for i in idx:
            if inclusive:
                acc = np.float32(acc + row[i])
                out[i] = np.float32(prefix + acc)
            else:
                out[i] = np.float32(prefix + acc)
                acc = np.float32(acc + row[i])
    return out


def test_shader_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 256) in;" in src
    # Tiled shared layout: the streamed tile buffer, the per-lane sums, the
    # 16-lane scan groups, and the tile total (test_scan_rows_spirv.py
    # additionally compiles all 9 variants and pins the shared budget).
    assert "shared float s_tile[1024];" in src
    assert "shared float s_sum[256];" in src
    assert "shared float s_grp[16];" in src
    assert "shared float s_tile_total;" in src
    # Prefix-compatible push-constant layout with scan_suffix.comp: the
    # rows variant appends fields through `flags` for its reverse arm.
    suffix = (OMARCHY / "shaders" / "scan_suffix.comp").read_text()
    params = re.search(
        r"layout\(push_constant\) uniform Params \{(.*?)\} params;",
        src, re.S)
    assert params
    params_old = re.search(
        r"layout\(push_constant\) uniform Params \{(.*?)\} params;",
        suffix, re.S)
    assert params_old and params.group(1).startswith(params_old.group(1))
    assert "binding = 0" in src and "binding = 2" in src
    # The early row return is before any barrier and uniform across the
    # workgroup; every barrier sits inside a tile pass on the same path.
    first_barrier = src.index("barrier();")
    assert src.index("if (row >= params.output_size)") < first_barrier
    assert src.count("barrier();") == 9


def test_host_gate_and_wiring() -> None:
    prim = PRIMITIVES.read_text()
    compute_h = COMPUTE_H.read_text()
    compute_cpp = COMPUTE_CPP.read_text()
    cmake = CMAKELISTS.read_text()
    # The 1024-row gate picks the workgroup variant inside suffix_float_sum,
    # and long reverse rows join it through flags bit 0.
    assert "row_length >= 1024" in prim
    assert "params.flags = reverse" in prim
    for suffix in ("F32", "F16", "BF16"):
        name = f"ScanRows{suffix}"
        assert f"  {name}," in compute_h, name
        assert f"case ComputeKernel::{name}:" in compute_cpp, name
        blob = f"scan_rows_{suffix.lower()}"
        assert f"return {{{blob}, {blob}_size}};" in compute_cpp, blob
        assert f"omarchy_shader({blob} shaders/scan_suffix_rows.comp" in cmake


def test_rows_scan_matches_serial_reference() -> None:
    rng = np.random.default_rng(7)
    for n in (1024, 1025, 4100, 151936):
        row = rng.random(n, dtype=np.float32) * np.float32(0.25)
        for reverse in (False, True):
            for inclusive in (True, False):
                got = _sim_rows_scan(row, inclusive, reverse)
                serial = np.empty(n, dtype=np.float32)
                acc = np.float32(0)
                order = range(n - 1, -1, -1) if reverse else range(n)
                for i in order:
                    if inclusive:
                        acc = np.float32(acc + row[i])
                        serial[i] = acc
                    else:
                        serial[i] = acc
                        acc = np.float32(acc + row[i])
            # Reassociated summation: tolerate small relative drift, none
            # larger than plain fp32 reassociation allows at this length.
                np.testing.assert_allclose(
                    got, serial, rtol=2e-5, atol=1e-4,
                    err_msg=f"n={n} reverse={reverse} inclusive={inclusive}")


def test_rows_scan_edge_rows() -> None:
    # n below/at/above one tile; every lane shape exercised.
    for n in (1, 2, 255, 256, 257, 511, 512, 513):
        row = np.arange(1, n + 1, dtype=np.float32)
        got = _sim_rows_scan(row, True)
        serial = np.cumsum(row.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(got, serial, rtol=1e-6, atol=1e-3,
                                   err_msg=f"n={n}")
        got_rev = _sim_rows_scan(row, True, reverse=True)
        serial_rev = np.cumsum(row[::-1].astype(np.float64))[::-1].astype(
            np.float32)
        np.testing.assert_allclose(got_rev, serial_rev, rtol=1e-6, atol=1e-3,
                                   err_msg=f"n={n} reverse")


if __name__ == "__main__":
    test_shader_contract()
    test_host_gate_and_wiring()
    test_rows_scan_matches_serial_reference()
    test_rows_scan_edge_rows()
    print("ALL_SCAN_SUFFIX_ROWS_TESTS_PASS")
