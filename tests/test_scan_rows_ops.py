"""Contract, simulation, and live-GPU parity tests for extended workgroup-per-row scans."""

from __future__ import annotations

import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY / "shaders" / "scan_suffix_rows_ops.comp"
PRIMITIVES = OMARCHY / "primitives.cpp"
COMPUTE_H = OMARCHY / "compute.h"
COMPUTE_CPP = OMARCHY / "compute.cpp"
CMAKELISTS = OMARCHY / "CMakeLists.txt"

WG = 256


def _combine(acc, nxt, op: int, is_float: bool):
    if op == 0:
        return acc + nxt
    if is_float:
        if np.isnan(acc):
            return acc
        if np.isnan(nxt):
            return nxt
    return acc if (acc < nxt if op == 2 else acc > nxt) else nxt


def _identity(op: int, dtype: np.dtype):
    if dtype == np.int32:
        if op == 0:
            return np.int32(0)
        return np.int32(2147483647 if op == 2 else -2147483648)
    if dtype == np.uint32:
        if op == 0:
            return np.uint32(0)
        return np.uint32(0xFFFFFFFF if op == 2 else 0)
    return np.float32(np.inf if op == 2 else -np.inf)


def _sim_rows_scan_ops(
    row: np.ndarray, op: int, inclusive: bool, reverse: bool = False
) -> np.ndarray:
    """Mirror scan_suffix_rows_ops.comp over 256-lane workgroups."""
    is_float = np.issubdtype(row.dtype, np.floating)
    acc_dtype = np.int32 if row.dtype == np.bool_ else row.dtype
    n = row.shape[0]
    tile = n // WG + (1 if n % WG else 0)
    id_val = _identity(op, np.dtype(acc_dtype))
    tile_vals = np.full(WG, id_val, dtype=acc_dtype)
    for lane in range(WG):
        t0 = lane * tile
        t1 = n if t0 >= n or n - t0 <= tile else t0 + tile
        acc = id_val
        idx = range(t1 - 1, t0 - 1, -1) if reverse else range(t0, t1)
        for i in idx:
            val = np.int32(1 if row[i] else 0) if row.dtype == np.bool_ else row[i]
            with np.errstate(over="ignore"):
                acc = _combine(acc, val, op, is_float)
        tile_vals[lane] = acc

    out = np.empty(n, dtype=acc_dtype)
    for lane in range(WG):
        t0 = lane * tile
        t1 = n if t0 >= n or n - t0 <= tile else t0 + tile
        prefix = id_val
        tiles = (
            range(WG - 1, lane, -1) if reverse else range(0, lane)
        )
        for k in tiles:
            with np.errstate(over="ignore"):
                prefix = _combine(prefix, tile_vals[k], op, is_float)
        idx = range(t1 - 1, t0 - 1, -1) if reverse else range(t0, t1)
        for i in idx:
            val = np.int32(1 if row[i] else 0) if row.dtype == np.bool_ else row[i]
            if inclusive:
                with np.errstate(over="ignore"):
                    prefix = _combine(prefix, val, op, is_float)
                out[i] = prefix
            else:
                out[i] = prefix
                with np.errstate(over="ignore"):
                    prefix = _combine(prefix, val, op, is_float)
    return out


def test_shader_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 256) in;" in src
    assert "shared ACC_TYPE tile_vals[256];" in src
    # Push-constant layout must stay identical to scan_suffix_rows.comp.
    ref = (OMARCHY / "shaders" / "scan_suffix_rows.comp").read_text()
    params = re.search(
        r"layout\(push_constant\) uniform Params \{(.*?)\} params;",
        src,
        re.S,
    )
    params_ref = re.search(
        r"layout\(push_constant\) uniform Params \{(.*?)\} params;",
        ref,
        re.S,
    )
    assert params and params_ref and params.group(1) == params_ref.group(1)
    assert "binding = 0" in src and "binding = 2" in src
    assert "BYTE_AT(" in src
    first_barrier = src.index("barrier();")
    assert src.index("if (row >= params.output_size)") < first_barrier
    assert src.count("barrier();") == 5


def test_host_wiring() -> None:
    prim = PRIMITIVES.read_text()
    compute_h = COMPUTE_H.read_text()
    compute_cpp = COMPUTE_CPP.read_text()
    cmake = CMAKELISTS.read_text()

    assert "axis_length >= 1024" in prim
    assert "axis_move_tables(input, axis)" in prim
    assert "permuted_out_strides(out, axis)" in prim

    expected = [
        ("ScanRowsI32", "scan_rows_i32"),
        ("ScanRowsU32", "scan_rows_u32"),
        ("ScanRowsBoolSum", "scan_rows_bool_sum"),
        ("ScanRowsMinMaxF32", "scan_rows_minmax_f32"),
        ("ScanRowsMinMaxF16", "scan_rows_minmax_f16"),
        ("ScanRowsMinMaxBF16", "scan_rows_minmax_bf16"),
    ]
    for enum_name, blob in expected:
        assert f"  {enum_name}," in compute_h, enum_name
        assert f"case ComputeKernel::{enum_name}:" in compute_cpp, enum_name
        assert f"return {{{blob}, {blob}_size}};" in compute_cpp, blob
        assert (
            f"omarchy_shader({blob} shaders/scan_suffix_rows_ops.comp" in cmake
        ), blob


def test_sim_exact_parity() -> None:
    rng = np.random.default_rng(1381)
    n = 1025

    # int32 / uint32 Sum/Min/Max with wrap and sentinels
    for dt in (np.int32, np.uint32):
        if dt is np.int32:
            row = rng.integers(-2**30, 2**30, size=n, dtype=np.int32)
            row[0] = np.int32(-2147483648)
            row[513] = np.int32(2147483647)
        else:
            row = rng.integers(0, 2**32 - 1, size=n, dtype=np.uint32)
            row[0] = np.uint32(0)
            row[513] = np.uint32(0xFFFFFFFF)
        for op in (0, 2, 3):
            for rev in (False, True):
                for inc in (True, False):
                    got = _sim_rows_scan_ops(row, op, inc, rev)
                    ref = np.empty(n, dtype=dt)
                    acc = _identity(op, np.dtype(dt))
                    idx = range(n - 1, -1, -1) if rev else range(n)
                    for i in idx:
                        if inc:
                            with np.errstate(over="ignore"):
                                acc = _combine(acc, row[i], op, False)
                            ref[i] = acc
                        else:
                            ref[i] = acc
                            with np.errstate(over="ignore"):
                                acc = _combine(acc, row[i], op, False)
                    np.testing.assert_array_equal(got, ref)

    # bool Sum
    brow = rng.integers(0, 2, size=n).astype(np.bool_)
    for rev in (False, True):
        for inc in (True, False):
            got = _sim_rows_scan_ops(brow, 0, inc, rev)
            src = brow[::-1] if rev else brow
            cs = np.cumsum(src, dtype=np.int32)
            if not inc:
                cs = np.concatenate(([np.int32(0)], cs[:-1]))
            ref = cs[::-1] if rev else cs
            np.testing.assert_array_equal(got, ref)

    # float32 Min/Max with NaN and inf
    frow = rng.standard_normal(n).astype(np.float32)
    frow[17] = np.inf
    frow[300] = -np.inf
    frow[612] = np.nan
    for op in (2, 3):
        for rev in (False, True):
            for inc in (True, False):
                got = _sim_rows_scan_ops(frow, op, inc, rev)
                ref = np.empty(n, dtype=np.float32)
                acc = _identity(op, np.dtype(np.float32))
                idx = range(n - 1, -1, -1) if rev else range(n)
                for i in idx:
                    if inc:
                        acc = _combine(acc, frow[i], op, True)
                        ref[i] = acc
                    else:
                        ref[i] = acc
                        acc = _combine(acc, frow[i], op, True)
                np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
                mask = ~np.isnan(ref)
                np.testing.assert_array_equal(got[mask], ref[mask])


def test_live_gpu_parity() -> None:
    try:
        import mlx.core as mx
    except ImportError:
        return
    if not mx.is_available(mx.gpu):
        return

    rng = np.random.default_rng(7)
    n = 1500

    # bool cumsum including byte-offset slice and axis=0
    b_full = mx.array(rng.integers(0, 2, size=n + 5).astype(np.bool_))
    b_sl = b_full[3 : 3 + n]
    for rev in (False, True):
        for inc in (True, False):
            g = mx.cumsum(b_sl, axis=0, reverse=rev, inclusive=inc, stream=mx.gpu)
            c = mx.cumsum(b_sl, axis=0, reverse=rev, inclusive=inc, stream=mx.cpu)
            mx.eval(g, c)
            np.testing.assert_array_equal(np.array(g), np.array(c))

    # int32 / uint32 Sum/Min/Max
    for dt, npdt in ((mx.int32, np.int32), (mx.uint32, np.uint32)):
        arr = (
            rng.integers(-2**30, 2**30, size=n, dtype=np.int32)
            if npdt is np.int32
            else rng.integers(0, 2**32 - 1, size=n, dtype=np.uint32)
        )
        x = mx.array(arr, dtype=dt)
        for fn in (mx.cumsum, mx.cummin, mx.cummax):
            g = fn(x, axis=0, reverse=True, inclusive=False, stream=mx.gpu)
            c = fn(x, axis=0, reverse=True, inclusive=False, stream=mx.cpu)
            mx.eval(g, c)
            np.testing.assert_array_equal(np.array(g), np.array(c))

    # Non-last axis, strided, and transposed float scans (including adversarial
    # FLT_MAX cancellation on axis=0 float32 cumsum, which stays on the serial
    # scan_general path and must remain finite rather than overflowing a tile).
    base = mx.array(rng.uniform(-0.1, 0.1, size=(4, 2400)).astype(np.float32))
    for view, ax in ((base.T, 0), (base[:, ::2], -1), (base[:, ::-1], -1)):
        for fn, exact in ((mx.cumsum, False), (mx.cummax, True), (mx.cummin, True)):
            g = fn(view, axis=ax, stream=mx.gpu)
            c = fn(view, axis=ax, stream=mx.cpu)
            mx.eval(g, c)
            if exact:
                np.testing.assert_array_equal(np.array(g), np.array(c))
            else:
                np.testing.assert_allclose(np.array(g), np.array(c), rtol=1e-4, atol=1e-4)

    fmax = np.finfo(np.float32).max
    adv = np.zeros((1024, 2), dtype=np.float32)
    adv[0, 0] = fmax
    adv[4, 0] = -fmax
    adv[5, 0] = -fmax
    adv[6, 0] = fmax
    adv[7, 0] = fmax
    adv_mx = mx.array(adv)
    g_adv = mx.cumsum(adv_mx, axis=0, stream=mx.gpu)
    c_adv = mx.cumsum(adv_mx, axis=0, stream=mx.cpu)
    mx.eval(g_adv, c_adv)
    np.testing.assert_array_equal(np.array(g_adv), np.array(c_adv))


if __name__ == "__main__":
    test_shader_contract()
    test_host_wiring()
    test_sim_exact_parity()
    test_live_gpu_parity()
    print("ALL_SCAN_ROWS_OPS_TESTS_PASS")
