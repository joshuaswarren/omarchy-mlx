#!/usr/bin/env python3
"""Parity and microbenchmark test for TakeRowVec4 (16-byte uvec4 axis-0 row Take)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _print_provenance(require_verified: bool = False) -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from mlx_provenance import installed_provenance, provenance_line  # type: ignore

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        raise RuntimeError(f"provenance not verified ({prov.get('verified')}): {prov.get('mismatch')}")


def run_contract_checks() -> None:
    assert (ROOT / "overlay/mlx/backend/omarchy/shaders/gather_take_row_vec4.comp").is_file()
    assert "TakeRowVec4" in (ROOT / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    print("TAKE_ROW_VEC4_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool = False, require_verified: bool = False) -> int:
    import mlx.core as mx
    import numpy as np

    _print_provenance(require_verified=require_verified)

    def check_case(name: str, rows: int, D: int, dtype, idx_np: np.ndarray, idx_dtype) -> None:
        mx.random.seed(42)
        if dtype in (mx.bfloat16, mx.float16, mx.float32):
            tbl = (mx.random.normal((rows, D), dtype=mx.float32) * 0.5).astype(dtype)
        else:
            tbl = mx.arange(rows * D, dtype=dtype).reshape(rows, D)
        idx = mx.array(idx_np, dtype=idx_dtype)
        mx.eval(tbl, idx)

        os.environ["MLX_OMARCHY_TAKE_ROW_VEC4"] = "0"
        ref_old = mx.take(tbl, idx, axis=0)
        mx.eval(ref_old)
        os.environ.pop("MLX_OMARCHY_TAKE_ROW_VEC4", None)
        out_new = mx.take(tbl, idx, axis=0)
        mx.eval(out_new)

        # Bit-exact vs scalar Take AND independent NumPy reference (with wrap + OOB zero)
        diff = float(mx.max(mx.abs(out_new.astype(mx.float32) - ref_old.astype(mx.float32))).item())
        assert diff == 0.0, f"{name}: diff vs old Take = {diff}"

        tbl_np = np.asarray(tbl.astype(mx.float32))
        flat_idx = idx_np.astype(np.int64).reshape(-1)
        expected = np.zeros((flat_idx.size, D), dtype=np.float32)
        for i, v in enumerate(flat_idx):
            w = v + rows if v < 0 else v
            if 0 <= w < rows:
                expected[i] = tbl_np[w]
        expected = expected.reshape(*idx_np.shape, D)
        diff_np = float(np.max(np.abs(np.asarray(out_new.astype(mx.float32)) - expected)))
        assert diff_np == 0.0, f"{name}: diff vs NumPy ref = {diff_np}"
        print(f"take_row_vec4 {name}: bit-exact (diff=0.0)", flush=True)

    rng = np.random.default_rng(7)
    check_case("bf16_u32_inkling", 4096, 2304, mx.bfloat16, rng.integers(0, 4096, size=(4096,), dtype=np.uint32), mx.uint32)
    check_case("bf16_i32_neg_oob", 100, 256, mx.bfloat16, np.array([0, -1, -100, 99, 100, -101, 50], dtype=np.int32), mx.int32)
    check_case("bf16_i64_neg_oob", 100, 256, mx.bfloat16, np.array([0, -1, -100, 99, 100, -101], dtype=np.int64), mx.int64)
    check_case("bf16_i16_2d", 64, 512, mx.bfloat16, np.array([[0, -1, 63], [10, 64, -65]], dtype=np.int16), mx.int16)
    check_case("f16_u8", 64, 256, mx.float16, np.array([0, 1, 63, 64, 255], dtype=np.uint8), mx.uint8)
    check_case("f32_i32", 256, 512, mx.float32, rng.integers(-256, 256, size=(512,), dtype=np.int32), mx.int32)
    check_case("u32_u32", 128, 256, mx.uint32, rng.integers(0, 128, size=(256,), dtype=np.uint32), mx.uint32)
    # 3D table with contiguous trailing dims (rows, 4, 576) -> row_bytes = 4608
    mx.random.seed(99)
    tbl3 = (mx.random.normal((200, 4, 576), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
    idx3 = mx.array(rng.integers(0, 200, size=(300,), dtype=np.uint32), dtype=mx.uint32)
    mx.eval(tbl3, idx3)
    os.environ["MLX_OMARCHY_TAKE_ROW_VEC4"] = "0"
    r3 = mx.take(tbl3, idx3, axis=0)
    mx.eval(r3)
    os.environ.pop("MLX_OMARCHY_TAKE_ROW_VEC4", None)
    o3 = mx.take(tbl3, idx3, axis=0)
    mx.eval(o3)
    assert float(mx.max(mx.abs(o3.astype(mx.float32) - r3.astype(mx.float32))).item()) == 0.0
    print("take_row_vec4 bf16_3d_table: bit-exact (diff=0.0)", flush=True)

    # Row-strided table (row gap, contiguous inner dims): rides TakeRowVec4
    # via in_strides[0] instead of densifying. Bit-exact vs the same take on
    # the densified view and vs the env-disabled path.
    for label, rows, D, pad in [
        ("bf16_strided_inkling", 512, 2304, 8),
        ("bf16_strided_wide_gap", 256, 512, 4608),
        ("f32_strided", 128, 256, 16),
    ]:
        mx.random.seed(1234)
        wide = (mx.random.normal((rows, D + pad), dtype=mx.float32) * 0.5).astype(
            mx.bfloat16 if "f32" not in label else mx.float32)
        tbl_v = wide[:, :D]
        idx_v = mx.array(
            rng.integers(-rows, rows, size=(rows * 2,), dtype=np.int32),
            dtype=mx.int32)
        mx.eval(wide, idx_v)
        os.environ["MLX_OMARCHY_TAKE_ROW_VEC4_STRIDED"] = "0"
        ref_s = mx.take(tbl_v, idx_v, axis=0)
        mx.eval(ref_s)
        os.environ.pop("MLX_OMARCHY_TAKE_ROW_VEC4_STRIDED", None)
        out_s = mx.take(tbl_v, idx_v, axis=0)
        mx.eval(out_s)
        d = float(mx.max(mx.abs(out_s.astype(mx.float32) - ref_s.astype(mx.float32))).item())
        assert d == 0.0, f"{label}: diff vs strided-off path = {d}"
        ref_dense = mx.take(
            mx.array(np.asarray(wide.astype(mx.float32))[:, :D]).astype(tbl_v.dtype),
            idx_v,
            axis=0)
        mx.eval(ref_dense)
        d2 = float(mx.max(mx.abs(out_s.astype(mx.float32) - ref_dense.astype(mx.float32))).item())
        assert d2 == 0.0, f"{label}: diff vs dense take = {d2}"
        print(f"take_row_vec4 {label}: bit-exact (diff=0.0)", flush=True)

    if bench:
        for label, rows, D in [
            ("Ink_L512_4096x2304_bf16", 4096, 2304),
            ("Ink_L6615_52920x2304_bf16", 52920, 2304),
            ("Ergo_L512_2048x2880_bf16", 2048, 2880),
        ]:
            tbl = (mx.random.normal((rows, D), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
            idx = mx.array(rng.permutation(rows).astype(np.uint32), dtype=mx.uint32)
            mx.eval(tbl, idx)

            def measure(mode: str, iters: int = 8) -> float:
                if mode == "0":
                    os.environ["MLX_OMARCHY_TAKE_ROW_VEC4"] = "0"
                else:
                    os.environ.pop("MLX_OMARCHY_TAKE_ROW_VEC4", None)
                for _ in range(2):
                    o = mx.take(tbl, idx, axis=0)
                    mx.eval(o)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    o = mx.take(tbl, idx, axis=0)
                    mx.eval(o)
                    ts.append((time.perf_counter() - t0) * 1e3)
                return float(np.median(ts))

            ms_old = measure("0")
            ms_new = measure("1")
            os.environ.pop("MLX_OMARCHY_TAKE_ROW_VEC4", None)
            gb = (rows * D * 2 * 2) / (ms_new * 1e-3) / 1e9
            print(
                f"BENCH {label:26s}: old={ms_old:.3f} ms -> new={ms_new:.3f} ms ({ms_old / ms_new:.2f}x, {gb:.1f} GB/s)",
                flush=True,
            )

    print("ALL_TAKE_ROW_VEC4_RUNTIME_PARITY_PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    run_contract_checks()
    try:
        import mlx.core as mx  # noqa: F401
    except Exception as exc:
        if args.require_runtime:
            print(f"RUNTIME_REQUIRED_BUT_UNAVAILABLE: {exc}", file=sys.stderr)
            return 2
        print(f"RUNTIME_SKIPPED (contract-only): {exc}", flush=True)
        return 0
    return run_runtime_parity(bench=args.bench, require_verified=args.require_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
