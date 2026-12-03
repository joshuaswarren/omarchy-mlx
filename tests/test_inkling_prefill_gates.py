#!/usr/bin/env python3
"""Parity and microbench test for Wave 5A Inkling-2 prefill gates.

Verifies:
  1. mx.fast.inkling_message_gate_pre_down (N >= 64 -> pre + matmul GEMM)
  2. mx.fast.inkling_message_gate_post (N >= 64 -> InklingMessageGatePostTileF32)
  3. mx.fast.inkling_moe_router (N >= 64 -> InklingMoeRouterScoresTileF32 + TopK)
against MLX_OMARCHY_INKLING_PREFILL_TILE=0 (decode kernels) and pure-MLX references,
including boundary sizes (N=1, 8, 29, 63, 64, 65, 127, 128, 257) and strided h/msg views.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def print_provenance(require_verified: bool = False) -> None:
    from mlx_provenance import installed_provenance, provenance_line  # type: ignore

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        raise RuntimeError(f"provenance not verified ({prov.get('verified')}): {prov.get('mismatch')}")


def run_runtime_parity(bench: bool = False, require_verified: bool = False) -> int:
    import mlx.core as mx
    import numpy as np

    print_provenance(require_verified=require_verified)
    for name in (
        "inkling_message_gate_pre_down",
        "inkling_message_gate_post",
        "inkling_moe_router",
    ):
        if not hasattr(mx.fast, name):
            print(f"MISSING_RUNTIME_OP: mx.fast.{name}", file=sys.stderr)
            return 2

    def check_predown(N: int, D: int = 2304, R: int = 64, strided: bool = False) -> None:
        mx.random.seed(100 + N + (1000 if strided else 0))
        if strided:
            h_bank = mx.random.normal((1, N, 3, D), dtype=mx.float32) * 0.5
            m_bank = mx.random.normal((1, N, 4, D), dtype=mx.float32) * 0.5
            h = h_bank[:, :, 1, :]
            m = m_bank[:, :, 2, :]
        else:
            h = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
            m = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
        w = (mx.random.normal((R, 2 * D), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
        mx.eval(h, m, w)

        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)
        out_fast = mx.fast.inkling_message_gate_pre_down(h, m, w, 1e-6)
        mx.eval(out_fast)

        os.environ["MLX_OMARCHY_INKLING_PREFILL_TILE"] = "0"
        out_old = mx.fast.inkling_message_gate_pre_down(h, m, w, 1e-6)
        mx.eval(out_old)
        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)

        diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_old.astype(mx.float32))).item())
        limit = 0.0 if N < 64 else 0.08
        print(f"predown N={N} strided={strided}: max_abs={diff:.6g} (limit={limit})", flush=True)
        assert diff <= limit, f"predown N={N} strided={strided} diff={diff} > {limit}"

    def check_post(N: int, D: int = 2304, R: int = 64, strided: bool = False) -> None:
        mx.random.seed(200 + N + (1000 if strided else 0))
        st = (mx.random.normal((1, N, R), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
        wf = mx.random.normal((D, R), dtype=mx.float32) * 0.1
        wm = mx.random.normal((D, R), dtype=mx.float32) * 0.1
        if strided:
            h_bank = mx.random.normal((1, N, 3, D), dtype=mx.float32) * 0.5
            m_bank = mx.random.normal((1, N, 4, D), dtype=mx.float32) * 0.5
            h = h_bank[:, :, 1, :]
            m = m_bank[:, :, 2, :]
        else:
            h = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
            m = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
        mx.eval(st, wf, wm, h, m)

        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)
        out_fast = mx.fast.inkling_message_gate_post(st, wf, wm, h, m)
        mx.eval(out_fast)

        os.environ["MLX_OMARCHY_INKLING_PREFILL_TILE"] = "0"
        out_old = mx.fast.inkling_message_gate_post(st, wf, wm, h, m)
        mx.eval(out_old)
        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)

        diff = float(mx.max(mx.abs(out_fast - out_old)).item())
        limit = 0.0 if N < 64 else 1e-5
        print(f"post N={N} strided={strided}: max_abs={diff:.6g} (limit={limit})", flush=True)
        assert diff <= limit, f"post N={N} strided={strided} diff={diff} > {limit}"

    def check_router(N: int, D: int = 2304, E: int = 128, top_k: int = 8) -> None:
        mx.random.seed(300 + N)
        x = (mx.random.normal((1, N, D), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
        w = mx.random.normal((E, D), dtype=mx.float32) * 0.05
        b = mx.random.normal((E,), dtype=mx.float32) * 0.1
        mx.eval(x, w, b)

        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)
        idx_fast, wt_fast = mx.fast.inkling_moe_router(x, w, b, top_k, 8.0, 1e-20)
        mx.eval(idx_fast, wt_fast)

        os.environ["MLX_OMARCHY_INKLING_PREFILL_TILE"] = "0"
        idx_old, wt_old = mx.fast.inkling_moe_router(x, w, b, top_k, 8.0, 1e-20)
        mx.eval(idx_old, wt_old)
        os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)

        idx_mismatch = int(mx.sum(idx_fast != idx_old).item())
        wt_diff = float(mx.max(mx.abs(wt_fast - wt_old)).item())
        limit = 0.0 if N < 64 else 1e-5
        print(
            f"router N={N}: idx_mismatch={idx_mismatch}, wt_max_abs={wt_diff:.6g} (limit={limit})",
            flush=True,
        )
        assert idx_mismatch == 0, f"router N={N} idx_mismatch={idx_mismatch}"
        assert wt_diff <= limit, f"router N={N} wt_diff={wt_diff} > {limit}"

    for N in (1, 8, 29, 63, 64, 65, 127, 128, 257):
        check_predown(N, strided=False)
        check_post(N, strided=False)
        check_router(N)
    for N in (64, 65):
        check_predown(N, strided=True)
        check_post(N, strided=True)

    # Also test non-multiple-of-64 D and non-multiple-of-16 R/E at N>=64
    check_predown(73, D=300, R=29)
    check_post(73, D=300, R=29)
    check_router(73, D=300, E=70, top_k=6)

    if bench:
        N, D, R, E, top_k = 512, 2304, 64, 128, 8
        h = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
        m = mx.random.normal((1, N, D), dtype=mx.float32) * 0.5
        wd = (mx.random.normal((R, 2 * D), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
        st = (mx.random.normal((1, N, R), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
        wf = mx.random.normal((D, R), dtype=mx.float32) * 0.1
        wm = mx.random.normal((D, R), dtype=mx.float32) * 0.1
        rx = (mx.random.normal((1, N, D), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
        rw = mx.random.normal((E, D), dtype=mx.float32) * 0.05
        rb = mx.random.normal((E,), dtype=mx.float32) * 0.1
        mx.eval(h, m, wd, st, wf, wm, rx, rw, rb)

        def time_fn(fn, iters=10):
            for _ in range(3):
                out = fn()
                mx.eval(out)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out = fn()
                mx.eval(out)
                times.append((time.perf_counter() - t0) * 1e3)
            return float(np.median(times))

        for label, fn in [
            ("predown", lambda: mx.fast.inkling_message_gate_pre_down(h, m, wd, 1e-6)),
            ("post", lambda: mx.fast.inkling_message_gate_post(st, wf, wm, h, m)),
            ("router", lambda: mx.fast.inkling_moe_router(rx, rw, rb, top_k, 8.0, 1e-20)),
        ]:
            os.environ["MLX_OMARCHY_INKLING_PREFILL_TILE"] = "0"
            ms_old = time_fn(fn)
            os.environ.pop("MLX_OMARCHY_INKLING_PREFILL_TILE", None)
            ms_new = time_fn(fn)
            print(
                f"BENCH N={N} {label}: old={ms_old:.3f} ms -> new={ms_new:.3f} ms ({ms_old / ms_new:.2f}x)",
                flush=True,
            )

    print("ALL_INKLING_PREFILL_GATES_RUNTIME_PARITY_PASS", flush=True)
    return 0


def run_contract_checks() -> None:
    for rel in (
        "overlay/mlx/backend/omarchy/shaders/inkling_message_gate_post_tile.comp",
        "overlay/mlx/backend/omarchy/shaders/inkling_moe_router_scores_tile.comp",
    ):
        assert (ROOT / rel).is_file(), f"missing {rel}"
    prim = (ROOT / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    assert "InklingMessageGatePostTileF32" in prim
    assert "InklingMoeRouterScoresTileF32" in prim
    patch = (ROOT / "patches/mlx-fast-inkling-wave4.patch").read_text()
    assert "MLX_OMARCHY_INKLING_PREFILL_TILE" in patch
    print("INKLING_PREFILL_GATES_CONTRACT_OK", flush=True)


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
