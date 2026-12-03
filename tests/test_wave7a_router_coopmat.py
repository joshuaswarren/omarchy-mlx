#!/usr/bin/env python3
"""Contract, parity (vs scalar tile and independent float64 NumPy ref), and
pipelined microbench for Wave 7A hardware-coopmat InklingMoeRouter prefill
(CastBF16F32 + MatmulDirectF32Nt + fused sigmoid inside InklingMoeRouterTopK).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def run_contract_checks() -> None:
    topk = (REPO / "overlay/mlx/backend/omarchy/shaders/inkling_moe_router_topk.comp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    assert "float load_score(uint idx, bool do_sigmoid)" in topk, "missing load_score sigmoid helper"
    assert "(params.flags & 1u) != 0u" in topk, "missing flags bit-0 sigmoid gate in topk shader"
    assert "MLX_OMARCHY_MOE_ROUTER_COOPMAT" in prims, "missing MLX_OMARCHY_MOE_ROUTER_COOPMAT kill switch"
    assert "InklingMoeRouter MatmulDirectF32Nt" in prims, "missing capsim require_backed guard"
    assert "p2.flags = use_coopmat ? 1u : 0u;" in prims, "missing p2.flags sigmoid handoff"
    print("WAVE7A_ROUTER_COOPMAT_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool, require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(2026)

    for E, D, top_k in [(256, 2304, 8), (128, 2304, 8), (256, 2048, 8)]:
        rw = mx.array(rng.normal(0.0, 0.05, size=(E, D)).astype(np.float32))
        rb = mx.array(rng.normal(0.0, 0.02, size=(E,)).astype(np.float32))
        mx.eval(rw, rb)
        rw64 = np.asarray(rw).astype(np.float64)
        rb64 = np.asarray(rb).astype(np.float64)

        for N in (128, 256, 512, 2048):
            x = mx.array(rng.normal(0.0, 0.5, size=(1, N, D)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)

            os.environ["MLX_OMARCHY_MOE_ROUTER_COOPMAT"] = "0"
            idx_tile, wt_tile = mx.fast.inkling_moe_router(x, rw, rb, top_k, 1.0, 1e-6)
            mx.eval(idx_tile, wt_tile)

            os.environ.pop("MLX_OMARCHY_MOE_ROUTER_COOPMAT", None)
            idx_cm, wt_cm = mx.fast.inkling_moe_router(x, rw, rb, top_k, 1.0, 1e-6)
            mx.eval(idx_cm, wt_cm)

            # Independent float64 NumPy reference
            x64 = np.asarray(x.astype(mx.float32))[0].astype(np.float64)
            logits64 = x64 @ rw64.T
            scores64 = 1.0 / (1.0 + np.exp(-logits64))
            sel64 = scores64 + rb64[None, :]
            top_idx64 = np.argsort(-sel64, axis=-1, kind="stable")[:, :top_k]
            idx_cm_np = np.asarray(idx_cm)[0]
            top_sc64 = np.take_along_axis(scores64, idx_cm_np, axis=-1)
            ref_wt64 = top_sc64 / (np.sum(top_sc64, axis=-1, keepdims=True) + 1e-6)

            idx_match_tile = bool(mx.array_equal(idx_cm, idx_tile).item())
            # Exact order vs f64 except where f64 top-k scores sit within f32
            # rounding noise (< 1e-5) of each other.
            f64_order_mismatches = 0
            for r in range(N):
                if not np.array_equal(idx_cm_np[r], top_idx64[r]):
                    sorted_sel = np.sort(sel64[r])[::-1]
                    min_gap = float(np.min(np.diff(-sorted_sel[: top_k + 1])))
                    if min_gap >= 1e-5:
                        f64_order_mismatches += 1
            wt_diff_tile = float(mx.max(mx.abs(wt_cm - wt_tile)).item())
            wt_diff_f64 = float(np.max(np.abs(np.asarray(wt_cm)[0] - ref_wt64)))

            # Check determinism
            idx_cm2, wt_cm2 = mx.fast.inkling_moe_router(x, rw, rb, top_k, 1.0, 1e-6)
            mx.eval(idx_cm2, wt_cm2)
            assert mx.array_equal(idx_cm, idx_cm2).item(), "non-deterministic indices"
            assert mx.array_equal(wt_cm, wt_cm2).item(), "non-deterministic weights"
            assert f64_order_mismatches == 0, f"E={E} D={D} N={N}: {f64_order_mismatches} non-tie idx mismatches vs f64"
            assert idx_match_tile, f"E={E} D={D} N={N}: idx mismatch vs tile"
            assert wt_diff_f64 <= 1e-5, f"E={E} D={D} N={N}: wt_diff_f64={wt_diff_f64}"
            assert wt_diff_tile <= 1e-5, f"E={E} D={D} N={N}: wt_diff_tile={wt_diff_tile}"
            print(
                f"router_coopmat E={E:3d} D={D:4d} N={N:4d}: idx=exact wt_vs_tile={wt_diff_tile:.2e} wt_vs_f64={wt_diff_f64:.2e} det=0.0",
                flush=True,
            )

    if bench:
        def bench_pipe(fn, batch: int = 8, reps: int = 5) -> float:
            for _ in range(2):
                mx.eval(*[fn() for _ in range(batch)])
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                mx.eval(*[fn() for _ in range(batch)])
                ts.append((time.perf_counter() - t0) * 1e3 / batch)
            return float(np.median(ts))

        rw = mx.array(rng.normal(0.0, 0.05, size=(256, 2304)).astype(np.float32))
        rb = mx.zeros((256,), dtype=mx.float32)
        mx.eval(rw, rb)
        for N in (128, 256, 512, 2048, 4096):
            x = mx.array(rng.normal(0.0, 0.5, size=(1, N, 2304)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
            b_sz = 12 if N <= 512 else 4
            os.environ["MLX_OMARCHY_MOE_ROUTER_COOPMAT"] = "0"
            t_old = bench_pipe(lambda: mx.fast.inkling_moe_router(x, rw, rb, 8, 1.0, 1e-6), batch=b_sz)
            os.environ.pop("MLX_OMARCHY_MOE_ROUTER_COOPMAT", None)
            t_new = bench_pipe(lambda: mx.fast.inkling_moe_router(x, rw, rb, 8, 1.0, 1e-6), batch=b_sz)
            print(
                f"BENCH MoeRouter_256x2304_N{N:<4d}: scalar_tile={t_old:.3f}ms -> coopmat={t_new:.3f}ms ({t_old/t_new:.2f}x)",
                flush=True,
            )

    print("ALL_WAVE7A_ROUTER_COOPMAT_PASS", flush=True)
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
