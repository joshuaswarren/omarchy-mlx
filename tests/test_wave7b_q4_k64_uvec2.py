#!/usr/bin/env python3
"""Contract, 0-ULP parity (T=1 vs T=2..8, Multi, GatherQmm, and float64 ref),
and pipelined microbench for Wave 7B: K % 64 == 0 uvec2/2W fast path across
QmmVecQ4 (Word, Multi, SwiGLU, Batch4, Batch5..8R2S8, lm_head) and
GatherQmmQ4W2R4S8 (fixing the K=2304 / K=768 / K=1152 K%512!=0 cliff).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def run_contract_checks() -> None:
    qmm_vec = (REPO / "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp").read_text()
    gqmm_w2 = (REPO / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp").read_text()
    gqmm_wd = (REPO / "overlay/mlx/backend/omarchy/shaders/gather_qmm_word.comp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    assert "if (params.matrix_k % 64u == 0u && n % 8u == 0u && (w_base & 1u) == 0u)" in qmm_vec
    assert "for (uint p_ = lane_in_slot; p_ < pairs_per_row; p_ += 32u)" in qmm_vec
    assert "for (uint p = lane; p < pairs_per_row; p += 32u)" in gqmm_w2
    assert "if (k % 64u == 0u && n % 8u == 0u)" in gqmm_wd
    assert "(k % 64) == 0 && (n % 8) == 0 && (params.rhs_offset & 1u) == 0u" in prims
    assert prims.count("(params.matrix_k % 64u == 0u) && (params.matrix_n % 8u == 0u)") >= 2
    print("WAVE7B_Q4_K64_UVEC2_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool, require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(7077)

    # 1. Dense QmmVecQ4 T=1 vs T=2..8 (Batch4 + Batch5..8R2S8) + float64 ref
    for K, N in [
        (64, 64),
        (192, 128),
        (448, 256),
        (768, 2304),
        (1152, 2304),
        (2304, 3072),
        (2304, 1536),
        (2304, 24),
        (2304, 19),   # odd N -> 1W both T=1 and Batch
        (2048, 3072), # K % 512 == 0 regression check
    ]:
        w = mx.array(rng.normal(0.0, 0.08, (N, K)).astype(np.float32)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        w_deq64 = np.asarray(
            mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
        ).astype(np.float64)
        x8 = mx.array(rng.normal(0.0, 0.5, (1, 8, K)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(wq, sc, bi, x8)
        x8_f64 = np.asarray(x8.astype(mx.float32))[0].astype(np.float64)
        ref64 = x8_f64 @ w_deq64.T

        # Compute T=1 reference row-by-row
        t1_rows = []
        for r in range(8):
            yr = mx.quantized_matmul(
                x8[:, r : r + 1, :], wq, sc, bi, transpose=True, group_size=64, bits=4
            )
            mx.eval(yr)
            t1_rows.append(yr)
        y_t1 = mx.concatenate(t1_rows, axis=1)
        mx.eval(y_t1)
        y_t1_f32 = np.asarray(y_t1.astype(mx.float32))[0]
        err_f64 = float(np.max(np.abs(y_t1_f32 - ref64)))
        assert err_f64 <= 0.15, f"K={K} N={N}: T=1 vs f64 err={err_f64}"

        for T in (2, 4, 5, 8):
            yt = mx.quantized_matmul(
                x8[:, :T, :], wq, sc, bi, transpose=True, group_size=64, bits=4
            )
            mx.eval(yt)
            diff_t1 = float(mx.max(mx.abs(yt - y_t1[:, :T, :])).item())
            assert diff_t1 == 0.0, f"K={K} N={N} T={T}: diff vs T=1 = {diff_t1}"
        print(
            f"qmm_q4_k64 K={K:4d} N={N:4d}: T=2,4,5,8_vs_T1=0.00e+00 vs_f64={err_f64:.2e}",
            flush=True,
        )

    # 2. Multi-weight fusion (3 projections sharing x at K=2304) vs solo T=1
    x1 = mx.array(rng.normal(0.0, 0.5, (1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
    projs = []
    for Np in (3072, 1024, 1024):
        wp = mx.array(rng.normal(0.0, 0.08, (Np, 2304)).astype(np.float32)).astype(mx.bfloat16)
        projs.append(mx.quantize(wp, group_size=64, bits=4))
    mx.eval(x1, projs)
    solos = []
    for wq, sc, bi in projs:
        y = mx.quantized_matmul(x1, wq, sc, bi, transpose=True, group_size=64, bits=4)
        mx.eval(y)
        solos.append(y)
    fused = [
        mx.quantized_matmul(x1, wq, sc, bi, transpose=True, group_size=64, bits=4)
        for (wq, sc, bi) in projs
    ]
    mx.eval(*fused)
    for i, (ys, yf) in enumerate(zip(solos, fused)):
        d = float(mx.max(mx.abs(ys - yf)).item())
        assert d == 0.0, f"Multi QKV member {i} K=2304 diff vs solo = {d}"
    print("qmm_q4_k64_multi K=2304 [3072,1024,1024]: vs_solo=0.00e+00", flush=True)

    # 3. Large-N lm_head (N=65536, K=2304) vs float64 spot check + determinism
    w_lm = mx.array(rng.normal(0.0, 0.04, (65536, 2304)).astype(np.float32)).astype(mx.bfloat16)
    wq_lm, sc_lm, bi_lm = mx.quantize(w_lm, group_size=64, bits=4)
    mx.eval(wq_lm, sc_lm, bi_lm)
    y_lm1 = mx.quantized_matmul(x1, wq_lm, sc_lm, bi_lm, transpose=True, group_size=64, bits=4)
    y_lm2 = mx.quantized_matmul(x1, wq_lm, sc_lm, bi_lm, transpose=True, group_size=64, bits=4)
    mx.eval(y_lm1, y_lm2)
    assert mx.array_equal(y_lm1, y_lm2).item(), "lm_head K=2304 non-deterministic"
    # Verify first 256 cols against f64
    w_sub64 = np.asarray(
        mx.dequantize(wq_lm[:256], sc_lm[:256], bi_lm[:256], group_size=64, bits=4).astype(mx.float32)
    ).astype(np.float64)
    x1_f64 = np.asarray(x1.astype(mx.float32))[0, 0].astype(np.float64)
    lm_err = float(np.max(np.abs(np.asarray(y_lm1.astype(mx.float32))[0, 0, :256] - (x1_f64 @ w_sub64.T))))
    assert lm_err <= 0.1, f"lm_head K=2304 err={lm_err}"
    print(f"qmm_q4_k64_lmhead N=65536 K=2304: det=0.0 vs_f64={lm_err:.2e}", flush=True)

    # 4. GatherQmmQ4W2R4S8 (affine 4-bit g64) at K=768, 1152, 2304 vs dense QmmVecQ4 (0-ULP!)
    for K, N in [(768, 2304), (1152, 2304), (2304, 1536), (2304, 24)]:
        E = 8
        we = mx.array(rng.normal(0.0, 0.08, (E, N, K)).astype(np.float32)).astype(mx.bfloat16)
        wqe, sce, bie = mx.quantize(we, group_size=64, bits=4)
        xe = mx.array(rng.normal(0.0, 0.5, (1, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        idx = mx.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=mx.uint32)
        mx.eval(wqe, sce, bie, xe, idx)
        yg = mx.gather_qmm(xe, wqe, sce, bie, rhs_indices=idx, transpose=True, group_size=64, bits=4)
        mx.eval(yg)
        max_d = 0.0
        for e in range(E):
            yd = mx.quantized_matmul(
                xe[0, 0], wqe[e], sce[e], bie[e], transpose=True, group_size=64, bits=4
            )
            mx.eval(yd)
            d = float(mx.max(mx.abs(yg[0, e, 0] - yd[0])).item())
            max_d = max(max_d, d)
        assert max_d == 0.0, f"GatherQmmQ4W2 K={K} N={N}: vs dense QmmVecQ4 diff={max_d}"
        print(f"gather_qmm_q4_k64 E=8 K={K:4d} N={N:4d}: vs_dense=0.00e+00", flush=True)

    if bench:
        def bench_pipe(fn, batch: int = 16, reps: int = 5) -> float:
            for _ in range(2):
                mx.eval(*[fn() for _ in range(batch)])
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                mx.eval(*[fn() for _ in range(batch)])
                ts.append((time.perf_counter() - t0) * 1e3 / batch)
            return float(np.median(ts))

        for K, N in [(2048, 3072), (2304, 3072), (2560, 3072), (2304, 65536)]:
            w = mx.array(rng.normal(0.0, 0.08, (N, K)).astype(np.float32)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
            x = mx.array(rng.normal(0.0, 0.5, (1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(wq, sc, bi, x)
            b = 20 if N < 10000 else 6
            t = bench_pipe(
                lambda: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4),
                batch=b,
            )
            gb = N * (K // 2 + (K // 64) * 4) / t / 1e6
            print(f"BENCH QmmVecQ4_T1 N={N:5d} K={K:4d}: {t:.3f}ms ({gb:.1f} GB/s)", flush=True)

        for T in (2, 4, 5, 8):
            w = mx.array(rng.normal(0.0, 0.08, (3072, 2304)).astype(np.float32)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
            xt = mx.array(rng.normal(0.0, 0.5, (1, T, 2304)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(wq, sc, bi, xt)
            t = bench_pipe(
                lambda: mx.quantized_matmul(xt, wq, sc, bi, transpose=True, group_size=64, bits=4),
                batch=16,
            )
            print(f"BENCH QmmVecQ4_Batch N=3072 K=2304 T={T}: {t:.3f}ms", flush=True)

        for K, N in [(2304, 1536), (1152, 2304), (768, 2304)]:
            we = mx.array(rng.normal(0.0, 0.08, (16, N, K)).astype(np.float32)).astype(mx.bfloat16)
            wqe, sce, bie = mx.quantize(we, group_size=64, bits=4)
            xe = mx.array(rng.normal(0.0, 0.5, (1, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
            idx = mx.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=mx.uint32)
            mx.eval(wqe, sce, bie, xe, idx)
            t = bench_pipe(
                lambda: mx.gather_qmm(xe, wqe, sce, bie, rhs_indices=idx, transpose=True, group_size=64, bits=4),
                batch=12,
            )
            gb = 8 * N * (K // 2 + (K // 64) * 4) / t / 1e6
            print(f"BENCH GatherQmmQ4_E8 N={N:4d} K={K:4d}: {t:.3f}ms ({gb:.1f} GB/s)", flush=True)

    print("ALL_WAVE7B_Q4_K64_UVEC2_PASS", flush=True)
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
