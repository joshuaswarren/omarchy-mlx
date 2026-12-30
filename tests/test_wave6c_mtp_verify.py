#!/usr/bin/env python3
"""Contract, 0-ULP bit-exact parity (vs T=1 and float64 NumPy ref), and pipelined
microbench for Wave 6C MTP T=2..4 verify cliff fixes:
1. QmmVecQ8G64Batch4BF16 (256-lane uvec2 affine Q8 g64 GEMV for B in 2..4)
2. InklingMoeRouterScoresBatchSg32F32 (128-lane weight-sharing router scores for N in 2..4)
3. InklingMessageGatePreDownBatchBF16 (weight-sharing pre_down for N in 2..4, grid=(R,1,1))
4. SdpaDecodeSplitMs multi-row extension (q_len in 1..8, k_len >= 32, 2D sinks, per-row mask)
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def run_contract_checks() -> None:
    for rel in (
        "overlay/mlx/backend/omarchy/shaders/qmm_vec_q8_batch.comp",
        "overlay/mlx/backend/omarchy/shaders/inkling_moe_router_scores_batch.comp",
        "overlay/mlx/backend/omarchy/shaders/inkling_message_gate_pre_down_batch.comp",
    ):
        assert (REPO / rel).exists(), f"missing {rel}"

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    for target, enum_name, needs_sg32 in (
        ("qmm_vec_q8_g64_batch4_bf16", "QmmVecQ8G64Batch4BF16", True),
        ("inkling_moe_router_scores_batch_sg32_f32", "InklingMoeRouterScoresBatchSg32F32", True),
        ("inkling_message_gate_pre_down_batch_bf16", "InklingMessageGatePreDownBatchBF16", False),
    ):
        assert target in cmake, f"missing CMake target {target}"
        assert enum_name in compute_h, f"missing enum {enum_name}"
        min_refs = 2 if needs_sg32 else 1
        assert compute_cpp.count(f"ComputeKernel::{enum_name}") >= min_refs, (
            f"{enum_name} must appear in shader_bytes"
            + (" and kernel_subgroup32_workgroup" if needs_sg32 else "")
        )
        assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"

    assert "MLX_OMARCHY_QMV_Q8_BATCH" in prims
    assert "MLX_OMARCHY_MOE_ROUTER_BATCH" in prims
    assert "q_len >= 1 && q_len <= 64" in prims, (
        "Split-K multi-row route must admit chunked q_len in [1, 64]"
    )
    assert "for (int64_t row0 = 0; row0 < q_len; row0 += 8)" in prims, (
        "primitives.cpp must row-chunk Split-K dispatch in 8-row tiles"
    )
    print("WAVE6C_MTP_VERIFY_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool, require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(77)

    # 1. QmmVecQ8G64Batch4BF16: 0-ULP bit-exact vs M=1 Q8 GEMV + independent float64 ref
    for K, N in [(2304, 3072), (2304, 4608), (2304, 3075), (512, 1024)]:
        wf = mx.array(rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)).astype(mx.bfloat16)
        w, sc, bi = mx.quantize(wf, group_size=64, bits=8, mode="affine")
        w_deq = mx.dequantize(w, sc, bi, group_size=64, bits=8, mode="affine").astype(mx.float32)
        mx.eval(w, sc, bi, w_deq)
        w_deq_f64 = np.asarray(w_deq).astype(np.float64)

        for M in (2, 3, 4):
            x = mx.array(rng.normal(0.0, 0.5, size=(1, M, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)

            t1_rows = []
            for r in range(M):
                xr = mx.contiguous(x[:, r : r + 1, :])
                yr = mx.quantized_matmul(xr, w, sc, bi, transpose=True, group_size=64, bits=8)
                mx.eval(yr)
                t1_rows.append(yr)
            ref_t1 = mx.concatenate(t1_rows, axis=1)
            mx.eval(ref_t1)

            os.environ["MLX_OMARCHY_QMV_Q8_BATCH"] = "0"
            out_tile = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(out_tile)

            os.environ.pop("MLX_OMARCHY_QMV_Q8_BATCH", None)
            out_new = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(out_new)

            diff_t1 = float(mx.max(mx.abs(out_new.astype(mx.float32) - ref_t1.astype(mx.float32))).item())
            diff_tile = float(mx.max(mx.abs(out_new.astype(mx.float32) - out_tile.astype(mx.float32))).item())
            ref_f64 = np.asarray(x.astype(mx.float32))[0].astype(np.float64) @ w_deq_f64.T
            diff_f64 = float(np.max(np.abs(np.asarray(out_new.astype(mx.float32))[0] - ref_f64)))
            assert diff_t1 == 0.0, f"Q8Batch4 K={K} N={N} M={M}: diff_t1={diff_t1}"
            assert diff_f64 <= 5e-2, f"Q8Batch4 K={K} N={N} M={M}: diff_f64={diff_f64}"
            print(
                f"qmm_q8_g64_batch4 K={K:4d} N={N:4d} M={M}: vs_T1={diff_t1:.2e} vs_tile={diff_tile:.2e} vs_f64={diff_f64:.2e}",
                flush=True,
            )

    # 2. InklingMoeRouterScoresBatchSg32F32: 0-ULP bit-exact vs single-token split kernel + float64 ref
    E, D, top_k = 256, 2304, 8
    rw = mx.array(rng.normal(0.0, 0.05, size=(E, D)).astype(np.float32))
    rb = mx.array(rng.normal(0.0, 0.02, size=(E,)).astype(np.float32))
    mx.eval(rw, rb)
    rw64 = np.asarray(rw).astype(np.float64)
    rb64 = np.asarray(rb).astype(np.float64)
    for N in (2, 3, 4):
        x = mx.array(rng.normal(0.0, 0.5, size=(1, N, D)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x)

        os.environ["MLX_OMARCHY_MOE_ROUTER_BATCH"] = "0"
        idx_old, wt_old = mx.fast.inkling_moe_router(x, rw, rb, top_k, 1.0, 1e-6)
        mx.eval(idx_old, wt_old)

        os.environ.pop("MLX_OMARCHY_MOE_ROUTER_BATCH", None)
        idx_new, wt_new = mx.fast.inkling_moe_router(x, rw, rb, top_k, 1.0, 1e-6)
        mx.eval(idx_new, wt_new)

        assert mx.array_equal(idx_new, idx_old), f"MoeRouterBatch N={N}: idx mismatch"
        wt_diff = float(mx.max(mx.abs(wt_new - wt_old)).item())
        assert wt_diff == 0.0, f"MoeRouterBatch N={N}: wt_diff={wt_diff}"

        # Independent float64 NumPy reference
        x64 = np.asarray(x.astype(mx.float32))[0].astype(np.float64)
        logits64 = x64 @ rw64.T
        scores64 = 1.0 / (1.0 + np.exp(-logits64))
        sel64 = scores64 + rb64[None, :]
        top_idx64 = np.argsort(-sel64, axis=-1, kind="stable")[:, :top_k]
        top_sc64 = np.take_along_axis(scores64, top_idx64, axis=-1)
        ref_wt64 = top_sc64 / (np.sum(top_sc64, axis=-1, keepdims=True) + 1e-6)
        wt_f64 = float(np.max(np.abs(np.asarray(wt_new)[0] - ref_wt64)))
        assert wt_f64 <= 1e-5, f"MoeRouterBatch N={N}: wt_f64={wt_f64}"
        print(f"moe_router_batch N={N}: bit-exact (idx=exact, wt_diff=0.0, vs_f64={wt_f64:.2e})", flush=True)

    # 3. InklingMessageGatePreDownBatchBF16: 0-ULP bit-exact vs row kernel + float64 ref
    for N in (2, 3, 4):
        D_mg, R_mg = 2304, 64
        h = mx.array(rng.normal(0.0, 0.5, size=(1, N, D_mg)).astype(np.float32))
        msg = mx.array(rng.normal(0.0, 0.5, size=(1, N, D_mg)).astype(np.float32))
        dw = mx.array(rng.normal(0.0, 0.05, size=(R_mg, 2 * D_mg)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(h, msg, dw)

        os.environ["MLX_OMARCHY_MG_PREDOWN"] = "row"
        out_row = mx.fast.inkling_message_gate_pre_down(h, msg, dw, 1e-6)
        mx.eval(out_row)

        os.environ["MLX_OMARCHY_MG_PREDOWN"] = "batch"
        out_batch = mx.fast.inkling_message_gate_pre_down(h, msg, dw, 1e-6)
        mx.eval(out_batch)
        os.environ.pop("MLX_OMARCHY_MG_PREDOWN", None)

        diff = float(mx.max(mx.abs(out_batch.astype(mx.float32) - out_row.astype(mx.float32))).item())
        h_np = np.asarray(h)[0].astype(np.float64)
        m_np = np.asarray(msg)[0].astype(np.float64)
        dw_np = np.asarray(dw.astype(mx.float32)).astype(np.float64)
        hn = h_np / np.sqrt(np.mean(h_np * h_np, axis=-1, keepdims=True) + 1e-6)
        mn = m_np / np.sqrt(np.mean(m_np * m_np, axis=-1, keepdims=True) + 1e-6)
        ref_mg = np.concatenate([hn, mn], axis=-1) @ dw_np.T
        diff_f64 = float(np.max(np.abs(np.asarray(out_batch.astype(mx.float32))[0] - ref_mg)))
        assert diff == 0.0, f"MsgGatePreDownBatch N={N}: diff={diff} != 0.0"
        assert diff_f64 <= 5e-2, f"MsgGatePreDownBatch N={N}: diff_f64={diff_f64}"
        print(f"msg_gate_pre_down_batch N={N}: bit-exact (diff=0.0, vs_f64={diff_f64:.2e})", flush=True)

    # 4. SdpaDecodeSplitMs multi-row (q_len in {2, 4, 8, 9, 12}, k_len >= 32,
    #    2D sinks, per-row mask; q_len > 8 exercises the 8-row chunked dispatch)
    scale = 1.0 / math.sqrt(128.0)
    for q_len, k_len, hq, hkv in [
        (2, 32, 24, 8), (2, 129, 24, 8), (4, 513, 24, 3), (8, 256, 32, 8),
        (9, 129, 24, 8), (12, 513, 24, 3),
    ]:
        q = mx.array(rng.normal(0.0, 0.5, size=(1, hq, q_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        k = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, k_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, k_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        m_np = rng.normal(0.0, 0.2, size=(1, hq, q_len, k_len)).astype(np.float32)
        for qr in range(q_len):
            m_np[:, :, qr, k_len - (q_len - 1 - qr) :] = -np.inf
        mask = mx.array(m_np).astype(mx.bfloat16)
        sinks = mx.array(rng.normal(0.5, 1.0, size=(q_len, hq)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(q, k, v, mask, sinks)

        # Default path (SplitMs at k_len >= 32) vs per-row q_len=1 default path (0-ULP bit-exact!)
        out_multi = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        mx.eval(out_multi)
        per_row = []
        for qr in range(q_len):
            o_r = mx.fast.scaled_dot_product_attention(
                q[:, :, qr : qr + 1, :], k, v, scale=scale,
                mask=mask[:, :, qr : qr + 1, :], sinks=sinks[qr],
            )
            mx.eval(o_r)
            per_row.append(o_r)
        ref_per_row = mx.concatenate(per_row, axis=2)
        mx.eval(ref_per_row)

        os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = "0"
        out_online = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
        mx.eval(out_online)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_MS", None)

        q64 = np.asarray(q.astype(mx.float32))[0].astype(np.float64)
        k64 = np.repeat(np.asarray(k.astype(mx.float32))[0].astype(np.float64), hq // hkv, axis=0)
        v64 = np.repeat(np.asarray(v.astype(mx.float32))[0].astype(np.float64), hq // hkv, axis=0)
        m64 = np.asarray(mask.astype(mx.float32))[0].astype(np.float64)
        s64 = np.asarray(sinks.astype(mx.float32)).T[:, :, None].astype(np.float64)
        scores = np.einsum("hqd,hkd->hqk", q64, k64) * scale + m64
        mx_s = np.maximum(np.max(scores, axis=-1, keepdims=True), s64)
        w64 = np.exp(scores - mx_s)
        denom = np.sum(w64, axis=-1, keepdims=True) + np.exp(s64 - mx_s)
        ref_sdpa = np.einsum("hqk,hkd->hqd", w64 / denom, v64)

        diff_q1 = float(mx.max(mx.abs(out_multi.astype(mx.float32) - ref_per_row.astype(mx.float32))).item())
        diff_online = float(mx.max(mx.abs(out_multi.astype(mx.float32) - out_online.astype(mx.float32))).item())
        diff_f64 = float(np.max(np.abs(np.asarray(out_multi.astype(mx.float32))[0] - ref_sdpa)))
        assert diff_q1 == 0.0, f"SdpaSplitMs q_len={q_len} K={k_len}: diff_q1={diff_q1}"
        assert diff_online <= 1e-3, f"SdpaSplitMs q_len={q_len} K={k_len}: diff_online={diff_online}"
        assert diff_f64 <= 5e-3, f"SdpaSplitMs q_len={q_len} K={k_len}: diff_f64={diff_f64}"
        print(
            f"sdpa_split_ms q={q_len} K={k_len:3d} ({hq}/{hkv}): vs_q1={diff_q1:.2e} vs_online={diff_online:.2e} vs_f64={diff_f64:.2e}",
            flush=True,
        )

    if bench:
        def bench_pipe(fn, batch: int = 30, reps: int = 5) -> float:
            for _ in range(2):
                mx.eval(*[fn() for _ in range(batch)])
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                mx.eval(*[fn() for _ in range(batch)])
                ts.append((time.perf_counter() - t0) * 1e3 / batch)
            return float(np.median(ts))

        # Bench 1: QMM Q8 g64 (4608 and 32768 lm_head proxy)
        for N in (4608, 32768):
            wf = mx.array(rng.normal(0.0, 0.05, size=(N, 2304)).astype(np.float32)).astype(mx.bfloat16)
            w, sc, bi = mx.quantize(wf, group_size=64, bits=8, mode="affine")
            mx.eval(w, sc, bi)
            b_sz = 30 if N == 4608 else 8
            for M in (2, 4):
                x = mx.array(rng.normal(0.0, 0.5, size=(1, M, 2304)).astype(np.float32)).astype(mx.bfloat16)
                mx.eval(x)
                os.environ["MLX_OMARCHY_QMV_Q8_BATCH"] = "0"
                t_old = bench_pipe(lambda: mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8), batch=b_sz)
                os.environ.pop("MLX_OMARCHY_QMV_Q8_BATCH", None)
                t_new = bench_pipe(lambda: mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8), batch=b_sz)
                print(f"BENCH QMM_Q8_2304x{N:<5d}_M{M}: tile={t_old:.3f}ms -> batch={t_new:.3f}ms ({t_old/t_new:.2f}x)", flush=True)

        # Bench 2: MoeRouter (E=256, D=2304, N=2,4)
        for N in (2, 4):
            x = mx.array(rng.normal(0.0, 0.5, size=(1, N, 2304)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
            os.environ["MLX_OMARCHY_MOE_ROUTER_BATCH"] = "0"
            t_old = bench_pipe(lambda: mx.fast.inkling_moe_router(x, rw, rb, 8, 1.0, 1e-6), batch=40)
            os.environ.pop("MLX_OMARCHY_MOE_ROUTER_BATCH", None)
            t_new = bench_pipe(lambda: mx.fast.inkling_moe_router(x, rw, rb, 8, 1.0, 1e-6), batch=40)
            print(f"BENCH MoeRouter_256x2304_N{N}: old={t_old:.3f}ms -> batch={t_new:.3f}ms ({t_old/t_new:.2f}x)", flush=True)

        # Bench 3: MsgGatePreDown (row vs batch, N=2,4)
        dw = mx.array(rng.normal(0.0, 0.05, size=(64, 4608)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(dw)
        for N in (2, 4):
            h = mx.zeros((1, N, 2304), dtype=mx.float32)
            msg = mx.zeros((1, N, 2304), dtype=mx.float32)
            mx.eval(h, msg)
            os.environ["MLX_OMARCHY_MG_PREDOWN"] = "row"
            t_row = bench_pipe(lambda: mx.fast.inkling_message_gate_pre_down(h, msg, dw, 1e-6), batch=50)
            os.environ["MLX_OMARCHY_MG_PREDOWN"] = "batch"
            t_batch = bench_pipe(lambda: mx.fast.inkling_message_gate_pre_down(h, msg, dw, 1e-6), batch=50)
            os.environ.pop("MLX_OMARCHY_MG_PREDOWN", None)
            print(f"BENCH MsgGatePreDown_N{N}    : row={t_row:.3f}ms -> batch={t_batch:.3f}ms ({t_row/t_batch:.2f}x)", flush=True)

        # Bench 4: SDPA Inkling 24Q/8KV across q=1,2,4 and K=32,64,256,512,2048,8192
        for ql in (1, 2, 4):
            for k_len in (32, 64, 256, 512, 2048, 8192):
                q = mx.zeros((1, 24, ql, 128), dtype=mx.bfloat16)
                k = mx.zeros((1, 8, k_len, 128), dtype=mx.bfloat16)
                v = mx.zeros((1, 8, k_len, 128), dtype=mx.bfloat16)
                mask = mx.zeros((1, 24, ql, k_len), dtype=mx.bfloat16)
                sinks = mx.zeros((24,) if ql == 1 else (ql, 24), dtype=mx.bfloat16)
                mx.eval(q, k, v, mask, sinks)
                b_sz = 30 if k_len <= 512 else 12
                os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = "0"
                t_old = bench_pipe(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks), batch=b_sz)
                os.environ["MLX_OMARCHY_SDPA_SPLIT_MS"] = "1"
                t_new = bench_pipe(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks), batch=b_sz)
                os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_MS", None)
                print(f"BENCH SDPA_24x8_q{ql}_K{k_len:<4d}  : online={t_old:.3f}ms -> split={t_new:.3f}ms ({t_old/t_new:.2f}x)", flush=True)

    print("ALL_WAVE6C_MTP_VERIFY_RUNTIME_PASS", flush=True)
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
