#!/usr/bin/env python3
"""Contract, 0-ULP bit-exact parity (vs q_len=1 and independent float64 NumPy ref),
and pipelined microbench for Wave 6D multi-row affine-q8 Split-K SDPA
(1 <= q_len <= 64 in bounded row batches, 2D sinks, per-row additive bf16
mask, zero K/V dequantize).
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
    p1 = (REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
    patch = (REPO / "patches/mlx-fast-quantized-sdpa-decode.patch").read_text()

    assert "uint q_row = gl_WorkGroupID.z;" in p1, "P1 must index q_row from gl_WorkGroupID.z"
    assert "q_row * params.aux_size" in p1, "P1 must advance query by q_row * aux_size"
    assert "q_row * params.dims" in p1, "P1 must advance mask by q_row * dims"
    assert "q_row * params.matrix_m + head" in p1, "P1 must stride scratch by q_row * heads"
    assert "q_len >= 1 && q_len <= 64" in prims, (
        "primitives.cpp must admit chunked q_len in [1, 64]"
    )
    assert "for (int64_t row0 = 0; row0 < q_len; row0 += row_batch)" in prims, (
        "quantized Split-K must advance by its selected scratch batch"
    )
    assert "multi-row/hd256 requires Split-K q4/q8 capabilities" in prims, (
        "primitives.cpp must fail closed on non-admitted multi-row calls"
    )
    assert "q_len >= 2 && q_len <= 64" in patch, (
        "fast.cpp patch must admit q_len in [2, 64]"
    )
    print("WAVE6D_Q8_SDPA_MULTITOKEN_CONTRACT_OK", flush=True)


def run_runtime_parity(bench: bool, require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(123)
    scale = 1.0 / math.sqrt(128.0)

    # Parity cases: Inkling 24Q/8KV (rep=3), Ergo 32Q/8KV (rep=4), 24Q/3KV (rep=8), plus 1D/2D sinks & broadcast/per-row mask
    cases = [
        ("q2_r3_k129_2dsinks", 2, 129, 24, 8, True, True),
        ("q4_r3_k513_2dsinks", 4, 513, 24, 8, True, True),
        ("q2_r8_k257_bcastmask", 2, 257, 24, 3, False, True),
        ("q8_r4_k384_ergo_nosinks", 8, 384, 32, 8, True, False),
        ("q3_r1_k64_allmasked_tail", 3, 64, 8, 8, True, True),
        ("q9_r4_k513_chunked_2dsinks", 9, 513, 32, 8, True, True),
        ("q12_r3_k257_chunked_perhead", 12, 257, 24, 8, True, True),
        ("q17_r8_k1025_chunked_nosinks", 17, 1025, 24, 3, True, False),
    ]
    for name, q_len, k_len, hq, hkv, per_head_mask, use_sinks in cases:
        q = mx.array(rng.normal(0.0, 0.5, (1, hq, q_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        kf = mx.array(rng.normal(0.0, 0.5, (1, hkv, k_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        vf = mx.array(rng.normal(0.0, 0.5, (1, hkv, k_len, 128)).astype(np.float32)).astype(mx.bfloat16)
        kq, ks, kb = mx.quantize(kf, group_size=64, bits=8, mode="affine")
        vq, vs, vb = mx.quantize(vf, group_size=64, bits=8, mode="affine")
        m_heads = hq if per_head_mask else 1
        m_np = rng.normal(0.0, 0.2, (1, m_heads, q_len, k_len)).astype(np.float32)
        for qr in range(q_len):
            m_np[:, :, qr, k_len - (q_len - 1 - qr) :] = -np.inf
        mask = mx.array(m_np).astype(mx.bfloat16)
        sinks = (
            mx.array(rng.normal(0.5, 1.0, (q_len, hq)).astype(np.float32)).astype(mx.bfloat16)
            if use_sinks
            else None
        )
        mx.eval(q, kq, ks, kb, vq, vs, vb, mask)
        if sinks is not None:
            mx.eval(sinks)

        # Multi-row Split-K Q8 (default path)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q8", None)
        out_multi = mx.fast.quantized_sdpa_decode(
            q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, mask=mask, sinks=sinks
        )
        mx.eval(out_multi)

        # Per-row q_len=1 Split-K Q8 reference (must be 0-ULP bit-exact!)
        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = "1"
        rows = []
        for qr in range(q_len):
            o_r = mx.fast.quantized_sdpa_decode(
                q[:, :, qr : qr + 1, :],
                kq, ks, kb, vq, vs, vb,
                scale=scale, group_size=64, bits=8,
                mask=mask[:, :, qr : qr + 1, :],
                sinks=sinks[qr] if sinks is not None else None,
            )
            mx.eval(o_r)
            rows.append(o_r)
        ref_q1 = mx.concatenate(rows, axis=2)
        mx.eval(ref_q1)

        # Fallback (dequantize + bf16 SDPA) via MLX_OMARCHY_SDPA_SPLIT_Q8=0
        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = "0"
        out_fb = mx.fast.quantized_sdpa_decode(
            q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, mask=mask, sinks=sinks
        )
        mx.eval(out_fb)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q8", None)

        # Independent float64 NumPy reference using dequantized K/V
        kd = mx.dequantize(kq, ks, kb, group_size=64, bits=8, mode="affine").astype(mx.float32)
        vd = mx.dequantize(vq, vs, vb, group_size=64, bits=8, mode="affine").astype(mx.float32)
        mx.eval(kd, vd)
        q64 = np.asarray(q.astype(mx.float32))[0].astype(np.float64)
        k64 = np.repeat(np.asarray(kd)[0].astype(np.float64), hq // hkv, axis=0)
        v64 = np.repeat(np.asarray(vd)[0].astype(np.float64), hq // hkv, axis=0)
        m64 = np.asarray(mask.astype(mx.float32))[0].astype(np.float64)
        if m_heads == 1:
            m64 = np.broadcast_to(m64, (hq, q_len, k_len))
        scores = np.einsum("hqd,hkd->hqk", q64, k64) * scale + m64
        if sinks is not None:
            s64 = np.asarray(sinks.astype(mx.float32)).T[:, :, None].astype(np.float64)
            mx_s = np.maximum(np.max(scores, axis=-1, keepdims=True), s64)
            w64 = np.exp(scores - mx_s)
            denom = np.sum(w64, axis=-1, keepdims=True) + np.exp(s64 - mx_s)
        else:
            mx_s = np.max(scores, axis=-1, keepdims=True)
            w64 = np.exp(scores - mx_s)
            denom = np.sum(w64, axis=-1, keepdims=True)
        ref_f64 = np.einsum("hqk,hkd->hqd", w64 / denom, v64)

        diff_q1 = float(mx.max(mx.abs(out_multi.astype(mx.float32) - ref_q1.astype(mx.float32))).item())
        diff_fb = float(mx.max(mx.abs(out_multi.astype(mx.float32) - out_fb.astype(mx.float32))).item())
        diff_f64 = float(np.max(np.abs(np.asarray(out_multi.astype(mx.float32))[0] - ref_f64)))
        assert diff_q1 == 0.0, f"{name}: diff_q1={diff_q1} != 0.0"
        assert diff_fb <= 2e-3, f"{name}: diff_fb={diff_fb}"
        assert diff_f64 <= 5e-3, f"{name}: diff_f64={diff_f64}"
        print(
            f"q8_split_multi {name:<26s}: vs_q1={diff_q1:.2e} vs_fb={diff_fb:.2e} vs_f64={diff_f64:.2e}",
            flush=True,
        )

    if bench:
        def bench_pipe(fn, batch: int = 20, reps: int = 5) -> float:
            for _ in range(2):
                mx.eval(*[fn() for _ in range(batch)])
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                mx.eval(*[fn() for _ in range(batch)])
                ts.append((time.perf_counter() - t0) * 1e3 / batch)
            return float(np.median(ts))

        # Inkling 24Q/8KV q_len=2,4 across K=128..32768 vs dequantize+bf16 SDPA fallback
        for ql in (2, 4):
            for k_len in (128, 512, 2048, 8192, 32768):
                q = mx.zeros((1, 24, ql, 128), dtype=mx.bfloat16)
                kf = mx.zeros((1, 8, k_len, 128), dtype=mx.bfloat16)
                vf = mx.zeros((1, 8, k_len, 128), dtype=mx.bfloat16)
                kq, ks, kb = mx.quantize(kf, group_size=64, bits=8, mode="affine")
                vq, vs, vb = mx.quantize(vf, group_size=64, bits=8, mode="affine")
                mask = mx.zeros((1, 24, ql, k_len), dtype=mx.bfloat16)
                sinks = mx.zeros((ql, 24), dtype=mx.bfloat16)
                mx.eval(q, kq, ks, kb, vq, vs, vb, mask, sinks)
                b_sz = 20 if k_len <= 2048 else (8 if k_len <= 8192 else 4)
                os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = "0"
                t_fb = bench_pipe(
                    lambda: mx.fast.quantized_sdpa_decode(
                        q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, mask=mask, sinks=sinks
                    ),
                    batch=b_sz,
                )
                os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q8", None)
                t_q8 = bench_pipe(
                    lambda: mx.fast.quantized_sdpa_decode(
                        q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, mask=mask, sinks=sinks
                    ),
                    batch=b_sz,
                )
                print(
                    f"BENCH Q8_SDPA_24x8_q{ql}_K{k_len:<5d}: deq+bf16={t_fb:.3f}ms -> q8_split={t_q8:.3f}ms ({t_fb/t_q8:.2f}x)",
                    flush=True,
                )

    print("ALL_WAVE6D_Q8_SDPA_MULTITOKEN_PASS", flush=True)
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
