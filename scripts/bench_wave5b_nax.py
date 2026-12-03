#!/usr/bin/env python3
"""Wave 5B NAX prefill v2 microbench: MLX_OMARCHY_NAX_V2=0 (v1) vs default (v2 128x128x32)."""
from __future__ import annotations

import os
import pathlib
import sys
import time
import numpy as np
import mlx.core as mx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mlx_provenance


def bench_gather_qmm(label: str, rows: int, K: int, N: int, E: int, mode: str, top_k: int = 8, iters: int = 8) -> None:
    mx.random.seed(42)
    bits = 8 if mode == "mxfp8" else 4
    gs = 16 if mode == "nvfp4" else 32
    x = (mx.random.normal((rows // top_k, 1, K), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
    # Chunk expert generation to stay well under Vulkan 2 GiB maxStorageBufferRange (<= 512 MiB/chunk).
    w_chunks, sc_chunks = [], []
    chunk_e = max(1, min(E, (512 * 1024 * 1024) // max(1, N * K * 4)))
    for e0 in range(0, E, chunk_e):
        ce = min(chunk_e, E - e0)
        wf = (mx.random.normal((ce, N, K), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
        wc, scc = mx.quantize(wf, group_size=gs, bits=bits, mode=mode)
        mx.eval(wc, scc)
        w_chunks.append(wc)
        sc_chunks.append(scc)
    w = mx.concatenate(w_chunks, axis=0)
    sc = mx.concatenate(sc_chunks, axis=0)
    lhs = (mx.arange(rows, dtype=mx.uint32) // top_k)
    rhs = mx.sort(mx.random.randint(0, E, (rows,)).astype(mx.uint32))
    mx.eval(x, w, sc, lhs, rhs)

    def run(v2_mode: str):
        os.environ["MLX_OMARCHY_NAX_V2"] = v2_mode
        out = mx.gather_qmm(
            x, w, sc, None, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=True
        )
        mx.eval(out)
        return out

    ref = run("0")
    flops = 2.0 * rows * N * K
    parts = []
    for m in ("0", "1"):
        out = run(m)
        diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
        for _ in range(2):
            run(m)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            run(m)
            ts.append((time.perf_counter() - t0) * 1e3)
        ms = float(np.median(ts))
        tflops = flops / (ms * 1e-3) / 1e12
        parts.append(f"V2={m}: {ms:.2f}ms ({tflops:.1f}TF, d={diff:.3g})")
    print(f"GQMM {label:22s} | " + " | ".join(parts), flush=True)


def bench_qmm(label: str, M: int, K: int, N: int, bits: int = 4, gs: int = 64, iters: int = 10) -> None:
    mx.random.seed(43)
    x = (mx.random.normal((M, K), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
    wf = (mx.random.normal((N, K), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
    w, sc, bi = mx.quantize(wf, group_size=gs, bits=bits, mode="affine")
    mx.eval(x, w, sc, bi)

    def run(v2_mode: str):
        os.environ["MLX_OMARCHY_NAX_V2"] = v2_mode
        out = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits, mode="affine")
        mx.eval(out)
        return out

    ref = run("0")
    flops = 2.0 * M * N * K
    parts = []
    for m in ("0", "1"):
        out = run(m)
        diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
        for _ in range(2):
            run(m)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            run(m)
            ts.append((time.perf_counter() - t0) * 1e3)
        ms = float(np.median(ts))
        tflops = flops / (ms * 1e-3) / 1e12
        parts.append(f"V2={m}: {ms:.2f}ms ({tflops:.1f}TF, d={diff:.3g})")
    print(f"QMM  {label:22s} | " + " | ".join(parts), flush=True)


def main() -> int:
    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    bench_gather_qmm("Ink_w13_NVFP4_L512", 512 * 8, 2304, 2048, 128, "nvfp4")
    bench_gather_qmm("Ink_w2_NVFP4_L512", 512 * 8, 1024, 2304, 128, "nvfp4")
    bench_gather_qmm("Ink_w13_NVFP4_L6615", 6616 * 8, 2304, 2048, 128, "nvfp4", iters=5)
    bench_gather_qmm("Ink_w2_NVFP4_L6615", 6616 * 8, 1024, 2304, 128, "nvfp4", iters=5)
    bench_gather_qmm("Ergo_fc1_MXFP4_L512", 512 * 4, 2880, 5760, 32, "mxfp4", top_k=4)
    bench_gather_qmm("Ergo_fc2_MXFP4_L512", 512 * 4, 2880, 2880, 32, "mxfp4", top_k=4)
    bench_gather_qmm("RaggedN_NVFP4_L128", 128 * 8, 1024, 2112, 16, "nvfp4", top_k=8)
    bench_gather_qmm("MXFP8_L128", 128 * 8, 1024, 2048, 16, "mxfp8", top_k=8)
    bench_qmm("Ink_Q4_L512_2304x3072", 512, 2304, 3072, bits=4, gs=64)
    bench_qmm("Ink_Q4_L6615_2304x3072", 6615, 2304, 3072, bits=4, gs=64, iters=6)
    bench_qmm("Ink_Q4_L6615_2304x4608", 6615, 2304, 4608, bits=4, gs=64, iters=6)
    bench_qmm("Ink_Q8_L6615_2304x2304", 6615, 2304, 2304, bits=8, gs=64, iters=6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
