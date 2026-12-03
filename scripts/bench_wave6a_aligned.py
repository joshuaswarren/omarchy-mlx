#!/usr/bin/env python3
"""Wave 6A M5 Max expert-aligned GatherQmm benchmark + 0-ULP parity check."""
from __future__ import annotations

import os
import pathlib
import sys
import time
import numpy as np
import mlx.core as mx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mlx_provenance


def bench_case(label: str, rows: int, K: int, N: int, E: int, mode: str, top_k: int = 8, iters: int = 8) -> None:
    mx.random.seed(42)
    bits = 8 if mode == "mxfp8" else 4
    gs = 16 if mode == "nvfp4" else 32
    x = (mx.random.normal((rows // top_k, 1, K), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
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

    def run(mode_val: str | None):
        if mode_val is None:
            os.environ.pop("MLX_OMARCHY_GQMM_ALIGNED", None)
        else:
            os.environ["MLX_OMARCHY_GQMM_ALIGNED"] = mode_val
        out = mx.gather_qmm(
            x, w, sc, None, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=True,
        )
        mx.eval(out)
        return out

    ref = run("0")
    flops = 2.0 * rows * N * K
    parts = []
    for name, mv in [("unaligned", "0"), ("m32", "32"), ("m128", "128"), ("auto", None)]:
        out = run(mv)
        diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
        for _ in range(2):
            run(mv)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            run(mv)
            ts.append((time.perf_counter() - t0) * 1e3)
        ms = float(np.median(ts))
        tflops = flops / (ms * 1e-3) / 1e12
        parts.append(f"{name}={ms:.2f}ms({tflops:.1f}TF,d={diff:.2g})")
    os.environ.pop("MLX_OMARCHY_GQMM_ALIGNED", None)
    print(f"WAVE6A {label:24s} | " + " | ".join(parts), flush=True)


def main() -> int:
    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    # Inkling-2-Mini real expert counts (E=256, k=8): avg 16 rows/expert at L=512!
    bench_case("Ink_w13_E256_L512", 512 * 8, 2304, 1536, 256, "nvfp4")
    bench_case("Ink_w2_E256_L512", 512 * 8, 768, 2304, 256, "nvfp4")
    bench_case("Ink_w13_E256_L1024", 1024 * 8, 2304, 1536, 256, "nvfp4")
    bench_case("Ink_w13_E256_L6615", 6616 * 8, 2304, 1536, 256, "nvfp4", iters=5)
    bench_case("Ergo_fc1_E128_L512", 512 * 4, 2880, 2880, 128, "mxfp4", top_k=4)
    bench_case("MXFP8_E64_L512", 512 * 8, 1024, 2048, 64, "mxfp8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
