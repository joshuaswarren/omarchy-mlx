#!/usr/bin/env python3
"""Half-2 #9046: concurrent mx.Stream(mx.cpu) SME2-qmm + GPU-stream Vulkan overlap.

Two legs over the same unified-memory weights (zero copies):
  A (serial):     all CPU-stream q4 qmm work, then all GPU-stream GEMM work.
  B (concurrent): CPU stream + GPU stream issued together, one eval each.
Overlap is proven when wall_B < wall_A while the per-stream work is identical.

Mirrors the Qwen4-35B-A3B split: decode-shaped q4 qmm on the CPU stream
(SME2 LUTI4 kernel on M6) while the GPU stream runs dense GEMMs on the same
weight memory (Vulkan).

Usage: python3 overlap_bench.py [--iters N] [--report path]
"""
import argparse
import json
import time

import mlx.core as mx


def cpu_work(w_q4, scales, biases, xs):
    with mx.stream(mx.cpu):
        out = []
        for x in xs:
            for w, sc, b in zip(w_q4, scales, biases):
                out.append(mx.quantized_matmul(x, w, sc, b, transpose=True))
        return out


def gpu_work(a, bs):
    with mx.stream(mx.gpu):
        return [a @ b for b in bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--report", default="/tmp/sme-tu/overlap_report.json")
    args = ap.parse_args()

    # CPU workload: 8 decode-shaped q4 qmm (group_size 64, K%64==0, bf16)
    # quantized_matmul(transpose=True): w is (N, K*bits/32) uint32-packed,
    # scales/biases (N, K/group_size).
    N, K, gs = 2048, 2048, 64
    nmat, nx = 8, 4
    with mx.stream(mx.cpu):
        w_q4 = [mx.random.randint(0, 16, shape=(N, K * 4 // 32),
                                  dtype=mx.uint32) for _ in range(nmat)]
        scales = [mx.random.uniform(shape=(N, K // gs)).astype(mx.bfloat16)
                  for _ in range(nmat)]
        biases = [mx.random.uniform(shape=(N, K // gs)).astype(mx.bfloat16)
                  for _ in range(nmat)]
        xs = [mx.random.normal(shape=(1, K)).astype(mx.bfloat16)
              for _ in range(nx)]
    mx.eval(w_q4, scales, biases, xs)

    # GPU workload: dense GEMMs
    gm = 4096
    a = mx.random.normal(shape=(gm, gm))
    bs = [mx.random.normal(shape=(gm, gm)) for _ in range(4)]
    has_gpu = True
    try:
        mx.eval(a, bs)
    except Exception as e:
        print("gpu unavailable:", e)
        has_gpu = False
    if not has_gpu:
        print(json.dumps({"overlap": None, "reason": "no gpu stream"}))
        return

    def timed(fn):
        fn()  # warm
        t0 = time.perf_counter()
        for _ in range(args.iters):
            fn()
        return (time.perf_counter() - t0) / args.iters

    serial = timed(lambda: (
        mx.eval(*cpu_work(w_q4, scales, biases, xs)),
        mx.eval(*gpu_work(a, bs))))

    def concur():
        c = cpu_work(w_q4, scales, biases, xs)
        g = gpu_work(a, bs)
        mx.eval(*c)
        mx.eval(*g)

    concurrent = timed(concur)

    rpt = {"serial_s": serial, "concurrent_s": concurrent,
           "overlap_gain": serial / concurrent if concurrent else None,
           "iters": args.iters, "n_cpu_qmm": nmat * nx, "n_gpu_gemm": len(bs)}
    print(json.dumps(rpt, indent=2))
    with open(args.report, "w") as f:
        json.dump(rpt, f)


if __name__ == "__main__":
    main()
