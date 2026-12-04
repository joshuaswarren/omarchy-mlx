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
import threading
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
    N, K, gs = 4096, 4096, 64
    nmat, nx = 8, 16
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
    gm = 3072
    a = mx.random.normal(shape=(gm, gm))
    bs = [mx.random.normal(shape=(gm, gm)) for _ in range(3)]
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

    def cpu_only():
        mx.eval(*cpu_work(w_q4, scales, biases, xs))
        mx.synchronize(mx.cpu)

    def gpu_only():
        mx.eval(*gpu_work(a, bs))
        mx.synchronize(mx.gpu)

    def serial_leg():
        cpu_only()
        gpu_only()

    cpu_t = timed(cpu_only)
    gpu_t = timed(gpu_only)
    serial = timed(serial_leg)

    # CPU-stream ops evaluate on the calling thread, so true concurrency
    # needs the CPU leg submitted from a worker thread while the main
    # thread submits + syncs the GPU leg. The worker is a persistent
    # daemon: on this wheel the GPU CommandEncoder is thread-local and
    # its destructor crashes on thread exit (libmlx ~CommandEncoder ->
    # synchronize -> commit under __call_tls_dtors). A daemon thread that
    # never exits sidesteps the TLS dtor entirely.
    import queue
    requests = queue.Queue()

    def cpu_worker():
        while True:
            done, box = requests.get()
            try:
                c = cpu_work(w_q4, scales, biases, xs)
                mx.eval(*c)
                mx.synchronize(mx.cpu)
            except Exception as e:
                box.append(e)
            done.set()

    worker = threading.Thread(target=cpu_worker, daemon=True)
    worker.start()

    def concur():
        box = []
        done = threading.Event()
        requests.put((done, box))
        g = gpu_work(a, bs)
        mx.eval(*g)
        mx.synchronize(mx.gpu)
        done.wait()
        if box:
            raise box[0]

    concurrent = timed(concur)

    qmm_flops = nmat * nx * 2 * N * K
    gemm_flops = len(bs) * 2 * gm ** 3
    rpt = {"cpu_only_s": cpu_t, "gpu_only_s": gpu_t,
           "serial_s": serial, "concurrent_s": concurrent,
           "overlap_gain": serial / concurrent if concurrent else None,
           "cpu_gflops": qmm_flops / cpu_t / 1e9 if cpu_t else None,
           "gpu_gflops": gemm_flops / gpu_t / 1e9 if gpu_t else None,
           "concurrent_gflops_total": (qmm_flops + gemm_flops) / concurrent / 1e9 if concurrent else None,
           "iters": args.iters, "n_cpu_qmm": nmat * nx, "n_gpu_gemm": len(bs)}
    print(json.dumps(rpt, indent=2))
    with open(args.report, "w") as f:
        json.dump(rpt, f)


if __name__ == "__main__":
    main()
