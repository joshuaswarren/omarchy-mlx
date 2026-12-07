#!/usr/bin/env python3
"""Q-major vec4 depth-attention grid A/B: one wheel, env-interleaved arms.

Arm A pins the (N, Q, 1) grid (MLX_OMARCHY_INKLING_DEPTH_QMAJOR=0). Arm B
takes the q-major (N * Q, 1, 1) default. The env is read at dispatch, so both
arms run in one process, alternating per sample. Each row prints the SHA-256
of both arms' output bytes (they must match) and the median ms per call.

The run refuses to print numbers unless scripts/mlx_provenance.py verifies
the loaded binaries against the installed wheel. It also prints hwmon
temperatures and load before and after, a dispatch trace of one call per arm
(child process under MLX_OMARCHY_TRACE_DISPATCH=1), and a fresh-process
Vulkan device reopen.

    VK_ICD_FILENAMES=... python3 depth_qmajor_ab.py
"""
import glob
import hashlib
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line  # noqa: E402

ENV = "MLX_OMARCHY_INKLING_DEPTH_QMAJOR"
D = 2304
# (op, K, N, Q): Q=3 is the full-attention layer's q/k/v input, Q=4 the looped
# MessageInput. N=1 is decode (grid unchanged), N=8 an MTP verify, N>=512
# prefill chunks.
SHAPES = [
    ("norm", 8, 1, 3),
    ("norm", 8, 8, 3),
    ("norm", 4, 512, 3),
    ("norm", 8, 512, 3),
    ("norm", 4, 2048, 3),
    ("norm", 8, 2048, 3),
    ("norm", 8, 8192, 3),
    ("plain", 8, 2048, 4),
    ("plain", 8, 8192, 4),
]
TRACE_SHAPES = [("norm", 8, 2048, 3), ("plain", 8, 2048, 4)]
SAMPLES = 7
MARK = "depth-qmajor-trace"
REOPEN = ("import mlx.core as mx\n"
          "a = mx.ones((4, 64), dtype=mx.bfloat16)\n"
          "b = mx.ones((64, 4), dtype=mx.bfloat16)\n"
          "c = a @ b\n"
          "mx.eval(c)\n"
          "mx.synchronize()\n"
          "print(f'REOPEN_OK mx={mx.__version__} val={float(c[0, 0].item())}')\n")


def call(op, blocks, partial, queries, nw, scale):
    if op == "norm":
        return mx.fast.depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6)
    return mx.fast.depth_attention(blocks, partial, queries, scale)


def inputs(op, k, n, q):
    rng = np.random.default_rng(1207)
    blocks = mx.array(rng.standard_normal((k, 1, n, D)).astype(np.float32))
    partial = mx.array(rng.standard_normal((1, n, D)).astype(np.float32))
    queries = mx.array(rng.standard_normal((q, D)).astype(np.float32))
    nw = mx.array(rng.standard_normal((q, D)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(blocks, partial, queries, nw)
    return (op, blocks, partial, queries, nw, D ** -0.5)


def set_arm(arm):
    if arm == "A":
        os.environ[ENV] = "0"
    else:
        os.environ.pop(ENV, None)


def timed(args, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        out = call(*args)
        mx.eval(out)
    return (time.perf_counter() - t0) / reps * 1e3, out


def digest(out):
    raw = out.view(mx.uint16) if out.dtype == mx.bfloat16 else out
    return hashlib.sha256(np.array(raw).tobytes()).hexdigest()[:16]


def thermal():
    temps = []
    for path in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
        try:
            temps.append(int(Path(path).read_text()) / 1000.0)
        except (OSError, ValueError):
            continue
    load = " ".join(f"{v:.2f}" for v in os.getloadavg())
    if not temps:
        return f"hwmon=unavailable load={load}"
    return f"hwmon_max={max(temps):.1f}C hwmon_mean={statistics.mean(temps):.1f}C sensors={len(temps)} load={load}"


def trace_one(op, k, n, q, arm):
    set_arm(arm)
    args = inputs(op, k, n, q)
    print(f"{MARK} begin", file=sys.stderr, flush=True)
    mx.eval(call(*args))
    mx.synchronize()
    print(f"{MARK} end", file=sys.stderr, flush=True)


def dispatch_trace(op, k, n, q, arm):
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    proc = subprocess.run(
        [sys.executable, __file__, "--trace-one", op, str(k), str(n), str(q), arm],
        env=env, capture_output=True, text=True, timeout=600, check=False)
    inside, keep = [], False
    for line in proc.stderr.splitlines():
        if line == f"{MARK} begin":
            keep = True
        elif line == f"{MARK} end":
            keep = False
        elif keep and line.startswith("[rtmod] DISPATCH"):
            inside.append(line.removeprefix("[rtmod] DISPATCH ").strip())
    return proc.returncode, inside


def main():
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if prov["verified"] != "match":
        sys.exit(f"provenance refusal: {prov.get('mismatch')}")
    print(f"thermal before: {thermal()}", flush=True)
    print(f"mlx {mx.__version__}  env {ENV} (A=0 pinned (N,Q) grid, B=unset q-major)")
    print(f"{'op':5s} {'K':>2s} {'N':>5s} {'Q':>2s} {'A_ms':>8s} {'B_ms':>8s} {'B/A':>6s} "
          f"{'digA':>16s} {'digB':>16s} match")
    for op, k, n, q in SHAPES:
        args = inputs(op, k, n, q)
        reps = 200 if n <= 8 else (20 if n <= 2048 else 5)
        a_ms, b_ms, dig = [], [], {}
        for sample in range(SAMPLES + 1):
            for arm, times in (("A", a_ms), ("B", b_ms)):
                set_arm(arm)
                ms, out = timed(args, reps)
                if sample == 0:
                    dig[arm] = digest(out)  # sample 0 is the warmup
                else:
                    times.append(ms)
        os.environ.pop(ENV, None)
        a, b = statistics.median(a_ms), statistics.median(b_ms)
        same = "SAME" if dig["A"] == dig["B"] else "DIFF"
        print(f"{op:5s} {k:2d} {n:5d} {q:2d} {a:8.4f} {b:8.4f} {b / a:6.3f} "
              f"{dig['A']:>16s} {dig['B']:>16s} {same}", flush=True)
    print(f"thermal after: {thermal()}", flush=True)
    for op, k, n, q in TRACE_SHAPES:
        for arm in ("A", "B"):
            rc, lines = dispatch_trace(op, k, n, q, arm)
            print(f"trace {op} K={k} N={n} Q={q} arm={arm} rc={rc} gpu_dispatches={len(lines)}: "
                  + " | ".join(lines), flush=True)
    reopen = subprocess.run([sys.executable, "-c", REOPEN], capture_output=True, text=True,
                            timeout=300, check=False)
    print(f"vulkan reopen: rc={reopen.returncode} {reopen.stdout.strip() or reopen.stderr.strip()[-300:]}")


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--trace-one":
        trace_one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        main()
