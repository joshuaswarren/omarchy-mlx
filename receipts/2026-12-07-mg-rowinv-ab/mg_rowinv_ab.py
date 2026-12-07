#!/usr/bin/env python3
"""Row-invariant message-gate batches A/B: one wheel, env-interleaved arms.

Arm A sets MLX_OMARCHY_INKLING_MG_ROWINV=0 (the earlier routes: batch4 vec4
pre-down and R64 vec2 post kernels for N = 2..4, the generic batch kernels for
N = 5..8). Arm B unsets it (N <= 8 run the N == 1 vec4 pre-down kernel once
per token and the R64 vec2 post batch kernel in groups of 4). The env is read
at dispatch, so both arms run in one process, alternating per sample in ABBA
order so drift reaches both arms alike.

The run prints, per N: the median microseconds per call of each arm for
pre-down and post, and over TRIALS random batches the number of rows whose
bits differ from that row's N == 1 result, per arm. It refuses to print
numbers unless scripts/mlx_provenance.py verifies the loaded binaries, and
it records hwmon temperatures and load before and after, a dispatch trace of
one N = 6 call per arm, and a fresh-process Vulkan device reopen.

    VK_ICD_FILENAMES=... python3 mg_rowinv_ab.py
"""
import glob
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line

ENV = "MLX_OMARCHY_INKLING_MG_ROWINV"
D = 2304
R = 64
REPS = 300
SAMPLES = 7
TRIALS = 200
MARK = "mg-rowinv-trace"
REOPEN = ("import mlx.core as mx\n"
          "a = mx.ones((4, 64), dtype=mx.bfloat16)\n"
          "b = mx.ones((64, 4), dtype=mx.bfloat16)\n"
          "c = a @ b\n"
          "mx.eval(c)\n"
          "mx.synchronize()\n"
          "print(f'REOPEN_OK mx={mx.__version__} val={float(c[0, 0].item())}')\n")


def weights(rng):
    w = mx.array((rng.standard_normal((R, 2 * D)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    wf = mx.array((rng.standard_normal((D, R)) * 0.1).astype(np.float32))
    wm = mx.array((rng.standard_normal((D, R)) * 0.1).astype(np.float32))
    mx.eval(w, wf, wm)
    return w, wf, wm


def batch(rng, scale=1.5):
    h = mx.array((rng.standard_normal((8, D)) * scale).astype(np.float32))
    # The model passes messages[..., c, :], a row stride of 4 * D.
    msg = mx.array((rng.standard_normal((8, 4, D)) * scale).astype(np.float32))[:, 3, :]
    st = mx.array(rng.standard_normal((8, R)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(h, msg, st)
    return h, msg, st


def ops(n, wts, data):
    w, wf, wm = wts
    h, msg, st = data
    pre = lambda: mx.fast.inkling_message_gate_pre_down(h[:n], msg[:n], w, 1e-6)
    post = lambda: mx.fast.inkling_message_gate_post(st[:n], wf, wm, h[:n], msg[:n])
    return pre, post


def set_arm(arm):
    if arm == "A":
        os.environ[ENV] = "0"
    else:
        os.environ.pop(ENV, None)


def timed(fn):
    t0 = time.perf_counter()
    for _ in range(REPS):
        mx.eval(fn())
    return (time.perf_counter() - t0) / REPS * 1e6


def bits(out):
    return np.array(out.view(mx.uint16)) if out.dtype == mx.bfloat16 else np.array(out).view(np.uint32)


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


def row_diffs(wts, rng):
    """{(arm, n): rows whose bits differ from N == 1} over TRIALS random batches."""
    counts = {(arm, n): [0, 0] for arm in "AB" for n in range(2, 9)}
    for _ in range(TRIALS):
        data = batch(rng, float(10 ** rng.uniform(-1, 1.5)))
        os.environ.pop(ENV, None)
        singles = []
        for i in range(8):
            h, msg, st = data
            one = (h[i:i + 1], msg[i:i + 1], st[i:i + 1])
            pre, post = ops(1, wts, one)
            p, q = pre(), post()
            mx.eval(p, q)
            singles.append((bits(p)[0], bits(q)[0]))
        for arm in "AB":
            set_arm(arm)
            for n in range(2, 9):
                pre, post = ops(n, wts, data)
                p, q = pre(), post()
                mx.eval(p, q)
                pb, qb = bits(p), bits(q)
                c = counts[(arm, n)]
                c[0] += sum(not np.array_equal(pb[i], singles[i][0]) for i in range(n))
                c[1] += sum(not np.array_equal(qb[i], singles[i][1]) for i in range(n))
    os.environ.pop(ENV, None)
    return counts


def trace_one(arm):
    set_arm(arm)
    rng = np.random.default_rng(6)
    pre, post = ops(6, weights(rng), batch(rng))
    print(f"{MARK} begin", file=sys.stderr, flush=True)
    mx.eval(pre(), post())
    mx.synchronize()
    print(f"{MARK} end", file=sys.stderr, flush=True)


def dispatch_trace(arm):
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    proc = subprocess.run([sys.executable, __file__, "--trace-one", arm], env=env,
                          capture_output=True, text=True, timeout=600, check=False)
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
    rng = np.random.default_rng(1208)
    wts = weights(rng)
    data = batch(rng)
    print(f"mlx {mx.__version__}  env {ENV} (A=0 earlier routes, B=unset row-invariant routes)")
    print(f"{'N':>2s} {'preA_us':>8s} {'preB_us':>8s} {'B/A':>6s} {'postA_us':>9s} {'postB_us':>9s} {'B/A':>6s}")
    for n in range(1, 9):
        pre, post = ops(n, wts, data)
        times = {(name, arm): [] for name in ("pre", "post") for arm in "AB"}
        for sample in range(SAMPLES + 1):
            for arm in ("AB" if sample % 2 == 0 else "BA"):
                set_arm(arm)
                for name, fn in (("pre", pre), ("post", post)):
                    us = timed(fn)
                    if sample:
                        times[(name, arm)].append(us)
        os.environ.pop(ENV, None)
        med = {k: statistics.median(v) for k, v in times.items()}
        print(f"{n:2d} {med[('pre', 'A')]:8.2f} {med[('pre', 'B')]:8.2f} {med[('pre', 'B')] / med[('pre', 'A')]:6.3f} "
              f"{med[('post', 'A')]:9.2f} {med[('post', 'B')]:9.2f} {med[('post', 'B')] / med[('post', 'A')]:6.3f}",
              flush=True)
    counts = row_diffs(wts, rng)
    print(f"row bits vs N == 1 over {TRIALS} random batches (rows differing / rows):")
    for n in range(2, 9):
        a, b = counts[("A", n)], counts[("B", n)]
        print(f"N={n} rows={TRIALS * n} A: pre {a[0]} post {a[1]} | B: pre {b[0]} post {b[1]}", flush=True)
    print(f"thermal after: {thermal()}", flush=True)
    for arm in "AB":
        rc, lines = dispatch_trace(arm)
        print(f"trace N=6 arm={arm} rc={rc} gpu_dispatches={len(lines)}: " + " | ".join(lines), flush=True)
    reopen = subprocess.run([sys.executable, "-c", REOPEN], capture_output=True, text=True,
                            timeout=300, check=False)
    print(f"vulkan reopen: rc={reopen.returncode} {reopen.stdout.strip() or reopen.stderr.strip()[-300:]}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--trace-one":
        trace_one(sys.argv[2])
    else:
        main()
