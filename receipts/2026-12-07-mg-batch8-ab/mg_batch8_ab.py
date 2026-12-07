#!/usr/bin/env python3
"""MessageGate batch twins A/B: one wheel, env-interleaved arms.

Arm A sets MLX_OMARCHY_INKLING_MG_BATCH8=0 (N = 5..8 stays on the generic
batch kernels). Arm B unsets it (the vec4 pre-down and R64 vec2 post batch
kernels take N <= 8 in ceil(N / 4) workgroup groups). The env is read at
dispatch, so both arms run in one process, alternating per sample.

Per N it prints the median ms per call of each arm for pre-down and post,
and whether every token of arm B's batched output equals that token's
N == 1 result bit for bit (rowinv). The run refuses to print numbers unless
scripts/mlx_provenance.py verifies the loaded binaries, and it also records
hwmon temperatures and load before and after, a dispatch trace of one N = 6
call per arm, and a fresh-process Vulkan device reopen.

    VK_ICD_FILENAMES=... python3 mg_batch8_ab.py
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

ENV = "MLX_OMARCHY_INKLING_MG_BATCH8"
D = 2304
R = 64
REPS = 300
SAMPLES = 7
MARK = "mg-batch8-trace"
REOPEN = ("import mlx.core as mx\n"
          "a = mx.ones((4, 64), dtype=mx.bfloat16)\n"
          "b = mx.ones((64, 4), dtype=mx.bfloat16)\n"
          "c = a @ b\n"
          "mx.eval(c)\n"
          "mx.synchronize()\n"
          "print(f'REOPEN_OK mx={mx.__version__} val={float(c[0, 0].item())}')\n")


def operands():
    rng = np.random.default_rng(1208)
    h = rng.standard_normal((8, D)).astype(np.float32) * 1.5
    m = rng.standard_normal((8, D)).astype(np.float32) * 1.5
    st = mx.array(rng.standard_normal((8, R)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array((rng.standard_normal((R, 2 * D)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    wf = mx.array((rng.standard_normal((D, R)) * 0.2).astype(np.float32))
    wm = mx.array((rng.standard_normal((D, R)) * 0.2).astype(np.float32))
    mx.eval(st, w, wf, wm)
    return h, m, st, w, wf, wm


def calls(n, ops):
    h, m, st, w, wf, wm = ops
    hn, mn = mx.array(h[:n]), mx.array(m[:n])
    stn = st[:n]
    mx.eval(hn, mn, stn)
    pre = lambda: mx.fast.inkling_message_gate_pre_down(hn, mn, w, 1e-6)
    post = lambda: mx.fast.inkling_message_gate_post(stn, wf, wm, hn, mn)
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
    return (time.perf_counter() - t0) / REPS * 1e3


def host(out):
    raw = out.view(mx.uint16) if out.dtype == mx.bfloat16 else out
    return np.array(raw)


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


def trace_one(arm):
    set_arm(arm)
    pre, post = calls(6, operands())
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
    ops = operands()
    os.environ.pop(ENV, None)
    singles = []
    for i in range(8):
        h, m, st, w, wf, wm = ops
        hi, mi = mx.array(h[i:i + 1]), mx.array(m[i:i + 1])
        pre1 = mx.fast.inkling_message_gate_pre_down(hi, mi, w, 1e-6)
        post1 = mx.fast.inkling_message_gate_post(st[i:i + 1], wf, wm, hi, mi)
        mx.eval(pre1, post1)
        singles.append((host(pre1), host(post1)))
    print(f"mlx {mx.__version__}  env {ENV} (A=0 generic batch for N>4, B=unset batch twins)")
    print(f"{'N':>2s} {'preA_us':>8s} {'preB_us':>8s} {'B/A':>6s} {'postA_us':>9s} {'postB_us':>9s} {'B/A':>6s} rowinv")
    for n in range(1, 9):
        pre, post = calls(n, ops)
        times = {("pre", "A"): [], ("pre", "B"): [], ("post", "A"): [], ("post", "B"): []}
        for sample in range(SAMPLES + 1):
            for arm in ("A", "B"):
                set_arm(arm)
                for name, fn in (("pre", pre), ("post", post)):
                    ms = timed(fn)
                    if sample:
                        times[(name, arm)].append(ms * 1e3)
        set_arm("B")
        pre_b, post_b = pre(), post()
        mx.eval(pre_b, post_b)
        pb, qb = host(pre_b), host(post_b)
        rowinv = all(np.array_equal(pb[i], singles[i][0][0]) and np.array_equal(qb[i], singles[i][1][0])
                     for i in range(n))
        os.environ.pop(ENV, None)
        med = {k: statistics.median(v) for k, v in times.items()}
        print(f"{n:2d} {med[('pre', 'A')]:8.2f} {med[('pre', 'B')]:8.2f} {med[('pre', 'B')] / med[('pre', 'A')]:6.3f} "
              f"{med[('post', 'A')]:9.2f} {med[('post', 'B')]:9.2f} {med[('post', 'B')] / med[('post', 'A')]:6.3f} "
              f"{'OK' if rowinv else 'DIFF'}", flush=True)
    print(f"thermal after: {thermal()}", flush=True)
    for arm in ("A", "B"):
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
