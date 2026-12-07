#!/usr/bin/env python3
"""Dense 4-bit qmm cost per row count M on one GPU: Inkling-2-Mini's projection shapes.

For each (N, K) shape the harness builds enough distinct q4/g64 weights (bf16
scales and biases) that one pass reads about 100 MB, so the system cache cannot
hold them. One sample evaluates x[M, K] @ W.T against every weight in one eval
and reports the time per call. Every (shape, M) arm runs once per round in a
rotated order, so thermal drift reaches all arms alike; the median of ROUNDS
rounds is reported with the ratio to M = 1.

It also checks that every row of an M-row call has the bits of the same row run
alone, and records which kernel each arm dispatches (MLX_OMARCHY_TRACE_DISPATCH
in a child process). Numbers are printed only after scripts/mlx_provenance.py
verifies the loaded binaries.

Usage: qmm_batch_bench.py [--rounds R] [--ms 1,2,3,4,6,8] [--env NAME=VALUE ...]
                          [--ab NAME=VALUE ...]

--env sets a variable for the whole run. Each --ab adds an arm (B1, B2, ...)
that sets NAME=VALUE, against arm A, which clears every --ab variable; route
variables are read on every eval, so all arms run back to back in each cell and
are reported side by side. The arm order rotates every round (use a round count
that is a multiple of the arm count): each arm after the first starts with part
of the shared weight bank still in the system cache.
"""
import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line

SHAPES = [(3072, 2304), (1024, 2304), (2304, 3072), (384, 2304)]
PASS_BYTES = 100 * 2**20
GROUP, BITS = 64, 4


def thermal():
    temps = []
    for f in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
        try:
            temps.append(int(Path(f).read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return f"max {max(temps):.1f} C over {len(temps)} sensors" if temps else "no hwmon"


def weights(n, k, seed):
    count = max(4, -(-PASS_BYTES // int(n * k * 0.5625)))
    mx.random.seed(seed)
    out = []
    for _ in range(count):
        w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        q = mx.quantize(w, group_size=GROUP, bits=BITS)
        mx.eval(q)
        out.append(q)
    return out


def call(x, q):
    return mx.quantized_matmul(x, *q, transpose=True, group_size=GROUP, bits=BITS)


def kernel_names():
    """ComputeKernel enum names by value, from the wheel's own source commit."""
    sha = mx.__version__.split("+")[-1].split(".")[-1]
    repo = Path(__file__).resolve().parents[2]
    src = subprocess.run(["git", "-C", str(repo), "show",
                          f"{sha}:overlay/mlx/backend/omarchy/compute.h"],
                         capture_output=True, text=True, check=False).stdout
    body = src.split("enum class ComputeKernel", 1)[-1].split("{", 1)[-1].split("};", 1)[0]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = "\n".join(ln.split("//", 1)[0] for ln in body.splitlines() if not ln.strip().startswith("#"))
    names, value = {}, 0
    for entry in (e.strip() for e in body.split(",")):
        if not entry:
            continue
        name, _, init = (p.strip() for p in entry.partition("="))
        if init:
            value = int(init, 0) if init[0].isdigit() else {v: k for k, v in names.items()}[init]
        names[value] = name
        value += 1
    return names


def trace_one(n, k, m, names):
    """The kernels one call dispatches, from a child process with tracing on."""
    code = (
        "import sys\n"
        "import mlx.core as mx\n"
        f"w=(mx.random.normal(({n},{k}))*0.05).astype(mx.bfloat16)\n"
        "q=mx.quantize(w,group_size=64,bits=4); mx.eval(q)\n"
        f"x=mx.random.normal(({m},{k})).astype(mx.bfloat16); mx.eval(x)\n"
        "print('MARK-QMM', file=sys.stderr, flush=True)\n"
        "y=mx.quantized_matmul(x,*q,transpose=True,group_size=64,bits=4); mx.eval(y)\n"
    )
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                       text=True, timeout=300, check=False)
    tail = r.stderr.split("MARK-QMM", 1)[-1]
    out = []
    for hit in re.finditer(r"DISPATCH kernel=(\d+) count=\d+ gx=(\d+) gy=(\d+) gz=(\d+)", tail):
        kid, gx, gy, gz = (int(v) for v in hit.groups())
        out.append(f"{names.get(kid, kid)} grid=({gx},{gy},{gz})")
    return out or [r.stderr.strip()[-200:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--ms", default="1,2,3,4,6,8")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--ab", action="append", default=[])
    ap.add_argument("--no-trace", action="store_true")
    args = ap.parse_args()
    for kv in args.env:
        name, value = kv.split("=", 1)
        os.environ[name] = value
    arms = {"A": None} | {f"B{i + 1}": kv.split("=", 1) for i, kv in enumerate(args.ab)}
    variants = list(arms)

    def use(v):
        for kv in args.ab:
            os.environ.pop(kv.split("=", 1)[0], None)
        if arms[v] is not None:
            os.environ[arms[v][0]] = arms[v][1]
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if prov["verified"] != "match":
        sys.exit(f"provenance refusal: {prov.get('mismatch')}")
    ms = [int(v) for v in args.ms.split(",")]
    print(f"env {args.env or 'default'} arms {arms} rounds {args.rounds} ms {ms}", flush=True)
    print(f"thermal before: {thermal()}", flush=True)

    banks = {s: weights(*s, seed=5000 + s[0] % 997) for s in SHAPES}
    mx.random.seed(7)
    xs = {(s, m): mx.random.normal((m, s[1])).astype(mx.bfloat16) for s in SHAPES for m in ms}
    mx.eval(list(xs.values()))

    # Each row of an M-row call against the same row run alone (first weight).
    for v in variants:
        use(v)
        for s in SHAPES:
            q = banks[s][0]
            for m in ms:
                if m == 1:
                    continue
                full = call(xs[(s, m)], q)
                rows = [call(xs[(s, m)][i : i + 1], q) for i in range(m)]
                mx.eval(full, *rows)
                bad = [i for i in range(m) if not mx.array_equal(full[i : i + 1], rows[i]).item()]
                print(f"rowinv {v} {s[0]}x{s[1]} M={m}: {'ok' if not bad else f'DIFF rows {bad}'}",
                      flush=True)

    cells = [(s, m) for s in SHAPES for m in ms]
    times = {(s, m, v): [] for s, m in cells for v in variants}
    for s, m in cells:  # warmup
        for v in variants:
            use(v)
            mx.eval([call(xs[(s, m)], q) for q in banks[s]])
    for r in range(args.rounds):
        order = cells[r % len(cells):] + cells[: r % len(cells)]
        for s, m in order:
            for v in variants[r % len(variants):] + variants[: r % len(variants)]:
                use(v)
                outs = [call(xs[(s, m)], q) for q in banks[s]]
                mx.synchronize()
                t0 = time.perf_counter()
                mx.eval(outs)
                mx.synchronize()
                times[(s, m, v)].append((time.perf_counter() - t0) / len(outs) * 1e6)
    print(f"thermal after: {thermal()}", flush=True)

    names = {} if args.no_trace else kernel_names()
    for s in SHAPES:
        nbytes = s[0] * s[1] * 0.5625
        for m in ms:
            for v in variants:
                med = statistics.median(times[(s, m, v)])
                row = {"shape": f"{s[0]}x{s[1]}", "M": m, "arm": v, "us_per_call": round(med, 2),
                       "ratio_vs_M1": round(med / statistics.median(times[(s, ms[0], v)]), 3),
                       "GBps": round(nbytes / (med * 1e-6) / 1e9, 1)}
                if v != "A":
                    row["B_over_A"] = round(med / statistics.median(times[(s, m, "A")]), 3)
                if not args.no_trace:
                    use(v)
                    row["kernels"] = trace_one(s[0], s[1], m, names)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
