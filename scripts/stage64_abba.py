#!/usr/bin/env python3
"""KV8 stage64 env-arm ABBA microbench for omarchy-mlx#2643 on RADV.

Arm A: MLX_OMARCHY_SDPA_KV8_STAGE64=0 -> SdpaDecodeSplitQ8MsP1R8BF16Hd256
Arm B: MLX_OMARCHY_SDPA_KV8_STAGE64=1 -> SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256

Synthetic decode-shape workload: q_len=1, hq=16, hkv=2 (GQA 8:1),
head_dim=256, affine KV8 group=64 -- the exact gate the stage64 kernel
needs. Context lengths are swept; per context the arms run in
palindromic ABBA blocks so drift lands on both sides. A dispatch-trace
subprocess per arm proves which kernel id actually ran, and a bitwise
output digest proves the arms agree.

Usage (scratch venv with the #2643 diag wheel + mlx-lm 0.31.3):
    python3 scripts/stage64_abba.py --reps 3 --iters 60 \
        --contexts 1024,4096,16384 --out stage64-abba.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_sdpa_split_qkv_hd256 import _compute_kernel_ids  # noqa: E402

STAGE_ENV = "MLX_OMARCHY_SDPA_KV8_STAGE64"
HQ, HKV, HD, GS, BITS = 16, 2, 256, 64, 8
SCALE = 1.0 / np.sqrt(HD)


def build_inputs(s: int, seed: int):
    import mlx.core as mx

    rng = np.random.default_rng(seed)
    q = mx.array(
        rng.normal(0.0, 0.5, (1, HQ, 1, HD)).astype(np.float32)
    ).astype(mx.bfloat16)
    k = mx.array(
        rng.normal(0.0, 0.5, (1, HKV, s, HD)).astype(np.float32)
    ).astype(mx.bfloat16)
    v = mx.array(
        rng.normal(0.0, 0.5, (1, HKV, s, HD)).astype(np.float32)
    ).astype(mx.bfloat16)
    kq, ks, kb = mx.quantize(k, group_size=GS, bits=BITS)
    vq, vs, vb = mx.quantize(v, group_size=GS, bits=BITS)
    mx.eval(q, kq, ks, kb, vq, vs, vb)
    return q, kq, ks, kb, vq, vs, vb


def call_sdpa(t):
    import mlx.core as mx

    q, kq, ks, kb, vq, vs, vb = t
    return mx.fast.quantized_sdpa_decode(
        q, kq, ks, kb, vq, vs, vb,
        scale=SCALE, group_size=GS, bits=BITS,
    )


def time_block(t, env_val: str, iters: int, warmup: int) -> float:
    """Mean seconds per call over `iters` chunked evals."""
    import mlx.core as mx

    os.environ[STAGE_ENV] = env_val
    for _ in range(warmup):
        mx.eval(call_sdpa(t))
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = call_sdpa(t)
        mx.eval(y)
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def output_digest(t, env_val: str) -> str:
    import mlx.core as mx

    os.environ[STAGE_ENV] = env_val
    y = call_sdpa(t)
    mx.eval(y)
    raw = np.asarray(y.view(mx.uint16)).tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def dispatch_proof(env_val: str, expect_id: int, forbid_id: int) -> dict:
    """One traced call per arm; assert the expected kernel dispatched."""
    code = (
        "import os, mlx.core as mx\n"
        "mx.random.seed(7)\n"
        f"q = mx.random.normal((1, {HQ}, 1, {HD}), dtype=mx.bfloat16)\n"
        f"k = mx.random.normal((1, {HKV}, 1024, {HD}), dtype=mx.bfloat16)\n"
        f"v = mx.random.normal((1, {HKV}, 1024, {HD}), dtype=mx.bfloat16)\n"
        f"kq, ks, kb = mx.quantize(k, group_size={GS}, bits={BITS})\n"
        f"vq, vs, vb = mx.quantize(v, group_size={GS}, bits={BITS})\n"
        "mx.eval(q, kq, ks, kb, vq, vs, vb); mx.synchronize()\n"
        "os.environ['MLX_OMARCHY_TRACE_DISPATCH'] = '1'\n"
        f"os.environ[{STAGE_ENV!r}] = {env_val!r}\n"
        f"y = mx.fast.quantized_sdpa_decode(q, kq, ks, kb, vq, vs, vb,"
        f" scale={SCALE!r}, group_size={GS}, bits={BITS})\n"
        "mx.eval(y); mx.synchronize()\n"
    )
    env = dict(os.environ)
    env[STAGE_ENV] = env_val
    env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    tr = subprocess.run(
        [sys.executable, "-c", code], env=env,
        capture_output=True, text=True, timeout=180, check=True,
    )
    ids = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", tr.stderr)]
    return {
        "env": env_val,
        "dispatched": ids,
        "expected_seen": expect_id in ids,
        "forbidden_absent": forbid_id not in ids,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=3,
                    help="ABBA pairs per context length (4 blocks each)")
    ap.add_argument("--iters", type=int, default=60,
                    help="timed calls per block")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--contexts", default="1024,4096,16384")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx

    if mx.default_device() == mx.cpu:
        print("FATAL: no GPU device", file=sys.stderr)
        return 2
    dev = mx.device_info().get("device_name", "?")
    print(f"device {dev} mx={mx.__version__}", flush=True)

    ids = _compute_kernel_ids()
    stage_id = ids["SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256"]
    direct_id = ids["SdpaDecodeSplitQ8MsP1R8BF16Hd256"]
    print(f"kernel ids stage64={stage_id} direct={direct_id}", flush=True)

    proofs = [
        dispatch_proof("1", stage_id, direct_id),
        dispatch_proof("0", direct_id, stage_id),
    ]
    for p in proofs:
        print(f"TRACE env={p['env']} ok={p['expected_seen'] and p['forbidden_absent']}"
              f" disps={p['dispatched']}", flush=True)
        if not (p["expected_seen"] and p["forbidden_absent"]):
            print("FATAL: dispatch proof failed; refusing to bench", file=sys.stderr)
            return 1

    results = {}
    for s in (int(x) for x in args.contexts.split(",")):
        t = build_inputs(s, seed=1000 + s)
        blocks = {"1": [], "0": []}
        for rep in range(args.reps):
            for arm in ("1", "0", "0", "1"):
                dt = time_block(t, arm, args.iters, args.warmup)
                blocks[arm].append(dt)
                print(f"S={s} rep={rep} arm={arm} {dt * 1e3:.3f} ms/call",
                      flush=True)
        digests = {arm: output_digest(t, arm) for arm in ("1", "0")}
        med = {arm: statistics.median(v) for arm, v in blocks.items()}
        results[str(s)] = {
            "blocks_s": blocks,
            "median_ms": {a: round(m * 1e3, 4) for a, m in med.items()},
            "speedup": round(med["0"] / med["1"], 4),
            "digests": digests,
            "identical": digests["0"] == digests["1"],
        }
        print(f"S={s} median A(=0) {med['0']*1e3:.3f} ms  "
              f"B(=1) {med['1']*1e3:.3f} ms  speedup {results[str(s)]['speedup']}x"
              f" identical={results[str(s)]['identical']}", flush=True)

    summary = {
        "device": dev,
        "mx": mx.__version__,
        "shape": {"q": [1, HQ, 1, HD], "kv": [1, HKV, "S", HD],
                  "bits": BITS, "group": GS, "gqa": HQ // HKV},
        "reps": args.reps,
        "iters": args.iters,
        "proofs": proofs,
        "contexts": results,
    }
    line = "result: " + json.dumps(summary, sort_keys=True)
    print(line, flush=True)
    if args.out:
        Path(args.out).write_text(line + "\n")
    bad = [s for s, r in results.items() if not r["identical"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
