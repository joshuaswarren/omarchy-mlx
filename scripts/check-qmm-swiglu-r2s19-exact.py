"""Exactness check for the dedicated SwiGLU GEMV R2S19W2Fast pick
(MLX_OMARCHY_SWIGLU_R2S19, admitted on G13C/G13D and G18G at
N % 1216 == 0, PR for receipts/2026-12-11-g18g-swiglu-r2s19).

Runs 24 randomized trials of the decode MLP pattern
(gate GEMV + up GEMV -> g * sigmoid(g) * u) at the real Qwen3-4B
shape K=2560 -> N=9728 twice: once with the pick forced off
(R2S8W2Fast, 32 cols/WG, gx=304) and once forced on
(R2S19W2Fast, 38 cols/WG, gx=256). The pick must engage (the
on-arm's fused swiglu dispatches run at gx=256) and every output
element must match bit-for-bit (bf16 compared as uint16): each
output column owns the same subgroup reduction tree in both
kernels; only the workgroup column count changes.

A driver/codegen change that perturbs either kernel's reduction
order turns this check red, so re-run it after any Borealis/Mesa
driver update.

Usage:
  python3 scripts/check-qmm-swiglu-r2s19-exact.py
Exit 0 = pick engaged and 0 bit diffs; exit 1 otherwise.
"""
import json
import os
import re
import subprocess
import sys

WORKER = r'''
import base64, io, os, sys
os.environ["MLX_OMARCHY_NO_MLXLM_WARNING"] = "1"
import numpy as np
import mlx.core as mx

rng = np.random.default_rng(20261211)
outs = []
for t in range(24):
    K, N = 2560, 9728
    xw = mx.array(rng.standard_normal((1, K)).astype(np.float32), dtype=mx.bfloat16)
    wg = mx.array((rng.standard_normal((N, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    wu = mx.array((rng.standard_normal((N, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    qg, sg, bg = mx.quantize(wg, bits=4, group_size=64)
    qu, su, bu = mx.quantize(wu, bits=4, group_size=64)
    mx.eval(qg, sg, bg, qu, su, bu, xw)
    g = mx.quantized_matmul(xw, qg, sg, bg, transpose=True, bits=4, group_size=64)
    u = mx.quantized_matmul(xw, qu, su, bu, transpose=True, bits=4, group_size=64)
    out = g * mx.sigmoid(g) * u
    mx.eval(out)
    outs.append(np.asarray(out.view(mx.uint16)).reshape(-1))
buf = io.BytesIO()
np.save(buf, np.stack(outs))
print("RESULT:" + base64.b64encode(buf.getvalue()).decode())
'''


def run_arm(enabled):
    env = os.environ.copy()
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    env["MLX_OMARCHY_SWIGLU_R2S19"] = "1" if enabled else "0"
    p = subprocess.run(
        [sys.executable, "-c", WORKER], env=env, capture_output=True, text=True
    )
    dispatches = re.findall(r"DISPATCH kernel=", p.stdout + p.stderr)
    gx256 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=256\b",
                           p.stdout + p.stderr))
    m = re.search(r"^RESULT:(.+)$", p.stdout, re.M)
    if not m:
        sys.exit(f"worker (enabled={enabled}) failed rc={p.returncode}: "
                 f"{(p.stdout + p.stderr)[-500:]}")
    import base64
    import io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(m.group(1)))), len(dispatches), gx256


def main():
    import numpy as np
    off, d_off, g_off = run_arm(False)
    on, d_on, g_on = run_arm(True)
    n = off.size
    diffs = int(np.count_nonzero(off != on))
    print(f"dispatches: off={d_off}(gx256={g_off}) "
          f"on={d_on}(gx256={g_on}); elements={n}; bit diffs={diffs}")
    # The quantize/load dispatches are identical between arms, so the
    # gx=256 delta isolates the swiglu pick (38 cols/WG -> 256 WGs at
    # N=9728) without depending on enum-stable kernel ids.
    if g_on - g_off < 24:
        sys.exit(f"FAIL: R2S19 pick did not engage "
                 f"(gx=256 delta {g_on - g_off} < 24 trials)")
    if diffs != 0:
        idx = np.flatnonzero(off != on)[:8]
        sys.exit(f"FAIL: {diffs} bit diffs; first indices {idx.tolist()}")
    print("PASS")


if __name__ == "__main__":
    main()
