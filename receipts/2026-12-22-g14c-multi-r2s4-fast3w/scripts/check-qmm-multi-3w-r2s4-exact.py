"""Exactness check for the G18G non-upfront 256-thread R1 sibling of the
3-member multi GEMV decode kernel (MLX_OMARCHY_MULTI_3W_R2S4,
admitted on G18G, PR for the G18G upfront-MLP Q4 GEMV lever).

Runs 24 randomized trials of the decode qkv pattern (three Q4 GEMVs on
one input, N = 4096 + 1024 + 1024 = 6144 total columns, K = 2560)
twice: once with the pick forced off (R2S8W2Fast3w, 16 cols/WG,
gx=384) and once forced on (R2S4W2Fast3w, 4 cols/WG,
gx=384x4=1536). The pick must engage (the on-arm's fused qkv
dispatches run at gx=1536) and every output element must match
bit-for-bit (bf16 compared as uint16): each output column owns the
same in-slot subgroup reduction tree in both kernels; only the
workgroup column count changes.

A driver/codegen change that perturbs either kernel's reduction order
turns this check red, so re-run it after any Borealis/Mesa driver
update.

Usage:
  python3 scripts/check-qmm-multi-3w-r2s19-exact.py
Exit 0 = pick engaged and 0 bit diffs; exit 1 otherwise.
"""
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
    K, NQ, NK = 2560, 4096, 1024
    xw = mx.array(rng.standard_normal((1, K)).astype(np.float32), dtype=mx.bfloat16)
    wq = mx.array((rng.standard_normal((NQ, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    wk = mx.array((rng.standard_normal((NK, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    wv = mx.array((rng.standard_normal((NK, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    qq, sq, bq = mx.quantize(wq, bits=4, group_size=64)
    qk, sk, bk = mx.quantize(wk, bits=4, group_size=64)
    qv, sv, bv = mx.quantize(wv, bits=4, group_size=64)
    mx.eval(qq, sq, bq, qk, sk, bk, qv, sv, bv, xw)
    q = mx.quantized_matmul(xw, qq, sq, bq, transpose=True, bits=4, group_size=64)
    k = mx.quantized_matmul(xw, qk, sk, bk, transpose=True, bits=4, group_size=64)
    v = mx.quantized_matmul(xw, qv, sv, bv, transpose=True, bits=4, group_size=64)
    mx.eval(q, k, v)
    outs.append(np.asarray(mx.concatenate([q, k, v], axis=-1).view(mx.uint16)).reshape(-1))
buf = io.BytesIO()
np.save(buf, np.stack(outs))
print("RESULT:" + base64.b64encode(buf.getvalue()).decode())
'''


def run_arm(enabled):
    env = os.environ.copy()
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    env["MLX_OMARCHY_MULTI_3W_R2S4"] = "1" if enabled else "0"
    p = subprocess.run(
        [sys.executable, "-c", WORKER], env=env, capture_output=True, text=True
    )
    text = p.stdout + p.stderr
    gx1536 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=1536\b", text))
    gx384 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=384\b", text))
    m = re.search(r"^RESULT:(.+)$", p.stdout, re.M)
    if not m:
        sys.exit(f"worker (enabled={enabled}) failed rc={p.returncode}: "
                 f"{text[-500:]}")
    import base64
    import io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(m.group(1)))), gx1536, gx384


def main():
    import numpy as np
    off, g1536_off, g384_off = run_arm(False)
    on, g1536_on, g384_on = run_arm(True)
    n = off.size
    if on.shape != off.shape:
        sys.exit(f"shape mismatch: off={off.shape} on={on.shape}")
    if g384_off == 0:
        sys.exit(f"FAIL: off arm did not run the 16-col Fast3w pick "
                 f"(gx=384 dispatches: {g384_off})")
    if g1536_on == 0:
        sys.exit(f"FAIL: on arm did not engage the R2S4 pick "
                 f"(gx=1536 dispatches: {g1536_on})")
    if g1536_off != 0:
        sys.exit(f"FAIL: off arm unexpectedly dispatched gx=1536 "
                 f"({g1536_off})")
    diffs = int(np.count_nonzero(off != on))
    print(f"off gx=384 x{g384_off}; on gx=1536 x{g1536_on}; "
          f"elements={n} bit_diffs={diffs}")
    if diffs:
        sys.exit(f"FAIL: {diffs}/{n} elements differ bitwise")
    print("PASS")


if __name__ == "__main__":
    main()
