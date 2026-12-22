"""Exactness check for the G14C two-pass k-split arm of the 3-member
multi GEMV decode kernel (MLX_OMARCHY_MULTI_3W_KSPLIT=<n>, opt-in;
the R2S8W2Fast3w pick splits each lane's contiguous k-range across
grid.y workgroups which write f32 partials, then a 256-lane reduce
kernel folds them in ascending order and owns the bf16 store).

Runs 24 randomized trials of the decode qkv pattern (three Q4 GEMVs on
one input, N = 4096 + 1024 + 1024 = 6144 total columns, K = 2560)
twice: once with the pick forced off (single-pass R2S8W2Fast3w,
gx=384 gy=1) and once forced on with splits=4 (pass 1 gx=384 gy=4,
reduce gx=24 gy=1). The pick must engage (both pass-1 and reduce
dispatches must appear at the expected grid sizes). The split fold
sums each column's f32 accumulation in a different association order
than the single-pass tree, so outputs are NOT bit-identical: the gate
is a bf16-ULP bound, reported as diff count, max ULP distance and max
abs diff.

A driver/codegen change that perturbs either kernel's reduction order
turns this check red, so re-run it after any Borealis/Mesa driver
update.

Usage:
  python3 scripts/check-qmm-multi-3w-ksplit-exact.py
Exit 0 = pick engaged and outputs within the ULP bound; exit 1 otherwise.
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


def run_arm(splits):
    env = os.environ.copy()
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    # Same pins as the sibling checkers: suppress the trim3/Fast3M
    # device default so the R2S8W2Fast3w pick engages.
    env["MLX_OMARCHY_MULTI_R2S16"] = "0"
    env["MLX_OMARCHY_Q4_UPFRONT"] = "0"
    env["MLX_OMARCHY_QMM_FAST_ONLY"] = "1"
    env["MLX_OMARCHY_MULTI_3W_KSPLIT"] = str(splits)
    p = subprocess.run(
        [sys.executable, "-c", WORKER], env=env, capture_output=True, text=True
    )
    text = p.stdout + p.stderr
    # Pass 1: same 384-group column grid as Fast3w, one row per split.
    pass1 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=384 gy=4\b", text))
    # Reduce: ceil(6144/256) = 24 groups, one row.
    red = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=24 gy=1\b", text))
    gx384_1 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=384 gy=1\b", text))
    m = re.search(r"^RESULT:(.+)$", p.stdout, re.M)
    if not m:
        sys.exit(f"worker (splits={splits}) failed rc={p.returncode}: "
                 f"{text[-500:]}")
    import base64
    import io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(m.group(1)))), pass1, red, gx384_1


def bf16_to_f32(u16):
    import numpy as np
    return (u16.astype(np.uint32) << 16).view(np.float32)


def ulp_dist(u16a, u16b):
    import numpy as np
    # Ordered-integer ULP distance on the bf16 bit patterns (positive
    # and negative handled via the usual sign-magnitude flip).
    a = u16a.astype(np.int32)
    b = u16b.astype(np.int32)
    a = np.where(a < 0, 0x8000 - a, a)
    b = np.where(b < 0, 0x8000 - b, b)
    return np.abs(a - b)


def main():
    import numpy as np
    off, p1_off, red_off, g384_off = run_arm(0)
    on, p1_on, red_on, g384_on = run_arm(4)
    n = off.size
    if on.shape != off.shape:
        sys.exit(f"shape mismatch: off={off.shape} on={on.shape}")
    if g384_off == 0:
        sys.exit(f"FAIL: off arm did not run the single-pass Fast3w pick "
                 f"(gx=384 gy=1 dispatches: {g384_off})")
    if p1_on == 0:
        sys.exit(f"FAIL: on arm did not dispatch pass 1 at gx=384 gy=4 "
                 f"(count: {p1_on})")
    if red_on == 0:
        sys.exit(f"FAIL: on arm did not dispatch the reduce at gx=24 gy=1 "
                 f"(count: {red_on})")
    if p1_off != 0:
        sys.exit(f"FAIL: off arm unexpectedly dispatched a gy=4 pass "
                 f"({p1_off})")
    ulps = ulp_dist(off, on)
    nz = int(np.count_nonzero(ulps))
    max_ulp = int(ulps.max())
    fa = bf16_to_f32(off)
    fb = bf16_to_f32(on)
    max_abs = float(np.max(np.abs(fa - fb)))
    print(f"off gx=384 gy=1 x{g384_off}; on pass1 gx=384 gy=4 x{p1_on} "
          f"reduce gx=24 gy=1 x{red_on}")
    print(f"elements={n} diffs={nz} max_ulp={max_ulp} "
          f"max_abs={max_abs:.6g}")
    if nz == 0:
        print("PASS (bit-identical)")
        return
    if max_ulp > 4:
        sys.exit(f"FAIL: max ULP distance {max_ulp} exceeds 4")
    print("PASS (within 4-ULP bound)")


if __name__ == "__main__":
    main()
