"""Exactness check for the G18G non-upfront 608-thread sibling of the
resnorm mirror epilogue kernel (MLX_OMARCHY_RESNORM_D2560_R2S19_VEC,
admitted on G18G at D=2560, PR for the G18G upfront-MLP Q4 GEMV
lever).

Runs 40 randomized trials at the two real fold shapes
(K=2560->N=2560 and K=9728->N=2560) twice: once with the pick forced
off (R2S8W2Vec, 16 cols/WG, gx=160) and once forced on
(R2S19W2Vec, 38 cols/WG, gx=68). The pick must engage (the on-arm's
folded resnorm dispatches run at gx=68) and every output element must
match bit-for-bit (bf16 compared as uint16): each output column owns
the same in-slot subgroup reduction tree in both kernels, and the
epilogue's RMSNorm reduction is hardwired to lanes<256 /
sub_lane<8 in both, so the 256x10 norm tree is identical; only the
workgroup column count changes.

A driver/codegen change that perturbs either kernel's reduction order
turns this check red, so re-run it after any Borealis/Mesa driver
update.

Usage:
  python3 scripts/check-qmm-resnorm-r2s19-vec-exact.py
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
nw = mx.array(rng.standard_normal(2560).astype(np.float32), dtype=mx.bfloat16)
mx.eval(nw)
outs = []
for t in range(40):
    K, N = (2560, 2560) if t % 2 == 0 else (9728, 2560)
    res = mx.array(rng.standard_normal((1, N)).astype(np.float32) * 2, dtype=mx.bfloat16)
    xw = mx.array(rng.standard_normal((1, K)).astype(np.float32), dtype=mx.bfloat16)
    ww = mx.array((rng.standard_normal((N, K)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    qw, sc, bi = mx.quantize(ww, bits=4, group_size=64)
    mx.eval(qw, sc, bi, res)
    gemv = mx.quantized_matmul(xw, qw, sc, bi, transpose=True, bits=4, group_size=64)
    y = mx.fast.rms_norm(res + gemv, nw, eps=1e-6)
    mx.eval(y)
    outs.append(np.asarray(y.view(mx.uint16)).reshape(-1))
buf = io.BytesIO()
np.save(buf, np.stack(outs))
print("RESULT:" + base64.b64encode(buf.getvalue()).decode())
'''


def run_arm(enabled):
    env = os.environ.copy()
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    env["MLX_OMARCHY_RESNORM_D2560_R2S19_VEC"] = "1" if enabled else "0"
    p = subprocess.run(
        [sys.executable, "-c", WORKER], env=env, capture_output=True, text=True
    )
    text = p.stdout + p.stderr
    gx68 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=68\b", text))
    gx160 = len(re.findall(r"DISPATCH kernel=\d+ count=\d+ gx=160\b", text))
    m = re.search(r"^RESULT:(.+)$", p.stdout, re.M)
    if not m:
        sys.exit(f"worker (enabled={enabled}) failed rc={p.returncode}: "
                 f"{text[-500:]}")
    import base64
    import io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(m.group(1)))), gx68, gx160


def main():
    import numpy as np
    off, g68_off, g160_off = run_arm(False)
    on, g68_on, g160_on = run_arm(True)
    n = off.size
    if on.shape != off.shape:
        sys.exit(f"shape mismatch: off={off.shape} on={on.shape}")
    if g160_off == 0:
        sys.exit(f"FAIL: off arm did not run the 16-col mirror pick "
                 f"(gx=160 dispatches: {g160_off})")
    if g68_on == 0:
        sys.exit(f"FAIL: on arm did not engage the R2S19 pick "
                 f"(gx=68 dispatches: {g68_on})")
    if g68_off != 0:
        sys.exit(f"FAIL: off arm unexpectedly dispatched gx=68 "
                 f"({g68_off})")
    diffs = int(np.count_nonzero(off != on))
    print(f"off gx=160 x{g160_off}; on gx=68 x{g68_on}; "
          f"elements={n} bit_diffs={diffs}")
    if diffs:
        sys.exit(f"FAIL: {diffs}/{n} elements differ bitwise")
    print("PASS")


if __name__ == "__main__":
    main()
