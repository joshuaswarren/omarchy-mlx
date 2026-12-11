"""Exactness check for the residual-add -> rms_norm GEMV epilogue fold
(MLX_OMARCHY_QMM_RESIDUAL_NORM, admitted on G18G at width 2560, PR #2136).

Runs 40 randomized trials at the two real fold shapes (K=2560->N=2560 and
K=9728->N=2560) twice: once with the fold disabled (composed
residual-add + standalone rms_norm) and once enabled (folded epilogue).
The fold must engage (fewer dispatches on) and every output element must
match bit-for-bit (bf16 bit patterns compared as uint16).

The epilogue's bit-27 FMA form of mean_square mirrors the standalone's
contracted total/row_length + eps on G18G; a driver that stops
contracting the standalone turns this check red, so re-run it after any
Borealis/Mesa driver update.

Usage:
  python3 scripts/check-qmm-resnorm-fold-exact.py
Exit 0 = fold engaged and 0 bit diffs; exit 1 otherwise.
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
    env["MLX_OMARCHY_QMM_RESIDUAL_NORM"] = "1" if enabled else "0"
    p = subprocess.run(
        [sys.executable, "-c", WORKER], env=env, capture_output=True, text=True
    )
    dispatches = len(re.findall(r"DISPATCH kernel=", p.stdout + p.stderr))
    m = re.search(r"^RESULT:(.+)$", p.stdout, re.M)
    if not m:
        sys.exit(f"worker (enabled={enabled}) failed rc={p.returncode}: "
                 f"{(p.stdout + p.stderr)[-500:]}")
    import base64
    import io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(m.group(1)))), dispatches


def main():
    import numpy as np
    off, d_off = run_arm(False)
    on, d_on = run_arm(True)
    n = off.size
    diffs = int(np.count_nonzero(off != on))
    print(f"dispatches: off={d_off} on={d_on}; elements={n}; bit diffs={diffs}")
    if d_on >= d_off:
        sys.exit("FAIL: fold did not engage (on-arm dispatch count not lower)")
    if diffs != 0:
        idx = np.flatnonzero(off != on)[:8]
        for i in idx:
            print(f"  elem {i}: off=0x{off.flat[i]:04x} on=0x{on.flat[i]:04x}")
        sys.exit("FAIL: fold output differs from composed")
    print("PASS: fold engaged and bit-exact vs composed")


if __name__ == "__main__":
    main()
