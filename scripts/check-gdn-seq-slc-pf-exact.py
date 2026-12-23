"""Exactness check: MLX_OMARCHY_GDN_SEQ_PF extra-threadgroup SLC prefetch.

The prefetch threadgroups (grid rows Dv..Dv+4 of the gated_delta_seq kernel)
only read; they write one uint per thread to a sink buffer and never touch
y, state, or any input. Prefetch on must therefore be bit-identical to
prefetch off. Exit 1 on any bit-pattern deviation.

Shapes target the sequential path (C == 1) that LFM3 decode/prefill uses:
  - vectorized gamma [B, T, Hv, Dk] forces the seq kernel (channel-wise gates
    have no chunked kernel)
  - a bool mask also forces it
  - T <= 8 always runs seq even with scalar gamma

Run under a Metal build that carries the flag (macOS lane). mx.config
accepts unknown keys, so against a build without it both arms run the same
kernel and the comparison is trivially identical; the script refuses to
report that as a pass and exits with a named message instead.
"""
import sys

import mlx.core as mx

from gdn_seq_pf_build import require_flag

mx.random.seed(0)

if not hasattr(mx.fast, "gated_delta_update"):
    sys.exit("no gated_delta_update in this build")
require_flag()

B, T, HK, HV, DK, DV = 2, 4, 16, 32, 128, 128


def bits(a):
    return a.astype(mx.float32).view(mx.uint32)


def make_inputs(vectorized_g, masked):
    q = mx.random.normal((B, T, HK, DK)).astype(mx.bfloat16)
    k = mx.random.normal((B, T, HK, DK)).astype(mx.bfloat16)
    v = mx.random.normal((B, T, HV, DV)).astype(mx.bfloat16)
    if vectorized_g:
        g = mx.random.normal((B, T, HV, DK)).astype(mx.float32)
    else:
        g = mx.random.normal((B, T, HV)).astype(mx.float32)
    beta = mx.random.normal((B, T, HV)).astype(mx.bfloat16)
    state = mx.random.normal((B, HV, DV, DK)).astype(mx.float32)
    # uniform's first positional argument is `low`; the shape is a keyword.
    mask = mx.random.uniform(shape=[B, T]) > 0.25 if masked else None
    return q, k, v, g, beta, state, mask


def run(pf, args):
    with mx.config.scoped_update(MLX_OMARCHY_GDN_SEQ_PF=pf):
        out, state = mx.fast.gated_delta_update(*args[:5], initial_state=args[5], mask=args[6])
        mx.eval(out, state)
    return out, state


def compare(label, args):
    out0, st0 = run(0, args)
    out1, st1 = run(1, args)
    bad_out = int(mx.sum(bits(out0) != bits(out1)).item())
    bad_st = int(mx.sum(bits(st0) != bits(st1)).item())
    n_out, n_st = out0.size, st0.size
    print(
        f"{label}: out {bad_out}/{n_out} mismatched bits, "
        f"state {bad_st}/{n_st} mismatched bits"
    )
    return bad_out + bad_st


total = 0
# Vectorized gamma: the LFM3 (per-channel gate) sequential path.
total += compare("vecg B=2 T=4 Hk=16 Hv=32", make_inputs(True, False))
total += compare("vecg masked", make_inputs(True, True))
# Scalar gamma with T <= 8: also routes to gated_delta_seq.
total += compare("scalar T=4", make_inputs(False, False))
total += compare("scalar masked T=4", make_inputs(False, True))

print("total mismatched bits:", total)
sys.exit(1 if total else 0)
