# M5 Max word-per-lane 3/5-bit gather_qmm decode (PR 1628 head 0edf17d35)

Measured on an Apple M5 Max (G17C) with the lab's packaged Vulkan ICD, wheel `mlx 0.32.4.dev202612030030+0edf17d35`
(the head of PR 1628 before its main merges; the kernels and gates did not change after it). `default` is the
route with no switches set; `flags` sets `MLX_OMARCHY_GATHER_QMM_WORD=1 MLX_OMARCHY_GATHER_QMM_WORD2=1
MLX_OMARCHY_GATHER_QMM_WORD_STREAM=1`. Only `WORD_STREAM` applies to 3-bit and 5-bit calls, so for those rows `flags`
is the route PR 1633 makes the default.

## Call time

```sh
for n_k in "4096 8192" "8192 4096"; do
  python3 gqmm_bank.py $n_k                       # default
  MLX_OMARCHY_GATHER_QMM_WORD=1 MLX_OMARCHY_GATHER_QMM_WORD2=1 MLX_OMARCHY_GATHER_QMM_WORD_STREAM=1 \
    python3 gqmm_bank.py $n_k                     # flags
done
```

A bank of 64 experts, 8 picked per call, 16 calls per `mx.eval`, median of 15 runs after 3 warm-up runs.
`batched_ms_per_call` is the number quoted in `docs/compatibility.md`.

```text
mlx 0.32.4.dev202612030030+0edf17d35
## route=default w=(4096,8192)
mxfp4_q4_g32_bf16 bank_MiB=1088 one_call_per_eval_ms=1.371 batched_ms_per_call=1.027 (138.8 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.029 (138.6 GB/s)
affine_q4_g64_bf16 bank_MiB=1152 one_call_per_eval_ms=5.880 batched_ms_per_call=5.388 (28.0 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.405 (27.9 GB/s)
affine_q2_g64_bf16 bank_MiB=640 one_call_per_eval_ms=5.749 batched_ms_per_call=5.411 (15.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.408 (15.5 GB/s)
affine_q2_g128_bf16 bank_MiB=576 one_call_per_eval_ms=5.691 batched_ms_per_call=5.360 (14.1 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.370 (14.1 GB/s)
affine_q3_g64_f16 bank_MiB=896 one_call_per_eval_ms=9.333 batched_ms_per_call=8.951 (13.1 GB/s over 8 experts)
  shared_x_batched_ms_per_call=8.940 (13.1 GB/s)
affine_q3_g64_bf16 bank_MiB=896 one_call_per_eval_ms=31.076 batched_ms_per_call=22.189 (5.3 GB/s over 8 experts)
  shared_x_batched_ms_per_call=22.169 (5.3 GB/s)
affine_q5_g64_bf16 bank_MiB=1408 one_call_per_eval_ms=31.182 batched_ms_per_call=23.156 (8.0 GB/s over 8 experts)
  shared_x_batched_ms_per_call=23.103 (8.0 GB/s)
## route=default w=(8192,4096)
mxfp4_q4_g32_bf16 bank_MiB=1088 one_call_per_eval_ms=1.286 batched_ms_per_call=1.030 (138.4 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.035 (137.8 GB/s)
affine_q4_g64_bf16 bank_MiB=1152 one_call_per_eval_ms=5.717 batched_ms_per_call=5.487 (27.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.493 (27.5 GB/s)
affine_q2_g64_bf16 bank_MiB=640 one_call_per_eval_ms=5.903 batched_ms_per_call=5.517 (15.2 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.510 (15.2 GB/s)
affine_q2_g128_bf16 bank_MiB=576 one_call_per_eval_ms=5.683 batched_ms_per_call=5.464 (13.8 GB/s over 8 experts)
  shared_x_batched_ms_per_call=5.469 (13.8 GB/s)
affine_q3_g64_f16 bank_MiB=896 one_call_per_eval_ms=9.367 batched_ms_per_call=9.060 (13.0 GB/s over 8 experts)
  shared_x_batched_ms_per_call=9.051 (13.0 GB/s)
affine_q3_g64_bf16 bank_MiB=896 one_call_per_eval_ms=23.786 batched_ms_per_call=21.937 (5.4 GB/s over 8 experts)
  shared_x_batched_ms_per_call=21.899 (5.4 GB/s)
affine_q5_g64_bf16 bank_MiB=1408 one_call_per_eval_ms=25.340 batched_ms_per_call=22.769 (8.1 GB/s over 8 experts)
  shared_x_batched_ms_per_call=22.653 (8.1 GB/s)
## route=flags w=(4096,8192)
mxfp4_q4_g32_bf16 bank_MiB=1088 one_call_per_eval_ms=1.367 batched_ms_per_call=1.028 (138.7 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.028 (138.7 GB/s)
affine_q4_g64_bf16 bank_MiB=1152 one_call_per_eval_ms=1.529 batched_ms_per_call=1.126 (134.1 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.127 (133.9 GB/s)
affine_q2_g64_bf16 bank_MiB=640 one_call_per_eval_ms=1.273 batched_ms_per_call=1.083 (77.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.097 (76.4 GB/s)
affine_q2_g128_bf16 bank_MiB=576 one_call_per_eval_ms=1.285 batched_ms_per_call=1.083 (69.7 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.084 (69.6 GB/s)
affine_q3_g64_f16 bank_MiB=896 one_call_per_eval_ms=1.148 batched_ms_per_call=0.943 (124.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=0.948 (123.9 GB/s)
affine_q3_g64_bf16 bank_MiB=896 one_call_per_eval_ms=1.190 batched_ms_per_call=0.981 (119.7 GB/s over 8 experts)
  shared_x_batched_ms_per_call=0.983 (119.5 GB/s)
affine_q5_g64_bf16 bank_MiB=1408 one_call_per_eval_ms=1.201 batched_ms_per_call=1.006 (183.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.006 (183.5 GB/s)
## route=flags w=(8192,4096)
mxfp4_q4_g32_bf16 bank_MiB=1088 one_call_per_eval_ms=1.304 batched_ms_per_call=1.034 (138.0 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.033 (138.0 GB/s)
affine_q4_g64_bf16 bank_MiB=1152 one_call_per_eval_ms=1.381 batched_ms_per_call=1.203 (125.5 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.205 (125.3 GB/s)
affine_q2_g64_bf16 bank_MiB=640 one_call_per_eval_ms=1.313 batched_ms_per_call=1.140 (73.6 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.150 (72.9 GB/s)
affine_q2_g128_bf16 bank_MiB=576 one_call_per_eval_ms=1.342 batched_ms_per_call=1.138 (66.3 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.139 (66.3 GB/s)
affine_q3_g64_f16 bank_MiB=896 one_call_per_eval_ms=1.156 batched_ms_per_call=0.982 (119.6 GB/s over 8 experts)
  shared_x_batched_ms_per_call=0.984 (119.4 GB/s)
affine_q3_g64_bf16 bank_MiB=896 one_call_per_eval_ms=1.193 batched_ms_per_call=1.016 (115.6 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.016 (115.6 GB/s)
affine_q5_g64_bf16 bank_MiB=1408 one_call_per_eval_ms=1.214 batched_ms_per_call=1.045 (176.6 GB/s over 8 experts)
  shared_x_batched_ms_per_call=1.047 (176.3 GB/s)
```

## Error against fp64

`gqmm_numerics.py` compares 8 calls of 8 picked experts (N 4096, K 8192, 16 experts) with a float64 host
contraction of the dequantized weights, once per route; `gqmm_numerics_diff.py` then compares the two routes'
outputs. `synthetic` uses random weights. `real L5 fc1` (`GQ_SRC` set) loads 16 routed experts of layer 5 of a real
mxfp4 MoE checkpoint (the section label in the raw output is shortened from the lab's model codename), dequantizes them and re-quantizes them to the affine format under test. The `flags` arm
set `MLX_OMARCHY_GATHER_QMM_WORD_STREAM=1` for the 3-bit and 5-bit rows; the output file does not record the
FLAGS value, and the nonzero 3-bit and 5-bit route differences show that a different kernel ran.

```text
### synthetic
## affine:4:64:bf16 route=default
affine_q4_g64_bf16: rel_l2_err=4.914e-03 out_rounding_floor=1.659e-03 max_abs_err=4.351e-02 ref_max=9.840e+00 cos=0.99998792 nan=0
## affine:4:64:bf16 route=flags
affine_q4_g64_bf16: rel_l2_err=4.915e-03 out_rounding_floor=1.659e-03 max_abs_err=4.351e-02 ref_max=9.840e+00 cos=0.99998792 nan=0
## affine:2:64:bf16 route=default
affine_q2_g64_bf16: rel_l2_err=3.945e-03 out_rounding_floor=1.667e-03 max_abs_err=4.008e-02 ref_max=1.077e+01 cos=0.99999222 nan=0
## affine:2:64:bf16 route=flags
affine_q2_g64_bf16: rel_l2_err=3.945e-03 out_rounding_floor=1.667e-03 max_abs_err=4.008e-02 ref_max=1.077e+01 cos=0.99999222 nan=0
## affine:3:64:f16 route=default
affine_q3_g64_f16: rel_l2_err=5.858e-04 out_rounding_floor=2.069e-04 max_abs_err=5.396e-03 ref_max=9.733e+00 cos=0.99999983 nan=0
## affine:3:64:f16 route=flags
affine_q3_g64_f16: rel_l2_err=5.858e-04 out_rounding_floor=2.069e-04 max_abs_err=5.396e-03 ref_max=9.733e+00 cos=0.99999983 nan=0
## affine:3:64:bf16 route=default
affine_q3_g64_bf16: rel_l2_err=4.662e-03 out_rounding_floor=1.658e-03 max_abs_err=4.637e-02 ref_max=9.669e+00 cos=0.99998913 nan=0
## affine:3:64:bf16 route=flags
affine_q3_g64_bf16: rel_l2_err=4.662e-03 out_rounding_floor=1.658e-03 max_abs_err=4.637e-02 ref_max=9.669e+00 cos=0.99998914 nan=0
## affine:5:64:bf16 route=default
affine_q5_g64_bf16: rel_l2_err=5.003e-03 out_rounding_floor=1.658e-03 max_abs_err=4.355e-02 ref_max=1.010e+01 cos=0.99998748 nan=0
## affine:5:64:bf16 route=flags
affine_q5_g64_bf16: rel_l2_err=5.003e-03 out_rounding_floor=1.658e-03 max_abs_err=4.355e-02 ref_max=1.010e+01 cos=0.99998748 nan=0
default-4-64-bf16 vs flags-4-64-bf16: rel_l2_diff=1.996e-05 max_abs_diff=1.562e-02
default-2-64-bf16 vs flags-2-64-bf16: rel_l2_diff=1.556e-05 max_abs_diff=7.812e-03
default-3-64-f16 vs flags-3-64-f16: rel_l2_diff=8.421e-06 max_abs_diff=3.906e-03
default-3-64-bf16 vs flags-3-64-bf16: rel_l2_diff=6.056e-05 max_abs_diff=1.562e-02
default-5-64-bf16 vs flags-5-64-bf16: rel_l2_diff=7.203e-05 max_abs_diff=3.125e-02
### real L5 fc1
## affine:4:64:bf16 route=default
affine_q4_g64_bf16: rel_l2_err=5.078e-03 out_rounding_floor=1.666e-03 max_abs_err=5.217e-02 ref_max=8.892e+00 cos=0.99998712 nan=0
## affine:4:64:bf16 route=flags
affine_q4_g64_bf16: rel_l2_err=5.078e-03 out_rounding_floor=1.666e-03 max_abs_err=5.217e-02 ref_max=8.892e+00 cos=0.99998712 nan=0
## affine:2:64:bf16 route=default
affine_q2_g64_bf16: rel_l2_err=1.661e-03 out_rounding_floor=1.661e-03 max_abs_err=1.559e-02 ref_max=8.751e+00 cos=0.99999862 nan=0
## affine:2:64:bf16 route=flags
affine_q2_g64_bf16: rel_l2_err=1.661e-03 out_rounding_floor=1.661e-03 max_abs_err=1.559e-02 ref_max=8.751e+00 cos=0.99999862 nan=0
## affine:3:64:f16 route=default
affine_q3_g64_f16: rel_l2_err=3.943e-04 out_rounding_floor=2.078e-04 max_abs_err=3.789e-03 ref_max=9.039e+00 cos=0.99999992 nan=0
## affine:3:64:f16 route=flags
affine_q3_g64_f16: rel_l2_err=3.943e-04 out_rounding_floor=2.078e-04 max_abs_err=3.789e-03 ref_max=9.039e+00 cos=0.99999992 nan=0
## affine:3:64:bf16 route=default
affine_q3_g64_bf16: rel_l2_err=2.956e-03 out_rounding_floor=1.661e-03 max_abs_err=2.918e-02 ref_max=9.048e+00 cos=0.99999564 nan=0
## affine:3:64:bf16 route=flags
affine_q3_g64_bf16: rel_l2_err=2.956e-03 out_rounding_floor=1.661e-03 max_abs_err=2.918e-02 ref_max=9.048e+00 cos=0.99999564 nan=0
## affine:5:64:bf16 route=default
affine_q5_g64_bf16: rel_l2_err=4.099e-03 out_rounding_floor=1.654e-03 max_abs_err=3.369e-02 ref_max=8.820e+00 cos=0.99999165 nan=0
## affine:5:64:bf16 route=flags
affine_q5_g64_bf16: rel_l2_err=4.099e-03 out_rounding_floor=1.654e-03 max_abs_err=3.369e-02 ref_max=8.820e+00 cos=0.99999165 nan=0
default-4-64-bf16 vs flags-4-64-bf16: rel_l2_diff=1.909e-05 max_abs_diff=7.812e-03
default-2-64-bf16 vs flags-2-64-bf16: rel_l2_diff=1.552e-05 max_abs_diff=7.812e-03
default-3-64-f16 vs flags-3-64-f16: rel_l2_diff=8.160e-06 max_abs_diff=1.953e-03
default-3-64-bf16 vs flags-3-64-bf16: rel_l2_diff=3.650e-05 max_abs_diff=7.812e-03
default-5-64-bf16 vs flags-5-64-bf16: rel_l2_diff=4.425e-05 max_abs_diff=7.812e-03
```

## Scripts

`gqmm_bank.py`

```python
"""M5 batched mx.gather_qmm on a 64-expert bank: 16 calls per mx.eval, 8 picked experts per call.

Bank per format: 64 experts of w=(N_OUT, K), quantized. Each call reads 8 experts; GB/s counts those
8 experts' weight + scale + bias bytes. Calls cycle through different expert picks.
"""
import statistics
import sys
import time

import mlx.core as mx

K, N_OUT, EXPERTS, PICK, CALLS, RUNS = 8192, 2048, 64, 8, 16, 15
if len(sys.argv) == 3:
    N_OUT, K = int(sys.argv[1]), int(sys.argv[2])
CONFIGS = [("mxfp4", 4, 32, mx.bfloat16), ("affine", 4, 64, mx.bfloat16), ("affine", 2, 64, mx.bfloat16),
           ("affine", 2, 128, mx.bfloat16), ("affine", 3, 64, mx.float16), ("affine", 3, 64, mx.bfloat16),
           ("affine", 5, 64, mx.bfloat16)]


def med_ms(fn):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(RUNS):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def main():
    for mode, bits, gs, dt in CONFIGS:
        # One binding caps at 2 GiB on this device, so build the bank in 8-expert chunks.
        parts = []
        for c in range(0, EXPERTS, 8):
            w = mx.random.normal((8, N_OUT, K), key=mx.random.key(c)).astype(dt)
            q = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
            mx.eval(*q)
            parts.append(q)
            del w, q
        wq = mx.concatenate([p[0] for p in parts])
        s = mx.concatenate([p[1] for p in parts])
        b = mx.concatenate([p[2] for p in parts]) if mode == "affine" else None
        mx.eval(wq, s, *([b] if b is not None else []))
        del parts
        bank = wq.nbytes + s.nbytes + (b.nbytes if b is not None else 0)
        per_expert = bank / EXPERTS
        x = mx.random.normal((PICK, 1, K)).astype(dt)
        picks = [mx.array([(c * PICK + j * 7) % EXPERTS for j in range(PICK)], dtype=mx.uint32) for c in range(CALLS)]
        mx.eval(x, *picks)

        def call(idx):
            return mx.gather_qmm(x, wq, s, b, rhs_indices=idx, transpose=True, group_size=gs, bits=bits, mode=mode)

        one = med_ms(lambda: mx.eval(call(picks[0])))
        batched = med_ms(lambda: mx.eval(*[call(p) for p in picks])) / CALLS
        read = per_expert * PICK
        print(f"{mode}_q{bits}_g{gs}_{'bf16' if dt == mx.bfloat16 else 'f16'} bank_MiB={bank / 2**20:.0f} "
              f"one_call_per_eval_ms={one:.3f} batched_ms_per_call={batched:.3f} "
              f"({read / batched / 1e6:.1f} GB/s over {PICK} experts)", flush=True)
        xb = mx.random.normal((1, 1, K)).astype(dt)
        mx.eval(xb)
        bcast = med_ms(lambda: mx.eval(*[mx.gather_qmm(xb, wq, s, b, rhs_indices=p, transpose=True, group_size=gs,
                                                       bits=bits, mode=mode) for p in picks])) / CALLS
        print(f"  shared_x_batched_ms_per_call={bcast:.3f} ({read / bcast / 1e6:.1f} GB/s)", flush=True)
        del wq, s, b
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`gqmm_numerics.py`

```python
"""gather_qmm numerics vs an fp64 CPU reference, for one quant format, on the current env's GPU route.

Usage: gqmm_numerics.py MODE BITS GS OUT.npz
Reference: weights dequantized on the CPU stream, x @ w.T in float64 (numpy). Same seeds every run,
so two runs with different MLX_OMARCHY_* env vars can also be diffed against each other.
"""
import sys

import os
import mlx.core as mx
import numpy as np

N_OUT, K, EXPERTS, PICK, CALLS = 4096, 8192, 16, 8, 8


def main():
    mode, bits, gs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    dt = mx.float16 if len(sys.argv) > 5 and sys.argv[5] == "f16" else mx.bfloat16
    src = os.environ.get("GQ_SRC")  # "shard.safetensors|prefix": real mxfp4 experts, dequantized then re-quantized
    with mx.stream(mx.cpu):
        if src:
            path, prefix = src.split("|")
            d = mx.load(path)
            w = mx.dequantize(d[prefix + ".weight"][:EXPERTS], d[prefix + ".scales"][:EXPERTS], None,
                              group_size=32, bits=4, mode="mxfp4").astype(dt)
            mx.eval(w)
            del d
        else:
            w = (mx.random.normal((EXPERTS, N_OUT, K), key=mx.random.key(1)) * 0.02).astype(dt)
        q = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
        mx.eval(*q)
        del w
        wq, s = q[0], q[1]
        b = q[2] if mode == "affine" else None
        wd = np.array(mx.dequantize(wq, s, b, group_size=gs, bits=bits, mode=mode).astype(mx.float32))
    rng = np.random.default_rng(7)
    xs = rng.standard_normal((CALLS, PICK, 1, K)).astype(np.float32)
    x_bf = [mx.array(xs[c]).astype(dt) for c in range(CALLS)]
    picks = [rng.choice(EXPERTS, PICK, replace=False).astype(np.uint32) for _ in range(CALLS)]
    gpu = mx.stack([mx.gather_qmm(x_bf[c], wq, s, b, rhs_indices=mx.array(picks[c]), transpose=True,
                                  group_size=gs, bits=bits, mode=mode) for c in range(CALLS)])
    g = np.array(gpu.astype(mx.float32), dtype=np.float64).reshape(CALLS, PICK, N_OUT)
    ref = np.empty_like(g)
    for c in range(CALLS):
        xr = np.array(x_bf[c].astype(mx.float32), dtype=np.float64).reshape(PICK, K)
        for j, e in enumerate(picks[c]):
            ref[c, j] = wd[e].astype(np.float64) @ xr[j]
    err = g - ref
    rel = np.linalg.norm(err) / np.linalg.norm(ref)
    cos = float(np.sum(g * ref) / (np.linalg.norm(g) * np.linalg.norm(ref)))
    ref_bf = np.array(mx.array(ref.astype(np.float32)).astype(dt).astype(mx.float32), dtype=np.float64)
    floor = np.linalg.norm(ref_bf - ref) / np.linalg.norm(ref)
    print(f"{mode}_q{bits}_g{gs}_{'f16' if dt == mx.float16 else 'bf16'}: rel_l2_err={rel:.3e} "
          f"out_rounding_floor={floor:.3e} max_abs_err={np.abs(err).max():.3e} "
          f"ref_max={np.abs(ref).max():.3e} cos={cos:.8f} nan={int(np.isnan(g).sum())}", flush=True)
    np.savez(out, g=g)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`gqmm_numerics_diff.py`

```python
"""Diff saved gqmm_numerics.py outputs between two routes: args A:B name pairs of num-<name>.npz files."""
import sys

import numpy as np

for pair in sys.argv[1:]:
    a, b = pair.split(":")
    x = np.load(f"num-{a}.npz")["g"]
    y = np.load(f"num-{b}.npz")["g"]
    print(f"{a} vs {b}: rel_l2_diff={np.linalg.norm(x - y) / np.linalg.norm(x):.3e} "
          f"max_abs_diff={np.abs(x - y).max():.3e}")
```
