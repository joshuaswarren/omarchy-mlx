# wo_a-into-wo_b fold vectorization — ABBA receipt

`omarchy_mlx/phase_gate.py::fold_wo_a_into_wo_b` (WB #260): the host-side
algebraic LoRA fold `M = W_wo_a^T @ A_wo_b` for looped / Inkling2 blocks (the
`_mlx` twin is the device path). It ran an O(k·n·m) pure-Python triple loop.

## Change

- One float64 rank-1 update per `k` row — `np.multiply(wk[:,None], A[kk],
  out=tmp)` then `np.add(out, tmp, out=out)` — accumulating in exactly the
  reference loop's order, so every output element is bit-for-bit the scalar
  fold's (the test pins `assertEqual` float equality and it holds).
- The scalar `if wv == 0.0: continue` skip matters only when an `A` row is
  non-finite (`0.0 * inf` is NaN where the skip is not); the vectorized path
  zeroes dead product rows in that case only. `+= 0.0` is otherwise exact:
  the accumulator can never become -0.0.
- `_fold_wo_a_into_wo_b_ref` keeps the scalar loop as the ABBA legacy arm and
  the parity tests' oracle.

## Bench (Jarvis 6-core, `bench_fold.py`)

k=1024, n=512, m=64 (33.6M product terms), byte-parity asserted every rep,
ABBA-ordered, median of 5:

| arm    | median       |
|--------|--------------|
| scalar | 2099.12 ms   |
| vector | 123.71 ms    |
| speedup| **16.97x**   |

## Parity

24/24 `python -m unittest tests.test_phase_gate` green, incl. new
bit-for-bit twins over random operands (zeros, -0.0, mixed magnitudes) and
non-finite `A` rows interacting with the zero-skip.
