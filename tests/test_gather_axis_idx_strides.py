"""Parity for strided/broadcast index arrays riding GatherAxis in place.

indices that arrive strided (slices, every-k, broadcast stride-0 dims)
previously densified through ensure_dense; the kernel now walks the
index layout via out_strides[] + matrix_k. Same values read -> 0-ULP.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _print_provenance() -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from mlx_provenance import installed_provenance, provenance_line  # type: ignore

    print(provenance_line(installed_provenance()), flush=True)


def main() -> int:
    import mlx.core as mx
    import numpy as np

    _print_provenance()
    rng = np.random.default_rng(11)
    fails = 0

    def check(name, src_shape, axis, idx_make, dtype=mx.bfloat16):
        nonlocal fails
        mx.random.seed(7)
        src = (mx.random.normal(src_shape, dtype=mx.float32) * 0.5).astype(dtype)
        idx = idx_make(mx)
        mx.eval(src, idx)

        os.environ["MLX_OMARCHY_GATHER_AXIS_IDX_STRIDES"] = "0"
        ref = mx.take_along_axis(src, idx, axis=axis)
        mx.eval(ref)
        os.environ.pop("MLX_OMARCHY_GATHER_AXIS_IDX_STRIDES", None)
        out = mx.take_along_axis(src, idx, axis=axis)
        mx.eval(out)
        d = float(
            mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
        ok = d == 0.0
        fails += 0 if ok else 1
        print(f"gather_axis_idx {name}: {'bit-exact' if ok else f'DIFF={d}'}")

    K, B, N, D = 6, 2, 5, 64
    # Dense baseline
    check("dense_i32", (B, K, D), 1,
          lambda mx: mx.array(rng.integers(0, K, (B, N, D)), dtype=mx.int32))
    # Strided idx: slice of a wider array (offset + shared buffer)
    def strided(mx):
        wide = mx.array(rng.integers(0, K, (B, N + 3, D)), dtype=mx.int32)
        return wide[:, 2:2 + N, :]
    check("strided_slice_i32", (B, K, D), 1, strided)
    # Every-k strided
    check("strided_step_i32", (B, K, D), 1,
          lambda mx: mx.array(rng.integers(0, K, (B, 2 * N, D)), dtype=mx.int32)[:, ::2, :])
    # Broadcast stride-0 dims (the conv-state pos pattern)
    def bcast(mx):
        ends = mx.array([1, 3], dtype=mx.int32)
        pos = (ends[:, None] + mx.arange(N, dtype=mx.int32))[..., None]
        return mx.broadcast_to(pos, (B, N, D))
    check("bcast_stride0_i32", (B, K, D), 1, bcast)
    # i64 strided
    check("strided_i64", (B, K, D), 1,
          lambda mx: mx.array(rng.integers(0, K, (B, 2 * N, D)), dtype=mx.int64)[:, ::2, :])
    # axis 0 gather, strided
    check("axis0_strided_i32", (K, D), 0,
          lambda mx: mx.array(rng.integers(0, K, (2 * N, D)), dtype=mx.int32)[::2, :])
    # u32
    check("strided_u32", (B, K, D), 1,
          lambda mx: mx.array(
              rng.integers(0, K, (B, 2 * N, D), dtype=np.uint32))[:, ::2, :])
    # Negative-stride idx falls back to the dense path (must still match)
    check("neg_stride_fallback_i32", (B, K, D), 1,
          lambda mx: mx.array(rng.integers(0, K, (B, N, D)), dtype=mx.int32)[:, ::-1, :])

    print("ALL_GATHER_AXIS_IDX_STRIDES_PASS" if fails == 0 else "FAILURES")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
