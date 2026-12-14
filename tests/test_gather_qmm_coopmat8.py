import os
import sys
import unittest

try:
    import numpy as np
    import mlx.core as mx
except ImportError:
    np = None
    mx = None


def _ref_gather_qmm_fp64(x, wq, sc, bi, rhs_np, bits, gs, dtype=None):
    w_deq = mx.dequantize(wq, sc, bi, group_size=gs, bits=bits, dtype=dtype or mx.bfloat16)
    mx.eval(w_deq)
    x_np = np.array(x.astype(mx.float32)).astype(np.float64)
    w_np = np.array(w_deq.astype(mx.float32)).astype(np.float64)
    B = rhs_np.shape[0]
    N = w_np.shape[1]
    ref = np.empty((B, 1, N), dtype=np.float64)
    for i in range(B):
        xi = x_np[0, 0] if x_np.shape[0] == 1 else x_np[i, 0]
        ref[i, 0] = xi @ w_np[rhs_np[i]].T
    return ref


class TestGatherQmmCoopmat8(unittest.TestCase):
    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _check_case(self, E, B, K, N, bits, gs, seed=42, broadcast_x=False, dtype=None):
        dtype = dtype or mx.bfloat16
        mx.random.seed(seed)
        x_rows = 1 if broadcast_x else B
        x = (mx.random.normal((x_rows, 1, K)) * 0.5).astype(dtype)
        w_f = (mx.random.normal((E, N, K)) * 0.25).astype(dtype)
        wq, sc, bi = mx.quantize(w_f, group_size=gs, bits=bits)
        rng = np.random.default_rng(seed + B + bits)
        # Include singletons, partial tails (1..7), and full/multi-tile runs (8..40)
        rhs_np = np.sort(rng.integers(0, E, size=B, dtype=np.uint32))
        rhs = mx.array(rhs_np)
        mx.eval(x, wq, sc, bi, rhs)

        # lhs_indices=None + sorted_indices=True sets right_sorted_=True in MLX ops.cpp
        out = mx.gather_qmm(
            x, wq, sc, bi,
            rhs_indices=rhs,
            transpose=True,
            group_size=gs,
            bits=bits,
            sorted_indices=True,
        )
        mx.eval(out)
        out_np = np.array(out.astype(mx.float32)).astype(np.float64)
        self.assertEqual(out.dtype, dtype)
        ref_np = _ref_gather_qmm_fp64(x, wq, sc, bi, rhs_np, bits, gs, dtype)
        self.assertFalse(np.isnan(out_np).any(), f"NaN in output for b={bits} g={gs}")
        rms_err = float(np.sqrt(np.mean((out_np - ref_np) ** 2)))
        rms_ref = float(np.sqrt(np.mean(ref_np ** 2)))
        rel_rms = rms_err / max(rms_ref, 1e-12)
        self.assertLess(
            rel_rms,
            0.005,
            f"rel_rms={rel_rms:.6f} exceeded 0.005 for E={E} B={B} K={K} N={N} b={bits} g={gs}",
        )

    def test_q4_group_sizes_and_ragged_runs(self):
        for gs, K in [(32, 128), (64, 128), (128, 256)]:
            self._check_case(E=8, B=97, K=K, N=128, bits=4, gs=gs, seed=100 + gs)

    def test_q8_group_sizes_and_ragged_runs(self):
        for gs, K in [(32, 128), (64, 128), (128, 256)]:
            self._check_case(E=8, B=83, K=K, N=128, bits=8, gs=gs, seed=200 + gs)

    def test_q5_forced_coopmat8(self):
        if os.environ.get("MLX_OMARCHY_GATHER_QMM_COOPMAT8") != "1":
            self.skipTest("5-bit coopmat8 requires MLX_OMARCHY_GATHER_QMM_COOPMAT8=1")
        for gs in [32, 64, 128]:
            self._check_case(E=8, B=73, K=128, N=128, bits=5, gs=gs, seed=300 + gs)

    def test_f16_q4_q8_group_sizes_and_ragged_runs(self):
        # f16 build of the tile (GatherQmmTileAffineCoopmat8F16): ragged runs
        # below the row floor, plus a 32 rows/expert case the G14C default admits.
        for bits, gs, K in [(4, 32, 128), (4, 64, 128), (4, 128, 256), (8, 64, 128)]:
            self._check_case(E=8, B=97, K=K, N=128, bits=bits, gs=gs,
                             seed=500 + gs + bits, dtype=mx.float16)
        self._check_case(E=32, B=1024, K=512, N=256, bits=4, gs=64, seed=511,
                         dtype=mx.float16)
        self._check_case(E=8, B=75, K=128, N=128, bits=4, gs=64, seed=512,
                         broadcast_x=True, dtype=mx.float16)

    def test_broadcast_x_and_large_moe_shapes(self):
        self._check_case(E=8, B=75, K=128, N=128, bits=4, gs=64, seed=401, broadcast_x=True)
        self._check_case(E=8, B=75, K=128, N=64, bits=4, gs=64, seed=404)
        self._check_case(E=8, B=75, K=128, N=192, bits=4, gs=64, seed=405)
        self._check_case(E=32, B=512, K=2048, N=512, bits=4, gs=64, seed=402)
        self._check_case(E=32, B=512, K=512, N=2048, bits=4, gs=64, seed=403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
