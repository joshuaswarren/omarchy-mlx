"""0-ULP bit-exactness regression test for GatedDeltaPrefillRecur8R2BF16."""
import os
import unittest

try:
    import numpy as np
    import mlx.core as mx
except ImportError:
    np = None
    mx = None


class TestGdnRecur8R2(unittest.TestCase):
    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _run_pair(self, Hv, T, g_dtype, nonzero_h0=False, seed=42):
        mx.random.seed(seed)
        Dk, Dv = 128, 128
        q = (mx.random.normal((1, T, Hv, Dk)) * 0.1).astype(mx.bfloat16)
        k = (mx.random.normal((1, T, Hv, Dk)) * 0.1).astype(mx.bfloat16)
        v = (mx.random.normal((1, T, Hv, Dv)) * 0.1).astype(mx.bfloat16)
        g = mx.sigmoid(mx.random.normal((1, T, Hv))).astype(g_dtype)
        beta = mx.sigmoid(mx.random.normal((1, T, Hv))).astype(mx.bfloat16)
        if nonzero_h0:
            h0 = (mx.random.normal((1, Hv, Dv, Dk)) * 0.05).astype(mx.float32)
        else:
            h0 = mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)
        mx.eval(q, k, v, g, beta, h0)

        prev_rec = os.environ.get("MLX_OMARCHY_GDN_RECUR32")
        prev_r8 = os.environ.get("MLX_OMARCHY_GDN_RECUR8")
        prev_r2 = os.environ.get("MLX_OMARCHY_GDN_RECUR8_R2")
        try:
            os.environ["MLX_OMARCHY_GDN_RECUR32"] = "2"
            os.environ["MLX_OMARCHY_GDN_RECUR8"] = "1"

            os.environ["MLX_OMARCHY_GDN_RECUR8_R2"] = "0"
            y0, hf0 = mx.fast.gated_delta_update(q, k, v, g, beta, h0)
            mx.eval(y0, hf0)

            os.environ["MLX_OMARCHY_GDN_RECUR8_R2"] = "1"
            y1, hf1 = mx.fast.gated_delta_update(q, k, v, g, beta, h0)
            mx.eval(y1, hf1)
        finally:
            for key, val in [
                ("MLX_OMARCHY_GDN_RECUR32", prev_rec),
                ("MLX_OMARCHY_GDN_RECUR8", prev_r8),
                ("MLX_OMARCHY_GDN_RECUR8_R2", prev_r2),
            ]:
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = val

        np.testing.assert_array_equal(
            np.array(y0.view(mx.uint16)),
            np.array(y1.view(mx.uint16)),
            err_msg=f"y mismatch for Hv={Hv} T={T} g={g_dtype} nonzero_h0={nonzero_h0}",
        )
        np.testing.assert_array_equal(
            np.array(hf0.view(mx.uint32)),
            np.array(hf1.view(mx.uint32)),
            err_msg=f"hf mismatch for Hv={Hv} T={T} g={g_dtype} nonzero_h0={nonzero_h0}",
        )

    def test_bit_exact_against_recur8(self):
        for Hv in (16, 32):
            for T in (128, 137, 512):
                self._run_pair(Hv, T, mx.bfloat16, nonzero_h0=False, seed=Hv + T)
        self._run_pair(32, 256, mx.float32, nonzero_h0=True, seed=99)


if __name__ == "__main__":
    unittest.main()
