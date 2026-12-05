"""0-ULP bit-exactness regression test for FastNormGated(Only)Sg128BF16."""
import os
import unittest

try:
    import numpy as np
    import mlx.core as mx
except ImportError:
    np = None
    mx = None


class TestNormGatedSg128(unittest.TestCase):
    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _run_toggle(self, fn):
        prev = os.environ.get("MLX_OMARCHY_NORM_GATED_SG128")
        try:
            os.environ["MLX_OMARCHY_NORM_GATED_SG128"] = "0"
            y0 = fn()
            mx.eval(y0)
            os.environ["MLX_OMARCHY_NORM_GATED_SG128"] = "1"
            y1 = fn()
            mx.eval(y1)
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_NORM_GATED_SG128", None)
            else:
                os.environ["MLX_OMARCHY_NORM_GATED_SG128"] = prev
        np.testing.assert_array_equal(
            np.array(y0.view(mx.uint16)),
            np.array(y1.view(mx.uint16)),
        )

    def test_rms_norm_gated_and_scaled_bit_exact(self):
        for rows in (1, 3, 4, 17, 256, 4096):
            mx.random.seed(rows)
            x = (mx.random.normal((1, rows, 128)) * 0.5).astype(mx.bfloat16)
            w = (mx.random.normal((128,)) * 0.5 + 1.0).astype(mx.bfloat16)
            w_scalar = mx.array([1.0], dtype=mx.bfloat16)
            g = (mx.random.normal((1, rows, 128)) * 0.5).astype(mx.bfloat16)
            mx.eval(x, w, w_scalar, g)

            if hasattr(mx.fast, "rms_norm_gated"):
                self._run_toggle(
                    lambda: mx.fast.rms_norm_gated(x, g, w, 1e-6)
                )
                self._run_toggle(
                    lambda: mx.fast.rms_norm_gated(x, g, w_scalar, 1e-6)
                )
            if hasattr(mx.fast, "rms_norm_scaled"):
                self._run_toggle(
                    lambda: mx.fast.rms_norm_scaled(x, w, 0.08838835, 1e-6)
                )
                self._run_toggle(
                    lambda: mx.fast.rms_norm_scaled(x, None, 0.08838835, 1e-6)
                )


if __name__ == "__main__":
    unittest.main()
