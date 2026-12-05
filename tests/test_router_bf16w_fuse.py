"""Accuracy and dispatch-reduction test for bf16-weight -> f32-logits router matmul fold."""
import json
import os
import subprocess
import sys
import unittest


class TestRouterBf16wFuse(unittest.TestCase):
    def test_accuracy_and_dispatch_reduction(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx, mlx.nn as nn
mx.random.seed(123)
out = {}
for name, b, s, e, k in [
    ("decode_256_2048", 1, 1, 256, 2048),
    ("prefill_3_256_2048", 1, 3, 256, 2048),
    ("prefill_4_256_2048", 1, 4, 256, 2048),
    ("prefill_5_256_2048", 1, 5, 256, 2048),
    ("prefill_64_256_2048", 1, 64, 256, 2048),
    ("batched_e60_k256", 2, 7, 60, 256),
    ("m2d_e128_k512", 0, 16, 128, 512),
]:
    sh = (s, k) if b == 0 else (b, s, k)
    x = mx.random.normal(sh).astype(mx.bfloat16)
    w = (mx.random.normal((e, k)) * (1.0 / (k ** 0.5))).astype(mx.bfloat16)
    mx.eval(x, w)
    y = x.astype(mx.float32) @ w.T
    mx.eval(y)
    xf = np.array(x.astype(mx.float32), dtype=np.float64)
    wf = np.array(w.astype(mx.float32), dtype=np.float64)
    ref = xf @ wf.T
    got = np.array(y, dtype=np.float64)
    out[name] = float(np.max(np.abs(got - ref)))
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_ROUTER_BF16W_FUSE"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_ROUTER_BF16W_FUSE"] = "1"

        r_off = subprocess.run(
            [sys.executable, "-c", script],
            env=env_off, check=True, capture_output=True, text=True,
        )
        r_on = subprocess.run(
            [sys.executable, "-c", script],
            env=env_on, check=True, capture_output=True, text=True,
        )
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertLess(d_off[k], 1e-4, f"unfused fp64 error too high on {k}: {d_off[k]}")
            self.assertLess(d_on[k], 1e-4, f"fp64 error too high on {k}: {d_on[k]}")
            self.assertLessEqual(d_on[k], max(d_off[k] * 4.0, 2e-5), f"error regression on {k}: on={d_on[k]} off={d_off[k]}")

        # Verify CopyGeneralBF16 + 2x CastBF16F32 + Matmul collapse to 1 dispatch.
        trace_script = r"""
import mlx.core as mx
x = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
w = mx.zeros((256, 2048), dtype=mx.bfloat16)
mx.eval(x, w)
y = x.astype(mx.float32) @ w.T
mx.eval(y)
"""
        env_tr_on = env_on.copy()
        env_tr_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env_tr_off = env_off.copy()
        env_tr_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        t_on = subprocess.run([sys.executable, "-c", trace_script], env=env_tr_on, check=True, capture_output=True, text=True)
        t_off = subprocess.run([sys.executable, "-c", trace_script], env=env_tr_off, check=True, capture_output=True, text=True)
        n_on = t_on.stderr.count("[rtmod] DISPATCH kernel=")
        n_off = t_off.stderr.count("[rtmod] DISPATCH kernel=")
        self.assertLessEqual(n_on, n_off - 3, f"expected >=3 fewer dispatches, got on={n_on} off={n_off}")


if __name__ == "__main__":
    unittest.main()
