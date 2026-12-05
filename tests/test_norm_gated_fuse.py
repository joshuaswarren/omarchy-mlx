"""0-ULP bit-exactness test for eager RMSNorm + sigmoid/silu gate fusion."""
import json
import os
import subprocess
import sys
import unittest


class TestNormGatedFuse(unittest.TestCase):
    def test_bit_exact_sigmoid_and_silu(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx, mlx.nn as nn
mx.random.seed(77)
out = {}
for name, shape, act, commuted in [
    ("sigmoid_decode_128", (1, 1, 32, 128), "sigmoid", False),
    ("sigmoid_prefill_128", (1, 64, 32, 128), "sigmoid", False),
    ("sigmoid_commuted_128", (1, 8, 32, 128), "sigmoid", True),
    ("sigmoid_2048", (1, 4, 2048), "sigmoid", False),
    ("silu_decode_128", (1, 1, 32, 128), "silu", False),
    ("silu_prefill_128", (1, 32, 32, 128), "silu", False),
    ("silu_commuted_256", (1, 4, 16, 256), "silu", True),
    ("sigmoid_plan_cache_2nd", (1, 1, 32, 128), "sigmoid", False),
]:
    x = mx.random.normal(shape).astype(mx.bfloat16)
    g = mx.random.normal(shape).astype(mx.bfloat16)
    w = (mx.ones((shape[-1],)) + mx.random.normal((shape[-1],)) * 0.1).astype(mx.bfloat16)
    mx.eval(x, g, w)
    n = mx.fast.rms_norm(x, w, eps=1e-6)
    ga = mx.sigmoid(g.astype(mx.float32)) if act == "sigmoid" else nn.silu(g.astype(mx.float32))
    r = (ga * n).astype(mx.bfloat16) if commuted else (n * ga).astype(mx.bfloat16)
    mx.eval(r)
    out[name] = np.array(r.view(mx.uint16)).tobytes().hex()
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_NORM_GATED_FUSE"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_NORM_GATED_FUSE"] = "1"
        r_off = subprocess.run(
            [sys.executable, "-c", script],
            env=env_off,
            check=True,
            capture_output=True,
            text=True,
        )
        r_on = subprocess.run(
            [sys.executable, "-c", script],
            env=env_on,
            check=True,
            capture_output=True,
            text=True,
        )
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")


if __name__ == "__main__":
    unittest.main()
