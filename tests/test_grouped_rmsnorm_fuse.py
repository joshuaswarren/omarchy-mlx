"""0-ULP bit-exactness and dispatch-reduction test for grouped RMSNorm fusion."""
import json
import os
import subprocess
import sys
import unittest


class TestGroupedRmsNormFuse(unittest.TestCase):
    def test_bit_exact_and_dispatch_reduction(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        code = r"""
import json, numpy as np, mlx.core as mx
mx.random.seed(123)

def run_grouped(x, w, g_dim, eps=1e-6, w_left=False):
    sh = x.shape
    y = mx.fast.rms_norm(x.reshape(*sh[:-1], -1, g_dim), None, eps=eps).reshape(sh)
    return (w * y) if w_left else (y * w)

def run_grouped_direct(x4, w, eps=1e-6):
    y = mx.fast.rms_norm(x4, None, eps=eps).reshape(*x4.shape[:-2], -1)
    return y * w

out = {}
for name, sh, g_dim, w_left in [
    ("qwen4_decode_4x2048", (1, 1, 8192), 2048, False),
    ("qwen4_s8_4x2048_wleft", (1, 8, 8192), 2048, True),
    ("qwen4_prefill_32x4x2048", (1, 32, 8192), 2048, False),
    ("width_256_g4", (2, 7, 1024), 256, False),
    ("width_128_g8", (1, 5, 1024), 128, False),
    ("width_2560_g2", (1, 2, 5120), 2560, False),
    ("width_4096_g2", (1, 2, 8192), 4096, False),
    ("width_384_g3_fallback", (2, 3, 1152), 384, True),
]:
    x = (mx.random.normal(sh) * 0.5).astype(mx.bfloat16)
    w = (mx.random.normal((sh[-1],)) * 0.5 + 1.0).astype(mx.bfloat16)
    mx.eval(x, w)
    y = run_grouped(x, w, g_dim, w_left=w_left)
    mx.eval(y)
    out[name] = np.array(y.view(mx.uint16)).ravel()[:256].tolist()
    # Full hash of all bits for 0-ULP check across entire tensor
    out[name + "_all"] = int(np.bitwise_xor.reduce(np.array(y.view(mx.uint16), dtype=np.uint32).ravel() * np.uint32(2654435761)))

# Direct 4D input without leading Reshape
x4 = (mx.random.normal((1, 4, 4, 2048)) * 0.5).astype(mx.bfloat16)
w4 = (mx.random.normal((8192,)) * 0.5 + 1.0).astype(mx.bfloat16)
mx.eval(x4, w4)
y4 = run_grouped_direct(x4, w4)
mx.eval(y4)
out["direct_4d"] = np.array(y4.view(mx.uint16)).ravel()[:256].tolist()

print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GROUPED_RMSNORM_FUSE"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GROUPED_RMSNORM_FUSE"] = "1"
        r_off = subprocess.run([sys.executable, "-c", code], env=env_off, check=True, capture_output=True, text=True)
        r_on = subprocess.run([sys.executable, "-c", code], env=env_on, check=True, capture_output=True, text=True)
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertEqual(d_on[k], d_off[k], f"0-ULP bit mismatch on {k}")

        # Verify RMSNorm + Multiply collapse from 2 dispatches to 1 (both Apple and generic paths).
        trace = r"""
import mlx.core as mx
def run(x, w):
    sh = x.shape
    return mx.fast.rms_norm(x.reshape(*sh[:-1], -1, 2048), None, eps=1e-6).reshape(sh) * w
x1 = mx.random.normal((1, 1, 8192)).astype(mx.bfloat16)
x2 = mx.random.normal((1, 32, 8192)).astype(mx.bfloat16)
w = mx.random.normal((8192,)).astype(mx.bfloat16)
mx.eval(x1, x2, w)
mx.eval(run(x1, w), run(x2, w))
"""
        e_on = env_on.copy()
        e_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        e_off = env_off.copy()
        e_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        t_on = subprocess.run([sys.executable, "-c", trace], env=e_on, check=True, capture_output=True, text=True)
        t_off = subprocess.run([sys.executable, "-c", trace], env=e_off, check=True, capture_output=True, text=True)
        n_on = t_on.stderr.count("[rtmod] DISPATCH kernel=")
        n_off = t_off.stderr.count("[rtmod] DISPATCH kernel=")
        self.assertLessEqual(n_on, n_off - 2, f"expected >=2 fewer dispatches, got on={n_on} off={n_off}")


if __name__ == "__main__":
    unittest.main()
