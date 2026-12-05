"""Bit-exactness and fusion regression test for MoeWeightedSumBF16."""
import os
import subprocess
import sys
import unittest


class TestMoeWeightedSum(unittest.TestCase):
    def test_bit_exact_with_and_without_addend(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx
mx.random.seed(123)
out = {}
for name, ysh, ssh, mode in [
    ("decode_add", (1, 1, 8, 2048), (1, 1, 8), "add"),
    ("decode_noadd", (1, 1, 8, 2048), (1, 1, 8), "noadd"),
    ("decode_squeeze_add", (1, 1, 8, 1, 2048), (1, 1, 8), "add"),
    ("prefill_64_add", (1, 64, 8, 2048), (1, 64, 8), "add"),
    ("commuted_add", (1, 8, 8, 2048), (1, 8, 8), "commuted"),
    ("commuted_mul", (1, 8, 8, 2048), (1, 8, 8), "commuted_mul"),
    ("k4_d4096", (2, 16, 4, 4096), (2, 16, 4), "add"),
]:
    y = mx.random.normal(ysh).astype(mx.bfloat16)
    s = mx.softmax(mx.random.normal(ssh).astype(mx.bfloat16), axis=-1, precise=True)
    sh = mx.random.normal((ysh[0], ysh[1], ysh[-1])).astype(mx.bfloat16)
    mx.eval(y, s, sh)
    y2 = y.squeeze(-2) if len(ysh) == 5 else y
    if mode == "commuted_mul":
        r = (s[..., None] * y2).sum(axis=-2) + sh
    elif mode == "commuted":
        r = sh + (y2 * s[..., None]).sum(axis=-2)
    elif mode == "add":
        r = (y2 * s[..., None]).sum(axis=-2) + sh
    else:
        r = (y2 * s[..., None]).sum(axis=-2)
    mx.eval(r)
    out[name] = np.array(r.view(mx.uint16)).tobytes().hex()
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_MOE_WEIGHTED_SUM"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_MOE_WEIGHTED_SUM"] = "1"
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
        import json

        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")

    def test_bit_exact_f32_scores_with_and_without_addend(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx
mx.random.seed(456)
out = {}
for name, ysh, ssh, mode in [
    ("f32_decode_add", (1, 1, 8, 2048), (1, 1, 8), "add"),
    ("f32_decode_noadd", (1, 1, 8, 2048), (1, 1, 8), "noadd"),
    ("f32_prefill_64_add", (1, 64, 8, 2048), (1, 64, 8), "add"),
    ("f32_commuted_add", (1, 8, 8, 2048), (1, 8, 8), "commuted"),
    ("f32_commuted_mul", (1, 8, 8, 2048), (1, 8, 8), "commuted_mul"),
    ("f32_k4_d4096", (2, 16, 4, 4096), (2, 16, 4), "add"),
    ("f32_plan_cache_2nd", (1, 1, 8, 2048), (1, 1, 8), "add"),
]:
    y = mx.random.normal(ysh).astype(mx.bfloat16)
    s = mx.softmax(mx.random.normal(ssh).astype(mx.float32), axis=-1)
    sh = mx.random.normal((ysh[0], ysh[1], ysh[-1])).astype(mx.bfloat16)
    mx.eval(y, s, sh)
    if mode == "commuted_mul":
        r = (s[..., None] * y).sum(axis=-2).astype(mx.bfloat16) + sh
    elif mode == "commuted":
        r = sh + (y * s[..., None]).sum(axis=-2).astype(mx.bfloat16)
    elif mode == "add":
        r = (y * s[..., None]).sum(axis=-2).astype(mx.bfloat16) + sh
    else:
        r = (y * s[..., None]).sum(axis=-2).astype(mx.bfloat16)
    mx.eval(r)
    out[name] = np.array(r.view(mx.uint16)).tobytes().hex()
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_MOE_WEIGHTED_SUM"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_MOE_WEIGHTED_SUM"] = "1"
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
        import json

        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")


if __name__ == "__main__":
    unittest.main()
