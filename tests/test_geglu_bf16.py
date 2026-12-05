"""Unit tests for GegluBF16 eager fusion (standalone gelu_approx and GeGLU)."""

import os
import subprocess
import sys
import unittest

try:
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    HAS_MLX = True
except ImportError:
    np = None
    mx = None
    nn = None
    HAS_MLX = False


class TestGegluBF16(unittest.TestCase):
    def setUp(self):
        if not HAS_MLX:
            self.skipTest("mlx unavailable")

    def _run_with_env(self, env_val, script):
        env = os.environ.copy()
        env["MLX_OMARCHY_GEGLU_FUSION"] = env_val
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        return out.strip()

    def test_exhaustive_all_65536_bf16_gelu_approx_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn
u = mx.array(np.arange(65536, dtype=np.uint16))
x = u.view(mx.bfloat16)
mx.eval(x)
y = nn.gelu_approx(x)
mx.eval(y)
arr = np.asarray(y.view(mx.uint16))
# Canonicalize NaN bit patterns (all NaNs are equivalent if both sides are NaN)
f32 = np.asarray(y.astype(mx.float32))
canon = np.where(np.isnan(f32), np.uint16(0x7fc0), arr)
print(hashlib.sha256(canon.tobytes()).hexdigest())
"""
        h_off = self._run_with_env("0", script)
        h_on = self._run_with_env("1", script)
        self.assertEqual(h_off, h_on, "gelu_approx exhaustive 65536 bf16 mismatch")

    def test_geglu_shapes_commuted_and_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn
mx.random.seed(42)
digests = []
for shape in [(1, 1, 10240), (1, 16, 10240), (2, 13, 256), (4096,)]:
    g = mx.random.normal(shape).astype(mx.bfloat16)
    u = mx.random.normal(shape).astype(mx.bfloat16)
    mx.eval(g, u)
    y1 = nn.gelu_approx(g) * u
    y2 = u * nn.gelu_approx(g)
    y3 = nn.gelu_approx(g)
    mx.eval(y1, y2, y3)
    for y in (y1, y2, y3):
        digests.append(hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        d_off = self._run_with_env("0", script)
        d_on = self._run_with_env("1", script)
        self.assertEqual(d_off, d_on, f"GeGLU mismatch: off={d_off} on={d_on}")

    def test_non_multiple_of_8_replay_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn
mx.random.seed(7)
g = mx.random.normal((1, 3, 13)).astype(mx.bfloat16)
u = mx.random.normal((1, 3, 13)).astype(mx.bfloat16)
mx.eval(g, u)
y = nn.gelu_approx(g) * u
mx.eval(y)
print(hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest())
"""
        d_off = self._run_with_env("0", script)
        d_on = self._run_with_env("1", script)
        self.assertEqual(d_off, d_on)

    def test_repeated_decode_template_cache_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn
mx.random.seed(99)
h = hashlib.sha256()
for step in range(5):
    g = mx.random.normal((1, 1, 10240)).astype(mx.bfloat16)
    u = mx.random.normal((1, 1, 10240)).astype(mx.bfloat16)
    mx.eval(g, u)
    y = nn.gelu_approx(g) * u
    mx.eval(y)
    h.update(np.asarray(y.view(mx.uint16)).tobytes())
print(h.hexdigest())
"""
        d_off = self._run_with_env("0", script)
        d_on = self._run_with_env("1", script)
        self.assertEqual(d_off, d_on)

    def test_plan_cache_scalar_distinct_0ulp(self):
        script = """
import hashlib, math, numpy as np, mlx.core as mx
mx.random.seed(11)
g = mx.random.normal((1, 1, 10240)).astype(mx.bfloat16)
u = mx.random.normal((1, 1, 10240)).astype(mx.bfloat16)
mx.eval(g, u)
s2pi = math.sqrt(2.0 / math.pi)
digests = []
for c_val in (0.044715, 0.055, 0.044715):
    c = mx.array(c_val, dtype=mx.bfloat16)
    s = mx.array(s2pi, dtype=mx.bfloat16)
    half = mx.array(0.5, dtype=mx.bfloat16)
    one = mx.array(1.0, dtype=mx.bfloat16)
    three = mx.array(3.0, dtype=mx.bfloat16)
    mx.eval(c, s, half, one, three)
    y = (half * g) * (one + mx.tanh(s * (g + c * (g ** three)))) * u
    mx.eval(y)
    digests.append(hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        d_off = self._run_with_env("0", script)
        d_on = self._run_with_env("1", script)
        self.assertEqual(d_off, d_on)


if __name__ == "__main__":
    unittest.main()
