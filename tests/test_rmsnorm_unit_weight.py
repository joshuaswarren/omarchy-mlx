"""Unit tests for unit-offset RMSNorm weight fusion (`rms_norm(x, 1.0 + w)`)."""

import os
import subprocess
import sys
import unittest

try:
    import numpy as np
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    np = None
    mx = None
    HAS_MLX = False


class TestRmsNormUnitWeight(unittest.TestCase):
    def setUp(self):
        if not HAS_MLX:
            self.skipTest("mlx unavailable")

    def _run_with_env(self, env_val, script):
        env = os.environ.copy()
        env["MLX_OMARCHY_RMSNORM_UNIT_WEIGHT"] = env_val
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        return out.strip()

    def test_standalone_rmsnorm_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx
mx.random.seed(1)
digests = []
for shape in [(1, 1, 2560), (1, 16, 2560), (1, 1, 256), (2, 8, 128), (1, 1, 4096)]:
    D = shape[-1]
    x = mx.random.normal(shape).astype(mx.bfloat16)
    w = mx.random.normal((D,)).astype(mx.bfloat16)
    mx.eval(x, w)
    y1 = mx.fast.rms_norm(x, 1.0 + w, 1e-6)
    y2 = mx.fast.rms_norm(x, w + 1.0, 1e-6)
    mx.eval(y1, y2)
    digests.append(hashlib.sha256(np.asarray(y1.view(mx.uint16)).tobytes()).hexdigest()[:16])
    digests.append(hashlib.sha256(np.asarray(y2.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        self.assertEqual(self._run_with_env("0", script), self._run_with_env("1", script))

    def test_add_rmsnorm_pair_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx
mx.random.seed(2)
digests = []
for T in [1, 128]:
    a = mx.random.normal((1, T, 2560)).astype(mx.bfloat16)
    b = mx.random.normal((1, T, 2560)).astype(mx.bfloat16)
    w = mx.random.normal((2560,)).astype(mx.bfloat16)
    mx.eval(a, b, w)
    h = a + b
    y = mx.fast.rms_norm(h, 1.0 + w, 1e-6)
    mx.eval(h, y)
    digests.append(
        hashlib.sha256(np.asarray(h.view(mx.uint16)).tobytes()).hexdigest()[:16] + ":" +
        hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest()[:16]
    )
print(",".join(digests))
"""
        self.assertEqual(self._run_with_env("0", script), self._run_with_env("1", script))

    def test_rope_norm_solo_and_pair_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx
mx.random.seed(3)
digests = []
for T in [1, 16]:
    q = mx.random.normal((1, 8, T, 256)).astype(mx.bfloat16)
    k = mx.random.normal((1, 4, T, 256)).astype(mx.bfloat16)
    wq = mx.random.normal((256,)).astype(mx.bfloat16)
    wk = mx.random.normal((256,)).astype(mx.bfloat16)
    mx.eval(q, k, wq, wk)
    qn = mx.fast.rms_norm(q, 1.0 + wq, 1e-6)
    kn = mx.fast.rms_norm(k, 1.0 + wk, 1e-6)
    qr = mx.fast.rope(qn, 256, traditional=False, base=10000.0, scale=1.0, offset=5)
    kr = mx.fast.rope(kn, 256, traditional=False, base=10000.0, scale=1.0, offset=5)
    mx.eval(qr, kr)
    digests.append(hashlib.sha256(np.asarray(qr.view(mx.uint16)).tobytes()).hexdigest()[:16])
    digests.append(hashlib.sha256(np.asarray(kr.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        self.assertEqual(self._run_with_env("0", script), self._run_with_env("1", script))

    def test_repeated_decode_template_cache_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx
mx.random.seed(4)
w1 = mx.random.normal((2560,)).astype(mx.bfloat16)
w2 = mx.random.normal((2560,)).astype(mx.bfloat16)
mx.eval(w1, w2)
h = hashlib.sha256()
for _ in range(5):
    x = mx.random.normal((1, 1, 2560)).astype(mx.bfloat16)
    r = mx.random.normal((1, 1, 2560)).astype(mx.bfloat16)
    mx.eval(x, r)
    s = x + mx.fast.rms_norm(r, 1.0 + w1, 1e-6)
    y = mx.fast.rms_norm(s, 1.0 + w2, 1e-6)
    mx.eval(s, y)
    h.update(np.asarray(y.view(mx.uint16)).tobytes())
print(h.hexdigest())
"""
        self.assertEqual(self._run_with_env("0", script), self._run_with_env("1", script))

    def test_plan_cache_scalar_distinct_0ulp(self):
        script = """
import hashlib, numpy as np, mlx.core as mx
mx.random.seed(5)
x = mx.random.normal((1, 1, 2560)).astype(mx.bfloat16)
w = mx.random.normal((2560,)).astype(mx.bfloat16)
c1 = mx.array(1.0, dtype=mx.bfloat16)
c2 = mx.array(2.0, dtype=mx.bfloat16)
b1 = mx.broadcast_to(c1, (2560,))
b2 = mx.broadcast_to(c2, (2560,))
mx.eval(x, w, c1, c2, b1, b2)
digests = []
for c in (c1, c2, c1, b1, b2):
    y = mx.fast.rms_norm(x, w + c, 1e-6)
    mx.eval(y)
    digests.append(hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        self.assertEqual(self._run_with_env("0", script), self._run_with_env("1", script))


if __name__ == "__main__":
    unittest.main()
