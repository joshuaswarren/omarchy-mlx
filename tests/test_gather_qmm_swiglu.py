"""Bit-exactness regression test for GatherQmmQ4W2R2S8SwigluBF16 eager fusion."""
import json
import os
import subprocess
import sys
import unittest


class TestGatherQmmSwiglu(unittest.TestCase):
    def test_bit_exact_decode_and_explicit_lhs(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx, mlx.nn as nn

def make_q4(E, N, K, seed):
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
    mx.eval(w, s, b)
    return w, s, b

def swiglu_step(x, gw, gs, gb, uw, us, ub, inds, lhs=None):
    if lhs is None:
        g = mx.gather_qmm(x, gw, gs, gb, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
        u = mx.gather_qmm(x, uw, us, ub, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    else:
        g = mx.gather_qmm(x, gw, gs, gb, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
        u = mx.gather_qmm(x, uw, us, ub, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    return nn.silu(g) * u

gw, gs, gb = make_q4(32, 512, 2048, 1)
uw, us, ub = make_q4(32, 512, 2048, 2)
mx.random.seed(3)
x1 = mx.random.normal((1, 1, 1, 1, 2048)).astype(mx.bfloat16)
inds1 = mx.array([[[0, 5, 11, 17, 23, 29, 3, 14]]], dtype=mx.uint32)
x4 = mx.random.normal((4, 1, 2048)).astype(mx.bfloat16)
lhs4 = mx.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=mx.uint32)
inds4 = mx.array([[1, 7, 13, 19], [2, 8, 14, 20]], dtype=mx.uint32)
mx.eval(x1, inds1, x4, lhs4, inds4)
r1 = swiglu_step(x1, gw, gs, gb, uw, us, ub, inds1)
r2 = swiglu_step(x4, gw, gs, gb, uw, us, ub, inds4, lhs=lhs4)
mx.eval(r1, r2)
print(json.dumps({
    "decode_k8": np.array(r1.view(mx.uint16)).tobytes().hex(),
    "explicit_lhs": np.array(r2.view(mx.uint16)).tobytes().hex(),
}))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "1"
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

    def test_plan_cache_arange_distinct_0ulp(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn

def make_q4(E, N, K, seed):
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
    mx.eval(w, s, b)
    return w, s, b

gw, gs, gb = make_q4(16, 512, 2048, 11)
uw, us, ub = make_q4(16, 512, 2048, 12)
mx.random.seed(13)
x = mx.random.normal((4, 1, 2048)).astype(mx.bfloat16)
inds = mx.array([[0, 3, 7, 11]], dtype=mx.uint32)
mx.eval(x, inds)
digests = []
for start in (0, 2, 0):
    lhs = mx.broadcast_to(mx.arange(start, start + 1, dtype=mx.uint32), (1, 4))
    g = mx.gather_qmm(x, gw, gs, gb, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    u = mx.gather_qmm(x, uw, us, ub, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    y = nn.silu(g) * u
    mx.eval(y)
    digests.append(hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "1"
        r_off = subprocess.check_output([sys.executable, "-c", script], env=env_off, text=True).strip()
        r_on = subprocess.check_output([sys.executable, "-c", script], env=env_on, text=True).strip()
        self.assertEqual(r_off, r_on, f"Arange plan-cache mismatch: off={r_off} on={r_on}")


if __name__ == "__main__":
    unittest.main()
