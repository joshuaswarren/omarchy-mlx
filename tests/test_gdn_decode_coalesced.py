"""Accuracy and dispatch-reduction test for multi-WG coalesced GDN decode."""
import json
import os
import subprocess
import sys
import unittest


class TestGdnDecodeCoalesced(unittest.TestCase):
    def test_accuracy_and_native_gqa(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
            from mlx_lm.layers.recurrent import gated_delta_update  # noqa: F401
        except ImportError:
            self.skipTest("mlx or mlx_lm unavailable")

        code = r"""
import json, numpy as np, mlx.core as mx
from mlx_lm.layers.recurrent import gated_delta_update
mx.random.seed(42)
out = {}
for name, B, Hk, Hv, f32_a in [
    ("bf16a_gqa_16_32", 1, 16, 32, False),
    ("f32a_gqa_16_32", 1, 16, 32, True),
    ("batch3_bf16a_gqa", 3, 16, 32, False),
    ("bf16a_eq_32_32", 1, 32, 32, False),
    ("f32a_eq_16_16", 1, 16, 16, True),
]:
    q = (mx.random.normal((B, 1, Hk, 128)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((B, 1, Hk, 128)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((B, 1, Hv, 128)) * 0.2).astype(mx.bfloat16)
    a = (mx.random.normal((B, 1, Hv)) * 0.5).astype(mx.bfloat16)
    b = (mx.random.normal((B, 1, Hv)) * 0.5).astype(mx.bfloat16)
    al = (mx.random.normal((Hv,)) * 0.5 - 2.0).astype(mx.float32 if f32_a else mx.bfloat16)
    dt = (mx.random.normal((Hv,)) * 0.5).astype(mx.bfloat16)
    st = (mx.random.normal((B, Hv, 128, 128)) * 0.2).astype(mx.float32)
    mx.eval(q, k, v, a, b, al, dt, st)
    y, s = gated_delta_update(q, k, v, a=a, b=b, A_log=al, dt_bias=dt, state=st, use_kernel=True)
    mx.eval(y, s)
    out[name] = (np.array(y.astype(mx.float32)).tolist(), np.array(s[:, :2, :4, :4]).tolist())
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GDN_DECODE_COALESCED"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GDN_DECODE_COALESCED"] = "1"
        r_off = subprocess.run([sys.executable, "-c", code], env=env_off, check=True, capture_output=True, text=True)
        r_on = subprocess.run([sys.executable, "-c", code], env=env_on, check=True, capture_output=True, text=True)
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        import numpy as np
        for k in d_off:
            dy = float(np.max(np.abs(np.array(d_on[k][0]) - np.array(d_off[k][0]))))
            ds = float(np.max(np.abs(np.array(d_on[k][1]) - np.array(d_off[k][1]))))
            self.assertLess(dy, 5e-3, f"output diff too large on {k}: {dy}")
            self.assertLess(ds, 1e-5, f"state diff too large on {k}: {ds}")

        # Verify bf16 A_log GQA skips the two CopyGeneral head-expansion dispatches.
        trace = r"""
import mlx.core as mx
from mlx_lm.layers.recurrent import gated_delta_update
q = mx.zeros((1, 1, 16, 128), dtype=mx.bfloat16)
k = mx.zeros((1, 1, 16, 128), dtype=mx.bfloat16)
v = mx.zeros((1, 1, 32, 128), dtype=mx.bfloat16)
a = mx.zeros((1, 1, 32), dtype=mx.bfloat16)
b = mx.zeros((1, 1, 32), dtype=mx.bfloat16)
al = mx.zeros((32,), dtype=mx.bfloat16)
dt = mx.zeros((32,), dtype=mx.bfloat16)
st = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
mx.eval(q, k, v, a, b, al, dt, st)
y, s = gated_delta_update(q, k, v, a=a, b=b, A_log=al, dt_bias=dt, state=st, use_kernel=True)
mx.eval(y, s)
"""
        e_on = env_on.copy()
        e_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        e_off = env_off.copy()
        e_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        t_on = subprocess.run([sys.executable, "-c", trace], env=e_on, check=True, capture_output=True, text=True)
        t_off = subprocess.run([sys.executable, "-c", trace], env=e_off, check=True, capture_output=True, text=True)
        n_on = t_on.stderr.count("[rtmod] DISPATCH kernel=")
        n_off = t_off.stderr.count("[rtmod] DISPATCH kernel=")
        if n_on == 0 and n_off == 0:
            self.skipTest("no omarchy GPU dispatch trace available in this environment")
        self.assertLessEqual(n_on, n_off - 2, f"expected >=2 fewer dispatches (native GQA), got on={n_on} off={n_off}")


if __name__ == "__main__":
    unittest.main()
