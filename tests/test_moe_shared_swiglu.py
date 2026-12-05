# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""0-ULP and attachment regression test for SwiGLU pair extraction in 3+-way GEMV windows."""

import json
import os
import subprocess
import sys
import unittest


class TestMoeSharedSwigluExtract(unittest.TestCase):
    def test_shared_expert_swiglu_extract_bit_exact(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        code = r"""
import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np

mx.random.seed(11)
K, N = 2048, 512

def make_ql(in_d, out_d):
    m = nn.Linear(in_d, out_d, bias=False)
    m.weight = (mx.random.normal(m.weight.shape) * 0.05).astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(m, group_size=64, bits=4)

gate_l = make_ql(K, N)
up_l = make_ql(K, N)
sg_l = make_ql(K, 1)
x1 = mx.random.normal((1, 1, K)).astype(mx.bfloat16)
x2 = mx.random.normal((1, 1, K)).astype(mx.bfloat16)
mx.eval(x1, x2, gate_l.parameters(), up_l.parameters(), sg_l.parameters())

def to_u16(a):
    return np.frombuffer(np.array(a.view(mx.uint16)), dtype=np.uint16).tolist()

# 1. Qwen4/Qwen3.5 order: shared_expert_gate (N=1) first, then gate_proj + up_proj (N=512)
def run_sg_first(x):
    g = mx.sigmoid(sg_l(x))
    s = nn.silu(gate_l(x)) * up_l(x)
    return g * s

y_first = run_sg_first(x1)
mx.eval(y_first)
# Repeat to exercise FoldPlanCache instantiation
y_first_rep = run_sg_first(x2)
mx.eval(y_first_rep)

# 2. Reverse order: gate_proj, up_proj, then shared_expert_gate
s2 = nn.silu(gate_l(x1)) * up_l(x1)
g2 = mx.sigmoid(sg_l(x1))
y_rev = s2 * g2
mx.eval(y_rev)

# 3. Multi-consumer guard: gate_proj also returned separately (must stay unfused)
g_raw = gate_l(x1)
u_raw = up_l(x1)
sg_raw = mx.sigmoid(sg_l(x1))
y_mc = sg_raw * (nn.silu(g_raw) * u_raw)
mx.eval(y_mc, g_raw)

print("JSON:" + json.dumps({
    "first": to_u16(y_first),
    "first_rep": to_u16(y_first_rep),
    "rev": to_u16(y_rev),
    "mc_y": to_u16(y_mc),
    "mc_g": to_u16(g_raw),
}))
"""

        def run_arm(val):
            env = os.environ.copy()
            env["MLX_OMARCHY_SWIGLU_PAIR_EXTRACT"] = val
            env["MLX_OMARCHY_SWIGLU_TRACE"] = "1"
            p = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = None
            for line in p.stdout.splitlines():
                if line.startswith("JSON:"):
                    data = json.loads(line[5:])
            return data, p.stderr

        ref, ref_err = run_arm("0")
        fused, fused_err = run_arm("1")
        self.assertIsNotNone(ref)
        self.assertIsNotNone(fused)
        for key in ("first", "first_rep", "rev", "mc_y", "mc_g"):
            self.assertEqual(ref[key], fused[key], f"0-ULP mismatch on {key}")
        self.assertIn("id-match straight=1", fused_err)
        self.assertNotIn("id-match straight=1", ref_err)


if __name__ == "__main__":
    unittest.main()
