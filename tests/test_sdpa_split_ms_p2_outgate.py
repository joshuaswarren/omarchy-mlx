# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""0-ULP bit-exactness and dispatch-reduction test for SplitMsP2 outgate epilogue."""

import json
import os
import subprocess
import sys
import unittest


class TestSdpaSplitMsP2Outgate(unittest.TestCase):
    def test_split_ms_p2_outgate_bit_exact(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        code = r"""
import json, os
import mlx.core as mx
import numpy as np

mx.random.seed(42)
H, KVH, K, D = 24, 6, 512, 128
scale = D ** -0.5

def make_case(seed):
    mx.random.seed(seed)
    q = mx.random.normal((1, H, 1, D)).astype(mx.bfloat16)
    k = mx.random.normal((1, KVH, K, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, KVH, K, D)).astype(mx.bfloat16)
    mask = (mx.random.normal((1, H, 1, K)) * 0.25).astype(mx.bfloat16)
    sinks = (mx.random.normal((H,)) * 0.5).astype(mx.bfloat16)
    gate = mx.random.normal((1, 1, H * D)).astype(mx.bfloat16)
    mx.eval(q, k, v, mask, sinks, gate)
    return q, k, v, mask, sinks, gate

def run_gatedmul(q, k, v, mask, sinks, gate):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
    o = o.transpose(0, 2, 1, 3)
    return mx.fast.inkling_gated_mul(o, gate.reshape(1, 1, H, D))

def run_mul_sigmoid(q, k, v, gate):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    o = o.transpose(0, 2, 1, 3).reshape(1, 1, H * D)
    return o * mx.sigmoid(gate)

def run_strided_gate(q, k, v, mask, sinks):
    mx.random.seed(77)
    big = mx.random.normal((1, 1, H, D * 2)).astype(mx.bfloat16)
    g = big[..., :D]
    mx.eval(g)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
    o = o.transpose(0, 2, 1, 3)
    return mx.fast.inkling_gated_mul(o, g)

def run_multi_consumer(q, k, v, mask, sinks, gate):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
    o2 = o.transpose(0, 2, 1, 3)
    y = mx.fast.inkling_gated_mul(o2, gate.reshape(1, 1, H, D))
    return y, o

def to_u16(a):
    return np.frombuffer(np.array(a.view(mx.uint16)), dtype=np.uint16).tolist()

q, k, v, mask, sinks, gate = make_case(101)
results = {}
# 1. InklingGatedMul + FoldPlanCache repeat
y1 = run_gatedmul(q, k, v, mask, sinks, gate)
mx.eval(y1)
q2, k2, v2, m2, s2, g2 = make_case(202)
y1_rep = run_gatedmul(q2, k2, v2, m2, s2, g2)
mx.eval(y1_rep)
results["gatedmul"] = to_u16(y1)
results["gatedmul_rep"] = to_u16(y1_rep)

# 2. Multiply(x, Sigmoid(g))
y2 = run_mul_sigmoid(q, k, v, gate)
mx.eval(y2)
results["mul_sigmoid"] = to_u16(y2)

# 3. Strided gate
y3 = run_strided_gate(q, k, v, mask, sinks)
mx.eval(y3)
results["strided_gate"] = to_u16(y3)

# 4. Multi-consumer guard
y4, o4 = run_multi_consumer(q, k, v, mask, sinks, gate)
mx.eval(y4, o4)
results["multi_y"] = to_u16(y4)
results["multi_o"] = to_u16(o4)

print("JSON:" + json.dumps(results))
"""

        def run_arm(outgate_val, trace=False):
            env = os.environ.copy()
            env["MLX_OMARCHY_SDPA_OUTGATE"] = outgate_val
            env["MLX_OMARCHY_SDPA_SPLIT_MS"] = "1"
            if trace:
                env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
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
            return data, p.stderr + "\n" + p.stdout

        ref, ref_log = run_arm("0", trace=True)
        fused, fused_log = run_arm("1", trace=True)
        self.assertIsNotNone(ref)
        self.assertIsNotNone(fused)
        for key in ("gatedmul", "gatedmul_rep", "mul_sigmoid", "strided_gate", "multi_y", "multi_o"):
            self.assertEqual(ref[key], fused[key], f"0-ULP mismatch on {key}")
        # Verify SplitMsP2 outgate eliminated the trailing gate dispatches
        # (gatedmul, gatedmul_rep, mul_sigmoid [Sigmoid+Multiply], strided_gate;
        # multi_consumer stays unfused).
        ref_disps = ref_log.count("[rtmod] DISPATCH ")
        fused_disps = fused_log.count("[rtmod] DISPATCH ")
        self.assertGreaterEqual(
            ref_disps - fused_disps,
            3,
            f"Expected >= 3 fewer dispatches: ref={ref_disps} fused={fused_disps}",
        )


if __name__ == "__main__":
    unittest.main()
