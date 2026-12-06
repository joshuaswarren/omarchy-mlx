# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""0-ULP bit-exactness and dispatch-reduction test for the native-arm
SdpaOutgate epilogue (sdpa_decode_native.comp -DSDPA_OUTGATE).

The fused_chain outgate fold claims tail =
Multiply(Reshape(Transpose(SDPA)), Sigmoid(gate)) (and its
InklingGatedMul twin) for batch-1 q_len-1 bf16 decode attention. On
devices where the online-rope/split consumers are excluded (G13G,
omarchy-mlx#1365) or decline — split-K also declines below its
per-device k_len floor, so short-context decode rides the native arm —
the one-pass bf16 native arm is the only dispatch left. These runs pin
it via MLX_OMARCHY_SDPA_ONLINE=0 + MLX_OMARCHY_SDPA_ONLINE_ROPE=0 +
MLX_OMARCHY_SDPA_DECODE_SPLIT=0 so every capable part exercises the same
arm, then compare the fused epilogue's output 0-ULP against the unfused
CopyGeneral + Sigmoid + Multiply tail and require the fused run to
dispatch a >= 5-binding kernel on the per-head grid (the outgate build
binds q, k, v, out and the gate where the plain build binds four) while
spending >= 5 fewer dispatches across the three folding legs.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSdpaNativeOutgate(unittest.TestCase):
    def test_native_outgate_bit_exact_and_dispatch_count(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        sys.path.insert(0, str(ROOT / "scripts"))
        from mlx_provenance import installed_provenance, provenance_line

        prov = installed_provenance()
        print(provenance_line(prov), flush=True)
        self.assertNotEqual(prov["verified"], "mismatch", prov)

        script = r"""
import json, sys
import mlx.core as mx
import numpy as np
sys.path.insert(0, %(scripts)r)
from mlx_provenance import installed_provenance, provenance_line
print(provenance_line(installed_provenance()), file=sys.stderr, flush=True)

mx.random.seed(42)

def make_case(seed, H, KVH, K, D):
    mx.random.seed(seed)
    q = mx.random.normal((1, H, 1, D)).astype(mx.bfloat16)
    k = mx.random.normal((1, KVH, K, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, KVH, K, D)).astype(mx.bfloat16)
    gate = mx.random.normal((1, 1, H * D)).astype(mx.bfloat16)
    mx.eval(q, k, v, gate)
    return q, k, v, gate

def run_mul_sigmoid(q, k, v, gate, H, D):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    o = o.transpose(0, 2, 1, 3).reshape(1, 1, H * D)
    return o * mx.sigmoid(gate)

def run_strided_gate(q, k, v, H, D):
    big = mx.random.normal((1, 1, H, D * 2)).astype(mx.bfloat16)
    g = big[..., :D]
    mx.eval(g)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    o = o.transpose(0, 2, 1, 3).reshape(1, 1, H * D)
    return o * mx.sigmoid(g.reshape(1, 1, H * D))

def run_multi_consumer(q, k, v, gate, H, D):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    o2 = o.transpose(0, 2, 1, 3).reshape(1, 1, H * D)
    return o2 * mx.sigmoid(gate), o

def to_u16(a):
    return np.frombuffer(
        np.array(a.view(mx.uint16)), dtype=np.uint16).tolist()

results = {}
# Hd256 row (Qwen3.5 attention); Hd128 row (Qwen3.8 attention).
q, k, v, gate = make_case(101, 16, 4, 512, 256)
y = run_mul_sigmoid(q, k, v, gate, 16, 256)
mx.eval(y)
results["hd256"] = to_u16(y)

q, k, v, gate = make_case(202, 8, 2, 512, 128)
y = run_mul_sigmoid(q, k, v, gate, 8, 128)
mx.eval(y)
results["hd128"] = to_u16(y)

q, k, v, _ = make_case(303, 8, 2, 512, 128)
y = run_strided_gate(q, k, v, 8, 128)
mx.eval(y)
results["strided"] = to_u16(y)

q, k, v, gate = make_case(404, 8, 2, 512, 128)
y, o = run_multi_consumer(q, k, v, gate, 8, 128)
mx.eval(y, o)
results["multi_y"] = to_u16(y)
results["multi_o"] = to_u16(o)

print("JSON:" + json.dumps(results))
""" % {"scripts": str(ROOT / "scripts")}

        def run_arm(outgate_val):
            env = os.environ.copy()
            env["MLX_OMARCHY_SDPA_OUTGATE"] = outgate_val
            env["MLX_OMARCHY_SDPA_ONLINE"] = "0"
            env["MLX_OMARCHY_SDPA_ONLINE_ROPE"] = "0"
            env["MLX_OMARCHY_SDPA_DECODE_SPLIT"] = "0"
            env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            p = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            self.assertIn(
                "provenance:",
                p.stderr,
                "subprocess did not print its provenance line",
            )
            data = None
            for line in p.stdout.splitlines():
                if line.startswith("JSON:"):
                    data = json.loads(line[5:])
            return data, p.stderr + "\n" + p.stdout

        ref, ref_log = run_arm("0")
        fused, fused_log = run_arm("1")
        self.assertIsNotNone(ref)
        self.assertIsNotNone(fused)
        for key in ("hd256", "hd128", "strided", "multi_y", "multi_o"):
            self.assertEqual(ref[key], fused[key], f"0-ULP mismatch on {key}")
        # The trace prints kernel ordinals, not names; the outgate build
        # is identifiable by its fifth binding (q, k, v, out, gate) on
        # the per-head grid (gx = heads, gy = 1). Require one such
        # dispatch plus >= 5 fewer dispatches across the three folding
        # cases (the eager tail is a materializing copy plus a fused
        # sigmoid*multiply elementwise chain, so each fold saves ~2):
        # multi_consumer keeps its tail because the sdpa output has a
        # second reader.
        import re

        five_bind_head_dispatch = False
        for m in re.finditer(
            r"\[rtmod\] DISPATCH kernel=\d+ count=\d+ gx=(\d+) gy=(\d+)"
            r"((?:.|\n)*?)(?=\[rtmod\] DISPATCH |\Z)",
            fused_log,
        ):
            gx, gy = int(m.group(1)), int(m.group(2))
            if gx in (8, 16) and gy == 1 and "bind[4]" in m.group(3):
                five_bind_head_dispatch = True
                break
        self.assertTrue(
            five_bind_head_dispatch,
            "native outgate kernel did not dispatch",
        )
        ref_disps = ref_log.count("[rtmod] DISPATCH ")
        fused_disps = fused_log.count("[rtmod] DISPATCH ")
        self.assertGreaterEqual(
            ref_disps - fused_disps,
            5,
            f"Expected >= 5 fewer dispatches: ref={ref_disps} fused={fused_disps}",
        )


if __name__ == "__main__":
    unittest.main()
