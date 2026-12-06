"""Regression test for the chunked long-row softmax route.

The single-workgroup kernel (softmax_suffix.comp) serializes one wide row
onto 256 lanes. The chunked route (MLX_OMARCHY_SOFTMAX_CHUNKED, default per
vocab_tail_chunked_default) runs LogSumExpChunk + LogSumExpCombine +
SoftmaxNormalize for rows >= 8192 with no sinks and no causal masking. It
is not bit-identical to the suffix kernel — the per-chunk partial sums
combine in a fixed order instead of the serial walk (reduce_row.comp
precedent) — so the checks compare routes with a per-dtype tolerance and
prove the route fires by counting DISPATCH lines under
MLX_OMARCHY_TRACE_DISPATCH.
"""
import json
import os
import subprocess
import sys
import unittest


class TestSoftmaxChunked(unittest.TestCase):
    def test_chunked_route_matches_suffix_within_tolerance(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx
mx.random.seed(7)
out = {}
for name, shape, dt in [
    ("vocab_f32", (1, 248320), mx.float32),
    ("wide_f32", (1, 9000), mx.float32),
    ("multi_f32", (3, 9000), mx.float32),
    ("big_f32", (4, 65536), mx.float32),
    ("wide_f16", (2, 8192), mx.float16),
    ("wide_bf16", (2, 9000), mx.bfloat16),
]:
    x = mx.random.normal(shape).astype(dt)
    mx.eval(x)
    # compare in float32 so the storage rounding is shared by both routes;
    # numpy cannot buffer-decode a bf16 mlx array, so cast on the mlx side
    y = mx.softmax(x, axis=-1).astype(mx.float32)
    mx.eval(y)
    out[name] = np.asarray(y).tobytes()
print(json.dumps({k: v.hex() for k, v in out.items()}))
"""
        results = {}
        for flag in ("0", "1"):
            env = os.environ.copy()
            env["MLX_OMARCHY_SOFTMAX_CHUNKED"] = flag
            r = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            results[flag] = json.loads(r.stdout)
        atol = {
            "vocab_f32": 1e-5,
            "wide_f32": 1e-5,
            "multi_f32": 1e-5,
            "big_f32": 1e-5,
            "wide_f16": 3e-3,
            "wide_bf16": 1.5e-2,
        }
        import numpy as np

        for name, hex_on in results["1"].items():
            a = np.frombuffer(bytes.fromhex(results["0"][name]), np.float32)
            b = np.frombuffer(bytes.fromhex(hex_on), np.float32)
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(
                np.allclose(a, b, rtol=0, atol=atol[name]),
                f"{name}: max abs diff {np.abs(a - b).max()} over {atol[name]}",
            )

    def test_chunked_route_adds_two_dispatches_per_softmax(self):
        try:
            import mlx.core as mx  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import mlx.core as mx
mx.random.seed(7)
x = mx.random.normal((1, 248320), dtype=mx.float32)
mx.eval(x)
for _ in range(3):
    y = mx.softmax(x, axis=-1)
    mx.eval(y)
"""
        counts = {}
        for flag in ("0", "1"):
            env = os.environ.copy()
            env["MLX_OMARCHY_SOFTMAX_CHUNKED"] = flag
            env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            r = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            counts[flag] = sum(
                1 for line in r.stderr.splitlines() if "DISPATCH kernel=" in line
            )
        # suffix route = 1 dispatch per softmax; chunked = 3 (chunk, combine,
        # normalize). Everything else in the script is identical, so the
        # difference pins the route to exactly three dispatches.
        self.assertEqual(counts["1"] - counts["0"], 6)


if __name__ == "__main__":
    unittest.main()
