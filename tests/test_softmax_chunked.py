"""Regression test for the chunked long-row softmax route.

The single-workgroup kernel (softmax_suffix.comp) serializes one wide row
onto 256 lanes. The chunked route (MLX_OMARCHY_SOFTMAX_CHUNKED, default per
vocab_tail_chunked_default) runs LogSumExpChunk + SoftmaxMsCombine +
SoftmaxNormalize for rows >= 8192 with no sinks and no causal masking. It
is not bit-identical to the suffix kernel — the per-chunk partial sums
combine in a fixed order instead of the serial walk (reduce_row.comp
precedent) — so the checks compare routes with a per-dtype tolerance and
prove the route fires by counting DISPATCH lines under
MLX_OMARCHY_TRACE_DISPATCH. Phase 2 keeps the (row max, row sum) pair
separate so a large finite row maximum cannot round the sum away —
the "const" leg is a row of 1e9 where folding lse = m + log s early
would store 1 instead of 1/s.
"""
import json
import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSoftmaxChunked(unittest.TestCase):
    def test_chunked_route_matches_suffix_within_tolerance(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        # Emit verified binary provenance for the parent environment and
        # require both subprocesses to print their own provenance line:
        # a venv can silently hold a wheel from another checkout.
        sys.path.insert(0, str(ROOT / "scripts"))
        from mlx_provenance import installed_provenance, provenance_line

        prov = installed_provenance()
        print(provenance_line(prov), flush=True)
        # only "mismatch" refuses: the loaded binaries are not the wheel the
        # environment claims; "unverified"/"no-metadata" is a source build
        self.assertNotEqual(prov["verified"], "mismatch", prov)

        script = r"""
import json, sys, numpy as np, mlx.core as mx
sys.path.insert(0, %(scripts)r)
from mlx_provenance import installed_provenance, provenance_line
print(provenance_line(installed_provenance()), file=sys.stderr, flush=True)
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
# a large common finite offset must not cancel the row sum: every element
# of a 1e9-constant row is 1/8192, not 1
x = mx.full((1, 8192), 1e9)
mx.eval(x)
y = mx.softmax(x, axis=-1).astype(mx.float32)
mx.eval(y)
out["const_f32"] = np.asarray(y).tobytes()
print(json.dumps({k: v.hex() for k, v in out.items()}))
""" % {"scripts": str(ROOT / "scripts")}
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
            self.assertIn(
                "libmlx", r.stderr, "subprocess printed no provenance line"
            )
            results[flag] = json.loads(r.stdout)
        atol = {
            "vocab_f32": 1e-5,
            "wide_f32": 1e-5,
            "multi_f32": 1e-5,
            "big_f32": 1e-5,
            "wide_f16": 3e-3,
            "wide_bf16": 1.5e-2,
            "const_f32": 1e-7,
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
        # the constant-row leg also pins the absolute value, not only the
        # route agreement: 1/8192, not 1
        c = np.frombuffer(bytes.fromhex(results["1"]["const_f32"]), np.float32)
        self.assertTrue(
            np.allclose(c, 1.0 / 8192.0, rtol=0, atol=1e-7),
            f"const row stored {c[0]}, want 1/8192",
        )

    def test_chunked_route_adds_two_dispatches_per_softmax(self):
        try:
            import mlx.core as mx  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import sys, mlx.core as mx
sys.path.insert(0, %(scripts)r)
from mlx_provenance import installed_provenance, provenance_line
print(provenance_line(installed_provenance()), file=sys.stderr, flush=True)
mx.random.seed(7)
x = mx.random.normal((1, 248320), dtype=mx.float32)
mx.eval(x)
for _ in range(3):
    y = mx.softmax(x, axis=-1)
    mx.eval(y)
""" % {"scripts": str(ROOT / "scripts")}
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

    def test_normalize_dispatch_uses_workgroup_count(self):
        try:
            import mlx.core as mx  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        n = 151936
        expected_gx = math.ceil(n / 256)
        script = f"""
import mlx.core as mx
x = mx.ones((1, {n}), dtype=mx.float32)
mx.eval(x)
y = mx.softmax(x, axis=-1)
mx.eval(y)
"""
        env = os.environ.copy()
        env["MLX_OMARCHY_SOFTMAX_CHUNKED"] = "1"
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        r = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        dispatches = [
            (int(m.group(1)), int(m.group(2)))
            for line in r.stderr.splitlines()
            if (m := re.search(r"DISPATCH kernel=\d+ count=(\d+) gx=(\d+)", line))
        ]
        # Last 3 dispatches are LogSumExpChunk, SoftmaxMsCombine, SoftmaxNormalize.
        self.assertGreaterEqual(len(dispatches), 3, r.stderr)
        norm_count, norm_gx = dispatches[-1]
        self.assertEqual(norm_count, n)
        self.assertEqual(norm_gx, expected_gx)


if __name__ == "__main__":
    unittest.main()
