# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
import unittest

try:
    import mlx.core as mx
    import numpy as np

    HAS_MLX = True
except Exception:
    HAS_MLX = False


@unittest.skipUnless(HAS_MLX, "mlx and numpy are required")
class TestInklingRelAttnCoopmat8(unittest.TestCase):
    def _check(self, L, S, Hq, Hkv, R, window=0, key_start=0, seed=42):
        mx.random.seed(seed)
        hd = 128
        scale = hd ** -0.5
        q = (mx.random.normal((1, Hq, L, hd)) * 0.5).astype(mx.bfloat16)
        k = (mx.random.normal((1, Hkv, S, hd)) * 0.5).astype(mx.bfloat16)
        v = (mx.random.normal((1, Hkv, S, hd)) * 0.5).astype(mx.bfloat16)
        rel = (mx.random.normal((1, L, Hq, R)) * 0.3).astype(mx.bfloat16)
        sinks = (mx.random.normal((1, L, Hq)) * 0.5).astype(mx.bfloat16)
        mx.eval(q, k, v, rel, sinks)

        prev = os.environ.get("MLX_OMARCHY_INKLING_REL_ATTN")
        try:
            os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = "0"
            ref = mx.fast.inkling_relative_attention(
                q, k, v, rel, sinks, scale, window, key_start
            )
            mx.eval(ref)
            ref_np = np.array(ref.astype(mx.float32))

            os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = "1"
            out = mx.fast.inkling_relative_attention(
                q, k, v, rel, sinks, scale, window, key_start
            )
            mx.eval(out)
            out_np = np.array(out.astype(mx.float32))
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_INKLING_REL_ATTN", None)
            else:
                os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = prev

        diff = np.abs(out_np - ref_np)
        max_abs = float(np.max(diff))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        self.assertLess(
            max_abs,
            2e-2,
            f"L={L} S={S} Hq={Hq} Hkv={Hkv} R={R} w={window} ks={key_start}: max_abs={max_abs} rmse={rmse}",
        )
        self.assertLess(
            rmse,
            2e-3,
            f"L={L} S={S} Hq={Hq} Hkv={Hkv} R={R} w={window} ks={key_start}: max_abs={max_abs} rmse={rmse}",
        )

    def test_full_causal_shapes(self):
        self._check(16, 16, 24, 6, 16, window=0, key_start=0, seed=1)
        self._check(37, 37, 24, 6, 32, window=0, key_start=0, seed=2)
        self._check(128, 128, 24, 6, 64, window=0, key_start=0, seed=3)

    def test_sliding_window_and_kv_prefix(self):
        self._check(128, 128, 24, 6, 64, window=64, key_start=0, seed=4)
        self._check(64, 192, 24, 8, 64, window=128, key_start=16, seed=5)
        self._check(16, 144, 16, 4, 32, window=0, key_start=8, seed=6)

    def test_small_l_uses_fallback(self):
        # shapes_ok requires L >= 16, so these must take the composed route:
        # both sides compute identical bits, and the fused kernel's row
        # clamp (row0 = min(row0, L - ROWS)) is never reached.
        self._check(4, 4, 24, 6, 16, window=0, key_start=0, seed=7)
        self._check(12, 40, 24, 6, 32, window=0, key_start=0, seed=8)

    def test_cpu_stream_falls_back(self):
        # A cpu-stream call must take the composed route without throwing:
        # use_fallback may not dereference the device table before the
        # Device::cpu check (GPU-less installs have no device there).
        mx.random.seed(9)
        hd = 128
        q = (mx.random.normal((1, 24, 32, hd)) * 0.5).astype(mx.bfloat16)
        k = (mx.random.normal((1, 6, 32, hd)) * 0.5).astype(mx.bfloat16)
        v = (mx.random.normal((1, 6, 32, hd)) * 0.5).astype(mx.bfloat16)
        rel = (mx.random.normal((1, 32, 24, 16)) * 0.3).astype(mx.bfloat16)
        sinks = (mx.random.normal((1, 32, 24)) * 0.5).astype(mx.bfloat16)
        mx.eval(q, k, v, rel, sinks)
        prev = os.environ.get("MLX_OMARCHY_INKLING_REL_ATTN")
        try:
            os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = "1"
            with mx.stream(mx.cpu):
                out = mx.fast.inkling_relative_attention(
                    q, k, v, rel, sinks, hd**-0.5, 0, 0
                )
                mx.eval(out)
            ref = mx.fast.inkling_relative_attention(
                q, k, v, rel, sinks, hd**-0.5, 0, 0
            )
            mx.eval(ref)
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_INKLING_REL_ATTN", None)
            else:
                os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = prev
        self.assertEqual(out.shape, ref.shape)
        np.testing.assert_allclose(
            np.array(out.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            atol=2e-2,
        )

    def test_dispatch_fires(self):
        code = (
            "import mlx.core as mx\n"
            "q = mx.random.normal((1, 24, 128, 128)).astype(mx.bfloat16)\n"
            "k = mx.random.normal((1, 6, 128, 128)).astype(mx.bfloat16)\n"
            "v = mx.random.normal((1, 6, 128, 128)).astype(mx.bfloat16)\n"
            "rel = mx.random.normal((1, 128, 24, 64)).astype(mx.bfloat16)\n"
            "sinks = mx.random.normal((1, 128, 24)).astype(mx.bfloat16)\n"
            "mx.eval(q, k, v, rel, sinks)\n"
            "o = mx.fast.inkling_relative_attention(q, k, v, rel, sinks, 128**-0.5, 0, 0)\n"
            "mx.eval(o)\n"
        )
        env = dict(os.environ)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env["MLX_OMARCHY_INKLING_REL_ATTN"] = "0"
        r0 = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        env["MLX_OMARCHY_INKLING_REL_ATTN"] = "1"
        r1 = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        d0 = [l for l in r0.stderr.splitlines() if "DISPATCH kernel=" in l]
        d1 = [l for l in r1.stderr.splitlines() if "DISPATCH kernel=" in l]
        if not d0 and not d1:
            self.skipTest("no omarchy GPU dispatch trace available")
        self.assertGreater(len(d0), len(d1) + 5, f"expected fused dispatch: off={len(d0)} on={len(d1)}")


if __name__ == "__main__":
    unittest.main()
