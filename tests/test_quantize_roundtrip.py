# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""End-to-end 4-bit quantize/dequantize round trip (row R84).

For each supported affine group size (32, 64, 128) the test quantizes a
deterministic weight matrix at bits=4, dequantizes it, and compares
against the source inside the analytic bound of the 4-bit grid
(|err| <= (max_g - min_g) / 15 per element, one full step of the
per-group affine grid). It then drives the consumer path end to end:
``mx.quantized_matmul`` on the packed weights must agree with a plain
matmul on the dequantized weights, and both must stay inside the same
quantization bound versus the full-precision product. The overlay's
quantizer can place a value up to a full grid step off, so the bound is
a step, not a half step.

Skips cleanly when the interpreter has no mlx.core.
"""

import unittest

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

ROWS, COLS = 64, 256  # 256 is divisible by 32, 64 and 128
BITS = 4
LEVELS = (1 << BITS) - 1


def _weights(dtype=np.float32):
    rng = np.random.default_rng(20261129)
    return rng.normal(0.0, 0.35, (ROWS, COLS)).astype(dtype)


class TestQuantizeRoundTrip(unittest.TestCase):
    def _round_trip(self, group_size):
        w_np = _weights()
        w = mx.array(w_np)

        packed, scales, biases = mx.quantize(
            w, group_size=group_size, bits=BITS
        )
        # Packed layout: 4-bit values in uint32 words, 8 per word.
        self.assertEqual(packed.dtype, mx.uint32)
        self.assertEqual(packed.shape, (ROWS, COLS // 8))
        self.assertEqual(scales.shape, (ROWS, COLS // group_size))
        self.assertEqual(biases.shape, (ROWS, COLS // group_size))

        w_rt = mx.dequantize(
            packed, scales, biases, group_size=group_size, bits=BITS
        )
        self.assertEqual(w_rt.shape, w.shape)
        self.assertEqual(w_rt.dtype, w.dtype)

        w_rt_np = np.array(w_rt)
        # Analytic bound: each element sits within one full step of the
        # per-group affine grid, (gmax - gmin) / 15 for 4 bits.
        err = np.abs(w_rt_np - w_np).reshape(ROWS, -1, group_size)
        g = w_np.reshape(ROWS, -1, group_size)
        step = (g.max(-1, keepdims=True) - g.min(-1, keepdims=True)) / LEVELS
        self.assertLessEqual(
            int((err > step + 1e-4).sum()),
            0,
            f"group_size={group_size}: {int((err > step + 1e-4).sum())} "
            f"elements exceed the 4-bit group step",
        )
        rmse = float(np.sqrt(np.square(w_rt_np - w_np).mean()))
        self.assertLess(rmse, 0.05)

        # Consumer path: quantized_matmul must agree with matmul on the
        # dequantized grid, and both sit inside the quantization bound
        # of the full-precision product.
        rng = np.random.default_rng(7)
        x = mx.array(rng.normal(0.0, 1.0, (8, COLS)).astype(np.float32))
        got = np.array(
            mx.quantized_matmul(
                x, packed, scales, biases,
                transpose=True, group_size=group_size, bits=BITS,
            )
        )
        x_np = np.array(x)
        ref_grid = x_np @ w_rt_np.T
        np.testing.assert_allclose(got, ref_grid, rtol=2e-3, atol=2e-3)

        ref_fp = x_np @ w_np.T
        # |x . (w - w_rt)| <= ||x||_1 * max|err|; per element the error
        # is within one group step <= global range / 15.
        bound = float(w_np.max() - w_np.min()) / LEVELS
        tol = bound * np.abs(x_np).sum(axis=1).max()
        np.testing.assert_allclose(got, ref_fp, atol=tol)
        return rmse

    def test_round_trip_group_sizes(self):
        # Larger groups share one scale/bias across more elements, so
        # round-trip error must not shrink as the group grows.
        rmse = {gs: self._round_trip(gs) for gs in (32, 64, 128)}
        self.assertLessEqual(rmse[32], rmse[64])
        self.assertLessEqual(rmse[64], rmse[128])

    def test_round_trip_float16_dtype(self):
        w = mx.array(_weights(np.float16))
        packed, scales, biases = mx.quantize(w, group_size=64, bits=BITS)
        w_rt = mx.dequantize(
            packed, scales, biases, group_size=64, bits=BITS
        )
        self.assertEqual(w_rt.dtype, mx.float16)
        self.assertEqual(w_rt.shape, w.shape)

    def test_packed_bit_budget(self):
        # 4 bits per element must land in exactly COLS*4/32 uint32
        # words per row — a regression in the packer that spills into an
        # extra word shows up here.
        w = mx.array(_weights())
        for gs in (32, 64, 128):
            packed, _, _ = mx.quantize(w, group_size=gs, bits=BITS)
            self.assertEqual(packed.shape[-1] * 8, COLS,
                             f"group_size={gs}")


if __name__ == "__main__":
    unittest.main()
