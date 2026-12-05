"""Bit-exactness and contract tests for QmmVec paired GeGLU epilogue fusion."""

import math
import os
import unittest

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    mx = None
    nn = None


def _make_q4_weight(k: int, n: int, seed: int):
    mx.random.seed(seed)
    w = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.05
    wq, s, b = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, s, b)
    return wq, s, b


@unittest.skipIf(mx is None, "mlx not installed")
class TestQmmVecGeglu(unittest.TestCase):
    def setUp(self):
        self._prev = os.environ.get("MLX_OMARCHY_QMM_GEGLU_FUSION")

    def tearDown(self):
        if self._prev is None:
            os.environ.pop("MLX_OMARCHY_QMM_GEGLU_FUSION", None)
        else:
            os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = self._prev

    def _run_geglu(self, x, gw, gs, gb, uw, us, ub, swap=False):
        if swap:
            y = mx.quantized_matmul(
                x, uw, us, ub, transpose=True, group_size=64, bits=4
            ) * nn.gelu_approx(
                mx.quantized_matmul(
                    x, gw, gs, gb, transpose=True, group_size=64, bits=4
                )
            )
        else:
            y = nn.gelu_approx(
                mx.quantized_matmul(
                    x, gw, gs, gb, transpose=True, group_size=64, bits=4
                )
            ) * mx.quantized_matmul(
                x, uw, us, ub, transpose=True, group_size=64, bits=4
            )
        mx.eval(y)
        return y

    def test_bit_exact_shapes_swap_and_cache(self):
        shapes = [
            (2560, 10240, False),
            (2560, 10240, True),
            (512, 1024, False),
            (320, 256, False),  # non-multiple-of-512 K (general loop)
        ]
        for idx, (k, n, swap) in enumerate(shapes):
            mx.random.seed(100 + idx)
            x = mx.random.normal((1, 1, k), dtype=mx.bfloat16) * 1.5
            gw, gs, gb = _make_q4_weight(k, n, 200 + idx)
            uw, us, ub = _make_q4_weight(k, n, 300 + idx)
            mx.eval(x)

            os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "0"
            ref = self._run_geglu(x, gw, gs, gb, uw, us, ub, swap=swap)
            os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "1"
            got1 = self._run_geglu(x, gw, gs, gb, uw, us, ub, swap=swap)
            got2 = self._run_geglu(x, gw, gs, gb, uw, us, ub, swap=swap)

            self.assertEqual(
                ref.view(mx.uint16).tolist(),
                got1.view(mx.uint16).tolist(),
                f"Mismatch on first eval k={k} n={n} swap={swap}",
            )
            self.assertEqual(
                ref.view(mx.uint16).tolist(),
                got2.view(mx.uint16).tolist(),
                f"Mismatch on cached eval k={k} n={n} swap={swap}",
            )

    def test_retained_intermediate_refuses_cleanly(self):
        mx.random.seed(77)
        x = mx.random.normal((1, 1, 512), dtype=mx.bfloat16)
        gw, gs, gb = _make_q4_weight(512, 512, 78)
        uw, us, ub = _make_q4_weight(512, 512, 79)
        mx.eval(x)

        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "0"
        g_ref = mx.quantized_matmul(
            x, gw, gs, gb, transpose=True, group_size=64, bits=4
        )
        u_ref = mx.quantized_matmul(
            x, uw, us, ub, transpose=True, group_size=64, bits=4
        )
        y_ref = nn.gelu_approx(g_ref) * u_ref
        mx.eval(g_ref, y_ref)

        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "1"
        g_got = mx.quantized_matmul(
            x, gw, gs, gb, transpose=True, group_size=64, bits=4
        )
        u_got = mx.quantized_matmul(
            x, uw, us, ub, transpose=True, group_size=64, bits=4
        )
        y_got = nn.gelu_approx(g_got) * u_got
        mx.eval(g_got, y_got)

        self.assertEqual(
            g_ref.view(mx.uint16).tolist(), g_got.view(mx.uint16).tolist()
        )
        self.assertEqual(
            y_ref.view(mx.uint16).tolist(), y_got.view(mx.uint16).tolist()
        )

    def test_distinct_constants_cache_key_soundness(self):
        mx.random.seed(88)
        x = mx.random.normal((1, 1, 512), dtype=mx.bfloat16)
        gw, gs, gb = _make_q4_weight(512, 512, 89)
        uw, us, ub = _make_q4_weight(512, 512, 90)
        mx.eval(x)

        def run_custom(c_cubic, c_s2p):
            g = mx.quantized_matmul(
                x, gw, gs, gb, transpose=True, group_size=64, bits=4
            )
            u = mx.quantized_matmul(
                x, uw, us, ub, transpose=True, group_size=64, bits=4
            )
            c_c = mx.array(c_cubic, dtype=mx.bfloat16)
            c_s = mx.array(c_s2p, dtype=mx.bfloat16)
            half = mx.array(0.5, dtype=mx.bfloat16)
            one = mx.array(1.0, dtype=mx.bfloat16)
            three = mx.array(3.0, dtype=mx.bfloat16)
            y = (half * g) * (
                one + mx.tanh(c_s * (g + c_c * mx.power(g, three)))
            ) * u
            mx.eval(y)
            return y

        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "0"
        ref1 = run_custom(0.044715, math.sqrt(2.0 / math.pi))
        ref2 = run_custom(0.05, 0.75)

        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "1"
        got1 = run_custom(0.044715, math.sqrt(2.0 / math.pi))
        got2 = run_custom(0.05, 0.75)

        self.assertEqual(
            ref1.view(mx.uint16).tolist(), got1.view(mx.uint16).tolist()
        )
        self.assertEqual(
            ref2.view(mx.uint16).tolist(), got2.view(mx.uint16).tolist()
        )

    def test_swiglu_unaffected(self):
        mx.random.seed(55)
        x = mx.random.normal((1, 1, 512), dtype=mx.bfloat16)
        gw, gs, gb = _make_q4_weight(512, 1024, 56)
        uw, us, ub = _make_q4_weight(512, 1024, 57)
        mx.eval(x)

        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "0"
        y0 = nn.silu(
            mx.quantized_matmul(
                x, gw, gs, gb, transpose=True, group_size=64, bits=4
            )
        ) * mx.quantized_matmul(
            x, uw, us, ub, transpose=True, group_size=64, bits=4
        )
        mx.eval(y0)
        os.environ["MLX_OMARCHY_QMM_GEGLU_FUSION"] = "1"
        y1 = nn.silu(
            mx.quantized_matmul(
                x, gw, gs, gb, transpose=True, group_size=64, bits=4
            )
        ) * mx.quantized_matmul(
            x, uw, us, ub, transpose=True, group_size=64, bits=4
        )
        mx.eval(y1)
        self.assertEqual(
            y0.view(mx.uint16).tolist(), y1.view(mx.uint16).tolist()
        )


if __name__ == "__main__":
    unittest.main()
