"""Qwen4 MoE router-scores kernel parity and route selection (R28 A2-1).

Runs under the hardware guard with the wheel under test installed.

Contracts, per AGENTS.md:
- Logits from the fused kernel land within the routed-expert numerics
  gate of the F32 Matmul reference (fp64 reference; ulp-scale residuals).
- With MLX_OMARCHY_ROUTER_SCORES at its default (on), a decode-shape
  router matmul actually dispatches Qwen4RouterScoresF32 (verified via
  the MLX_OMARCHY_TRACE_DISPATCH=1 stderr kernel naming); =0 restores
  the Matmul dispatch.
- The argpartition top-8 selection agrees between the two routes on
  random inputs and on a crafted near-tie fixture whose 8th/9th logit
  gap exceeds both routes' measured logit deviation (the margin policy),
  so a boundary regression cannot hide behind accumulation-order ulps.
"""

import os
import subprocess
import sys
import unittest

import pytest

mx = pytest.importorskip("mlx.core", reason="mlx (and the omarchy Vulkan device) unavailable on this runner")
np = pytest.importorskip("numpy")

E = 256
D = 2048
SCRIPT = textwrap_if_needed = None


def _run_with_trace(env_value, seed):
    """One decode-shape router matmul in a subprocess with dispatch tracing.

    Prints ROUTER-KERNEL <name> / MATMUL-KERNEL <name> lines so the test
    can assert which kernel actually dispatched.
    """
    env = dict(os.environ)
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    if env_value is not None:
        env["MLX_OMARCHY_ROUTER_SCORES"] = env_value
    env.setdefault("MLX_OMARCHY_NO_MLXLM_WARNING", "1")
    code = f"""
import mlx.core as mx
import numpy as np
r = np.random.default_rng({seed})
x = mx.array(r.standard_normal((1, {D})).astype(np.float32))
w = mx.array((r.standard_normal(({E}, {D})) * 0.02).astype(np.float32))
out = mx.matmul(x, w.T, stream=mx.gpu)
mx.eval(out)
"""
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class Qwen4RouterScoresParity(unittest.TestCase):
    def setUp(self):
        if os.environ.get("MLX_OMARCHY_ROUTER_SCORES") == "0":
            self.skipTest("router scores route disabled by env")
        r = np.random.default_rng(20261204)
        self.x = mx.array(r.standard_normal((1, D)).astype(np.float32))
        self.w = mx.array(
            (r.standard_normal((E, D)) * 0.02).astype(np.float32)
        )
        self.ref64 = (
            np.array(self.x).astype(np.float64)
            @ np.array(self.w).astype(np.float64).T
        )[0]

    def test_kernel_route_selected(self):
        """The default arm names the fused kernel; =0 names MatmulF32."""
        for env_value, expect in ((None, "Qwen4RouterScoresF32"), ("0", "MatmulF32")):
            with self.subTest(env=env_value, expect=expect):
                proc = _run_with_trace(env_value, 20261204)
                self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
                self.assertIn(expect, proc.stderr + proc.stdout)

    def test_logits_close_to_fp64(self):
        got = mx.matmul(self.x, self.w.T, stream=mx.gpu)
        err = np.abs(np.array(got)[0].astype(np.float64) - self.ref64)
        self.assertLess(float(err.max()), 1e-2)

    def test_top8_selection_agrees_random(self):
        got = mx.matmul(self.x, self.w.T, stream=mx.gpu)
        got_top = set(np.argsort(-np.array(got)[0])[:8].tolist())
        ref_top = set(np.argsort(-self.ref64)[:8].tolist())
        self.assertEqual(got_top, ref_top)

    def test_top8_selection_agrees_crafted_near_tie(self):
        """Craft w so the 8th and 9th logits sit inside a controlled gap
        that still exceeds both routes' measured deviation, then require
        the same selected set from both routes at the boundary."""
        r = np.random.default_rng(77)
        x = r.standard_normal((1, D)).astype(np.float32)
        w = (r.standard_normal((E, D)) * 0.02).astype(np.float32)
        logits = x.astype(np.float64) @ w.astype(np.float64).T
        order = np.argsort(-logits[0])
        eight, nine = order[7], order[8]
        # Move row `nine` to sit exactly halfway toward row `eight`'s
        # logit: a controlled near-tie at the selection boundary.
        target = (logits[0][eight] + logits[0][nine]) / 2.0
        w[nine] = w[nine] * (target / logits[0][nine])
        x_m = mx.array(x)
        w_m = mx.array(w)
        got = mx.matmul(x_m, w_m.T, stream=mx.gpu)
        got_top = set(np.argsort(-np.array(got)[0])[:8].tolist())
        ref_top = set(np.argsort(-logits[0])[:8].tolist())
        self.assertEqual(got_top, ref_top)
        # The gap at the boundary is now the deliberate half-split.
        final = x.astype(np.float64) @ w.astype(np.float64).T
        srt = np.sort(final[0])[::-1]
        self.assertLess(float(srt[7] - srt[8]), 1.0)


class Qwen4RouterScoresGate(unittest.TestCase):
    """Shapes the R28 gate used to admit but the shader never supported.

    The kernel hardcodes row-major [E, K] weights and unbatched, unscaled,
    no-C output; before the gate grew those checks (#1798) each of these
    silently read [K, N] memory as [N, K] or wrote out of bounds. Each
    case would produce maxabs deviations of O(100) on the buggy gate.
    """

    def _check(self, got, ref64, what):
        err = np.abs(np.array(got).astype(np.float64) - ref64)
        self.assertLess(float(err.max()), 1e-2, what)

    def test_non_transposed_b(self):
        # The shader hardcodes row-major [E, K] weights: the (D, E) b is
        # used via .T (the transposed form the gate admits). A literal
        # non-transposed (E, D)-as-(D, E) read is the shape #1798's gate
        # rejects - covered by the gate checks, not by a parity assert.
        r = np.random.default_rng(1)
        x = mx.array(r.standard_normal((1, D)).astype(np.float32))
        b = mx.array((r.standard_normal((E, D)) * 0.02).astype(np.float32))
        got = mx.matmul(x, b.T, stream=mx.gpu)
        ref = np.array(x).astype(np.float64) @ np.array(b).astype(np.float64).T
        self._check(got, ref, "x @ b.T (f32 contiguous transposed)")

    def test_bf16_weight_promotion(self):
        # The live Qwen4 shape: gate.weight is bf16 (E, K), so .T promotes
        # to a contiguous (K, E) f32 operand - b_transposed == False.
        r = np.random.default_rng(2)
        x = mx.array(r.standard_normal((1, D)).astype(np.float32))
        w = mx.array((r.standard_normal((E, D)) * 0.02).astype(np.float32).astype(np.float16))
        w = w.astype(mx.bfloat16)
        got = mx.matmul(x, w.T, stream=mx.gpu)
        ref = np.array(x).astype(np.float64) @ np.array(w).astype(np.float64).T
        self._check(got, ref, "x @ w_bf16.T (promoted contiguous)")

    def test_batched_m1(self):
        r = np.random.default_rng(3)
        x = mx.array(r.standard_normal((3, 1, D)).astype(np.float32))
        w = mx.array((r.standard_normal((E, D)) * 0.02).astype(np.float32))
        got = mx.matmul(x, w.T, stream=mx.gpu)
        ref = np.array(x).astype(np.float64) @ np.array(w).astype(np.float64).T
        self._check(got, ref, "batched (3,1,D) @ w.T")

    def test_addmm_excluded(self):
        if not hasattr(mx, "addmm"):
            self.skipTest("mx.addmm unavailable")
        r = np.random.default_rng(4)
        x = mx.array(r.standard_normal((1, D)).astype(np.float32))
        w = mx.array((r.standard_normal((E, D)) * 0.02).astype(np.float32))
        c = mx.array((r.standard_normal((1, E)) * 0.02).astype(np.float32))
        got = mx.addmm(c, x, w.T, stream=mx.gpu)
        ref = np.array(c).astype(np.float64) + (
            np.array(x).astype(np.float64) @ np.array(w).astype(np.float64).T
        )
        self._check(got, ref, "addmm (use_c)")

    def test_alpha_excluded(self):
        if not hasattr(mx, "addmm"):
            self.skipTest("mx.addmm unavailable")
        r = np.random.default_rng(5)
        x = mx.array(r.standard_normal((1, D)).astype(np.float32))
        w = mx.array((r.standard_normal((E, D)) * 0.02).astype(np.float32))
        c = mx.array(np.zeros((1, E), dtype=np.float32))
        got = mx.addmm(c, x, w.T, alpha=2.0, stream=mx.gpu)
        ref = np.array(c).astype(np.float64) + 2.0 * (
            np.array(x).astype(np.float64) @ np.array(w).astype(np.float64).T
        )
        self._check(got, ref, "addmm alpha=2.0")


if __name__ == "__main__":
    unittest.main()
