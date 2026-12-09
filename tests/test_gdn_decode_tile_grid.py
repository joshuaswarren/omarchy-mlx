"""Grid-coverage parity for the tiled GDN decode kernel (ROWS/workgroup).

The tiled decode dispatch computes its workgroup count from the host-side
row constant. If that constant disagrees with the shader's `ROWS` (this
regressed when `ROWS` halved without the host following), the upper half
of the heads' rows is never read or written: the output stays at the
eager path's value only by luck and the returned state keeps its input
rows 64..127 unchanged. This test pins the full state tensor, with
random inputs, against the eager reference so a partial-coverage
dispatch cannot pass.
"""
import os
import unittest

# The tiled decode route must be forced explicitly: on G13-legacy parts
# (and at this geometry on some dispatch paths) the default resolves to
# the untiled prefetch kernel, which would make this grid-coverage test
# pass vacuously. The override is read at dispatch time.
os.environ["MLX_OMARCHY_GDN_DECODE_TILE"] = "1"

try:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.layers.recurrent import gated_delta_update
except ImportError as _e:
    raise unittest.SkipTest(f"mlx or mlx_lm unavailable: {_e}")


class TestGdnDecodeTileGridCoverage(unittest.TestCase):
    def test_full_row_coverage_matches_eager(self):
        mx.random.seed(1234)
        B, Hk, Hv, D = 1, 16, 32, 128
        q = (mx.random.normal((B, 1, Hk, D)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((B, 1, Hk, D)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((B, 1, Hv, D)) * 0.2).astype(mx.bfloat16)
        a = (mx.random.normal((B, 1, Hv)) * 0.5).astype(mx.bfloat16)
        b = (mx.random.normal((B, 1, Hv)) * 0.5).astype(mx.bfloat16)
        al = (mx.random.normal((Hv,)) * 0.5 - 2.0).astype(mx.bfloat16)
        dt = (mx.random.normal((Hv,)) * 0.5).astype(mx.bfloat16)
        st_in = (mx.random.normal((B, Hv, D, D)) * 0.2).astype(mx.float32)
        mx.eval(q, k, v, a, b, al, dt, st_in)

        y_k, s_k = gated_delta_update(
            q, k, v, a=a, b=b, A_log=al, dt_bias=dt, state=st_in,
            use_kernel=True)
        y_e, s_e = gated_delta_update(
            q, k, v, a=a, b=b, A_log=al, dt_bias=dt, state=st_in,
            use_kernel=False)
        mx.eval(y_k, s_k, y_e, s_e)

        y_k = np.array(y_k.astype(mx.float32))
        s_k = np.array(s_k.astype(mx.float32))
        y_e = np.array(y_e.astype(mx.float32))
        s_e = np.array(s_e.astype(mx.float32))

        self.assertFalse(np.isnan(y_k).any(), "kernel output has NaNs")
        self.assertFalse(np.isnan(s_k).any(), "kernel state has NaNs")
        self.assertLess(
            float(np.max(np.abs(y_k - y_e))), 5e-2,
            "kernel output diverges from eager")
        # The decisive pins: the upper-half state rows are exactly the rows a
        # stale dispatch count (Dv/32 while the shader walks Dv/16 rows per
        # workgroup) leaves untouched - a half-coverage dispatch keeps the
        # INPUT values there, which this random-state test cannot mistake for
        # a pass.
        self.assertLess(
            float(np.max(np.abs(s_k[..., :64] - s_e[..., :64]))), 1e-4,
            "kernel state rows 0-63 diverge from eager")
        self.assertLess(
            float(np.max(np.abs(s_k[..., 64:] - s_e[..., 64:]))), 1e-4,
            "kernel state rows 64-127 diverge from eager (grid undercoverage)")


if __name__ == "__main__":
    unittest.main()
