import unittest

try:
    import numpy as np
    import mlx.core as mx
except ImportError:
    np = None
    mx = None


def _ref_causal_sdpa_fp64(q, k, v, scale):
    q_np = np.array(q.astype(mx.float32)).astype(np.float64)
    k_np = np.array(k.astype(mx.float32)).astype(np.float64)
    v_np = np.array(v.astype(mx.float32)).astype(np.float64)
    B, H, Lq, D = q_np.shape
    _, Hkv, Lk, _ = k_np.shape
    rep = H // Hkv
    k_rep = np.repeat(k_np, rep, axis=1)
    v_rep = np.repeat(v_np, rep, axis=1)
    scores = np.matmul(q_np, np.swapaxes(k_rep, -1, -2)) * float(scale)
    koff = Lk - Lq
    row = np.arange(Lq)[:, None]
    col = np.arange(Lk)[None, :]
    mask = col <= (row + koff)
    scores = np.where(mask[None, None, :, :], scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    p /= np.sum(p, axis=-1, keepdims=True)
    return np.matmul(p, v_rep)


class TestSdpaCoopmatPvOutLayout(unittest.TestCase):
    """Numerical coverage for the coopmat PV out-view contract
    (joshuaswarren/omarchy-mlx#2268): the kernel stores flat row-major into
    the destination, so decode GQA views whose matrix axes are packed are
    written directly while strided multi-chunk prefill views still take the
    result + copy fallback. Both layouts must match the composed reference.
    """

    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _check_case(self, B, H, Hkv, Lq, Lk, seed=42, mask=None):
        mx.random.seed(seed)
        scale = 128.0 ** -0.5
        q = (mx.random.normal((B, H, Lq, 128)) * 0.5).astype(mx.bfloat16)
        k = (mx.random.normal((B, Hkv, Lk, 128)) * 0.5).astype(mx.bfloat16)
        v = (mx.random.normal((B, Hkv, Lk, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(q, k, v)

        kwargs = {} if mask is None else {"mask": mask}
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)
        mx.eval(out)
        out2 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)
        mx.eval(out2)
        np.testing.assert_array_equal(
            np.array(out.view(mx.uint16)), np.array(out2.view(mx.uint16))
        )

        ref = _ref_causal_sdpa_fp64(q, k, v, scale)
        got = np.array(out.astype(mx.float32)).astype(np.float64)
        self.assertFalse(np.isnan(got).any())
        max_abs = float(np.max(np.abs(got - ref)))
        rms_err = float(np.sqrt(np.mean((got - ref) ** 2)))
        rms_ref = float(np.sqrt(np.mean(ref ** 2)))
        rel_rms = rms_err / max(rms_ref, 1e-12)
        self.assertLess(
            rel_rms,
            0.005,
            f"rel_rms={rel_rms:.6f} max_abs={max_abs:.5f} for B={B} H={H}/{Hkv} Lq={Lq} Lk={Lk}",
        )

    def test_packed_gqa_decode_destination(self):
        # (B,H,1,D) output views are physically packed: the PV kernel's flat
        # store is already correct and the copy is elided.
        self._check_case(1, 8, 2, 1, 37, seed=11)
        self._check_case(2, 16, 4, 1, 128, seed=12)
        self._check_case(4, 8, 1, 1, 512, seed=13)

    def test_strided_multichunk_prefill_fallback(self):
        # Lq > 64 rows per chunk makes the out view strided; the copy path
        # must still produce identical results against the reference.
        self._check_case(1, 8, 2, 96, 200, seed=21, mask="causal")
        self._check_case(2, 8, 2, 150, 300, seed=22, mask="causal")
        self._check_case(1, 16, 4, 257, 257, seed=23, mask="causal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
