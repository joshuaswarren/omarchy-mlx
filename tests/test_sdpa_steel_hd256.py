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


class TestSdpaSteelHd256(unittest.TestCase):
    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _check_case(self, B, H, Hkv, Lq, Lk, seed=42, fold_transpose=False):
        mx.random.seed(seed)
        scale = 256.0 ** -0.5
        q = (mx.random.normal((B, H, Lq, 256)) * 0.5).astype(mx.bfloat16)
        k = (mx.random.normal((B, Hkv, Lk, 256)) * 0.5).astype(mx.bfloat16)
        v = (mx.random.normal((B, Hkv, Lk, 256)) * 0.5).astype(mx.bfloat16)
        mx.eval(q, k, v)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        if fold_transpose:
            out = out.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)
        mx.eval(out)
        # Run twice to confirm bit-exact determinism
        out2 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        if fold_transpose:
            out2 = out2.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)
        mx.eval(out2)
        np.testing.assert_array_equal(
            np.array(out.view(mx.uint16)), np.array(out2.view(mx.uint16))
        )

        ref = _ref_causal_sdpa_fp64(q, k, v, scale)
        if fold_transpose:
            ref = ref.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)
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

    def test_aligned_and_ragged_square(self):
        self._check_case(1, 8, 2, 64, 64, seed=11)
        self._check_case(1, 8, 2, 67, 67, seed=12)
        self._check_case(1, 16, 2, 131, 131, seed=13)
        self._check_case(2, 4, 4, 256, 256, seed=14)

    def test_chunked_kv_cache_and_transpose_fold(self):
        self._check_case(1, 8, 2, 73, 311, seed=21)
        self._check_case(1, 8, 2, 128, 512, seed=22)
        self._check_case(1, 8, 2, 257, 257, seed=23, fold_transpose=True)
        self._check_case(1, 16, 2, 128, 384, seed=24, fold_transpose=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
