"""Unit tests for SdpaMaskFlashCoopmatBF16SteelHd256 (boolean-mask HD=256 flash SDPA)."""

import unittest

try:
    import numpy as np
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    np = None
    mx = None
    HAS_MLX = False


def _ref_sdpa_fp64(q, k, v, mask, scale):
    """FP64 reference for boolean-mask SDPA with all-false row zero output."""
    qf = np.asarray(q.astype(mx.float32), dtype=np.float64)
    kf = np.asarray(k.astype(mx.float32), dtype=np.float64)
    vf = np.asarray(v.astype(mx.float32), dtype=np.float64)
    mf = np.asarray(mask, dtype=bool)
    B, H, Lq, D = qf.shape
    Hkv = kf.shape[1]
    Lk = kf.shape[2]
    rep = H // Hkv
    if rep > 1:
        kf = np.repeat(kf, rep, axis=1)
        vf = np.repeat(vf, rep, axis=1)
    mf = np.broadcast_to(mf, (B, H, Lq, Lk))
    scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * float(scale)
    scores = np.where(mf, scores, -np.inf)
    row_max = np.max(scores, axis=-1, keepdims=True)
    all_masked = ~np.any(mf, axis=-1, keepdims=True)
    safe_max = np.where(all_masked, 0.0, row_max)
    exp_s = np.where(mf, np.exp(scores - safe_max), 0.0)
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    probs = np.where(all_masked, 0.0, exp_s / np.where(all_masked, 1.0, denom))
    return np.matmul(probs, vf)


class TestSdpaMaskHd256(unittest.TestCase):
    def setUp(self):
        if not HAS_MLX:
            self.skipTest("mlx unavailable")

    def _run_case(self, B, H, Hkv, Lq, Lk, mask_np, transpose_fold=False, seed=0):
        rng = np.random.default_rng(seed)
        q = mx.array(rng.standard_normal((B, H, Lq, 256)).astype(np.float32)).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((B, Hkv, Lk, 256)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((B, Hkv, Lk, 256)).astype(np.float32)).astype(mx.bfloat16)
        mask = mx.array(mask_np)
        scale = 256.0 ** -0.5

        out1 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        if transpose_fold:
            out1 = out1.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)
        out2 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        if transpose_fold:
            out2 = out2.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)
        mx.eval(out1, out2)

        # Bit-determinism check
        u1 = np.asarray(out1.view(mx.uint16))
        u2 = np.asarray(out2.view(mx.uint16))
        self.assertTrue(np.array_equal(u1, u2), "non-deterministic output")

        got = np.asarray(out1.astype(mx.float32), dtype=np.float64)
        self.assertFalse(np.isnan(got).any(), "NaN in output")
        self.assertFalse(np.isinf(got).any(), "Inf in output")

        ref = _ref_sdpa_fp64(q, k, v, mask_np, scale)
        if transpose_fold:
            ref = ref.transpose(0, 2, 1, 3).reshape(B, Lq, H * 256)

        diff = np.abs(got - ref)
        max_abs = float(diff.max())
        rms = float(np.sqrt(np.mean(diff ** 2)))
        ref_rms = float(np.sqrt(np.mean(ref ** 2))) + 1e-12
        rel_rms = rms / ref_rms
        self.assertLess(max_abs, 0.03, f"max_abs={max_abs}")
        self.assertLess(rel_rms, 0.005, f"rel_rms={rel_rms}")

    def test_sliding_window_2d(self):
        L, W = 256, 64
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        mask = (i >= j) & (i < j + W)
        self._run_case(1, 8, 4, L, L, mask, seed=1)

    def test_sliding_window_1024_transpose_fold(self):
        L, W = 1024, 256
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        mask = (i >= j) & (i < j + W)
        self._run_case(1, 8, 4, L, L, mask, transpose_fold=True, seed=2)

    def test_causal_bool_mask(self):
        L = 192
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        mask = i >= j
        self._run_case(1, 8, 4, L, L, mask, seed=3)

    def test_document_block_diagonal(self):
        L = 256
        doc = np.concatenate([np.zeros(80), np.ones(96), np.full(80, 2)])
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        mask = (doc[:, None] == doc[None, :]) & (i >= j)
        self._run_case(1, 8, 4, L, L, mask, seed=4)

    def test_ragged_lq_lk(self):
        Lq, Lk = 137, 211
        off = Lk - Lq
        i = np.arange(Lq)[:, None] + off
        j = np.arange(Lk)[None, :]
        mask = (i >= j) & (i < j + 64)
        self._run_case(1, 8, 4, Lq, Lk, mask, seed=5)

    def test_per_batch_per_head_4d_mask(self):
        B, H, Hkv, Lq, Lk = 2, 4, 2, 128, 144
        rng = np.random.default_rng(6)
        mask = rng.random((B, H, Lq, Lk)) > 0.65
        # Ensure at least one true entry per row in first half, leave a few sparse tiles
        mask[:, :, :, 0] = True
        self._run_case(B, H, Hkv, Lq, Lk, mask, seed=6)

    def test_all_false_rows_and_empty_tiles(self):
        L = 128
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        mask = (i >= j) & (i < j + 32)
        # Zero out an entire 8-row subgroup band and a single isolated row
        mask[16:24, :] = False
        mask[73, :] = False
        self._run_case(1, 4, 2, L, L, mask, seed=7)

    def test_scalar_false_fallback_no_nan(self):
        q = mx.random.normal((1, 4, 64, 256)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 64, 256)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 64, 256)).astype(mx.bfloat16)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=256.0 ** -0.5, mask=mx.array(False)
        )
        mx.eval(out)
        self.assertFalse(bool(mx.any(mx.isnan(out)).item()))


if __name__ == "__main__":
    unittest.main()
