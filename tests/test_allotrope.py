# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Allotrope unified mixed-precision KV slab: bit-exact parity vs the naive
per-layer reference at the same policy, slab allocator invariants, and the
composable dense-view contract the fused SDPA kernels require."""

from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

try:
    import mlx.core as mx

    from omarchy_mlx.allotrope import (
        AllotropeCache,
        Format,
        LayeredCaches,
        Policy,
        Precision,
        Slab,
        SlabFull,
        TOKENS_PER_BLOCK,
        _packed_sizes,
    )

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False

NLAYERS = 8
B, H, D = 1, 4, 128


def _sha(a: mx.array) -> str:
    mx.eval(a)
    flat = mx.reshape(mx.view(mx.contiguous(a), mx.uint8), (-1,))
    return hashlib.sha256(bytes(flat.tolist())).hexdigest()[:16]


def _block(seed: int, t: int, dtype=None) -> mx.array:
    return mx.random.normal((B, H, t, D), dtype=dtype or mx.bfloat16, key=mx.random.key(seed))


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed")
class TestPackedSizes(unittest.TestCase):
    def test_uses_dtype_metadata_without_allocating_an_array(self):
        with patch.object(mx, "array", side_effect=AssertionError("size lookup allocated an array")):
            self.assertEqual(_packed_sizes((1, 4, 64, 128), mx.bfloat16, Format(Precision.Q4)), (16384, 1024, 1024))
            self.assertEqual(_packed_sizes((1, 4, 64, 128), mx.float32, Format(Precision.Q8)), (32768, 2048, 2048))


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed")
class TestSlab(unittest.TestCase):
    def test_alloc_free_coalesce(self):
        slab = Slab(1 << 20)
        a = slab.alloc(1000)
        b = slab.alloc(2000)
        c = slab.alloc(100)
        self.assertEqual((a.offset, b.offset), (0, 1000))
        slab.free(b)
        slab.free(a)
        # two freed neighbours coalesce back with nothing lost
        self.assertEqual(slab.free_spans, 2)
        d = slab.alloc(2900)  # fits only in the coalesced 3000-byte run
        self.assertEqual(d.offset, 0)
        slab.free(d)
        slab.free(c)
        self.assertEqual(slab.used_bytes, 0)
        self.assertEqual(slab.free_spans, 1)

    def test_free_bridges_neighbors_without_changing_the_freed_span(self):
        class SmallSlab(Slab):
            CHUNK = 12

        slab = SmallSlab(24)
        spans = [slab.alloc(4) for _ in range(6)]
        for i in (2, 3, 0, 1, 5, 4):
            slab.free(spans[i])
        self.assertEqual([(s.offset, s.nbytes) for s in spans],
                         [(i * 4, 4) for i in range(6)])
        self.assertEqual(slab.used_bytes, 0)
        self.assertEqual(slab.free_spans, 2)
        with self.assertRaises(SlabFull):
            slab.alloc(13)
        self.assertEqual([slab.alloc(12).offset for _ in range(2)], [0, 12])

    def test_no_overlap(self):
        slab = Slab(1 << 16)
        spans = [slab.alloc(1024) for _ in range(40)]
        live = sorted(spans, key=lambda s: s.offset)
        for prev, cur in zip(live, live[1:]):
            self.assertLessEqual(prev.offset + prev.nbytes, cur.offset)

    def test_full_raises(self):
        slab = Slab(2048)
        slab.alloc(2048)
        with self.assertRaises(SlabFull):
            slab.alloc(1)


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed")
class TestPolicy(unittest.TestCase):
    def test_anchor_and_mid(self):
        pol = Policy(anchor_layers=2, mid_bits=Precision.Q8, sink_blocks=1)
        self.assertEqual(pol.format_for(0, NLAYERS, 5).bits, 16)
        self.assertEqual(pol.format_for(NLAYERS - 1, NLAYERS, 5).bits, 16)
        self.assertEqual(pol.format_for(3, NLAYERS, 0).bits, 16)   # sink block
        self.assertEqual(pol.format_for(3, NLAYERS, 3).bits, 8)   # middle
        pol4 = Policy(anchor_layers=1, mid_bits=Precision.Q4, sink_blocks=0)
        self.assertEqual(pol4.format_for(3, NLAYERS, 0).bits, 4)

    def test_format_refuses_bad_bits(self):
        with self.assertRaises(ValueError):
            Format(3)

    def test_cache_refuses_bad_tokens_per_block(self):
        # update() divides buf.shape[2] by tokens_per_block; a non-positive or
        # non-int value must refuse at construction, not mid-write.
        for bad in (0, -4, 2.5, "16", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    AllotropeCache(NLAYERS, 1 << 20, tokens_per_block=bad)
        self.assertEqual(AllotropeCache(NLAYERS, 1 << 20).tokens_per_block,
                         TOKENS_PER_BLOCK)


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed")
class TestCache(unittest.TestCase):
    def _fill(self, cache, seeds=(1, 2, 3), tails=(96, 64, 20)):
        for layer in range(NLAYERS):
            for s, t in zip(seeds, tails):
                cache.update(layer, _block(layer * 100 + s, t), _block(layer * 100 + s + 50, t))

    def test_fp16_page_roundtrip_exact(self):
        cap = AllotropeCache(NLAYERS, 1 << 24, Policy(mid_bits=Precision.FP16, sink_blocks=0))
        x = _block(7, 40)
        cap.update(3, x, x)
        k, _ = cap.dense_view(3)
        mx.eval(k)
        self.assertTrue(bool(mx.all(k == x).item()))

    def test_bit_exact_parity_vs_reference(self):
        for mid in (Precision.Q8, Precision.Q4):
            pol = Policy(anchor_layers=2, mid_bits=mid, sink_blocks=1)
            a = AllotropeCache(NLAYERS, 1 << 25, pol)
            r = LayeredCaches(NLAYERS, pol)
            self._fill(a)
            self._fill(r)
            for layer in range(NLAYERS):
                ak, av = a.dense_view(layer)
                rk, rv = r.dense_view(layer)
                mx.eval(ak, av, rk, rv)
                self.assertEqual(ak.shape, rk.shape)
                self.assertTrue(bool(mx.all(ak == rk).item()), f"K layer {layer} mid={mid}")
                self.assertTrue(bool(mx.all(av == rv).item()), f"V layer {layer} mid={mid}")

    def test_parity_across_updates_and_partial_tails(self):
        pol = Policy(anchor_layers=1, mid_bits=Precision.Q4, sink_blocks=1)
        a = AllotropeCache(NLAYERS, 1 << 25, pol)
        r = LayeredCaches(NLAYERS, pol)
        for layer in range(NLAYERS):
            for s, t in ((1, 130), (2, 30), (3, 64)):  # 224 tokens, ragged tails
                a.update(layer, _block(layer + s, t), _block(layer + s + 9, t))
                r.update(layer, _block(layer + s, t), _block(layer + s + 9, t))
        for layer in range(NLAYERS):
            self.assertEqual(a.n_tokens(layer), 224)
            ak, av = a.dense_view(layer)
            rk, rv = r.dense_view(layer)
            mx.eval(ak, av, rk, rv)
            self.assertTrue(bool(mx.all(ak == rk).item()))
            self.assertTrue(bool(mx.all(av == rv).item()))

    def test_coalesced_q4_q8_readout_matches_bits_across_sinks_chunks_and_tails(self):
        # Two batches and three heads force [page,B,H,T,D] -> [B,H,page*T,D]
        # reordering. With 8-token pages this small slab chunk fits only a
        # few pages and crosses physical chunks partway through the trace.
        with patch.object(Slab, "CHUNK", 1 << 16):
            for bits in (Precision.Q4, Precision.Q8):
                with self.subTest(bits=bits):
                    policy = Policy(anchor_layers=0, mid_bits=bits, sink_blocks=1)
                    cache = AllotropeCache(1, 1 << 20, policy, tokens_per_block=8)
                    for seed, tokens in ((0, 8 * 13), (20, 8 * 4 + 3)):
                        x = mx.random.normal((2, 3, tokens, D), dtype=mx.bfloat16, key=mx.random.key(seed))
                        y = mx.random.normal(x.shape, dtype=mx.bfloat16, key=mx.random.key(seed + 1))
                        cache.update(0, x, y)
                    with patch.object(cache, "_read_run", wraps=cache._read_run) as read_run:
                        candidate = cache.dense_view(0, coalesce=True)
                    self.assertGreater(read_run.call_count, 0)
                    expected = cache.dense_view(0)
                    for got, want in zip(candidate, expected):
                        self.assertEqual(got.shape, (2, 3, 139, D))
                        self.assertEqual(_sha(got), _sha(want))

    def test_count_uses_full_pages_and_pending_tail_without_walking_pages(self):
        class NoIteration(list):
            def __iter__(self):
                raise AssertionError("counting tokens must not walk sealed pages")

        a = AllotropeCache(2, 1 << 20, tokens_per_block=16)
        x = _block(3, 35)
        a.update(0, x, x)
        pages = a.vpt.pages
        with patch.object(a.vpt, "pages", side_effect=lambda *key: NoIteration(pages(*key))):
            self.assertEqual(a.n_tokens(0), 35)
            self.assertEqual(a.n_tokens(1), 0)

        a.evict_layer(0)
        self.assertEqual(a.n_tokens(0), 0)
        a.update(0, x[:, :, :7], x[:, :, :7])
        self.assertEqual(a.n_tokens(0), 7)

    def test_decode_steps_mint_no_pages(self):
        """One-token updates (the decode contract): a sub-block tail buffers
        dense until a full block lands — no page per token, no O(tokens) concat."""
        pol = Policy(anchor_layers=1, mid_bits=Precision.Q8, sink_blocks=0)
        a = AllotropeCache(NLAYERS, 1 << 25, pol)
        r = LayeredCaches(NLAYERS, pol)
        for layer in range(NLAYERS):
            for t in range(130):
                a.update(layer, _block(layer * 1000 + t, 1), _block(layer * 1000 + t + 500, 1))
                r.update(layer, _block(layer * 1000 + t, 1), _block(layer * 1000 + t + 500, 1))
            self.assertEqual(a.n_tokens(layer), 130)
            self.assertEqual(len(a.vpt.pages(layer, "k")), 2)  # 128 paged, 2 pending
            ak, av = a.dense_view(layer)
            rk, rv = r.dense_view(layer)
            mx.eval(ak, av, rk, rv)
            self.assertTrue(bool(mx.all(ak == rk).item()), f"K layer {layer}")
            self.assertTrue(bool(mx.all(av == rv).item()), f"V layer {layer}")

    def test_evict_layer_reclaims(self):
        cap = AllotropeCache(NLAYERS, 1 << 24, Policy(mid_bits=Precision.Q8))
        for layer in range(3):
            cap.update(layer, _block(layer, 128), _block(layer + 9, 128))
        used = cap.slab.used_bytes
        self.assertGreater(used, 0)
        freed = cap.evict_layer(1)
        self.assertGreater(freed, 0)
        self.assertEqual(cap.slab.used_bytes, used - freed)
        with self.assertRaises(KeyError):
            cap.dense_view(1)

    def test_mixed_precision_saves_bytes(self):
        dense = AllotropeCache(NLAYERS, 1 << 25, Policy(mid_bits=Precision.FP16, sink_blocks=0))
        mixed = AllotropeCache(NLAYERS, 1 << 25, Policy(anchor_layers=2, mid_bits=Precision.Q4))
        for layer in range(NLAYERS):
            for cache in (dense, mixed):
                cache.update(layer, _block(layer, 256), _block(layer + 9, 256))
        self.assertLess(mixed.slab.used_bytes, dense.slab.used_bytes)

    def test_dense_view_feeds_sdpa(self):
        pol = Policy(anchor_layers=1, mid_bits=Precision.Q8, sink_blocks=1)
        a = AllotropeCache(NLAYERS, 1 << 25, pol)
        r = LayeredCaches(NLAYERS, pol)
        self._fill(a, seeds=(4, 5), tails=(128, 64))
        self._fill(r, seeds=(4, 5), tails=(128, 64))
        for layer in (0, 3, NLAYERS - 1):
            ak, av = a.dense_view(layer)
            rk, rv = r.dense_view(layer)
            q = mx.random.normal((B, H, 1, D), dtype=mx.bfloat16)
            ao = mx.fast.scaled_dot_product_attention(q, ak, av, scale=1.0)
            ro = mx.fast.scaled_dot_product_attention(q, rk, rv, scale=1.0)
            mx.eval(ao, ro)
            self.assertTrue(bool(mx.all(ao == ro).item()), f"SDPA layer {layer}")


if __name__ == "__main__":
    unittest.main()
