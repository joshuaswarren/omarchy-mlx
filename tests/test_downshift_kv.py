# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Downshift nested INT8->INT4 KV cache: in-span tiering, accuracy vs direct Q4, memory."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import mlx.core as mx

    from omarchy_mlx.allotrope import GROUP_SIZE, TOKENS_PER_BLOCK, Format, Precision
    from omarchy_mlx.downshift_kv import (
        DownshiftCache,
        DownshiftPolicy,
        kv_tier_footprint,
        packed_span_nbytes,
    )

try:
    import mlx.core as mx

    from omarchy_mlx.allotrope import GROUP_SIZE, TOKENS_PER_BLOCK, Format, Precision
    from omarchy_mlx.downshift_kv import (
        DownshiftCache,
        DownshiftPolicy,
        kv_tier_footprint,
        packed_span_nbytes,
    )

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False


def _mlx_gpu_ok() -> bool:
    if not _HAS_MLX:
        return False
    try:
        prev = mx.default_device()
        mx.set_default_device(mx.gpu)
        mx.eval(mx.array(0))
        mx.set_default_device(prev)
        return True
    except (ImportError, RuntimeError, OSError, ValueError):
        return False

NLAYERS = 4
B, H, D = 1, 4, 128


def _block(seed: int, t: int) -> mx.array:
    return mx.random.normal((B, H, t, D), dtype=mx.bfloat16, key=mx.random.key(seed))


@unittest.skipUnless(_mlx_gpu_ok(), "mlx GPU backend required")
class TestDownshift(unittest.TestCase):
    def test_q4_fits_in_q8_span(self):
        shape = (1, H, TOKENS_PER_BLOCK, D)
        q8 = packed_span_nbytes(shape, mx.bfloat16, Precision.Q8)
        q4 = packed_span_nbytes(shape, mx.bfloat16, Precision.Q4)
        self.assertLess(q4, q8)

    def _nested_q4_dense_view(
        self, cache: DownshiftCache, layer: int, which: str
    ) -> mx.array:
        """Explicit dequant(Q8)->quantize(Q4)->dequant, blockwise (downshift semantics)."""
        parts = []
        for page in cache.vpt.pages(layer, which):
            dense = cache._read_block(page)
            q, sc, bi = mx.quantize(
                dense, group_size=GROUP_SIZE, bits=cache.downshift_policy.fine_bits
            )
            parts.append(
                mx.dequantize(q, sc, bi, group_size=GROUP_SIZE, bits=Precision.Q4)
            )
        self.assertTrue(parts)
        return mx.concatenate(parts, axis=2)

    def test_downshift_matches_nested_q4_requant(self):
        """After downshift, dense_view matches explicit Q8 dequant -> requantize Q4."""
        pol_ds = DownshiftPolicy(
            anchor_layers=1, sink_blocks=0, coarse_bits=8, fine_bits=4
        )
        ds = DownshiftCache(NLAYERS, 1 << 24, pol_ds)
        for layer in range(NLAYERS):
            k = _block(layer, 128)
            v = _block(layer + 100, 128)
            ds.update(layer, k, v)
        nested = {
            (layer, which): self._nested_q4_dense_view(ds, layer, which)
            for layer in range(NLAYERS)
            for which in ("k", "v")
        }
        ds.downshift_cold_blocks(keep_warm_blocks=0)
        # Anchor layers stay FP16; only middle layers use INT8->INT4 downshift.
        for layer in range(pol_ds.anchor_layers, NLAYERS - pol_ds.anchor_layers):
            dk, dv = ds.dense_view(layer)
            mx.eval(dk, dv, nested[(layer, "k")], nested[(layer, "v")])
            self.assertTrue(bool(mx.all(dk == nested[(layer, "k")]).item()), layer)
            self.assertTrue(bool(mx.all(dv == nested[(layer, "v")]).item()), layer)

    def test_zero_copy_span_stable(self):
        pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
        c = DownshiftCache(NLAYERS, 1 << 23, pol)
        c.update(0, _block(1, 64), _block(2, 64))
        offs = [(p.span.offset, p.span.nbytes) for p in c.vpt.pages(0, "k")]
        c.downshift_block(0, "k", 0)
        after = [(p.span.offset, p.span.nbytes) for p in c.vpt.pages(0, "k")]
        self.assertEqual(offs, after)

    def test_downshift_saves_logical_bytes(self):
        pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
        c = DownshiftCache(NLAYERS, 1 << 24, pol)
        for layer in range(NLAYERS):
            c.update(layer, _block(layer, 192), _block(layer + 9, 192))
        used_q8 = c.slab.used_bytes
        saved = c.downshift_cold_blocks(keep_warm_blocks=1)
        self.assertGreater(saved, 0)
        st = c.tier_stats()
        self.assertGreater(st["pages_q4"], 0)
        # span not shrunk — slab footprint unchanged; saved counts packed payload shrink
        self.assertEqual(c.slab.used_bytes, used_q8)

    def test_kv_tier_footprint_monotone(self):
        small = kv_tier_footprint(NLAYERS, 4096, H, D, fine_block_fraction=0.0)
        large = kv_tier_footprint(NLAYERS, 4096, H, D, fine_block_fraction=1.0)
        self.assertLess(large["kv_bytes_total"], small["kv_bytes_total"])

    def test_kv_tier_footprint_refuses_bad_tokens_per_block(self):
        # n_blocks / pending divide and modulo by tokens_per_block.
        for bad in (0, -4, 2.5, "16", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    kv_tier_footprint(NLAYERS, 4096, H, D, tokens_per_block=bad)

@unittest.skipUnless(_HAS_MLX, "requires the MLX wheel")
class TestBatchedDownshift(unittest.TestCase):
    def test_serial_downshift_preserves_32_element_groups(self):
        class GroupsOf32(DownshiftPolicy):
            def format_for(self, layer, n_layers, block_idx):
                return Format(self.coarse_bits, 32)

        cache = DownshiftCache(1, 1 << 20, GroupsOf32())
        cache.update(0, _block(1, TOKENS_PER_BLOCK), _block(2, TOKENS_PER_BLOCK))
        page = cache.vpt.pages(0, "k")[0]
        self.assertEqual(page.fmt, Format(Precision.Q8, 32))
        self.assertGreater(cache.downshift_cold_blocks(0), 0)
        self.assertEqual(cache.vpt.pages(0, "k")[0].fmt, Format(Precision.Q4, 32))

    def test_batch_opt_in_and_dense_byte_budget_preserve_serial_result(self):
        def run(**kwargs):
            cache = DownshiftCache(1, 1 << 20, DownshiftPolicy(anchor_layers=0, sink_blocks=0))
            key = _block(1, 5 * TOKENS_PER_BLOCK)
            cache.update(0, key, _block(2, 5 * TOKENS_PER_BLOCK))
            with patch.object(cache, "_downshift_group", wraps=cache._downshift_group) as batch:
                saved = cache.downshift_cold_blocks(0, **kwargs)
            payloads = [
                cache.slab.read(page.span)
                for _, pages in cache.vpt.all_pages() for page in pages
            ]
            return saved, payloads, [len(call.args[1]) for call in batch.call_args_list]

        serial_saved, serial_bytes, serial_batches = run()
        self.assertEqual(serial_batches, [])
        self.assertGreater(serial_saved, 0)
        page_bytes = _block(1, TOKENS_PER_BLOCK).nbytes
        for budget, sizes in ((page_bytes - 1, []), (2 * page_bytes, [2, 2, 2, 2])):
            with self.subTest(budget=budget):
                saved, payloads, batches = run(batch_dense_bytes=budget)
                self.assertEqual(batches, sizes)
                self.assertEqual(saved, serial_saved)
                for actual, expected in zip(payloads, serial_bytes, strict=True):
                    self.assertTrue(mx.array_equal(actual, expected).item())

    def test_batched_downshift_page_bytes_match_loop(self):
        """The batched cold pass writes the same slab bytes and metadata as the loop."""

        def run(batched: bool):
            pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
            c = DownshiftCache(NLAYERS, 1 << 23, pol)
            for layer in range(NLAYERS):
                c.update(layer, _block(layer, 128), _block(layer + 100, 128))
            saved = 0
            for layer in range(NLAYERS):
                for which in ("k", "v"):
                    pages = c.vpt.pages(layer, which)
                    for bi in range(len(pages)):
                        if batched:
                            continue
                        saved += c.downshift_block(layer, which, bi)
            if batched:
                saved = c.downshift_cold_blocks(keep_warm_blocks=0, batch_dense_bytes=1 << 20)
            snapshot = [
                (p.span.offset, p.span.nbytes,
                 bytes(c.slab.read(p.span).tolist()))
                for layer in range(NLAYERS)
                for which in ("k", "v")
                for p in c.vpt.pages(layer, which)
            ]
            stats = c.tier_stats()
            return saved, snapshot, stats

        saved_loop, snap_loop, stats_loop = run(batched=False)
        saved_batch, snap_batch, stats_batch = run(batched=True)
        self.assertEqual(saved_loop, saved_batch)
        self.assertEqual(snap_loop, snap_batch)
        self.assertEqual(stats_loop, stats_batch)

    def test_batched_downshift_mixed_tiers_keeps_fine_pages(self):
        """A page already at the fine tier is left alone inside a batch, and
        the batch's saved count still matches the per-block path."""
        pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
        c = DownshiftCache(NLAYERS, 1 << 23, pol)
        for layer in range(NLAYERS):
            c.update(layer, _block(layer, 128), _block(layer + 100, 128))
        pages = c.vpt.pages(1, "k")
        # Move the middle cold page to the fine tier by hand (no eval needed:
        # the read path only touches it in _read_block, which evals nothing).
        c.downshift_block(1, "k", 0)
        coarse_before = pages[1].fmt.bits
        saved = c.downshift_cold_blocks(keep_warm_blocks=0, batch_dense_bytes=1 << 20)
        # Page 0 was already fine: the batch must not touch it again.
        self.assertEqual(pages[0].fmt.bits, c.downshift_policy.fine_bits)
        self.assertEqual(pages[1].fmt.bits, c.downshift_policy.fine_bits)
        self.assertEqual(coarse_before, c.downshift_policy.coarse_bits)

        reference = DownshiftCache(NLAYERS, 1 << 23, pol)
        for layer in range(NLAYERS):
            reference.update(layer, _block(layer, 128), _block(layer + 100, 128))
        reference.downshift_block(1, "k", 0)
        expected = 0
        for layer in range(NLAYERS):
            for which in ("k", "v"):
                for bi in range(len(reference.vpt.pages(layer, which))):
                    expected += reference.downshift_block(layer, which, bi)
        self.assertEqual(saved, expected)

    def test_batched_downshift_single_block_uses_loop_path(self):
        """A one-candidate cold set goes through downshift_block unchanged
        (the batch needs at least two pages to pay off)."""
        pol = DownshiftPolicy(anchor_layers=1, sink_blocks=0)
        c = DownshiftCache(NLAYERS, 1 << 23, pol)
        c.update(1, _block(1, TOKENS_PER_BLOCK), _block(101, TOKENS_PER_BLOCK))
        saved = c.downshift_cold_blocks(keep_warm_blocks=0, batch_dense_bytes=1 << 20)
        self.assertGreater(saved, 0)
        page = c.vpt.pages(1, "k")[0]
        self.assertEqual(page.fmt.bits, c.downshift_policy.fine_bits)

    def _assert_loop_parity(self, reference, batched, keep_warm_blocks):
        expected = sum(
            reference.downshift_block(layer, which, bi)
            for (layer, which), pages in reference.vpt.all_pages()
            for bi in range(len(pages) - keep_warm_blocks)
        )
        self.assertGreater(expected, 0)
        self.assertEqual(
            batched.downshift_cold_blocks(keep_warm_blocks, batch_dense_bytes=1 << 20), expected
        )
        self.assertEqual(batched.tier_stats(), reference.tier_stats())
        targets = list(batched.vpt.all_pages())
        self.assertEqual(targets, list(reference.vpt.all_pages()))
        for key, pages in targets:
            for page in pages:
                self.assertTrue(mx.array_equal(
                    batched.slab.read(page.span), reference.slab.read(page.span)
                ).item(), (key, page.span))

    def test_partial_stored_page_with_full_pages(self):
        tokens = 2 * TOKENS_PER_BLOCK + 13

        def build():
            cache = DownshiftCache(1, 1 << 20, DownshiftPolicy(anchor_layers=0, sink_blocks=0))
            cache.update(0, _block(7, tokens), _block(9, tokens))
            for which in ("k", "v"):
                # update() normally keeps this tail dense. Store it explicitly
                # to exercise a page table with a materialized short block.
                tail = cache._pending.pop((0, which))
                cache._store_block(0, which, 2, tail)
                self.assertEqual([page.n_tokens for page in cache.vpt.pages(0, which)],
                                 [TOKENS_PER_BLOCK, TOKENS_PER_BLOCK, 13])
            return cache

        for keep in (0, 1):
            batched = build()
            with (
                self.subTest(keep_warm_blocks=keep),
                patch.object(batched, "downshift_block", wraps=batched.downshift_block) as single,
            ):
                self._assert_loop_parity(build(), batched, keep)
                self.assertEqual([c.args for c in single.call_args_list],
                                 [] if keep else [(0, "k", 2), (0, "v", 2)])
                self.assertEqual(batched.n_tokens(0), tokens)
                for which in ("k", "v"):
                    expected = Precision.Q8 if keep else Precision.Q4
                    self.assertEqual(batched.vpt.pages(0, which)[-1].fmt.bits, expected)

    def test_partial_dense_tail_stays_untouched(self):
        tokens = 2 * TOKENS_PER_BLOCK + 13
        cache = DownshiftCache(1, 1 << 20, DownshiftPolicy(anchor_layers=0, sink_blocks=0))
        k, v = _block(7, tokens), _block(9, tokens)
        cache.update(0, k, v)
        self.assertGreater(cache.downshift_cold_blocks(0, batch_dense_bytes=1 << 20), 0)
        self.assertEqual(cache.n_tokens(0), tokens)
        for which, data in (("k", k), ("v", v)):
            self.assertEqual(len(cache.vpt.pages(0, which)), 2)
            self.assertTrue(mx.array_equal(cache._pending[(0, which)], data[:, :, -13:, :]).item())

    def test_downshift_stacks_separate_dtypes_and_group_sizes(self):
        group_sizes = (32, 64, 32, 64, 64, 64, 128)

        class MixedGroups(DownshiftPolicy):
            def format_for(self, layer, n_layers, block_idx):
                return Format(self.coarse_bits, group_sizes[block_idx])

        dtypes = (mx.bfloat16,) * 4 + (mx.float16,) * 2 + (mx.float32,)

        def build():
            cache = DownshiftCache(1, 1 << 20, MixedGroups())
            for bi, dtype in enumerate(dtypes):
                k = _block(bi, TOKENS_PER_BLOCK).astype(dtype)
                v = _block(bi + 30, TOKENS_PER_BLOCK).astype(dtype)
                cache.update(0, k, v)
            return cache

        batched = build()
        self._assert_loop_parity(build(), batched, keep_warm_blocks=0)
        for which in ("k", "v"):
            pages = batched.vpt.pages(0, which)
            self.assertEqual([p.fmt for p in pages], [Format(Precision.Q4, g) for g in group_sizes])
            self.assertEqual([p.dtype for p in pages], list(dtypes))


@unittest.skipUnless(_HAS_MLX, "requires the MLX wheel")
class TestDownshiftBenchmark(unittest.TestCase):
    def test_fixture_uses_requested_block_count(self):
        from scripts.bench_downshift_batch import _build, _check_parity

        cache = _build(layers=2, blocks=3, seed=7)
        for layer in range(2):
            self.assertEqual(cache.n_tokens(layer), 3 * TOKENS_PER_BLOCK)
            for which in ("k", "v"):
                pages = cache.vpt.pages(layer, which)
                self.assertEqual(len(pages), 3)
                self.assertTrue(all(p.fmt.bits == Precision.Q8 for p in pages))
        self.assertEqual(_check_parity(layers=2, blocks=3), (12, 4))

    def test_benchmark_uses_paired_abba_medians(self):
        from scripts import bench_downshift_batch as bench

        durations = [9, 2, 2, 11, 1, 4, 4, 1, 10, 5, 6, 12]
        with patch.object(bench, "_time_arm", side_effect=durations) as time_arm:
            rows = bench._measure_abba(layers=2, blocks=3, repeat=3)
        self.assertEqual([c.args for c in time_arm.call_args_list], [
            (arm, 2, 3, seed)
            for seed in (11, 12, 13)
            for arm in (bench._loop, bench._batch, bench._batch, bench._loop)
        ])
        self.assertEqual(bench._summarize(rows), {
            "arms": {"per_block_median_s": 9.5, "batched_median_s": 4.0},
            "speedup": 2.0,
        })


if __name__ == "__main__":
    unittest.main()
