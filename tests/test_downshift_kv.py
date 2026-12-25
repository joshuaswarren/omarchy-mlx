# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Downshift nested INT8->INT4 KV cache: in-span tiering, accuracy vs direct Q4, memory."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx

    from omarchy_mlx.allotrope import GROUP_SIZE, TOKENS_PER_BLOCK, Precision
    from omarchy_mlx.downshift_kv import (
        DownshiftCache,
        DownshiftPolicy,
        kv_tier_footprint,
        packed_span_nbytes,
    )

try:
    import mlx.core as mx

    from omarchy_mlx.allotrope import GROUP_SIZE, TOKENS_PER_BLOCK, Precision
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


if __name__ == "__main__":
    unittest.main()
