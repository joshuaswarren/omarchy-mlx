# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""downshift_block stays lazy: no per-page mx.eval in the cold-downshift pass.

The old code forced one sync per page even though packed sizes are static.
These tests compare eager and lazy execution on the same CPU inputs and
verify that the lazy pass never forces evaluation.
"""

from __future__ import annotations

import sys
import time
import unittest
from contextlib import contextmanager
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:  # pragma: no cover
    import mlx.core as mx

    from omarchy_mlx.allotrope import TOKENS_PER_BLOCK
    from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy

try:
    import mlx.core as mx

    from omarchy_mlx import downshift_kv
    from omarchy_mlx.allotrope import TOKENS_PER_BLOCK
    from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy

    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False


def _mlx_ok() -> bool:
    if not _HAS_MLX:
        return False
    try:
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        mx.eval(mx.array(0))
        mx.set_default_device(prev)
        return True
    except (ImportError, RuntimeError, OSError, ValueError):
        return False


NLAYERS = 8
B, H, D = 1, 4, 128


def _block(seed: int, t: int):
    return mx.random.normal((B, H, t, D), dtype=mx.bfloat16, key=mx.random.key(seed))


def _populated_cache():
    pol = DownshiftPolicy(anchor_layers=0, sink_blocks=0, coarse_bits=8, fine_bits=4)
    cache = DownshiftCache(NLAYERS, 1 << 24, pol)
    for layer in range(NLAYERS):
        cache.update(layer, _block(layer, TOKENS_PER_BLOCK), _block(layer + 50, TOKENS_PER_BLOCK))
    mx.eval(*cache.slab.chunks)
    return cache


@contextmanager
def _eager_pack_baseline():
    pack = downshift_kv._pack_quantized

    def pack_and_eval(*planes):
        packed = pack(*planes)
        mx.eval(packed)
        return packed

    # Restore the old synchronization point without duplicating the
    # quantization or slab-write logic under test.
    with patch.object(downshift_kv, "_pack_quantized", pack_and_eval):
        yield


def _time_downshift(cache):
    with patch.object(mx, "eval", wraps=mx.eval) as sync:
        started = time.perf_counter()
        saved = cache.downshift_cold_blocks(keep_warm_blocks=0)
        dispatch_s = time.perf_counter() - started
    mx.eval(*cache.slab.chunks)
    complete_s = time.perf_counter() - started
    return saved, sync.call_count, dispatch_s, complete_s


@unittest.skipUnless(_mlx_ok(), "mlx backend required")
class TestDownshiftStaysLazy(unittest.TestCase):
    def setUp(self):
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)

    def test_downshift_block_never_evals(self):
        """The hot path must not call mx.eval: the sizes it checks are static."""
        cache = _populated_cache()
        with patch.object(mx, "eval", wraps=mx.eval) as sync:
            saved = cache.downshift_cold_blocks(keep_warm_blocks=0)
        self.assertGreater(saved, 0)
        sync.assert_not_called()

    def test_values_still_match_synchronous_downshift(self):
        """Compare actual K and V values after eager and lazy downshifts."""
        eager, lazy = _populated_cache(), _populated_cache()
        with _eager_pack_baseline():
            saved_eager = eager.downshift_cold_blocks(keep_warm_blocks=0)
        saved_lazy = lazy.downshift_cold_blocks(keep_warm_blocks=0)
        self.assertGreater(saved_eager, 0)
        self.assertEqual(saved_lazy, saved_eager)
        for layer in range(NLAYERS):
            with self.subTest(layer=layer):
                eager_k, eager_v = eager.dense_view(layer)
                lazy_k, lazy_v = lazy.dense_view(layer)
                self.assertTrue(bool(mx.array_equal(lazy_k, eager_k).item()), "keys differ")
                self.assertTrue(bool(mx.array_equal(lazy_v, eager_v).item()), "values differ")

    def test_matched_before_after_dispatch_bench(self):
        """Report dispatch and completion separately; assert deterministic sync counts."""
        eager, lazy = _populated_cache(), _populated_cache()
        n_pages = eager.tier_stats()["pages_q8"]
        self.assertEqual(n_pages, 2 * NLAYERS)
        self.assertEqual(lazy.tier_stats()["pages_q8"], n_pages)

        with _eager_pack_baseline():
            eager_saved, eager_syncs, eager_dispatch, eager_complete = _time_downshift(eager)
        lazy_saved, lazy_syncs, lazy_dispatch, lazy_complete = _time_downshift(lazy)

        self.assertGreater(eager_saved, 0)
        self.assertEqual(lazy_saved, eager_saved)
        self.assertEqual((eager_syncs, lazy_syncs), (n_pages, 0))
        self.assertEqual(eager.tier_stats()["pages_q4"], n_pages)
        self.assertEqual(lazy.tier_stats()["pages_q4"], n_pages)
        print(
            f"downshift {n_pages} pages on CPU (eager vs lazy): "
            f"dispatch {eager_dispatch * 1e3:.2f} vs {lazy_dispatch * 1e3:.2f} ms; "
            f"complete {eager_complete * 1e3:.2f} vs {lazy_complete * 1e3:.2f} ms; "
            f"in-pass evals {eager_syncs} vs {lazy_syncs}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    unittest.main()
